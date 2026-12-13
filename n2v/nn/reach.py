"""
Unified reachability analysis for neural networks.

This module provides the core reachability computation engine that routes
computation based on set type and handles both standard PyTorch models
and ONNX GraphModules.
"""

import copy
import itertools
import logging
import operator
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Type, Union

import numpy as np
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.sets import Star, Zono, Box, Hexatope, Octatope
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.sets.base import next_token
from n2v.sets.star import fresh_predicate_tag
from n2v.nn.layer_ops.dispatcher import reach_layer, rule_name
from n2v.utils.bounds_precomputation import compute_intermediate_bounds
from n2v.utils.model_preprocessing import refuse_training_mode
from n2v.utils.ns_certificate import _ETA, _add_dir, _div_dir, _mul_dir
from n2v.utils.lpsolver import _bound_lp_solver, _outward_lp_ranges

# Profiler hooks (no-op when profiling is disabled)
from n2v.profiling import region, PHASE
from n2v.probabilistic.conformal_reach import ConformalReachConfig, conformal_reach
from n2v.probabilistic.flow.reach import FlowReachConfig, flow_reach
from onnx2torch.node_converters.reshape import OnnxReshape
from onnx2torch.node_converters.concat import OnnxConcat
from onnx2torch.node_converters.slice import OnnxSlice, OnnxSliceV9
from onnx2torch.node_converters.split import OnnxSplit, OnnxSplit13
from onnx2torch.node_converters.reduce import (
    OnnxReduceStaticAxes,
    OnnxReduceSumStaticAxes,
)
from n2v.nn.layer_ops.bilinear_matmul_reach import (
    matmul_star_approx,
    matmul_zono_approx,
    matmul_box_approx,
)
from n2v.nn.layer_ops.softmax_reach import (
    softmax_star_approx,
    softmax_zono_approx,
    softmax_box_approx,
)
from n2v.reachability.layers._scale_shift import scale_shift
from n2v.reachability.registry import RULES, layer_word
from n2v.reachability.rule import NodeInputs, RuleOptions, check_relaxation
from n2v.results import LayerRecord, ReachResult, RunRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclasses used by :func:`reach_pytorch_model` to bundle
# per-method kwargs (validated via :func:`_validate_reach_config`).
# ---------------------------------------------------------------------------


# The fields of ReachConfig that are options of a run.
_CONFIG_FIELDS = ('lp_solver', 'verbose', 'parallel', 'n_workers', 'relax_factor',
                  'relax_method', 'solver', 'layer_methods')
# Layer types that the walk answers itself; with the words of the rule table
# they are the layer types that n2v knows.
_WALK_LAYER_TYPES = ('Add', 'Sub', 'Mul', 'Div', 'Concat', 'MatMul', 'Pow')
# The keywords of a sound reach that are no option of the run: they describe
# the model or drive the walk.
_WALK_KEYWORDS = ('input_shape', 'precompute_bounds', '_on_layer_input',
                  '_precomputed_layer_bounds', '_record')


def _run_header(input_set, method: str, layer_methods: Mapping[str, str],
                weight_types: List[str]) -> str:
    """The first line of the record of a run."""
    text = f"reach: method {method!r}"
    if layer_methods:
        text += f", layer_methods {dict(layer_methods)!r}"
    text += f"; input {type(input_set).__name__}, dimension {_entry_count(input_set)}"
    bounds = None
    if isinstance(input_set, Star):
        bounds = input_set.estimate_bounds()
    elif isinstance(input_set, (Zono, Box)):
        bounds = input_set.bounds()
    if bounds is not None:
        lb, ub = (np.asarray(end, dtype=np.float64).reshape(-1) for end in bounds)
        if 0 < lb.size <= 8:
            text += (f", bounds [{', '.join(f'{v:g}' for v in lb)}] to "
                     f"[{', '.join(f'{v:g}' for v in ub)}]")
        elif lb.size:
            text += f", bounds within [{lb.min():g}, {ub.max():g}]"
    stored = input_set.lb if isinstance(input_set, Box) else getattr(input_set, 'V', None)
    if stored is not None:
        text += f"; run precision {stored.dtype}"
    return text + f"; weights {' and '.join(weight_types) if weight_types else 'none'}"


def _run_result(output_sets: List, record: RunRecord) -> str:
    """The last line of the record of a run."""
    kinds = sorted({type(s).__name__ for s in output_sets})
    text = f"result: {len(output_sets)} {' and '.join(kinds) if kinds else 'sets'}. "
    loose = next((row for row in record.layers if not row.exact), None)
    if loose is None:
        return text + "Exact in real arithmetic: every layer ran an exact rule."
    return text + f"An over-approximation: {loose.reference} ran {loose.rule}."


def network_breakdown(graph_module: fx.GraphModule, input_shape: Optional[tuple] = None) -> str:
    """
    The layers of a traced network as a table: n2v's reference of each
    layer, its type, and what it reads.

    The references are the keys of `ReachConfig.layer_methods`. The column
    "reads" names the layers whose output a layer takes, and `input` for the
    input of the network, so a join shows as a layer that reads two.

    Args:
        graph_module: The traced network.
        input_shape: The shape of the network's input without the batch
            axis. With it, or for a model loaded from an ONNX file that
            declares its whole input shape, the table has a column with
            the output shape of each layer.

    Returns:
        The table, one line per layer, under a line of column names.
    """
    references = layer_references(graph_module)
    declared = getattr(graph_module, 'meta', {}).get('onnx_input_shape')
    sizes = input_shape if input_shape is not None else (declared[1:] if declared else None)
    shapes = None
    if sizes is not None and all(isinstance(size, int) and size > 0 for size in sizes):
        entries = int(np.prod(sizes))
        stand_in = Box(np.zeros((entries, 1)), np.zeros((entries, 1)))
        try:
            shapes = _propagate_shapes(graph_module, [stand_in], input_shape) or None
        except ValueError:
            shapes = None
    rows = []
    for node in graph_module.graph.nodes:
        if node.name not in references:
            continue
        reference, word = references[node.name]
        reads = [references[source.name][0] if source.name in references else 'input'
                 for source in node.all_input_nodes
                 if source.name in references or source.op == 'placeholder']
        row = [reference, word]
        if shapes is not None:
            shape = shapes.get(node.name)
            row.append('?' if shape is None else str(tuple(shape)))
        rows.append(row + [', '.join(reads)])
    names = ['ref', 'layer'] + (['output shape'] if shapes is not None else []) + ['reads']
    widths = [max(len(line[i]) for line in [names] + rows) for i in range(len(names))]
    return '\n'.join('  ' + '  '.join(f"{cell:<{w}}" for cell, w in zip(line, widths)).rstrip()
                     for line in [names] + rows)


def reach(model, input_set, method: str, *, config=None, input_shape: Optional[tuple] = None,
          precompute_bounds: Union[bool, str] = False):
    """
    The reachable sets of a model over an input set.

    Args:
        model: A torch module, or a NeuralNetwork, whose module and input
            size are used.
        input_set: The input set: a Star, an ImageStar, a Zono, an
            ImageZono, a Box, a Hexatope or an Octatope for the sound
            methods; a Box for the probabilistic ones.
        method: 'approx' or 'exact' for sets that hold every output;
            'conformal' or 'flow_matching' for a probabilistic set.
        config: The options of the run: a ReachConfig for 'approx' and
            'exact', a ConformalReachConfig for 'conformal', a
            FlowReachConfig for 'flow_matching'; None for the defaults.
        input_shape: The shape of the model's input without the batch
            axis, for a flat input set in front of a layer that needs the
            image shape. Left out, the input size of a NeuralNetwork is used.
        precompute_bounds: False, or 'ibp' or 'zono' to run that bounds
            pass first; the sound methods read it.

    Returns:
        A ReachResult for 'approx' and 'exact'; for 'conformal' and
        'flow_matching' what `conformal_reach` and `flow_reach` return.

    Raises:
        TypeError: The model is no torch module and no NeuralNetwork, the
            input set is of a type the method does not take, or the config
            is of another kind than the method's.
        ValueError: An unknown method, or a config that names another
            method.
        UnsupportedError: A layer has no rule for its method (see
            `ReachConfig.layer_methods`). For 'approx' and 'exact' also a
            model that holds a Dropout or a BatchNorm in training mode: n2v
            never switches the mode of a model, so call `model.eval()`
            first.
    """
    if not isinstance(model, nn.Module):
        handle = model
        model = getattr(handle, 'model', None)
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"reach takes a torch.nn.Module or a NeuralNetwork, got {type(handle).__name__}")
        if input_shape is None:
            input_shape = getattr(handle, 'input_size', None)
    options = {} if config is None else {'config': config}
    if method not in ('approx', 'exact'):
        return reach_pytorch_model(model, input_set, method, **options)
    record = RunRecord()
    started = time.perf_counter()
    sets = reach_pytorch_model(model, input_set, method, input_shape=input_shape,
                               precompute_bounds=precompute_bounds, _record=record, **options)
    return ReachResult(sets, method, record, time.perf_counter() - started)


@dataclass(frozen=True)
class ReachConfig:
    """Configuration for sound reachability via :meth:`NeuralNetwork.reach`.

    Used with sound methods ``'exact'`` (Star-only) and ``'approx'``
    (Star, Box, Zono, Hexatope, Octatope). Probabilistic methods use
    their own config classes: ``'flow_matching'`` -> ``FlowReachConfig``
    and ``'conformal'`` -> ``ConformalReachConfig``.

    Attributes:
        method: ``'exact'`` for exact star reachability with splitting
            (sound, complete on piecewise-linear nets) or ``'approx'``
            for over-approximate relaxation reachability (sound, sound-
            but-incomplete). Default ``'exact'``.
        lp_solver: The LP solver of the reach kernels, one of LP_SOLVERS
            (n2v.config); None for the solver set with n2v.set_lp_solver.
        verbose: ``'display'`` to print progress, ``None`` to stay quiet.
        parallel: Enable parallel Star processing (only relevant for
            ``method='exact'`` on Star sets).
        n_workers: Number of parallel workers when ``parallel=True``.
            Must be >= 1.
        relax_method: How the approximate ReLU rule of a star bounds the
            crossing neurons: 'standard' (the default) from the interval
            estimate alone; 'range', 'area' or 'bound' with LP bounds for a
            share of them, ranked by that measure.
        relax_factor: With 'range', 'area' or 'bound', the share of the
            crossing neurons relaxed without an LP, in (0, 1]; required
            there, and refused with 'standard', which never reads it. A
            warning says so when the two options are given and no layer
            runs under 'approx'.
        solver: The range query with which the ReLU rule of a Hexatope or
            an Octatope decides the side of a neuron: None for the interval
            estimate, 'lp' for an LP per neuron.
        layer_methods: The method of single layers, where it differs from
            `method`. A key is n2v's reference of one layer (ReLU_2: the
            second layer of the network, a ReLU) or a layer type for
            every layer of that type (Sigmoid); the reference wins over the
            type. A layer type that the network does not hold is accepted
            and does nothing, so one mapping serves several networks. A
            value is 'exact' or 'approx'. A layer with no rule of its method
            stops the run before the first layer.

    Example:
        >>> # Pass directly to .reach():
        >>> output_stars = net.reach(input_star, config=ReachConfig(
        ...     method='exact', parallel=True, n_workers=8,
        ... ))
        >>> # Or equivalently via bare kwargs (validator builds the config):
        >>> output_stars = net.reach(input_star, method='exact',
        ...                          parallel=True, n_workers=8)
    """

    method: Literal['exact', 'approx'] = 'exact'
    lp_solver: Optional[str] = None
    verbose: Optional[str] = None
    parallel: bool = False
    n_workers: int = 1
    relax_factor: Optional[float] = None
    relax_method: str = 'standard'
    solver: Optional[str] = None
    layer_methods: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.method not in ('exact', 'approx'):
            raise ValueError(
                f"ReachConfig.method must be 'exact' or 'approx', "
                f"got {self.method!r}"
            )
        check_relaxation(self.relax_method, self.relax_factor)
        for key, value in dict(self.layer_methods).items():
            if not isinstance(key, str) or value not in ('exact', 'approx'):
                raise ValueError(
                    f"ReachConfig.layer_methods maps a layer reference or a layer type to "
                    f"'exact' or 'approx', got {key!r}: {value!r}")
        if self.method == 'exact' and self.relax_method != 'standard' \
                and 'approx' not in dict(self.layer_methods).values():
            warnings.warn(
                "ReachConfig.relax_factor / relax_method are ignored for "
                "method='exact'",
                stacklevel=2,
            )
        if self.n_workers < 1:
            raise ValueError(
                f"ReachConfig.n_workers must be >= 1, got {self.n_workers}"
            )


def _validate_reach_config(method, config, **kwargs):
    """Reconcile ``config=`` and bare kwargs for ``.reach()`` dispatch.

    The dispatch surface allows two styles equivalently:

      * ``net.reach(box, method='exact', parallel=True, n_workers=8)``
      * ``net.reach(box, config=ReachConfig(method='exact', parallel=True,
                                            n_workers=8))``

    This helper produces a validated config from either form; the two
    forms are mutually exclusive (passing both raises ``TypeError``).

    Args:
        method: The ``method=`` argument to ``.reach()``.
        config: An optional dataclass instance — ``ReachConfig`` for
            sound methods (``'exact'``, ``'approx'``); ``FlowReachConfig``
            for ``'flow_matching'``.
        **kwargs: Method-specific keyword arguments. Empty when the
            caller uses ``config=``.

    Returns:
        A validated config instance of the type appropriate for ``method``.

    Raises:
        TypeError: If both ``config=`` and ``kwargs`` are passed.
        TypeError: If ``config``'s type doesn't match ``method``.
        TypeError: If ``config.method`` disagrees with the ``method`` arg.
        TypeError: If kwargs contain unknown keys for the chosen config.
        ValueError: If ``method`` is not a known reach method.
    """
    if config is not None and kwargs:
        raise TypeError(
            "pass either config= or method-specific kwargs, not both "
            f"(got config={type(config).__name__} and kwargs={list(kwargs)})"
        )

    if method in ('exact', 'approx'):
        expected_cls = ReachConfig
    elif method == 'flow_matching':
        expected_cls = FlowReachConfig
    elif method == 'conformal':
        expected_cls = ConformalReachConfig
    else:
        raise ValueError(
            f"unknown reach method: {method!r}. "
            f"Known: 'exact', 'approx', 'flow_matching', 'conformal'."
        )

    if config is None:
        # Build from kwargs. Unknown keys raise ``TypeError`` via the
        # dataclass constructor — desirable: typo'd kwargs fail loudly.
        if 'method' in expected_cls.__dataclass_fields__:
            kwargs.setdefault('method', method)
            if kwargs['method'] != method:
                raise TypeError(
                    f"method in kwargs ({kwargs['method']!r}) disagrees "
                    f"with method= argument ({method!r})"
                )
        return expected_cls(**kwargs)

    if not isinstance(config, expected_cls):
        raise TypeError(
            f"method={method!r} expects {expected_cls.__name__}, "
            f"got {type(config).__name__}"
        )

    if hasattr(config, 'method') and config.method != method:
        raise TypeError(
            f"config.method ({config.method!r}) disagrees with "
            f"method= argument ({method!r})"
        )

    return config

# Maps torch functional ops to their nn.Module equivalents.
#   Used by _function_node_to_module to convert call_function
#   fx nodes into modules for the reachability dispatcher.
FUNCTION_TO_MODULE_CLS: dict[type, type[nn.Module]] = {
    F.relu: nn.ReLU,
    torch.relu: nn.ReLU,
    torch.sigmoid: nn.Sigmoid,
    torch.tanh: nn.Tanh,
}


# Every method name that reach accepts.
_REACH_METHODS = ('exact', 'approx', 'conformal', 'flow_matching')


def reach_pytorch_model(
    model: nn.Module,
    input_set: Union['Star', 'Zono', 'Box', 'Hexatope', 'Octatope'],
    method: str = 'exact',
    **kwargs
) -> List:
    """
    Compute reachability through a PyTorch model.

    This is the main dispatcher that routes to appropriate handlers based on
    the input set type and model structure.

    Args:
        model: PyTorch model (nn.Module or torch.fx.GraphModule)
        input_set: Input specification (Star, Zono, Box, Hexatope, or Octatope)
        method: Reachability method:
            - 'exact': Exact reachability (Star only)
            - 'approx': Over-approximate reachability (all set types)
            - 'conformal': Probabilistic reachability by a surrogate and conformal
              calibration (Box only -> one ProbabilisticBox)
            - 'flow_matching': Probabilistic reachability by flow matching and conformal
              calibration (Box only -> one ProbabilisticSet)
        **kwargs: Method-specific arguments:
            - lp_solver: LP solver to use
            - verbose: 'display' to show progress
            - parallel: Enable parallel processing (Star)
            - n_workers: Number of parallel workers
            - relax_factor: Relaxation factor for approx methods
            - relax_method: Relaxation strategy

            For 'conformal' and 'flow_matching': the fields of
            ConformalReachConfig or FlowReachConfig, as keywords or as one
            ``config=`` object.

    Returns:
        List of output sets of the input's type for 'exact' and 'approx';
        one ProbabilisticBox for 'conformal'; one ProbabilisticSet for
        'flow_matching'.

    Raises:
        TypeError: If input_set type is not supported
        ValueError: If method is not one of the names above, or is not valid
            for the given set type
    """
    if method not in _REACH_METHODS:
        raise ValueError(
            f"Unknown reach method {method!r}. Valid methods: "
            f"{', '.join(repr(name) for name in _REACH_METHODS)}."
        )

    if method == 'flow_matching':
        # Flow-matching probabilistic reach: trains a flow on outputs
        # sampled from the input box, calibrates a conformal threshold,
        # and returns a ProbabilisticSet. ``flow_reach`` accepts both
        # ``nn.Module`` and numpy-callable inputs; we pass the module
        # directly so its forward pass stays device-aware (preserves
        # GPU acceleration where applicable).
        if not isinstance(input_set, Box):
            raise TypeError(
                f"method='flow_matching' requires Box input, "
                f"got {type(input_set).__name__}"
            )
        config = kwargs.pop('config', None)
        config = _validate_reach_config(method, config, **kwargs)
        return flow_reach(model, input_set, config)

    if method == 'conformal':
        # Surrogate-based conformal reach. ``conformal_reach`` accepts
        # both ``nn.Module`` and numpy-callable inputs; we pass the
        # module directly so its internal device-aware wrapping kicks in.
        if not isinstance(input_set, Box):
            raise TypeError(
                f"method='conformal' requires Box input, "
                f"got {type(input_set).__name__}"
            )
        config = kwargs.pop('config', None)
        config = _validate_reach_config(method, config, **kwargs)
        return conformal_reach(model, input_set, config)

    # Sound dispatch ('exact' / 'approx'): if the caller passed
    # ``config=ReachConfig(...)`` (the documented form), validate it and
    # unpack its fields back into ``kwargs`` so the downstream
    # ``_handle_graphmodule`` -> ``reach_layer`` chain consumes them as
    # before. Without this branch the ``config=`` form silently no-op'd
    # on sound methods while the documented public API claimed it worked.
    # The options of the run are the fields of ReachConfig, given as one
    # config or as keywords; both are checked the same way, so a keyword
    # that nothing reads and a value out of range are refused. The other
    # keywords describe the model or drive the walk.
    walk_kwargs = {name: kwargs.pop(name) for name in _WALK_KEYWORDS if name in kwargs}
    given = kwargs.pop('config', None)
    config = _validate_reach_config(method, given, **kwargs)
    resolve_lp_solver(config.lp_solver)
    kwargs = {name: getattr(config, name)
              for name in (_CONFIG_FIELDS if given is not None else kwargs) if name != 'method'}
    kwargs.update(walk_kwargs)
    record = kwargs.setdefault('_record', RunRecord())

    if method in ('exact', 'approx') and isinstance(input_set, Star) \
            and not isinstance(input_set, ImageStar):
        # SOUNDNESS: a predicate box with +-inf entries makes the interval
        # bounds NaN (0 * inf), which the ReLU classifiers read as "stably
        # active" -- measured as an unsound reach set and a false UNSAT via
        # verify_specification. Replace non-finite entries with exact-LP
        # bounds over the full polytope (a sound no-op for finite boxes); an
        # infeasible input set reaches nothing. Runs after the config is
        # unpacked so the caller's LP solver is used.
        input_set, _empty = input_set.with_finite_predicate_box(
            lp_solver=kwargs.get('lp_solver'))
        if _empty:
            record.result = _run_result([], record)
            logger.info(record.result)
            return []

    # n2v never switches the mode of a model: a Dropout or a BatchNorm in
    # training mode is refused here, before any work.
    refuse_training_mode(model)

    # The set type and the method.
    if not isinstance(input_set, (Star, ImageStar, Zono, ImageZono, Box, Hexatope, Octatope)):
        raise TypeError(
            f"Unsupported input set type: {type(input_set).__name__}. "
            f"Supported types: Star, ImageStar, Zono, ImageZono, Box, Hexatope, Octatope"
        )
    if method == 'exact' and not isinstance(input_set, (Star, ImageStar)):
        raise UnsupportedError(
            f"method='exact' has no rules for a {type(input_set).__name__}; "
            f"use method='approx'")

    # Trace non-GraphModule models with torch.fx
    if not isinstance(model, fx.GraphModule):
        try:
            model = torch.fx.symbolic_trace(model)
        except Exception as e:
            raise TypeError(
                f"n2v requires models to be traceable by torch.fx. "
                f"Models with data-dependent control flow (e.g., "
                f"'if x.sum() > 0') or inline module instantiation "
                f"(e.g., 'nn.ReLU()(x)') are not supported. "
                f"For inline activations, use functional equivalents "
                f"(e.g., F.relu(x) instead of nn.ReLU()(x)). "
                f"Tracing failed with: {e}"
            ) from e

    with region("reach", PHASE):
        output_sets = _handle_graphmodule(model, [input_set], method, **kwargs)
    record.result = _run_result(output_sets, record)
    logger.info(record.result)
    return output_sets


def _function_node_to_module(
    node: fx.Node,
) -> Optional[nn.Module]:
    """Convert a call_function fx node to an nn.Module equivalent.

    Args:
        node: torch.fx.Node with op == 'call_function'.

    Returns:
        Equivalent nn.Module, or None if the function is not
        a dispatchable activation or operation.
    """
    fn = node.target

    if fn in FUNCTION_TO_MODULE_CLS:
        return FUNCTION_TO_MODULE_CLS[fn]()

    # Parameterized functions
    if fn is F.leaky_relu:
        slope = node.kwargs.get('negative_slope', 0.01)
        if (len(node.args) > 1
                and not isinstance(node.args[1], fx.Node)):
            slope = node.args[1]
        return nn.LeakyReLU(negative_slope=slope)

    if fn is torch.flatten:
        start_dim = node.kwargs.get('start_dim', 0)   # torch's default
        end_dim = node.kwargs.get('end_dim', -1)
        if (len(node.args) > 1
                and not isinstance(node.args[1], fx.Node)):
            start_dim = node.args[1]
        if (len(node.args) > 2
                and not isinstance(node.args[2], fx.Node)):
            end_dim = node.args[2]
        return nn.Flatten(start_dim=start_dim, end_dim=end_dim)

    return None


_BINARY_WORDS = {'add': 'Add', 'sub': 'Sub', 'mul': 'Mul', '_onnx_div': 'Div'}


def _layer_type_word(graph_module: fx.GraphModule, node: fx.Node) -> str:
    """n2v's word for the type of the layer at a computing node: the
    registry's word where the layer has one (ReLU, Linear, Conv2d), else the
    operation of an ONNX arithmetic node (Add, Mul), else the name of the
    module class without a leading Onnx, or the name of the function or
    method."""
    if node.op == 'call_module':
        module = graph_module.get_submodule(node.target)
        word = layer_word(module)
        if word is not None:
            return word
        operation = getattr(getattr(module, 'math_op_function', None), '__name__', None)
        if operation is not None:
            return _BINARY_WORDS.get(operation, operation.strip('_').capitalize())
        name = type(module).__name__.removeprefix('Onnx')
        # The Softmax of the older opsets is a Softmax for the user.
        return 'Softmax' if name == 'SoftmaxV1V11' else name
    if node.op == 'call_function' and node.target in FUNCTION_TO_MODULE_CLS:
        return FUNCTION_TO_MODULE_CLS[node.target].__name__
    return node.target if isinstance(node.target, str) else getattr(
        node.target, '__name__', str(node.target))


def layer_references(graph_module: fx.GraphModule) -> Dict[str, Tuple[str, str]]:
    """
    n2v's reference of every layer of a traced network.

    A layer is a graph node that computes on the input: a module call, a
    function call or a method call that is no constant of the network. The
    layers are numbered in graph order, from 1, and the reference of a layer
    is the word of its type and its number: Linear_1, ReLU_2, Linear_3. The
    references are the keys of `ReachConfig.layer_methods`, and printing a
    NeuralNetwork lists them.

    Args:
        graph_module: The traced network.

    Returns:
        The reference and the type word of each layer, by the name of its
        graph node, in graph order.
    """
    constants = _constant_node_names(graph_module)
    references = {}
    for node in graph_module.graph.nodes:
        if node.op not in ('call_module', 'call_function', 'call_method') \
                or node.name in constants:
            continue
        word = _layer_type_word(graph_module, node)
        references[node.name] = (f"{word}_{len(references) + 1}", word)
    return references


def _refuse_exact(reference: str, what: str) -> None:
    """Refuse a layer whose method is exact and whose rule is not."""
    word = reference.rsplit('_', 1)[0]
    raise UnsupportedError(
        f"The exact method has no rule for {reference}: {what} is an over-approximation. "
        f"To accept it at this layer, pass layer_methods={{'{reference}': 'approx'}}, or "
        f"layer_methods={{'{word}': 'approx'}} to accept it at every {word} layer")


def _resolve_layer_methods(graph_module: fx.GraphModule, references: Dict[str, Tuple[str, str]],
                           input_set, method: str,
                           layer_methods: Mapping[str, str]) -> Dict[str, str]:
    """
    The method of every layer, resolved before the first layer runs.

    `method` is the method of every layer; a key of `layer_methods` that is
    a layer's reference, or else its type, replaces it. A key that is a
    layer type absent from this network does nothing. A layer whose method
    is exact and whose rules for the class of the input set are all
    over-approximations is a gap. Every gap is refused at once, with the
    line of `layer_methods` that accepts the over-approximation there. The
    joins and products of the walk depend on the sets that reach them and
    are refused where they run.

    Returns:
        The method of each layer, by the name of its graph node.

    Raises:
        ValueError: A key of `layer_methods` that is no reference of a layer
            of this network and no layer type.
        UnsupportedError: A layer with no rule of its method.
    """
    known = {reference for reference, _ in references.values()} | {
        word for _, word in references.values()} | {
        word for word, _, _ in RULES} | set(_WALK_LAYER_TYPES)
    unknown = [key for key in layer_methods if key not in known]
    if unknown:
        raise ValueError(
            f"layer_methods names {', '.join(repr(key) for key in unknown)}, which is no "
            f"layer reference of this network and no layer type; its layers are "
            f"{', '.join(reference for reference, _ in references.values())}")
    family = {Star: (Star, ImageStar), ImageStar: (Star, ImageStar),
              Zono: (Zono, ImageZono), ImageZono: (Zono, ImageZono)}.get(
                  type(input_set), (type(input_set),))
    methods, gaps = {}, []
    for name, (reference, word) in references.items():
        methods[name] = layer_methods.get(reference, layer_methods.get(word, method))
        if methods[name] == 'exact' \
                and not any((word, cls, 'exact') in RULES for cls in family) \
                and any((word, cls, 'approx') in RULES for cls in family):
            gaps.append((reference, word))
    if gaps:
        layers = [reference for reference, _ in gaps]
        types = list(dict.fromkeys(word for _, word in gaps))
        by_layer = ', '.join(f"'{reference}': 'approx'" for reference in layers)
        by_type = ', '.join(f"'{word}': 'approx'" for word in types)
        every = f"every {types[0]} layer" if len(types) == 1 else "every layer of these types"
        raise UnsupportedError(
            f"The exact method has no rule for {len(gaps)} layer{'s' if len(gaps) > 1 else ''} "
            f"of this network on a {type(input_set).__name__}: {', '.join(layers)}. The rule of "
            f"each is an over-approximation. To accept it there, pass "
            f"layer_methods={{{by_layer}}}, or layer_methods={{{by_type}}} to accept it at {every}")
    return methods


def _handle_graphmodule(
    graph_module: fx.GraphModule,
    input_sets: List,
    method: str,
    **kwargs: Any
) -> List:
    """
    Handle reachability for torch.fx.GraphModule (e.g., from onnx2torch).

    Processes the computational graph node by node, handling ONNX operations
    and standard PyTorch layers.

    Args:
        graph_module: torch.fx.GraphModule to analyze
        input_sets: Input sets (all same type)
        method: Reachability method
        **kwargs: Additional arguments

    Returns:
        List of output sets
    """
    # Handle precompute_bounds option ('ibp', 'zono', True, or False)
    precompute = kwargs.pop('precompute_bounds', False)
    layer_bounds = kwargs.pop('_precomputed_layer_bounds', None)
    # Optional callback(node_name, module, input_sets), called before every
    # standard layer is reached; the zonotope bound pre-pass uses it to
    # record the sets entering each nonlinear layer.
    on_layer_input = kwargs.pop('_on_layer_input', None)
    # The record of the run, which the entry hands over; a walk that is not
    # a run of its own (the zonotope bounds pass) keeps none.
    record = kwargs.pop('_record', None)

    # The one input set feeds every placeholder, so a second graph input
    # would be read as the same set over the same predicate variables as the
    # first (X1 - X2 came out a single point: a false UNSAT).
    graph_inputs = [n for n in graph_module.graph.nodes
                    if n.op == 'placeholder' and n.users]
    if len(graph_inputs) > 1:
        raise NotImplementedError(
            f"graph has {len(graph_inputs)} inputs "
            f"({', '.join(n.name for n in graph_inputs)}); reachability "
            f"takes one input set, so only single-input graphs are supported")

    # Best-effort tensor-shape annotation (for shape-dependent exact ops:
    # Gather, Slice, Transpose on flat sets). Absence of a shape makes
    # those ops raise loudly — never guess.
    input_shape = kwargs.pop('input_shape', None)
    _refuse_reads_after_inplace(graph_module)
    node_shapes = _propagate_shapes(graph_module, input_sets, input_shape)
    const_names = _constant_node_names(graph_module)
    # The method of every layer, resolved before the first layer runs.
    references = layer_references(graph_module)
    layer_methods = kwargs.pop('layer_methods', None) or {}
    node_methods = _resolve_layer_methods(
        graph_module, references, input_sets[0], method, layer_methods)
    # The floating type of the network, read once: the type every tensor of
    # the forward has when all parameters and buffers share it.
    dtypes = {str(t.dtype).replace('torch.', '') for t in itertools.chain(
        graph_module.parameters(), graph_module.buffers()) if t.is_floating_point()}
    if record is not None:
        record.header = _run_header(input_sets[0], method, layer_methods, sorted(dtypes))
        logger.info(record.header)
    kwargs['network_dtype'] = dtypes.pop() if len(dtypes) == 1 else None

    if precompute and layer_bounds is None:
        precompute_method = precompute if isinstance(precompute, str) else 'ibp'
        layer_bounds = compute_intermediate_bounds(
            graph_module, input_sets[0], method=precompute_method,
            input_shape=input_shape, node_shapes=node_shapes)

    # Get the set type from the first input
    set_type = type(input_sets[0])

    # Get named modules
    named_modules = dict(graph_module.named_modules())

    # Store intermediate values for each node
    node_values = _NodeValues()
    # Nodes whose value is tensor-shape metadata (``x.size()``,
    # ``x.shape[0]``), not a set: they only feed the batch entry of a
    # view/reshape target, which the reshape handler strips.
    shape_nodes = set()
    verbose = kwargs.get('verbose', None)
    # In a graph that combines branches, the ops that pair two set lists
    # read identical predicate systems as the same variables; the new
    # predicate variables of each node get a tag of their own so that two
    # nodes never look alike (see _tag_new_predicates).
    tag_new_predicates = _graph_joins_branches(graph_module, const_names)
    # The one place where a layer starts and ends. `ran` holds the name of
    # the rule of the table that ran at the node, where one did.
    ran: List[Optional[str]] = []

    def run_rule(layer, sets, layer_method, **call):
        ran.append(rule_name(layer, sets, layer_method))
        return reach_layer(layer, sets, layer_method, **call)

    def layer_ended(node, sets_in, started):
        if record is None or node.name not in references:
            return
        value = node_values.get(node.name)
        rule = ran[-1] if ran and ran[-1] else f"graph walk ({node_methods.get(node.name, method)})"
        row = LayerRecord(references[node.name][0], rule, sets_in,
                          len(value) if isinstance(value, list) else 0,
                          time.perf_counter() - started)
        record.layers.append(row)
        logger.info(row.line(14, 26))

    previous = None
    sets_in, started = 0, 0.0

    # Process each node in the computational graph
    for node in graph_module.graph.nodes:
        # Nodes come in topological order: tagging the previous node's sets
        # here happens before any consumer reads them.
        if previous is not None:
            if tag_new_predicates:
                _tag_new_predicates(previous, node_values)
            layer_ended(previous, sets_in, started)
            # An empty result is an input set proven empty: nothing is
            # reachable, at this node or at the output.
            if _is_empty_result(node_values.get(previous.name)):
                return []
        previous = node
        ran.clear()
        started = time.perf_counter()
        sets_in = max((len(value) for value in (
            node_values.get(source.name) for source in node.all_input_nodes)
            if isinstance(value, list)), default=0)
        # The method of this layer, and its reference where the method is
        # exact: a handler that would over-approximate refuses with it.
        node_method = node_methods.get(node.name, method)
        exact_at = references[node.name][0] if (
            node_method == 'exact' and node.name in references) else None

        if node.op == 'placeholder':
            node_values[node.name] = input_sets

        elif node.op == 'get_attr':
            # Parameter retrieval - handled when used by operations
            pass

        elif node.op == 'call_module':
            module = named_modules.get(node.target)
            if module is None:
                if node.name in const_names:
                    continue
                raise NotImplementedError(
                    f"graph node {node.name!r} refers to module "
                    f"{node.target!r}, which the graph module does not have")

            module_type = type(module).__name__

            if verbose:
                logger.debug(f'  Processing: {node.target} ({module_type})')

            # Handle OnnxReshape
            if isinstance(module, OnnxReshape):
                input_sets_op = _resolve_set_input(
                    node.args[0], node, node_values, const_names)
                if input_sets_op is None:
                    continue  # constant reshape: folded by its consumers

                # Get target shape from second argument (frozen parameter)
                shape_node = node.args[1]
                shape_tensor = _get_parameter(graph_module, shape_node)
                target_shape = tuple(shape_tensor.numpy().astype(int))

                # Only materialize a 3-D target as an ImageStar when the result
                # actually feeds a spatial (conv/pool) consumer; otherwise keep
                # it flat (e.g. the transformer head-split reshape, which must
                # not be reinterpreted as a (C, H, W) image).
                force_flat = not _reshape_feeds_spatial(node, graph_module)
                result_sets = _handle_reshape(
                    input_sets_op, target_shape, force_flat=force_flat)
                node_values[node.name] = result_sets
                continue

            # Handle OnnxConcat
            if isinstance(module, OnnxConcat):
                result_sets = _handle_onnx_concat(
                    module, node, node_values, graph_module, node_shapes, exact_at)
                if result_sets is not None:
                    node_values[node.name] = result_sets
                    continue

            # Handle OnnxSlice
            if isinstance(module, (OnnxSlice, OnnxSliceV9)):
                result_sets = _handle_onnx_slice(module, node, node_values,
                                                 graph_module, node_shapes)
                if result_sets is not None:
                    node_values[node.name] = result_sets
                    continue

            # Handle OnnxGather (constant indices: exact row selection)
            if module_type == 'OnnxGather':
                result_sets = _handle_onnx_gather(
                    module, node, node_values, graph_module, node_shapes)
                if result_sets is not None:
                    node_values[node.name] = result_sets
                    continue

            # Handle OnnxTranspose on flat sets (shape-aware exact path;
            # ImageStar/ImageZono fall through to the dispatcher)
            if module_type == 'OnnxTranspose':
                result_sets = _handle_onnx_transpose_flat(
                    module, node, node_values, node_shapes)
                if result_sets is not None:
                    node_values[node.name] = result_sets
                    continue

            # OnnxPadDynamic carries its pads as a runtime input (not an
            # attribute); resolve them from node.args[1] and stash on the
            # module so the pad handler can read them. Without this the
            # handler would silently apply zero padding (wrong output).
            # A Pad of a constant tensor never reaches the pad handler: its
            # consumers fold it with torch (_const_eval), whatever its value.
            if (module_type == 'OnnxPadDynamic'
                    and node.name not in const_names):
                # The pad handler reaches only zero padding, so a 3rd input
                # (constant pad value) must resolve to 0. Checked on every
                # visit, not only when the pads are first stashed: a later
                # reach of the same model skips that branch. A value that
                # cannot be resolved raises rather than being taken as 0.
                if len(node.args) > 2 and node.args[2] is not None:
                    try:
                        pv = _get_parameter(
                            graph_module, node.args[2]).numpy()
                    except Exception as exc:  # noqa: BLE001 — re-raised below
                        raise NotImplementedError(
                            f"Pad constant value ({node.args[2]}) could not "
                            f"be resolved to a constant; only zero padding "
                            f"is supported") from exc
                    if np.any(np.asarray(pv) != 0):
                        raise NotImplementedError(
                            "Pad with non-zero constant value is not "
                            "supported")
                if not hasattr(module, 'pads') and len(node.args) > 1:
                    module.pads = _get_parameter(
                        graph_module, node.args[1]).numpy().astype(
                            int).tolist()

            # Handle OnnxSplit / OnnxSplit13
            if isinstance(module, (OnnxSplit, OnnxSplit13)):
                result = _handle_onnx_split(
                    module, node, node_values, graph_module, node_shapes)
                if result is not None:
                    node_values[node.name] = _SplitParts(result)
                    continue

            # Exact shape-aware ReduceSum/ReduceMean on flat sets;
            # ImageStar/ImageZono and non-affine reduces (max/min/prod)
            # fall through to the dispatcher
            if isinstance(module, (OnnxReduceStaticAxes,
                                   OnnxReduceSumStaticAxes)):
                result_sets = _handle_onnx_reduce_flat(
                    module, node, node_values, node_shapes)
                if result_sets is not None:
                    node_values[node.name] = result_sets
                    continue

            # Shape-aware Softmax on flat sets: the attention softmax is a
            # batched (..., L, L) softmax over one axis, routed to the sound
            # correlated row bound. ImageStar / global-(1,N) softmax fall
            # through to the generic dispatcher.
            if (isinstance(module, nn.Softmax)
                    or module_type in ('OnnxSoftmaxV1V11', 'OnnxSoftmax')):
                result_sets = _handle_softmax_flat(
                    module, node, node_values, node_shapes, exact_at)
                if result_sets is not None:
                    node_values[node.name] = result_sets
                    continue

            # Pow(x, c): constant-exponent power. The exponent lives in
            # node.args[1], so it must be read here rather than in the
            # generic dispatcher.
            if module_type == 'OnnxPow':
                result_sets = _handle_onnx_pow(
                    module, node, node_values, graph_module, kwargs, node_shapes, exact_at)
                if result_sets is not None:
                    node_values[node.name] = result_sets
                    continue

            # Handle ONNX-specific operations
            if module_type == 'OnnxBinaryMathOperation':
                result_sets = _handle_onnx_binary_op(
                    module, node, node_values, graph_module, set_type,
                    node_shapes, lp_solver=kwargs.get('lp_solver'), exact_at=exact_at,
                )
                if result_sets is not None:
                    node_values[node.name] = result_sets
                    continue

            elif module_type == 'OnnxMatMul':
                result_sets = _handle_onnx_matmul(
                    module, node, node_values, graph_module, node_shapes, exact_at)
                if result_sets is not None:
                    node_values[node.name] = result_sets
                    continue

            # Standard PyTorch layer - use dispatcher
            if node.args and len(node.args) > 0:
                first_arg = node.args[0]
                if hasattr(first_arg, 'name') and first_arg.name in node_values:
                    input_sets_op = node_values[first_arg.name]
                    layer_kwargs = dict(kwargs)
                    if layer_bounds is not None and node.name in layer_bounds:
                        layer_kwargs['precomputed_bounds'] = layer_bounds[node.name]
                    else:
                        layer_kwargs.pop('precomputed_bounds', None)
                    # OnnxResize carries its scales/sizes as graph inputs
                    # (node.args[2]/[3]), not module attributes. Resolve the
                    # real constants here so the reach uses the model's actual
                    # scale factors instead of guessing them from a probe.
                    if module_type == 'OnnxResize':
                        _add_resize_scale_kwargs(graph_module, node, layer_kwargs)
                    if on_layer_input is not None:
                        on_layer_input(node.name, module, input_sets_op)
                    # The rule reads the tracked shape of its input tensor
                    # where the layer depends on it (the channels of a flat
                    # set under BatchNorm, the last axis under Linear).
                    layer_node, layer_options = _layer_call_inputs(
                        layer_kwargs, node_shapes.get(first_arg.name))
                    output_sets = run_rule(module, input_sets_op, node_method, node=layer_node, options=layer_options)
                    node_values[node.name] = output_sets

            # No silent skips: a call_module node that produced no sets is
            # refused. Constants carry no sets and are read via
            # _get_parameter.
            if node.name not in node_values and node.name not in const_names:
                raise NotImplementedError(
                    f"graph node {node.name!r} ({module_type}) was not "
                    f"handled by any reachability path"
                )

        elif node.op == 'call_function':
            # No silent skips here either (see the call_module guard): a
            # function node without a reach rule (operator.add, torch.cat,
            # torch.clamp, ...) must raise, or its consumers would compute on
            # the sets of whatever node ran before it.
            src_node = node.args[0] if node.args else node.kwargs.get('input')
            if node.target is operator.getitem:
                # A node with several outputs (a Split) stores one list of sets per output.
                src_val = (node_values.get(src_node.name)
                           if isinstance(src_node, fx.Node) else None)
                if len(node.args) >= 2 and isinstance(src_val, _SplitParts):
                    part = src_val[node.args[1]]
                    if part is None:
                        raise NotImplementedError(
                            f"graph node {node.name!r} reads output {node.args[1]} of "
                            f"{src_node.name!r}, a tensor with no entries")
                    node_values[node.name] = part
                elif (isinstance(src_node, fx.Node)
                        and src_node.name in shape_nodes):
                    shape_nodes.add(node.name)  # e.g. x.shape[0]
                elif node.name not in const_names:
                    raise NotImplementedError(
                        f"graph node {node.name!r} (getitem on "
                        f"{getattr(src_node, 'name', src_node)!r}) is not "
                        f"supported by reachability: the source is not a "
                        f"multi-output op")
            elif (node.target is getattr and len(node.args) >= 2
                    and node.args[1] == 'shape'
                    and isinstance(src_node, fx.Node)
                    and src_node.name in node_values):
                shape_nodes.add(node.name)  # x.shape
            elif _is_inference_identity_function(node):
                # Dropout traced in eval mode: the input passes through.
                input_sets_op = _resolve_set_input(
                    src_node, node, node_values, const_names)
                if input_sets_op is None:
                    continue  # constant subgraph
                node_values[node.name] = input_sets_op
            else:
                # Try to convert function to module equivalent
                equiv_module = _function_node_to_module(node)
                if equiv_module is not None:
                    input_sets_op = _resolve_set_input(
                        src_node, node, node_values, const_names)
                    if input_sets_op is None:
                        continue  # constant subgraph

                    layer_kwargs = dict(kwargs)
                    if layer_bounds is not None and node.name in layer_bounds:
                        layer_kwargs['precomputed_bounds'] = layer_bounds[node.name]
                    else:
                        layer_kwargs.pop('precomputed_bounds', None)

                    if on_layer_input is not None:
                        on_layer_input(node.name, equiv_module, input_sets_op)
                    layer_node, layer_options = _layer_call_inputs(layer_kwargs)
                    output_sets = run_rule(
                        equiv_module, input_sets_op,
                        node_method, node=layer_node, options=layer_options,
                    )
                    node_values[node.name] = output_sets

                elif node.name not in const_names:
                    raise NotImplementedError(
                        f"graph node {node.name!r} (call_function "
                        f"{_fx_target_name(node.target)}) is not supported "
                        f"by reachability")

        elif node.op == 'call_method':
            method_name = node.target  # e.g., 'flatten', 'view', 'reshape'
            first_arg = node.args[0] if node.args else None

            if method_name in ('size', 'dim') \
                    and isinstance(first_arg, fx.Node) \
                    and first_arg.name in node_values:
                shape_nodes.add(node.name)  # x.size(), x.size(0), x.dim()
                continue
            identity = _is_identity_method(node)
            if not identity and method_name not in ('flatten', 'view',
                                                    'reshape'):
                if node.name in const_names:
                    continue
                raise NotImplementedError(
                    f"graph node {node.name!r} (call_method "
                    f"{method_name!r}) is not supported by reachability")

            # Resolve input from first argument (the tensor/self)
            input_sets_op = _resolve_set_input(
                first_arg, node, node_values, const_names)
            if input_sets_op is None:
                continue  # constant subgraph

            if identity:
                # Copy, layout or float32/float64 cast: values unchanged.
                node_values[node.name] = input_sets_op

            elif method_name == 'flatten':
                start_dim = (
                    node.args[1]
                    if len(node.args) > 1
                    else node.kwargs.get('start_dim', 1)
                )
                end_dim = (
                    node.args[2]
                    if len(node.args) > 2
                    else node.kwargs.get('end_dim', -1)
                )
                equiv_module = nn.Flatten(
                    start_dim=start_dim, end_dim=end_dim,
                )

                layer_kwargs = dict(kwargs)
                layer_kwargs.pop('precomputed_bounds', None)
                layer_node, layer_options = _layer_call_inputs(layer_kwargs)
                output_sets = run_rule(
                    equiv_module, input_sets_op,
                    node_method, node=layer_node, options=layer_options,
                )
                node_values[node.name] = output_sets

            elif method_name in ('view', 'reshape'):
                shape_args = node.args[1:]
                if not shape_args:
                    # x.reshape(shape=...) and x.view(size=...)
                    keyword = 'shape' if method_name == 'reshape' else 'size'
                    if keyword not in node.kwargs:
                        raise NotImplementedError(
                            f"graph node {node.name!r} ({method_name}) has no target shape")
                    shape_args = (node.kwargs[keyword],)
                if (len(shape_args) == 1
                        and isinstance(
                            shape_args[0], (tuple, list),
                        )):
                    target_shape = tuple(shape_args[0])
                else:
                    target_shape = tuple(shape_args)
                # _handle_reshape strips the batch entry, so only that entry
                # may be a traced value (x.view(x.size(0), -1)).
                kept = target_shape[1:] if len(target_shape) >= 2 \
                    else target_shape
                if not all(isinstance(v, (int, np.integer)) for v in kept):
                    raise NotImplementedError(
                        f"graph node {node.name!r} ({method_name}) has a "
                        f"non-constant target shape {target_shape}")
                force_flat = not _reshape_feeds_spatial(node, graph_module)
                result_sets = _handle_reshape(
                    input_sets_op, target_shape, force_flat=force_flat)
                node_values[node.name] = result_sets

        elif node.op == 'output':
            # Output node - extract final result. It must name a node that
            # produced sets; anything else would return stale sets.
            output_node = node.args[0] if node.args else None
            if isinstance(output_node, (tuple, list)) \
                    and len(output_node) == 1:
                output_node = output_node[0]
            if not (isinstance(output_node, fx.Node)
                    and output_node.name in node_values):
                raise NotImplementedError(
                    f"graph output {output_node!r} has no reachable sets "
                    f"(multiple outputs or an unsupported output node)")
            return node_values[output_node.name]

    raise NotImplementedError("the graph has no output node")


def _resolve_set_input(arg: Any, node: fx.Node,
                       node_values: Dict[str, List],
                       const_names: set) -> Optional[List]:
    """Sets that ``arg`` feeds into ``node``, or None if ``node`` belongs
    to a constant subgraph (its consumers fold it via _const_eval).

    Raises instead of falling back to the most recently computed sets: an
    input that produced no sets (an unsupported upstream op) would
    otherwise be replaced by an unrelated node's sets.
    """
    if isinstance(arg, fx.Node) and arg.name in node_values:
        return node_values[arg.name]
    if node.name in const_names:
        return None
    raise NotImplementedError(
        f"graph node {node.name!r} ({node.op} "
        f"{_fx_target_name(node.target)}): its input "
        f"{getattr(arg, 'name', arg)!r} has no reachable sets (an "
        f"unsupported upstream op?)")


def _fx_target_name(target: Any) -> str:
    """Readable name of an fx node target, for error messages."""
    if isinstance(target, str):
        return target
    return getattr(target, '__name__', repr(target))


# Dropout functions, with the keyword, position and default of their
# training flag. Traced in eval mode (``training=self.training``) the flag is
# the literal False and the function returns its input unchanged.
_DROPOUT_FUNCTIONS = {
    F.dropout: ('training', 2, True),
    F.dropout1d: ('training', 2, True),
    F.dropout2d: ('training', 2, True),
    F.dropout3d: ('training', 2, True),
    F.alpha_dropout: ('training', 2, False),
    F.feature_alpha_dropout: ('training', 2, False),
    torch.dropout: ('train', 2, None),
    torch.alpha_dropout: ('train', 2, None),
    torch.feature_dropout: ('train', 2, None),
    torch.feature_alpha_dropout: ('train', 2, None),
}


def _is_inference_identity_function(node: fx.Node) -> bool:
    """Is ``node`` a dropout call whose training flag is literally False?
    With the flag True (or traced as a value) dropout is random, so the
    node is not treated as the identity."""
    try:
        spec = _DROPOUT_FUNCTIONS.get(node.target)
    except TypeError:  # unhashable target
        return False
    if spec is None:
        return False
    key, pos, default = spec
    if key in node.kwargs:
        flag = node.kwargs[key]
    elif len(node.args) > pos:
        flag = node.args[pos]
    else:
        flag = default
    return flag is False


def _is_identity_method(node: fx.Node) -> bool:
    """Is ``node`` a tensor method that returns its input's values?

    Covers copies and layout (``clone``, ``detach``, ``contiguous``) and
    casts between float32 and float64 (``float``, ``double``, ``to`` or
    ``type`` with a dtype only); reachability already treats the network's
    floating-point arithmetic as real arithmetic. Casts to other dtypes and
    device moves are not included.
    """
    args, kwargs = node.args[1:], dict(node.kwargs)
    kwargs.pop('memory_format', None)
    if node.target in ('clone', 'detach', 'contiguous', 'float', 'double'):
        return not args and not kwargs
    if node.target in ('to', 'type'):
        kwargs.pop('non_blocking', None)
        kwargs.pop('copy', None)
        dtypes = list(args)
        if 'dtype' in kwargs:
            dtypes.append(kwargs.pop('dtype'))
        return (not kwargs and len(dtypes) == 1
                and isinstance(dtypes[0], torch.dtype)
                and dtypes[0] in (torch.float32, torch.float64))
    return False


class _SplitParts(list):
    """What a node with several outputs produced: one list of sets per
    output, or None for an output with no entries. Only a getitem node
    reads it."""


class _NodeValues(dict):
    """The sets of every node walked so far, by node name.

    Indexing gives the sets of a node and refuses a node with several
    outputs: its user must pick one of them through a getitem node. get()
    gives the stored value as it is.
    """

    def __getitem__(self, name: str) -> List:
        value = super().__getitem__(name)
        if isinstance(value, _SplitParts):
            raise NotImplementedError(
                f"graph node {name!r} has {len(value)} outputs, and its user does not pick "
                f"one of them")
        return value


def _constant_node_names(graph_module: fx.GraphModule) -> set:
    """Names of nodes whose values depend on NO placeholder — constant
    subgraphs (weights, shapes, constant arithmetic). They carry no set
    semantics: consumers fold them via _const_eval."""
    const = set()
    for n in graph_module.graph.nodes:
        if n.op == 'placeholder' or n.op == 'output':
            continue
        if n.op == 'get_attr':
            const.add(n.name)
            continue
        # all_input_nodes includes nodes nested in list/tuple arguments
        # (torch.cat((x, y))); scanning only the top-level args would call
        # such a node constant.
        deps = n.all_input_nodes
        if all(d.name in const or d.op == 'get_attr' for d in deps) \
                and n.op in ('call_module', 'call_function', 'call_method'):
            const.add(n.name)
    return const


def _graph_joins_branches(graph_module: fx.GraphModule,
                          const_names: set) -> bool:
    """Does some node take the sets of two or more different nodes?

    Only such a node (Add, Sub, Mul, Div, Concat, set-by-set MatMul) pairs
    the predicate systems of two set lists; in a graph without one the
    systems are never compared. Constants and tensor-shape values
    (``x.size()``, ``x.shape`` and their items) do not count.
    """
    shape_like = set()
    for n in graph_module.graph.nodes:
        if n.op == 'call_method' and n.target in ('size', 'dim'):
            shape_like.add(n.name)
            continue
        if n.op == 'call_function' and n.args:
            src = n.args[0]
            if (n.target is getattr and len(n.args) >= 2
                    and n.args[1] == 'shape'):
                shape_like.add(n.name)
                continue
            if (n.target is operator.getitem and isinstance(src, fx.Node)
                    and src.name in shape_like):
                shape_like.add(n.name)
                continue
        if n.op in ('placeholder', 'get_attr', 'output') \
                or n.name in const_names:
            continue
        sources = {d.name for d in n.all_input_nodes
                   if d.op != 'get_attr' and d.name not in const_names
                   and d.name not in shape_like}
        if len(sources) > 1:
            return True
    return False


def _is_empty_result(value: Any) -> bool:
    """Is the stored value of a node an empty list of sets, or the outputs
    of a node with several outputs, every one of them an empty list?"""
    if isinstance(value, _SplitParts):
        return all(part is not None and len(part) == 0 for part in value)
    return isinstance(value, list) and len(value) == 0


def _node_sets(value: Any) -> List:
    """The sets a node value holds: a list of sets, or a list of set lists
    (a multi-output op such as Split); nothing for any other value."""
    if not isinstance(value, list):
        return []
    out = []
    for v in value:
        if isinstance(v, list):
            out.extend(v)
        elif v is not None:
            out.append(v)
    return out


def _tag_new_predicates(node: fx.Node, node_values: Dict[str, List]) -> None:
    """Give the predicate variables that ``node`` introduced an identity of
    their own, in place in ``node_values``.

    The ops that pair two set lists (:func:`_same_predicate_system`,
    :func:`_lineage_groups`) read identical predicate systems as the same
    variables. That holds for variables that come from the same node, but
    two nodes can append variables with identical rows and bounds for
    different functions: a box-only variable (Sin and Cos over a range
    holding an extremum both give ``z in [-1, 1]``; an odd Pow across 0; a
    ReLU neuron kept whole within the LP pad of 0), or rows
    that do not pin the function (Round(x) and Floor(x + 0.5) both give
    ``z - x in [-1/2, 1/2]``). Sharing them made Sin(X) - Cos(X) a single
    point, a false UNSAT.

    A star of the node's output keeps its input's variables when its
    variable count and predicate box equal those of an input star (an
    affine map, an exact split's added rows, a pass-through). Every other
    star (the node appended variables, joined two systems, or rebuilt the
    star) gets one more variable, unused, with the box ``[0, t]`` for a tag
    ``t`` unique to this node (:func:`n2v.sets.star.fresh_predicate_tag`).
    The set is unchanged. The stars of one node share the tag, and the stars
    derived from them keep it in their system prefix, so they still pair
    with each other; stars of two different nodes never do. A node whose
    output only feeds the graph output is left as it is.
    """
    out = node_values.get(node.name)
    if out is None or node.op == 'placeholder' or not node.users \
            or all(u.op == 'output' for u in node.users):
        return

    def _key(s):
        return (int(s.nVar),) + tuple(
            None if p is None
            else np.asarray(p, dtype=np.float64).tobytes()
            for p in (s.predicate_lb, s.predicate_ub))

    kept = {_key(s)
            for d in node.all_input_nodes
            for s in _node_sets(node_values.get(d.name))
            if isinstance(s, (Star, ImageStar))}

    def _is_new(s):
        return isinstance(s, (Star, ImageStar)) and _key(s) not in kept

    if not any(_is_new(s) for s in _node_sets(out)):
        return
    tag = fresh_predicate_tag()

    def _tagged(s):
        return _with_tag_variable(s, tag) if _is_new(s) else s

    tagged = [[_tagged(x) for x in v] if isinstance(v, list) else _tagged(v)
              for v in out]
    node_values[node.name] = _SplitParts(tagged) if isinstance(out, _SplitParts) else tagged


def _with_tag_variable(s: Union[Star, ImageStar], tag: float):
    """``s`` with one more predicate variable, last, that no basis vector
    uses, bounded to ``[0, tag]``: the same set, over a system that holds
    ``tag``. The bounds go in the predicate box, and also in two rows when
    ``s`` has no complete predicate box.
    """
    n = int(s.nVar)
    V = np.concatenate([s.V, np.zeros(s.V.shape[:-1] + (1,))], axis=-1)
    C = np.asarray(s.C, dtype=np.float64)
    if C.ndim != 2 or C.shape[1] != n:
        C = C.reshape(-1, n) if C.size else np.zeros((0, n))
    d = np.asarray(s.d, dtype=np.float64).reshape(-1, 1)
    C = np.hstack([C, np.zeros((C.shape[0], 1))])
    plb, pub = s.predicate_lb, s.predicate_ub
    if plb is None or pub is None:
        rows = np.zeros((2, n + 1))
        rows[0, n], rows[1, n] = -1.0, 1.0
        C = np.vstack([C, rows])
        d = np.vstack([d, [[0.0], [tag]]])
    if plb is not None:
        plb = np.vstack([np.asarray(plb, dtype=np.float64).reshape(-1, 1),
                         [[0.0]]])
    if pub is not None:
        pub = np.vstack([np.asarray(pub, dtype=np.float64).reshape(-1, 1),
                         [[tag]]])
    if isinstance(s, ImageStar):
        out = ImageStar(V, C, d, plb, pub)
    else:
        out = Star(V, C, d, plb, pub)
    out.state_lb, out.state_ub = s.state_lb, s.state_ub
    out.rounding_radius = s.rounding_radius.copy()
    return out


class _ShapeRecorder(fx.Interpreter):
    """Runs a graph module and records the shape of every tensor-valued
    node. Unlike torch.fx ShapeProp it neither prints a traceback when the
    forward fails (failing candidate inputs are expected, see
    :func:`_propagate_shapes`) nor writes into ``node.meta``."""

    def __init__(self, module: fx.GraphModule):
        super().__init__(module)
        self.shapes: Dict[str, Tuple[int, ...]] = {}

    def run_node(self, n: fx.Node) -> Any:
        result = super().run_node(n)
        if isinstance(result, torch.Tensor):
            self.shapes[n.name] = tuple(int(x) for x in result.shape)
        return result


def _entry_count(input_set) -> int:
    """The number of entries of the tensor a set stands for."""
    if isinstance(input_set, (ImageStar, ImageZono)):
        return input_set.height * input_set.width * input_set.num_channels
    return int(input_set.dim)


def _declared_input_shape(declared: Tuple, input_set, input_shape) -> Tuple[int, ...]:
    """The shape of the tensor an input set stands for on a model loaded
    from ONNX: the shape the file declares. An open axis (None) takes the
    caller's ``input_shape`` when that is given and 1 otherwise.
    ``input_shape`` may leave out a first axis that is open or 1.

    Raises:
        ValueError: ``input_shape`` does not fit the declared shape, or the
            set does not have as many entries as the shape.
    """
    def filled(given, wanted):
        """`given` with each entry that is not positive (an axis the caller
        leaves open) taken from `wanted`; None when the two do not fit."""
        if len(given) != len(wanted):
            return None
        shape = tuple((w or 1) if g <= 0 else g for g, w in zip(given, wanted))
        return shape if all(w is None or w == s for s, w in zip(shape, wanted)) else None

    if input_shape is None:
        shape = tuple(1 if d is None else d for d in declared)
    else:
        given = tuple(int(d) for d in input_shape)
        shape = filled(given, declared)
        if shape is None and declared and declared[0] in (None, 1):
            rest = filled(given, declared[1:])
            shape = None if rest is None else (1, *rest)
        if shape is None:
            raise ValueError(
                f"input_shape={given} does not fit the input {tuple(declared)} that the ONNX "
                f"file declares")
    entries = _entry_count(input_set)
    if entries != int(np.prod(shape)):
        raise ValueError(
            f"the input set has {entries} entries and the input {shape} of the ONNX file has "
            f"{int(np.prod(shape))}"
            + ("" if input_shape is not None or None not in declared
               else "; give input_shape for the open axes"))
    return shape


def _propagate_shapes(graph_module: fx.GraphModule, input_sets: List,
                      input_shape=None) -> Dict[str, Tuple[int, ...]]:
    """Tensor shape of every fx node, from one forward on a dummy input.

    Runs the model's REAL forward on a dummy input — a wrong dummy shape
    crashes the forward and we return {} (consumers then raise when
    they need a shape). A model loaded from ONNX states its input shape
    (meta['onnx_input_shape']), which is the dummy's shape. For any other
    model ``input_shape`` is the batch-stripped model input shape, with a
    heuristic fallback otherwise.

    Raises:
        ValueError: An ``input_shape`` with another number of entries than
            the input set; on a model loaded from ONNX, an ``input_shape``
            or an input set that does not fit the input the file declares.
    """
    declared = getattr(graph_module, 'meta', {}).get('onnx_input_shape')
    declared_shape = (None if declared is None
                      else _declared_input_shape(declared, input_sets[0], input_shape))
    if declared is None and input_shape is not None:
        given = tuple(int(d) for d in input_shape)
        if all(d > 0 for d in given) and int(np.prod(given)) != _entry_count(input_sets[0]):
            raise ValueError(
                f"input_shape={given} has {int(np.prod(given))} entries and the input set has "
                f"{_entry_count(input_sets[0])}")
    try:
        # Candidate dummy shapes, tried in order. The batch-prefixed form is
        # tried first (the common case: ``input_shape`` is batch-stripped, so
        # the model wants the batch back). A rank-1-native model — e.g. one
        # packing a flattened image plus spec params into a single vector and
        # slicing axis 0 to split them — has NO batch dim, so the prefixed
        # forward crashes; the un-prefixed candidate is the correct fallback.
        if declared_shape is not None:
            candidates = [declared_shape]
        elif input_shape is not None:
            stripped = tuple(int(d) for d in input_shape)
            candidates = [(1, *stripped), stripped]
        else:
            s0 = input_sets[0]
            if isinstance(s0, (ImageStar, ImageZono)):
                candidates = [(1, s0.num_channels, s0.height, s0.width)]
            else:
                candidates = [(1, int(s0.dim)), (int(s0.dim),)]
        # The dummy must match the model's floating dtype (a float64 ONNX
        # model rejects a float32 input).
        dtype = next((t.dtype for t in itertools.chain(
            graph_module.parameters(), graph_module.buffers())
            if t.is_floating_point()), torch.float32)
        dtypes = [dtype] if dtype == torch.float32 else [dtype, torch.float32]
        # The forward runs on a copy: some converted modules write what
        # they resolve at a call into themselves, and the caller's model
        # must come back as it was given.
        scratch = copy.deepcopy(graph_module)
        for dtype, dummy_shape in itertools.product(dtypes, candidates):
            dummy = torch.zeros(dummy_shape, dtype=dtype)
            recorder = _ShapeRecorder(scratch)
            try:
                with torch.no_grad():
                    recorder.run(dummy)
            except Exception:  # noqa: BLE001 — try the next candidate shape
                if declared_shape is not None and dtype == dtypes[-1]:
                    # The declared shape is the right one: the shapes reached
                    # before the node whose forward raised stay on record.
                    return recorder.shapes
                continue
            return recorder.shapes
        return {}
    except Exception:  # noqa: BLE001 — absence is handled loudly downstream
        return {}


def _handle_onnx_reduce_flat(
    module: Any,
    node: Any,
    node_values: Dict[str, List],
    node_shapes: Optional[Dict[str, Tuple[int, ...]]],
) -> Optional[List]:
    """
    Exact shape-aware ReduceSum/ReduceMean on flat sets.

    Summation over axes is the affine map A with A[j, i] = 1 exactly
    when flat input position i collapses onto flat output position j
    (mean divides by the reduced count). keepdims only changes shape
    metadata, not the flat element order, so the same map serves both.

    Returns None (fall through to the dispatcher) for ImageStar/
    ImageZono inputs, missing shape metadata, or non-affine reduce ops.
    """
    first_arg = node.args[0] if node.args else None
    if not (hasattr(first_arg, 'name') and first_arg.name in node_values):
        return None
    input_sets = node_values[first_arg.name]
    # An image set is excluded: its rows are in HWC order, and the reduction
    # matrix below assumes the tensor's row-major (CHW) order.
    if (not input_sets
            or isinstance(input_sets[0], (ImageStar, ImageZono))
            or not isinstance(input_sets[0], (Star, Zono, Box))):
        return None
    in_shape = (node_shapes or {}).get(first_arg.name)
    if in_shape is None or len(in_shape) == 0:
        return None

    if isinstance(module, OnnxReduceSumStaticAxes):
        op = 'ReduceSum'
        axes = module._axes
        if (axes is None or len(axes) == 0) \
                and getattr(module, '_noop_with_empty_axes', 0):
            return list(input_sets)
    elif isinstance(module, OnnxReduceStaticAxes):
        op = module.operation_type
        axes = module.axes
    else:
        return None
    if op not in ('ReduceSum', 'ReduceMean'):
        return None

    rank = len(in_shape)
    if axes is None or len(axes) == 0:
        axes = list(range(rank))
    axes = sorted({int(a) % rank for a in axes})
    size = int(np.prod(in_shape))
    if size != input_sets[0].dim:
        raise ValueError(
            f"shape metadata for {first_arg.name!r} says {tuple(in_shape)} "
            f"({size} elements) but the set has dim {input_sets[0].dim} — "
            f"an upstream op mis-sized its output")

    kept_shape = tuple(1 if i in axes else s for i, s in enumerate(in_shape))
    coords = list(np.indices(in_shape))
    for ax in axes:
        coords[ax] = np.zeros_like(coords[ax])
    out_pos = np.ravel_multi_index(coords, kept_shape).flatten()
    out_size = int(np.prod(kept_shape))
    A = np.zeros((out_size, size), dtype=np.float64)
    A[out_pos, np.arange(size)] = 1.0
    if op == 'ReduceMean':
        A /= float(np.prod([in_shape[i] for i in axes]))
    return [s.affine_map(A) for s in input_sets]


def _select_rows(input_sets: List, rows: np.ndarray, expected_size: int) -> List:
    """
    The sets with their entries selected by an index array (rows may repeat
    an entry). A selection copies numbers, so each set keeps its predicate
    system, and each entry keeps the rounding radius it had.

    Raises:
        ValueError: A set whose number of entries is not expected_size: the
            tracked shape is not that of this set.
        NotImplementedError: A set type with no selection.
    """
    output = []
    for s in input_sets:
        if isinstance(s, ImageStar):
            s = _reshape_imagestar(s, (s.height * s.width * s.num_channels,))
        if isinstance(s, ImageZono):
            s = _reshape_imagezono(s, (s.height * s.width * s.num_channels,))
        dim = s.dim
        if dim != expected_size:
            raise ValueError(
                f"shape metadata says {expected_size} elements but the set "
                f"has dim {dim} — refusing to apply index selection"
            )
        if isinstance(s, Star):
            output.append(Star._trusted(
                s.V[rows, :], s.C, s.d, s.predicate_lb, s.predicate_ub,
                rounding_radius=s.rounding_radius[rows], token=s.token))
        elif isinstance(s, Zono):
            output.append(Zono._trusted(s.c[rows, :], s.V[rows, :],
                                        rounding_radius=s.rounding_radius[rows]))
        elif isinstance(s, Box):
            output.append(Box(s.lb[rows, :], s.ub[rows, :]))
        else:
            raise NotImplementedError(
                f"index selection not supported for {type(s).__name__}")
    return output


def _handle_onnx_gather(module, node, node_values, graph_module,
                        node_shapes) -> Optional[List]:
    """ONNX Gather with CONSTANT indices = exact row selection."""
    if len(node.args) != 2:
        return None
    data_node, idx_node = node.args
    if not (hasattr(data_node, 'name') and data_node.name in node_values):
        return None
    try:
        indices = _get_parameter(graph_module, idx_node).numpy().astype(np.int64)
    except Exception:  # noqa: BLE001
        raise NotImplementedError(
            "Gather with non-constant indices is not supported")
    in_shape = node_shapes.get(data_node.name)
    if in_shape is None:
        raise NotImplementedError(
            "Gather requires tensor-shape tracking (ShapeProp could not "
            "annotate this model)")
    axis = int(getattr(module, '_axis', 0)) % len(in_shape)
    size = int(np.prod(in_shape))
    rows = np.take(np.arange(size).reshape(in_shape), indices,
                   axis=axis).flatten()
    return _select_rows(node_values[data_node.name], rows, size)


def _handle_onnx_transpose_flat(module, node, node_values,
                                node_shapes) -> Optional[List]:
    """Shape-aware transpose for FLAT sets (ImageStar/ImageZono are
    handled exactly in the dispatcher): with the tensor shape known, an
    axis permutation is an exact row permutation."""
    data_node = node.args[0]
    if not (hasattr(data_node, 'name') and data_node.name in node_values):
        return None
    input_sets = node_values[data_node.name]
    if input_sets and isinstance(input_sets[0], (ImageStar, ImageZono)):
        return None  # dispatcher path is exact for these
    in_shape = node_shapes.get(data_node.name)
    if in_shape is None:
        return None  # dispatcher's loud guards take over
    perm = module.perm
    if perm is None:
        perm = list(range(len(in_shape)))[::-1]
    perm = [int(p) for p in perm]
    size = int(np.prod(in_shape))
    rows = np.transpose(np.arange(size).reshape(in_shape), perm).flatten()
    return _select_rows(input_sets, rows, size)


def _get_parameter(graph_module: fx.GraphModule, node: Any) -> torch.Tensor:
    """Extract a constant tensor from a get_attr node, an OnnxConstant
    call_module, or a constant SUBGRAPH (ops applied only to constants,
    e.g. Transpose of a weight) — folded recursively."""
    return _const_eval(graph_module, node, {})


def _refuse_reads_after_inplace(graph_module: fx.GraphModule) -> None:
    """Refuse a graph in which a tensor is read after an in-place call
    changed it.

    An in-place call (a module or a function with inplace=True, a tensor
    method whose name ends in one underscore) writes its result into its
    input, so a later node that reads that input sees the result. The walk
    keeps one set per node and would hand the later reader the set from
    before the call: the set of another network.

    Raises:
        NotImplementedError: The first such call, with its later readers.
    """
    order = {node: k for k, node in enumerate(graph_module.graph.nodes)}
    modules = dict(graph_module.named_modules())
    for node in graph_module.graph.nodes:
        if node.op == 'call_module':
            inplace = getattr(modules.get(node.target), 'inplace', False) is True
        elif node.op == 'call_function':
            inplace = node.kwargs.get('inplace', False) is True
        else:
            inplace = (node.op == 'call_method' and node.target.endswith('_')
                       and not node.target.endswith('__'))
        source = node.args[0] if node.args else None
        if not inplace or not isinstance(source, fx.Node):
            continue
        later = [user.name for user in source.users if order[user] > order[node]]
        if later:
            raise NotImplementedError(
                f"graph node {node.name!r} changes its input {source.name!r} in place, and "
                f"{', '.join(repr(name) for name in later)} read{'s' if len(later) == 1 else ''} "
                f"that input afterwards; reachability follows one value per node, so make the "
                f"call out of place (inplace=False)")


def _layer_call_inputs(layer_kwargs: dict,
                       shape: Optional[Tuple[int, ...]] = None) -> Tuple[NodeInputs, RuleOptions]:
    """The node inputs and the rule options of a reach_layer call, from the
    keywords of the walk: the bounds of the bounds pass, the two constants
    of a Resize and the tracked shape of the input tensor (when given)
    describe the node; the options of the run go to the rules."""
    constants = {name: layer_kwargs[key] for name, key in (('sizes', 'resize_sizes'), ('scales', 'resize_scales'))
                 if layer_kwargs.get(key) is not None}
    node = NodeInputs(constants=constants, bounds=layer_kwargs.get('precomputed_bounds'),
                      shapes=() if shape is None else (tuple(int(v) for v in shape),),
                      dtype=layer_kwargs.get('network_dtype'))
    options = RuleOptions(**{name: layer_kwargs[name] for name in (
        'lp_solver', 'parallel', 'n_workers', 'relax_factor', 'relax_method', 'solver', 'verbose',
    ) if name in layer_kwargs})
    return node, options


def _add_resize_scale_kwargs(graph_module: fx.GraphModule, node: Any,
                             layer_kwargs: dict) -> None:
    """Resolve an OnnxResize node's scales/sizes constants from the graph
    and stash them in ``layer_kwargs`` as ``resize_scales`` / ``resize_sizes``
    for the upsample reach op.

    onnx2torch's OnnxResize takes (x, roi, scales[, sizes]) as forward
    inputs, so the factors live in node.args, not the module. Resolving
    them here lets the reach use the model's real scale factors instead of
    probing the bare module (which cannot recover them). Empty/absent
    inputs are skipped; anything non-constant is left for the op to error on.
    """
    def _maybe_const(arg):
        if arg is None or not hasattr(arg, 'op'):
            return None
        try:
            tensor = _get_parameter(graph_module, arg)
        except Exception:  # noqa: BLE001 — non-constant: let the op handle it
            return None
        return tensor if tensor.numel() > 0 else None

    args = node.args
    if len(args) > 2:
        scales = _maybe_const(args[2])
        if scales is not None:
            layer_kwargs['resize_scales'] = scales.flatten().tolist()
    if len(args) > 3:
        sizes = _maybe_const(args[3])
        if sizes is not None:
            layer_kwargs['resize_sizes'] = [int(v) for v in sizes.flatten().tolist()]


def _const_eval(graph_module: fx.GraphModule, node: Any, memo: dict) -> torch.Tensor:
    """Value of a constant node, folded with torch (see _get_parameter). The
    node of a multi-output op (e.g. Split) evaluates to a tuple of tensors,
    which its getitem consumers index."""
    if not hasattr(node, 'op'):
        return torch.tensor(node)  # literal arg
    if node.name in memo:
        return memo[node.name]
    if node.op == 'get_attr':
        obj = graph_module
        for attr in node.target.split('.'):
            obj = getattr(obj, attr)
        result = obj.detach().cpu()
    elif node.op == 'call_module':
        module = dict(graph_module.named_modules()).get(node.target)
        if module is not None and hasattr(module, 'value'):
            result = module.value.detach().cpu()
        elif module is not None:
            args = [_const_eval(graph_module, a, memo) for a in node.args]
            with torch.no_grad():
                result = module(*args)
            # A multi-output module (e.g. Split) returns a tuple of tensors,
            # which its getitem consumers index; keep it as a tuple.
            result = (_detach_outputs(result)
                      if isinstance(result, (tuple, list))
                      else result.detach().cpu())
        else:
            raise ValueError(f"not a constant subgraph: {node.name}")
    elif node.op == 'call_function':
        args = [_const_eval(graph_module, a, memo) for a in node.args]
        with torch.no_grad():
            result = node.target(*args, **node.kwargs)
        if isinstance(result, torch.Tensor):
            result = result.detach().cpu()
        elif (isinstance(result, (tuple, list)) and result
                and all(isinstance(r, torch.Tensor) for r in result)):
            result = _detach_outputs(result)  # e.g. torch.split
        else:
            result = torch.tensor(result)
    else:
        raise ValueError(f"not a constant node: {node.name} ({node.op})")
    memo[node.name] = result
    return result


def _detach_outputs(outputs) -> tuple:
    """The outputs of a multi-output op on constants, detached and on the
    CPU. The tuple is what _const_eval returns for the op's own node; a
    caller that needs a tensor from it fails on the missing tensor methods
    instead of reading the wrong value."""
    return tuple(t.detach().cpu() for t in outputs)


def _handle_reshape(input_sets: List, target_shape: tuple,
                    force_flat: bool = False) -> List:
    """
    Reshape sets to a new shape.

    Handles ONNX Reshape operations by reordering the V matrix.
    ONNX uses NCHW format; ImageStar stores HWC internally.

    Args:
        input_sets: List of input sets
        target_shape: Target shape tuple from ONNX (includes batch dim)
        force_flat: keep an already-flat set flat even for a 3-D target
            (non-image reshape, e.g. the transformer head-split). The caller
            sets this when the reshape does not feed a spatial (conv/pool)
            consumer; a reshape preserves ONNX row-major order, so staying
            flat is exact and avoids the CHW->HWC image reinterpretation.

    Returns:
        List of reshaped sets
    """
    output_sets = []

    # Strip batch dimension from target shape
    if len(target_shape) >= 2:
        spatial_shape = target_shape[1:]  # Remove batch dim
    else:
        spatial_shape = target_shape

    for s in input_sets:
        if isinstance(s, ImageStar):
            output_sets.append(_reshape_imagestar(s, spatial_shape))
        elif isinstance(s, ImageZono):
            output_sets.append(_reshape_imagezono(s, spatial_shape))
        elif isinstance(s, Star):
            output_sets.append(_reshape_star(s, spatial_shape, force_flat))
        elif isinstance(s, Zono):
            output_sets.append(_reshape_zono(s, spatial_shape, force_flat))
        elif isinstance(s, Box):
            output_sets.append(_reshape_box(s, spatial_shape))
        else:
            # For Hexatope/Octatope, reshape is just reinterpretation
            output_sets.append(s)

    return output_sets


# Module types that consume a spatial (N, C, H, W) layout and therefore
# require a reshape's flat output to be materialized as an ImageStar.
_SPATIAL_CONSUMERS = frozenset({
    'Conv1d', 'Conv2d', 'Conv3d', 'OnnxConv',
    'ConvTranspose1d', 'ConvTranspose2d', 'ConvTranspose3d',
    'MaxPool1d', 'MaxPool2d', 'MaxPool3d', 'OnnxMaxPool',
    'AvgPool1d', 'AvgPool2d', 'AvgPool3d', 'OnnxAveragePool',
    'AdaptiveAvgPool2d', 'OnnxGlobalAveragePool',
    'OnnxGlobalAveragePoolWithKnownInputShape',
})
# Pass-through ops that preserve spatial layout and may sit between a reshape
# and its spatial consumer (so the forward walk must look past them). Erring
# toward "keep flat" is soundness-safe (an actual conv reached with a flat set
# raises loudly), so only well-understood layout-preserving ops are listed.
_SPATIAL_PASSTHROUGH = frozenset({
    'ReLU', 'ReLU6', 'LeakyReLU', 'Sigmoid', 'Tanh', 'GELU', 'ELU',
    'BatchNorm1d', 'BatchNorm2d', 'BatchNorm3d', 'Dropout', 'Dropout2d', 'Identity',
    'ZeroPad2d', 'ConstantPad2d',
    'OnnxBinaryMathOperation', 'OnnxClip', 'OnnxPadStatic', 'OnnxPadDynamic',
    # Layout-permuting/reshaping ops that can sit between a reshape and a conv
    # (e.g. the common Reshape -> Transpose(to NCHW) -> Conv export); the walk
    # must look past them to find the real spatial consumer.
    'OnnxTranspose', 'OnnxResize', 'OnnxSlice', 'OnnxSliceV9', 'OnnxGather',
})


def _reshape_feeds_spatial(node: Any, graph_module: fx.GraphModule) -> bool:
    """True if a Reshape's output flows into a spatial op (conv/pool), so it
    must be materialized as an ImageStar.

    A forward walk over consumers looks past layout-preserving pass-throughs
    (activations, batchnorm, elementwise). Reaching a conv/pool returns True;
    a layout-defining op (MatMul/Transpose/Gemm/Linear/Reshape/Softmax/...)
    ends that branch as non-spatial. Defaults to False (keep flat) -- the
    ONNX-correct, transformer-safe behavior -- when no spatial consumer is
    found; an actual conv reached with a flat set raises a clear error rather
    than silently mis-laying out.
    """
    seen = set()
    stack = list(node.users)
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        name = None
        if u.op == 'call_module':
            try:
                name = type(graph_module.get_submodule(u.target)).__name__
            except AttributeError:
                name = None
        if name in _SPATIAL_CONSUMERS:
            return True
        # Walk past pass-through layers and raw function/method nodes
        # (flatten/getitem/etc.); stop at layout-defining modules.
        if name in _SPATIAL_PASSTHROUGH or u.op in (
                'call_function', 'call_method'):
            stack.extend(u.users)
    return False


def _resolve_shape(shape: Tuple[int, ...], total_size: int) -> Tuple[int, ...]:
    """Resolve -1 in a shape tuple given total element count."""
    if -1 not in shape:
        return shape
    known = 1
    neg_idx = -1
    for i, s in enumerate(shape):
        if s == -1:
            neg_idx = i
        else:
            known *= s
    resolved = list(shape)
    resolved[neg_idx] = total_size // known
    return tuple(resolved)


def _reshape_imagestar(star: 'ImageStar', spatial_shape: Tuple[int, ...]) -> Union['Star', 'ImageStar']:
    """
    Reshape ImageStar. ONNX target is in CHW format.

    If result is flat (1D), return plain Star.
    If result is spatial (3D like C,H,W), return ImageStar.
    """
    V = star.V  # (H, W, C, nVar+1)
    h, w, c, n_cols = V.shape
    total = h * w * c

    resolved = _resolve_shape(spatial_shape, total)

    # Transpose V from HWC to CHW for ONNX compatibility
    V_chw = np.transpose(V, (2, 0, 1, 3))  # (C, H, W, nVar+1)
    V_flat = V_chw.reshape(total, n_cols)   # (C*H*W, nVar+1)
    # A reshape moves entries: each keeps its rounding radius, and the set
    # keeps its predicate system and token.
    radius = np.transpose(star.rounding_radius, (2, 0, 1)).reshape(-1)

    if len(resolved) == 1 or (len(resolved) == 1 and resolved[0] == total):
        # Flat output -> plain Star
        return Star._trusted(V_flat, star.C, star.d, star.predicate_lb, star.predicate_ub,
                             rounding_radius=radius, token=star.token)

    if len(resolved) == 3:
        # 3D output (C, H', W') -> ImageStar
        c_out, h_out, w_out = resolved
        V_chw_new = V_flat.reshape(c_out, h_out, w_out, n_cols)
        V_hwc = np.ascontiguousarray(
            np.transpose(V_chw_new, (1, 2, 0, 3)))  # (H', W', C, nVar+1)
        return ImageStar._trusted(
            V_hwc, star.C, star.d, star.predicate_lb, star.predicate_ub,
            rounding_radius=np.ascontiguousarray(
                radius.reshape(c_out, h_out, w_out).transpose(1, 2, 0)),
            token=star.token)

    # Default: flatten
    return Star._trusted(V_flat, star.C, star.d, star.predicate_lb, star.predicate_ub,
                         rounding_radius=radius, token=star.token)


def _reshape_imagezono(zono: 'ImageZono', spatial_shape: Tuple[int, ...]) -> Union['Zono', 'ImageZono']:
    """Reshape ImageZono. Returns plain Zono if flattened."""
    h, w, c_ch = zono.height, zono.width, zono.num_channels
    n_gen = zono.V.shape[1]
    total = h * w * c_ch

    resolved = _resolve_shape(spatial_shape, total)

    # Reshape center and generators to image format, then CHW
    c_img = zono.c.reshape(h, w, c_ch)
    V_img = zono.V.reshape(h, w, c_ch, n_gen)

    c_chw = np.transpose(c_img, (2, 0, 1))       # (C, H, W)
    V_chw = np.transpose(V_img, (2, 0, 1, 3))     # (C, H, W, n_gen)
    # Each entry keeps its rounding radius.
    radius = np.transpose(zono.rounding_radius, (2, 0, 1)).reshape(-1)

    c_flat = c_chw.reshape(-1, 1)
    V_flat = V_chw.reshape(-1, n_gen)

    if len(resolved) == 3:
        c_out, h_out, w_out = resolved
        c_new = c_flat.reshape(c_out, h_out, w_out).transpose(1, 2, 0).reshape(-1, 1)
        V_new = V_flat.reshape(c_out, h_out, w_out, n_gen).transpose(1, 2, 0, 3).reshape(-1, n_gen)
        return ImageZono._trusted(
            c_new, V_new, h_out, w_out, c_out,
            rounding_radius=np.ascontiguousarray(
                radius.reshape(c_out, h_out, w_out).transpose(1, 2, 0)))

    # Flat output
    return Zono._trusted(c_flat, V_flat, rounding_radius=radius)


def _reshape_star(star: 'Star', spatial_shape: Tuple[int, ...],
                  force_flat: bool = False) -> Union['Star', 'ImageStar']:
    """Reshape plain Star.

    Flat-Star rows are in ONNX (CHW-flattened) order — the invariant
    established by :func:`_reshape_imagestar`'s flatten branch. A 3-D
    target ``(C, H, W)`` therefore produces an ImageStar by the exact
    inverse permutation (CHW -> internal HWC storage). A reshape is a
    bijection on tensor entries, so permuting V's rows is exact:
    ``x = c + V·a`` implies ``reshape(x) = reshape(c) + reshape(V)·a``;
    constraints are untouched.

    1-D targets are the identity on a flat vector (no-op). 2-D targets
    are reinterpretation-only and stay a validated no-op (no spatial
    consumer exists for 2-D star layouts).

    ``force_flat`` keeps the set flat even for a 3-D target. This is for
    non-image reshapes such as the transformer head-split
    ``(tokens, heads, dim_head)``, which must NOT be reinterpreted as a
    ``(C, H, W)`` image (the CHW->HWC permutation would corrupt the layout
    for the downstream attention matmuls). The caller sets it when the
    reshape does not feed a spatial (conv/pool) consumer; a reshape preserves
    ONNX row-major order, so staying flat is exact.
    """
    total = star.dim
    resolved = _resolve_shape(spatial_shape, total)
    product = 1
    for s in resolved:
        product *= s
    if product != total:
        raise ValueError(
            f"Cannot reshape Star of dim {total} to shape {resolved}"
        )

    if len(resolved) == 3 and not force_flat:
        c_out, h_out, w_out = resolved
        n_cols = star.V.shape[1]
        V_chw = star.V.reshape(c_out, h_out, w_out, n_cols)
        V_hwc = np.ascontiguousarray(
            np.transpose(V_chw, (1, 2, 0, 3)))  # (H, W, C, nVar+1)
        return ImageStar._trusted(
            V_hwc, star.C, star.d, star.predicate_lb, star.predicate_ub,
            rounding_radius=np.ascontiguousarray(
                star.rounding_radius.reshape(c_out, h_out, w_out).transpose(1, 2, 0)),
            token=star.token)

    return star


def _chw_to_hwc_perm(c: int, h: int, w: int) -> np.ndarray:
    """Row permutation taking CHW-flat ordering to HWC-flat ordering."""
    return np.transpose(
        np.arange(c * h * w).reshape(c, h, w), (1, 2, 0)).flatten()


def _reshape_zono(zono: 'Zono', spatial_shape: Tuple[int, ...],
                  force_flat: bool = False) -> Union['Zono', 'ImageZono']:
    """Reshape plain Zono. Same convention and exactness argument as
    :func:`_reshape_star`; ImageZono stores flat HWC-ordered arrays.
    ``force_flat`` keeps a 3-D target flat (non-image reshape, e.g. the
    transformer head-split)."""
    total = zono.dim
    resolved = _resolve_shape(spatial_shape, total)
    product = 1
    for s in resolved:
        product *= s
    if product != total:
        raise ValueError(
            f"Cannot reshape Zono of dim {total} to shape {resolved}"
        )

    if len(resolved) == 3 and not force_flat:
        c_out, h_out, w_out = resolved
        perm = _chw_to_hwc_perm(c_out, h_out, w_out)
        return ImageZono._trusted(
            zono.c[perm, :], zono.V[perm, :], h_out, w_out, c_out,
            rounding_radius=zono.rounding_radius[perm].reshape(h_out, w_out, c_out))

    return zono


def _reshape_box(box: 'Box', spatial_shape: Tuple[int, ...]) -> 'Box':
    """Reshape Box — already flat, validate dims."""
    total = box.dim
    resolved = _resolve_shape(spatial_shape, total)
    product = 1
    for s in resolved:
        product *= s
    if product != total:
        raise ValueError(
            f"Cannot reshape Box of dim {total} to shape {resolved}"
        )
    return box


def _legacy_broadcast_shape(module, first_shape, second_shape) -> Optional[Tuple[int, ...]]:
    """
    The shape the second operand of an opset 6 Add, Sub, Mul or Div takes
    under broadcast=1 with an axis: its own shape placed at that axis of the
    first operand, with ones elsewhere. None for a node without these
    attributes, whose operands broadcast from the last axis.

    Raises:
        NotImplementedError: The node has the attributes and the tensor
            shape of an operand is not known.
    """
    if getattr(module, 'broadcast', None) != 1 or getattr(module, 'axis', None) is None:
        return None
    if first_shape is None or second_shape is None:
        raise NotImplementedError(
            "an opset 6 node with broadcast=1 and an axis needs the tensor shapes of its "
            "operands; give input_shape")
    rank = len(first_shape)
    axis = module.axis + rank if module.axis < 0 else module.axis
    placed = (1,) * axis + tuple(int(d) for d in second_shape)
    return placed + (1,) * (rank - len(placed))


def _handle_onnx_binary_op(
    module: Any,
    node: Any,
    node_values: Dict[str, List],
    graph_module: fx.GraphModule,
    set_type: Type,
    node_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    lp_solver: Optional[str] = None,
    exact_at: Optional[str] = None,
) -> Optional[List]:
    """Handle ONNX binary math operations (Add, Sub, etc.). exact_at is the
    reference of the node when its method is exact: the product, the
    quotient and the sum of two sets on different predicate systems are
    refused with it."""
    input_nodes = node.args
    if len(input_nodes) != 2:
        return None

    first_input, second_input = input_nodes

    # Case 1: Both inputs are computed sets (residual connection)
    if (first_input.name in node_values and
            hasattr(second_input, 'name') and second_input.name in node_values):
        sets_a = node_values[first_input.name]
        sets_b = node_values[second_input.name]

        if not hasattr(module, 'math_op_function'):
            return None
        op_name = module.math_op_function.__name__

        # ONNX broadcasting between two computed sets (e.g. (1,3,6) op
        # (1,3,1)): expand each operand to the broadcast shape via exact
        # row selection, then apply element-wise.
        shape_a = (node_shapes or {}).get(getattr(first_input, 'name', None))
        shape_b = (node_shapes or {}).get(getattr(second_input, 'name', None))
        shape_b = _legacy_broadcast_shape(module, shape_a, shape_b) or shape_b
        if shape_a is not None and shape_b is not None \
                and tuple(shape_a) != tuple(shape_b):
            out_shape = np.broadcast_shapes(tuple(shape_a), tuple(shape_b))

            def _expand(sets_x, shape_x):
                size = int(np.prod(shape_x))
                if int(np.prod(out_shape)) == size \
                        and sets_x and sets_x[0].dim == size:
                    return sets_x  # same flat order, no expansion needed
                rows = np.broadcast_to(
                    np.arange(size).reshape(shape_x), out_shape).flatten()
                return _select_rows(sets_x, rows, size)

            sets_a = _expand(sets_a, shape_a)
            sets_b = _expand(sets_b, shape_b)

        if op_name in ('mul', '_onnx_div') and exact_at is not None:
            _refuse_exact(exact_at, "the product or quotient of two computed sets")
        if op_name == 'mul':
            return _mul_sets(sets_a, sets_b, lp_solver)
        elif op_name == '_onnx_div':
            return _div_sets(sets_a, sets_b, lp_solver)

        return _add_sets(sets_a, sets_b, op_name, exact_at)

    # Case 2: one input is a parameter (get_attr / OnnxConstant), the
    # other a computed set. ONNX allows either order: Add(c, x) is
    # Add(x, c); Sub(c, x) = -(x) + c; Mul(c, x) = Mul(x, c).
    mirrored = False
    if not (hasattr(first_input, 'name')
            and first_input.name in node_values):
        if (hasattr(second_input, 'name')
                and second_input.name in node_values):
            first_input, second_input = second_input, first_input
            mirrored = True
        else:
            return None
    try:
        param_value = _get_parameter(
            graph_module, second_input).numpy().astype(np.float64)
    except Exception:  # noqa: BLE001
        return None
    if mirrored:
        if getattr(module, 'broadcast', None) == 1 and getattr(module, 'axis', None) is not None:
            raise NotImplementedError(
                "an opset 6 node with broadcast=1 and an axis whose first operand is a constant")
    else:
        placed = _legacy_broadcast_shape(
            module, (node_shapes or {}).get(first_input.name), param_value.shape)
        if placed is not None:
            param_value = param_value.reshape(placed)

    negate_input = False
    if mirrored and hasattr(module, 'math_op_function'):
        op = module.math_op_function.__name__
        if 'sub' in op:
            # param - x = (-x) + param: negate the sets below and add the
            # constant through the same layout-aware path as x + param.
            negate_input = True
        elif '_onnx_div' in op:
            raise NotImplementedError(
                "division BY a computed set is not supported")
        # add / mul are commutative: fall through with swapped operands

    # Get the sets from the first input
    if first_input.name not in node_values:
        return None

    input_sets_op = node_values[first_input.name]
    if negate_input:
        input_sets_op = _mul_sets_by_constant(input_sets_op, np.array(-1.0))

    # ONNX broadcasting: a (M,) parameter applied to a (1, R, M) tensor
    # repeats across the leading axes. On the flat set this is read from the
    # recorded tensor shape; without one only a constant of one entry is
    # answered.
    set_dim = input_sets_op[0].dim if input_sets_op else param_value.size
    in_shape = (node_shapes or {}).get(getattr(first_input, 'name', None))
    if (param_value.size != set_dim or (in_shape is not None and param_value.size != 1)) \
            and not isinstance(input_sets_op[0] if input_sets_op else None,
                               (ImageStar, ImageZono)):
        if in_shape is not None and int(np.prod(in_shape)) != set_dim:
            raise ValueError(
                f"shape metadata for {first_input.name!r} says "
                f"{tuple(in_shape)} but the set has dim {set_dim} — an "
                f"upstream op mis-sized its output")
        if in_shape is not None and param_value.size != 1:
            out_shape = np.broadcast_shapes(in_shape, param_value.shape)
            if int(np.prod(out_shape)) != set_dim:
                # Dim-EXPANDING broadcast, e.g. (1,24,1)+(54,) -> (1,24,54):
                # exact row expansion of the set by the broadcast map.
                rows = np.broadcast_to(
                    np.arange(set_dim).reshape(in_shape), out_shape
                ).flatten()
                input_sets_op = _select_rows(input_sets_op, rows,
                                             set_dim)
                set_dim = int(np.prod(out_shape))
            param_value = np.broadcast_to(
                param_value, out_shape).flatten().copy()
        elif param_value.size == 1:
            param_value = np.full(set_dim, param_value.item())
        else:
            raise NotImplementedError(
                f"constant of shape {np.shape(param_value)} against a flat set of {set_dim} "
                f"entries: the tensor shape of {first_input.name!r} is not known, so the "
                f"broadcast cannot be read; give input_shape")

    # An image set stands for the tensor (1, C, H, W). A constant of more
    # than one entry is broadcast against that shape, as ONNX does, to one
    # value per entry in (C, H, W) order; its number of entries alone does
    # not say which axis it runs along.
    first_set = input_sets_op[0] if input_sets_op else None
    if isinstance(first_set, (ImageStar, ImageZono)) and param_value.size != 1:
        image_shape = (1, first_set.num_channels, first_set.height, first_set.width)
        try:
            out_shape = tuple(np.broadcast_shapes(image_shape, param_value.shape))
        except ValueError:
            out_shape = None
        if out_shape != image_shape:
            raise NotImplementedError(
                f"constant of shape {np.shape(param_value)} against the image tensor "
                f"{image_shape}: the broadcast "
                + ("is not defined" if out_shape is None else f"gives {out_shape}, which adds entries"))
        param_value = np.broadcast_to(param_value, image_shape).reshape(-1).copy()

    # Determine operation type
    if not hasattr(module, 'math_op_function'):
        return None

    op_name = 'add' if negate_input else module.math_op_function.__name__

    if op_name == 'mul':
        return _mul_sets_by_constant(input_sets_op, param_value)
    elif op_name == '_onnx_div':
        return _div_sets_by_constant(input_sets_op, param_value)
    elif 'add' in op_name:
        bias = param_value
    elif 'sub' in op_name:
        bias = -param_value
    else:
        raise NotImplementedError(
            f"Binary operation {op_name} not supported for {set_type.__name__}"
        )

    # Apply translation based on set type
    if set_type in (Hexatope, Octatope):
        # x + bias by the set's own affine map, which bounds its rounding.
        shift = np.asarray(bias, dtype=np.float64).reshape(-1)
        output_sets = []
        for s in input_sets_op:
            if shift.size not in (1, s.dim):
                raise NotImplementedError(
                    f"add/sub: constant of size {shift.size} does not broadcast against a "
                    f"{type(s).__name__} of dim {s.dim}")
            output_sets.append(s.affine_map(
                np.eye(s.dim), np.broadcast_to(shift, (s.dim,)).copy()))
        return output_sets

    elif set_type in (Zono, ImageZono, Star, ImageStar):
        # set_type is the type of the graph's input set; a set inside the
        # graph can be flat or an image (a reshape in front of a
        # convolution), so each set is asked for its own type. The set keeps
        # its predicate system; the rounding of the shifted center goes into
        # the rounding radius.
        output_sets = []
        for s in input_sets_op:
            if not isinstance(s, (Star, Zono, ImageStar, ImageZono)):
                raise NotImplementedError(
                    f"add/sub not supported for {type(s).__name__} in a "
                    f"{set_type.__name__} graph")
            shift = _in_stored_order(s, bias)
            output_sets.append(scale_shift(s, np.ones_like(shift), shift))
        return output_sets

    elif set_type == Box:
        output_sets = []
        bias_reshaped = bias.reshape(-1, 1)
        for s in input_sets_op:
            # Rounded outward, so the Box contains every x + bias.
            out = Box(_add_dir(s.lb, bias_reshaped, -1.0),
                      _add_dir(s.ub, bias_reshaped, 1.0))
            output_sets.append(out)
        return output_sets

    else:
        raise NotImplementedError(
            f"ONNX binary operations not supported for {set_type.__name__}"
        )


def _handle_onnx_pow(
    module: Any,
    node: Any,
    node_values: Dict[str, List],
    graph_module: fx.GraphModule,
    kwargs: Dict[str, Any],
    node_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    exact_at: Optional[str] = None,
) -> Optional[List]:
    """Handle Pow(x, c) with a constant exponent, the same number in every
    entry.

    The base (node.args[0]) is a computed set; the exponent
    (node.args[1]) is a constant. Dispatches to pow_reach by the actual
    set type. Raises (rather than silently skipping) on the unsupported
    base**x form or a non-uniform / non-integer exponent. An exponent whose
    shape broadcasts the base to a larger tensor is answered at that size,
    read from the recorded tensor shape of the base.
    """
    from n2v.nn.layer_ops import pow_reach

    base = node.args[0]
    if not (hasattr(base, 'name') and base.name in node_values):
        return None
    sets = node_values[base.name]
    if not sets:
        return None

    try:
        exponent = _get_parameter(graph_module, node.args[1]).numpy()
    except Exception:  # noqa: BLE001
        raise NotImplementedError(
            "Pow with a non-constant exponent (base**x) is not supported")
    if exponent.dtype.kind in 'iu' and np.any((exponent > 2 ** 53) | (exponent < -(2 ** 53))):
        raise NotImplementedError(
            "Pow with an integer exponent beyond 2**53, which float64 does not hold")
    exp_arr = exponent.astype(np.float64)

    if exp_arr.size != 1:
        first = sets[0]
        base_shape = (node_shapes or {}).get(base.name)
        if base_shape is None and isinstance(first, (ImageStar, ImageZono)):
            base_shape = (1, first.num_channels, first.height, first.width)
        if base_shape is None:
            raise NotImplementedError(
                f"Pow with an exponent of shape {exp_arr.shape}: the tensor shape of "
                f"{base.name!r} is not known, so the broadcast cannot be read; give input_shape")
        base_shape = tuple(int(v) for v in base_shape)
        out_shape = np.broadcast_shapes(base_shape, exp_arr.shape)
        size = int(np.prod(base_shape))
        if int(np.prod(out_shape)) != size:
            rows = np.broadcast_to(np.arange(size).reshape(base_shape), out_shape).flatten()
            sets = _select_rows(sets, rows, size)

    uniq = np.unique(exp_arr)
    if uniq.size != 1:
        raise NotImplementedError(
            f"Pow with a non-uniform exponent {uniq.tolist()} is not "
            f"supported")
    p = float(uniq[0])
    if not p.is_integer() or p < 0:
        raise NotImplementedError(
            f"Pow exponent {p} not supported (only non-negative integers)")
    p = int(p)

    if p == 1:
        return list(sets)
    if p == 0:
        out = []
        for s in sets:
            if isinstance(s, (Star, ImageStar)):
                V = np.zeros_like(s.V)
                if isinstance(s, ImageStar):
                    V[:, :, :, 0] = 1.0
                    out.append(ImageStar(V, s.C, s.d, s.predicate_lb,
                                         s.predicate_ub, s.height,
                                         s.width, s.num_channels))
                else:
                    V[:, 0] = 1.0
                    out.append(Star(V, s.C, s.d, s.predicate_lb,
                                    s.predicate_ub))
            else:
                raise NotImplementedError(
                    "Pow with exponent 0 only supported for star sets")
        return out

    if exact_at is not None:
        _refuse_exact(exact_at, f"the power {p} of a set")
    lp_solver = kwargs.get('lp_solver')
    first = sets[0]
    if isinstance(first, (Star, ImageStar)):
        return pow_reach.pow_star_approx(
            module, sets, NodeInputs(constants={'exponent': p}),
            RuleOptions(lp_solver=lp_solver))
    if isinstance(first, (Zono, ImageZono)):
        return pow_reach.pow_zono_approx(
            module, sets, NodeInputs(constants={'exponent': p}), RuleOptions())
    if isinstance(first, Box):
        return pow_reach.pow_box_exact(
            module, sets, NodeInputs(constants={'exponent': p}), RuleOptions())
    raise NotImplementedError(
        f"Pow not supported for {type(first).__name__}")


def _handle_bilinear_matmul(
    left_node: Any,
    right_node: Any,
    node: Any,
    node_values: Dict[str, List],
    node_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
) -> Optional[List]:
    """Sound ``set @ set`` MatMul (the attention products ``Q@K^T`` and
    ``A@V``) via the bilinear interval-matmul reach.

    Both operands are computed sets, so the result is a sound
    over-approximation, never the exact image. Standard batched-matmul
    semantics apply (last two axes are the matrix dims, leading axes batch),
    so the full ONNX tensor shapes are passed straight through. Returns
    ``None`` if either operand is not a resolvable set.
    """
    if not (hasattr(left_node, 'name') and left_node.name in node_values
            and hasattr(right_node, 'name')
            and right_node.name in node_values):
        return None
    left_sets = node_values[left_node.name]
    right_sets = node_values[right_node.name]
    if not left_sets or not right_sets:
        return None
    left_shape = (node_shapes or {}).get(left_node.name)
    right_shape = (node_shapes or {}).get(right_node.name)
    if left_shape is None or right_shape is None:
        raise NotImplementedError(
            "set@set MatMul requires tensor-shape metadata (ShapeProp could "
            f"not infer shapes for node {node.name!r})")
    left_shape = tuple(int(s) for s in left_shape)
    right_shape = tuple(int(s) for s in right_shape)
    # The bilinear kernels combine the two lists index by index; pair the
    # pieces first so every input's left and right pieces meet.
    pairs = _pair_set_lists([left_sets, right_sets])
    left_sets = [p[0] for p in pairs]
    right_sets = [p[1] for p in pairs]
    first = left_sets[0]
    if isinstance(first, Star):
        return matmul_star_approx(
            None, left_sets,
            NodeInputs(operands=(right_sets,),
                       shapes=(left_shape, right_shape)),
            RuleOptions())
    if isinstance(first, (Zono, ImageZono)):
        return matmul_zono_approx(
            None, left_sets,
            NodeInputs(operands=(right_sets,),
                       shapes=(left_shape, right_shape)),
            RuleOptions())
    if isinstance(first, Box):
        return matmul_box_approx(
            None, left_sets,
            NodeInputs(operands=(right_sets,),
                       shapes=(left_shape, right_shape)),
            RuleOptions())
    raise NotImplementedError(
        f"set@set MatMul not supported for set type {type(first).__name__}")


def _handle_onnx_matmul(
    module: Any,
    node: Any,
    node_values: Dict[str, List],
    graph_module: fx.GraphModule,
    node_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    exact_at: Optional[str] = None,
) -> Optional[List]:
    """Handle ONNX MatMul operations."""
    input_nodes = node.args
    if len(input_nodes) != 2:
        return None

    first_input, second_input = input_nodes

    # Weight may live in a get_attr parameter OR an OnnxConstant module —
    # _get_parameter handles both. ONNX MatMul(A, B): the constant can be
    # on EITHER side (x @ W, or W @ x).
    param_side = None
    try:
        weight_matrix = _get_parameter(
            graph_module, second_input).numpy().astype(np.float64)
        param_side = 'right'
    except Exception:  # noqa: BLE001
        try:
            weight_matrix = _get_parameter(
                graph_module, first_input).numpy().astype(np.float64)
            param_side = 'left'
            first_input = second_input  # data node
        except Exception:  # noqa: BLE001
            pass
    if param_side is None:
        # Neither operand is a constant: this is a set@set (bilinear)
        # MatMul -- the attention products Q@K^T and A@V -- handled by the
        # sound bilinear interval-matmul reach (a sound over-approximation,
        # never the exact image).
        if exact_at is not None:
            _refuse_exact(exact_at, "the matrix product of two computed sets")
        return _handle_bilinear_matmul(
            first_input, second_input, node, node_values, node_shapes)

    # Get the sets from the data input
    if not (hasattr(first_input, 'name')
            and first_input.name in node_values):
        return None

    input_sets_op = node_values[first_input.name]

    # ONNX MatMul with a 1-D operand contracts that axis (vector dot).
    # Promote to 2-D — (K,) -> (K, 1) on the right, (K,) -> (1, K) on
    # the left — and let the exact kron paths below handle batching.
    # The flat result is unchanged: squeezing the contracted axis does
    # not reorder the remaining elements.
    while weight_matrix.ndim > 2 and weight_matrix.shape[0] == 1:
        weight_matrix = weight_matrix[0]
    if weight_matrix.ndim > 2:
        raise NotImplementedError(
            f"ONNX MatMul with {weight_matrix.ndim}-D weight of shape "
            f"{weight_matrix.shape} not supported")
    if weight_matrix.ndim == 1:
        weight_matrix = (weight_matrix.reshape(1, -1)
                         if param_side == 'left'
                         else weight_matrix.reshape(-1, 1))

    if param_side == 'left':
        # y = W (M, K) @ x (..., K, N): on the flat set, one copy of
        # kron(W, I_N) for every index of the leading axes. Written through
        # the x @ W' path below, with W' the transpose of that matrix.
        K = weight_matrix.shape[1]
        size = input_sets_op[0].dim
        if size == K:
            eff = weight_matrix        # x is one column of K entries
        else:
            in_shape = (node_shapes or {}).get(first_input.name)
            if in_shape is None:
                raise NotImplementedError(
                    f"MatMul(W, x) with W of shape {weight_matrix.shape} on a set of {size} "
                    f"entries: the tensor shape of {first_input.name!r} is not known, so the "
                    f"columns and the leading axes of x cannot be told apart; give input_shape")
            in_shape = tuple(int(v) for v in in_shape)
            if int(np.prod(in_shape)) != size:
                raise ValueError(
                    f"shape metadata for {first_input.name!r} says {in_shape} "
                    f"({int(np.prod(in_shape))} elements) but the set has dim {size} — an "
                    f"upstream op mis-sized its output")
            if len(in_shape) < 2 or in_shape[-2] != K:
                raise ValueError(
                    f"MatMul(W, x) shape mismatch: weight {weight_matrix.shape} vs data "
                    f"{in_shape}")
            copies = int(np.prod(in_shape[:-2]))
            eff = np.kron(np.eye(copies), np.kron(weight_matrix, np.eye(in_shape[-1])))
        weight_matrix = eff.T  # downstream applies x @ W (i.e. W.T @ x)
        node_shapes = None  # batched-right expansion below must not re-fire

    # Batched MatMul: data (1, R, K) @ W (K, M) applies W per row. On the
    # flat set (dim R*K) this is the exact block-diagonal affine map
    # kron(I_R, W^T). R == 1 reduces to the plain case.
    in_shape = (node_shapes or {}).get(getattr(first_input, 'name', None))
    set_dim = input_sets_op[0].dim
    if in_shape is not None and int(np.prod(in_shape)) != set_dim:
        raise ValueError(
            f"shape metadata for {first_input.name!r} says "
            f"{tuple(in_shape)} ({int(np.prod(in_shape))} elements) but "
            f"the set has dim {set_dim} — an upstream op mis-sized its "
            f"output")
    if in_shape is not None and weight_matrix.ndim == 2:
        rows = int(np.prod(in_shape)) // int(weight_matrix.shape[0])
        if rows * weight_matrix.shape[0] != int(np.prod(in_shape)):
            raise ValueError(
                f"MatMul shape mismatch: input {in_shape} vs weight "
                f"{weight_matrix.shape}")
        if rows > 1:
            weight_matrix = np.kron(np.eye(rows), weight_matrix.T).T

    # The set type at this node, which can differ from the type of the
    # graph's input set (a flat Star after a Flatten of an ImageStar).
    first_set = input_sets_op[0]
    if isinstance(first_set, (ImageStar, ImageZono)):
        raise NotImplementedError(
            f"ONNX MatMul on spatial {type(first_set).__name__} not "
            f"supported — flatten first")
    if not isinstance(first_set, (Star, Zono, Box, Hexatope, Octatope)):
        raise NotImplementedError(
            f"ONNX MatMul not supported for {type(first_set).__name__}")

    # y = x @ W is y = W^T x on the column of entries. Each set's own
    # affine map bounds its rounding; a list of stars maps in one pass.
    transposed = np.ascontiguousarray(weight_matrix.T)
    if all(type(s) is Star for s in input_sets_op):
        return Star._affine_map_each(input_sets_op, transposed, None)
    return [s.affine_map(transposed) for s in input_sets_op]


def _coerce_set_types(sa: Any, sb: Any) -> Tuple[Any, Any]:
    """
    Coerce mismatched set types for element-wise operations.

    Handles cases where one branch produces an ImageStar/ImageZono and
    the other produces a Star/Zono (e.g., after flatten in one branch).

    Returns:
        Tuple (sa_coerced, sb_coerced) with compatible types.
    """
    # ImageStar + Star -> flatten ImageStar to Star
    if isinstance(sa, ImageStar) and isinstance(sb, Star) and not isinstance(sb, ImageStar):
        return sa.flatten_to_star(), sb
    if isinstance(sb, ImageStar) and isinstance(sa, Star) and not isinstance(sa, ImageStar):
        return sa, sb.flatten_to_star()

    # ImageZono + Zono -> flatten ImageZono in CHW order, like
    # flatten_to_star above (its c/V are stored in HWC order)
    if isinstance(sa, ImageZono) and isinstance(sb, Zono):
        return sa.flatten_to_zono(), sb
    if isinstance(sb, ImageZono) and isinstance(sa, Zono):
        return sa, sb.flatten_to_zono()

    return sa, sb


def _same_predicate_system(sa, sb) -> bool:
    """Do two stars constrain the IDENTICAL predicate vector?

    True only when predicate counts, constraint systems (C, d), and
    predicate bounds all match exactly — e.g. two branches that applied
    only affine layers to a common ancestor. Predicate COUNT alone is
    not sufficient: two branches can each append one ReLU-relaxation
    predicate (same nVar) with different constraints, and sharing those
    would be unsound.

    Equal systems are read as the same predicate variables. Equal rows
    and bounds alone do not make that true: two different ops can append
    variables with the same rows and bounds for different functions (e.g.
    a box-only Sin and Cos variable). The graph reach makes it hold by
    giving each node's new variables a tag of their own
    (:func:`_tag_new_predicates`), and ops that re-encode their output
    from bounds use ``Star.fresh_from_bounds``, so equal systems come from
    the same node.
    """
    if sa.nVar != sb.nVar:
        return False
    Ca = np.asarray(sa.C, dtype=np.float64)
    Cb = np.asarray(sb.C, dtype=np.float64)
    if Ca.shape != Cb.shape or not np.array_equal(Ca, Cb):
        return False
    da = np.asarray(sa.d, dtype=np.float64)
    db = np.asarray(sb.d, dtype=np.float64)
    if da.shape != db.shape or not np.array_equal(da, db):
        return False
    for pa, pb in ((sa.predicate_lb, sb.predicate_lb),
                   (sa.predicate_ub, sb.predicate_ub)):
        if (pa is None) != (pb is None):
            return False
        if pa is not None and not np.array_equal(
                np.asarray(pa, dtype=np.float64),
                np.asarray(pb, dtype=np.float64)):
            return False
    return True


def _block_system(stars: List) -> Tuple[
        np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """The predicate system over the variables of every star in turn,
    [alpha_1; alpha_2; ...]: each star's rows on its own variables with their
    right-hand sides, and each star's predicate box (cf. Tran et al., HSCC
    2023, Prop. 2.8; NNV Star.MinkowskiSum).

    A star without variables keeps its rows (0 <= d). A missing side of a
    predicate box is -inf or +inf on its own; the joint box is None only
    when no star has one.

    Returns:
        (C, d, predicate_lb, predicate_ub)

    Raises:
        NotImplementedError: a set of the list is not a Star or an ImageStar.
    """
    for s in stars:
        if not isinstance(s, (Star, ImageStar)):
            raise NotImplementedError(
                f"a {type(s).__name__} has no predicate system to join with a star's")
    sizes = [int(s.nVar) for s in stars]
    n = sum(sizes)
    C_blocks, d_blocks, lb_parts, ub_parts = [], [], [], []
    offset = 0
    for s, size in zip(stars, sizes):
        d_s = np.asarray(s.d, dtype=np.float64).reshape(-1, 1)
        if d_s.shape[0]:
            block = np.zeros((d_s.shape[0], n))
            block[:, offset:offset + size] = np.asarray(
                s.C, dtype=np.float64).reshape(d_s.shape[0], size)
            C_blocks.append(block)
            d_blocks.append(d_s)
        lb_parts.append(np.full((size, 1), -np.inf) if s.predicate_lb is None
                        else np.asarray(s.predicate_lb, dtype=np.float64).reshape(-1, 1))
        ub_parts.append(np.full((size, 1), np.inf) if s.predicate_ub is None
                        else np.asarray(s.predicate_ub, dtype=np.float64).reshape(-1, 1))
        offset += size
    C = np.vstack(C_blocks) if C_blocks else np.zeros((0, n))
    d = np.vstack(d_blocks) if d_blocks else np.zeros((0, 1))
    if all(s.predicate_lb is None and s.predicate_ub is None for s in stars):
        return C, d, None, None
    return C, d, np.vstack(lb_parts), np.vstack(ub_parts)


def _join_predicates(sa, sb):
    """(C, d, pred_lb, pred_ub) of the block join of two stars over
    [alpha_a; alpha_b] (see _block_system)."""
    return _block_system([sa, sb])


def _join_star_systems(sets: List) -> Tuple[
        List[np.ndarray], np.ndarray, np.ndarray,
        Optional[np.ndarray], Optional[np.ndarray]]:
    """Map a list of Stars/ImageStars onto one joint predicate system.

    Sets whose predicate systems are identical
    (:func:`_same_predicate_system`) share variables — exact. Distinct
    systems are composed block-diagonally — sound, over-approximate
    (cross-branch correlation dropped). Zero-padding to a common width
    instead would silently identify UNRELATED predicate variables and
    can under-approximate.

    Returns (V_list, C, d, pred_lb, pred_ub) where V_list[i] is
    sets[i]'s basis flattened to 2-D and re-expressed over the joint
    predicate vector [alpha_g1; alpha_g2; ...].
    """
    group_reps = []
    assign = []
    for s in sets:
        for gi, rep in enumerate(group_reps):
            if _same_predicate_system(rep, s):
                assign.append(gi)
                break
        else:
            assign.append(len(group_reps))
            group_reps.append(s)

    joint_C, joint_d, pred_lb, pred_ub = _block_system(group_reps)
    sizes = [int(rep.nVar) for rep in group_reps]
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    n = int(sum(sizes))

    V_list = []
    for s, gi in zip(sets, assign):
        V_flat = s.V.reshape(-1, s.V.shape[-1])
        V = np.zeros((V_flat.shape[0], n + 1))
        V[:, 0] = V_flat[:, 0]
        off = offsets[gi]
        V[:, 1 + off:1 + off + s.nVar] = V_flat[:, 1:]
        V_list.append(V)
    return V_list, joint_C, joint_d, pred_lb, pred_ub


def _pair_set_lists(set_lists: List[List]) -> List[tuple]:
    """Operand tuples for an element-wise op over set lists (one list per
    operand, each a union of pieces).

    Each input value lies in some piece of every operand's list, and the op
    must see those pieces together. Index i of one list says nothing about
    index i of another (a parallel reach returns pieces in completion
    order), so:

      * a list with one set is broadcast across the others;
      * with several multi-piece lists, one of them is the reference. Each
        reference piece is combined, in every other list, with the pieces
        it descends from: those whose predicate system is identical to, or
        a prefix of, its own (:func:`_lineage_groups`);
      * a reference piece without such a match in a list is combined with
        every piece of that list (the lists were split independently).
        The per-tuple op joins differing predicate systems
        block-diagonally, which is sound.

    The reference is the list that gives the fewest tuples. An empty list
    (an operand that reaches nothing) gives no tuples.
    """
    lists = [list(sl) for sl in set_lists]
    if not lists or any(len(sl) == 0 for sl in lists):
        return []
    multi = [i for i, sl in enumerate(lists) if len(sl) > 1]
    if len(multi) <= 1:
        n = max(len(sl) for sl in lists)
        return [tuple(sl[j] if len(sl) > 1 else sl[0] for sl in lists)
                for j in range(n)]

    best = None
    for r in multi:
        groups = {m: _lineage_groups(lists[r], lists[m])
                  for m in multi if m != r}
        n_tuples = sum(int(np.prod([len(groups[m][p]) for m in groups]))
                       for p in range(len(lists[r])))
        if best is None or n_tuples < best[0]:
            best = (n_tuples, r, groups)
    n_tuples, r, groups = best

    tuples = []
    for p, piece in enumerate(lists[r]):
        choices = []
        for i, sl in enumerate(lists):
            if i == r:
                choices.append([piece])
            elif len(sl) == 1:
                choices.append(sl)
            else:
                choices.append([sl[q] for q in groups[i][p]])
        tuples.extend(itertools.product(*choices))
    if len(tuples) > max(len(sl) for sl in lists):
        logger.warning(
            "pieces of set lists of sizes %s do not descend from one "
            "another; combining them gives %d sets",
            [len(sl) for sl in lists], len(tuples))
    return tuples


def _predicate_system(s: Any) -> Optional[Tuple[np.ndarray, ...]]:
    """(C, d, lb, ub) of a star's predicate system as float64 arrays of
    shapes (m, n), (m,), (n,), (n,); None for a set without one."""
    if not isinstance(s, (Star, ImageStar)):
        return None
    n = int(s.nVar)
    C = np.asarray(s.C if s.C is not None else np.zeros((0, n)),
                   dtype=np.float64)
    C = C.reshape(-1, n) if C.size else np.zeros((0, n))
    d = np.asarray(s.d if s.d is not None else np.zeros(0),
                   dtype=np.float64).reshape(-1)
    if d.size != C.shape[0]:
        return None

    def _box(p, fill):
        if p is None:
            return np.full(n, fill)
        return np.asarray(p, dtype=np.float64).reshape(-1)

    lb, ub = _box(s.predicate_lb, -np.inf), _box(s.predicate_ub, np.inf)
    if lb.size != n or ub.size != n:
        return None
    # + 0.0 turns -0.0 into 0.0 so equal systems give equal bytes
    return C + 0.0, d + 0.0, lb + 0.0, ub + 0.0


def _system_key(C: np.ndarray, d: np.ndarray, lb: np.ndarray,
                ub: np.ndarray) -> tuple:
    """Hashable key of a predicate system: equal systems, equal keys."""
    return (C.shape, np.ascontiguousarray(C).tobytes(),
            np.ascontiguousarray(d).tobytes(),
            np.ascontiguousarray(lb).tobytes(),
            np.ascontiguousarray(ub).tobytes())


def _lineage_groups(ref: List, other: List) -> List[List[int]]:
    """For each piece of ``ref``, the indices of the ``other`` pieces it is
    combined with (see :func:`_pair_set_lists`).

    Set ops keep a star's predicate system in front and append to it: new
    constraint rows, and new predicate variables with zero coefficients in
    the old rows (relaxation variables, McCormick products, the second
    operand of a block-diagonal join); an exact split appends one row to
    each child. A piece derived from an ``other`` piece therefore has that
    piece's system as a prefix: the leading rows and variables, and the
    predicate box on those variables, agree exactly. This relies on the
    same premise as :func:`_same_predicate_system`: equal systems are the
    same predicate variables, which the per-node tags of
    :func:`_tag_new_predicates` make hold in the graph reach.

    When exactly one distinct system in ``other`` is identical to, or a
    prefix of, the piece's system, the piece is combined with every
    ``other`` piece that has it. A strict prefix must have at least one
    constraint row. A re-boxing op builds its fresh variables with
    ``Star.fresh_from_bounds``, whose leading tag variable keeps its system
    from equalling or extending any system built elsewhere (a plain
    ``Star.from_bounds`` system depends only on how many widths are
    nonzero). With no match, or several (split children differ in the row
    their split added, so this is rare), the piece is combined with all of
    ``other``.
    """
    every = list(range(len(other)))
    systems = [_predicate_system(s) for s in other]
    if any(sy is None for sy in systems):
        return [every] * len(ref)
    by_shape: Dict[Tuple[int, int], Dict[tuple, List[int]]] = {}
    for q, (C, d, lb, ub) in enumerate(systems):
        by_shape.setdefault(C.shape, {}).setdefault(
            _system_key(C, d, lb, ub), []).append(q)

    groups = []
    for s in ref:
        sy = _predicate_system(s)
        if sy is None:
            groups.append(every)
            continue
        C, d, lb, ub = sy
        m_s, n_s = C.shape
        found = []
        for (m, n), keyed in by_shape.items():
            if m > m_s or n > n_s:
                continue
            if (m, n) != (m_s, n_s):
                if m == 0 or np.any(C[:m, n:] != 0):
                    continue
            hit = keyed.get(_system_key(C[:m, :n], d[:m], lb[:n], ub[:n]))
            if hit is not None:
                found.append(hit)
        groups.append(found[0] if len(found) == 1 else every)
    return groups


def _negated(s):
    """The set -s. A sign change is exact, so the predicate system, the
    token and the rounding radius stay."""
    if isinstance(s, ImageStar):
        return _negated(s.to_star()).to_image_star(s.height, s.width, s.num_channels)
    if isinstance(s, ImageZono):
        return _negated(s.to_zono()).to_image_zono(s.height, s.width, s.num_channels)
    if isinstance(s, Star):
        return Star._trusted(-s.V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                             rounding_radius=s.rounding_radius, token=s.token)
    return Zono._trusted(-s.c, -s.V, rounding_radius=s.rounding_radius)


def _sum_of_stars(sa: Star, sb: Star, shared: bool) -> Star:
    """
    The sum of two flat stars.

    On one predicate system (shared) the sum is exact: the two centers and
    the generators of each variable are added. A float64 sum is off its real
    value by at most 2**-53 times its own size, so the rounding of row i is
    at most 2**-53 times the term magnitude of the result, which goes into
    the rounding radius beside the radii of both operands. On two systems
    the result is the Minkowski sum over both sets of variables, which holds
    every sum but drops what ties the operands together.
    """
    if not shared:
        return sa.minkowski_sum(sb)
    with np.errstate(over='ignore', invalid='ignore'):
        V = sa.V + sb.V
    if not np.all(np.isfinite(V)):
        raise ValueError("The sum of two stars has an entry that overflows")
    token = sa.token if sa.token == sb.token else next_token()
    total = Star._trusted(V, sa.C, sa.d, sa.predicate_lb, sa.predicate_ub,
                          rounding_radius=np.zeros(sa.dim), token=token)
    magnitude, _ = total._term_magnitude()
    radius = _add_dir(_add_dir(sa.rounding_radius, sb.rounding_radius, 1.0),
                      _mul_dir(magnitude, 2.0 ** -53, 1.0), 1.0)
    return Star._trusted(V, sa.C, sa.d, sa.predicate_lb, sa.predicate_ub,
                         rounding_radius=radius, token=token)


def _add_sets(sets_a: List, sets_b: List, op_name: str,
              exact_at: Optional[str] = None) -> List:
    """
    The sum or the difference of two lists of computed sets, entry by entry
    (a residual connection).

    Two stars on one predicate system (_same_predicate_system: branches
    that only applied affine layers to a common ancestor) are added exactly,
    generator by generator. Two stars on different systems, and two
    zonotopes, give the Minkowski sum, which holds every sum and drops what
    ties the operands together. Two Boxes are added end by end, rounded
    outward. The rounding of every float64 sum goes into the rounding radius
    of the result, beside the radii of the operands.

    The pieces of the two lists are paired by _pair_set_lists, which covers
    every input when one branch or both split.

    Args:
        sets_a: The sets of the first operand.
        sets_b: The sets of the second operand.
        op_name: 'add' or 'sub'.
        exact_at: The reference of the node when its method is exact; a
            sum that is not on one shared predicate system is then refused.

    Returns:
        One set per pair of pieces.

    Raises:
        NotImplementedError: Two set types with no rule for their sum.
        UnsupportedError: Under exact, operands on different systems.
    """
    subtract = 'add' not in op_name
    output_sets = []
    for sa, sb in _pair_set_lists([sets_a, sets_b]):
        # Coerce mismatched types (e.g., ImageStar + Star)
        sa, sb = _coerce_set_types(sa, sb)
        if exact_at is not None and not (
                isinstance(sa, (Star, ImageStar)) and isinstance(sb, type(sa))
                and _same_predicate_system(sa, sb)):
            _refuse_exact(exact_at, "the sum of two sets on different predicate systems")
        if isinstance(sa, Box) and isinstance(sb, Box):
            if subtract:
                out = Box(_add_dir(sa.lb, -sb.ub, -1.0), _add_dir(sa.ub, -sb.lb, 1.0))
            else:
                out = Box(_add_dir(sa.lb, sb.lb, -1.0), _add_dir(sa.ub, sb.ub, 1.0))
        elif isinstance(sa, ImageStar) and isinstance(sb, ImageStar):
            shared = _same_predicate_system(sa, sb)
            other = _negated(sb) if subtract else sb
            out = _sum_of_stars(sa.to_star(), other.to_star(), shared).to_image_star(
                sa.height, sa.width, sa.num_channels)
        elif isinstance(sa, Star) and isinstance(sb, Star):
            shared = _same_predicate_system(sa, sb)
            out = _sum_of_stars(sa, _negated(sb) if subtract else sb, shared)
        elif isinstance(sa, ImageZono) and isinstance(sb, ImageZono):
            other = _negated(sb) if subtract else sb
            out = sa.to_zono().minkowski_sum(other.to_zono()).to_image_zono(
                sa.height, sa.width, sa.num_channels)
        elif isinstance(sa, Zono) and isinstance(sb, Zono):
            out = sa.minkowski_sum(_negated(sb) if subtract else sb)
        else:
            raise NotImplementedError(
                f"Residual {op_name} not supported for "
                f"{type(sa).__name__} and {type(sb).__name__}"
            )
        output_sets.append(out)
    return output_sets


def _mul_sets(sets_a: List, sets_b: List,
              lp_solver: Optional[str] = None) -> List:
    """
    Element-wise multiplication of two lists of computed sets.

    For Box: standard interval arithmetic.
    For Zono: extract bounds, compute interval product, build new Zono.
    For Star: McCormick relaxation (tightest convex relaxation of bilinear terms).

    Args:
        sets_a: List of sets from the first operand
        sets_b: List of sets from the second operand
        lp_solver: LP solver for the McCormick operand ranges (a solver
            outside the HiGHS family is replaced by HiGHS, see
            ``n2v.utils.lpsolver._bound_lp_solver``)

    Returns:
        List of output sets
    """
    # Pieces are paired as in _add_sets: a bilinear Mul(f, g) where f split
    # into N input-region pieces and g stayed affine (1 set) is, per piece,
    # A_i * g over A_i's constraints; independently split operands get every
    # pair. The McCormick relaxation below stays sound for each pair.
    output_sets = []

    for sa, sb in _pair_set_lists([sets_a, sets_b]):
        # Coerce mismatched types (e.g., ImageStar * Star)
        sa, sb = _coerce_set_types(sa, sb)

        if isinstance(sa, Box) and isinstance(sb, Box):
            output_sets.append(_mul_boxes(sa, sb))
        elif isinstance(sa, (Zono, ImageZono)) and isinstance(sb, (Zono, ImageZono)):
            output_sets.append(_mul_zonos(sa, sb))
        elif isinstance(sa, Star) and isinstance(sb, Star):
            output_sets.append(_mul_stars_mccormick(sa, sb, lp_solver))
        else:
            raise NotImplementedError(
                f"Element-wise mul not supported for "
                f"{type(sa).__name__} and {type(sb).__name__}"
            )

    return output_sets


def _mul_boxes(a: 'Box', b: 'Box') -> 'Box':
    """Element-wise multiplication of two Boxes via interval arithmetic,
    with each product rounded outward."""
    pairs = [(a.lb, b.lb), (a.lb, b.ub), (a.ub, b.lb), (a.ub, b.ub)]
    lo = np.min([_mul_dir(x, y, -1.0) for x, y in pairs], axis=0)
    hi = np.max([_mul_dir(x, y, 1.0) for x, y in pairs], axis=0)
    return Box(lo, hi)


def _mul_zonos(a: Union[Zono, ImageZono], b: Union[Zono, ImageZono]) -> Union[Zono, ImageZono]:
    """The entry-by-entry product of two zonotopes, by interval arithmetic.

    A zonotope does not record which generators two sets share, so the
    product is taken over the box of each operand: the four corner products
    of every entry, each rounded outward, and the zonotope of that box. Two
    ImageZonos of one shape give an ImageZono of that shape; two flat
    zonotopes of one size give a flat zonotope.
    """
    lb_a, ub_a = a.bounds()
    lb_b, ub_b = b.bounds()
    if type(a) is not type(b) or lb_a.shape != lb_b.shape:
        raise NotImplementedError(
            f"Element-wise mul of a {type(a).__name__} of shape {lb_a.shape} and a "
            f"{type(b).__name__} of shape {lb_b.shape}")
    pairs = [(lb_a, lb_b), (lb_a, ub_b), (ub_a, lb_b), (ub_a, ub_b)]
    lo = np.min([_mul_dir(x, y, -1.0) for x, y in pairs], axis=0)
    hi = np.max([_mul_dir(x, y, 1.0) for x, y in pairs], axis=0)
    if isinstance(a, ImageZono):
        return ImageZono.from_bounds(lo, hi, a.height, a.width, a.num_channels)
    return Zono.from_bounds(lo, hi)


# Above the rounding of a McCormick coefficient or right-hand side relative to
# the sizes of its products: at most three products and two sums, 2**-53 each.
_ROW_ROUNDING = 2.0 ** -50


def _mccormick_row_slack(p: float, q: float, k: float, Vy: np.ndarray, Vx: np.ndarray,
                         cy: float, cx: float, reach: np.ndarray,
                         radius_y: float, radius_x: float) -> float:
    """
    What to add to the right-hand side of the McCormick row

        (p Vy + q Vx) alpha + (a stored number) z <= p k - p cy - q cx

    or of its negative, so that the row holds in real arithmetic for the
    operands x and y that the two stars stand for.

    The row is computed in float64. A product is off by at most 2**-53 of
    its size plus the smallest float64 number, a sum by 2**-53 of its size,
    and a product with a zero factor is exact; _ROW_ROUNDING of the sizes
    covers a coefficient and the right-hand side. The error of a coefficient
    counts times the reach of its predicate variable (the larger size of its
    two bounds), and is infinite for a variable without bounds, which leaves
    the box of z as the bound. The rounding radius of an operand counts
    times the size of the operand's factor in the row. The z term is a
    stored number times z and is not rounded. The sum is rounded upward.
    """
    def off(x, y):
        size = np.abs(np.asarray(x * y, dtype=np.float64))
        return np.where((np.asarray(x) != 0) & (np.asarray(y) != 0),
                        _ROW_ROUNDING * size + _ETA, 0.0)

    with np.errstate(over='ignore', invalid='ignore'):
        coefficient = off(p, Vy) + off(q, Vx)
        moved = np.sum(np.where(coefficient > 0, coefficient * reach, 0.0))
        slack = (moved + off(p, k) + off(p, cy) + off(q, cx)
                 + abs(p) * radius_y + abs(q) * radius_x)
        return float(np.nextafter(slack * (1.0 + 2.0 ** -30), np.inf))


def _predicate_reach(pred_lb, pred_ub, n: int) -> np.ndarray:
    """The larger size of the two bounds of each of n predicate variables;
    +inf for a variable without a bound on one side."""
    if pred_lb is None or pred_ub is None:
        return np.full(n, np.inf)
    return np.maximum(np.abs(np.asarray(pred_lb, dtype=np.float64).reshape(-1)),
                      np.abs(np.asarray(pred_ub, dtype=np.float64).reshape(-1)))


def _mccormick_operand_ranges(star: 'Star', solver,
                              operand: str) -> Tuple[np.ndarray, np.ndarray]:
    """Per-dimension ranges of one operand of a McCormick Mul/Div, before
    the outward pad the callers apply.

    The ranges come from ``Star.get_ranges``: the LP range, or the rigorous
    interval estimate ``Star.estimate_range`` on a dimension whose LP
    returns no optimum (a solver failure, or a presolve 'infeasible' that is
    not a certificate). The envelopes need a bounded box, so a range that is
    still not finite raises.

    Args:
        star: the operand
        solver: LP solver (already mapped by ``_bound_lp_solver``)
        operand: the operand's name, for the error message

    Returns:
        ``(lo, hi)``, 1-D float64 arrays of length ``star.dim``.
    """
    lo, hi = star.get_ranges(lp_solver=solver)
    # The operand the star stands for lies within its rounding radius of the
    # stored star, so the box is moved outward by that radius.
    radius = star.rounding_radius.reshape(-1)
    lo = _add_dir(np.asarray(lo, dtype=np.float64).reshape(-1), -radius, -1.0)
    hi = _add_dir(np.asarray(hi, dtype=np.float64).reshape(-1), radius, 1.0)
    bad = ~(np.isfinite(lo) & np.isfinite(hi))
    if np.any(bad):
        i = int(np.argmax(bad))
        raise ValueError(
            f"McCormick: no LP optimum and no finite interval estimate for "
            f"dimension {i} of the {operand} ([{lo[i]}, {hi[i]}])")
    return lo, hi


def _mul_stars_mccormick(sa: 'Star', sb: 'Star', lp_solver: Optional[str] = None) -> 'Star':
    """
    Element-wise multiplication of two Stars using McCormick relaxation.

    If the two Stars constrain the identical predicate system (see
    :func:`_same_predicate_system`), the shared coupling is kept exactly;
    otherwise their predicate systems are joined block-diagonally
    (:func:`_join_predicates`) — sound, over-approximate.

    For z_i = x_i * y_i with x_i in [a_i, b_i], y_i in [c_i, d_i]:
      z >= a*y + c*x - a*c   (lower envelope 1)
      z >= b*y + d*x - b*d   (lower envelope 2)
      z <= a*y + d*x - a*d   (upper envelope 1)
      z <= b*y + c*x - b*c   (upper envelope 2)

    New predicate variables z_i are introduced for each output dimension.
    """
    N = sa.dim
    if sb.dim != N:
        raise ValueError(
            f"McCormick mul: operand dims differ ({sa.dim} vs {sb.dim}); "
            f"broadcasting must be resolved by the caller")

    if _same_predicate_system(sa, sb):
        # Identical predicate systems: keep the shared (exact) coupling.
        n = sa.nVar
        sa_V, sb_V = sa.V, sb.V
        joint_C = (np.asarray(sa.C, dtype=np.float64).reshape(-1, n)
                   if np.asarray(sa.C).size else np.zeros((0, n)))
        joint_d = (np.asarray(sa.d, dtype=np.float64).reshape(-1, 1)
                   if np.asarray(sa.d).size else np.zeros((0, 1)))
        joint_pred_lb, joint_pred_ub = sa.predicate_lb, sa.predicate_ub
    else:
        # Different predicate systems (e.g. approx-star ReLU appended
        # relaxation predicates on one branch): block-diagonal join —
        # sound, over-approximate (inter-branch correlation dropped).
        # Zero-padding the smaller system instead would silently
        # identify UNRELATED predicate variables and can produce an
        # under-approximation.
        joint_C, joint_d, joint_pred_lb, joint_pred_ub = \
            _join_predicates(sa, sb)
        n1, n2 = sa.nVar, sb.nVar
        n = n1 + n2
        sa_V = np.hstack([sa.V, np.zeros((sa.V.shape[0], n2))])
        sb_V = np.hstack([sb.V[:, :1],
                          np.zeros((sb.V.shape[0], n1)),
                          sb.V[:, 1:]])

    # Get bounds for both operands via LP (HiGHS whatever lp_solver is: the
    # outward pad below is sized for it, see _bound_lp_solver)
    solver = _bound_lp_solver(lp_solver)
    lbs_a, ubs_a = _mccormick_operand_ranges(sa, solver, "first operand")
    lbs_b, ubs_b = _mccormick_operand_ranges(sb, solver, "second operand")

    # SOUNDNESS: the envelopes and the z box below are valid only on a box
    # that contains the operands; pad the LP ranges outward.
    a, b = _outward_lp_ranges(lbs_a, ubs_a, sa_V[:, :n + 1])  # bounds on x
    c, d = _outward_lp_ranges(lbs_b, ubs_b, sb_V[:, :n + 1])  # bounds on y

    # Interval arithmetic for z predicate bounds (rounded outward: the
    # verification LP enforces the predicate box without slack)
    pairs = [(a, c), (a, d), (b, c), (b, d)]
    z_lb = np.min([_mul_dir(x, y, -1.0) for x, y in pairs], axis=0)
    z_ub = np.max([_mul_dir(x, y, 1.0) for x, y in pairs], axis=0)

    # Build new V matrix: [constant_col | old_pred_cols | new_z_cols]
    # The output is z_i, so V maps the new z predicate variables to output.
    V1 = np.zeros((N, n + 1))  # zero contribution from old predicates
    V2 = np.eye(N)             # identity for new z variables
    new_V = np.hstack([V1, V2])

    # Carry forward the joint predicate constraints, padded with zeros
    # for the new z variables
    constraint_blocks_C = []
    constraint_blocks_d = []

    if joint_C.size > 0:
        constraint_blocks_C.append(
            np.hstack([joint_C, np.zeros((joint_C.shape[0], N))]))
        constraint_blocks_d.append(joint_d)

    # Extract V coefficients for x and y in terms of shared predicates
    Vx = sa_V[:, 1:n + 1]  # (N, n)
    cx = sa_V[:, 0]         # (N,)
    Vy = sb_V[:, 1:n + 1]  # (N, n)
    cy = sb_V[:, 0]         # (N,)

    # McCormick envelope constraints, each right-hand side moved outward by
    # what rounding and the operands' rounding radii can take from the row.
    reach = _predicate_reach(joint_pred_lb, joint_pred_ub, n)
    radius_x, radius_y = sa.rounding_radius.reshape(-1), sb.rounding_radius.reshape(-1)

    def slack(i, p, q):
        return _mccormick_row_slack(p, q, q, Vy[i], Vx[i], cy[i], cx[i], reach,
                                    radius_y[i], radius_x[i])

    C_rows = []
    d_rows = []

    for i in range(N):
        # Lower 1: z_i >= a_i*y_i + c_i*x_i - a_i*c_i
        # Rewrite: -(z_i) + a_i*(Vy_i @ alpha + cy_i) + c_i*(Vx_i @ alpha + cx_i) <= a_i*c_i
        # => (a_i*Vy_i + c_i*Vx_i) @ alpha - z_i <= a_i*c_i - a_i*cy_i - c_i*cx_i
        row = np.zeros(n + N)
        row[:n] = a[i] * Vy[i] + c[i] * Vx[i]
        row[n + i] = -1
        rhs = a[i] * c[i] - a[i] * cy[i] - c[i] * cx[i]
        C_rows.append(row)
        d_rows.append(rhs + slack(i, a[i], c[i]))

        # Lower 2: z_i >= b_i*y_i + d_i*x_i - b_i*d_i
        row = np.zeros(n + N)
        row[:n] = b[i] * Vy[i] + d[i] * Vx[i]
        row[n + i] = -1
        rhs = b[i] * d[i] - b[i] * cy[i] - d[i] * cx[i]
        C_rows.append(row)
        d_rows.append(rhs + slack(i, b[i], d[i]))

        # Upper 1: z_i <= a_i*y_i + d_i*x_i - a_i*d_i
        row = np.zeros(n + N)
        row[:n] = -(a[i] * Vy[i] + d[i] * Vx[i])
        row[n + i] = 1
        rhs = -a[i] * d[i] + a[i] * cy[i] + d[i] * cx[i]
        C_rows.append(row)
        d_rows.append(rhs + slack(i, a[i], d[i]))

        # Upper 2: z_i <= b_i*y_i + c_i*x_i - b_i*c_i
        row = np.zeros(n + N)
        row[:n] = -(b[i] * Vy[i] + c[i] * Vx[i])
        row[n + i] = 1
        rhs = -b[i] * c[i] + b[i] * cy[i] + c[i] * cx[i]
        C_rows.append(row)
        d_rows.append(rhs + slack(i, b[i], c[i]))

    C_mc = np.array(C_rows)
    d_mc = np.array(d_rows).reshape(-1, 1)

    constraint_blocks_C.append(C_mc)
    constraint_blocks_d.append(d_mc)

    new_C = np.vstack(constraint_blocks_C)
    new_d = np.vstack(constraint_blocks_d)

    # Predicate bounds: joint predicates + new z variables
    if joint_pred_lb is not None:
        new_pred_lb = np.vstack([
            np.asarray(joint_pred_lb, dtype=np.float64).reshape(-1, 1),
            z_lb.reshape(-1, 1)])
        new_pred_ub = np.vstack([
            np.asarray(joint_pred_ub, dtype=np.float64).reshape(-1, 1),
            z_ub.reshape(-1, 1)])
    else:
        # Even with no original predicate bounds, z variables need bounds
        new_pred_lb = np.vstack([np.full((n, 1), -np.inf), z_lb.reshape(-1, 1)])
        new_pred_ub = np.vstack([np.full((n, 1), np.inf), z_ub.reshape(-1, 1)])

    return Star(new_V, new_C, new_d, new_pred_lb, new_pred_ub)


def _div_sets(sets_a: List, sets_b: List, lp_solver: Optional[str] = None) -> List:
    """
    Element-wise division z = a / b of two lists of computed sets.

    Raises if any denominator range straddles zero — there is no sound
    convex over-approximation in that case. Pieces are paired as in
    :func:`_add_sets` (a split numerator against a single denominator set
    gives one quotient per numerator piece).
    """
    output_sets = []
    for sa, sb in _pair_set_lists([sets_a, sets_b]):
        sa, sb = _coerce_set_types(sa, sb)

        if isinstance(sa, Box) and isinstance(sb, Box):
            blb = np.asarray(sb.lb, dtype=np.float64).flatten()
            bub = np.asarray(sb.ub, dtype=np.float64).flatten()
            if np.any((blb <= 0) & (bub >= 0)):
                raise NotImplementedError(
                    "Element-wise Div: denominator range straddles zero")
            alb = np.asarray(sa.lb, dtype=np.float64).flatten()
            aub = np.asarray(sa.ub, dtype=np.float64).flatten()
            pairs = [(alb, blb), (alb, bub), (aub, blb), (aub, bub)]
            q_lo = np.min([_div_dir(x, y, -1.0) for x, y in pairs], axis=0)
            q_hi = np.max([_div_dir(x, y, 1.0) for x, y in pairs], axis=0)
            output_sets.append(Box(q_lo, q_hi))
        elif isinstance(sa, Star) and isinstance(sb, Star):
            output_sets.append(_div_stars_mccormick(sa, sb, lp_solver))
        else:
            raise NotImplementedError(
                f"Element-wise div not supported for "
                f"{type(sa).__name__} and {type(sb).__name__}"
            )
    return output_sets


def _div_stars_mccormick(sa: 'Star', sb: 'Star', lp_solver: Optional[str] = None) -> 'Star':
    """
    Element-wise division z = x / y of two Stars.

    Encodes the bilinear identity x_i = z_i * y_i with McCormick
    envelopes over the joint predicate system: fresh predicate
    variables z_i are bounded by interval division, and the four
    McCormick planes for the product z*y over
    [z_lb, z_ub] x [y_lb, y_ub] couple x, y and z. Sound
    over-approximation; raises if any denominator range straddles zero.

    Predicate systems are kept shared when identical and joined
    block-diagonally otherwise (same policy as _mul_stars_mccormick).
    """
    N = sa.dim
    if sb.dim != N:
        raise ValueError(
            f"McCormick div: operand dims differ ({sa.dim} vs {sb.dim}); "
            f"broadcasting must be resolved by the caller")

    if _same_predicate_system(sa, sb):
        n = sa.nVar
        sa_V, sb_V = sa.V, sb.V
        joint_C = (np.asarray(sa.C, dtype=np.float64).reshape(-1, n)
                   if np.asarray(sa.C).size else np.zeros((0, n)))
        joint_d = (np.asarray(sa.d, dtype=np.float64).reshape(-1, 1)
                   if np.asarray(sa.d).size else np.zeros((0, 1)))
        joint_pred_lb, joint_pred_ub = sa.predicate_lb, sa.predicate_ub
    else:
        joint_C, joint_d, joint_pred_lb, joint_pred_ub = \
            _join_predicates(sa, sb)
        n1, n2 = sa.nVar, sb.nVar
        n = n1 + n2
        sa_V = np.hstack([sa.V, np.zeros((sa.V.shape[0], n2))])
        sb_V = np.hstack([sb.V[:, :1],
                          np.zeros((sb.V.shape[0], n1)),
                          sb.V[:, 1:]])

    # Per-dimension ranges of numerator x and denominator y via LP (HiGHS,
    # see _mul_stars_mccormick)
    solver = _bound_lp_solver(lp_solver)
    a, b = _mccormick_operand_ranges(sa, solver, "numerator")
    c, d = _mccormick_operand_ranges(sb, solver, "denominator")

    # SOUNDNESS: pad the LP ranges outward (see _mul_stars_mccormick),
    # before the zero-straddle check so a denominator that reaches zero
    # within the LP tolerance is rejected.
    a, b = _outward_lp_ranges(a, b, sa_V[:, :n + 1])
    c, d = _outward_lp_ranges(c, d, sb_V[:, :n + 1])

    if np.any((c <= 0) & (d >= 0)):
        bad = int(np.argmax((c <= 0) & (d >= 0)))
        raise NotImplementedError(
            f"Element-wise Div: denominator range [{c[bad]}, {d[bad]}] "
            f"(dimension {bad}) straddles zero")

    # Interval division bounds for the quotient z (rounded outward)
    pairs = [(a, c), (a, d), (b, c), (b, d)]
    z_lb = np.min([_div_dir(x, y, -1.0) for x, y in pairs], axis=0)
    z_ub = np.max([_div_dir(x, y, 1.0) for x, y in pairs], axis=0)

    # Output star: z variables only
    new_V = np.hstack([np.zeros((N, n + 1)), np.eye(N)])

    constraint_blocks_C = []
    constraint_blocks_d = []
    if joint_C.size > 0:
        constraint_blocks_C.append(
            np.hstack([joint_C, np.zeros((joint_C.shape[0], N))]))
        constraint_blocks_d.append(joint_d)

    Vx = sa_V[:, 1:n + 1]
    cx = sa_V[:, 0]
    Vy = sb_V[:, 1:n + 1]
    cy = sb_V[:, 0]

    # McCormick planes for the identity x = z*y with z in [zl, zu] and
    # y in [c, d]; rows are over [alpha | z]. Each right-hand side is moved
    # outward by what rounding and the operands' rounding radii can take
    # from the row; x enters every row with the factor -1 or 1.
    reach = _predicate_reach(joint_pred_lb, joint_pred_ub, n)
    radius_x, radius_y = sa.rounding_radius.reshape(-1), sb.rounding_radius.reshape(-1)

    def slack(i, p, k):
        return _mccormick_row_slack(p, -1.0, k, Vy[i], Vx[i], cy[i], cx[i], reach,
                                    radius_y[i], radius_x[i])

    C_rows = []
    d_rows = []
    for i in range(N):
        zl, zu = z_lb[i], z_ub[i]

        # x >= zl*y + c*z - zl*c  =>  zl*y + c*z - x <= zl*c
        row = np.zeros(n + N)
        row[:n] = zl * Vy[i] - Vx[i]
        row[n + i] = c[i]
        C_rows.append(row)
        d_rows.append(zl * c[i] - zl * cy[i] + cx[i] + slack(i, zl, c[i]))

        # x >= zu*y + d*z - zu*d  =>  zu*y + d*z - x <= zu*d
        row = np.zeros(n + N)
        row[:n] = zu * Vy[i] - Vx[i]
        row[n + i] = d[i]
        C_rows.append(row)
        d_rows.append(zu * d[i] - zu * cy[i] + cx[i] + slack(i, zu, d[i]))

        # x <= zl*y + d*z - zl*d  =>  x - zl*y - d*z <= -zl*d
        row = np.zeros(n + N)
        row[:n] = Vx[i] - zl * Vy[i]
        row[n + i] = -d[i]
        C_rows.append(row)
        d_rows.append(-zl * d[i] + zl * cy[i] - cx[i] + slack(i, zl, d[i]))

        # x <= zu*y + c*z - zu*c  =>  x - zu*y - c*z <= -zu*c
        row = np.zeros(n + N)
        row[:n] = Vx[i] - zu * Vy[i]
        row[n + i] = -c[i]
        C_rows.append(row)
        d_rows.append(-zu * c[i] + zu * cy[i] - cx[i] + slack(i, zu, c[i]))

    constraint_blocks_C.append(np.array(C_rows))
    constraint_blocks_d.append(np.array(d_rows).reshape(-1, 1))

    new_C = np.vstack(constraint_blocks_C)
    new_d = np.vstack(constraint_blocks_d)

    if joint_pred_lb is not None:
        new_pred_lb = np.vstack([
            np.asarray(joint_pred_lb, dtype=np.float64).reshape(-1, 1),
            z_lb.reshape(-1, 1)])
        new_pred_ub = np.vstack([
            np.asarray(joint_pred_ub, dtype=np.float64).reshape(-1, 1),
            z_ub.reshape(-1, 1)])
    else:
        new_pred_lb = np.vstack([np.full((n, 1), -np.inf),
                                 z_lb.reshape(-1, 1)])
        new_pred_ub = np.vstack([np.full((n, 1), np.inf),
                                 z_ub.reshape(-1, 1)])

    return Star(new_V, new_C, new_d, new_pred_lb, new_pred_ub)


def _in_stored_order(s, constant: np.ndarray) -> np.ndarray:
    """
    One float64 value per entry of the set s, in the set's stored order, from
    a constant of one entry or of one value per entry in tensor order. The
    tensor order of an image set is (C, H, W) and its stored order is
    (H, W, C).

    Raises:
        NotImplementedError: A constant of another number of entries.
    """
    values = np.asarray(constant, dtype=np.float64).reshape(-1)
    if values.size == 1:
        return np.full(s.dim, values[0])
    if values.size != s.dim:
        raise NotImplementedError(
            f"a constant of {values.size} entries against a {type(s).__name__} of {s.dim} entries")
    if isinstance(s, (ImageStar, ImageZono)):
        return values.reshape(s.num_channels, s.height, s.width).transpose(1, 2, 0).reshape(-1)
    return values


def _mul_sets_by_constant(input_sets: List, scale: np.ndarray,
                          scale_error: Optional[np.ndarray] = None) -> List:
    """
    The sets times a constant, entry by entry (ONNX Mul and Div with a
    constant operand).

    A Star or a Zono (image sets included) keeps its predicate system; its
    center and generators are scaled in float64 and the rounding of that
    computation is added to the rounding radius (scale_shift). A Box takes
    each end from the product that gives it, rounded outward.

    Args:
        input_sets: The sets.
        scale: The constant, of one entry or of one value per entry in
            tensor order.
        scale_error: A bound on |real factor - scale| in the shape of scale,
            for a factor that is not a float64 number itself (the reciprocal
            of a divisor); None for a factor that is exactly scale. Not read
            for a Box.

    Returns:
        One scaled set per input set.

    Raises:
        NotImplementedError: A set type with no rule, or a constant of
            another number of entries than the set.
        ValueError: An entry of the constant or of the result overflows.
    """
    output_sets = []
    for s in input_sets:
        if isinstance(s, (Star, Zono, ImageStar, ImageZono)):
            factor = _in_stored_order(s, scale)
            es = None if scale_error is None else _in_stored_order(s, scale_error)
            output_sets.append(scale_shift(s, factor, np.zeros_like(factor), es))
        elif isinstance(s, Box):
            # Box: handle negative scale by taking min/max
            scale_col = np.asarray(scale, dtype=np.float64).reshape(-1, 1)
            new_lb = np.minimum(_mul_dir(scale_col, s.lb, -1.0),
                                _mul_dir(scale_col, s.ub, -1.0))
            new_ub = np.maximum(_mul_dir(scale_col, s.lb, 1.0),
                                _mul_dir(scale_col, s.ub, 1.0))
            output_sets.append(Box(new_lb, new_ub))
        else:
            raise NotImplementedError(
                f"Mul by constant not supported for {type(s).__name__}"
            )
    return output_sets


def _div_sets_by_constant(input_sets: List, divisor: np.ndarray) -> List:
    """
    The sets divided by a constant, entry by entry (ONNX Div whose second
    operand is a constant).

    A Box is divided directly, each quotient rounded outward. Another set is
    scaled by the float64 reciprocal of the divisor, and the distance of that
    number from the real reciprocal goes into the rounding radius.

    Args:
        input_sets: The sets.
        divisor: The divisor, of one entry or of one value per entry in
            tensor order.

    Returns:
        One set per input set.

    Raises:
        NotImplementedError: A divisor with a zero entry, or what
            _mul_sets_by_constant refuses.
    """
    divisor = np.asarray(divisor, dtype=np.float64).flatten()
    if np.any(divisor == 0):
        raise NotImplementedError("Div by a constant with a zero entry")
    reciprocal = 1.0 / divisor
    # The real reciprocal and its float64 rounding both lie between the
    # quotient rounded down and the quotient rounded up.
    ones = np.ones_like(divisor)
    reciprocal_error = _add_dir(_div_dir(ones, divisor, 1.0), -_div_dir(ones, divisor, -1.0), 1.0)
    output_sets = []
    for s in input_sets:
        if isinstance(s, Box):
            c = divisor.reshape(-1, 1)
            q_lo = np.minimum(_div_dir(s.lb, c, -1.0), _div_dir(s.ub, c, -1.0))
            q_hi = np.maximum(_div_dir(s.lb, c, 1.0), _div_dir(s.ub, c, 1.0))
            output_sets.append(Box(q_lo, q_hi))
        else:
            output_sets.extend(_mul_sets_by_constant([s], reciprocal, reciprocal_error))
    return output_sets


def _concat_sets(set_lists: List[List], axis: int, exact_at: Optional[str] = None) -> List:
    """
    Concatenate multiple lists of sets along a specified axis.

    Inputs whose predicate systems are identical share predicate
    variables and are stacked exactly; distinct systems are joined
    block-diagonally (:func:`_join_star_systems`). The pieces of the input
    lists are combined as in :func:`_add_sets` (:func:`_pair_set_lists`).

    Args:
        set_lists: List of lists of sets, one list per concat input,
                   e.g. [[s1_a, s1_b], [s2_a, s2_b]]
        axis: Concatenation axis (0 for feature dim of flat sets,
              2 for channel dim of ImageStar HWC)

    Returns:
        List of concatenated output sets
    """
    output_sets = []

    for combo in _pair_set_lists(set_lists):
        sets_to_concat = list(combo)

        first = sets_to_concat[0]
        kinds = sorted({type(s).__name__ for s in sets_to_concat})
        if len(kinds) > 1:
            raise NotImplementedError(
                f"Concat of sets of different types ({', '.join(kinds)})")
        if exact_at is not None:
            # A constant operand is a star over no variables and joins every
            # other operand exactly; the others must share one system.
            varied = [s for s in sets_to_concat if getattr(s, 'nVar', 1) > 0]
            if not isinstance(first, (Star, ImageStar)) or not all(
                    _same_predicate_system(varied[0], s) for s in varied[1:]):
                _refuse_exact(exact_at, "the concatenation of sets on different predicate systems")

        if isinstance(first, ImageStar):
            # Join predicate systems (exact when identical, block-
            # diagonal otherwise), then concatenate the joint-space V
            # tensors along the spatial axis.
            V_list, joint_C, joint_d, pred_lb, pred_ub = \
                _join_star_systems(sets_to_concat)
            n_cols = V_list[0].shape[1]
            V_imgs = [
                Vj.reshape(s.V.shape[0], s.V.shape[1], s.V.shape[2],
                           n_cols)
                for s, Vj in zip(sets_to_concat, V_list)
            ]
            V_out = np.concatenate(V_imgs, axis=axis)
            out = ImageStar(
                V_out, joint_C, joint_d, pred_lb, pred_ub,
                V_out.shape[0], V_out.shape[1], V_out.shape[2]
            )
            # Every entry keeps the rounding radius it had in its operand.
            out.rounding_radius = np.concatenate(
                [s.rounding_radius for s in sets_to_concat], axis=axis)
            output_sets.append(out)

        elif isinstance(first, Star):
            # Join predicate systems, then vstack the joint-space V
            # matrices (input-stacked order; the caller remaps rows for
            # inner-axis concats).
            V_list, joint_C, joint_d, pred_lb, pred_ub = \
                _join_star_systems(sets_to_concat)
            V_out = np.vstack(V_list)
            out = Star(V_out, joint_C, joint_d, pred_lb, pred_ub)
            out.rounding_radius = np.concatenate(
                [s.rounding_radius for s in sets_to_concat])
            output_sets.append(out)

        elif isinstance(first, ImageZono):
            # Generator columns from different branches cannot be
            # assumed to denote the same noise symbols — compose
            # block-diagonally (sound; drops cross-branch correlation).
            total_gen = sum(s.V.shape[1] for s in sets_to_concat)
            col_off = 0
            img_c_list = []
            img_V_list = []
            for s in sets_to_concat:
                h, w, c_ch = s.height, s.width, s.num_channels
                V_joint = np.zeros((s.V.shape[0], total_gen))
                V_joint[:, col_off:col_off + s.V.shape[1]] = s.V
                col_off += s.V.shape[1]
                img_c_list.append(s.c.reshape(h, w, c_ch))
                img_V_list.append(V_joint.reshape(h, w, c_ch, total_gen))

            c_cat = np.concatenate(img_c_list, axis=axis)
            V_cat = np.concatenate(img_V_list, axis=axis)

            h_out = c_cat.shape[0]
            w_out = c_cat.shape[1]
            c_out = c_cat.shape[2]

            c_flat = c_cat.reshape(-1, 1)
            V_flat = V_cat.reshape(-1, V_cat.shape[-1])

            out = ImageZono(c_flat, V_flat, h_out, w_out, c_out)
            out.rounding_radius = np.concatenate(
                [s.rounding_radius for s in sets_to_concat], axis=axis)
            output_sets.append(out)

        elif isinstance(first, Zono):
            # Same reasoning as ImageZono: block-diagonal generators.
            gens = [s.V for s in sets_to_concat]
            total_rows = sum(g.shape[0] for g in gens)
            total_cols = sum(g.shape[1] for g in gens)
            V_out = np.zeros((total_rows, total_cols))
            row_off = col_off = 0
            for g in gens:
                V_out[row_off:row_off + g.shape[0],
                      col_off:col_off + g.shape[1]] = g
                row_off += g.shape[0]
                col_off += g.shape[1]

            c_out = np.vstack([s.c for s in sets_to_concat])
            out = Zono(c_out, V_out)
            out.rounding_radius = np.concatenate(
                [s.rounding_radius for s in sets_to_concat])
            output_sets.append(out)

        elif isinstance(first, Box):
            # Box: vstack lb and ub
            lb_list = [s.lb for s in sets_to_concat]
            ub_list = [s.ub for s in sets_to_concat]
            lb_out = np.vstack(lb_list)
            ub_out = np.vstack(ub_list)

            out = Box(lb_out, ub_out)
            output_sets.append(out)

        else:
            raise NotImplementedError(
                f"Concat not supported for {type(first).__name__}"
            )

    return output_sets


def _handle_softmax_flat(
    module: Any,
    node: Any,
    node_values: Dict[str, List],
    node_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    exact_at: Optional[str] = None,
) -> Optional[List]:
    """Shape-aware Softmax for FLAT sets (the transformer attention softmax).

    Without a shape, the Softmax rule reads a flat set as one softmax over
    the last axis of a `(1, N)` tensor. The attention weights are a batched
    `(..., L, L)` softmax over a single axis, so the rule is given the tensor
    shape and the axis. Handles both the opset<=11 ONNX semantics (softmax over the flattened
    tail ``[axis, end)``) and the single-axis torch / opset>=13 semantics.

    Returns ``None`` (defer to the generic dispatcher) for ImageStar/ImageZono,
    LogSoftmax, or when shape metadata is unavailable.
    """
    cls = type(module).__name__
    is_v1v11 = cls == 'OnnxSoftmaxV1V11'
    if not (is_v1v11 or isinstance(module, nn.Softmax) or cls == 'OnnxSoftmax'):
        return None
    if getattr(module, 'is_log', False):
        return None
    first_arg = node.args[0] if node.args else None
    if not (hasattr(first_arg, 'name') and first_arg.name in node_values):
        return None
    input_sets = node_values[first_arg.name]
    if not input_sets:
        return None
    first = input_sets[0]
    shape = (node_shapes or {}).get(first_arg.name)
    # torch gives an nn.Softmax built without dim an axis by the rank of its
    # input: axis 0 for rank 0, 1 or 3, axis 1 otherwise.
    implicit = isinstance(module, nn.Softmax) and module.dim is None
    if implicit and (shape is None or isinstance(first, (ImageStar, ImageZono))):
        raise NotImplementedError(
            "nn.Softmax without dim: torch chooses the axis by the rank of the input, which "
            "is not followed for an image set or without the tensor shape; give dim")
    if isinstance(first, (ImageStar, ImageZono)):
        return None
    if shape is None:
        return None
    if exact_at is not None:
        _refuse_exact(exact_at, "the softmax of a set")
    shape = tuple(int(s) for s in shape)
    axis = getattr(module, 'axis', None)
    if axis is None:
        axis = getattr(module, 'dim', -1)
    if axis is None:
        axis = (0 if len(shape) in (0, 1, 3) else 1) if implicit else -1
    a = axis if axis >= 0 else axis + len(shape)
    if not (0 <= a < len(shape)):
        return None
    if is_v1v11:
        # opset<=11 Softmax(axis=a): coerce to 2D rows=[0,a), cols=[a,end) and
        # softmax over the flattened columns. For the attention axis (the last
        # one) this reduces to a per-row softmax over the key axis.
        rows = int(np.prod(shape[:a])) if a > 0 else 1
        cols = int(np.prod(shape[a:]))
        sm_shape, sm_axis = (rows, cols), -1
    else:
        # torch / opset>=13 Softmax: single-axis.
        sm_shape, sm_axis = shape, a
    if isinstance(first, Star):
        return softmax_star_approx(
            module, input_sets,
            NodeInputs(shapes=(sm_shape,), arguments={'axis': sm_axis}),
            RuleOptions())
    if isinstance(first, Zono):
        return softmax_zono_approx(
            module, input_sets,
            NodeInputs(shapes=(sm_shape,), arguments={'axis': sm_axis}),
            RuleOptions())
    if isinstance(first, Box):
        return softmax_box_approx(
            module, input_sets,
            NodeInputs(shapes=(sm_shape,), arguments={'axis': sm_axis}),
            RuleOptions())
    return None


def _const_set_like(template: Any, const_flat: np.ndarray) -> Any:
    """The one point ``const_flat`` as a flat set of ``template``'s type,
    over no variables of its own.

    Lets ONNX Concat bring a constant operand (e.g. the ViT cls token) into
    the set algebra, so that it occupies its entries. A Star over no
    predicate variables joins every piece of the other operands exactly and
    adds no block; a Zono without generators and a point Box do the same.
    A constant next to an image set is refused: the constant is a tensor in
    (channel, height, width) order and no image set is built from it.
    """
    const_flat = np.asarray(const_flat, dtype=np.float64).reshape(-1)
    if isinstance(template, Star):
        return Star(const_flat.reshape(-1, 1), np.zeros((0, 0)), np.zeros((0, 1)))
    if isinstance(template, Zono):
        return Zono(const_flat.reshape(-1, 1), np.zeros((const_flat.size, 0)))
    if isinstance(template, Box):
        return Box(const_flat.copy(), const_flat.copy())
    raise NotImplementedError(
        f"Concat with a constant operand is not supported for set type "
        f"{type(template).__name__}")


def _handle_onnx_concat(
    module: Any,
    node: Any,
    node_values: Dict[str, List],
    graph_module: fx.GraphModule,
    node_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
    exact_at: Optional[str] = None,
) -> Optional[List]:
    """
    Handle ONNX Concat operations.

    Collects sets from all input nodes, maps the ONNX axis (which includes
    the batch dimension) to the set axis, and calls _concat_sets. Constant
    operands (frozen initializers, e.g. the ViT cls token) are materialized
    as zero-uncertainty sets so they occupy their dimensions instead of being
    silently dropped.

    Args:
        module: OnnxConcat module (has .axis attribute)
        node: Graph node
        node_values: Dict mapping node names to lists of sets
        graph_module: owning GraphModule (to resolve constant operands)

    Returns:
        List of concatenated output sets, or None if inputs not found
    """
    onnx_axis = module.axis

    # A constant operand (e.g. the ViT cls token) is not in node_values. Find a
    # real set first to use as the predicate-system template, then materialize
    # any constant operands as zero-uncertainty sets. Dropping them would
    # undersize the concat output (the vit_2023 `_0_concat_2` bug: the set
    # stayed at 16 tokens while the shape said 17).
    template = None
    for arg in node.args:
        if hasattr(arg, 'name') and arg.name in node_values:
            sl = node_values[arg.name]
            if sl:
                template = sl[0]
                break

    # Collect set lists from all input arguments (in operand order)
    set_lists = []
    first_set = None
    shapes = []
    for arg in node.args:
        if hasattr(arg, 'name') and arg.name in node_values:
            sl = node_values[arg.name]
            set_lists.append(sl)
            shapes.append((node_shapes or {}).get(arg.name))
            if first_set is None and len(sl) > 0:
                first_set = sl[0]
        elif template is not None:
            # An operand with no sets must fold to a constant tensor;
            # skipping it would undersize the output and shift the operands
            # after it.
            try:
                const_np = np.asarray(
                    _get_parameter(graph_module, arg).numpy(),
                    dtype=np.float64)
            except Exception as exc:  # noqa: BLE001 — re-raised below
                raise NotImplementedError(
                    f"Concat {node.name!r}: operand "
                    f"{getattr(arg, 'name', arg)!r} has no reachable sets "
                    f"and could not be folded to a constant") from exc
            set_lists.append([_const_set_like(template, const_np.reshape(-1))])
            shp = (node_shapes or {}).get(arg.name)
            shapes.append(shp if shp is not None else tuple(const_np.shape))

    if not set_lists or first_set is None:
        return None

    # Map ONNX axis (with batch dim) to set axis
    if isinstance(first_set, (ImageStar, ImageZono)):
        # The tensor of an image set is (1, C, H, W); the set stores
        # (H, W, C).
        axis = _image_tensor_axis(onnx_axis, f"Concat {node.name!r}")
        return _concat_sets(set_lists, {1: 2, 2: 0, 3: 1}[axis], exact_at)

    # Flat sets: _concat_sets stacks inputs in order, which equals
    # concat along the OUTERMOST axis. With the true tensor shapes
    # known, remap rows exactly for inner-axis concats.
    stacked = _concat_sets(set_lists, 0, exact_at)
    if shapes and all(s is not None for s in shapes):
        rank = len(shapes[0])
        axis = onnx_axis % rank
        base = 0
        blocks = []
        for shp in shapes:
            sz = int(np.prod(shp))
            blocks.append(np.arange(sz).reshape(tuple(shp)) + base)
            base += sz
        rows = np.concatenate(blocks, axis=axis).flatten()
        for s in stacked:
            if s.dim != base:
                raise ValueError(
                    f"Concat {node.name!r}: the recorded shapes {shapes} hold {base} "
                    f"entries but the stacked set has dim {s.dim}")
        if np.array_equal(rows, np.arange(base)):
            return stacked
        return _select_rows(stacked, rows, base)
    if onnx_axis not in (0, 1):
        raise NotImplementedError(
            f"Concat along axis {onnx_axis} requires tensor shape "
            f"metadata, which is unavailable for node {node.name!r}")
    return stacked


def _image_tensor_axis(axis: int, what: str) -> int:
    """The axis of the (1, C, H, W) tensor of an image set that an ONNX
    axis names, as 1, 2 or 3. The batch axis is refused."""
    if not -4 <= axis < 4:
        raise ValueError(f"{what}: axis {axis} of a tensor of 4 axes")
    axis = axis % 4
    if axis == 0:
        raise NotImplementedError(f"{what}: the batch axis of an image set")
    return axis


def _image_index_tensor(s: Union[ImageStar, ImageZono]) -> np.ndarray:
    """The (1, C, H, W) tensor that holds, at each entry, the position of
    that entry in the stored (H, W, C) order of the image set."""
    h, w, c = s.height, s.width, s.num_channels
    return np.arange(h * w * c).reshape(h, w, c).transpose(2, 0, 1)[None]


def _image_from_index_tensor(s: Union[ImageStar, ImageZono], index: np.ndarray,
                             what: str) -> Union[ImageStar, ImageZono]:
    """The image set of the tensor whose entries are the entries of ``s``
    that `index` names (positions in the stored order of ``s``, as
    _image_index_tensor gives them): an exact selection over the same
    variables, each entry with its rounding radius."""
    if index.ndim != 4 or index.shape[0] != 1:
        raise NotImplementedError(
            f"{what}: the result of shape {tuple(index.shape)} is not one image")
    if index.size == 0:
        raise NotImplementedError(f"{what}: the result has no entries")
    _, c, h, w = index.shape
    rows = index[0].transpose(1, 2, 0).reshape(-1)
    radius = s.rounding_radius.reshape(-1)[rows].reshape(h, w, c)
    if isinstance(s, ImageStar):
        V = np.ascontiguousarray(
            s.V.reshape(-1, s.V.shape[-1])[rows].reshape(h, w, c, -1))
        return ImageStar._trusted(V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                                  rounding_radius=radius, token=s.token)
    return ImageZono._trusted(s.c[rows], s.V[rows], h, w, c, rounding_radius=radius)


def _onnx_slice(tensor: np.ndarray, starts: np.ndarray, ends: np.ndarray, axes: np.ndarray,
                steps: np.ndarray) -> np.ndarray:
    """The entries of `tensor` that an ONNX Slice of opset 10 or later
    keeps. A start or an end below zero counts from the end of its axis; for
    a step above zero both are then clamped to [0, length], for a step below
    zero the start to [0, length - 1] and the end to [-1, length - 1]."""
    if not len(starts) == len(ends) == len(axes) == len(steps):
        raise ValueError("Slice: starts, ends, axes and steps differ in length")
    for start, end, axis, step in zip(starts, ends, axes, steps):
        start, end, axis, step = int(start), int(end), int(axis), int(step)
        if step == 0 or not -tensor.ndim <= axis < tensor.ndim:
            raise ValueError(f"Slice: step {step} on axis {axis} of {tensor.ndim} axes")
        length = tensor.shape[axis]
        start = start + length if start < 0 else start
        end = end + length if end < 0 else end
        if step > 0:
            start, end = min(max(start, 0), length), min(max(end, 0), length)
        else:
            start, end = min(max(start, 0), length - 1), min(max(end, -1), length - 1)
        tensor = np.take(tensor, np.arange(start, end, step), axis=axis)
    return tensor


def _handle_onnx_slice(
    module: Any,
    node: Any,
    node_values: Dict[str, List],
    graph_module: fx.GraphModule,
    node_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
) -> Optional[List]:
    """
    Handle ONNX Slice operations: an exact selection of entries.

    Args:
        module: OnnxSlice (opset 10 and later: starts, ends, axes and steps
            are node arguments) or OnnxSliceV9 (they are stored in the module)
        node: Graph node
        node_values: Dict mapping node names to lists of sets
        graph_module: Parent graph module (for parameter extraction)
        node_shapes: The recorded tensor shape of every node

    Returns:
        List of sliced output sets, or None if inputs not found

    Raises:
        NotImplementedError: the slice parameters are not constants, a flat
            set has no recorded tensor shape, the result has no entries, or
            the slice of an image set does not leave one image.
    """
    first_arg = node.args[0]
    if not (hasattr(first_arg, 'name') and first_arg.name in node_values):
        return None
    input_sets = node_values[first_arg.name]
    what = f"Slice {node.name!r}"

    # The entries the Slice keeps are read on a tensor of positions.
    if isinstance(module, OnnxSliceV9):
        # Opset 9 and earlier: the slices are stored in the module, all of
        # step 1, where torch's indexing is the ONNX rule.
        def kept(index: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return module(torch.from_numpy(index)).numpy()
    else:
        # Opset 10 and later: starts, ends, axes and steps are inputs of the
        # node; onnx2torch passes one that follows an omitted input by keyword.
        names = ('starts', 'ends', 'axes', 'steps')
        given = dict(zip(names, node.args[1:]))
        given.update(node.kwargs)
        if set(given) - set(names) or 'starts' not in given or 'ends' not in given:
            raise NotImplementedError(f"{what}: inputs {sorted(given)}")
        try:
            values = {name: _get_parameter(graph_module, arg).numpy().astype(np.int64).reshape(-1)
                      for name, arg in given.items() if arg is not None}
        except Exception as exc:  # noqa: BLE001 — re-raised below
            raise NotImplementedError(
                f"{what}: its starts, ends, axes or steps are not constants") from exc
        count = len(values['starts'])
        axes = values.get('axes', np.arange(count))
        steps = values.get('steps', np.ones(count, dtype=np.int64))

        def kept(index: np.ndarray) -> np.ndarray:
            return _onnx_slice(index, values['starts'], values['ends'], axes, steps)

    if isinstance(input_sets[0], (ImageStar, ImageZono)):
        return [_image_from_index_tensor(s, kept(_image_index_tensor(s)), what)
                for s in input_sets]

    in_shape = (node_shapes or {}).get(first_arg.name)
    if in_shape is None:
        raise NotImplementedError(
            f"{what}: the tensor shape of {first_arg.name!r} is not known, so its axes cannot "
            f"be read on a flat set; give input_shape")
    size = int(np.prod(in_shape))
    rows = kept(np.arange(size).reshape(tuple(in_shape))).reshape(-1)
    if rows.size == 0:
        raise NotImplementedError(f"{what}: the result has no entries")
    return _select_rows(input_sets, rows, size)


def _handle_onnx_split(
    module: Any,
    node: Any,
    node_values: Dict[str, List],
    graph_module: fx.GraphModule,
    node_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
) -> Optional[List[List]]:
    """
    Handle ONNX Split operations.

    Supports OnnxSplit (v2/v11) and OnnxSplit13.

    Args:
        module: OnnxSplit or OnnxSplit13 module
        node: Graph node
        node_values: Dict mapping node names to lists of sets
        graph_module: Parent graph module (for parameter extraction)

    Returns:
        List of lists: [[chunk0_sets], [chunk1_sets], ...] — one list per
        split output, None in the place of a chunk with no entries — or None
        if inputs not found
    """
    first_arg = node.args[0]
    if not (hasattr(first_arg, 'name') and first_arg.name in node_values):
        return None
    input_sets = node_values[first_arg.name]
    first_set = input_sets[0]
    what = f"Split {node.name!r}"

    # Determine split sizes
    split_sizes = None
    onnx_axis = module.axis

    if isinstance(module, OnnxSplit13):
        # OnnxSplit13: split sizes from second argument (dynamic) or even division
        if len(node.args) > 1:
            split_tensor = _get_parameter(graph_module, node.args[1])
            split_sizes = split_tensor.numpy().astype(int).tolist()
        else:
            # Even division by num_splits
            split_sizes = None  # handled below

    elif isinstance(module, OnnxSplit):
        # OnnxSplit: split sizes from module.split attribute
        if module.split is not None:
            split_sizes = list(module.split)
        else:
            split_sizes = None  # handled below

    # The chunks are read on a tensor of positions, split along the true
    # tensor axis; each chunk is an exact selection of entries.
    image = isinstance(first_set, (ImageStar, ImageZono))
    if image:
        in_shape = (1, first_set.num_channels, first_set.height, first_set.width)
        axis = _image_tensor_axis(onnx_axis, what)
        for s in input_sets:
            if (1, s.num_channels, s.height, s.width) != in_shape:
                raise ValueError(f"{what}: the pieces of its input differ in shape")
    else:
        in_shape = (node_shapes or {}).get(first_arg.name)
        if in_shape is None or len(in_shape) == 0:
            raise NotImplementedError(
                f"{what}: the tensor shape of {first_arg.name!r} is not known, so its axis "
                f"cannot be read on a flat set; give input_shape")
        in_shape = tuple(int(v) for v in in_shape)
        axis = onnx_axis % len(in_shape)
    sizes = split_sizes
    if sizes is None:
        num_splits = module.num_splits
        if in_shape[axis] % num_splits != 0:
            raise ValueError(
                f"Split: axis length {in_shape[axis]} (shape "
                f"{tuple(in_shape)}, axis {axis}) is not divisible "
                f"into {num_splits} equal chunks")
        sizes = [in_shape[axis] // num_splits] * num_splits
    if sum(sizes) != in_shape[axis]:
        raise ValueError(
            f"Split sizes {sizes} do not sum to axis length "
            f"{in_shape[axis]} (shape {tuple(in_shape)}, axis {axis})")
    if any(size < 0 for size in sizes):
        raise ValueError(f"{what}: sizes {sizes}")
    # A chunk with no entries has no set; its place holds None, and the walk
    # refuses a node that reads it.
    cuts = np.cumsum(sizes)[:-1]
    if image:
        return [None if chunk.size == 0
                else [_image_from_index_tensor(s, chunk, what) for s in input_sets]
                for chunk in np.split(_image_index_tensor(first_set), cuts, axis=axis)]
    size = int(np.prod(in_shape))
    return [None if chunk.size == 0 else _select_rows(input_sets, chunk.flatten(), size)
            for chunk in np.split(np.arange(size).reshape(in_shape), cuts, axis=axis)]
