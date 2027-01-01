"""
Unified reachability analysis for neural networks.

This module provides the core reachability computation engine that routes
computation based on set type and handles both standard PyTorch models
and ONNX GraphModules.
"""

import contextlib
import copy
import functools
import inspect
import itertools
import logging
import operator
import time
import warnings
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Callable, Dict, Iterable, Iterator, List, Literal, Mapping, Optional, Tuple, Union

import numpy as np
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
import torch.utils._pytree as pytree

from n2v._budget import check_time
from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.sets import Star, Zono, Box, Hexatope, ImplicitStar, Octatope
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.sets.star import fresh_predicate_tag
from n2v.nn.function_calls import InPlaceProxy, MemoryWatch, calls_as_layers, writes_in_place
from n2v.nn.kan import KANLinear
from n2v.nn.neural_ode import NeuralODE
from n2v.nn.same_calls import require_same_calls
from n2v.nn.layer_ops.dispatcher import (reach_layer, rule_name, with_finite_predicate_box,
                                         with_finite_predicate_boxes)
from n2v.utils.bounds_precomputation import compute_intermediate_bounds
from n2v.utils.model_preprocessing import model_number_type, refuse_changed_call, refuse_training_mode
from n2v.utils.ns_certificate import require_gradual_underflow

# Profiler hooks (no-op when profiling is disabled)
from n2v.profiling import region, PHASE
from n2v.probabilistic.clopper_pearson import ClopperPearsonReachConfig, clopper_pearson_reach
from n2v.probabilistic.conformal_reach import ConformalReachConfig, conformal_reach
from n2v.probabilistic.flow.reach import FlowReachConfig, flow_reach
from n2v.probabilistic.scenario import ScenarioReachConfig, scenario_reach
from n2v.reachability.layers._layout import entry_count
from n2v.reachability.layers.reshape import TensorReshape
from n2v.reachability.registry import RULES, layer_word
from n2v.reachability.rule import NodeInputs, RuleOptions, check_kan_options, check_relaxation, check_smooth_method
from n2v.results import LayerRecord, ProvenEmpty, ReachResult, RunRecord
from n2v.utils.predicate_cone import append_rows

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclasses used by :func:`reach_pytorch_model` to bundle
# per-method kwargs (validated via :func:`_validate_reach_config`).
# ---------------------------------------------------------------------------


# The fields of ReachConfig that are options of a run.
_CONFIG_FIELDS = ('lp_solver', 'verbose', 'parallel', 'n_workers', 'relax_factor',
                  'relax_method', 'smooth_method', 'solver', 'layer_methods', 'bounds_prepass',
                  'kan_split', 'kan_max_stars', 'kan_tighten')
# The layer words whose node has several operands: every argument of the call
# is a list of sets or a constant of the graph.
_OPERAND_WORDS = ('Add', 'Sub', 'Mul', 'Div', 'MatMul', 'Concat', 'Pow', 'Compare', 'Where')
# The layer words whose rules return sets over the predicate variables of
# their input: affine maps and selections of entries.
_KEEPS_PREDICATES = frozenset({
    'Linear', 'LinearNeuralODE', 'Conv1d', 'Conv2d', 'ConvTranspose2d', 'AvgPool2d', 'GlobalAvgPool', 'BatchNorm',
    'Flatten', 'Reshape', 'Transpose', 'Squeeze', 'Unsqueeze', 'Slice', 'Gather', 'Split', 'Pad',
    'Upsample', 'Identity', 'Dropout', 'Cast', 'Neg', 'ReduceSum', 'ReduceMean',
    'Add', 'Sub', 'Mul', 'Div', 'MatMul', 'Concat',
})
# The keywords of a sound reach that are no option of the run: they describe
# the model or drive the walk.
_WALK_KEYWORDS = ('input_shape', '_on_layer_input', '_record')


def _run_header(input_set, method: str, layer_methods: Mapping[str, str],
                weight_types: List[str], onnx_input_type: Optional[str] = None) -> str:
    """The first line of the record of a run."""
    text = f"reach: method {method!r}"
    if layer_methods:
        text += f", layer_methods {dict(layer_methods)!r}"
    count = entry_count(input_set)
    text += f"; input {type(input_set).__name__}, {count} dimension{'' if count == 1 else 's'}"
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
    stored = input_set.lb if isinstance(input_set, Box) else getattr(input_set, 'generators', None)
    if stored is not None:
        text += f"; run precision {stored.dtype}"
    text += f"; weights {' and '.join(weight_types) if weight_types else 'none'}"
    if onnx_input_type is not None:
        text += f"; ONNX input type {onnx_input_type}"
    return text


def _run_result(output_sets: List, record: RunRecord) -> str:
    """The last line of the record of a run: the output sets, and whether
    their union is exact."""
    count = len(output_sets)
    kinds = sorted({type(s).__name__ for s in output_sets})
    if len(kinds) == 1:
        name = kinds[0]
        if count != 1:
            name += 'es' if name.endswith('x') else 's'
        text = f"result: {count} {name}"
    else:
        text = f"result: {count} sets" + (f" ({' and '.join(kinds)})" if kinds else "")
    loose = sum(not row.exact for row in record.layers)
    if not loose:
        return text + ", exact"
    return text + f", over-approximation at {loose} of {len(record.layers)} layers"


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
    graph_module = with_layers_for_calls(graph_module)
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


def reach(model, input_set, method: str, *, config=None, input_shape: Optional[tuple] = None):
    """
    The reachable sets of a model over an input set.

    Args:
        model: A torch module, or a NeuralNetwork, whose graph and input
            size are used.
        input_set: The input set: a Star, an ImageStar, a Zono, an
            ImageZono, a Box, a Hexatope or an Octatope for the sound
            methods; a Box for the probabilistic ones.
        method: 'approx' or 'exact' for sets that hold every output;
            'conformal', 'clopper_pearson', 'scenario' or 'flow_matching'
            for a probabilistic set.
        config: The options of the run: a ReachConfig for 'approx' and
            'exact', a ConformalReachConfig for 'conformal', a
            ClopperPearsonReachConfig for 'clopper_pearson', a
            ScenarioReachConfig for 'scenario', a
            FlowReachConfig for 'flow_matching'; None for the defaults.
        input_shape: The shape of the model's input without the batch
            axis, for a flat input set in front of a layer that reads the
            shape. The probabilistic methods draw their samples in it. Left
            out, the input size of a NeuralNetwork is used.

    Returns:
        A ReachResult for 'approx' and 'exact'; for a probabilistic
        method what `conformal_reach`, `clopper_pearson_reach`,
        `scenario_reach` or `flow_reach` returns.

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
        if method in ('approx', 'exact'):
            traced = getattr(handle, '_graph_for', None)        # traced once by the handle
            model = model if traced is None else traced(dummy_shapes(input_set, input_shape))
    options = {} if config is None else {'config': config}
    if method not in ('approx', 'exact'):
        return reach_pytorch_model(model, input_set, method, input_shape=input_shape, **options)
    record = RunRecord()
    started = time.perf_counter()
    sets = reach_pytorch_model(model, input_set, method, input_shape=input_shape,
                               _record=record, **options)
    return ReachResult(sets, method, record, time.perf_counter() - started)


@dataclass(frozen=True)
class ReachConfig:
    """Configuration for sound reachability via :meth:`NeuralNetwork.reach`.

    Used with sound methods ``'exact'`` (Star-only) and ``'approx'``
    (Star, Box, Zono, Hexatope, Octatope). Probabilistic methods use
    their own config classes: ``'flow_matching'`` -> ``FlowReachConfig``,
    ``'conformal'`` -> ``ConformalReachConfig``, ``'clopper_pearson'`` ->
    ``ClopperPearsonReachConfig`` and ``'scenario'`` -> ``ScenarioReachConfig``.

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
        smooth_method: How the approximate rules of a star enclose smooth
            functions. 'standard' (the default): each layer in its own way;
            a product of two sets by MatMul and a Softmax return a box over
            new variables. 'band': the affine map around the middle of the
            input ranges plus a bound of the rest, for MatMul and Mul of two
            sets, Softmax, LayerNorm, RMSNorm, Sigmoid, Tanh, GELU, SiLU, Erf
            and Clip. It keeps what ties the outputs to the inputs, so it is much
            tighter on attention blocks with a small input set, and it solves
            no LP.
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
        bounds_prepass: A pass over the network before the reach, which
            bounds the input of every ReLU and LeakyReLU. The star rules of
            the two layers solve no LP for a neuron whose side these bounds
            decide. 'none' (the default) runs no pass, 'interval' runs
            interval arithmetic, 'zonotope' runs a zonotope reach.
        kan_split: KAN layers on a star under 'approx' only. True cuts the
            star at the knots of the splines before the edges are relaxed:
            more stars and a tighter union. None (the default) and False
            keep one star.
        kan_max_stars: KAN layers only: the largest number of stars that a
            layer makes of one star. The exact rule stops with an error
            when it is not enough; with kan_split the rest is relaxed
            without cuts. None sets no limit for 'exact' and 4096 for
            kan_split.
        kan_tighten: KAN layers on a star under 'approx' only. True also
            bounds each relaxed edge by its own range: tighter, with one
            variable per edge. None (the default) does so for layers with
            up to 256 relaxed edges.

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
    smooth_method: str = 'standard'
    solver: Optional[str] = None
    layer_methods: Mapping[str, str] = field(default_factory=dict)
    bounds_prepass: str = 'none'
    kan_split: Optional[bool] = None
    kan_max_stars: Optional[int] = None
    kan_tighten: Optional[bool] = None

    def __post_init__(self):
        if self.method not in ('exact', 'approx'):
            raise ValueError(
                f"ReachConfig.method must be 'exact' or 'approx', "
                f"got {self.method!r}"
            )
        check_relaxation(self.relax_method, self.relax_factor)
        check_kan_options(self.kan_split, self.kan_max_stars, self.kan_tighten)
        check_smooth_method(self.smooth_method)
        for key, value in dict(self.layer_methods).items():
            if not isinstance(key, str) or value not in ('exact', 'approx'):
                raise ValueError(
                    f"ReachConfig.layer_methods maps a layer reference or a layer type to "
                    f"'exact' or 'approx', got {key!r}: {value!r}")
        if self.bounds_prepass not in ('none', 'interval', 'zonotope'):
            raise ValueError(
                f"ReachConfig.bounds_prepass must be 'none', 'interval' or 'zonotope', "
                f"got {self.bounds_prepass!r}")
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
    elif method == 'clopper_pearson':
        expected_cls = ClopperPearsonReachConfig
    elif method == 'scenario':
        expected_cls = ScenarioReachConfig
    else:
        raise ValueError(
            f"unknown reach method: {method!r}. "
            f"Known: 'exact', 'approx', 'flow_matching', 'conformal', "
            f"'clopper_pearson', 'scenario'."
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

# Every method name that reach accepts.
_REACH_METHODS = ('exact', 'approx', 'conformal', 'clopper_pearson', 'scenario', 'flow_matching')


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
            - 'clopper_pearson': Probabilistic reachability by the exact binomial bound on
              a candidate box (Box only -> one ProbabilisticBox)
            - 'scenario': Probabilistic reachability by the scenario approach, the smallest
              box around all samples (Box only -> one ProbabilisticBox)
            - 'flow_matching': Probabilistic reachability by flow matching and conformal
              calibration (Box only -> one ProbabilisticSet)
        **kwargs: Method-specific arguments:
            - lp_solver: LP solver to use
            - verbose: 'display' to show progress
            - parallel: Enable parallel processing (Star)
            - n_workers: Number of parallel workers
            - relax_factor: Relaxation factor for approx methods
            - relax_method: Relaxation strategy
            - smooth_method: 'standard' or 'band', see ReachConfig

            For the probabilistic methods: the fields of
            ConformalReachConfig, ClopperPearsonReachConfig,
            ScenarioReachConfig or FlowReachConfig, as keywords or as one ``config=`` object.

    Returns:
        List of output sets of the input's type for 'exact' and 'approx';
        one ProbabilisticBox for 'conformal', 'clopper_pearson' and 'scenario'; one ProbabilisticSet for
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

    if method in ('conformal', 'clopper_pearson', 'scenario', 'flow_matching'):
        model = _on_flat_samples(model, kwargs.pop('input_shape', None), input_set)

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

    if method == 'clopper_pearson':
        # Candidate box certified by the exact binomial tail bound.
        if not isinstance(input_set, Box):
            raise TypeError(
                f"method='clopper_pearson' requires Box input, "
                f"got {type(input_set).__name__}"
            )
        config = kwargs.pop('config', None)
        config = _validate_reach_config(method, config, **kwargs)
        return clopper_pearson_reach(model, input_set, config)

    if method == 'scenario':
        # Smallest box around all samples, certified by the scenario approach.
        if not isinstance(input_set, Box):
            raise TypeError(
                f"method='scenario' requires Box input, "
                f"got {type(input_set).__name__}"
            )
        config = kwargs.pop('config', None)
        config = _validate_reach_config(method, config, **kwargs)
        return scenario_reach(model, input_set, config)

    require_gradual_underflow()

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
        input_set, _empty = with_finite_predicate_box(input_set, kwargs.get('lp_solver'))
        if _empty:
            record.result = _run_result([], record)
            logger.info(record.result)
            return ProvenEmpty()

    # n2v never switches the mode of a model: a Dropout or a BatchNorm in
    # training mode is refused here, before any work.
    refuse_training_mode(model)

    # The set type and the method.
    if not isinstance(input_set, (Star, ImageStar, ImplicitStar, Zono, ImageZono, Box, Hexatope, Octatope)):
        raise TypeError(
            f"Unsupported input set type: {type(input_set).__name__}. "
            f"Supported types: Star, ImageStar, ImplicitStar, Zono, ImageZono, Box, Hexatope, Octatope"
        )
    if method == 'exact' and not isinstance(input_set, (Star, ImageStar)):
        raise UnsupportedError(
            f"method='exact' has no rules for a {type(input_set).__name__}; "
            f"use method='approx'")

    model = trace_model(model, dummy_shapes(input_set, kwargs.get('input_shape')))

    with region("reach", PHASE):
        output_sets = _handle_graphmodule(model, [input_set], method, **kwargs)
    record.result = _run_result(output_sets, record)
    logger.info(record.result)
    return output_sets if output_sets else ProvenEmpty()


class _Tracer(fx.Tracer):
    """Traces a network the way it is called here, with one input: every
    other parameter of its forward has its default. fx.symbolic_trace makes
    an input of each parameter, and a forward that tests ``mask is None``
    then takes the branch with a mask. A NeuralODE and a KANLinear are one
    layer of the graph each. ``a += b`` stays an in-place call."""

    def proxy(self, node: fx.Node) -> fx.Proxy:
        return InPlaceProxy(node, self)

    def is_leaf_module(self, module: nn.Module, name: str) -> bool:
        return isinstance(module, (KANLinear, NeuralODE)) or super().is_leaf_module(module, name)

    def create_args_for_root(self, root_fn, is_module, concrete_args=None):
        fn, args = super().create_args_for_root(root_fn, is_module, concrete_args)
        parameters = inspect.signature(root_fn).parameters
        for k in range(2, len(args)):    # behind the network and its input
            name = args[k].node.target
            if name in parameters and parameters[name].default is not inspect.Parameter.empty:
                self.graph.erase_node(args[k].node)
                args[k] = parameters[name].default
        return fn, args


def _refuse_changed_call(model: nn.Module) -> None:
    """Refuse a network whose call is more than the forward of its class. The
    trace and the walk read that forward (or the graph of a GraphModule) and
    would drop the rest. A hook on a module inside is part of the trace, or
    :func:`_refuse_changed_layers` refuses the layer that has it.

    Raises:
        UnsupportedError: The network has a forward hook or pre-hook, a
            forward on the instance, or a class with its own ``__call__``.
    """
    if model._forward_hooks or model._forward_pre_hooks:
        what = "has a forward hook"
    elif 'forward' in vars(model):
        what = "carries a forward of its own on the instance"
    elif not isinstance(model, fx.GraphModule) and type(model).__call__ is not nn.Module.__call__:
        what = "defines its own __call__"
    else:
        return
    raise UnsupportedError(
        f"the network ({type(model).__name__}) {what}; reachability follows the forward of its "
        f"class only, so move that computation into the forward")


def _refuse_changed_layers(graph_module: fx.GraphModule) -> None:
    """Refuse a graph with a layer whose call is more than the forward of its
    class (`refuse_changed_call`). A graph names the layer, and whoever reads
    the weights of the layer would drop the rest.

    Raises:
        UnsupportedError: A layer has a hook or a forward on the instance, or
            torch's global hooks are set.
    """
    for node in graph_module.graph.nodes:
        if node.op == 'call_module':
            for module in graph_module.get_submodule(node.target).modules():
                refuse_changed_call(module)


def _trace(root: nn.Module, name: str) -> fx.GraphModule:
    """One trace of a module. torch.fx keeps the tensors that forward makes as
    attributes of the module; the graph has its own, so they are taken away."""
    before, tracer = set(vars(root)) | set(root._buffers), _Tracer()
    graph = tracer.trace(root)
    traced = fx.GraphModule(tracer.root, graph, name)
    traced.meta['number_type'] = model_number_type(root)
    for made in (set(vars(root)) | set(root._buffers)) - before:
        if made.startswith('_tensor_constant'):
            delattr(root, made)
    return traced


@contextlib.contextmanager
def _comes_back(root: nn.Module):
    """Gives a network back as it was. Its forward runs during a trace, and may store a value in the network, which is
    then a stand-in of torch.fx."""
    kept = [(held, copy.copy(held)) for module in root.modules()
            for held in (vars(module), module._parameters, module._buffers, module._modules)]
    values = [(buffer, buffer._version, buffer.clone()) for buffer in root.buffers()]
    try:
        yield
    finally:
        for held, before in kept:
            if len(held) != len(before) or any(held.get(name) is not value for name, value in before.items()):
                held.clear()
                held.update(before)
        with torch.no_grad():
            for buffer, version, value in values:
                if buffer._version != version:
                    buffer.copy_(value)


def _same_values(first: torch.Tensor, second: torch.Tensor) -> bool:
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    return bool(((first == second) | ((first != first) & (second != second))).all())


def _changes_from_call_to_call(root: nn.Module, traced: fx.GraphModule) -> bool:
    """Whether a second trace differs from the first or writes to a stored
    tensor. A trace runs forward once and keeps the values it makes, which are
    those of one call only when they come from a random generator or a counter."""
    def stored():
        return {name: (id(value), value._version) for name, value in _stored_tensors(root)}

    before = stored()
    again = _trace(root, type(root).__name__)
    nodes, others = list(traced.graph.nodes), list(again.graph.nodes)
    if stored() != before or len(nodes) != len(others):
        return True
    place, other_place = ({node: index for index, node in enumerate(side)} for side in (nodes, others))
    for node, other in zip(nodes, others):
        if node.op != other.op or fx.map_arg((node.args, node.kwargs), place.__getitem__) != fx.map_arg(
                (other.args, other.kwargs), other_place.__getitem__):
            return True
        if node.op == 'get_attr':
            first, second = (operator.attrgetter(n.target)(g) for n, g in ((node, traced), (other, again)))
            if first is not second and not (
                    torch.is_tensor(first) and torch.is_tensor(second) and _same_values(first, second)):
                return True
        elif node.target != other.target:
            return True
    return False


def trace_model(model: nn.Module, shapes: Iterable[Tuple[int, ...]] = ()) -> fx.GraphModule:
    """
    The model as a torch.fx graph: the model itself when it is a
    GraphModule (a model loaded from ONNX is one), else its symbolic trace
    with the defaults of all parameters behind the input. A call of a
    function or of a tensor method that has a layer with the same meaning
    (``a + b``, ``torch.cat``, ``x.softmax(-1)``) is that layer in the graph.

    A GraphModule stands for the function it computes itself. The trace of
    torch.fx.symbolic_trace writes ``a += b`` as ``a + b``, which is another
    function when a second name of ``a`` is read later; this function records
    the write, so give it the model and not that trace.

    `shapes` are the shapes that the input tensor may have. With them the
    network and its trace run once, and their calls are compared
    (`n2v.nn.same_calls`). A proof about the network needs that: a forward
    that asks ``isinstance(x, torch.Tensor)`` takes another way in a trace.

    Raises:
        UnsupportedError: The network or one of its layers changes its own
            call, for example by a forward hook, which the graph would not show.
            Or its forward computes with values that change from call to call,
            or calls other functions than its trace.
        TypeError: torch.fx cannot trace the model.
    """
    traced, compare = trace_and_check(model)
    compare(shapes)
    return with_layers_for_calls(traced)


def trace_and_check(model: nn.Module) -> Tuple[fx.GraphModule, Callable[[Iterable[Tuple[int, ...]]], None]]:
    """The trace of `trace_model` before its calls become layers, and the
    function that compares it with the network on given input shapes. So a
    caller that keeps both compares a new shape without a new trace."""
    _refuse_changed_call(model)
    if isinstance(model, fx.GraphModule):
        _refuse_changed_layers(model)
        return model, functools.partial(_require_same_calls, model, model)
    # torch traces through the outermost module, whatever its class.
    root = nn.Sequential(model) if isinstance(model, KANLinear) else model
    # The trace runs the forward on the stored tensors themselves, and with the random numbers of torch.
    stored = {name: value.detach().clone() for name, value in _stored_tensors(root) if value.layout is torch.strided}
    drawn, written, changing = torch.get_rng_state(), [], False
    try:
        with _comes_back(root):
            try:
                traced = _trace(root, type(model).__name__)
            finally:
                written = _restore_stored(root, stored)
            is_random = not torch.equal(drawn, torch.get_rng_state())
            changing = not written and not is_random and _changes_from_call_to_call(root, traced)
    except UnsupportedError:
        raise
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
    if written:
        raise UnsupportedError(
            f"the forward of the network writes into its "
            f"{'parameter' if written[0] in dict(root.named_parameters()) else 'buffer'} {written[0]!r}. "
            f"Write the result to a local name")
    if is_random:
        raise UnsupportedError(
            "the forward of the network draws random numbers. Draw them once and store them with register_buffer")
    if changing:
        raise UnsupportedError(
            f"the forward of {type(model).__name__} computes with values that change from call to call, such as a "
            f"random number or a count of its calls; reachability follows one function, so make them inputs of the "
            f"network or buffers that forward only reads")
    _refuse_changed_layers(traced)
    return traced, functools.partial(_require_same_calls, root, traced)


def _stored_tensors(root: nn.Module) -> Iterator[Tuple[str, torch.Tensor]]:
    """The parameters and the buffers of a network, with their names."""
    return itertools.chain(root.named_parameters(), root.named_buffers())


def _restore_stored(root: nn.Module, kept: Dict[str, torch.Tensor]) -> List[str]:
    """Give every parameter and buffer that a trace of the forward changed its
    value from before, and return their names. A network that writes into one
    is another function at its next call."""
    written = []
    for name, value in _stored_tensors(root):
        before = kept.get(name)
        if before is None or before.shape != value.shape or before.dtype != value.dtype:
            if name in kept or value.layout is torch.strided:
                written.append(name)
            continue
        if not bool(((before == value) | ((before != before) & (value != value))).all()):
            written.append(name)
            with torch.no_grad():
                value.copy_(before)
    return written


def _require_same_calls(root: nn.Module, traced: fx.GraphModule, shapes: Iterable[Tuple[int, ...]]) -> None:
    """`require_same_calls`, which gives the network back as it was. A forward
    that writes into a stored tensor behind the count of its changes, as
    ``self.weight.data`` allows, is refused: every call is another function."""
    if root is traced:
        return
    stored = {name: (tensor, tensor.detach().clone()) for name, tensor in _stored_tensors(root)}
    problem = None
    try:
        with _comes_back(root):
            require_same_calls(root, traced, shapes)
    except UnsupportedError as error:
        problem = error
    written = [name for name, (tensor, before) in stored.items() if not _same_values(tensor, before)]
    with torch.no_grad():
        for name in written:
            stored[name][0].copy_(stored[name][1])
    if written:
        raise UnsupportedError(
            f"the forward of {type(root).__name__} changes its stored tensor {written[0]!r} in place, so the next "
            f"call is another function; compute with a copy of it") from problem
    if problem is not None:
        raise problem


def with_layers_for_calls(graph_module: fx.GraphModule) -> fx.GraphModule:
    """The graph with a layer in the place of every call that has one."""
    return calls_as_layers(graph_module, _constant_node_names(graph_module), _shape_value_names(graph_module))


def constants_as_layers(graph_module: fx.GraphModule) -> fx.GraphModule:
    """The graph of `trace_model` with a layer also in the place of the calls that only read stored tensors, such as
    ``self.weight * self.mask``. The walk with sets computes those as they are. A reader that has to know the rounding
    behind every number needs their steps."""
    return calls_as_layers(graph_module, set(), _shape_value_names(graph_module))


def _layer_type_word(graph_module: fx.GraphModule, node: fx.Node) -> str:
    """n2v's word for the type of the layer at a computing node: the
    registry's word where the layer has one (ReLU, Linear, Add), else the
    operation of an ONNX arithmetic node, else the name of the module class
    without a leading Onnx, or the name of the function or method."""
    if node.op == 'call_module':
        module = graph_module.get_submodule(node.target)
        word = layer_word(module)
        if word is not None:
            return word
        operation = getattr(getattr(module, 'math_op_function', None), '__name__', None)
        if operation is not None:
            return operation.strip('_').capitalize()
        name = type(module).__name__.removeprefix('Onnx')
        # The Softmax of the older opsets is a Softmax for the user.
        return 'Softmax' if name == 'SoftmaxV1V11' else name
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
    NeuralNetwork lists them. A call that has a layer is numbered as that
    layer, as in a run.

    Args:
        graph_module: The traced network.

    Returns:
        The reference and the type word of each layer, by the name of its
        graph node, in graph order.
    """
    graph_module = with_layers_for_calls(graph_module)
    constants = _constant_node_names(graph_module)
    references = {}
    for node in graph_module.graph.nodes:
        if node.op not in ('call_module', 'call_function', 'call_method') \
                or node.name in constants:
            continue
        word = _layer_type_word(graph_module, node)
        references[node.name] = (f"{word}_{len(references) + 1}", word)
    return references


def _keeps_predicates(node: fx.Node, word: str) -> bool:
    """Whether the rule of a node with one set operand returns sets over the
    predicate variables of that operand."""
    if node.op == 'call_module':
        return word in _KEEPS_PREDICATES
    if node.op == 'call_function':
        return node.target in (operator.getitem, torch.flatten) or _is_inference_identity_function(node)
    return node.target in ('flatten', 'view', 'reshape') or _is_identity_method(node)


def _nodes_without_exact_rule(graph_module: fx.GraphModule, references: Dict[str, Tuple[str, str]],
                              star: bool) -> set:
    """
    The nodes whose exact rule cannot answer their operands, read from the
    graph before any set exists.

    The product, the quotient and the matrix product of two computed sets
    have no exact rule. The sum, the difference and the concatenation of two
    computed sets are exact for stars on one predicate system only, and the
    graph tells which nodes share one: a node keeps the system of its input
    where its rule is an affine map or a selection of entries
    (_KEEPS_PREDICATES), and every other node starts a system of its own. A
    power is exact for the exponent 1, and for the exponent 0 on a star.

    A node this analysis lets through can still meet sets it cannot answer
    exactly, and its exact rule refuses them where it runs.

    Args:
        references: The layers of the network, as layer_references gives them.
        star: The input set is a Star or an ImageStar.

    Returns:
        The names of the nodes.
    """
    shape_values = _shape_value_names(graph_module)
    fresh = itertools.count(1)
    systems: Dict[str, int] = {}
    found = set()
    for node in graph_module.graph.nodes:
        if node.op == 'placeholder':
            systems[node.name] = 0
            continue
        if node.name not in references or node.name in shape_values:
            continue
        word = references[node.name][1]
        if node.op == 'call_module':
            operands = [arg for arg in node.args if isinstance(arg, fx.Node) and arg.name in systems]
        else:
            operands = [source for source in node.all_input_nodes if source.name in systems]
        read = {systems[operand.name] for operand in operands}
        if len(operands) >= 2 and word in ('Add', 'Sub', 'Mul', 'Div', 'MatMul', 'Concat'):
            shared = star and word in ('Add', 'Sub', 'Concat') and len(read) == 1
            if not shared:
                found.add(node.name)
            systems[node.name] = read.pop() if shared else next(fresh)
            continue
        if word == 'Pow' and node.op == 'call_module' and len(node.args) == 2:
            try:
                exponent = np.unique(_get_parameter(graph_module, node.args[1]).numpy().astype(np.float64))
            except Exception:  # noqa: BLE001 - an exponent that does not fold is refused by the rule
                exponent = np.zeros(0)
            if exponent.size == 1 and exponent[0] not in ((0.0, 1.0) if star else (1.0,)):
                found.add(node.name)
        if len(read) == 1 and word != 'Pow' and _keeps_predicates(node, word):
            systems[node.name] = read.pop()
        else:
            systems[node.name] = next(fresh)
    return found


_SET_FAMILIES = {Star: (Star, ImageStar), ImageStar: (Star, ImageStar),
                 Zono: (Zono, ImageZono), ImageZono: (Zono, ImageZono)}


def set_family(set_class: type) -> Tuple[type, ...]:
    """The classes a set of `set_class` can have on its way through a
    network: a flat set and its image form."""
    return _SET_FAMILIES.get(set_class, (set_class,))


def layer_methods_and_gaps(graph_module: fx.GraphModule, references: Dict[str, Tuple[str, str]],
                           set_class: type, method: str,
                           layer_methods: Mapping[str, str]) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    """
    The method of every layer, and the layers whose method is exact where
    the rule is not.

    `method` is the method of every layer; a key of `layer_methods` that is
    a layer's reference, or else its type, replaces it. A key that is a
    layer type absent from this network does nothing. A layer whose method
    is exact and whose rules for the class of the input set are all
    over-approximations is a gap, and so is a node that combines computed
    sets where its exact rule cannot answer them (_nodes_without_exact_rule).

    Returns:
        The method of each layer, by the name of its graph node, and the
        gaps as `(reference, type)`.

    Raises:
        ValueError: A key of `layer_methods` that is no reference of a layer
            of this network and no layer type.
    """
    known = {reference for reference, _ in references.values()} | {
        word for _, word in references.values()} | {word for word, _, _ in RULES}
    unknown = [key for key in layer_methods if key not in known]
    if unknown:
        raise ValueError(
            f"layer_methods names {', '.join(repr(key) for key in unknown)}, which is no "
            f"layer reference of this network and no layer type; its layers are "
            f"{', '.join(reference for reference, _ in references.values())}")
    family = set_family(set_class)
    inexact = _nodes_without_exact_rule(graph_module, references, family == (Star, ImageStar))
    methods, gaps = {}, []
    for name, (reference, word) in references.items():
        methods[name] = layer_methods.get(reference, layer_methods.get(word, method))
        if methods[name] != 'exact' or not any((word, cls, 'approx') in RULES for cls in family):
            continue
        if name in inexact or not any((word, cls, 'exact') in RULES for cls in family):
            gaps.append((reference, word))
    return methods, gaps


def _resolve_layer_methods(graph_module: fx.GraphModule, references: Dict[str, Tuple[str, str]],
                           input_set, method: str,
                           layer_methods: Mapping[str, str]) -> Dict[str, str]:
    """
    The method of every layer, resolved before the first layer runs
    (layer_methods_and_gaps). Every gap is refused at once, with the line of
    `layer_methods` that accepts the over-approximation there.

    Raises:
        ValueError: A key of `layer_methods` that is no reference of a layer
            of this network and no layer type.
        UnsupportedError: A layer with no rule of its method.
    """
    methods, gaps = layer_methods_and_gaps(
        graph_module, references, type(input_set), method, layer_methods)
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
    The reachable sets of a traced network (a torch.fx.GraphModule, as
    onnx2torch returns one).

    The walk follows the nodes of the graph in their order. It keeps the sets
    of every node until the last node that reads them has run. For each node
    it resolves what the node reads: the sets of its operands, the pieces of
    two or more operands paired (_pair_set_lists), the constants of the
    graph, the plain values of the call and the tracked tensor shapes. The
    rule of the layer in the table computes the sets of the node
    (reach_layer). A node with no rule is refused.

    Before the first layer the walk resolves the method of every layer and
    refuses every layer whose method is exact and whose rule is not
    (_resolve_layer_methods), and gives every input star a finite predicate
    box.

    Args:
        graph_module: The traced network.
        input_sets: The input sets, all of one type.
        method: The method of every layer that layer_methods does not name.
        **kwargs: The options of the run and the keywords of the walk
            (_WALK_KEYWORDS).

    Returns:
        The output sets; the empty list where the input is proven empty.
    """
    # The bounds pass of the run: 'none', 'interval' or 'zonotope'.
    prepass = kwargs.pop('bounds_prepass', 'none')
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
    _refuse_writes_into_constants(graph_module)
    node_dtypes = {}
    node_shapes = _propagate_shapes(graph_module, input_sets, input_shape, node_dtypes=node_dtypes)
    const_names = _constant_node_names(graph_module)
    # The method of every layer, resolved before the first layer runs.
    references = layer_references(graph_module)
    layer_methods = kwargs.pop('layer_methods', None) or {}
    node_methods = _resolve_layer_methods(
        graph_module, references, input_sets[0], method, layer_methods)
    if record is not None:
        dtypes = {str(t.dtype).replace('torch.', '') for t in itertools.chain(
            graph_module.parameters(), graph_module.buffers()) if t.is_floating_point()}
        record.header = _run_header(
            input_sets[0], method, layer_methods, sorted(dtypes),
            getattr(graph_module, 'meta', {}).get('onnx_input_dtype'))
        logger.info(record.header)

    # The bounds of the bounds pass, by the reference of their layer.
    layer_bounds = {}
    if prepass != 'none':
        layer_bounds = compute_intermediate_bounds(
            graph_module, input_sets[0], method=prepass,
            input_shape=input_shape, node_shapes=node_shapes)

    # Every input star gets a finite predicate box before the first layer, so
    # that every branch of the graph reads the input over one predicate
    # system. A star proven empty is left out.
    input_sets, _ = with_finite_predicate_boxes(input_sets, kwargs.get('lp_solver'))
    if not input_sets:
        return []

    # Get named modules
    named_modules = dict(graph_module.named_modules())

    # Store intermediate values for each node
    node_values = _NodeValues()
    # The last node that reads each node: once it has run, the sets of the
    # node it read are dropped, so the walk holds the open branches only.
    position = {n: index for index, n in enumerate(graph_module.graph.nodes)}
    last_reader = {n.name: max(n.users, key=position.__getitem__)
                   for n in graph_module.graph.nodes if n.users}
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
        check_time()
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
            for source in previous.all_input_nodes:
                if last_reader.get(source.name) is previous:
                    node_values.pop(source.name, None)
        previous = node
        ran.clear()
        started = time.perf_counter()
        sets_in = max((len(value) for value in (
            node_values.get(source.name) for source in node.all_input_nodes)
            if isinstance(value, list)), default=0)
        node_method = node_methods.get(node.name, method)

        if node.op == 'placeholder':
            node_values[node.name] = input_sets

        elif node.op == 'get_attr':
            # Parameter retrieval - handled when used by operations
            pass

        elif node.op == 'call_module':
            if node.name in const_names:
                continue  # a constant of the graph: its readers fold it
            module = named_modules.get(node.target)
            if module is None:
                raise NotImplementedError(
                    f"graph node {node.name!r} refers to module "
                    f"{node.target!r}, which the graph module does not have")

            module_type = type(module).__name__

            if verbose:
                logger.debug(f'  Processing: {node.target} ({module_type})')

            # The walk resolves what the node reads: the sets of its
            # operands, paired piece by piece, the constants of the graph,
            # the plain values of the call and the tracked shapes. The rule
            # of the layer does the rest.
            word = layer_word(module)
            if word in _OPERAND_WORDS:
                input_sets_op, operands, place, shapes = _node_operands(
                    graph_module, node, module, node_values, node_shapes, node_dtypes)
                layer_node, layer_options = _layer_call_inputs(
                    kwargs, shapes, operands=operands, position=place)
            else:
                # The call is read against the forward of the module, so the
                # rule gets every argument of the call behind the first: the
                # constants of the graph and the plain values, by the name of
                # their parameter.
                call = _bound_call(node, module)
                first_arg = next(iter(call.values()), None)
                if not (isinstance(first_arg, fx.Node) and first_arg.name in node_values):
                    # No silent skips: a node whose input has no sets is refused.
                    raise NotImplementedError(
                        f"graph node {node.name!r} ({module_type}) was not "
                        f"handled by any reachability path")
                input_sets_op = node_values[first_arg.name]
                constants, arguments = _call_arguments(graph_module, node, module, call, node_values)
                shape = node_shapes.get(first_arg.name)
                if word == 'Softmax' and shape is None \
                        and not isinstance(input_sets_op[0], (ImageStar, ImageZono)):
                    raise NotImplementedError(
                        f"Softmax {node.name!r}: the tensor shape of {first_arg.name!r} is not "
                        f"known, so its axis cannot be read on a flat set; give input_shape")
                # A Reshape returns an image set only where a convolution or
                # a pooling reads the result; the head split of a transformer
                # stays flat.
                layer_node, layer_options = _layer_call_inputs(
                    kwargs, () if shape is None else (shape,), constants, arguments,
                    dtype=node_dtypes.get(first_arg.name),
                    feeds_image=word == 'Reshape' and _reshape_feeds_spatial(node, graph_module),
                    bounds=layer_bounds.get(references[node.name][0]))
            if on_layer_input is not None:
                on_layer_input(node.name, module, input_sets_op)
            output_sets = run_rule(module, input_sets_op, node_method, node=layer_node, options=layer_options)
            # A node with several outputs stores one list of sets per output.
            node_values[node.name] = _SplitParts(output_sets) if word == 'Split' else output_sets

        elif node.op == 'call_function':
            # No silent skips here either (see the call_module guard): a call
            # without a layer (see calls_as_layers) must raise, or its
            # consumers would compute on the sets of whatever node ran
            # before it.
            src_node = node.args[0] if node.args else node.kwargs.get('input')
            if _is_shape_arithmetic(node, shape_nodes):
                shape_nodes.add(node.name)  # x.size(1) * x.size(2)
            elif node.target is operator.getitem:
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
            elif node.name not in const_names:
                raise NotImplementedError(
                    f"graph node {node.name!r} (call_function "
                    f"{_fx_target_name(node.target)}) is not supported "
                    f"by reachability{_why_no_layer(node)}")

        elif node.op == 'call_method':
            method_name = node.target  # e.g., 'view', 'reshape'
            first_arg = node.args[0] if node.args else None

            if method_name in ('size', 'dim') \
                    and isinstance(first_arg, fx.Node) \
                    and first_arg.name in node_values:
                shape_nodes.add(node.name)  # x.size(), x.size(0), x.dim()
                continue
            identity = _is_identity_method(node)
            if not identity and method_name not in ('view', 'reshape'):
                if node.name in const_names:
                    continue
                raise NotImplementedError(
                    f"graph node {node.name!r} (call_method "
                    f"{method_name!r}) is not supported by reachability{_why_no_layer(node)}")

            # Resolve input from first argument (the tensor/self)
            input_sets_op = _resolve_set_input(
                first_arg, node, node_values, const_names)
            if input_sets_op is None:
                continue  # constant subgraph

            if identity:
                # Copy, layout or float32/float64 cast: values unchanged.
                node_values[node.name] = input_sets_op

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
                # An entry that the forward computes from a shape
                # (x.view(x.size(0), c * h)) is read from the tracked shape
                # of this node. Without one only the first entry may be such
                # a value, the batch axis of one.
                tracked = node_shapes.get(node.name)
                from_shapes = [v for v in target_shape if isinstance(v, fx.Node) and v.name in shape_nodes]
                if from_shapes and tracked and len(tracked) == len(target_shape):
                    target_shape = tuple(tracked[k] if v in from_shapes else v for k, v in enumerate(target_shape))
                elif from_shapes and tracked and len(target_shape) == 1:
                    target_shape = tuple(tracked)       # x.view(y.size())
                kept = target_shape[1:] if len(target_shape) >= 2 \
                    else target_shape
                if not all(isinstance(v, (int, np.integer)) for v in kept):
                    raise NotImplementedError(
                        f"graph node {node.name!r} ({method_name}) has a "
                        f"non-constant target shape {target_shape}")
                if not isinstance(target_shape[0], (int, np.integer)):
                    target_shape = (tracked[0] if tracked else 1, *kept)
                layer_node, layer_options = _layer_call_inputs(
                    kwargs, constants={'shape': target_shape},
                    feeds_image=_reshape_feeds_spatial(node, graph_module))
                node_values[node.name] = run_rule(
                    TensorReshape(), input_sets_op, node_method, node=layer_node, options=layer_options)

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
            shape = node_shapes.get(output_node.name)
            if record is not None and shape is not None:
                record.output_shape = tuple(int(size) for size in shape)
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
    """Is ``node`` a dropout call (also the stochastic depth of torchvision)
    whose training flag is literally False?
    With the flag True (or traced as a value) dropout is random, so the
    node is not treated as the identity."""
    try:
        spec = _DROPOUT_FUNCTIONS.get(node.target)
    except TypeError:  # unhashable target
        return False
    if spec is None and getattr(node.target, '__name__', '') == 'stochastic_depth' \
            and getattr(node.target, '__module__', '') == 'torchvision.ops.stochastic_depth':
        spec = ('training', 3, True)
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


def _shape_value_names(graph_module: fx.GraphModule) -> set:
    """The names of the nodes whose value describes the shape of a tensor
    (x.size(), x.dim(), x.shape, their items, and numbers computed from
    those with the operators of Python) and is no set."""
    shape_like = set()
    for n in graph_module.graph.nodes:
        if n.op == 'call_method' and n.target in ('size', 'dim'):
            shape_like.add(n.name)
        elif n.op == 'call_function' and n.args:
            src = n.args[0]
            if n.target is getattr and len(n.args) >= 2 and n.args[1] == 'shape':
                shape_like.add(n.name)
            elif (n.target is operator.getitem and isinstance(src, fx.Node)
                    and src.name in shape_like):
                shape_like.add(n.name)
            elif _is_shape_arithmetic(n, shape_like):
                shape_like.add(n.name)
    return shape_like


def _is_shape_arithmetic(node: fx.Node, shape_values: set) -> bool:
    """Whether the call is an operator of Python on nothing but shape values
    and numbers."""
    return (getattr(node.target, '__module__', None) == '_operator' and bool(node.all_input_nodes)
            and all(source.name in shape_values for source in node.all_input_nodes))


def _why_no_layer(node: fx.Node) -> str:
    """The end of the message about a call without a layer."""
    if writes_in_place(node):
        return ("; it writes into memory that a later node may read, into the input of the network or into a "
                "stored tensor, so make the call out of place")
    return "; an export of the network to ONNX may give a layer with a rule"


def calls_without_rule(graph_module: fx.GraphModule) -> Dict[str, str]:
    """
    The function and method calls at which the walk stops, by the names of
    their nodes, and what to do about each.

    The walk answers a call that has a layer, a reshape, a call that returns
    its input, and a read of the shape. It refuses every other call that
    depends on the input.
    """
    constants, shape_values = _constant_node_names(graph_module), _shape_value_names(graph_module)
    modules = dict(graph_module.named_modules())
    refused = {}
    for node in graph_module.graph.nodes:
        if node.op not in ('call_function', 'call_method') or node.name in constants or node.name in shape_values:
            continue
        if node.op == 'call_method':
            answered = _is_identity_method(node) or node.target in ('view', 'reshape')
        elif node.target is operator.getitem:
            source = node.args[0]
            answered = source.op == 'call_module' and layer_word(modules[source.target]) == 'Split'
        else:
            answered = _is_inference_identity_function(node)
        if not answered:
            refused[node.name] = _why_no_layer(node)
    return refused


def _graph_joins_branches(graph_module: fx.GraphModule,
                          const_names: set) -> bool:
    """Does some node take the sets of two or more different nodes?

    Only such a node (Add, Sub, Mul, Div, Concat, set-by-set MatMul) pairs
    the predicate systems of two set lists; in a graph without one the
    systems are never compared. Constants and tensor-shape values
    (``x.size()``, ``x.shape`` and their items) do not count.
    """
    shape_like = _shape_value_names(graph_module)
    for n in graph_module.graph.nodes:
        if n.op in ('placeholder', 'get_attr', 'output') \
                or n.name in const_names or n.name in shape_like:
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

    The ops that pair two set lists (same_predicate_system of the join helpers,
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
        return (int(s.num_generators),) + tuple(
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
    n = int(s.num_generators)
    V = np.concatenate([s.V, np.zeros(s.V.shape[:-1] + (1,))], axis=-1)
    C = np.asarray(s.C, dtype=np.float64)
    if C.ndim != 2 or C.shape[1] != n:
        C = C.reshape(-1, n) if C.size else np.zeros((0, n))
    d = np.asarray(s.d, dtype=np.float64).reshape(-1, 1)
    C = append_rows(np.hstack([C, np.zeros((C.shape[0], 1))]), s)
    plb, pub = s.predicate_lb, s.predicate_ub
    if plb is None or pub is None:
        rows = np.zeros((2, n + 1))
        rows[0, n], rows[1, n] = -1.0, 1.0
        C = append_rows(np.vstack([C, rows]), s)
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


class _ShapeRecorder(MemoryWatch):
    """Runs a graph module and records the shape of every tensor-valued
    node. Unlike torch.fx ShapeProp it neither prints a traceback when the
    forward fails (failing candidate inputs are expected, see
    :func:`_propagate_shapes`) nor writes into ``node.meta``."""

    def __init__(self, module: fx.GraphModule):
        super().__init__(module)
        self.shapes: Dict[str, Tuple[int, ...]] = {}
        self.dtypes: Dict[str, str] = {}
        self.last_node: Optional[fx.Node] = None

    def run_node(self, n: fx.Node) -> Any:
        self.last_node = n
        result = super().run_node(n)
        if isinstance(result, torch.Tensor):
            self.shapes[n.name] = tuple(int(x) for x in result.shape)
            self.dtypes[n.name] = str(result.dtype).removeprefix('torch.')
        return result


def sample_shape(model: nn.Module, input_size: Optional[tuple], size: int) -> Tuple[int, ...]:
    """The shape of one input of a model without the batch axis, for a run
    on batches of inputs: `input_size` where it is given, else what an ONNX
    file declares after a first axis that is 1 or open, else flat.

    Raises:
        UnsupportedError: An ONNX file whose declared input has no first
            axis of 1, or an open axis after it.
        ValueError: Another number of entries than `size`.
    """
    if input_size is not None:
        shape = tuple(int(d) for d in input_size)
        if int(np.prod(shape)) != size:
            raise ValueError(f"the input size {shape} of the model has not the {size} entries of the input")
        return shape
    declared = getattr(model, 'meta', {}).get('onnx_input_shape')
    if declared is None:
        return (size,)
    rest = tuple(declared[1:])
    if len(declared) < 2 or declared[0] not in (None, 1) or None in rest:
        raise UnsupportedError(
            f"A run on batches needs an input with a first axis of 1 and no open axis after it, and "
            f"the ONNX file declares the input {tuple(declared)}")
    if int(np.prod(rest)) != size:
        raise ValueError(
            f"the input has {size} entries and the ONNX file declares the input {tuple(declared)}")
    return rest


class _OnFlatSamples(nn.Module):
    """A model as a function of flat samples (N, n): each sample gets the
    shape that the model reads, and its output comes back flat."""

    def __init__(self, model: nn.Module, shape: Tuple[int, ...]):
        super().__init__()
        self.model, self.shape = model, shape
        self.training = model.training

    def forward(self, x):
        y = self.model(x.reshape(x.shape[0], *self.shape))
        if y.shape[0] != x.shape[0]:
            raise UnsupportedError(
                f"the model returns {y.shape[0]} outputs for a batch of {x.shape[0]} inputs, so it "
                f"takes one input at a time; use batch_size=1 where the method has that option")
        return y.reshape(y.shape[0], -1)


def _on_flat_samples(model, input_shape: Optional[tuple], input_set):
    """The model for a method that draws flat samples from a Box. A model
    with one input axis, a callable that is no module, and an input set of
    another type (which the method refuses) leave the model as it is."""
    if not isinstance(model, nn.Module) or not isinstance(input_set, Box):
        return model
    shape = sample_shape(model, input_shape, input_set.dim)
    return model if len(shape) == 1 else _OnFlatSamples(model, shape)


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
    entries = entry_count(input_set)
    if entries != int(np.prod(shape)):
        raise ValueError(
            f"the input set has {entries} entries and the input {shape} of the ONNX file has "
            f"{int(np.prod(shape))}"
            + ("" if input_shape is not None or None not in declared
               else "; give input_shape for the open axes"))
    return shape


def dummy_shapes(input_set, input_shape=None) -> List[Tuple[int, ...]]:
    """The shapes that the input tensor of a network may have, the usual one
    first, for a network that comes from no ONNX file.

    Raises:
        ValueError: An ``input_shape`` with another number of entries than the
            input set.
    """
    if input_shape is not None:
        stripped = tuple(int(d) for d in input_shape)
        if all(d > 0 for d in stripped) and int(np.prod(stripped)) != entry_count(input_set):
            raise ValueError(
                f"input_shape={stripped} has {int(np.prod(stripped))} entries and the input set has "
                f"{entry_count(input_set)}")
        return [(1, *stripped), stripped]
    if isinstance(input_set, (ImageStar, ImageZono)):
        return [(1, input_set.num_channels, input_set.height, input_set.width)]
    return [(1, int(input_set.dim)), (int(input_set.dim),)]


def _propagate_shapes(graph_module: fx.GraphModule, input_sets: List,
                      input_shape=None, *, node_dtypes=None) -> Dict[str, Tuple[int, ...]]:
    """Tensor shape of every fx node, from one forward on a dummy input.

    Runs the model's REAL forward on a dummy input. A model loaded from ONNX
    states its input shape (meta['onnx_input_shape']), which is the dummy's
    shape. For any other model ``input_shape`` is the batch-stripped model
    input shape. Without either the shape of the dummy is a guess from the
    input set, and when the forward raises on every guess the result is {}
    (consumers then raise when they need a shape). When requested, record
    the tensor types from the successful run only if its input type is known.

    The same forward shows every write into a value that a later node still
    reads, also one through a view of its memory.

    Raises:
        UnsupportedError: Such a write. The walk would hand the later node
            the set from before it.
        ValueError: An ``input_shape`` with another number of entries than
            the input set; on a model loaded from ONNX, an ``input_shape``
            or an input set that does not fit the input the file declares.
        UnsupportedError: The shape of the input is stated, by the ONNX file
            or by ``input_shape``, and the forward raises on that tensor.
    """
    declared = getattr(graph_module, 'meta', {}).get('onnx_input_shape')
    declared_shape = (None if declared is None
                      else _declared_input_shape(declared, input_sets[0], input_shape))
    failure = recorder = None
    try:
        # Candidate dummy shapes, tried in order. The batch-prefixed form is
        # tried first (the common case: ``input_shape`` is batch-stripped, so
        # the model wants the batch back). A rank-1-native model — e.g. one
        # packing a flattened image plus spec params into a single vector and
        # slicing axis 0 to split them — has NO batch dim, so the prefixed
        # forward crashes; the un-prefixed candidate is the correct fallback.
        if declared_shape is not None:
            candidates = [declared_shape]
        else:
            candidates = dummy_shapes(input_sets[0], input_shape)
        # The dummy must match the model's floating dtype (a float64 ONNX
        # model rejects a float32 input).
        weight_dtype = next((t.dtype for t in itertools.chain(
            graph_module.parameters(), graph_module.buffers())
            if t.is_floating_point()), None)
        declared_dtype = getattr(graph_module, 'meta', {}).get('onnx_input_dtype')
        declared_dtype = getattr(torch, declared_dtype) if declared_dtype in ('float32', 'float64') else None
        # The type that the file declares, then that of the weights: they
        # differ after model.double(), where the first no longer runs.
        input_dtypes = [d for d in (declared_dtype, weight_dtype) if d is not None]
        dtypes = list(dict.fromkeys([*input_dtypes, torch.float32]))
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
            except Exception as exc:  # noqa: BLE001 — try the next candidate shape
                if failure is None:
                    failure = (recorder.last_node, exc)
                recorder = None
                continue
            if node_dtypes is not None and dtype in input_dtypes:
                node_dtypes.update(recorder.dtypes)
            break
    except Exception:  # noqa: BLE001 — absence is handled loudly downstream
        recorder = failure = None
    if recorder is not None:
        if recorder.overwrote is not None:
            writer, value = recorder.overwrote
            raise UnsupportedError(
                f"graph node {writer.name!r} changes the value of {value.name!r} in place, and "
                f"another node or the next run reads that value; reachability follows one value per node, so make "
                f"the call out of place (inplace=False, no out=)")
        return recorder.shapes
    if failure is not None and (declared_shape is not None or input_shape is not None):
        node, exc = failure
        shapes = " or ".join(str(tuple(shape)) for shape in candidates)
        first = str(exc).partition("\n")[0]
        raise UnsupportedError(
            f"torch cannot run the model on an input of shape {shapes}. "
            f"Node {node.name!r} raises {type(exc).__name__}: {first}") from exc
    _refuse_writes_without_a_run(graph_module)
    return {}


def _refuse_writes_without_a_run(graph_module: fx.GraphModule) -> None:
    """Refuse a graph with a call that writes in place when no run of the
    graph watched its memory. The checks on the graph alone look at the
    readers of the written value, and a value that shares its memory
    (``v = h.view(-1, 4)`` before an in-place ReLU of ``h``) is none of them.

    Raises:
        UnsupportedError: The first such call.
    """
    modules = dict(graph_module.named_modules())
    for node in graph_module.graph.nodes:
        if _written_values(node, modules):
            raise UnsupportedError(
                f"graph node {node.name!r} writes in place, and torch could not run the network on a guess of "
                f"its input shape. Pass input_shape, the shape of one input without the batch axis")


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
        else:
            inplace = writes_in_place(node)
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


def _written_values(node: fx.Node, modules: Dict[str, nn.Module]) -> List[fx.Node]:
    """The operands into whose memory a node writes its result."""
    name = getattr(node.target, '__name__', '')
    if node.op == 'call_module':
        writes = getattr(modules.get(node.target), 'inplace', False) is True
    else:
        writes = writes_in_place(node) or (     # torch.exp_, but not the and_ of Python, which writes nothing
            node.op == 'call_function' and name.endswith('_') and not name.endswith('__')
            and getattr(node.target, '__module__', None) != '_operator')
    written = [value for value in pytree.tree_leaves(node.kwargs.get('out')) if isinstance(value, fx.Node)]
    # torch._foreach_mul_ takes a list of tensors.
    return written + [value for value in pytree.tree_leaves(node.args[:1]) if writes and isinstance(value, fx.Node)]


def _refuse_writes_into_constants(graph_module: fx.GraphModule) -> None:
    """Refuse a graph with a call that writes into the memory of a stored
    tensor or of a value computed from stored tensors.

    A constant is computed from its own node alone (_const_value), so a write
    through another name of its memory would be missed. The run that records
    the shapes sees every write (MemoryWatch), but a graph without a known
    input shape may have no such run.

    Raises:
        NotImplementedError: The first such call.
    """
    constants, modules = _constant_node_names(graph_module), dict(graph_module.named_modules())
    for node in graph_module.graph.nodes:
        for value in _written_values(node, modules):
            if value.name in constants:
                raise NotImplementedError(
                    f"graph node {node.name!r} writes into the constant {value.name!r} in place; "
                    f"reachability follows one value per node, so make the call out of place "
                    f"(inplace=False, no out=)")


# The arguments of a module call behind its first that the rules of a layer
# word read, or that the forward of the module takes without a change of the
# function the rule models (the region of interest of a Resize that does not
# crop, the axes of a Squeeze of a flat set, the ratio of a Dropout in
# evaluation mode). A call with any other argument is refused, so that no
# argument is dropped on the way to a rule.
_CALL_ARGUMENTS = {
    'ConvTranspose2d': ('output_size',),
    'Upsample': ('roi', 'scales', 'sizes'),
    'Pad': ('pads', 'constant_value'),
    'Squeeze': ('axes',),
    'Unsqueeze': ('axes',),
    'Dropout': ('ratio', 'training_mode'),
    'Reshape': ('shape',),
    'Slice': ('starts', 'ends', 'axes', 'steps'),
    'Gather': ('indices',),
    'Split': ('split',),
}


def _bound_call(node: fx.Node, module: nn.Module) -> Dict[str, Any]:
    """The arguments of a module call by the names of the parameters of the
    module's forward, in their order. A parameter the call leaves out is
    absent.

    Raises:
        NotImplementedError: The call does not fit the forward.
    """
    try:
        return dict(inspect.signature(module.forward).bind(*node.args, **node.kwargs).arguments)
    except TypeError as exc:
        raise NotImplementedError(
            f"graph node {node.name!r} calls {type(module).__name__} with arguments that its "
            f"forward does not take: {exc}") from exc


def _holds_node(value: Any) -> bool:
    """Whether a call argument is a node of the graph or a tuple or list that holds one."""
    if isinstance(value, fx.Node):
        return True
    return isinstance(value, (tuple, list)) and any(_holds_node(item) for item in value)


def _call_arguments(graph_module: fx.GraphModule, node: fx.Node, module: nn.Module, call: Dict[str, Any],
                    node_values: Dict[str, List]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """What a module call carries behind its first argument, for the rule of
    the layer: the constants of the graph, folded, and the plain values, each
    by the name of its parameter in the forward of the module.

    An argument that is None and a constant with no entries are left out,
    which is how an ONNX node omits an input. A constant with one axis is a
    list of its entries, a constant with none is a number, and any other is
    an array.

    Args:
        call: The call as `_bound_call` returns it.

    Returns:
        The constants and the plain values. Both are empty for a module that
        has no layer word, which the table refuses by its name.

    Raises:
        NotImplementedError: A further argument is a set, or is computed from
            the input and is no constant of the graph; the rules of the layer
            read no argument of that name.
    """
    word = layer_word(module)
    constants: Dict[str, Any] = {}
    arguments: Dict[str, Any] = {}
    if word is None:
        return constants, arguments
    what = f"graph node {node.name!r} ({type(module).__name__})"
    for name, value in list(call.items())[1:]:
        if value is None:
            continue
        if not _holds_node(value):
            arguments[name] = value
            continue
        if isinstance(value, fx.Node) and isinstance(node_values.get(value.name), list):
            raise NotImplementedError(
                f"{what} reads the set of {value.name!r} as its argument {name!r}; the rules of "
                f"this layer take one set")
        try:
            tensor = _get_parameter(graph_module, value)
        except Exception as exc:  # noqa: BLE001 - every failure to fold is the same refusal
            raise NotImplementedError(
                f"{what} is called with {name}={value!r}, which is no constant of the graph") from exc
        if not isinstance(tensor, torch.Tensor):
            raise NotImplementedError(
                f"{what} is called with {name}={value!r}, which is no single constant of the graph")
        if tensor.numel() == 0:
            continue
        array = tensor.numpy()
        constants[name] = array.tolist() if array.ndim <= 1 else array
    unread = [name for name in (*constants, *arguments) if name not in _CALL_ARGUMENTS.get(word, ())]
    if unread:
        raise NotImplementedError(
            f"{what} is called with {', '.join(unread)}, which the rules of this layer do not read")
    return constants, arguments


def _node_operands(graph_module: fx.GraphModule, node: fx.Node, module: nn.Module,
                   node_values: Dict[str, List],
                   node_shapes: Dict[str, Tuple[int, ...]],
                   node_dtypes: Dict[str, str]) -> Tuple[List, Tuple, int, Tuple]:
    """
    What a node of several operands reads, for the rule of its layer.

    Every argument of the call is an operand: the sets of an earlier node, or
    a constant of the graph, folded to an array in the number type of the
    call (_in_the_type_of_the_call). The pieces of two or more
    set operands are paired (_pair_set_lists), so piece k of each list
    belongs to piece k of the others.

    Returns:
        The sets of the first set operand. The other operands in the order
        of the node. The place of the sets among the operands. The tracked
        shape of the sets' tensor and then of each other operand, or nothing
        where the shape of a set operand is not tracked.

    Raises:
        NotImplementedError: A keyword argument; an operand that has no sets
            and does not fold to a constant; no operand with sets.
    """
    what = f"graph node {node.name!r} ({type(module).__name__})"
    if node.kwargs:
        raise NotImplementedError(f"{what} is called with the keywords {', '.join(node.kwargs)}")
    operands, shapes = [], []
    for arg in node.args:
        if isinstance(arg, fx.Node) and arg.name in node_values:
            operands.append(node_values[arg.name])
            shapes.append(node_shapes.get(arg.name))
            continue
        memo = {}
        try:
            value = _const_value(graph_module, arg, memo)
            tensor = _const_eval(graph_module, arg, memo)
        except Exception as exc:  # noqa: BLE001 - every failure to fold is the same refusal
            raise NotImplementedError(
                f"{what}: its operand {getattr(arg, 'name', arg)!r} has no reachable sets and "
                f"could not be folded to a constant") from exc
        if not isinstance(tensor, torch.Tensor):
            raise NotImplementedError(
                f"{what}: its operand {getattr(arg, 'name', arg)!r} is no single constant of the graph")
        number = isinstance(value, Real) and not isinstance(value, bool)
        tensor = _in_the_type_of_the_call(graph_module, node, arg, tensor, number, node_values, node_dtypes)
        operands.append(tensor.numpy())
        shapes.append(tuple(operands[-1].shape))
    places = [place for place, operand in enumerate(operands) if isinstance(operand, list)]
    if not places:
        raise NotImplementedError(f"{what} has no operand with reachable sets")
    if len(places) > 1:
        pairs = _pair_set_lists([operands[place] for place in places])
        for column, place in enumerate(places):
            operands[place] = [pair[column] for pair in pairs]
    sets = operands.pop(places[0])
    shapes.insert(0, shapes.pop(places[0]))
    tracked = all(shape is not None for shape in shapes)
    return sets, tuple(operands), places[0], (tuple(shapes) if tracked else ())


def _in_the_type_of_the_call(graph_module: fx.GraphModule, node: fx.Node, arg: Any, tensor: torch.Tensor,
                             number: bool, node_values: Dict[str, List], node_dtypes: Dict[str, str]) -> torch.Tensor:
    """
    A constant operand of a call in the number type in which torch computes
    the call.

    torch converts the operands of a call to the type of its result, and a
    number of Python or a constant without axes does not widen that type. A
    network of 32 bits adds 101325.296875 in ``h + 101325.3``, also when the
    number is computed (``h + scale.item() * 101325.3``) or is a stored
    constant of 64 bits. The types are those of the run that records the
    shapes.

    Args:
        arg: The operand in the graph.
        tensor: Its folded value.
        number: Whether the value is a number of Python, which has no type of its own.

    Raises:
        UnsupportedError: No run recorded the types and the type of the call
            decides the value; a number of the call (``0.1 * x``) was stored
            in another type than the set beside it has in the run.
    """
    if not (number or tensor.is_floating_point()):
        return tensor
    what = f"graph node {node.name!r}: its operand {getattr(arg, 'name', arg)!r}"
    stored = isinstance(arg, fx.Node) and arg.op == 'get_attr' and str(arg.target).startswith('_call_number_')
    if node.name not in node_dtypes:
        widths = {torch.finfo(t.dtype).bits for t in itertools.chain(
            graph_module.parameters(), graph_module.buffers()) if t.is_floating_point()}
        # A network of one type gives its constants that type. A number takes the type of the other operand.
        mixed = tensor.is_floating_point() and any(width < torch.finfo(tensor.dtype).bits for width in widths)
        if widths and (stored or number or mixed):
            # A network of one type that ran has its types recorded.
            fix = ("Pass input_shape, the shape of one input without the batch axis" if len(widths) == 1
                   else "Give the stored tensors of the network one number type, for example with model.float()")
            raise UnsupportedError(
                f"{what} has the number type of the call, which no run of the network recorded. {fix}")
        return tensor
    kind = str(tensor.dtype).removeprefix('torch.')
    beside = [other for other in node.args if isinstance(other, fx.Node) and other.name in node_values]
    # In 64 bits it is the number of the call itself, so the conversion below is the one of torch.
    if stored and kind != 'float64' and any(node_dtypes.get(other.name) != kind for other in beside):
        raise UnsupportedError(
            f"{what} is a number stored as {kind} beside {beside[0].name!r} of type "
            f"{node_dtypes.get(beside[0].name)}. Write the number as a tensor of that type")
    result = getattr(torch, node_dtypes[node.name])
    return tensor.to(result) if result.is_floating_point and tensor.dtype != result else tensor


def _layer_call_inputs(layer_kwargs: dict, shapes: Tuple = (),
                       constants: Optional[Dict[str, Any]] = None,
                       arguments: Optional[Dict[str, Any]] = None, *,
                       operands: Tuple = (), position: int = 0,
                       dtype: Optional[str] = None,
                       feeds_image: bool = False,
                       bounds: Optional[Tuple] = None) -> Tuple[NodeInputs, RuleOptions]:
    """The node inputs and the rule options of a reach_layer call. A cast
    preserves real values but can change the type of the layer's input."""
    node = NodeInputs(operands=operands, position=position,
                      constants=constants or {}, arguments=arguments or {},
                      bounds=bounds,
                      shapes=tuple(tuple(int(v) for v in shape) for shape in shapes),
                      feeds_image=feeds_image,
                      dtype=dtype)
    options = RuleOptions(**{name: layer_kwargs[name] for name in (
        'lp_solver', 'parallel', 'n_workers', 'relax_factor', 'relax_method', 'smooth_method',
        'solver', 'verbose', 'kan_split', 'kan_max_stars', 'kan_tighten',
    ) if name in layer_kwargs})
    return node, options


def _const_eval(graph_module: fx.GraphModule, node: Any, memo: dict) -> torch.Tensor:
    """Value of a constant node, folded with torch (see _get_parameter). The
    node of a multi-output op (e.g. Split) evaluates to a tuple of tensors,
    which its getitem consumers index."""
    value = _const_value(graph_module, node, memo)
    if isinstance(value, torch.Tensor) or (
            isinstance(value, (tuple, list)) and value and all(isinstance(v, torch.Tensor) for v in value)):
        return value
    # A number of Python has 64 bits. torch would make a tensor of 32 bits of it.
    return torch.tensor(value, dtype=torch.float64 if isinstance(value, float) else None)


def _const_value(graph_module: fx.GraphModule, node: Any, memo: dict) -> Any:
    """What a constant node returns in a run of the network. Numbers and
    shapes stay numbers and shapes of Python, so the nodes that read them
    calculate as in the network: the 0.1 of ``weight * 0.1`` is no tensor."""
    if not isinstance(node, fx.Node):
        return node
    if node.name in memo:
        return memo[node.name]
    if node.op == 'get_attr':
        result = graph_module
        for attr in node.target.split('.'):
            result = getattr(result, attr)
    elif node.op not in ('call_module', 'call_function', 'call_method'):
        raise ValueError(f"not a constant node: {node.name} ({node.op})")
    elif writes_in_place(node):
        raise ValueError(f"the constant {node.name} is written in place")
    else:
        module = dict(graph_module.named_modules()).get(node.target) if node.op == 'call_module' else None
        if node.op == 'call_module' and module is None:
            raise ValueError(f"not a constant subgraph: {node.name}")
        if getattr(module, 'inplace', False) is True:
            raise ValueError(f"the constant {node.name} is written in place")
        if hasattr(module, 'value'):
            result = module.value
        else:
            args, kwargs = fx.map_arg((node.args, dict(node.kwargs)),
                                      lambda source: _const_value(graph_module, source, memo))
            drawn = torch.get_rng_state()
            with torch.no_grad():
                if node.op == 'call_method':
                    result = getattr(args[0], node.target)(*args[1:], **kwargs)
                else:
                    result = (node.target if module is None else module)(*args, **kwargs)
            if not torch.equal(drawn, torch.get_rng_state()):
                raise ValueError(f"the constant {node.name} is drawn at random")
    if isinstance(result, torch.Tensor):
        result = result.detach().cpu()
    elif isinstance(result, (tuple, list)) and result and all(isinstance(r, torch.Tensor) for r in result):
        result = _detach_outputs(result)  # e.g. torch.split
    memo[node.name] = result
    return result


def _detach_outputs(outputs) -> tuple:
    """The outputs of a multi-output op on constants, detached and on the
    CPU. The tuple is what _const_eval returns for the op's own node; a
    caller that needs a tensor from it fails on the missing tensor methods
    instead of reading the wrong value."""
    return tuple(t.detach().cpu() for t in outputs)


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
    'ReLU', 'ReLU6', 'LeakyReLU', 'Sigmoid', 'Tanh', 'GELU', 'ErfGELU', 'ELU',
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
    n = int(s.num_generators)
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
    same premise as same_predicate_system: equal systems are the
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



