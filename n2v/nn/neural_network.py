"""
Neural Network wrapper for verification.

Wraps PyTorch models to enable reachability analysis and verification.
"""

import itertools
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.fx as fx

from n2v.nn.reach import (
    dummy_shapes, network_breakdown, reach_pytorch_model, trace_and_check, with_layers_for_calls,
)
from n2v.sets import Box, Hexatope, Octatope, Star, Zono
from n2v.utils.model_loader import load_onnx
from n2v.utils.model_preprocessing import model_number_type, refuse_training_mode


class NeuralNetwork:
    """
    Neural Network wrapper for formal verification.

    Wraps a PyTorch nn.Module to enable reachability analysis using
    set-based methods (Star, Zono, Box).

    Attributes:
        model: The given module itself. n2v never switches its mode: a
            module that holds a Dropout or a BatchNorm in training mode is
            refused.
        weight_dtypes: The floating types of the model's parameters and
            buffers, read once here (for example (torch.float32,)); empty
            for a model without one.
        graph: The model as a torch.fx graph, traced on the first read and
            kept. The sound reach, the printed breakdown and `layers` read
            this one graph, so the layer references that are printed are
            those of every run. Tracing can fail for models with
            data-dependent control flow (e.g. ``if x.dim() == 2:``).
            Probabilistic verification methods (``flow_matching`` /
            ``conformal``) never read it, so wrapping an untraceable model
            is fine as long as you don't call sound methods on it.
        layers: List of individual layers of a model that is a chain,
            read from `graph` on the first access.
        input_size: Expected input size
        output_size: Output size
    """

    def __init__(self, model: nn.Module, input_size: Optional[tuple] = None) -> None:
        """
        Initialize NeuralNetwork wrapper.

        Args:
            model: PyTorch model (nn.Module)
            input_size: Expected input size (excluding batch dim)
        """
        if not isinstance(model, nn.Module):
            raise TypeError("Model must be a PyTorch nn.Module")

        refuse_training_mode(model)
        self.model = model
        self.weight_dtypes: Tuple[torch.dtype, ...] = tuple(sorted(
            {t.dtype for t in itertools.chain(model.parameters(), model.buffers())
             if t.is_floating_point()}, key=str))
        self._graph: Optional[fx.GraphModule] = None
        self._compare = None        # compares the trace with the model on given input shapes
        self._compared = set()      # and the shapes on which it did
        self._layers_cache: Optional[List[nn.Module]] = None

        # Determine input/output sizes
        self.input_size = input_size
        self.output_size = None

        if input_size is not None:
            self._validate_input_size(input_size)

    @classmethod
    def from_onnx(cls, onnx_path: Union[str, Path], *,
                  check_onnxruntime: bool = True) -> 'NeuralNetwork':
        """
        The NeuralNetwork of an ONNX file, loaded by `load_onnx`.

        Args:
            onnx_path: Path to the ONNX file.
            check_onnxruntime: Compare the loaded module with onnxruntime
                on random inputs and refuse a module that differs by more
                than float32 rounding. On by default.

        Raises:
            FileNotFoundError, UnsupportedError, ModelError: As `load_onnx`
                raises them.
        """
        return cls(load_onnx(onnx_path, check_onnxruntime=check_onnxruntime))

    @property
    def graph(self) -> fx.GraphModule:
        """The model as a torch.fx graph, traced on the first read and kept.

        Raises:
            TypeError: torch.fx cannot trace the model (data-dependent
                control flow, for example). Probabilistic methods never
                read the graph.
        """
        if self._graph is None:
            traced, self._compare = trace_and_check(self.model)
            self._graph = with_layers_for_calls(traced)
        return self._graph

    def _graph_for(self, shapes: List[Tuple[int, ...]]) -> fx.GraphModule:
        """`graph`, compared with the model on an input of one of `shapes`. A shape is compared once."""
        graph = self.graph
        if tuple(shapes) not in self._compared:
            self._compare(shapes)
            self._compared.add(tuple(shapes))
        return graph

    @property
    def layers(self) -> List[nn.Module]:
        """The layers of a model that is a chain, read from `graph` on the
        first access.

        Raises:
            TypeError: torch.fx cannot trace the model.
            NotImplementedError: The model is not a chain, or an operation
                has no layer.
        """
        if self._layers_cache is None:
            self._layers_cache = self._extract_layers_from_graph(self.graph)
        return self._layers_cache

    def _extract_layers_from_graph(
        self, gm: fx.GraphModule,
    ) -> List[nn.Module]:
        """The layers of a model that is a chain, in order.

        A chain has one input, and every operation reads the output of the
        one before it and nothing else. A flatten called without a start
        axis flattens from axis 0, as torch does.

        Raises:
            NotImplementedError: The model is not a chain (a residual
                connection, an operation with a second tensor or a constant
                of the graph as input), or an operation has no layer.
        """
        named_modules = dict(gm.named_modules())
        layers = []
        previous = None

        for node in gm.graph.nodes:
            if node.op == 'placeholder' and previous is None:
                previous = node
                continue
            if node.all_input_nodes != [previous]:
                raise NotImplementedError(
                    f"layers lists a chain of one-input layers, and node {node.name!r} "
                    f"({node.op}) reads {[n.name for n in node.all_input_nodes]}, not the "
                    f"output of {getattr(previous, 'name', None)!r} alone")
            if node.op == 'output':
                continue
            layer = None
            if node.op == 'call_module':
                layer = named_modules.get(node.target)
            if layer is None:
                raise NotImplementedError(
                    f"layers has no layer for node {node.name!r} ({node.op} {node.target})")
            layers.append(layer)
            previous = node

        return layers

    def _validate_input_size(self, input_size: tuple) -> None:
        """Validate input size by running a forward pass on zeros of the
        model's own floating type."""
        dtype = model_number_type(self.model)
        try:
            with torch.no_grad():
                output = self.model(torch.zeros(1, *input_size, dtype=dtype))
        except Exception as e:
            raise ValueError(f"Model forward pass failed with input size {input_size}: {e}")
        if not isinstance(output, torch.Tensor):
            raise ValueError(
                f"the model returns a {type(output).__name__}, not one tensor; NeuralNetwork "
                f"takes a model with one output")
        self.output_size = tuple(output.shape[1:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor

        Returns:
            Output tensor
        """
        with torch.no_grad():
            return self.model(x)

    def reach(
        self,
        input_set: Union['Star', 'Zono', 'Box', 'Hexatope', 'Octatope'],
        method: str = 'exact',
        **kwargs
    ) -> List:
        """
        Perform reachability analysis.

        This is the primary interface for reachability analysis. It dispatches
        to the appropriate reach implementation based on the chosen ``method``
        and the input set type.

        Args:
            input_set: Input specification. Sound methods accept
                ``Star``/``Zono``/``Box``/``Hexatope``/``Octatope``.
                Probabilistic methods (``'flow_matching'``) require a ``Box``.
            method: Reachability method to use:

                - ``'exact'`` (Star only): exact reachability with splitting.
                  A layer whose only rule is an over-approximation stops the
                  run before the first layer; `layer_methods` names the
                  layers where 'approx' is accepted.
                - ``'approx'`` (Star, Box, Zono, Hexatope, Octatope):
                  over-approximate reachability with relaxation.
                - ``'flow_matching'`` (Box only): probabilistic reachability
                  via flow-matching + conformal calibration. Returns a
                  :class:`ProbabilisticSet`. A model-agnostic free-function
                  alternative is :func:`n2v.probabilistic.flow_reach` —
                  use it directly when your model isn't a PyTorch
                  ``nn.Module`` (any callable ``y = model(x)`` works).
                - ``'conformal'`` (Box only): probabilistic reachability
                  via surrogate-based conformal inference. Returns a
                  :class:`ProbabilisticBox`. A model-agnostic free-function
                  alternative is :func:`n2v.probabilistic.conformal_reach`.
                - ``'clopper_pearson'`` (Box only): candidate box certified by
                  the exact binomial (Clopper-Pearson) bound. Returns a
                  :class:`ProbabilisticBox`. A model-agnostic free-function
                  alternative is
                  :func:`n2v.probabilistic.clopper_pearson_reach`.
                - ``'scenario'`` (Box only): smallest box around all samples,
                  certified by the scenario approach. Returns a
                  :class:`ProbabilisticBox`. A model-agnostic free-function
                  alternative is :func:`n2v.probabilistic.scenario_reach`.
            **kwargs: Method-specific arguments. Either bare kwargs (e.g.
                ``parallel=True``, ``n_workers=8`` for sound; ``epsilon=...``,
                ``m=...`` for flow_matching) **or** a typed config object
                (``ReachConfig`` for sound, ``FlowReachConfig`` for
                flow_matching) via ``config=``. The two styles are
                mutually exclusive; passing both raises ``TypeError``.
                For the sound methods the keywords are the fields of
                `ReachConfig`, checked the same way in both styles; among
                them `layer_methods` gives single layers a method of their
                own, by n2v's layer reference (ReLU_2: the type and the
                number of the layer, as printing the handle lists them)
                or by layer type.

        Returns:
            For sound methods: list of output sets (same type as input).
            For ``'flow_matching'``: a :class:`ProbabilisticSet`.
            For ``'conformal'``, ``'clopper_pearson'`` and ``'scenario'``: a
            :class:`ProbabilisticBox`.

        Example:
            >>> from n2v.nn import NeuralNetwork
            >>> from n2v.sets import Star, Box
            >>> import torch.nn as nn
            >>>
            >>> # Sound exact reach:
            >>> model = nn.Sequential(nn.Linear(2, 5), nn.ReLU(), nn.Linear(5, 1))
            >>> net = NeuralNetwork(model)
            >>> input_star = Star.from_bounds(lb, ub)
            >>> output_stars = net.reach(input_star, method='exact')
            >>>
            >>> # Probabilistic flow-matching reach:
            >>> from n2v.probabilistic import FlowReachConfig
            >>> prob_set = net.reach(
            ...     Box(lb, ub), method='flow_matching',
            ...     config=FlowReachConfig(epsilon=0.001, m=8000, seed=42),
            ... )
        """
        if self.input_size is not None:
            given = kwargs.setdefault('input_shape', self.input_size)
            if tuple(given) != tuple(self.input_size):
                raise ValueError(
                    f"input_shape={tuple(given)} is not the input_size "
                    f"{tuple(self.input_size)} of this NeuralNetwork")
        return reach_pytorch_model(
            self._graph_for(dummy_shapes(input_set, kwargs.get('input_shape'))) if method in ('exact', 'approx')
            else self.model,
            input_set,
            method=method,
            **kwargs
        )

    def __str__(self) -> str:
        """The breakdown of the network: one line per layer with n2v's
        reference of the layer (a key of `layer_methods`), its type, its
        output shape where the input size is known, and what it reads.
        A model that torch.fx cannot trace prints as its repr."""
        try:
            graph = self.graph
        except TypeError:   # not traceable: no breakdown
            return repr(self)
        table = network_breakdown(graph, self.input_size)
        weights = ' and '.join(str(t).replace('torch.', '') for t in self.weight_dtypes) or 'none'
        return (f"NeuralNetwork: {len(table.splitlines()) - 1} layers, weights {weights}"
                + (f", input {tuple(self.input_size)}" if self.input_size is not None else '')
                + '\n' + table)

    def __repr__(self) -> str:
        # Never traces and never reads `layers`: '?' until `layers` was read.
        n_layers = (
            len(self._layers_cache) if self._layers_cache is not None else '?'
        )
        return f"NeuralNetwork(layers={n_layers}, input_size={self.input_size})"
