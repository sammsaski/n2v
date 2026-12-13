"""
Neural Network wrapper for verification.

Wraps PyTorch models to enable reachability analysis and verification.
"""

import itertools
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.fx as fx

from n2v.nn.reach import _function_node_to_module, network_breakdown, reach_pytorch_model
from n2v.sets import Box, Hexatope, Octatope, Star, Zono
from n2v.utils.model_preprocessing import refuse_training_mode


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
        layers: List of individual layers, populated lazily on first
            access. Triggers ``torch.fx.symbolic_trace`` on the model,
            which can fail for models with data-dependent control flow
            (e.g. ``if x.dim() == 2:``). Probabilistic verification
            methods (``flow_matching`` / ``conformal``) never read this
            attribute, so wrapping an untraceable model is fine as long
            as you don't call sound methods on it.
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
        self._layers_cache: Optional[List[nn.Module]] = None

        # Determine input/output sizes
        self.input_size = input_size
        self.output_size = None

        if input_size is not None:
            self._validate_input_size(input_size)

    @property
    def layers(self) -> List[nn.Module]:
        """Lazily-populated list of layers from ``torch.fx.symbolic_trace``.

        Raises ``TypeError`` on first access if the model has
        data-dependent control flow (or other torch.fx-untraceable
        constructs). Probabilistic methods never touch this property —
        only sound methods need a per-layer inventory.
        """
        if self._layers_cache is None:
            self._layers_cache = self._extract_layers(self.model)
        return self._layers_cache

    def _extract_layers(self, model: nn.Module) -> List[nn.Module]:
        """
        Extract individual layers from the model using torch.fx tracing.

        Traces the model's forward() to capture all operations including
        functional calls (e.g., ``F.relu``).

        Args:
            model: PyTorch model

        Returns:
            List of layers

        Raises:
            TypeError: If the model cannot be traced by torch.fx
        """
        # GraphModules (from onnx2torch or prior tracing)
        #   already have a graph
        if isinstance(model, fx.GraphModule):
            return self._extract_layers_from_graph(model)

        try:
            gm = torch.fx.symbolic_trace(model)
            return self._extract_layers_from_graph(gm)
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
            elif node.op == 'call_function':
                layer = _function_node_to_module(node)
            elif node.op == 'call_method' and node.target == 'flatten':
                layer = nn.Flatten(
                    start_dim=node.args[1] if len(node.args) > 1 else node.kwargs.get('start_dim', 0),
                    end_dim=node.args[2] if len(node.args) > 2 else node.kwargs.get('end_dim', -1))
            if layer is None:
                raise NotImplementedError(
                    f"layers has no layer for node {node.name!r} ({node.op} {node.target})")
            layers.append(layer)
            previous = node

        return layers

    def _validate_input_size(self, input_size: tuple) -> None:
        """Validate input size by running a forward pass on zeros of the
        model's own floating type."""
        dtype = next((t.dtype for t in itertools.chain(self.model.parameters(), self.model.buffers())
                      if t.is_floating_point()), torch.float32)   # in the model's own order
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
        if self.input_size is not None and method in ('exact', 'approx'):
            given = kwargs.setdefault('input_shape', self.input_size)
            if tuple(given) != tuple(self.input_size):
                raise ValueError(
                    f"input_shape={tuple(given)} is not the input_size "
                    f"{tuple(self.input_size)} of this NeuralNetwork")
        return reach_pytorch_model(
            self.model,
            input_set,
            method=method,
            **kwargs
        )

    def __str__(self) -> str:
        """The breakdown of the network: one line per layer with n2v's
        reference of the layer (a key of `layer_methods`), its type, its
        output shape where the input size is known, and what it reads.
        Printing traces the model; a model that torch.fx cannot trace
        prints as its repr."""
        graph = self.model
        if not isinstance(graph, fx.GraphModule):
            try:
                graph = fx.symbolic_trace(graph)
            except Exception:  # noqa: BLE001 - not traceable: no breakdown
                return repr(self)
        table = network_breakdown(graph, self.input_size)
        weights = ' and '.join(str(t).replace('torch.', '') for t in self.weight_dtypes) or 'none'
        return (f"NeuralNetwork: {len(table.splitlines()) - 1} layers, weights {weights}"
                + (f", input {tuple(self.input_size)}" if self.input_size is not None else '')
                + '\n' + table)

    def __repr__(self) -> str:
        # Don't trigger the lazy ``layers`` property — that would
        # ``torch.fx``-trace the model just to render a string. Show '?'
        # until something else has caused the trace to run.
        n_layers = (
            len(self._layers_cache) if self._layers_cache is not None else '?'
        )
        return f"NeuralNetwork(layers={n_layers}, input_size={self.input_size})"
