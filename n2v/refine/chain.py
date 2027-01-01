"""
A loaded ONNX network as a chain of Linear and ReLU layers.

The branch and bound of n2v.refine takes an nn.Sequential. load_onnx returns
a graph, and many files spell a Linear out as MatMul and Add, or start with a
Sub of the mean. linear_relu_chain reads such a graph as a chain, and returns
None for a network of any other form.

Every weight of the chain is a number of the file, the negative of one, 0 or
1. Nothing is multiplied out, so the chain is exactly the function of the
graph over the real numbers. An Add to a layer that has a bias already, a Sub
and a Mul become a Linear layer of their own, with a diagonal matrix.
"""

from typing import Any, Dict, Optional

import torch
import torch.fx as fx
import torch.nn as nn
from onnx2torch.node_converters.binary_math_operations import OnnxBinaryMathOperation
from onnx2torch.node_converters.constant import OnnxConstant
from onnx2torch.node_converters.flatten import OnnxFlatten as ConverterFlatten
from onnx2torch.node_converters.identity import OnnxCopyIdentity
from onnx2torch.node_converters.matmul import OnnxMatMul
from onnx2torch.node_converters.reshape import OnnxReshape
from onnx2torch.node_converters.squeeze import OnnxSqueezeDynamicAxes, OnnxSqueezeStaticAxes
from onnx2torch.node_converters.unsqueeze import OnnxUnsqueezeDynamicAxes, OnnxUnsqueezeStaticAxes

from n2v.nn.function_calls import MemoryWatch
from n2v.utils.onnx_modules import OnnxFlatten

# These keep the entries and their row-major order.
_SAME_ENTRIES = (nn.Flatten, nn.Unflatten, nn.Identity, OnnxCopyIdentity, ConverterFlatten, OnnxFlatten, OnnxReshape,
                 OnnxSqueezeStaticAxes, OnnxSqueezeDynamicAxes,
                 OnnxUnsqueezeStaticAxes, OnnxUnsqueezeDynamicAxes)

# Every module that a chain may hold. OnnxConstant gives a constant.
_KNOWN = _SAME_ENTRIES + (nn.Dropout, nn.ReLU, nn.Linear, OnnxMatMul, OnnxBinaryMathOperation, OnnxConstant)

# The largest diagonal matrix that is written out, in rows.
_MAX_DIAGONAL = 4096


class _NoChain(Exception):
    """The network is no chain of Linear and ReLU layers."""


class _Values(MemoryWatch):
    """Runs a graph and keeps the value of every node."""

    def __init__(self, model: fx.GraphModule):
        super().__init__(model)
        self.of: Dict[fx.Node, Any] = {}

    def run_node(self, n: fx.Node) -> Any:
        self.of[n] = super().run_node(n)
        return self.of[n]


class _Chain:
    """The layers read so far. A matrix and a bias are float64 tensors."""

    def __init__(self, size: int):
        self.size, self.layers = size, []

    def linear(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        """Append weight x + bias."""
        rows, columns = weight.shape
        if columns != self.size:
            raise _NoChain
        layer = nn.Linear(columns, rows, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.copy_(weight)
            layer.bias.copy_(torch.zeros(rows, dtype=torch.float64) if bias is None else bias)
        self.layers.append(layer)
        self.size = rows

    def scale(self, factor: torch.Tensor) -> None:
        """Append factor * x, entry by entry."""
        if self.size > _MAX_DIAGONAL:
            raise _NoChain
        self.linear(torch.diag(factor))

    def shift(self, term: torch.Tensor) -> None:
        """Append x + term: the bias of the last layer when it has none."""
        if not self.layers or isinstance(self.layers[-1], nn.ReLU) or torch.any(self.layers[-1].bias != 0):
            self.scale(torch.ones(self.size, dtype=torch.float64))
        with torch.no_grad():
            self.layers[-1].bias.copy_(term)

    def relu(self) -> None:
        """Append a ReLU. CrownBatch wants a Linear layer in front of it."""
        if not self.layers or isinstance(self.layers[-1], nn.ReLU):
            self.scale(torch.ones(self.size, dtype=torch.float64))
        self.layers.append(nn.ReLU())


def _constant(model: fx.GraphModule, node: Any, value: Dict[fx.Node, Any]) -> torch.Tensor:
    """The float64 value of a constant of the file. One that the graph
    computes from others is refused: its value is rounded."""
    kept = isinstance(node, fx.Node) and (node.op == 'get_attr' or (
        node.op == 'call_module' and type(model.get_submodule(node.target)) is OnnxConstant))
    if not kept or not isinstance(value[node], torch.Tensor) or not value[node].is_floating_point():
        raise _NoChain
    return value[node].detach().double()


def _append(chain: _Chain, model: fx.GraphModule, node: fx.Node, x: fx.Node, value: Dict[fx.Node, Any]) -> None:
    """Append what the node computes from x and from constants."""
    module = model.get_submodule(node.target)
    before, after = value[x].shape, value[node].shape
    if type(module) in _SAME_ENTRIES or (type(module) is nn.Dropout and not module.training):
        if node.args[0] is not x or after.numel() != chain.size:
            raise _NoChain
    elif type(module) is nn.ReLU:
        chain.relu()
    elif type(module) is nn.Linear:
        if before[-1] != chain.size:                 # several rows
            raise _NoChain
        chain.linear(module.weight.detach().double(), None if module.bias is None else module.bias.detach().double())
    elif type(module) is OnnxMatMul and len(node.args) == 2:
        first, second = node.args
        matrix = _constant(model, second if first is x else first, value)
        if matrix.dim() != 2:
            raise _NoChain
        if first is x and before[-1] == chain.size:                              # a row times the matrix
            chain.linear(matrix.T)
        elif second is x and len(before) > 1 and before[-2] == chain.size:       # the matrix times a column
            chain.linear(matrix)
        else:
            raise _NoChain
    elif type(module) is OnnxBinaryMathOperation and len(node.args) == 2 and module.broadcast is None:
        first, second = node.args
        if after.numel() != chain.size:
            raise _NoChain
        term = _constant(model, second if first is x else first, value).expand(after).reshape(-1)
        if module.math_op_function is torch.add:
            chain.shift(term)
        elif module.math_op_function is torch.sub and first is x:
            chain.shift(-term)
        elif module.math_op_function is torch.sub:
            chain.scale(-torch.ones(chain.size, dtype=torch.float64))
            chain.shift(term)
        elif module.math_op_function is torch.mul:
            chain.scale(term)
        else:
            raise _NoChain
    else:
        raise _NoChain


def linear_relu_chain(model: nn.Module, input_shape) -> Optional[nn.Sequential]:
    """The network as an nn.Sequential of float64 Linear and ReLU layers.

    Args:
        model: The module load_onnx returns, in eval mode. Not changed.
        input_shape: The shape of the input tensor, with its batch axis if it
            has one, which must be 1.

    Returns:
        The chain, on the flat input (1, n) in row-major order, or None when
        the network has another layer or a branch, or takes several inputs.
    """
    if not isinstance(model, fx.GraphModule):
        return None
    nodes = list(model.graph.nodes)
    inputs = [n for n in nodes if n.op == 'placeholder']
    if len(inputs) != 1 or not all(
            type(model.get_submodule(n.target)) in _KNOWN if n.op == 'call_module'
            else n.op in ('placeholder', 'get_attr', 'output') for n in nodes):
        return None
    kinds = {p.dtype for p in model.state_dict().values() if p.is_floating_point()}
    run = _Values(model)
    try:
        with torch.no_grad():
            run.run(torch.zeros(tuple(input_shape), dtype=kinds.pop() if len(kinds) == 1 else torch.float32))
    except (RuntimeError, TypeError, ValueError, IndexError):
        return None
    if run.overwrote is not None:
        return None
    x, chain = inputs[0], _Chain(run.of[inputs[0]].numel())
    depends = {x}                               # the nodes whose value depends on the input
    try:
        for n in nodes:
            if n is x or not depends.intersection(n.all_input_nodes):
                continue
            if depends.intersection(n.all_input_nodes) != {x} or n.kwargs:
                return None                     # a value from further back: a branch
            if n.op == 'output':
                return nn.Sequential(*chain.layers).eval() if n.args[0] is x and chain.layers else None
            _append(chain, model, n, x, run.of)
            depends.add(n)
            x = n
    except _NoChain:
        return None
    return None
