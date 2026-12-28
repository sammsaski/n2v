"""
RMSNorm as one layer.

ONNX files spell RMSNorm out: Pow, ReduceMean, Add, Sqrt, and a division or a
product with the reciprocal. One rule for the whole is tighter than a rule
for each part (n2v.reachability.layers.layer_norm), so load_onnx puts one
RMSNorm module in the place of the last node of such a chain. The module
computes the same function with the same operations.
"""

from typing import Callable, Optional, Sequence

import torch
import torch.fx as fx
import torch.nn as nn
from onnx2torch.node_converters.binary_math_operations import OnnxBinaryMathOperation
from onnx2torch.node_converters.constant import OnnxConstant
from onnx2torch.node_converters.pow import OnnxPow, OnnxSqrt
from onnx2torch.node_converters.reciprocal import OnnxReciprocal
from onnx2torch.node_converters.reduce import OnnxReduceStaticAxes

from n2v.errors import ModelError


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps), with the mean over the given axes.

    Attributes:
        axes: The axes of the mean, as the file names them.
        eps: The number added to the mean, positive.
    """

    def __init__(self, axes: Sequence[int], eps: float):
        super().__init__()
        self.axes, self.eps = tuple(int(a) for a in axes), float(eps)
        if not self.axes:
            raise ModelError("an RMSNorm needs the axes of its mean")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The normalized tensor."""
        return x * torch.reciprocal(torch.sqrt(torch.mean(x * x, dim=self.axes, keepdim=True) + self.eps))

    def extra_repr(self) -> str:
        """What repr() shows."""
        return f"axes={self.axes}, eps={self.eps}"


_MATH = OnnxBinaryMathOperation


class ChainReader:
    """Reads the nodes of a converted graph backwards from their result."""

    def __init__(self, model: fx.GraphModule):
        self._model, self._modules = model, dict(model.named_modules())

    def module(self, node, kind):
        """The module that the node calls when it is of this kind, or None."""
        module = self._modules.get(node.target) if isinstance(node, fx.Node) and node.op == 'call_module' else None
        return module if isinstance(module, kind) else None

    def number(self, node) -> Optional[float]:
        """The value of a constant of one entry that adds no axis, or None."""
        value = None
        if isinstance(node, fx.Node) and node.op == 'get_attr':
            value = self._model
            for name in node.target.split('.'):
                value = getattr(value, name)
        elif self.module(node, OnnxConstant) is not None:
            value = self._modules[node.target].value
        if not isinstance(value, torch.Tensor) or value.numel() != 1 or value.dim() > 1:
            return None
        return float(value)

    def operands(self, node, word: str):
        """The two operands of an Add, Mul or Div node, or None."""
        module = self.module(node, _MATH)
        wanted = {'Add': torch.add, 'Mul': torch.mul, 'Div': None}[word]
        if module is None or len(node.args) != 2 or node.kwargs or module.broadcast is not None:
            return None
        function = module.math_op_function
        found = function is wanted if wanted is not None else 'div' in getattr(function, '__name__', '')
        return tuple(node.args) if found else None

    def of_one(self, node, kind):
        """The operand of a node of one operand and of this kind, or None."""
        return node.args[0] if self.module(node, kind) is not None and len(node.args) == 1 else None

    @staticmethod
    def both_ways(pair):
        """The pair in both orders, or nothing for None."""
        return [] if pair is None else [pair, pair[::-1]]


class _Matcher(ChainReader):
    """Finds the chains that compute an RMSNorm."""

    def root_of(self, node):
        """The operand of the Sqrt whose reciprocal the node is, or None."""
        root = self.of_one(node, OnnxReciprocal)
        if root is None:
            quotient = self.operands(node, 'Div')
            root = quotient[1] if quotient and self.number(quotient[0]) == 1.0 else None
        return None if root is None else self.of_one(root, OnnxSqrt)

    def norm(self, x, under_root) -> Optional[RMSNorm]:
        """The layer when under_root is mean(x^2) + eps, or None."""
        for mean, eps in self.both_ways(self.operands(under_root, 'Add')):
            eps, square = self.number(eps), self.of_one(mean, OnnxReduceStaticAxes)
            if eps is None or not eps > 0.0 or square is None:
                continue
            reduction = self.module(mean, OnnxReduceStaticAxes)
            if reduction.operation_type != 'ReduceMean' or not reduction.keepdims or not reduction.axes:
                continue
            power = self.module(square, OnnxPow)
            if power is not None:
                squared = (len(square.args) == 2 and square.args[0] is x and power.broadcast is None
                           and self.number(square.args[1]) == 2.0)
            else:
                squared = self.operands(square, 'Mul') == (x, x)
            if squared:
                return RMSNorm(reduction.axes, eps)
        return None

    def match(self, node):
        """(x, layer) when the node is the result of an RMSNorm of x, or None."""
        candidates = [(x, self.root_of(other)) for x, other in self.both_ways(self.operands(node, 'Mul'))]
        quotient = self.operands(node, 'Div')
        if quotient:
            candidates.append((quotient[0], self.of_one(quotient[1], OnnxSqrt)))
        for x, under_root in candidates:
            layer = None if under_root is None else self.norm(x, under_root)
            if layer is not None:
                return x, layer
        return None


def replace_chains(model: nn.Module, matcher: Callable, prefix: str) -> nn.Module:
    """Put one module in the place of every chain of nodes that a matcher finds.

    The nodes of a chain whose value is read elsewhere stay for that reader.
    A model without such a chain comes back as it is.

    Args:
        model: The module onnx2torch returns. Changed in place.
        matcher: Makes an object of the model whose match(node) is the pair
            (operand, module) for the last node of a chain, else None.
        prefix: The name of the new modules, before their number.

    Returns:
        The same module.
    """
    if not isinstance(model, fx.GraphModule):
        return model
    reader, fused = matcher(model), 0
    for node in list(model.graph.nodes):
        found = reader.match(node)
        if found is None:
            continue
        x, layer = found
        name = f"{prefix}_{fused}"
        while hasattr(model, name):              # a node of the file may have this name
            name += "_"
        fused += 1
        model.add_module(name, layer)
        with model.graph.inserting_before(node):
            new = model.graph.call_module(name, (x,))
        node.replace_all_uses_with(new)
        model.graph.erase_node(node)
    if fused:
        model.graph.eliminate_dead_code()
        model.graph.lint()
        model.delete_all_unused_submodules()
        model.recompile()
    return model


def fuse_rms_norm(model: nn.Module) -> nn.Module:
    """Put one RMSNorm module in the place of every chain that computes one
    (replace_chains)."""
    return replace_chains(model, _Matcher, "rms_norm")
