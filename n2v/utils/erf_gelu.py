"""
GELU as one layer.

Up to opset 19, ONNX has no GELU, and a file spells it out:
0.5 x (1 + erf(x / c)), with c the square root of 2 as a float32 number, or
with a product by 1 / c. The rules for the parts lose the tie between x and
erf(x / c) and add two variables per entry of a star instead of one. So
load_onnx puts one ErfGELU module in the place of the last node of such a
chain. The module computes the function of the file: with c rounded, that is
not quite nn.GELU, and the rules of n2v.reachability.layers.gelu bound it as
it is.
"""

from itertools import permutations

import numpy as np
import torch
import torch.nn as nn
from onnx2torch.node_converters.activations import OnnxErf

from n2v.utils.rms_norm import ChainReader, replace_chains

# The square root of 2 lies strictly between these two neighbours.
_ROOT_2 = (1.4142135623730949, 1.4142135623730951)
# How far x / c may be from x / sqrt(2), relative to it, for a GELU. A float32
# constant is within 6e-8.
_NEAR = 1e-6


class ErfGELU(nn.Module):
    """0.5 x (1 + erf(x / number)), or erf(x number).

    Attributes:
        number: The constant of the file, near sqrt(2) or 1 / sqrt(2).
        divides: Whether x is divided by it.
        scale: Bounds (low, high) of k with erf(...) = erf(k x / sqrt(2)).
            The function is x P(k x), with P the distribution function of
            the standard normal distribution.
    """

    def __init__(self, number: float, divides: bool):
        super().__init__()
        self.number, self.divides = float(number), bool(divides)
        low, high = (root / self.number if divides else root * self.number for root in _ROOT_2)
        self.scale = (float(np.nextafter(low, -np.inf)), float(np.nextafter(high, np.inf)))
        if not (1.0 - _NEAR <= self.scale[0] and self.scale[1] <= 1.0 + _NEAR):
            raise ValueError(f"{number!r} is not the constant of a GELU")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The activation, entry by entry."""
        inner = x / self.number if self.divides else x * self.number
        return x * (torch.erf(inner) + 1.0) * 0.5

    def extra_repr(self) -> str:
        """What repr() shows."""
        return f"number={self.number}, divides={self.divides}"


class _Matcher(ChainReader):
    """Finds the chains that compute a GELU with Erf."""

    def factors(self, node):
        """The triples of factors of a product of a product, in every way to read it."""
        for inner, last in self.both_ways(self.operands(node, 'Mul')):
            pair = self.operands(inner, 'Mul')
            if pair:
                yield (*pair, last)

    def layer(self, x, inner):
        """The ErfGELU of x when inner is x / c or x * c with its constant, or None."""
        quotient = self.operands(inner, 'Div')
        pairs = [(quotient, True)] if quotient else [(p, False) for p in self.both_ways(self.operands(inner, 'Mul'))]
        for (operand, constant), divides in pairs:
            number = self.number(constant)
            if operand is x and number is not None and number > 0.0:
                try:
                    return ErfGELU(number, divides)
                except ValueError:
                    return None
        return None

    def match(self, node):
        """(x, layer) when the node is the result of a GELU of x, or None."""
        for triple in self.factors(node):
            for half, x, plus_one in permutations(triple):
                if self.number(half) != 0.5:
                    continue
                for value, one in self.both_ways(self.operands(plus_one, 'Add')):
                    inner = self.of_one(value, OnnxErf)
                    layer = self.layer(x, inner) if inner is not None and self.number(one) == 1.0 else None
                    if layer is not None:
                        return x, layer
        return None


def fuse_erf_gelu(model: nn.Module) -> nn.Module:
    """Put one ErfGELU module in the place of every chain that computes one
    (n2v.utils.rms_norm.replace_chains)."""
    return replace_chains(model, _Matcher, "erf_gelu")
