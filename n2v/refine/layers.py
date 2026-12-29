"""
A graph of operations as layers, for the proofs with splits of ReLUs of `n2v.nn.conv_bounds`.

`n2v.refine.graph.lower_graph` reads a network that comes from an ONNX file or is written in PyTorch. `conv_net` turns
its operations into the layers that `n2v.nn.conv_bounds.Search` bounds. Those proofs also work where every input
changes, as in an image with noise, while splits of the input box only pay with few of them.

Rounding. The numbers W and b of an operation are results of up to k roundings of numbers whose absolute values add up
to M and to its `b_size`. The error of W is then at most about k 2^-53 M. For a pass back through a layer `Search`
allows 8 (n + f + 200) errors of the size 2^-53 |W|, where n is the number of entries of the largest value of the
network and f that of the longest sum in a layer. The pass itself needs about n + f of them. An operation is taken only
with M <= 2 |W| and k <= 2 (n + 200). The roundings behind W and b then use at most half of the part with n.
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import torch

from n2v.errors import UnsupportedError
from n2v.nn.conv_bounds import ConvNet
from n2v.nn.conv_bounds import Op as Layer
from n2v.refine.graph import Convolution, GraphNet, LastAxis, Matrix, Op

_MOST_CANCELLED = 2.0
_MOST_ENTRIES = 2**27           # of a dense matrix

Value = Tuple[int, Tuple[int, ...]]             # the number of a value and its shape without the batch axis


class _Layers:
    """Collects the layers. Every method returns the value that its last layer gives."""

    def __init__(self, inputs: int):
        self.layers: List[Layer] = []
        self.shapes: List[Tuple[int, ...]] = [(inputs,)]

    def add(self, kind: str, of, shape, **numbers) -> Value:
        self.shapes.append(tuple(shape))
        self.layers.append(Layer(kind, len(self.shapes) - 1, tuple(of), **numbers))
        return len(self.shapes) - 1, tuple(shape)

    def shaped(self, value: Value, shape) -> Value:
        return value if value[1] == tuple(shape) else self.add("view", [value[0]], shape)

    def scaled(self, value: Value, factor: torch.Tensor, b: torch.Tensor, size: torch.Tensor) -> Value:
        """factor * value + b, with a number for each entry."""
        return self.add("scale", [value[0]], value[1], **{
            name: x.reshape(value[1]).clone() for name, x in (("W", factor), ("b", b), ("size", size))})

    def convolved(self, value: Value, layer: Convolution, b, size) -> Value:
        """The convolution, with b in it if b has one number for each channel, else in a layer behind it."""
        options, two = layer.options, len(layer.before) == 3
        if not two or options["groups"] != 1 or any(d != 1 for d in options["dilation"]):
            raise UnsupportedError("a convolution with groups or dilations, or with other than two dimensions")
        first, sizes = b.reshape(layer.after)[:, :1, :1], size.reshape(layer.after)
        inside = bool((b.reshape(layer.after) == first).all())
        zero = torch.zeros(layer.after[0], dtype=torch.float64)
        value = self.shaped(value, layer.before)
        out = self.add("deconv" if layer.turned else "conv", [value[0]], layer.after, W=layer.weight,
                       b=first.reshape(-1).clone() if inside else zero, size=sizes.amax((1, 2)) if inside else zero,
                       stride=tuple(options["stride"]), pad=tuple(options["padding"]))
        return out if inside else self.scaled(out, torch.ones_like(b), b, size)

    def multiplied(self, value: Value, matrix: Matrix, b, size) -> Value:
        """The matrix, as a layer that scales or moves entries if it is no more than that."""
        W, M = (part.tocsr() for part in matrix.sparse)
        if M.nnz and bool((M - _MOST_CANCELLED * abs(W) > 0).nnz):
            raise UnsupportedError("a weight that is much smaller than the numbers that it was computed from")
        counts = np.diff(W.indptr)
        if W.nnz and counts.max() <= 1:
            at, factor = np.zeros(W.shape[0], dtype=np.int64), np.ones(W.shape[0])
            at[counts == 1], factor[counts == 1] = W.indices + 1, W.data
            if not np.array_equal(at, np.arange(1, W.shape[1] + 1)):
                value = self.add("pick", [self.shaped(value, (W.shape[1],))[0]], (W.shape[0],), at=torch.as_tensor(at))
            if (factor == 1).all() and not bool(size.any()):
                return value
            return self.scaled(value, torch.as_tensor(factor), b, size)
        if W.shape[0] * W.shape[1] > _MOST_ENTRIES:
            raise UnsupportedError("a matrix that is too large")
        return self.add("linear", [self.shaped(value, (W.shape[1],))[0]], (W.shape[0],),
                        W=torch.as_tensor(W.toarray()), b=b.clone(), size=size.clone())

    def on_the_last_axis(self, value: Value, part: LastAxis, b, size) -> Value:
        """x C for each row x of the value. With several rows this is a convolution of windows with one entry, over an
        image with the entries of a row as its channels."""
        rows = part.columns // part.q
        if rows == 1:
            return self.add("linear", [self.shaped(value, (part.q,))[0]], (part.r,), W=part.C.T.contiguous(),
                            b=b.clone(), size=size.clone())
        first = torch.arange(1, rows * part.q + 1).reshape(rows, part.q).T.reshape(-1)
        value = self.add("pick", [self.shaped(value, (part.columns,))[0]], (part.q, rows, 1), at=first)
        zero = torch.zeros(part.r, dtype=torch.float64)
        value = self.add("conv", [value[0]], (part.r, rows, 1), W=part.C.T[:, :, None, None].contiguous(), b=zero,
                         size=zero)
        back = torch.arange(1, rows * part.r + 1).reshape(part.r, rows).T.reshape(-1)
        value = self.add("pick", [value[0]], (part.rows,), at=back)
        return self.scaled(value, torch.ones_like(b), b, size) if bool(size.any()) else value

    def affine(self, op: Op, values: List[Value]) -> Value:
        """The sum of the maps of an operation, plus its constant."""
        zero = torch.zeros(op.width, dtype=torch.float64)
        b, size = (zero if x is None else x.reshape(-1) for x in (op.b, op.b_size))
        total: Optional[Value] = None
        for j, part in zip(op.of, op.maps):
            numbers = (b, size) if len(op.maps) == 1 else (zero, zero)
            if isinstance(part, Convolution):
                one = self.convolved(values[j], part, *numbers)
            elif isinstance(part, Matrix):
                one = self.multiplied(values[j], part, *numbers)
            elif isinstance(part, LastAxis):
                one = self.on_the_last_axis(values[j], part, *numbers)
            else:
                raise UnsupportedError(f"a linear map of the type {type(part).__name__}")
            total = one if total is None else self.add("add", [self.shaped(total, one[1])[0], one[0]], one[1])
        if total is None:
            raise UnsupportedError("a constant value")
        if len(op.maps) > 1 and bool(size.any()):
            total = self.scaled(total, torch.ones_like(b), b, size)
        return total


def conv_net(net: GraphNet) -> ConvNet:
    """The layers of a graph of linear operations and ReLUs, on the processor.

    Args:
        net: The graph, as `lower_graph` returns it. Of a graph with merged operations the one before is taken.

    Raises:
        UnsupportedError: An operation is no such layer, or a weight lost too many digits before it was stored.
    """
    net = net.plain[0] if net.plain else net
    layers, values, most = _Layers(net.inputs), [], max(op.k for op in net.ops)
    for op in net.ops:
        if op.kind == "input":
            values.append((0, (op.width,)))
        elif op.kind == "affine":
            values.append(layers.affine(op, values))
        elif op.kind == "relu":
            number, shape = values[op.of[0]]
            values.append(layers.add("relu", [number], shape))
        else:
            raise UnsupportedError(f"the operation {op.kind!r}")
    number, shape = values[-1]
    if len(shape) != 1 or number != len(layers.shapes) - 1 or not layers.layers:
        layers.add("view", [number], (math.prod(shape),))
    if most > 2 * (max(map(math.prod, layers.shapes)) + 200):
        raise UnsupportedError(f"a weight with {most} roundings behind it")
    return ConvNet(layers.layers, layers.shapes)
