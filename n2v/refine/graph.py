"""
A loaded ONNX network as a short list of operations on flat vectors.

`linear_relu_chain` reads a network that is a chain of Linear and ReLU
layers. This module reads networks with branches: sums, products, slices,
concatenations, convolutions, and constants that the file computes from other
constants. `lower_graph` returns the operations, or None for a network with
anything else in it. `n2v.refine.graph_bounds` bounds them over boxes.

Everything linear between two nonlinear operations is multiplied out to one
matrix, so few operations are left. The entries of such a matrix, and the
constants of the file that are computed, are rounded. Each comes with a
magnitude M and a count k: the exact entry differs from the float64 one by at
most gamma_k M (Higham). The bounds count that error with the rounding of
their own.

The network stands for the function of its parameters over the real numbers,
as in `n2v.refine.chain`. A cast to a floating type of 32 bits or more
changes nothing, and a cast to fewer bits is not read.
"""

import copy
import operator
import functools
import itertools
import warnings
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from onnx2torch.node_converters.binary_math_operations import OnnxBinaryMathOperation, _onnx_div
from onnx2torch.node_converters.cast import OnnxCast
from onnx2torch.node_converters.clip import OnnxClip
from onnx2torch.node_converters.concat import OnnxConcat
from onnx2torch.node_converters.functions import OnnxFunction
from onnx2torch.node_converters.gather import OnnxGather
from onnx2torch.node_converters.global_average_pool import OnnxGlobalAveragePoolWithKnownInputShape
from onnx2torch.node_converters.matmul import OnnxMatMul
from onnx2torch.node_converters.min_max import OnnxMinMax
from onnx2torch.node_converters.neg import OnnxNeg
from onnx2torch.node_converters.pow import OnnxPow
from onnx2torch.node_converters.reduce import OnnxReduceStaticAxes, OnnxReduceSumStaticAxes
from onnx2torch.node_converters.resize import OnnxResize
from onnx2torch.node_converters.roundings import OnnxRound
from onnx2torch.node_converters.slice import OnnxSlice as ConverterSlice, OnnxSliceV9
from onnx2torch.node_converters.split import OnnxSplit, OnnxSplit13
from onnx2torch.node_converters.transpose import OnnxTranspose

from n2v.nn.function_calls import MemoryWatch
from n2v.nn.reach import constants_as_layers
from n2v.refine.chain import _SAME_ENTRIES, _Values
from n2v.refine.scalar import Piecewise, Table, usable
from n2v.utils.onnx_modules import OnnxSlice

# Each entry of the result is an entry of the first argument.
_MOVES = _SAME_ENTRIES + (OnnxSlice, ConverterSlice, OnnxSliceV9, OnnxGather, OnnxTranspose, OnnxSplit, OnnxSplit13,
                          OnnxResize, nn.Upsample, nn.PixelShuffle, nn.PixelUnshuffle, nn.ChannelShuffle)

# The same for functions, and for methods of a tensor by their names. The values show that such a call only moves
# entries.
_MOVING_CALLS = {operator.getitem, F.pixel_shuffle, F.pixel_unshuffle, F.interpolate, 'view', 'expand', 'expand_as',
                 'repeat', 'contiguous', 't', 'reshape_as', 'view_as'}
for _name in ('reshape', 'transpose', 'swapaxes', 'swapdims', 'movedim', 'moveaxis', 'permute', 'flatten', 'unflatten',
              'ravel', 'squeeze', 'unsqueeze', 'chunk', 'split', 'tensor_split', 'unbind', 'select', 'narrow', 'flip',
              'roll', 'clone', 'tile', 'broadcast_to', 'index_select'):
    _MOVING_CALLS |= {_name, getattr(torch, _name)}

# These give numbers of a shape, not of the values.
_SHAPE_CALLS = {'size', 'dim', 'numel', 'ndimension', torch.numel}

# The layers that `_Reader.call` knows. A network with another one is refused before any matrix of it is built.
_LAYERS = frozenset(_MOVES + (
    nn.Dropout, OnnxCast, OnnxNeg, OnnxConcat, OnnxBinaryMathOperation, OnnxMatMul, nn.Linear, nn.Conv1d, nn.Conv2d,
    nn.ConvTranspose1d, nn.ConvTranspose2d, nn.BatchNorm1d, nn.BatchNorm2d, OnnxReduceSumStaticAxes,
    OnnxReduceStaticAxes, OnnxGlobalAveragePoolWithKnownInputShape, nn.AdaptiveAvgPool2d, nn.MaxPool2d, nn.AvgPool2d,
    OnnxMinMax, OnnxClip, nn.Hardtanh, nn.ReLU6, nn.LeakyReLU, OnnxFunction, OnnxPow, OnnxRound, nn.ReLU, nn.Sigmoid,
    nn.Tanh, nn.SiLU))

# A matrix with more nonzero entries than this is not multiplied out.
_MAX_ENTRIES = 3_000_000
_LEAST = 1e-250             # products of constants below this are refused
_LOST_IN_A_RUN = 2.0 ** -149    # more than a product of a run in 32 bits loses when it is below the normal numbers
# A matrix is kept dense from this share of nonzero entries on.
_DENSE = 0.15


class Unsupported(Exception):
    """The network has a part that the bounds do not know."""


# ---------------------------------------------------------------------------
# Linear maps
# ---------------------------------------------------------------------------


def _plain_sums():
    """On a graphics card cuDNN may choose a convolution whose rounding is not that of a sum of products. Without it
    the entries of the windows are multiplied as matrices."""
    return torch.backends.cudnn.flags(enabled=False)


class _Movable:
    """A linear map whose tensors can move to another device."""

    def on(self, device):
        """The same map there."""
        there = copy.copy(self)
        for name, value in vars(self).items():
            if torch.is_tensor(value):
                setattr(there, name, value.to(device))
        return there


class Matrix(_Movable):
    """x -> W x for rows of x, with the magnitudes of the entries of W."""

    def __init__(self, W: sp.csr_matrix, M: sp.csr_matrix):
        self.rows, self.columns = W.shape
        W, M = W.tocsr(), M.tocsr()
        W.sum_duplicates()
        M.sum_duplicates()
        self.terms = int(max(_most(W), _most(W.tocsc()), _most(M), _most(M.tocsc()), 1))
        self.row_terms = torch.as_tensor(np.maximum(np.diff(W.indptr), np.diff(M.indptr)).astype(np.float64))
        dense = max(W.nnz, M.nnz) > _DENSE * self.rows * self.columns or self.rows * self.columns <= 4096
        self.entries = self.rows * self.columns if dense else 2 * W.nnz
        self.dense, self._list = dense, None
        self.sparse = W, M                      # stays in main memory
        if dense:
            self.W, self.M = torch.as_tensor(W.toarray()), torch.as_tensor(M.toarray())
            self.same = False
        else:
            self.W, self.M = _csr(W), _csr(M)
            self.WT = _csr(W.T.tocsr())

    def forward(self, x):
        return x @ self.W.T if self.dense else (self.W @ x.T).T

    def size(self, x):
        """M x for x >= 0."""
        return x @ self.M.T if self.dense else (self.M @ x.T).T

    def adjoint(self, rows):
        """L W for rows L."""
        return rows @ self.W if self.dense else (self.WT @ rows.T).T

    def entry_list(self):
        """The row, the column, the value and the magnitude of each entry that is not 0."""
        if self._list is None or self._list[0].device != self.W.device:
            W, M = (x if self.dense else x.to_dense() for x in (self.W, self.M))
            row, column = torch.nonzero(M != 0, as_tuple=True)
            self._list = row, column, W[row, column], M[row, column]
        return self._list


def _most(W) -> int:
    return int(np.diff(W.indptr).max()) if W.shape[0 if W.format == "csr" else 1] else 0


def _csr(W) -> torch.Tensor:
    # torch 2.8 takes an empty tensor that comes from numpy for one that is not contiguous.
    index, columns = (torch.as_tensor(part.astype(np.int64)) if len(part) else torch.zeros(0, dtype=torch.int64)
                      for part in (W.indptr, W.indices))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")             # torch calls its sparse matrices a beta feature
        return torch.sparse_csr_tensor(index, columns, torch.as_tensor(np.array(W.data, dtype=np.float64)),
                                       size=W.shape, check_invariants=True)


# From this number of products on, rows that repeat are multiplied once.
_REPEATS = 2**26
_AT_ONCE = 2**14                # rows that are compared at once


@functools.lru_cache(maxsize=32)
def _weights(count: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.rand(count, generator=torch.Generator().manual_seed(0), dtype=dtype).to(device)


def _times(rows: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """rows @ matrix. A network that works on tokens meets the same row many times: zeros where a token does not
    change, and the tokens that parts or regions share."""
    if len(rows) * matrix.numel() < _REPEATS:
        return rows @ matrix
    key = rows @ _weights(rows.shape[1], rows.dtype, rows.device)
    values, group = torch.unique(key, return_inverse=True)
    if 2 * len(values) > len(rows):
        return rows @ matrix
    number = torch.arange(len(rows), device=rows.device)
    first = torch.full((len(values),), len(rows), device=rows.device).scatter_reduce_(0, group, number, "amin")
    # Equal keys only suggest equal rows. NaN is not equal to itself and ends here too.
    if not all((part == rows[first[at]]).all() for part, at in zip(rows.split(_AT_ONCE), group.split(_AT_ONCE))):
        return rows @ matrix
    return (rows[first] @ matrix)[group]


class LastAxis(_Movable):
    """x -> x C on the last axis of a tensor (..., q), for an exact (q, r) matrix C of the file."""

    def __init__(self, C: np.ndarray, blocks: int):
        self.C, self.M = torch.as_tensor(C), torch.as_tensor(np.abs(C))
        self.q, self.r = C.shape
        self.rows, self.columns = blocks * self.r, blocks * self.q
        self.terms, self.entries = max(C.shape), blocks * C.size
        self.row_terms = torch.full((self.rows,), float(self.q), dtype=torch.float64)

    def _on_blocks(self, x, matrix):
        return _times(x.reshape(-1, matrix.shape[0]), matrix).reshape(len(x), -1)

    def forward(self, x):
        return self._on_blocks(x, self.C)

    def size(self, x):
        return self._on_blocks(x, self.M)

    def adjoint(self, rows):
        return self._on_blocks(rows, self.C.T)


class Convolution(_Movable):
    """A convolution, or a transposed one, without its bias."""

    def __init__(self, module, before: Tuple[int, ...], after: Tuple[int, ...]):
        self.apply, self.back = {nn.Conv1d: (F.conv1d, F.conv_transpose1d), nn.Conv2d: (F.conv2d, F.conv_transpose2d),
                                 nn.ConvTranspose1d: (F.conv_transpose1d, F.conv1d),
                                 nn.ConvTranspose2d: (F.conv_transpose2d, F.conv2d)}[type(module)]
        if module.padding_mode != "zeros" or isinstance(module.padding, str):
            raise Unsupported("a convolution with another padding")
        self.turned = isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d))
        self.weight = module.weight.detach().double()
        self.before, self.after = tuple(before[1:]), tuple(after[1:])
        self.options = dict(stride=module.stride, padding=module.padding, dilation=module.dilation,
                            groups=module.groups)
        # The size that the transposed one of the two leaves open.
        large, small = (self.after, self.before) if self.turned else (self.before, self.after)
        self.extra = tuple(n - ((m - 1) * s - 2 * p + d * (k - 1) + 1) for n, m, s, p, d, k in zip(
            large[1:], small[1:], module.stride, module.padding, module.dilation, module.kernel_size))
        self.rows, self.columns = int(np.prod(self.after)), int(np.prod(self.before))
        self.terms = int(np.prod(module.kernel_size)) * max(module.in_channels, module.out_channels)
        self.entries = int(np.prod(module.kernel_size)) * module.in_channels * self.rows // module.groups
        self.row_terms = torch.full((self.rows,), float(self.entries // self.rows), dtype=torch.float64)

    def _forward(self, x, weight):
        extra = dict(output_padding=self.extra) if self.turned else {}
        with _plain_sums():
            return self.apply(x.reshape(-1, *self.before), weight, **self.options, **extra).reshape(len(x), -1)

    def forward(self, x):
        return self._forward(x, self.weight)

    def size(self, x):
        return self._forward(x, self.weight.abs())

    def adjoint(self, rows):
        extra = {} if self.turned else dict(output_padding=self.extra)
        with _plain_sums():
            sums = self.back(rows.reshape(-1, *self.after), self.weight, **self.options, **extra)
        # An output padding of at least the stride leaves room for more sums than there are inputs.
        return sums[(..., *(slice(n) for n in self.before[1:]))].reshape(len(rows), -1)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


@dataclass
class Op:
    """One operation. `kind` is "input", "affine" (the sum of maps of the
    values `of`, plus b), "relu", "square", "cube", "reciprocal", "sigmoid", "tanh",
    "sin", "cos", "floor", "piecewise" (the functions of `table`) or "product"
    (entry by entry, of two values)."""

    kind: str
    width: int
    of: Tuple[int, ...] = ()
    maps: Tuple[Any, ...] = ()
    b: Optional[torch.Tensor] = None
    b_size: Optional[torch.Tensor] = None
    k: int = 0                      # the count of roundings behind the entries of the maps and of b
    # The error of this operation in a run of the network, as a share of its size, (width). None: it has none.
    run: Optional[torch.Tensor] = None
    table: Optional[Table] = None
    # For such a run of an affine operation, whose steps the reader has multiplied out: what their products lose
    # where they are below the normal numbers of 32 bits, (width), and (p, q) with |v| <= p |x| + q for every
    # number v of a step and the largest |x| of the values that the operation reads.
    lost: Optional[torch.Tensor] = None
    peak: Tuple[float, float] = (0.0, 0.0)


class GraphNet(nn.Module):
    """The operations of a network. As a module it maps flat inputs (B, n) to
    flat outputs in float64."""

    def __init__(self, ops: List[Op]):
        super().__init__()
        self.ops = ops
        self.inputs, self.outputs = ops[0].width, ops[-1].width
        self.kinds = {op.kind for op in ops}
        # The largest number of rounded operations behind a computed number.
        # A sum over all operations is far more than any path has.
        self.terms = 2 * self.inputs + sum(
            op.k + op.width + sum(m.terms + m.columns for m in op.maps) + 16 for op in ops)
        self.anchor = nn.Parameter(torch.zeros(1, dtype=torch.float64), requires_grad=False)
        self.plain: Tuple[GraphNet, ...] = ()       # the same network before operations were merged

    @property
    def device(self) -> torch.device:
        return self.anchor.device

    def on(self, device) -> "GraphNet":
        """The same network with its tensors on another device."""
        net = GraphNet([replace(op, maps=tuple(m.on(device) for m in op.maps),
                                b=None if op.b is None else op.b.to(device),
                                b_size=None if op.b_size is None else op.b_size.to(device),
                                table=None if op.table is None else op.table.on(device),
                                run=None if op.run is None else op.run.to(device),
                                lost=None if op.lost is None else op.lost.to(device)) for op in self.ops])
        net.anchor = nn.Parameter(self.anchor.detach().to(device), requires_grad=False)
        return net

    def values(self, x: torch.Tensor) -> List[torch.Tensor]:
        """The values of all operations at the points x (B, n)."""
        out: List[torch.Tensor] = []
        for op in self.ops:
            out.append(x if op.kind == "input" else evaluate(op, [out[j] for j in op.of], len(x)))
        return out

    def forward(self, x):
        return self.values(x.reshape(len(x), -1).double())[-1]


def with_errors_of_a_run(ops: List[Op]) -> List[Op]:
    """The operations of a network, not merged, each with its error in a run
    in 32 bits. A sum of k products has the error gamma_k of its magnitudes,
    in any order, and one product, division or root the error of its own
    rounding. A ReLU and a floor are exact. What a product loses below the
    normal numbers is in `Op.lost`, and the bounds give no proof where a
    number of a step can be beyond the numbers of 32 bits (`Op.peak`).

    Raises:
        Unsupported: The accuracy of an operation is not known: it is an
            approximation that differs from library to library.
    """
    out = []
    for op in ops:
        count = {"input": 0, "relu": 0, "floor": 0, "square": 1, "product": 1, "reciprocal": 1, "cube": 2,
                 # the products of a row, its constant, and the roundings behind the entries
                 "affine": sum(m.row_terms for m in op.maps) + op.k + 1}.get(op.kind)
        if count is None:
            raise Unsupported(f"the error of {op.kind!r} in 32 bits is not known")
        if op.kind not in ("input", "relu", "floor"):
            share = torch.as_tensor(count, dtype=torch.float64).expand(op.width) * 2.0 ** -24
            op = replace(op, run=torch.where(share < 0.5, share / (1 - share), torch.inf) * (1 + 2.0 ** -40))
        out.append(op)
    return out


def evaluate(op: Op, x: List[torch.Tensor], batch: int) -> torch.Tensor:
    if op.kind == "affine":
        y = op.b.expand(batch, -1)
        for linear, value in zip(op.maps, x):
            y = y + linear.forward(value)
        return y
    if op.kind == "product":
        return x[0] * x[1]
    if op.kind == "piecewise":             # no value where the functions are not known, so no point counts as unsafe
        return torch.where(op.table.inside(x[0], x[0]), op.table.values(x[0]), torch.nan)
    return {"relu": torch.relu, "square": torch.square, "cube": lambda v: v * v * v,
            "reciprocal": torch.reciprocal, "sigmoid": torch.sigmoid, "tanh": torch.tanh, "sin": torch.sin,
            "cos": torch.cos, "floor": torch.floor}[op.kind](x[0])


# ---------------------------------------------------------------------------
# Reading the graph
# ---------------------------------------------------------------------------


def _least(x) -> float:
    """The least magnitude that is not 0."""
    x = np.abs(x)
    return float(np.min(x, where=x > 0, initial=np.inf))


def _no_underflow(first, *others) -> None:
    """Refuse products that float64 cannot hold. The error of a number is counted as a share of its magnitude, and a
    product that becomes 0 has none."""
    if _least(first) * min(map(_least, others), default=np.inf) < _LEAST:
        raise Unsupported("numbers whose product is too small for float64")


_number = itertools.count(1).__next__       # a number for each value that the reader computes


@dataclass
class _Linear:
    """A value of the graph: the sum of matrices times values of operations,
    plus b, for the entries of a tensor in row-major order.

    `names` says what each entry is: (j, i) for entry i of the value of
    operation j, and (-c, i) for entry i of the value that the reader
    computed as its number c. Two values are the same when their names are.
    Equal numbers do not say that: they can stand for different real values,
    and a run of the network rounds two computations of one value
    differently."""

    shape: Tuple[int, ...]
    parts: Dict[int, Tuple[sp.csr_matrix, sp.csr_matrix]]
    b: np.ndarray
    b_size: np.ndarray
    k: int = 0
    names: Optional[np.ndarray] = None          # (entries, 2)
    lost: Optional[np.ndarray] = None           # as Op.lost, for the steps so far
    peak: Tuple[float, float] = (0.0, 0.0)      # as Op.peak

    def __post_init__(self):
        if self.names is None:
            self.names = np.stack([np.full(self.b.size, -_number()), np.arange(self.b.size)], 1)
        if self.lost is None:
            self.lost = np.zeros(self.b.size)
        reach = sum((np.asarray(M.sum(axis=1)).reshape(-1) for _, M in self.parts.values()), np.zeros(self.b.size))
        self.peak = (max(self.peak[0], float(reach.max(initial=0.0))),
                     max(self.peak[1], float(np.max(self.b_size, initial=0.0))))

    def after(self, *others: "_Linear") -> Tuple[float, float]:
        """The peak of a value that is made of this one and others."""
        return tuple(max(v.peak[i] for v in (self, *others)) for i in (0, 1))

    def as_factor(self) -> np.ndarray:
        """The magnitudes of this constant where it multiplies a value. What a run in 32 bits has lost in the constant
        is in them as the error of one rounding of the product, which is a share of 2^-24."""
        return self.b_size + self.lost * 2.0 ** 24

    def rows(self, index: np.ndarray, shape) -> "_Linear":
        """The entries with these numbers, as a tensor of another shape."""
        index = np.asarray(index).reshape(-1)
        same = index.size == self.b.size and np.array_equal(index, np.arange(index.size))
        parts = self.parts if same else {j: (W[index], M[index]) for j, (W, M) in self.parts.items()}
        return _Linear(tuple(shape), dict(parts), self.b[index], self.b_size[index], self.k, self.names[index],
                       self.lost[index], self.peak)

    def broadcast(self, shape) -> "_Linear":
        index = np.broadcast_to(np.arange(self.b.size).reshape(self.shape), shape)
        return self.rows(index, shape)

    def times(self, T: sp.csr_matrix, size: sp.csr_matrix, shape, k: int) -> "_Linear":
        """T times this value. `size` and k are the magnitudes and the count of T."""
        _no_underflow(size.data, self.b_size, *(M.data for _, M in self.parts.values()))
        terms = _most(T.tocsr())
        lost = size @ self.lost + _LOST_IN_A_RUN * np.diff(T.tocsr().indptr)
        return _Linear(tuple(shape), {j: ((T @ W).tocsr(), (size @ M).tocsr()) for j, (W, M) in self.parts.items()},
                       T @ self.b, size @ self.b_size, self.k + k + terms + 1, lost=lost, peak=self.peak)

    def scaled(self, factor: np.ndarray, size: np.ndarray, k: int) -> "_Linear":
        """The entries times factors."""
        _no_underflow(size, self.b_size, *(M.data for _, M in self.parts.values()))
        D, E = sp.diags(factor).tocsr(), sp.diags(size).tocsr()
        return _Linear(self.shape, {j: ((D @ W).tocsr(), (E @ M).tocsr()) for j, (W, M) in self.parts.items()},
                       factor * self.b, size * self.b_size, self.k + k + 1,
                       lost=size * self.lost + _LOST_IN_A_RUN, peak=self.peak)


def _constant(value) -> _Linear:
    value = np.asarray(value.detach().cpu().numpy() if torch.is_tensor(value) else value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise Unsupported("a constant that is not finite")
    return _Linear(value.shape, {}, value.reshape(-1), np.abs(value).reshape(-1))


# The whole numbers that the floor of a line may be, where it becomes part of a function of one number.
_FLOORS = range(-16, 16)


class _Reader:
    """Goes through the nodes of a graph and writes the operations.

    With `curves`, a value that depends on one entry of an earlier operation,
    through several ReLUs, products or jumps, becomes one operation."""

    def __init__(self, model: fx.GraphModule, value: Dict[fx.Node, Any], x: fx.Node, curves: bool = False):
        self.model, self.value, self.curves = model, value, curves
        shape = tuple(value[x].shape)
        n = int(np.prod(shape))
        self.ops = [Op("input", n)]
        self.of: Dict[fx.Node, Any] = {x: self.entries(0, np.arange(n), shape)}
        self.known: Dict[tuple, Any] = {}           # operations that exist already
        # Operations whose entries are functions of one number: the operation, the entries, the functions, and for
        # a function with jumps the number of the floor that they come from, else 0.
        self.curve: Dict[int, Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.functions: List[Piecewise] = [Piecewise.identity()]
        self.number: Dict[tuple, Optional[int]] = {}
        self.floors: Dict[Tuple[int, int], int] = {}        # the number of the floor of each entry, by its name

    # ---- functions of one number ----

    def function(self, key: tuple, make) -> Optional[int]:
        """The number of a function, None if there is none. The key says how it is made."""
        if key not in self.number:
            f = make()
            self.number[key] = len(self.functions) if usable(f) else None
            if usable(f):
                self.functions.append(f)
        return self.number[key]

    def scalars(self, v: _Linear) -> Optional[Tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        """(j, entries, functions, floors) if each entry of v is a function of one entry of operation j, with the
        jumps of one floor at most."""
        row, source, entry, function, weight, size, floor = [], [], [], [], [], [], []
        for j, (W, M) in v.parts.items():
            both = (M + abs(W)).tocoo()                 # each entry of W or M, once
            at, rows, columns = self.curve.get(j), both.row, both.col
            if not len(rows):
                continue
            row.append(rows)
            source.append(np.full(len(rows), j if at is None else at[0]))
            entry.append(columns if at is None else at[1][columns])
            function.append(np.zeros(len(rows), int) if at is None else at[2][columns])
            floor.append(np.zeros(len(rows), int) if at is None else at[3][columns])
            weight.append(np.asarray(W[rows, columns]).reshape(-1))
            size.append(np.asarray(M[rows, columns]).reshape(-1))
        if not row:
            return None
        row, source, entry, function, weight, size, floor = map(np.concatenate, (
            row, source, entry, function, weight, size, floor))
        if (source != source[0]).any():
            return None
        order = np.argsort(row, kind="stable")
        row, entry, function, weight, size, floor = (a[order] for a in (row, entry, function, weight, size, floor))
        rows, starts = np.unique(row, return_index=True)
        if len(rows) != v.b.size or (np.minimum.reduceat(entry, starts) != np.maximum.reduceat(entry, starts)).any():
            return None
        # The jumps of two floors can lie in another order than their stored places.
        floors = np.maximum.reduceat(floor, starts)
        if (np.minimum.reduceat(np.where(floor == 0, np.repeat(floors, np.diff([*starts, len(row)])), floor), starts)
                != floors).any():
            return None
        out = np.zeros(v.b.size, int)
        for i, (a, z) in enumerate(zip(starts, [*starts[1:], len(row)])):
            terms = tuple(sorted(zip(function[a:z].tolist(), weight[a:z].tolist(), size[a:z].tolist())))
            key = ("sum", terms, float(v.b[i]), float(v.b_size[i]), v.k)
            number = 0 if terms == ((0, 1.0, 1.0),) and not v.b_size[i] and not v.b[i] and not v.k else self.function(
                key, lambda: Piecewise.combine([(self.functions[f], w, s) for f, w, s in terms], *key[2:]))
            if number is None:
                return None
            out[i] = number
        return int(source[0]), entry[starts], out, floors

    def entries(self, j: int, index: np.ndarray, shape) -> _Linear:
        """Entries of the value of operation j."""
        n = self.ops[j].width
        one = sp.identity(n, format="csr")
        names = np.stack([np.full(n, j), np.arange(n)], 1)
        return _Linear((n,), {j: (one, one)}, np.zeros(n), np.zeros(n), 0, names).rows(index, shape)

    def piecewise(self, at: Tuple[int, np.ndarray, np.ndarray], shape, step: str, values) -> _Linear:
        """An operation for functions of one number, which a step makes of these values."""
        def make():
            of = self.operation(self.entries(at[0], at[1], (len(at[1]),)))
            self.add(Op("piecewise", len(at[2]), (of,), table=Table(self.functions, at[2])), shape)
            self.curve[len(self.ops) - 1] = at
            return len(self.ops) - 1
        return self.entries(self.same("piecewise " + step, values, make), np.arange(len(at[2])), shape)

    def composed(self, kind: str, values) -> Optional[Tuple[int, np.ndarray, np.ndarray]]:
        """A nonlinear operation on functions of the same numbers."""
        if not self.curves or kind not in ("relu", "floor", "square", "product"):
            return None
        parts = [self.scalars(v) for v in values]
        if any(p is None for p in parts) or parts[0][0] != parts[-1][0] or (parts[0][1] != parts[-1][1]).any():
            return None
        one, other = parts[0][3], parts[-1][3]
        floors = np.maximum(one, other)
        if ((one != 0) & (other != 0) & (one != other)).any():
            return None                                 # a product of functions with the jumps of two floors
        if kind == "floor":                             # of a line: each entry gets the number of its floor
            floors = np.array([self.floors.setdefault((int(a), int(b)), len(self.floors) + 1)
                               for a, b in values[0].names], dtype=int)
        make = {"relu": lambda f, _: f.relu(), "floor": lambda f, _: f.floor(_FLOORS)}.get(kind, Piecewise.times)
        numbers = [self.function((kind, a, b), lambda: make(self.functions[a], self.functions[b]))
                   for a, b in zip(parts[0][2].tolist(), parts[-1][2].tolist())]
        return None if None in numbers else (*parts[0][:2], np.array(numbers), floors)

    def one_number(self, v: _Linear) -> _Linear:
        """v, as the value of an operation if an entry of it depends on several numbers."""
        if not self.curves or not v.parts or self.scalars(v) is not None:
            return v
        return self.entries(self.operation(v), np.arange(v.b.size), v.shape)

    def merged(self, v: _Linear) -> _Linear:
        """v, as one operation where it is a sum of several functions of the same number."""
        if not self.curves or not any(j in self.curve for j in v.parts):
            return v
        if max(np.sum([np.diff(W.indptr) for W, _ in v.parts.values()], axis=0), default=0) < 2:
            return v
        at = self.scalars(v)
        return v if at is None else self.piecewise(at, v.shape, "sum", (v,))

    # ---- values and operations ----

    def add(self, op: Op, shape) -> _Linear:
        """Append an operation. Its value, as a tensor of the given shape."""
        self.ops.append(op)
        return self.entries(len(self.ops) - 1, np.arange(op.width), shape)

    def same(self, kind: str, values, make) -> int:
        """The operation of this kind for these values, which `make` appends. Values with the same names get the
        same one, and values with equal numbers only do not."""
        names = [v.names for v in values]
        found = self.known.setdefault((kind, *((len(n), n[:1].tobytes()) for n in names)), [])
        for others, j in found:
            if all(map(np.array_equal, names, others)):
                return j
        found.append((names, make()))
        return found[-1][1]

    def operation(self, v: _Linear) -> int:
        """The number of the operation whose value is v."""
        if len(v.parts) == 1 and v.k == 0 and not v.b.any():
            (j, (W, _)), = v.parts.items()
            if W.shape[0] == W.shape[1] and W.nnz == W.shape[0] and (W != sp.identity(W.shape[0], format="csr")).nnz == 0:
                return j

        def make():
            order = sorted(v.parts)
            self.add(Op("affine", v.b.size, tuple(order), tuple(Matrix(*v.parts[j]) for j in order),
                        torch.as_tensor(np.array(v.b)), torch.as_tensor(np.array(v.b_size)), v.k,
                        lost=torch.as_tensor(np.array(v.lost)), peak=v.peak), v.shape)
            return len(self.ops) - 1
        return self.same("affine", (v,), make)

    def nonlinear(self, kind: str, *values: _Linear) -> _Linear:
        at = self.composed(kind, values)
        if at is not None and (kind not in ("relu", "floor") or not all(
                self.functions[f].is_line for f in self.scalars(values[0])[2])):
            return self.piecewise(at, values[0].shape, kind, values)
        of = tuple(self.operation(v) for v in values)
        if kind == "product" and of[0] == of[1]:
            kind, of = "square", of[:1]
        if (kind, of) not in self.known:
            self.add(Op(kind, values[0].b.size, of), values[0].shape)
            self.known[kind, of] = len(self.ops) - 1
            if at is not None:
                self.curve[self.known[kind, of]] = at
        j = self.known[kind, of]
        return self.entries(j, np.arange(self.ops[j].width), values[0].shape)

    def get(self, node: Any) -> _Linear:
        """The value of an argument: a node, or a number."""
        if not isinstance(node, fx.Node):
            return _constant(node)
        if self.of.get(node) is None:
            raise Unsupported(f"the constant {node}")
        return self.of[node]

    # ---- the kinds of nodes ----

    def positive(self, x: _Linear) -> _Linear:
        """The larger of x and 0."""
        if not x.parts:                                 # changes no value by more than its error
            return _Linear(x.shape, {}, np.maximum(x.b, 0.0), x.b_size, x.k, lost=x.lost, peak=x.peak)
        return self.nonlinear("relu", x)

    def extreme(self, values: List[_Linear], sign: float) -> _Linear:
        """The largest of tensors, entry by entry, and for the sign -1 the least: b + relu(a - b), b - relu(b - a)."""
        while len(values) > 1:
            pairs = [self.sum(b, self.positive(self.sum(*((a, b) if sign > 0 else (b, a)), -1.0)), sign)
                     for a, b in zip(values[::2], values[1::2])]
            values = pairs + values[2 * len(pairs):]
        return values[0]

    def limited(self, x: _Linear, least: Optional[float], most: Optional[float]) -> _Linear:
        """x between two numbers: least + relu(x - least) - relu(x - most)."""
        if least is not None and most is not None and least > most:
            raise Unsupported("limits in the wrong order")
        above = x if least is None else self.sum(
            _constant(least), self.positive(self.sum(x, _constant(least), -1.0)), 1.0)
        return above if most is None else self.sum(above, self.positive(self.sum(x, _constant(most), -1.0)), -1.0)

    def bent(self, x: _Linear, slope: float) -> _Linear:
        """x where it is positive, and slope times x elsewhere: slope x + (1 - slope) relu(x)."""
        rest = _Linear((), {}, np.array([1.0 - slope]), np.array([abs(1.0 - slope)]), 1)        # rounded once
        return self.sum(self.product(x, _constant(slope)), self.product(self.positive(x), rest), 1.0)

    def windows(self, module, x: _Linear, after) -> np.ndarray:
        """The entries under every window of a pooling layer, one row for each entry of its result. The border has the
        number -1."""
        if len(x.shape) != 4 or getattr(module, "dilation", 1) not in (1, (1, 1)):
            raise Unsupported(f"the windows of {type(module).__name__}")
        numbers = torch.arange(1, x.b.size + 1, dtype=torch.float64).reshape(-1, 1, *x.shape[2:])
        under = F.unfold(numbers, module.kernel_size, padding=module.padding, stride=module.stride).transpose(1, 2)
        if under.shape[:2].numel() != int(np.prod(after)):     # with `ceil_mode` one more may hang over the edge
            raise Unsupported(f"the windows of {type(module).__name__}")
        return under.reshape(-1, under.shape[2]).numpy().astype(np.int64) - 1

    def largest_of(self, x: _Linear, under: np.ndarray, shape, sign: float) -> _Linear:
        """The largest of the entries in every row of numbers, and for the sign -1 the least."""
        inside = np.take_along_axis(under, (under >= 0).argmax(1)[:, None], 1)
        under = np.where(under >= 0, under, inside)     # an entry of the border repeats one of the window
        return self.extreme([x.rows(column, shape) for column in under.T], sign)

    def mean_of(self, x: _Linear, under: np.ndarray, shape) -> _Linear:
        """The mean of the entries in every row of numbers."""
        if (under < 0).any():
            raise Unsupported("a mean over the border")
        return self.quotient(self.total_of(x, under, shape), _constant(float(under.shape[1])))

    @staticmethod
    def total_of(x: _Linear, under: np.ndarray, shape) -> _Linear:
        """The sum of the entries in every row of numbers."""
        rows, count = under.shape
        T = sp.csr_matrix((np.ones(under.size), under.reshape(-1), np.arange(rows + 1) * count), shape=(rows, x.b.size))
        return x.times(T, T, tuple(shape), 0)

    @staticmethod
    def groups(shape, axes, after) -> np.ndarray:
        """The entries that a reduction over axes joins, one row for each entry of its result."""
        axes = range(len(shape)) if axes is None else [axes] if isinstance(axes, int) else axes
        numbers = np.moveaxis(np.arange(int(np.prod(shape))).reshape(shape), sorted(a % len(shape) for a in axes),
                              range(-len(axes), 0))
        return numbers.reshape(int(np.prod(after)), -1)

    def sum(self, first: _Linear, second: _Linear, sign: float) -> _Linear:
        shape = np.broadcast_shapes(first.shape, second.shape)
        first, second = self.repeated(first, shape), self.repeated(second, shape)
        parts = dict(first.parts)
        for j, (W, M) in second.parts.items():
            old = parts.get(j)
            parts[j] = (sign * W, M) if old is None else ((old[0] + sign * W).tocsr(), (old[1] + M).tocsr())
        return _Linear(shape, parts, first.b + sign * second.b, first.b_size + second.b_size,
                       max(first.k, second.k) + 1, lost=first.lost + second.lost, peak=first.after(second))

    def repeated(self, v: _Linear, shape) -> _Linear:
        """v in a larger shape."""
        return (self.one_number(v) if np.prod(shape) > v.b.size else v).broadcast(shape)

    def product(self, first: _Linear, second: _Linear) -> _Linear:
        shape = np.broadcast_shapes(first.shape, second.shape)
        first, second = self.repeated(first, shape), self.repeated(second, shape)
        if first.parts and second.parts:
            return self.nonlinear("product", first, second)
        if not second.parts:
            first, second = second, first
        out = second.scaled(first.b, first.as_factor(), first.k)
        return replace(out, peak=out.after(first))

    def quotient(self, first: _Linear, second: _Linear) -> _Linear:
        if second.parts:
            return self.product(first, self.nonlinear("reciprocal", second))
        shape = np.broadcast_shapes(first.shape, second.shape)
        first, second = first.broadcast(shape), second.broadcast(shape)
        if second.k or not second.b.all():
            raise Unsupported("a division by a computed constant or by 0")
        inverse = 1.0 / second.b
        return first.scaled(inverse, np.abs(inverse), 1)

    def matrix_product(self, first: _Linear, second: _Linear) -> _Linear:
        """The product of two tensors of which one is constant, as numpy's matmul."""
        if first.parts and second.parts:
            raise Unsupported("a product of two matrices that depend on the input")
        # A vector is a matrix with one row on the left, with one column on the right, and the result has no such axis.
        if len(first.shape) == 1 or len(second.shape) == 1:
            row, column = len(first.shape) == 1, len(second.shape) == 1
            every = [np.arange(v.b.size) for v in (first, second)]
            out = self.matrix_product(first.rows(every[0], (1, *first.shape) if row else first.shape),
                                      second.rows(every[1], (*second.shape, 1) if column else second.shape))
            shape = out.shape[:-2] + (() if row else out.shape[-2:-1]) + (() if column else out.shape[-1:])
            return out.rows(np.arange(out.b.size), shape)
        turned = not first.parts and bool(second.parts)         # C X = (X' C')'
        if turned:
            first, second = self.transposed(second), self.transposed(first)
        if len(second.shape) != 2 or first.shape[-1] != second.shape[0]:
            raise Unsupported("a product with more than one constant matrix")
        q, r = second.shape
        out = self.last_axis(first, second.b.reshape(q, r), second.as_factor().reshape(q, r), second.k)
        out = replace(out, peak=out.after(second))
        return self.transposed(out) if turned else out

    @staticmethod
    def transposed(v: _Linear) -> _Linear:
        if len(v.shape) < 2:
            return v
        index = np.swapaxes(np.arange(v.b.size).reshape(v.shape), -1, -2)
        return v.rows(index, index.shape)

    def last_axis(self, x: _Linear, C: np.ndarray, size: np.ndarray, k: int) -> _Linear:
        """x C for a tensor x (..., q)."""
        blocks, shape = x.b.size // C.shape[0], (*x.shape[:-1], C.shape[1])
        if x.parts and blocks * np.count_nonzero(size) > _MAX_ENTRIES:
            if k:
                raise Unsupported("a large computed matrix")
            linear = LastAxis(np.array(C), blocks)
            zero = torch.zeros(linear.rows, dtype=torch.float64)
            return self.add(Op("affine", linear.rows, (self.operation(x),), (linear,), zero, zero), shape)
        one = sp.identity(blocks, format="csr")
        return x.times(sp.kron(one, sp.csr_matrix(C.T), format="csr"), sp.kron(one, sp.csr_matrix(size.T), format="csr"),
                       shape, k)

    def reduce_sum(self, x: _Linear, axes, keep: bool) -> _Linear:
        axes = tuple(range(len(x.shape))) if axes is None else tuple(int(a) % len(x.shape) for a in np.ravel(axes))
        kept = tuple(1 if a in axes else n for a, n in enumerate(x.shape))
        goes = np.broadcast_to(np.arange(int(np.prod(kept))).reshape(kept), x.shape).reshape(-1)
        T = sp.csr_matrix((np.ones(goes.size), (goes, np.arange(goes.size))), shape=(int(np.prod(kept)), goes.size))
        return x.times(T, T, kept if keep else tuple(n for a, n in enumerate(x.shape) if a not in axes), 0)

    def normalization(self, module, x: _Linear) -> _Linear:
        if module.training or module.running_var is None:
            raise Unsupported("a normalization by the batch")
        mean, var, weight, bias = (other if p is None else p.detach().double().numpy() for p, other in (
            (module.running_mean, None), (module.running_var, None), (module.weight, np.ones(module.num_features)),
            (module.bias, np.zeros(module.num_features))))
        _no_underflow(weight, 1 / np.sqrt(var + module.eps))
        scale = weight / np.sqrt(var + module.eps)              # three roundings, counted twice
        _no_underflow(mean, scale)
        shape = (1, mean.size, *[1] * (len(x.shape) - 2))
        factor = _Linear(shape, {}, scale, np.abs(scale), 6)
        # A run divides and then multiplies by the weight, so the weight is a factor of what the division loses.
        shift = _Linear(shape, {}, bias - mean * scale, np.abs(bias) + np.abs(mean * scale), 9,
                        lost=_LOST_IN_A_RUN * np.abs(weight))
        return self.sum(self.product(x, factor), shift, 1.0)

    def convolution(self, module, x: _Linear, after) -> _Linear:
        if len(x.shape) != len(module.kernel_size) + 2 or x.shape[0] != 1 or not x.parts:
            raise Unsupported("a convolution of several samples or of a constant")
        linear = Convolution(module, x.shape, after)
        b = torch.zeros(after[1], dtype=torch.float64) if module.bias is None else module.bias.detach().double()
        b = b.reshape(-1, *[1] * len(module.kernel_size)).expand(after[1:]).reshape(-1).clone()
        return self.add(Op("affine", linear.rows, (self.operation(x),), (linear,), b, b.abs()), after)

    def call(self, node: fx.Node) -> Any:
        """The value of a node, or a tuple of values."""
        module, args = self.model.get_submodule(node.target), node.args
        if node.kwargs:
            raise Unsupported("arguments by name")
        kind = type(module)
        after = tuple(getattr(self.value[node], "shape", ()))
        if kind in _MOVES or (kind is nn.Dropout and not module.training):
            return self.move(module, node)
        if kind is OnnxCast:
            if not module.torch_dtype.is_floating_point:
                raise Unsupported("a cast to whole numbers")
            if torch.finfo(module.torch_dtype).bits < 32:           # it rounds by far more than any count has
                raise Unsupported("a cast to fewer than 32 bits")
            x = self.get(args[0])
            if x.parts:
                return x
            if x.k:
                raise Unsupported("a cast of a computed constant")
            return _constant(self.value[node])                      # a number of the file, rounded to another one
        if kind is OnnxNeg:
            return self.get(args[0]).scaled(*(np.full(self.get(args[0]).b.size, s) for s in (-1.0, 1.0)), -1)
        if kind is OnnxConcat:
            parts = [self.get(a) for a in args]
            return self.concatenation(parts, module.axis)
        if kind is OnnxBinaryMathOperation and module.broadcast is None:
            first, second = map(self.get, args)
            step = module.math_op_function
            if step in (torch.add, torch.sub):
                return self.sum(first, second, 1.0 if step is torch.add else -1.0)
            if step is torch.mul:
                return self.product(first, second)
            if step is _onnx_div:
                return self.quotient(first, second)
        if kind is OnnxMatMul:
            return self.matrix_product(*map(self.get, args))
        if kind is nn.Linear:
            weight = module.weight.detach().double().numpy()
            out = self.last_axis(self.get(args[0]), weight.T, np.abs(weight.T), 0)
            return out if module.bias is None else self.sum(out, _constant(module.bias), 1.0)
        if kind in (nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.ConvTranspose2d):
            return self.convolution(module, self.get(args[0]), after)
        if kind in (nn.BatchNorm1d, nn.BatchNorm2d):
            return self.normalization(module, self.get(args[0]))
        if kind is OnnxReduceSumStaticAxes or (kind is OnnxReduceStaticAxes and module.operation_type == "ReduceSum"):
            axes, keep = (getattr(module, name, getattr(module, "_" + name, None)) for name in ("axes", "keepdims"))
            return self.reduce_sum(self.get(args[0]), axes, bool(keep))
        if kind is OnnxReduceStaticAxes and module.operation_type in ("ReduceMean", "ReduceMax", "ReduceMin"):
            x = self.get(args[0])
            joined = self.groups(x.shape, module.axes, after)
            return self.mean_of(x, joined, after) if module.operation_type == "ReduceMean" else self.largest_of(
                x, joined, after, 1.0 if module.operation_type == "ReduceMax" else -1.0)
        if kind is OnnxGlobalAveragePoolWithKnownInputShape or (
                kind is nn.AdaptiveAvgPool2d and module.output_size in (1, (1, 1))):
            x = self.get(args[0])
            return self.mean_of(x, self.groups(x.shape, range(2, len(x.shape)), after), after)
        if kind is nn.MaxPool2d and not module.return_indices:
            x = self.get(args[0])
            return self.largest_of(x, self.windows(module, x, after), after, 1.0)
        if kind is nn.AvgPool2d and module.divisor_override is None:
            x = self.get(args[0])
            return self.mean_of(x, self.windows(module, x, after), after)
        if kind is OnnxMinMax:
            return self.extreme(list(map(self.get, args)), 1.0 if module._operator is torch.amax else -1.0)
        if kind in (OnnxClip, nn.Hardtanh, nn.ReLU6):
            return self.limited(self.get(args[0]), *(self.number_of(getattr(module, end), node)
                                                     for end in ("min_val", "max_val")))
        if kind is nn.LeakyReLU:
            slope = self.number_of(module.negative_slope, node)
            if slope != module.negative_slope and self.value[node].dtype in (torch.float16, torch.bfloat16):
                raise Unsupported(f"the slope {module.negative_slope} of a LeakyReLU next to numbers of 16 bits")
            return self.bent(self.get(args[0]), slope)
        if kind is OnnxFunction and module.function is torch.abs:
            return self.bent(self.get(args[0]), -1.0)
        if kind is OnnxPow and module.broadcast is None and not self.depends(args[1]):
            power = self.value[args[1]]
            if power.numel() == 1 and power.item() in (2, 3):
                x = self.get(args[0])
                x = self.repeated(x, np.broadcast_shapes(x.shape, tuple(power.shape)))      # it can have more axes
                return self.nonlinear("square" if power.item() == 2 else "cube", x)
        if kind is OnnxRound and module.round_function is torch.floor:
            return self.nonlinear("floor", self.get(args[0]))
        if kind is OnnxFunction and module.function in (torch.sin, torch.cos):
            return self.nonlinear("sin" if module.function is torch.sin else "cos", self.get(args[0]))
        for torch_kind, name in ((nn.ReLU, "relu"), (nn.Sigmoid, "sigmoid"), (nn.Tanh, "tanh")):
            if kind is torch_kind or (name == "tanh" and kind is OnnxFunction and module.function is torch.tanh):
                x = self.get(args[0])
                return self.positive(x) if name == "relu" else self.nonlinear(name, x)
        if kind is nn.SiLU:                                     # load_onnx puts it in the place of x * sigmoid(x)
            x = self.get(args[0])
            return self.product(x, self.nonlinear("sigmoid", x))
        raise Unsupported(f"the module {kind.__name__}")

    def function_call(self, node: fx.Node) -> Any:
        """The value of a call that has no module."""
        target, args, options = node.target, node.args, node.kwargs
        if target in _MOVING_CALLS:
            if target is operator.getitem and isinstance(self.of.get(args[0]), tuple):
                return self.of[args[0]][args[1]]
            return self.move(target if callable(target) else lambda x, *others, **more: getattr(x, target)(
                *others, **more), node)
        name, after = getattr(target, "__name__", target), tuple(getattr(self.value[node], "shape", ()))
        if target in (torch.stack, torch.cat, torch.concat, torch.concatenate):
            axis = options.get("dim", args[1] if len(args) > 1 else 0) % len(after)
            parts = list(self.of[args[0]]) if isinstance(args[0], fx.Node) else [self.get(a) for a in args[0]]
            if target is torch.stack:
                parts = [p.rows(np.arange(p.b.size), (*p.shape[:axis], 1, *p.shape[axis:])) for p in parts]
            return self.concatenation(parts, axis)
        if target is F.linear and not options and not self.depends(args[1]):
            out = self.matrix_product(self.get(args[0]), self.transposed(self.get(args[1])))
            return out if len(args) < 3 or args[2] is None else self.sum(out, self.get(args[2]), 1.0)
        if target in (torch.abs, operator.abs, "abs"):
            return self.bent(self.get(args[0]), -1.0)
        sign = 1.0 if name in ("max", "maximum", "amax") else -1.0
        if target in (torch.max, torch.min, torch.maximum, torch.minimum, "max", "min", "maximum", "minimum") and (
                len(args) == 2 and not options and isinstance(args[1], fx.Node)):
            return self.extreme(list(map(self.get, args)), sign)
        if target in (torch.amax, torch.amin, "amax", "amin", torch.sum, "sum") and "dtype" not in options:
            x = self.get(args[0])
            joined = self.groups(x.shape, options.get("dim", (*args, None)[1]), after)
            return self.total_of(x, joined, after) if name == "sum" else self.largest_of(x, joined, after, sign)
        raise Unsupported(f"the node {node}")

    def number_of(self, value, node: fx.Node) -> Optional[float]:
        """A setting of a layer as torch uses it, in the number type of its result."""
        return None if value is None else float(torch.as_tensor(value, dtype=torch.float64).to(self.value[node].dtype))

    def move(self, module, node: fx.Node) -> Any:
        """A module or a call that only moves entries is applied to their numbers."""
        if any(self.depends(a) for a in node.all_input_nodes if a is not node.args[0]):
            raise Unsupported("positions that depend on the input")
        x = self.get(node.args[0])
        others, options = fx.map_arg((node.args[1:], node.kwargs), self.value.__getitem__)
        # A mean of numbers can be a number too, and an absolute value is one, so other values are moved as well.
        values = torch.randn(x.b.size, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            out, again = (module(entries.reshape(x.shape), *others, **options) for entries in (
                torch.arange(x.b.size, dtype=torch.float64), values))

        def read(index, moved):
            index = index.numpy()
            if (index != np.round(index)).any() or (index.size and (index.min() < 0 or index.max() >= x.b.size)):
                raise Unsupported("a module that calculates")
            index = index.astype(np.int64)
            if not np.array_equal(values.numpy()[index], moved.numpy()):
                raise Unsupported("a module that calculates")
            return x.rows(index, index.shape)
        return tuple(map(read, out, again)) if isinstance(out, (tuple, list)) else read(out, again)

    def concatenation(self, parts: List[_Linear], axis: int) -> _Linear:
        starts = np.cumsum([0] + [p.b.size for p in parts])
        index = np.concatenate([start + np.arange(p.b.size).reshape(p.shape) for start, p in zip(starts, parts)], axis)
        columns = {j: W.shape[1] for p in parts for j, (W, _) in p.parts.items()}
        stacked = {j: tuple(sp.vstack([p.parts[j][side] if j in p.parts else sp.csr_matrix((p.b.size, width))
                                       for p in parts], format="csr") for side in (0, 1)) for j, width in columns.items()}
        whole = _Linear((int(starts[-1]),), stacked, np.concatenate([p.b for p in parts]),
                        np.concatenate([p.b_size for p in parts]), max(p.k for p in parts),
                        np.concatenate([p.names for p in parts]), np.concatenate([p.lost for p in parts]),
                        parts[0].after(*parts[1:]))
        return whole.rows(index, index.shape)

    def depends(self, node: fx.Node) -> bool:
        v = self.of.get(node)
        return any(part.parts for part in (v if isinstance(v, tuple) else (v,)) if part is not None)

    def read(self, node: fx.Node) -> None:
        """Set the value of a node. A constant that cannot be read, such as
        the numbers of a shape, stops the reader only where it is used."""
        inputs = [a for a in node.all_input_nodes]
        try:
            if node.op == "get_attr" or (node.op == "call_module" and not inputs):
                value = self.value[node]
                self.of[node] = _constant(value) if torch.is_tensor(value) and value.is_floating_point() else None
            elif node.target in _SHAPE_CALLS or (
                    node.target is getattr and node.args[1] in ("shape", "ndim", "dtype", "device")):
                self.of[node] = None                                # the value has it
            elif node.op in ("call_module", "call_function", "call_method"):
                v = self.call(node) if node.op == "call_module" else self.function_call(node)
                run = self.value[node]
                for mine, theirs in zip(v, run) if isinstance(v, tuple) else [(v, run)]:
                    if isinstance(mine, _Linear) and torch.is_tensor(theirs) and mine.shape != tuple(theirs.shape):
                        raise Unsupported(f"the shape of {node}")
                if self.curves and isinstance(v, _Linear):
                    v = self.merged(v)
                    v = self.one_number(v) if len(node.users) > 1 else v
                self.of[node] = v
            else:
                raise Unsupported(f"the node {node}")
        except Unsupported:
            if any(self.depends(a) for a in inputs):
                raise
            self.of[node] = None


def _unknown_layer(model: fx.GraphModule, x: fx.Node, nodes: List[fx.Node]) -> Optional[str]:
    """The name of the first layer that is not known here and that the input reaches."""
    reached = {x}
    for node in nodes:
        if node.op != "output" and reached.intersection(node.all_input_nodes):
            if node.op == "call_module" and type(model.get_submodule(node.target)) not in _LAYERS:
                return type(model.get_submodule(node.target)).__name__
            reached.add(node)
    return None


def lower_graph(model: nn.Module, input_shape, reasons: Optional[list] = None, outputs=None) -> Optional[GraphNet]:
    """The network as a `GraphNet`, or None when it has a part that is not
    known here. `reasons` receives the first such part.

    Args:
        model: The module load_onnx returns, in eval mode. Not changed.
        input_shape: The shape of the input tensor, with its batch axis.
        outputs: What the `GraphNet` gives instead of the outputs: a function
            of the reader and of its values of the input and the output.
    """
    def refuse(reason):
        if reasons is not None:
            reasons.append(str(reason))

    if not isinstance(model, fx.GraphModule):
        return refuse("no graph")
    given, model = model, constants_as_layers(model)
    nodes = list(model.graph.nodes)
    inputs = [n for n in nodes if n.op == "placeholder"]
    if len(inputs) != 1:
        return refuse("several inputs")
    unknown = _unknown_layer(model, inputs[0], nodes)
    if unknown is not None:
        return refuse(f"the module {unknown}")
    kinds = {p.dtype for p in model.state_dict().values() if p.is_floating_point()}
    dtype = kinds.pop() if len(kinds) == 1 else torch.float32
    watch, run = MemoryWatch(given), _Values(model)
    try:
        with torch.no_grad():
            watch.run(torch.zeros(tuple(input_shape), dtype=dtype))
            if watch.overwrote is not None:             # `agrees` would not notice a small change
                writer, value = watch.overwrote
                return refuse(f"{writer.name!r} changes the value of {value.name!r} in place")
            run.run(torch.zeros(tuple(input_shape), dtype=dtype))
        ops = _operations(model, run.of, inputs[0], nodes, outputs)
    except Unsupported as reason:
        return refuse(reason)
    except (ArithmeticError, RuntimeError, TypeError, ValueError, IndexError, NotImplementedError) as error:
        return refuse(f"{type(error).__name__}: {error}")
    net = GraphNet(ops).eval()
    if outputs is None and _has_curves(ops):
        try:
            merged = _operations(model, run.of, inputs[0], nodes, curves=True)
        except (Unsupported, ArithmeticError, RuntimeError, TypeError, ValueError, IndexError, NotImplementedError):
            return net                                  # the operations one by one are right too
        if any(op.kind == "piecewise" for op in merged):
            net, plain = GraphNet(merged).eval(), net
            net.plain = (plain,)
    return net


def _operations(model: fx.GraphModule, value: Dict[fx.Node, Any], x: fx.Node, nodes: List[fx.Node],
                outputs=None, curves: bool = False) -> List[Op]:
    reader = _Reader(model, value, x, curves)
    for n in nodes:
        if n.op == "output":
            if not isinstance(n.args[0], fx.Node):
                raise Unsupported("several outputs")
            end = reader.get(n.args[0])
            if not isinstance(end, _Linear):
                raise Unsupported("several outputs")
            if outputs is not None:
                end = outputs(reader, reader.get(x), end)
            if not end.parts:
                raise Unsupported("the output is constant")
            reader.add(Op("affine", end.b.size, tuple(sorted(end.parts)),
                          tuple(Matrix(*end.parts[j]) for j in sorted(end.parts)), torch.as_tensor(np.array(end.b)),
                          torch.as_tensor(np.array(end.b_size)), end.k,
                          lost=torch.as_tensor(np.array(end.lost)), peak=end.peak), end.shape)
        elif n is not x:
            reader.read(n)
    return _without_unused(reader.ops)


def _has_curves(ops: List[Op]) -> bool:
    """Whether a floor is taken, or most ReLUs of an operation differ from another one only in their constant."""
    for op in ops:
        if op.kind == "floor":
            return True
        source = ops[op.of[0]] if op.kind == "relu" else None
        if source is not None and source.kind == "affine" and all(type(m) is Matrix for m in source.maps):
            rng = np.random.default_rng(0)
            key = sum(m.forward(torch.as_tensor(rng.random((1, m.columns)))) for m in source.maps)[0]
            if 2 * len(torch.unique(key)) <= len(key):
                return True
    return False


def _without_unused(ops: List[Op]) -> List[Op]:
    """The operations that the last one needs, and the input."""
    needed = {0, len(ops) - 1}
    for j in range(len(ops) - 1, 0, -1):
        if j in needed:
            needed.update(ops[j].of)
    number = {j: i for i, j in enumerate(sorted(needed))}
    kept = [ops[j] for j in sorted(needed)]
    for op in kept:
        op.of = tuple(number[j] for j in op.of)
    return kept


def agrees(net: GraphNet, model: nn.Module, input_shape, lb, ub, points: int = 8, tolerance: float = 1e-4) -> bool:
    """Whether the operations give the outputs of the loaded model at random
    points of a box. This checks how the graph was read, up to the float32
    rounding of the model. Merged operations are compared with the operations
    one by one, which show the size of that rounding."""
    rng = np.random.default_rng(0)
    lb, ub = (np.asarray(end, dtype=np.float64).reshape(-1) for end in (lb, ub))
    kinds = {p.dtype for p in model.state_dict().values() if p.is_floating_point()}
    dtype = kinds.pop() if len(kinds) == 1 else torch.float32
    x = np.vstack([(lb + ub) / 2, lb + (ub - lb) * rng.random((points - 1, lb.size))]).astype(np.float32)
    with torch.no_grad():
        mine = net(torch.as_tensor(x))
        for plain in net.plain:
            other, sizes = plain(torch.as_tensor(x)), net_sizes(plain, torch.as_tensor(x).double())
            if not bool(((mine - other).abs() <= 1e-9 * (1.0 + sizes)).all()):
                return False
            net, mine = plain, other
        sizes = net_sizes(net, torch.as_tensor(x).double())
        for row, y, size in zip(x, mine, sizes):
            theirs = model(torch.as_tensor(row).reshape(tuple(input_shape)).to(dtype)).reshape(-1).double()
            if theirs.shape != y.shape or not bool(((theirs - y).abs() <= tolerance * (1.0 + size)).all()):
                return False
    return True


def net_sizes(net: GraphNet, x: torch.Tensor) -> torch.Tensor:
    """The largest absolute value that goes into each output at x (B, n)."""
    values, end = net.values(x), net.ops[-1]
    return end.b_size + sum(linear.size(values[j].abs()) for linear, j in zip(end.maps, end.of))
