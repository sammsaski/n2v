"""
Linear maps of a layer, stored by their structure instead of as a matrix.

A linear map y = W x of a layer has far fewer numbers than the matrix W of all
its entries: a function of each entry has one slope per entry, a reshaping
copies entries, and a layer that acts on the last axis of a tensor repeats one
small matrix. The classes here store just that:

    DiagonalMap     y_i = d_i x_i
    SelectMap       y[at_i] = x[rows_i], the other entries of y are 0
    GroupedMap      y[rows_bs] = M_b x[columns_bs], for groups b, s
    ConvMap         a convolution of images, or its transpose

Each gives the matrix itself (dense), which a Star multiplies its generators
with, and what a pass from the outputs of a network to its inputs needs: the
product G W for rows G (back), the product |W| v (absolute), and for the
rounding of both the largest number of terms of a sum (back_terms,
forward_terms). A computed entry of back(G) is off by at most

    gamma_k (|G| |W|)  +  k eta        with k = back_terms,

for every order of the summation, and an entry of absolute(v) likewise with
forward_terms (n2v.utils.ns_certificate, section "Rounding"). A map whose
back_terms is 0 only copies numbers and changes signs, which is exact.
"""

import copy
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _is_natural(index: np.ndarray, size: int) -> bool:
    """Whether the index array lists 0 .. size - 1 in order."""
    return index.size == size and bool(np.array_equal(index.reshape(-1), np.arange(size)))


class _Scatter:
    """The sum of the columns of an array into the entries `at` of a result
    with `size` columns. An entry may be named several times."""

    def __init__(self, at: np.ndarray, size: int):
        self.at, self.size = at.reshape(-1), size
        self.copies = int(np.bincount(self.at, minlength=1).max()) if self.at.size else 0
        if self.copies > 1:
            self.order = np.argsort(self.at, kind='stable')
            self.found, self.starts = np.unique(self.at[self.order], return_index=True)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros((values.shape[0], self.size))
        if self.copies > 1:
            out[:, self.found] = np.add.reduceat(values[:, self.order], self.starts, axis=1)
        else:
            out[:, self.at] = values
        return out


class DiagonalMap:
    """y_i = d_i x_i."""

    def __init__(self, d: np.ndarray):
        self.d = np.array(d, dtype=np.float64).reshape(-1)
        self.shape = (self.d.size, self.d.size)
        exact = bool(np.all((self.d == 0.0) | (np.abs(self.d) == 1.0)))
        self._one = bool(np.all(self.d == 1.0))
        self.back_terms = self.forward_terms = 0 if exact else 1

    def dense(self) -> np.ndarray:
        return np.diag(self.d)

    def back(self, G: np.ndarray) -> np.ndarray:
        return G if self._one else G * self.d

    def absolute(self, v: np.ndarray) -> np.ndarray:
        return np.abs(self.d) * v


class SelectMap:
    """y[at_i] = x[rows_i]; y has `size` entries, and those that `at` does not
    name are 0. Without `at`, y = x[rows]."""

    def __init__(self, rows: np.ndarray, columns: int, at: Optional[np.ndarray] = None,
                 size: Optional[int] = None):
        self.rows = np.array(rows, dtype=np.intp).reshape(-1)
        self.at = np.arange(self.rows.size) if at is None else np.array(at, dtype=np.intp).reshape(-1)
        self.shape = (self.rows.size if size is None else int(size), int(columns))
        if self.at.size != self.rows.size or np.unique(self.at).size != self.at.size:
            raise ValueError("a selection needs one place of its own for every entry it copies")
        self._scatter = _Scatter(self.rows, self.shape[1])
        self._all = _is_natural(self.at, self.shape[0])
        # An entry that is copied several times adds up as many terms.
        self.back_terms = 0 if self._scatter.copies <= 1 else self._scatter.copies
        self.forward_terms = 0

    def dense(self) -> np.ndarray:
        W = np.zeros(self.shape)
        W[self.at, self.rows] = 1.0
        return W

    def back(self, G: np.ndarray) -> np.ndarray:
        return self._scatter(G if self._all else G[:, self.at])

    def absolute(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros(self.shape[0])
        out[self.at] = v[self.rows]
        return out


class GroupedMap:
    """y[rows[b, s]] = M[b] x[columns[b, s]] for every b and s.

    Args:
        matrices: M, of shape (B, p, q).
        rows: The entries of y of every group, of shape (B, S, p). No entry
            may be in two groups. None for the order b, s, i.
        columns: The entries of x of every group, of shape (B, S, q). An entry
            may be in several groups, but once in each. None for the order b, s, k.
        copies: S, where neither rows nor columns is given.
        shape: The numbers of entries of y and of x, where the groups do not
            hold all of them.
    """

    def __init__(self, matrices: np.ndarray, rows: Optional[np.ndarray] = None,
                 columns: Optional[np.ndarray] = None, copies: int = 1,
                 shape: Optional[Tuple[int, int]] = None):
        self.M = np.asarray(matrices, dtype=np.float64)
        B, p, q = self.M.shape
        given = rows if rows is not None else columns
        S = copies if given is None else given.shape[1]
        self._size = (B, S, p, q)
        self.rows = np.arange(B * S * p).reshape(B, S, p) if rows is None else np.asarray(rows, dtype=np.intp)
        self.columns = (np.arange(B * S * q).reshape(B, S, q) if columns is None
                        else np.asarray(columns, dtype=np.intp))
        if self.rows.shape != (B, S, p) or self.columns.shape != (B, S, q):
            raise ValueError(f"groups of the shapes {self.rows.shape} and {self.columns.shape} for "
                             f"{B} matrices of the shape {(p, q)}")
        self.shape = (self.rows.size, self.columns.size) if shape is None else tuple(shape)
        if np.unique(self.rows).size != self.rows.size:
            raise ValueError("an entry of the result is in two groups")
        if q > 1 and np.any(np.diff(np.sort(self.columns, axis=2), axis=2) == 0):
            raise ValueError("a group reads one entry twice")
        self._rows_natural = _is_natural(self.rows, self.shape[0])
        self._scatter = None if _is_natural(self.columns, self.shape[1]) else _Scatter(self.columns, self.shape[1])
        # One rounding more for a matrix whose entries are themselves the
        # float64 numbers nearest to the exact ones, such as 1 / n of a mean.
        self.back_terms = p + 1 + (0 if self._scatter is None else self._scatter.copies - 1)
        self.forward_terms = q + 1

    def dense(self) -> np.ndarray:
        W = np.zeros(self.shape)
        W[self.rows[:, :, :, None], self.columns[:, :, None, :]] = self.M[:, None]
        return W

    def back(self, G: np.ndarray) -> np.ndarray:
        B, S, p, q = self._size
        R = G.shape[0]
        given = G if self._rows_natural else G[:, self.rows.reshape(-1)]
        if B == 1:
            out = (given.reshape(R * S, p) @ self.M[0]).reshape(R, -1)
        else:
            by_matrix = given.reshape(R, B, S * p).swapaxes(0, 1).reshape(B, R * S, p)
            out = np.matmul(by_matrix, self.M).reshape(B, R, S * q).swapaxes(0, 1).reshape(R, -1)
        return out if self._scatter is None else self._scatter(out)

    def absolute(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros(self.shape[0])
        out[self.rows] = np.matmul(v[self.columns], np.abs(self.M).swapaxes(-1, -2))
        return out


class ConvMap:
    """The convolution of `images` images of the shape (C, H, W) with zeros
    around them, without a bias. Entries are in the order image, channel, row,
    column.

    The transpose of a convolution is the transposed convolution with the same
    weight, so one pass back costs about as much as one through the layer. Both
    run in float64, where torch multiplies matrices and adds up: every entry is
    a sum of products of a weight and an entry, as the rounding of this module needs.

    Args:
        weight: (channels out, C / groups, kernel height, kernel width).
        image: (C, H, W).
        stride, padding, dilation: Pairs (height, width).
        windows: The numbers of rows and columns of windows, from the first
            one, where they are not all that fit. The output padding of a
            transposed convolution can leave room for more.
    """

    def __init__(self, weight: np.ndarray, image: Tuple[int, int, int], stride: Tuple[int, int],
                 padding: Tuple[int, int], dilation: Tuple[int, int], groups: int = 1, images: int = 1,
                 windows: Optional[Tuple[int, int]] = None):
        weight = np.array(weight, dtype=np.float64)
        out, per_group, *kernel = weight.shape
        self.image = tuple(int(n) for n in image)
        if per_group * groups != self.image[0] or out % groups:
            raise ValueError(f"a weight of the shape {weight.shape} in {groups} groups on {self.image[0]} channels")
        room = [n + 2 * p - d * (k - 1) - 1
                for n, p, d, k in zip(self.image[1:], padding, dilation, kernel, strict=True)]
        if min(room) < 0:
            raise ValueError(f"a kernel of the size {tuple(kernel)} does not fit an image of the shape {self.image}")
        fit = [r // s + 1 for r, s in zip(room, stride, strict=True)]
        windows = fit if windows is None else [int(n) for n in windows]
        if any(not 1 <= n <= most for n, most in zip(windows, fit, strict=True)):
            raise ValueError(f"{tuple(windows)} windows on an image that has room for {tuple(fit)}")
        self.made = (out, *windows)
        self.images = images
        self.shape = (images * int(np.prod(self.made)), images * int(np.prod(self.image)))
        self._weight = torch.from_numpy(weight)
        self._how = dict(stride=tuple(stride), padding=tuple(padding), dilation=tuple(dilation), groups=groups)
        # The rows and columns after the last window.
        self._unread = tuple(r - s * (n - 1) for r, s, n in zip(room, stride, windows, strict=True))
        area = int(np.prod(kernel))
        # One rounding more for a weight that is itself the float64 number
        # nearest to the exact one, such as 1 / n of a mean.
        self.back_terms, self.forward_terms = out // groups * area + 1, per_group * area + 1
        self._turned = False

    def transposed(self) -> 'ConvMap':
        """The transpose: a transposed convolution, from images of the shape `made` to those of the shape `image`."""
        other = copy.copy(self)
        other.shape = self.shape[::-1]
        other.back_terms, other.forward_terms = self.forward_terms, self.back_terms
        other._turned = not self._turned
        return other

    def _through(self, X: np.ndarray, weight: torch.Tensor) -> np.ndarray:
        """The convolution of every row of X."""
        x = torch.from_numpy(np.require(X, requirements=['C', 'W'])).reshape(-1, *self.image)
        made = F.conv2d(x, weight, **self._how)[:, :, :self.made[1], :self.made[2]]
        return made.numpy().reshape(X.shape[0], -1)

    def _from(self, G: np.ndarray, weight: torch.Tensor) -> np.ndarray:
        """The transposed convolution of every row of G."""
        g = torch.from_numpy(np.require(G, requirements=['C', 'W'])).reshape(-1, *self.made)
        return F.conv_transpose2d(g, weight, output_padding=self._unread, **self._how).numpy().reshape(G.shape[0], -1)

    def dense(self) -> np.ndarray:
        unit = np.eye(self.shape[1])
        return (self._from if self._turned else self._through)(unit, self._weight).T

    def back(self, G: np.ndarray) -> np.ndarray:
        return (self._through if self._turned else self._from)(G, self._weight)

    def absolute(self, v: np.ndarray) -> np.ndarray:
        return (self._from if self._turned else self._through)(v[None], self._weight.abs())[0]


def identity(n: int) -> DiagonalMap:
    """y = x."""
    return DiagonalMap(np.ones(n))
