"""
Bounds of a `GraphNet` over many boxes at once.

One forward pass gives each value v of the network a form over the box,

    v = c + A e + d,   e in [-1, 1]^k,   |d| <= r,

with one column of A for each of the k inputs that change, and an interval,
which is better where a value cannot be negative. It costs about k + 5
evaluations of the network, whatever the widths are. A nonlinear operation
takes the interval [l, u] of its argument and is replaced there by a line with
a constant below and one above. A product x y of two values with centres p, q
and radii s, t is within s t of q x + p y - p q (McCormick, the mean of the
two planes).

A backward pass (CROWN) then bounds rows of the output, and on request the
arguments of ReLUs that the forms leave undecided. It is tighter, since
errors with opposite signs cancel in the coefficients. It also bounds the
products together. With the forms of both factors around their centres, what
the planes leave of a row is e' Q e with one matrix Q for all products, plus
the terms with d. For a sum such as x' P x with P positive definite this is
at least 0, while the products one by one lose the sum of all s t.

Rounding. Everything is float64. A computed number differs from the exact one
by at most K times the sum of the magnitudes that went into it, where K is
gamma_k for more operations than the whole pass has (`GraphNet.terms`), times
a safety factor. The forms put this error into r. The backward pass takes the
coefficients it has computed as given, so an error in them counts once, times
the size of the value they stand for. The lines of an operation are moved
outward by more than their own rounding. Sigmoid, tanh, sine and cosine are
taken to be right to 2^-45. A product that is too small for float64 becomes 0,
and so does its magnitude. So each value and each coefficient has an error of
_LOST besides.

An operation with `Op.run` also has an error of its own. Its value is f(x) + e
with |e| at most `run` times its size: the sum of the magnitudes for an affine
operation, the largest value for the others. The bounds hold for all such e,
so for the exact network and for a run of it with fewer bits. That holds while
the numbers of the run stay within those of 32 bits: a box on which one of
them can be larger is not valid, and what the products lose below the normal
numbers is part of e (`Op.peak`, `Op.lost`).
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from n2v._budget import check_time
from n2v.refine.crown_bounds import _relu_relax
from n2v.refine.graph import GraphNet
from n2v.utils.ns_certificate import _SAFETY, _gamma

_U = 2.0 ** -53
_ELEMENTARY = 2.0 ** -44            # the error of sigmoid, tanh, sine and cosine, with a reserve
_WAVE = 6.0, 1e5                    # sines on wider intervals, or further out, are only known to be in [-1, 1]
_TINY = 1e-30                       # more than the 32-bit products of one step lose together when they underflow
_MOST_IN_A_RUN = 2.0 ** 126         # numbers of a run in 32 bits stay below this, with room for their rounding
_LOST = 1e-290                      # more than all products of a pass lose that are too small for float64
_ROWS = 64                          # backward passes for one operation on one box
_JOINT = 12                         # changing inputs up to which the products are bounded jointly


def changing_inputs(lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """For each box k different inputs, (B, k), that hold all inputs with
    ub > lb. k is the most such inputs of a box."""
    change = ub > lb
    return np.argsort(~change, axis=1, kind="stable")[:, :change.sum(1).max(initial=0)]


def _middle(lo: torch.Tensor, hi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """A centre and a radius that cover [lo, hi]."""
    m = lo + (hi - lo) / 2
    return m, torch.maximum(hi - m, m - lo) * (1 + 4 * _U)


def _wave(kind: str, l: torch.Tensor, u: torch.Tensor, line: bool):
    """(slope, low, high) as in `_lines` for a sine or cosine, with slope 0 unless `line`.

    With t = arccos(slope), sin x - slope x turns down at t + 2 pi k and up at -t + 2 pi k, and a cosine a quarter
    of a period earlier. An interval shorter than 2 pi holds at most one point of each kind, the one closest to its
    middle. A point next to a turn is as good as the turn itself, up to the square of the distance. So the values at
    the ends and at the closest turns, moved into the interval, give the bounds."""
    f, shift = (torch.sin, 0.0) if kind == "sin" else (torch.cos, -math.pi / 2)
    known = (u - l <= _WAVE[0]) & (torch.maximum(l.abs(), u.abs()) <= _WAVE[1])
    l, u = torch.where(known, l, 0.0), torch.where(known, u, 0.0)
    middle = l + (u - l) / 2
    # The slope between the ends, without the difference of two close values.
    slope = torch.cos(middle - shift) * torch.sinc((u - l) / (2 * math.pi)) if line else torch.zeros_like(l)
    slope = torch.where(known, slope.clamp(-1.0, 1.0), 0.0)
    t = torch.arccos(slope)
    points = [l, u]
    for turn in (t + shift, shift - t):
        turn = turn + 2 * math.pi * torch.round((middle - turn) / (2 * math.pi))
        points.append(torch.minimum(torch.maximum(turn, l), u))
    x = torch.stack(points)
    values, pad = f(x) - slope * x, _ELEMENTARY * (1 + slope.abs() * torch.maximum(l.abs(), u.abs()))
    return slope, torch.where(known, values.amin(0), -1.0) - pad, torch.where(known, values.amax(0), 1.0) + pad


def _lines(kind: str, l: torch.Tensor, u: torch.Tensor):
    """(slope, low, high) with slope x + low <= f(x) <= slope x + high on
    [l, u], rounding included. A reciprocal needs l > 0."""
    if kind == "relu":
        _, slope, high = _relu_relax(l, u)
        return slope, torch.zeros_like(high), high
    if kind == "square":                    # x^2 - s x is least at s / 2 and greatest at an end
        slope = l + u
        ends = torch.maximum(l * (l - slope), u * (u - slope))
        size = (l.abs() + u.abs()) ** 2
        return slope, -slope ** 2 / 4 - 8 * _U * size, ends + 16 * _U * size
    if kind == "cube":                      # x^3 - s x is least at t and greatest at -t, t = sqrt(s / 3), or at an end
        slope = l * l + l * u + u * u
        t = torch.sqrt(slope / 3)
        ends, turn = torch.stack([l * (l * l - slope), u * (u * u - slope)]), 2 * t ** 3
        pad = 32 * _U * (l.abs() + u.abs()) ** 3
        return (slope, torch.where(u > 0, torch.minimum(ends.amin(0), -turn), ends.amin(0)) - pad,
                torch.where(l < 0, torch.maximum(ends.amax(0), turn), ends.amax(0)) + pad)
    if kind == "reciprocal":                # 1/x + s x is least at 1/sqrt(s), with the value 2 sqrt(s)
        steep = 1 / (l * u)
        size = 1 / l + 1 / u + steep * u
        ends = torch.maximum(1 / l + steep * l, 1 / u + steep * u)
        return -steep, 2 * torch.sqrt(steep) - 16 * _U * size, ends + 16 * _U * size
    if kind in ("sin", "cos"):
        return _wave(kind, l, u, True)
    if kind == "floor":                     # exact, but no line follows a jump
        return torch.zeros_like(l), torch.floor(l), torch.floor(u)
    # The slope of a sigmoid or tanh is least at an end, and f(x) - s x with
    # s below it does not decrease.
    low, high = {"sigmoid": torch.sigmoid, "tanh": torch.tanh}[kind](torch.stack([l, u]))
    slopes = [y * (1 - y) if kind == "sigmoid" else (1 - y) * (1 + y) for y in (low, high)]
    slope = (torch.minimum(*slopes) * (1 - 1e-9) - 1e-13).clamp_min(0.0)
    pad = _ELEMENTARY * (1 + slope * torch.maximum(l.abs(), u.abs()))
    return slope, low - slope * l - pad, high - slope * u + pad


def _range(kind: str, l: torch.Tensor, u: torch.Tensor):
    """The ends of f over [l, u], outward."""
    if kind == "relu":
        return l.clamp_min(0.0), u.clamp_min(0.0)
    if kind == "square":
        far = torch.maximum(l.abs(), u.abs())
        near = torch.where((l <= 0) & (u >= 0), 0.0, torch.minimum(l.abs(), u.abs()))
        return near ** 2 * (1 - 4 * _U), far ** 2 * (1 + 4 * _U)
    if kind == "cube":
        low, high = l ** 3, u ** 3
        return low - 4 * _U * low.abs(), high + 4 * _U * high.abs()
    if kind == "reciprocal":
        return 1 / u * (1 - 4 * _U), 1 / l * (1 + 4 * _U)
    if kind in ("sin", "cos"):
        return _wave(kind, l, u, False)[1:]
    if kind == "floor":
        return torch.floor(l), torch.floor(u)
    low, high = {"sigmoid": torch.sigmoid, "tanh": torch.tanh}[kind](torch.stack([l, u]))
    return low - _ELEMENTARY, high + _ELEMENTARY


def _least_eigenvalue(S: torch.Tensor) -> torch.Tensor:
    """A lower bound of the least eigenvalue of symmetric matrices S (N, k, k), with a reserve for the rounding. The
    usual routine needs half a megabyte for each matrix on a graphics card, so there the matrix is squared."""
    least = torch.linalg.eigvalsh(S)[..., 0] if S.device.type == "cpu" else _by_squares(S)
    return least - 1e-9 * S.abs().sum((-1, -2))


def _by_squares(S: torch.Tensor) -> torch.Tensor:
    """As above. With the largest row sum s of |S|, X = I - S / s has the eigenvalues 1 - v / s >= 0. The largest
    of them is at most |X^m| ^ (1 / m) in the Frobenius norm, and for m = 2^12 at least that over k^(1 / 8192)."""
    s = S.abs().sum(-1).amax(-1)
    X, power = torch.eye(S.shape[-1], dtype=S.dtype, device=S.device) - S / s[:, None, None], torch.zeros_like(s)
    for _ in range(12):                     # X^(2^i) is exp(power) times the matrix X here
        norm = X.norm(dim=(1, 2)).clamp_min(1e-300)     # X is 0 for a multiple of the identity
        X, power = X / norm[:, None, None], 2 * (power + norm.log())
        X = X @ X
    return -torch.expm1((power + X.norm(dim=(1, 2)).log()) / 2 ** 12) * s


def _least_quadratic(Q: torch.Tensor) -> torch.Tensor:
    """A lower bound of e' Q e over e in [-1, 1]^k, for Q (..., k, k).

    If Q - diag(d) is positive semidefinite, then e' Q e >= sum d_i e_i^2,
    which is at least the sum of the negative d_i. Two choices of d: from the
    rows (Gershgorin), and the least eigenvalue for all i whose row is not 0,
    with a reserve for the error of its computation.
    """
    S = (Q + Q.transpose(-1, -2)) / 2
    diagonal = S.diagonal(dim1=-2, dim2=-1)
    least = (diagonal - (S.abs().sum(-1) - diagonal.abs())).clamp_max(0.0).sum(-1)
    # An eigenvalue helps only if some diagonal entry is positive.
    some = (least < 0) & (diagonal > 0).any(-1) & torch.isfinite(least)
    if some.any():
        # Without a finite bound the rows decide.
        eigen = torch.nan_to_num(_least_eigenvalue(S[some]), nan=-np.inf, posinf=-np.inf)
        rows = (S[some] != 0).any(-1).sum(-1)
        least[some] = torch.maximum(least[some], rows * eigen.clamp_max(0.0))
    return least


class GraphBatch:
    """The bounds of all operations of a network over B boxes.

    Args:
        net: The network.
        lb: The lower ends of the boxes, (B, n).
        ub: The upper ends of the boxes, (B, n).
        vary: For each box the numbers of k different inputs, (B, k), that
            get a column in the forms. By default as few as cover all that
            change in it. The width of any other input is an error like d.
        tighten: Bound the arguments of undecided ReLUs, and of the other
            nonlinear operations, by backward passes too.

    Attributes:
        lo, hi: For each operation the bounds of its values, (B, width).
        valid: False for a box on which an operation has no finite bounds.
    """

    def __init__(self, net: GraphNet, lb, ub, vary: Optional[np.ndarray] = None, tighten: bool = False):
        self.net = net
        on = dict(device=net.device)
        if vary is None:
            vary = changing_inputs(*(np.asarray(end, dtype=np.float64) for end in (lb, ub)))
        self.vary = torch.as_tensor(vary, **on)
        lb, ub = (torch.as_tensor(end, dtype=torch.float64, **on) for end in (lb, ub))
        self.boxes, n = lb.shape
        self.k = k = self.vary.shape[1]
        self.K = 2 * _SAFETY * _gamma(net.terms + 4 * k + 2 * k ** 2 + 16)
        self.valid = torch.ones(self.boxes, dtype=torch.bool, **on)
        self.c: List[torch.Tensor] = []
        self.A: List[torch.Tensor] = []
        self.r: List[torch.Tensor] = []
        self.lo: List[torch.Tensor] = []
        self.hi: List[torch.Tensor] = []
        self.half: List[torch.Tensor] = []          # at least |v - c|
        self.size: List[torch.Tensor] = []          # at least |v|, and at least the sum of the parts of the form
        self.cost: Dict[int, torch.Tensor] = {}     # for affine operations: M |x| + |b|
        self.run: Dict[int, torch.Tensor] = {}      # for operations with an error of their own: at least that error
        self.lines: Dict[int, tuple] = {}           # for the others: what the backward pass needs
        self.joint: Dict[int, tuple] = {}           # for products: which are bounded jointly, and what that leaves
        centre, self.radius = _middle(lb, ub)
        A = torch.zeros((self.boxes, k, n), dtype=torch.float64, **on)
        A.scatter_(2, self.vary[..., None], self.radius.gather(1, self.vary)[..., None])
        self._store(centre, A, self.radius.scatter(1, self.vary, 0.0), lb, ub)
        for j, op in enumerate(net.ops[1:], start=1):
            check_time()
            if op.kind == "affine":
                self._affine(j, op)
                continue
            if tighten:
                for source in op.of:
                    self._tighten(source, op.kind)
            (self._product if op.kind == "product" else self._unary)(j, op)

    # ---- forward ----

    def _store(self, c, A, r, lo=None, hi=None, cost=None) -> None:
        j = len(self.c)
        if self.net.ops[j].run is not None:
            cost = torch.maximum(lo.abs(), hi.abs()) if cost is None else cost
            lost = 0.0 if self.net.ops[j].lost is None else self.net.ops[j].lost
            self.run[j] = error = self.net.ops[j].run * cost + _TINY + lost
            self.valid &= cost.amax(1) < _MOST_IN_A_RUN         # False also where it is no number
            r = (r + error) * (1 + 4 * _U)
            lo, hi = (lo - error) - 4 * _U * (lo.abs() + error), (hi + error) + 4 * _U * (hi.abs() + error)
        if self.net.ops[j].kind not in ("input", "relu", "floor"):
            r = r + _LOST
            lo, hi = lo - _LOST, hi + _LOST
        elif j:
            r = r + _LOST
        reach = A.abs().sum(1)
        size = (c.abs() + reach + r) * (1 + self.K)
        half = reach + r + self.K * size
        low, high = c - half, c + half
        self.c.append(c)
        self.A.append(A)
        self.r.append(r)
        self.half.append(half)
        self.lo.append(low if lo is None else torch.maximum(low, lo))
        self.hi.append(high if hi is None else torch.minimum(high, hi))
        self.size.append(size)

    def _affine(self, j, op) -> None:
        """The form of W x + b, cut with the interval of W x + b for x in its interval."""
        B, k = self.boxes, self.k
        both = self.lo[0].new_zeros((B * (k + 2), op.width))
        sizes = self.lo[0].new_zeros((3 * B, op.width))
        for linear, s in zip(op.maps, op.of):
            middle, radius = _middle(self.lo[s], self.hi[s])
            both = both + linear.forward(torch.cat([self.c[s][:, None], middle[:, None], self.A[s]], 1).reshape(B * (k + 2), -1))
            sizes = sizes + linear.size(torch.cat([self.r[s], self.size[s], radius]))
        both = both.reshape(B, k + 2, op.width)
        r, size, radius = sizes.reshape(3, B, op.width)
        self.cost[j] = (size + op.b_size) * (1 + self.K) + _LOST
        if op.run is not None and op.of:        # the numbers of the steps that the reader has multiplied out
            most = torch.stack([self.size[s].amax(1) for s in op.of]).amax(0)
            self.valid &= op.peak[0] * most + op.peak[1] < _MOST_IN_A_RUN
        # The middle and the radius are at most twice the size.
        middle, radius = both[:, 1] + op.b, radius + 4 * self.K * self.cost[j]
        r = r * (1 + self.K) + self.K * self.cost[j]
        self._store(both[:, 0] + op.b, both[:, 2:].contiguous(), r, middle - radius, middle + radius, self.cost[j])

    def _unary(self, j, op) -> None:
        s, = op.of
        l, u = self.lo[s], self.hi[s]
        if op.kind == "reciprocal":
            bad = (l < 1e-100) | (u > 1e100)
            self.valid &= ~bad.any(1)
            l, u = torch.where(bad, 1.0, l), torch.where(bad, 1.0, u)
        if op.kind == "piecewise":
            outside = ~op.table.inside(l, u)
            self.valid &= ~outside.any(1)
            l, u = torch.where(outside, 0.0, l), torch.where(outside, 0.0, u)
        slope, low, high = op.table.lines(l, u) if op.kind == "piecewise" else _lines(op.kind, l, u)
        first = _relu_relax(l, u)[0] if op.kind == "relu" else slope
        size = torch.maximum(first.abs(), slope.abs()) * self.size[s] + low.abs() + high.abs() + _LOST
        self.lines[j] = first, slope, low, high, size
        self._store(slope * self.c[s] + (low + high) / 2, slope[:, None] * self.A[s],
                    slope.abs() * self.r[s] + (high - low) / 2 + self.K * size,
                    *(op.table.range(l, u) if op.kind == "piecewise" else _range(op.kind, l, u)))

    def _product(self, j, op) -> None:
        a, b = op.of
        (p, s), (q, t) = _middle(self.lo[a], self.hi[a]), _middle(self.lo[b], self.hi[b])
        # Around the centres of the forms, unless an interval is clearly better.
        joint = self.half[a] * self.half[b] <= 1.5 * s * t
        p, s = torch.where(joint, self.c[a], p), torch.where(joint, self.half[a], s)
        q, t = torch.where(joint, self.c[b], q), torch.where(joint, self.half[b], t)
        size = q.abs() * self.size[a] + p.abs() * self.size[b] + (p * q).abs() + s * t + _LOST
        self.lines[j] = q, p, -p * q, s * t, size
        # What is left of s t without the product of the linear parts, where that one is bounded jointly.
        rest = s * t - self.A[a].abs().sum(1) * self.A[b].abs().sum(1)
        self.joint[j] = joint, rest.clamp_min(0.0) + self.K * s * t
        ends = torch.stack([x * y for x in (self.lo[a], self.hi[a]) for y in (self.lo[b], self.hi[b])])
        pad = 4 * _U * ends.abs().amax(0)
        self._store(q * self.c[a] + p * self.c[b] - p * q, q[:, None] * self.A[a] + p[:, None] * self.A[b],
                    q.abs() * self.r[a] + p.abs() * self.r[b] + s * t + self.K * size,
                    ends.amin(0) - pad, ends.amax(0) + pad)

    # ---- backward ----

    def _tighten(self, source: int, kind: str, block: int = 4096) -> None:
        """Bound the arguments of a nonlinear operation by backward passes, on
        each box for the _ROWS entries whose lines are furthest apart."""
        if self.net.ops[source].kind == "input":
            return
        lo, hi = self.lo[source], self.hi[source]
        is_open = (lo < 0) & (hi > 0) if kind == "relu" else hi > lo
        if lo.shape[1] > _ROWS:
            apart = torch.where(is_open, torch.minimum(-lo, hi) if kind == "relu" else hi - lo, 0.0)
            is_open &= apart >= torch.topk(apart, _ROWS, dim=1).values[:, -1:]
        lo, hi = lo.clone(), hi.clone()
        for rows in torch.nonzero(is_open).split(block):
            if not len(rows):
                break
            box, entry = rows.unbind(1)
            C, number = lo.new_zeros((len(rows), 2, lo.shape[1])), torch.arange(len(rows), device=lo.device)
            C[number, 0, entry] = 1.0
            C[number, 1, entry] = -1.0
            low = self.backward(source, C, box)[0]
            lo[box, entry] = torch.maximum(lo[box, entry], low[:, 0])
            hi[box, entry] = torch.minimum(hi[box, entry], -low[:, 1])
        self.lo[source], self.hi[source] = lo, hi

    def backward(self, last: int, rows: torch.Tensor, box: Optional[torch.Tensor] = None, losses: Optional[dict] = None,
                 above: Optional[dict] = None):
        """Lower bounds of rows of operation `last`.

        Args:
            last: The number of the operation.
            rows: The coefficients, (N, R, width).
            box: For each of the N the number of its box. None for all boxes in order.
            losses: Receives for each nonlinear operation how far each row
                can lie above the line in use, entry by entry, (N, R, width).
            above: Receives for each ReLU operation the positive coefficients
                (N, R, width). A row is at least its bound plus such a
                coefficient times what one ReLU lies above its lower line.

        Returns:
            The bounds (N, R), and the coefficients of the inputs (N, R, n) in
            the linear function that is below the rows.
        """
        def of(x):
            return (x if box is None else x[box]).unsqueeze(1)

        L: Dict[int, torch.Tensor] = {last: rows}
        shape, total, cost = rows.shape[:2], 0.0, 0.0
        k = self.k
        Q, single, rests, products = 0.0, 0.0, 0.0, False

        def add(j, part):
            nonlocal cost
            if j in L:
                part = L[j] + part
                cost = cost + (part.abs() * of(self.size[j])).sum(-1)
            L[j] = part

        for j in range(last, 0, -1):
            if j not in L:
                continue
            check_time()
            op, C = self.net.ops[j], L.pop(j)
            size = C.abs() + _LOST
            if j in self.run:
                total = total - (size * of(self.run[j])).sum(-1)
            if op.kind == "affine":
                total = total + C @ op.b
                cost = cost + (size * of(self.cost[j])).sum(-1)
                for linear, s in zip(op.maps, op.of):
                    add(s, linear.adjoint(C.reshape(-1, op.width)).reshape(*shape, -1))
                continue
            first, slope, low, high, sizes = map(of, self.lines[j])
            cost = cost + (size * sizes).sum(-1)
            if op.kind == "product":                    # low and high are here the constant and the radius
                loss = size * high
                total = total + (C * low).sum(-1)
                single = single + loss.sum(-1)
                if k <= _JOINT:
                    joint, rest = map(of, self.joint[j])
                    a, b = ((x if box is None else x[box]) for x in (self.A[op.of[0]], self.A[op.of[1]]))
                    Q = Q + torch.einsum("nrkw,nlw->nrkl", (C * joint)[:, :, None] * a[:, None], b)
                    rests = rests + torch.where(joint, size * rest, loss).sum(-1)
                products = True
                if losses is not None:
                    losses[j] = loss
                add(op.of[0], C * first)
                add(op.of[1], C * slope)
                continue
            positive = C > 0
            if losses is not None:
                gap = high - low
                if op.kind == "relu":                   # the largest distance of the lower line, where it is used
                    l, u = of(self.lo[op.of[0]]), of(self.hi[op.of[0]])
                    gap = torch.where(positive, torch.minimum(-l, u).clamp_min(0.0), high)
                losses[j] = size * gap
            if above is not None and op.kind == "relu":
                above[j] = C.clamp_min(0.0)
            total = total + (C * torch.where(positive, low, high)).sum(-1)
            add(op.of[0], C * torch.where(positive, first, slope))
        if products:
            lost = single
            if k <= _JOINT:
                lost = torch.minimum(single, rests - _least_quadratic(Q))
            total = total - lost
        C = L.pop(0, None)
        if C is None:
            C = rows.new_zeros((*shape, self.net.inputs))
        cost = cost + ((C.abs() + _LOST) * of(self.size[0])).sum(-1)
        total = total + (C * of(self.c[0]) - C.abs() * of(self.radius)).sum(-1)
        return total - 1.01 * self.K * cost - _LOST, C

    def outputs(self, rows: torch.Tensor, g: torch.Tensor, losses: Optional[dict] = None, above: Optional[dict] = None):
        """Lower bounds of rows y - g over each box, for rows (B, R, m) and g
        (B, R), and the coefficients of the inputs."""
        low, C = self.backward(len(self.net.ops) - 1, rows, losses=losses, above=above)
        margin = low - g - 4 * _U * (low.abs() + g.abs())
        # The lines of an operation can leave its range, so the intervals of the outputs decide some rows alone. The
        # linear function belongs to the margin: here it is the constant one.
        lo, hi = self.lo[-1][:, None], self.hi[-1][:, None]
        ends = torch.where(rows > 0, rows * lo, rows * hi)
        alone = ends.sum(-1) - g - self.K * (ends.abs().sum(-1) + g.abs()) - _LOST
        better = (alone > 0) & ~(margin > 0)
        margin, C = torch.where(better, alone, margin), torch.where(better[..., None], 0.0, C)
        return torch.where(self.valid[:, None], margin, -np.inf), C

    def effects(self, C: torch.Tensor, losses: dict, weights: torch.Tensor) -> torch.Tensor:
        """How much each changing input matters for the bound of a sum of the
        rows with the weights (B, R), (B, k): its part of the linear function,
        and its share in the intervals on which the operations leave their
        lines."""
        weights = weights[:, None]
        effect = (weights @ C)[:, 0].gather(1, self.vary).abs() * self.radius.gather(1, self.vary)
        for j, loss in losses.items():
            for s in self.net.ops[j].of:
                parts = self.A[s].abs()
                share = parts / (parts.sum(1, keepdim=True) + self.r[s][:, None] + 1e-300)
                effect = effect + (share * (weights @ loss)).sum(-1)
        return effect
