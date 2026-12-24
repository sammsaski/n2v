"""
Certified bounds on the edge functions of a KAN layer.

This is the numerical core behind every KAN method in n2v: star, zonotope and box
reachability, the CROWN family, and barrier verification.  They all ask one
question -- how far can ``phi(x) - s*x`` go on an interval, for a given slope
``s`` -- and :class:`EdgeFunctions` answers it for all edges of a layer at once.

How a bound is certified
------------------------
Between two knots, ``phi(x) = p(x) + w * silu(x)`` with ``p`` a polynomial.  The
part of the interval in each knot cell is cut into equal steps ``[a, a + h]``.
If ``|phi''| <= M`` on a step, linear interpolation gives

    min phi  >=  min(phi(a), phi(a + h)) - M * h**2 / 8        on the step,

and the mirrored bound for the maximum.  Subtracting ``s*x`` does not change
``phi''``, so one table of samples and margins serves *every* slope.  There is
no root finding, which could miss a root and lose soundness.  With ``m`` steps the
margin is ``1/m**2`` of the largest gap a linear relaxation of that piece can
have.  For an affine piece ``M = 0`` and the bound is exact, which is why
degree-1 KANs need no separate code path.

Rounding.  The pieces are computed in float64 with rounding to nearest, and a
margin of a few ulps is added on top wherever a relaxation is not exact.  What the
pieces themselves are off, against the spline of the stored weights, is bounded by
:meth:`EdgeFunctions.allowance`, which every caller adds.
"""

from dataclasses import dataclass
from typing import Iterator, NamedTuple, Optional, Tuple

import numpy as np

from n2v.nn.kan import KANLinear

__all__ = ["EdgeFunctions", "EdgeRelaxation", "silu_curvature_bound"]

#: Steps per knot cell. The margin is 1/STEPS**2 of the relaxation gap.
STEPS = 32
#: Longest step on which silu alone is sampled (only matters on long tails).
_SILU_STEP = 0.05
_MAX_STEPS = 2048
#: |silu'''| = |3 s'' + x s'''| <= 3/(6 sqrt 3) + max x/(4 cosh^2(x/2)) < 0.52,
#: with s the logistic function.
_SILU_D3 = 0.52
_ROUNDOFF = 8 * np.finfo(np.float64).eps
#: Floats per working array before a computation is split into chunks.
_CHUNK = 4_000_000


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _logistic(x)


def _logistic(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def _dsilu(x: np.ndarray) -> np.ndarray:
    s = _logistic(x)
    return s * (1.0 + x * (1.0 - s))


def silu_curvature_bound(distance):
    """Upper bound on ``|silu''|`` at every point with ``|x| >= distance``.

    ``silu''(x) = (2 - x tanh(x/2)) / (4 cosh(x/2)**2)``, so
    ``|silu''(x)| <= max(2, |x|) / (4 cosh(x/2)**2)``, which decreases in ``|x|``
    and equals the attained supremum 1/2 at zero.
    """
    d = np.abs(np.asarray(distance, dtype=np.float64))
    return np.maximum(2.0, d) / (4.0 * np.cosh(np.minimum(d, 200.0) / 2.0) ** 2)


@dataclass
class EdgeRelaxation:
    """Parallel linear bounds of every edge, arrays ``(..., n_out, n_in)``.

    ``slope*x + off_lo <= phi(x) <= slope*x + off_hi`` and ``lo <= phi(x) <= hi``
    on the interval.  An edge that is affine there has ``off_lo == off_hi``
    exactly.
    """

    slope: np.ndarray
    off_lo: np.ndarray
    off_hi: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    @property
    def is_exact(self) -> bool:
        return bool(np.array_equal(self.off_lo, self.off_hi))


class _Pieces(NamedTuple):
    """Overlaps of the query intervals with single pieces, one row each."""

    box: np.ndarray       # which query box
    p: np.ndarray         # which input coordinate
    cell: np.ndarray      # knot cell, or -1 on a tail where the spline is zero
    a: np.ndarray
    b: np.ndarray


class EdgeFunctions:
    """Piecewise-polynomial form of a :class:`KANLinear`, with certified bounds.

    Args:
        layer: The KAN layer. Its parameters are read once, as float64.
    """

    def __init__(self, layer: KANLinear) -> None:
        self.n_in, self.n_out = layer.in_features, layer.out_features
        self.degree = layer.spline_order
        self.knots = layer.grid.detach().cpu().double().numpy()        # (P, K)
        if not np.all(np.diff(self.knots, axis=1) > 0):
            raise ValueError("KANLinear.grid must be strictly increasing")
        self.base: Optional[np.ndarray] = (
            None if layer.base_weight is None
            else layer.base_weight.detach().cpu().double().numpy())
        weights = layer.spline_weight.detach().cpu().double().numpy()
        # Small Taylor coefficients are multiplied by powers of the cell
        # width. Losing even a subnormal here can discard a whole basis.
        try:
            with np.errstate(under="raise", over="raise", invalid="raise"):
                self.poly = self._to_polynomials(weights)
        except FloatingPointError as exc:
            raise ValueError("KAN polynomial coefficient outside float64 range") from exc
        # The Taylor coefficients of a piece, times the powers of the cell width,
        # add up to about 3^k times the largest spline weight at most.
        self._size = 3.0 ** self.degree * np.abs(weights).max(axis=-1)
        self._roundings = 64.0 * (self.degree + 1)
        self._base_size = None if self.base is None else np.abs(self.base)
        if not np.all(np.isfinite(self.poly)) or (
                self.base is not None and not np.all(np.isfinite(self.base))):
            raise ValueError("KANLinear has non-finite parameters")

    # ------------------------------------------------------------ structure

    def _to_polynomials(self, coef: np.ndarray) -> np.ndarray:
        """Taylor coefficients at the left knot, ``(Q, P, cells, k + 1)``.

        Differentiating a spline of degree ``d`` gives one of degree ``d - 1`` on
        the same knots with coefficients ``d (c_i - c_{i-1})/(t_{i+d} - t_i)``.
        Applying that rule repeatedly and evaluating at the left end of each cell
        yields the polynomial there, with no linear system to solve.
        """
        t, k = self.knots, self.degree
        cells = t.shape[1] - 1
        poly = np.empty((self.n_out, self.n_in, cells, k + 1))
        c, factorial = coef, 1.0
        for j in range(k + 1):
            d = k - j                                      # degree of c's spline
            poly[..., j] = self._left_values(c, d) / factorial
            if d == 0:
                break
            pad = np.zeros(c.shape[:-1] + (1,))
            diff = np.diff(np.concatenate([pad, c, pad], axis=-1), axis=-1)
            c = d * diff / (t[:, d:] - t[:, :-d])[None]
            factorial *= j + 1
        return poly

    def _left_values(self, coef: np.ndarray, d: int) -> np.ndarray:
        """Spline of degree ``d`` at the left end of every cell, as a limit
        from inside the cell.  Works on the full knot vector."""
        t = self.knots
        cells = t.shape[1] - 1
        # basis[g, i] = B_{i,d} on cell g at its left end, by Cox-de Boor
        b = np.broadcast_to(np.eye(cells), (self.n_in, cells, cells)).copy()
        x = t[:, :-1, None]
        for e in range(1, d + 1):
            tt = t[:, None, :]
            left = (x - tt[..., :-(e + 1)]) / (tt[..., e:-1] - tt[..., :-(e + 1)])
            right = (tt[..., e + 1:] - x) / (tt[..., e + 1:] - tt[..., 1:-e])
            b = left * b[..., :-1] + right * b[..., 1:]
        return np.einsum("pgi,qpi->qpg", b, coef)

    @property
    def is_piecewise_affine(self) -> bool:
        return self.base is None and not self.poly[..., 2:].any()

    def allowance(self, size: np.ndarray, slope=0.0) -> np.ndarray:
        """How far the float64 bounds of each edge can be off, ``(..., Q, P)``.

        More than the error of the pieces and of the line ``slope x + offset``
        together, for ``|x| <= size``.

        Args:
            size: ``(..., P)``.
            slope: The slopes of the lines, ``(..., Q, P)``; 0 for a range.
        """
        fixed, per_slope = self.allowance_parts(size)
        return fixed + np.abs(slope) * per_slope[..., None, :]

    def allowance_parts(self, size: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The allowance as ``fixed + |slope| per_slope``, ``(..., Q, P)`` and ``(..., P)``."""
        total = self._size
        if self.base is not None:
            total = total + self._base_size * (1.0 + size[..., None, :])
        unit = self._roundings * np.finfo(np.float64).eps
        return unit * total + 2.0 ** -1060, unit * (size + np.diff(self.knots, axis=1).max(axis=1))

    def pieces(self, lo: np.ndarray, hi: np.ndarray, both_sides: bool = False) -> _Pieces:
        """Split the boxes ``[lo, hi]``, shape ``(B, P)``, at the knots.

        Every positive-width overlap is returned.  A zero-width touch at a knot
        is dropped, because the spline is continuous and the point belongs to the
        neighbouring closed piece.  A degenerate interval gets one piece, or
        both neighbours if it is a knot and ``both_sides`` is set.
        """
        t = self.knots
        edges = np.concatenate([np.full((self.n_in, 1), -np.inf), t,
                                np.full((self.n_in, 1), np.inf)], axis=1)
        a = np.maximum(edges[None, :, :-1], lo[..., None])
        b = np.minimum(edges[None, :, 1:], hi[..., None])
        hit = b > a
        point = lo == hi
        if point.any():
            touch = b >= a
            if not both_sides:
                touch &= np.cumsum(touch, axis=-1) == 1      # the first one
            hit[point] = touch[point]
        box, p, r = np.nonzero(hit)
        n_cells = t.shape[1] - 1
        cell = np.where((r >= 1) & (r <= n_cells), r - 1, -1)
        return _Pieces(box, p, cell, a[box, p, r], b[box, p, r])

    def combine(self, C: np.ndarray) -> "EdgeFunctions":
        """The edges of ``C @ layer(x)``: ``g_{k,p} = sum_q C[k,q] phi_{q,p}``.

        Bounding these directly keeps the correlation between outputs, which is
        lost when each output is bounded on its own.
        """
        C = np.atleast_2d(np.asarray(C, dtype=np.float64))
        out = object.__new__(EdgeFunctions)
        out.n_in, out.n_out, out.degree, out.knots = (
            self.n_in, C.shape[0], self.degree, self.knots)
        out.poly = np.einsum("kq,qpgd->kpgd", C, self.poly)
        out.base = None if self.base is None else C @ self.base
        out._size = np.abs(C) @ self._size
        out._base_size = None if self.base is None else np.abs(C) @ self._base_size
        out._roundings = self._roundings + 4.0 * self.n_out
        return out

    # ------------------------------------------------------------ evaluation

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Every edge at every point: ``(N, P) -> (N, Q, P)``."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        out = np.empty((x.shape[0], self.n_out, self.n_in))
        for p in range(self.n_in):
            t = self.knots[p]
            g = np.clip(np.searchsorted(t, x[:, p], side="right") - 1, 0, len(t) - 2)
            s = x[:, p] - t[g]
            inside = (x[:, p] >= t[0]) & (x[:, p] <= t[-1])
            v = np.where(inside, _horner(self.poly[:, p][:, g], s), 0.0)
            if self.base is not None:
                v = v + self.base[:, p, None] * _silu(x[:, p])
            out[:, :, p] = v.T
        return out

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.evaluate(x).sum(axis=2)

    def _derivative(self) -> "EdgeFunctions":
        """``phi'`` of the polynomial part, as edge functions of their own."""
        out = object.__new__(EdgeFunctions)
        out.n_in, out.n_out, out.degree, out.knots = (
            self.n_in, self.n_out, self.degree - 1, self.knots)
        out.poly = self.poly[..., 1:] * np.arange(1, self.poly.shape[-1])
        out.base = None
        return out

    # ------------------------------------------------------------- sampling

    def _samples(self, pc: _Pieces, order: int = 0) -> Iterator[tuple]:
        """Yield ``(rows, X, low, high)`` covering all rows of ``pc``.

        ``X`` has shape ``(n, m + 1)``; ``low``/``high`` have shape
        ``(n, Q, m + 1)`` and are the sampled function (``order=0``) or its
        derivative (``order=1``) moved by the interpolation margin.  For any
        slope ``s`` and any row,

            min_i (low_i - s X_i) <= phi(x) - s x <= max_i (high_i - s X_i).
        """
        poly = self.poly
        if order:
            poly = poly[..., 1:] * np.arange(1, poly.shape[-1])
        width = pc.b - pc.a
        curved = np.zeros(len(pc.p), dtype=bool)
        in_cell = pc.cell >= 0
        if poly.shape[-1] > 2:
            curved |= in_cell
        if self.base is not None:
            curved |= True
        steps = np.ones(len(pc.p), dtype=int)
        if curved.any():
            need = np.full(curved.sum(), STEPS, dtype=float)
            if self.base is not None:
                need = np.maximum(need, np.minimum(
                    width[curved] / _SILU_STEP, _MAX_STEPS))
            steps[curved] = 2 ** np.ceil(np.log2(need)).astype(int)
        for m in np.unique(steps):
            rows = np.nonzero(steps == m)[0]
            size = max(1, int(_CHUNK // (self.n_out * (m + 1))))
            for i in range(0, len(rows), size):
                r = rows[i:i + size]
                yield (r,) + self._sample_chunk(
                    poly, pc.p[r], pc.cell[r], pc.a[r], pc.b[r], m, order)

    def _sample_chunk(self, poly, p, cell, a, b, m, order):
        """``X, low, high`` of :meth:`_samples` for pieces that all have ``m`` steps. ``poly``
        holds the coefficients of the function, or of its derivative for ``order=1``.
        """
        frac = np.linspace(0.0, 1.0, m + 1)
        X = a[:, None] * (1.0 - frac) + b[:, None] * frac              # (n, m+1)
        inside = cell >= 0
        g = np.maximum(cell, 0)
        s = X - self.knots[p, g][:, None]
        coef = np.where(inside[None, :, None], poly[:, p, g], 0.0)     # (Q, n, d+1)
        val = _horner(coef[..., None, :], s[None])                     # (Q, n, m+1)
        # curvature of the polynomial part over each whole piece
        curv = np.zeros((self.n_out, len(p), 1))
        deg = coef.shape[-1] - 1
        if deg >= 2:
            j = np.arange(2, deg + 1)
            c2 = (coef[..., 2:] * j * (j - 1))[..., None, :]
            if deg <= 3:                       # linear second derivative: exact
                curv = np.maximum(np.abs(_horner(c2, s[None, :, :1])),
                                  np.abs(_horner(c2, s[None, :, -1:])))
            else:
                smax = np.maximum(np.abs(s[:, :1]), np.abs(s[:, -1:]))
                curv = _horner(np.abs(c2), smax[None])
        if self.base is not None:
            w = self.base[:, p][..., None]
            val = val + w * (_dsilu(X) if order else _silu(X))
            if order:
                # Sampling silu', so the bound is one of the third derivative.
                base_curv = np.full((len(p), m), _SILU_D3)
            else:
                crosses = (X[:, :-1] <= 0) & (X[:, 1:] >= 0)
                # The curvature of silu falls with the distance to 0, so each step uses its
                # own.
                near = np.where(crosses, 0.0, np.minimum(
                    np.abs(X[:, :-1]), np.abs(X[:, 1:])))
                base_curv = silu_curvature_bound(near)
            curv = curv + np.abs(w) * base_curv[None]                  # (Q, n, m)
        h = ((b - a) / m)[None, :, None]
        # A line between two samples is off by at most max|f''| h^2 / 8. A sample has to
        # cover the steps on both of its sides, so it gets the larger margin.
        margin = np.broadcast_to(curv * h * h / 8.0, (self.n_out, len(p), m))
        if deg >= 2 or self.base is not None:
            pad = np.zeros((self.n_out, len(p), m + 1))
            pad[..., :-1] = margin
            pad[..., 1:] = np.maximum(pad[..., 1:], margin)
            size = np.abs(val).max(axis=-1, keepdims=True)
            pad = pad * (1 + _ROUNDOFF) + _ROUNDOFF * (1.0 + size)
        else:
            pad = 0.0
        val = np.moveaxis(val, 0, 1)                                   # (n, Q, m+1)
        if deg >= 2 or self.base is not None:
            pad = np.moveaxis(pad, 0, 1)
        return X, val - pad, val + pad

    def table(self, lo: np.ndarray, hi: np.ndarray):
        """Samples of one box as rectangular arrays, for gradient-based tuning.

        Returns ``X (P, N)`` and ``low, high (Q, P, N)`` with the guarantee of
        :meth:`_samples` for every slope.  Rows are padded by repetition.
        """
        pc = self.pieces(np.atleast_2d(lo), np.atleast_2d(hi))
        cols = [[] for _ in range(self.n_in)]
        for rows, X, low, high in self._samples(pc):
            for i, r in enumerate(rows):
                cols[pc.p[r]].append((X[i], low[i], high[i]))
        n = max(sum(len(x) for x, _, _ in c) for c in cols)
        Xs = np.empty((self.n_in, n))
        lows, highs = np.empty((2, self.n_out, self.n_in, n))
        for p, c in enumerate(cols):
            pad = n - sum(len(x) for x, _, _ in c)
            Xs[p] = np.pad(np.concatenate([x for x, _, _ in c]), (0, pad), "edge")
            lows[:, p] = np.pad(np.concatenate([v for _, v, _ in c], 1),
                                ((0, 0), (0, pad)), "edge")
            highs[:, p] = np.pad(np.concatenate([v for _, _, v in c], 1),
                                 ((0, 0), (0, pad)), "edge")
        return Xs, lows, highs

    # --------------------------------------------------------------- bounds

    def _reduce(self, pc: _Pieces, n_box: int, slope=None, order: int = 0):
        """Certified min and max of ``phi - slope*x`` for each box and edge."""
        lo = np.full((n_box, self.n_in, self.n_out), np.inf)
        hi = np.full((n_box, self.n_in, self.n_out), -np.inf)
        for rows, X, low, high in self._samples(pc, order):
            box, p = pc.box[rows], pc.p[rows]
            if slope is not None:
                line = slope[box, :, p][..., None] * X[:, None, :]
                low, high = low - line, high - line
            np.minimum.at(lo, (box, p), low.min(axis=-1))
            np.maximum.at(hi, (box, p), high.max(axis=-1))
        return np.swapaxes(lo, 1, 2), np.swapaxes(hi, 1, 2)

    def _query(self, lo, hi):
        """The bounds as arrays ``(B, P)``, checked, and whether they were a single box."""
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        single = lo.ndim == 1
        lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
        if lo.shape != hi.shape or lo.shape[1] != self.n_in:
            raise ValueError(f"expected bounds with {self.n_in} columns, "
                             f"got {lo.shape} and {hi.shape}")
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("KAN input bounds must be finite")
        if np.any(lo > hi):
            raise ValueError("KAN input bounds must satisfy lo <= hi")
        return lo, hi, single

    def range(self, lo, hi) -> Tuple[np.ndarray, np.ndarray]:
        """Certified range of every edge. ``(P,)`` or ``(B, P)`` bounds give
        arrays ``(Q, P)`` or ``(B, Q, P)``."""
        lo, hi, single = self._query(lo, hi)
        a, b = self._reduce(self.pieces(lo, hi), len(lo))
        return (a[0], b[0]) if single else (a, b)

    def derivative_range(self, lo, hi) -> Tuple[np.ndarray, np.ndarray]:
        """Certified range of ``phi'``.

        At a knot the slope of a degree-1 edge jumps.  Both slopes are included
        if the knot is inside the interval or if ``lo == hi`` is the knot.  If a
        wider interval ends at the knot, only its slope from inside is included,
        so that splitting a box at a knot separates the two slopes.
        """
        lo, hi, single = self._query(lo, hi)
        a, b = self._reduce(self.pieces(lo, hi, both_sides=True), len(lo), order=1)
        return (a[0], b[0]) if single else (a, b)

    def relax_derivative(self, lo, hi) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(slope, off_lo, off_hi)``, each ``(B, Q, P)``, with
        ``slope*x + off_lo <= phi'(x) <= slope*x + off_hi`` on the interval."""
        lo, hi, _ = self._query(lo, hi)
        d = self._derivative()
        ends = [d.evaluate(x) for x in (lo, hi)]
        if self.base is not None:
            ends = [v + self.base * _dsilu(x)[:, None] for v, x in zip(ends, (lo, hi))]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            slope = (ends[1] - ends[0]) / (hi - lo)[:, None]
        slope[~np.isfinite(slope)] = 0.0
        a, b = self._reduce(self.pieces(lo, hi, both_sides=True), len(lo), slope=slope,
                            order=1)
        return slope, a, b

    def slopes_at_knot(self, lo, hi) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Spline slopes on both sides of a knot, for degree-1 splines.

        Returns ``(left, right, shared)`` of shapes ``(B, Q, P)`` twice and
        ``(B, P)``.  ``shared`` marks the inputs whose interval contains exactly
        one knot; the slopes are zero elsewhere, and everywhere for a smoother
        spline, whose slope does not jump.
        """
        lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
        left, right = np.zeros((2, len(lo), self.n_out, self.n_in))
        shared = np.zeros(lo.shape, dtype=bool)
        if self.degree == 1:
            pc = self.pieces(lo, hi)
            key = pc.box * self.n_in + pc.p      # sorted: pieces come in order
            shared = (np.bincount(key, minlength=lo.size) == 2).reshape(lo.shape)
            first = np.nonzero(shared[pc.box, pc.p]
                               & np.concatenate([[True], key[1:] != key[:-1]]))[0]
            for i, out in ((first, left), (first + 1, right)):
                g = pc.cell[i]
                s = np.where(g >= 0, self.poly[:, pc.p[i], np.maximum(g, 0), 1], 0.0)
                out[pc.box[i], :, pc.p[i]] = s.T
        return left, right, shared

    def relax(self, lo, hi) -> EdgeRelaxation:
        """Parallel linear relaxation at the chord slope of every edge.

        The slope is the edge's own coefficient when the interval lies in one
        affine piece, so those edges come out exact.
        """
        lo, hi, single = self._query(lo, hi)
        n_box = len(lo)
        pc = self.pieces(lo, hi)
        width = (hi - lo)[:, None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.where(
                width > 0,
                (self.evaluate(hi) - self.evaluate(lo)) / width, 0.0)
        # A chord over a nearly degenerate interval can overflow; zero is sound.
        slope[~np.isfinite(slope)] = 0.0
        vlo, vhi = self._reduce(pc, n_box)
        single_piece = np.bincount(
            pc.box * self.n_in + pc.p, minlength=n_box * self.n_in) == 1
        single_piece = single_piece.reshape(n_box, self.n_in)
        first = np.zeros((n_box, self.n_in), dtype=int)
        first[pc.box, pc.p] = np.arange(len(pc.p))
        affine = np.zeros((n_box, self.n_out, self.n_in), dtype=bool)
        if self.base is None:
            cell = pc.cell[first]                                     # (B, P)
            coef = self.poly[:, np.arange(self.n_in)[None], np.maximum(cell, 0)]
            coef = np.where((cell >= 0)[None, ..., None], coef, 0.0)  # (Q,B,P,k+1)
            affine = (single_piece[None] & ~coef[..., 2:].any(axis=-1))
            affine = np.moveaxis(affine, 0, 1)
            a1 = np.moveaxis(coef[..., 1], 0, 1)
            left = self.knots[np.arange(self.n_in)[None], np.maximum(cell, 0)]
            icpt = np.moveaxis(coef[..., 0], 0, 1) - a1 * left[:, None, :]
            slope = np.where(affine, a1, slope)
        off_lo, off_hi = self._reduce(pc, n_box, slope=slope)
        if self.base is None:
            off_lo = np.where(affine, icpt, off_lo)
            off_hi = np.where(affine, icpt, off_hi)
        r = (slope, off_lo, off_hi, vlo, vhi)
        return EdgeRelaxation(*(v[0] for v in r)) if single else EdgeRelaxation(*r)


def _horner(coef: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``sum_j coef[..., j] * s**j``, with ``coef[..., j]`` broadcast against ``s``."""
    out = coef[..., -1] + 0.0 * s
    for j in range(coef.shape[-1] - 2, -1, -1):
        out = out * s + coef[..., j]
    return out
