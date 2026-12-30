"""
Lines of one's own choice in the backward pass of an ImplicitStar.

A rule encloses each curve, product and square by one line with an error on
both sides, the same for every function that a pass bounds. But a lower bound
of a y needs only one side, and which line is best depends on the sign and the
size of a and on what else the function reads. Here every function (a row of
the pass) takes its own line for every entry.

Every line below is right for every number t (and m), so where the numbers come
from needs no proof: a search may use plain floating point, or read them from a
file. A number that is not finite, or an entry without lines, leaves the entry
to the error of the rule.

With a the coefficient of the entry y in a row:

    Curve, y = f(x) with x in [l, u]
        a y  >=  a t x + a c,   c a lower (a > 0) or an upper bound (a < 0) of
        f(x) - t x over [l, u]                          (_curve.Support).

    Mean of squares, y = (x_1^2 + ... + x_n^2) / n + eps, for a > 0
        x_i^2 >= 2 v_i x_i - v_i^2                      for v_i = c_i + t_i h_i.

    Sum of products, y = sum_k x_k y_k with |x_k - q_k| <= r_k, |y_k - k_k| <= s_k
        With X = x - q and Y = y - k: (r -+ X) (s -+ Y) >= 0 gives
        X Y >= -+(s X + r Y) - r s. The rule knows X Y >= -below. With the
        weights |t| and 1 - |t|,
            X Y  >=  t (s X + r Y) - |t| r s - (1 - |t|) below,
        and the same for -X Y = X (-Y) and above. The rule also has a bound of
        the whole sum, which is better than the sum of these for many k. The
        weights m and 1 - m between the two are right as well.
        t = 0 or m = 0 is the bound of the rule, |t| = 1 McCormick's plane.

Rounding. A computed coefficient p of an entry x is then taken as given: what
it is off costs that number times a bound of |x|, or of |x - q| where the term
is p (x - q). Costs are sums of numbers >= 0 and raised by their own rounding.
"""

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np

from n2v.sets.structured_maps import _Scatter
from n2v.utils.ns_certificate import _gamma

# As in implicit_star: more than all products that underflow in one sum can lose together.
_FLOOR = 2.0 ** -900
# The step between the numbers of float64 below the normal ones: more than a quotient that small is off by.
_LEAST = 2.0 ** -1074


def _raised(computed: np.ndarray, terms: int) -> np.ndarray:
    """An upper bound of an exact sum of numbers >= 0, computed with at most
    `terms` roundings on the way to it."""
    return np.nextafter(computed * (1.0 + 2.0 * _gamma(terms + 3)) + _FLOOR, np.inf)


@dataclass
class Replaced:
    """What stands in a pass for the entries of a step that have lines.

    For every row, the sum of a y over the entries `taken` is at least

        value - cost + sum over `parts` of (coefficients) x
              + (with maps_stay) the sum of a (W x), W the maps of the step.
    """

    taken: np.ndarray                                   # (rows, entries of the step), bool
    value: np.ndarray                                   # (rows,)
    cost: np.ndarray                                    # (rows,), >= 0
    parts: List[Tuple[object, np.ndarray]]              # steps that are read, each with (rows, entries)
    maps_stay: bool


class CurveRest:
    """The entries of a step are f of the entries of `source`, which lie in
    [low, high]. `support(low, high)` bounds f(x) - t x (_curve.Support)."""

    def __init__(self, source, support: Callable, low: np.ndarray, high: np.ndarray):
        self.source, self.support, self.low, self.high = source, support, low, high

    def instead(self, h: np.ndarray, at: np.ndarray, t: np.ndarray) -> Replaced:
        """`at` (A,) names entries, t (rows, A) holds the slopes of their lines."""
        a = h[:, at]
        around = self.support(self.low[at], self.high[at])
        c = np.where(a > 0.0, around.least(t), around.largest(t))
        mine = (a != 0.0) & np.isfinite(t) & np.isfinite(c)
        a, t, c = (np.where(mine, v, 0.0) for v in (a, t, c))
        p, b = a * t, a * c
        cost = (_raised(_gamma(at.size + 2) * np.abs(b).sum(axis=1), at.size + 2)
                + _raised(_gamma(2) * (np.abs(p) @ self.source.size[at]), at.size + 2)
                + _FLOOR * float(np.sum(1.0 + self.source.size[at])))
        taken, coefficients = np.zeros(h.shape, dtype=bool), np.zeros((len(h), self.source.dim))
        taken[:, at], coefficients[:, at] = mine, p
        return Replaced(taken, b.sum(axis=1), cost, [(self.source, coefficients)], False)


class SquareRest:
    """Entry b of a step is the mean of the squares of the entries `reads[b]`
    of `source`, which lie in c -+ h, plus a number of at least `eps` >= 0."""

    def __init__(self, source, reads: np.ndarray, c: np.ndarray, h: np.ndarray, eps: float):
        self.source, self.reads, self.c, self.h, self.eps = source, reads, c, h, eps

    def instead(self, h: np.ndarray, at: np.ndarray, t: np.ndarray) -> Replaced:
        """`at` (A,) names entries, t (rows, A, n) the points c + t h where the
        lines touch the squares."""
        reads, (A, n) = self.reads[at], self.reads[at].shape
        a = h[:, at]
        v = self.c[reads] + t * self.h[reads]
        mine = (a > 0.0) & np.all(np.isfinite(v), axis=2)
        a, v = np.where(mine, a, 0.0), np.where(mine[:, :, None], v, 0.0)
        w = a / n
        p, squares = 2.0 * (w[:, :, None] * v), w * np.sum(v * v, axis=2)
        size = self.source.size[reads]
        # A w below the normal numbers is off by up to _LEAST, not by a share of itself. A line of x^2 is at most
        # x^2, so a w that is too large by that claims at most _LEAST x^2 too much.
        cost = (_raised(_gamma(n + A + 8) * (squares + a * self.eps).sum(axis=1), n + A + 8)
                + _raised(_gamma(A + 4) * np.sum(np.abs(p) * size, axis=(1, 2)), A * n + 4)
                + _raised(_LEAST * np.sum(size * size), A * n + 4)
                + _FLOOR * (1.0 + np.sum(a, axis=1)) * float(np.sum(1.0 + size)))
        taken = np.zeros(h.shape, dtype=bool)
        taken[:, at] = mine
        return Replaced(taken, (a * self.eps - squares).sum(axis=1), cost,
                        [(self.source, _Scatter(reads, self.source.dim)(p.reshape(len(h), -1)))], False)


class ProductRest:
    """Entry (c, i, j) of a step is sum_k x_k y_k for the entries L[c, i, k] of
    `left` and R[c, j, k] of `right`. The maps of the step hold the terms
    q y + k x of it.

    Args:
        q, r: (C, I, K): |x - q| <= r. k, s: (C, J, K): |y - k| <= s.
        box, below, above: (C, I, J, K), bounds >= 0 of |X Y|, -X Y and X Y.
        low, high: (C, I, J), bounds of the sum of the X Y over k.
        middle: (C, I, J) twice, bounds of the sum of the q k.
    """

    def __init__(self, left, right, L: np.ndarray, R: np.ndarray, q, r, k, s, box, below, above, low, high, middle):
        self.left, self.right, self.L, self.R = left, right, L, R
        self.q, self.r, self.k, self.s = q, r, k, s
        self.box, self.below, self.above, self.low, self.high, self.middle = box, below, above, low, high, middle

    def instead(self, h: np.ndarray, at: np.ndarray, t: np.ndarray, m: np.ndarray) -> Replaced:
        """`at` (A,) names rows c I + i of the products. t (rows, A, J, K) and
        m (rows, A, J) are cut to [-1, 1] and [0, 1]."""
        C, I, J, K = self.box.shape
        c, i = np.divmod(at, I)
        entries = at[:, None] * J + np.arange(J)
        A, N = at.size, 2 * at.size * J * K + 16
        a = h[:, entries]                                                       # (rows, A, J)
        mine = (a != 0.0) & np.all(np.isfinite(t), axis=3) & np.isfinite(m)
        a = np.where(mine, a, 0.0)
        t, m = np.clip(np.where(mine[..., None], t, 0.0), -1.0, 1.0), np.clip(np.where(mine, m, 0.0), 0.0, 1.0)
        up, share = a > 0.0, np.abs(t)
        single = np.where(up[..., None], self.below[c, i], self.above[c, i])
        whole = np.where(up, -self.low[c, i], self.high[c, i])
        # What the bounds of the rests cost: numbers >= 0 only.
        rest = (1.0 - m) * whole + m * ((1.0 - share) * single + share * self.box[c, i]).sum(axis=3)
        cost = _raised((np.abs(a) * rest).sum(axis=(1, 2)), A * J + K + 10)
        # The planes: p X + o Y.
        q, r, k, s = self.q[c, i][:, None], self.r[c, i][:, None], self.k[c], self.s[c]       # (A, 1 or J, K)
        slope = (a * m)[..., None] * t
        p, o = slope * s, np.where(up, 1.0, -1.0)[..., None] * slope * r
        b = -a * np.where(up, self.middle[1][c, i], self.middle[0][c, i])
        L, R = self.L[c, i], self.R[c]                                                        # (A, K), (A, J, K)
        x, y = self.left.size[L][:, None], self.right.size[R]
        off = (np.sum(np.abs(p) * (np.abs(q) + r + x), axis=(1, 2, 3)) + np.sum(np.abs(o) * (np.abs(k) + s + y), axis=(1, 2, 3))
               + np.abs(b).sum(axis=(1, 2)))
        cost = (cost + _raised(_gamma(N) * off, N)
                + _FLOOR * (1.0 + np.abs(a).sum(axis=(1, 2))) * float((1.0 + np.sum(np.abs(q) + r + x)) * (1.0 + np.sum(np.abs(k) + s + y))))
        value = b.sum(axis=(1, 2)) - (np.sum(p * q, axis=(1, 2, 3)) + np.sum(o * k, axis=(1, 2, 3)))
        taken = np.zeros(h.shape, dtype=bool)
        taken[:, entries] = mine
        rows = len(h)
        return Replaced(taken, value, cost, [
            (self.left, _Scatter(L, self.left.dim)(p.sum(axis=2).reshape(rows, -1))),
            (self.right, _Scatter(R, self.right.dim)(o.reshape(rows, -1)))], True)


__all__ = ['CurveRest', 'ProductRest', 'Replaced', 'SquareRest']
