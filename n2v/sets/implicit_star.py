"""
A star that stores how it was computed instead of its generators.

Under smooth_method 'band' every layer of a network is an affine map of the
entries before it plus an error of its own (n2v.reachability.layers._band), so
for every point of the input set the exact values of the network satisfy

    x_k = sum_j W_kj x_j + b_k + r_k e_k,     e_k in [-1, 1] entry by entry,     (1)

for each step k, with j over the steps that k reads. A Star multiplies this
out: it has a generator for every e of every step, and its matrix grows with
the number of entries times the number of all errors. An ImplicitStar keeps (1)
as it is. Its set is that of the Star without the rows that cut an entry to its
interval.

Bounds
    A linear function g x_k of a step is bounded by going back through the
    steps. With (1), g x_k = sum_j (g W_kj) x_j + g b_k + (g r_k) e_k, and the
    last term is at most |g| r_k in size. The steps are visited from the last
    to the first, the coefficients of a step that is read several times are
    added, and the inputs are steps without a map, in a box c -+ h. Per
    function this stores one number per entry of the steps that are still to
    be visited. In real arithmetic the result is the interval estimate of the
    Star, since g_k r_k is the generator of e_k.

Rounding
    The pass computes with float64 numbers. Say it holds the coefficients g of
    step k, and g' is the computed value of g W. Then g W = g' + d with |d| <=
    gamma (|g| |W|) (structured_maps), and

        (g W) x_j = g' x_j + d x_j,     |d x_j| <= |g| (gamma |W| m_j),

    where m_j bounds the size of the exact x_j over the input set. So the
    rounding of a map costs no more than an error gamma |W| m_j of step k would,
    and this vector, computed once when the step is made, is added to r_k. g' is
    then taken as given. The same holds for the product g b_k and for the sum of
    the coefficients of a step (|d| <= u |sum|). What is left are sums of numbers
    of one sign, which are raised by their own rounding error.
    The bound uses the ranges of the values that occur. It is a small multiple
    of u times their size at each step, and the coefficients g, which cancel
    like the coefficients of the network do, carry it to the output. A pass on
    absolute values alone would multiply the matrices |W| of all layers instead,
    which grows with the depth like a product of norms.

Known sums
    The exact values of a softmax sum to 1, those of a LayerNorm before its
    scale and shift to 0. For entries y with the sum S and any number c,
        g y = sum_i (g_i - c) y_i + c S,
    so a pass that reaches y may take the same c from all their coefficients.
    What the errors of y add to the bound is then sum_i |g_i - c| r_i, which the
    median of the g_i with the weights r_i makes smallest. The affine part of y
    changes by c (sum_i W_i) x, which is small, since the sum over the group
    hardly depends on x: to first order it is S. Every c is right, so its choice
    needs no proof. The subtraction rounds, which costs at most
    u |g_i - c| |y_i|.

Products
    A product of two entries is (x - q) (y - k) plus terms that are linear in x
    and y. product_rest bounds the first part, summed over the terms of a matrix
    product, by more than the ranges |x - q| <= r and |y - k| <= s alone:

    Sum and difference. A pass from x / r and y / s at once gives the
    coefficients a and b of both on every e. So (x - q) / r = a e and
    (y - k) / s = b e, and
        4 (a e) (b e) = ((a + b) e)^2 - ((a - b) e)^2
    lies between -|a - b|^2 and |a + b|^2 in the norm |v| = sum_n |v_n|. That
    is r s where a and b share no variable, about half of it for a and b with
    many shared variables and no relation, and for x = y it shows that a
    square is not negative.

    Ellipsoids. For the vector of the K left factors of a sum, with the
    columns m_n of coefficients on e_n, and any weights w_n > 0,
        |u sum_n m_n e_n|^2 <= (sum_n w_n) sum_n (u m_n)^2 / w_n = u S u
    for every u (Cauchy-Schwarz). With T for the right factors, the sum of the K
    products is at most sqrt(trace(S T)) in size. For vectors whose entries are
    hardly related it grows like sqrt(K) where the sum of r s grows like K.

    What rounding costs a row of a pass, and the distance of the middle of the
    pass from q, is a number of its own per entry and is added at the end.
"""

import itertools
from typing import List, Optional, Sequence, Tuple

import numpy as np

from n2v._budget import check_time
from n2v.errors import UnsupportedError
from n2v.sets.structured_maps import DiagonalMap, GroupedMap, SelectMap, identity
from n2v.sets.base import affine_operands, float64_copy, refuse_unordered_bounds
from n2v.utils.ns_certificate import _U, _add_dir, _gamma, _mul_dir, outward_center_radius

# Added where a sum of products is raised to a bound: more than all products
# that underflow can lose together, and large enough to keep the numbers that
# are computed with it out of the slow subnormal range.
_FLOOR = 2.0 ** -900
# The memory of the coefficients of one step in one backward pass, in bytes.
_BATCH_BYTES = 1 << 27
# Whether the bounds of a step are cut to the interval that its rule proved.
# The interval estimate of a Star is not, so tests that compare turn it off.
_CUT_TO_INTERVAL = True
# Whether a product uses what ties its factors (product_rest). The band of a
# Star uses the ranges only, so tests that compare turn it off.
_JOINT_PRODUCTS = True
# Whether the pass uses the sums that a rule knows. A Star does not.
_KNOWN_SUMS = True
# product_rest takes ellipsoids for sums of at least, and sums and differences
# for sums of at most this many products.
_ELLIPSOID_FROM, _PAIRS_UP_TO = 8, 32
# Better bounds than those of the pass: improve(step, G, low, high) gives new
# ones, or None. While it is set, the steps keep what lines of one's own need
# (_Step.rest).
_IMPROVE = None

_numbers = itertools.count()


def _raised(computed: np.ndarray, terms: int) -> np.ndarray:
    """An upper bound of an exact sum of numbers >= 0, from the sum computed in
    any order with at most `terms` roundings on the way to it. With terms 0 it
    is the sum."""
    if terms == 0:
        return computed
    return np.nextafter(computed * (1.0 + 2.0 * _gamma(terms + 3)) + _FLOOR, np.inf)


class _Step:
    """One step of a computation, equation (1) of the module docstring.

    Attributes:
        dim: The number of entries.
        terms: The steps it reads, each with its map W_kj.
        kept: Where False, the maps do not count for the entry: it is
            constant + error e alone. None where all count.
        constant: b_k.
        error: r_k as the rule gave it.
        lost: What the rounding of going back through this step costs.
        width: At least r_k plus that.
        size: At least the size of the exact value of every entry.
        low, high: Proved bounds of the exact values; infinite where the rule
            gave none.
        estimate: The bounds from the pass, once they were asked for.
        floor: What underflow in the maps can cost at most.
        widest: The largest number of entries of this step and all before it.
        sums: Entries of the shape (groups, n), none of them twice, and the
            number S that the exact values of each group sum to, or None
            (module docstring, Known sums).
        rest: What the entries are as functions of the steps before, for
            lines of one's own (free_lines), or None.
    """

    def __init__(self, terms: Sequence[Tuple['_Step', object]], constant: np.ndarray,
                 error: Optional[np.ndarray] = None, kept: Optional[np.ndarray] = None,
                 low: Optional[np.ndarray] = None, high: Optional[np.ndarray] = None,
                 sums: Optional[Tuple[np.ndarray, float]] = None):
        check_time()
        self.number = next(_numbers)
        self.constant = np.asarray(constant, dtype=np.float64).reshape(-1)
        m = self.dim = self.constant.size
        self.terms = [] if kept is not None and not kept.any() else list(terms)
        self.kept = None if kept is None or kept.all() else kept
        self.error = np.zeros(m) if error is None else np.asarray(error, dtype=np.float64).reshape(-1)
        self.low = np.full(m, -np.inf) if low is None else np.asarray(low, dtype=np.float64).reshape(-1)
        self.high = np.full(m, np.inf) if high is None else np.asarray(high, dtype=np.float64).reshape(-1)
        self.estimate = None
        self.sums = sums
        self.rest = None
        self.widest = max([m] + [source.widest for source, _ in self.terms])
        size = _add_dir(np.abs(self.constant), self.error, 1.0)
        # g b_k is a sum of m products.
        lost = np.where(self.constant != 0.0, _raised(_gamma(m) * np.abs(self.constant), 1), 0.0)
        self.floor = _FLOOR
        for source, W in self.terms:
            if W.shape != (m, source.dim):
                raise ValueError(f"a map of the shape {W.shape} from {source.dim} to {m} entries")
            part = _raised(W.absolute(source.size), W.forward_terms)
            if self.kept is not None:
                part = np.where(self.kept, part, 0.0)
            size = _add_dir(size, part, 1.0)
            if W.back_terms:
                lost = _add_dir(lost, _raised(_gamma(W.back_terms) * part, 1), 1.0)
                self.floor += 2.0 * _FLOOR * float(np.sum(source.size))
        self.lost = lost
        self.width = _add_dir(self.error, lost, 1.0)
        self.size = np.minimum(size, np.maximum(np.abs(self.low), np.abs(self.high)))
        if not (np.all(np.isfinite(self.size)) and np.all(np.isfinite(self.width))):
            raise UnsupportedError("a step of an implicit star has an entry without a finite bound")

    def __setstate__(self, state: dict) -> None:
        """A step that is loaded or copied gets a number of this process. The
        steps it reads are restored before it, so they keep the smaller
        numbers that _go_back orders by."""
        self.__dict__.update(state)
        self.number = next(_numbers)


def _without_common_part(step: _Step, g: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The coefficients g of a step with known sums, less one number c per row
    and group (module docstring, Known sums).

    Returns:
        The new coefficients, the computed sum of the c S of each row, and a
        bound of what rounding costs each row.
    """
    groups, total = step.sums
    values = g[:, groups]                                                       # (rows, groups, n)
    order = np.argsort(values, axis=2)
    below = np.cumsum(np.take_along_axis(np.broadcast_to(step.width[groups], values.shape), order, axis=2), axis=2)
    middle = np.argmax(below >= 0.5 * below[:, :, -1:], axis=2)[:, :, None]
    c = np.take_along_axis(values, np.take_along_axis(order, middle, axis=2), axis=2)
    out = g.copy()
    out[:, groups] = values - c
    return out, c.sum(axis=(1, 2)) * total, (_U * (np.abs(out) @ step.size)
                                             + _gamma(len(groups) + 1) * abs(total) * np.abs(c).sum(axis=(1, 2)))


def _go_back(seeds: Sequence[Tuple[_Step, np.ndarray]], visit, lines=None) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Goes back from the functions sum_i G_i x_i, one per row, to the input
    box. `seeds` holds the steps x_i with their coefficients G_i. visit(step, g)
    is called for every step with its coefficients. With lines(step, g), which
    gives a free_lines.Replaced or None, the pass is one for lower bounds only,
    and visit does not get the entries that have lines.

    Returns:
        center: The computed sum of the g b.
        lost: Per row, the rounding of the sums of coefficients and centers.
        floor: What underflow costs at most.
        terms: A number of roundings for _raised that covers a sum which adds
            |g| v over the entries of each step and then over the steps, and
            after that a few terms.
    """
    rows = seeds[0][1].shape[0]
    center, lost = np.zeros(rows), np.zeros(rows)
    floor, visited, longest, edges = _FLOOR, 0, 0, len(seeds)
    waiting = {}
    for step, G in seeds:
        waiting[step.number] = (step, G + waiting[step.number][1] if step.number in waiting else G)
    if len(waiting) < len(seeds):
        for step, g in waiting.values():
            lost += _U * (np.abs(g) @ step.size)
    while waiting:
        check_time()
        step, g = waiting.pop(max(waiting))
        visited, longest = visited + 1, max(longest, step.dim)
        if step.sums is not None:
            g, shift, cost = _without_common_part(step, g)
            center = center + shift
            lost += cost + _U * np.abs(center)
        found = None if lines is None else lines(step, g if step.kept is None else np.where(step.kept, g, 0.0))
        own = g
        if found is not None:
            own = np.where(found.taken, 0.0, g)
            center = center + found.value
            lost += found.cost + _U * np.abs(center)
            if found.maps_stay:
                lost += np.abs(np.where(found.taken, g, 0.0)) @ step.lost
            else:
                g = own
        center = center + own @ step.constant
        lost += _U * np.abs(center)
        floor += step.floor
        visit(step, own)
        if step.kept is not None:
            g = np.where(step.kept, g, 0.0)
        read = [(source, W.back(g)) for source, W in step.terms] + ([] if found is None else found.parts)
        edges += len(read)
        for source, back in read:
            if source.number in waiting:
                back = back + waiting[source.number][1]
                lost += _U * (np.abs(back) @ source.size)
            waiting[source.number] = (source, back)
    # `lost` has at most three sums over the entries of a step for every step, with lines four, and one per edge of the graph.
    return center, lost, floor, longest + edges + (6 if lines is None else 9) * visited + 8


def _bounds_back(step: _Step, G: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of G x over the exact values x of a step (module docstring).
    G is one float64 row per function. A bound that cannot be computed is
    infinite."""
    spread = np.zeros(G.shape[0])

    def visit(step, g):
        spread[:] += np.abs(g) @ step.width
    with np.errstate(over='ignore', invalid='ignore'):
        center, lost, floor, terms = _go_back([(step, G)], visit)
        total = np.nextafter(_raised(spread + lost, terms) + floor, np.inf)
        low, high = _add_dir(center, -total, -1.0), _add_dir(center, total, 1.0)
    unknown = ~(np.isfinite(low) & np.isfinite(high))
    return np.where(unknown, -np.inf, low), np.where(unknown, np.inf, high)


def _bounds(step: _Step, G: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """_bounds_back, and the better of it and what _IMPROVE gives."""
    low, high = _bounds_back(step, G)
    better = None if _IMPROVE is None else _IMPROVE(step, G, low, high)
    return (low, high) if better is None else (np.fmax(low, better[0]), np.fmin(high, better[1]))


def bounds_with_lines(step: _Step, G: np.ndarray, lines) -> np.ndarray:
    """Lower bounds of G x over the exact values x of a step, where the rows
    take lines of their own: lines(step, g) names them for a step and its
    coefficients (free_lines). They need not be better than _bounds_back. A
    bound that cannot be computed is -inf."""
    spread = np.zeros(G.shape[0])

    def visit(step, g):
        spread[:] += np.abs(g) @ step.width
    with np.errstate(over='ignore', invalid='ignore'):
        center, lost, floor, terms = _go_back([(step, G)], visit, lines)
        low = _add_dir(center, -np.nextafter(_raised(spread + lost, terms) + floor, np.inf), -1.0)
    return np.where(np.isfinite(low), low, -np.inf)


def _errors_back(seeds: Sequence[Tuple[_Step, np.ndarray]], middle: np.ndarray, visit) -> Tuple[np.ndarray, int]:
    """The functions of _go_back as middle + sum_n c_n e_n + rest over the
    errors e_n of all steps, |e_n| <= 1. visit(C) is called with the computed
    c of the errors of one step after the other, each within 2**-53 of its size.

    Returns:
        rest: Per row, a bound of the size of the rest.
        columns: How many c_n were computed.
    """
    rounding, columns = np.zeros(seeds[0][1].shape[0]), 0

    def each(step, g):
        nonlocal columns
        rounding[:] += np.abs(g) @ step.lost
        with_error = np.flatnonzero(step.error)
        if with_error.size:
            C = (g if with_error.size == step.dim else g[:, with_error]) * step.error[with_error]
            C = C[:, np.any(C, axis=0)]
            columns += C.shape[1]
            visit(C)
    center, lost, floor, terms = _go_back(seeds, each)
    rest = _raised(rounding + lost, terms) + floor
    return _add_dir(rest, np.maximum(_add_dir(center, -middle, 1.0), _add_dir(middle, -center, 1.0)), 1.0), columns


def _unit_rows(entries: np.ndarray, factor: np.ndarray, dim: int, first: int, rows: int) -> np.ndarray:
    """`rows` rows for `dim` entries: row first + i reads entries[i], times factor[i]."""
    G = np.zeros((rows, dim))
    G[first + np.arange(entries.size), entries] = factor
    return G


def _sum_and_difference(a: _Step, qa: np.ndarray, ra: np.ndarray, b: _Step, qb: np.ndarray, rb: np.ndarray,
                        L: np.ndarray, R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of -(x - q) (y - k) and of (x - q) (y - k), both >= 0, for every
    x of the entries L[c] and every y of R[c]. Shapes (C, I), (C, J), (C, I, J)."""
    C, I, J = L.shape[0], L.shape[1], R.shape[1]
    below, above = np.empty((C, I, J)), np.empty((C, I, J))
    batch = max(1, _BATCH_BYTES // (8 * max(a.widest, b.widest) * (I + J)))
    for start in range(0, C, batch):
        left, right = L[start:start + batch], R[start:start + batch]
        n = len(left)
        # Any factors near 1 / r and 1 / s do. As float64 numbers they are exact.
        fa, fb = (1.0 / np.where(r > 0.0, r, 1.0) for r in (ra[left], rb[right]))
        plus, minus = np.zeros((n, I, J)), np.zeros((n, I, J))
        size = np.zeros(n * (I + J))

        def visit(E):
            size[:] += np.abs(E).sum(axis=1)
            X, Y = E[:n * I].reshape(n, I, -1), E[n * I:].reshape(n, J, -1)
            for i in range(I):
                plus[:, i] += np.abs(X[:, i, None] + Y).sum(axis=2)
                minus[:, i] += np.abs(X[:, i, None] - Y).sum(axis=2)
        middle = np.concatenate([(fa * qa[left]).ravel(), (fb * qb[right]).ravel()])
        rest, columns = _errors_back([(a, _unit_rows(left.ravel(), fa.ravel(), a.dim, 0, n * (I + J))),
                                      (b, _unit_rows(right.ravel(), fb.ravel(), b.dim, n * I, n * (I + J)))],
                                     middle, visit)
        # The product in `middle`, and in every term the two factors.
        own = _add_dir(_add_dir(rest, _raised(2.0 * _U * np.abs(middle), 2), 1.0),
                       _raised(4.0 * _U * size, columns + 8), 1.0)
        own = _add_dir(own[:n * I].reshape(n, I, 1), own[n * I:].reshape(n, 1, J), 1.0)
        scale = _raised(0.25 / (fa[:, :, None] * fb[:, None, :]), 4)
        for total, out in ((minus, below), (plus, above)):
            total = _add_dir(_raised(total, columns + 8), own, 1.0)
            out[start:start + batch] = _mul_dir(_mul_dir(total, total, 1.0), scale, 1.0)
    return below, above


def _ellipsoids(a: _Step, q: np.ndarray, vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """For each vector of entries, the rows of `vectors` (V, K): S / sum w and
    sum w of the module docstring, a bound of the rest of each entry, and how
    many errors were summed."""
    V, K = vectors.shape
    S, weight, rest, columns = np.empty((V, K, K)), np.empty(V), np.empty((V, K)), 0
    batch = max(1, _BATCH_BYTES // (8 * a.widest * K))
    for start in range(0, V, batch):
        at = vectors[start:start + batch]
        n = len(at)
        matrix, total = np.zeros((n, K, K)), np.zeros(n)

        def visit(E):
            E = E.reshape(n, K, -1)
            w = np.sqrt(np.sum(E * E, axis=1)) + 2.0 ** -400            # any weight > 0 does
            total[:] += w.sum(axis=1)
            E = E / np.sqrt(w)[:, None]
            matrix[:] += np.matmul(E, E.swapaxes(1, 2))
        r, count = _errors_back([(a, _unit_rows(at.ravel(), np.ones(at.size), a.dim, 0, at.size))], q[at].ravel(), visit)
        S[start:start + batch], weight[start:start + batch] = matrix, _raised(total, count + 8)
        rest[start:start + batch], columns = r.reshape(n, K), max(columns, count)
    return S, weight, rest, columns


def product_rest(a: 'ImplicitStar', qa: np.ndarray, ra: np.ndarray, b: 'ImplicitStar', qb: np.ndarray, rb: np.ndarray,
                 L: np.ndarray, R: np.ndarray, each: Optional[list] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of sum_k (x_k - q_k) (y_k - k_k) for x_k the entries L[c, i, k] of
    a and y_k the entries R[c, j, k] of b (module docstring, Products).

    Args:
        qa, ra: A number q and a bound of |x - q| for every entry x of a.
        qb, rb: The same for b.
        L, R: Entries, of the shapes (C, I, K) and (C, J, K).
        each: A list that gets three bounds >= 0 of every product, of the
            shape (C, I, J, K): of its size, of minus it, and of it.

    Returns:
        (low, high) of the shape (C, I, J).
    """
    (C, I, K), J = L.shape, R.shape[1]
    box = _mul_dir(ra[L][:, :, None], rb[R][:, None], 1.0)                    # (C, I, J, K)
    low, high = box, box
    with np.errstate(all='ignore'):
        if _JOINT_PRODUCTS and K <= _PAIRS_UP_TO:
            pairs = _sum_and_difference(a._step, qa, ra, b._step, qb, rb, L.swapaxes(1, 2).reshape(C * K, I),
                                        R.swapaxes(1, 2).reshape(C * K, J))
            # fmin: a bound that is not a number says nothing.
            low, high = (np.fmin(box, side.reshape(C, K, I, J).transpose(0, 2, 3, 1)) for side in pairs)
        if each is not None:
            each += [box, low, high]
        low, high = (_raised(side.sum(axis=3), K) if K > 1 else side[:, :, :, 0] for side in (low, high))
        if _JOINT_PRODUCTS and K >= _ELLIPSOID_FROM:
            S, u, rest_a, m = _ellipsoids(a._step, qa, L.reshape(C * I, K))
            T, v, rest_b, n = _ellipsoids(b._step, qb, R.reshape(C * J, K))
            trace = np.matmul(S.reshape(C, I, K * K), T.reshape(C, J, K * K).swapaxes(1, 2))
            # Entry k, l of S is off by at most gamma sqrt(S_kk S_ll), and so for T: a sum over k, l of
            # gamma sqrt(S_kk S_ll T_kk T_ll) is gamma (sum_k sqrt(S_kk T_kk))^2.
            roots = [np.sqrt(np.diagonal(M, axis1=1, axis2=2)).reshape(C, -1, K) for M in (S, T)]
            off = 6.0 * _gamma(m + n + K * K + 64) * np.matmul(roots[0], roots[1].swapaxes(1, 2)) ** 2
            # Underflow adds less than 2^-1000 / K to an entry, and sum_kl |S_kl| <= K trace(S).
            traces = [1.0 + np.sum(root * root, axis=2) for root in roots]
            off = off + 2.0 ** -1000 * traces[0][:, :, None] * traces[1][:, None, :]
            size = _raised(np.sqrt(_raised((trace + off) * u.reshape(C, I, 1) * v.reshape(C, 1, J), 8)), 8)
            rest_a, rest_b = rest_a.reshape(C, I, 1, K), rest_b.reshape(C, 1, J, K)
            near = _add_dir(_mul_dir(rest_a, rb[R][:, None], 1.0),
                            _mul_dir(_add_dir(ra[L][:, :, None], rest_a, 1.0), rest_b, 1.0), 1.0)
            size = _add_dir(size, _raised(near.sum(axis=3), K), 1.0)
            low, high = np.fmin(low, size), np.fmin(high, size)
    return -low, high


class ImplicitStar:
    """A set of exact values of a network over a box of inputs, stored as the
    steps that compute it (module docstring).

    A bound is computed by a pass from the entries back to the input, which
    costs about as much as `dim` runs of the network, and is then kept.
    """

    def __init__(self, step: _Step):
        self._step = step

    @classmethod
    def from_box(cls, lb, ub) -> 'ImplicitStar':
        """The box [lb, ub].

        Raises:
            ValueError: The ends have different lengths, are not finite, or do
                not state a box.
        """
        lb = float64_copy('lb', lb, finite=True).reshape(-1)
        ub = float64_copy('ub', ub, finite=True).reshape(-1)
        if lb.size != ub.size:
            raise ValueError(f"lb has {lb.size} entries and ub has {ub.size}")
        refuse_unordered_bounds(lb, ub)
        center, half = outward_center_radius(lb, ub)
        return cls(_Step([], center, error=half, low=lb, high=ub))

    @classmethod
    def free(cls, low: np.ndarray, high: np.ndarray) -> 'ImplicitStar':
        """The box [low, high] of values that nothing ties to the input."""
        middle, half = outward_center_radius(low, high)
        return cls(_Step([], middle, half, None, low, high))

    @classmethod
    def combined(cls, parts: Sequence[Tuple['ImplicitStar', object]], constant: np.ndarray,
                 error: Optional[np.ndarray] = None) -> 'ImplicitStar':
        """All sum_j W_j x_j + constant + e with |e| <= error, over the common
        input: parts holds each x_j with its structured map W_j."""
        return cls(_Step([(s._step, W) for s, W in parts], constant, error))

    @property
    def dim(self) -> int:
        return self._step.dim

    def __repr__(self) -> str:
        return f"ImplicitStar(dim={self.dim})"

    def mapped(self, W, constant: Optional[np.ndarray] = None) -> 'ImplicitStar':
        """The image under x -> W x + constant for a structured map W."""
        return self.combined([(self, W)], np.zeros(W.shape[0]) if constant is None else constant)

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'ImplicitStar':
        """The image under x -> W x + b for a matrix W. The set keeps copies
        of W and b."""
        W, b = affine_operands(W, b, self.dim, finite=True)
        return self.mapped(GroupedMap(W[None].copy()), None if b is None else b.copy())

    def selected(self, rows: np.ndarray) -> 'ImplicitStar':
        """The entries x[rows]. An entry may be named several times."""
        rows = np.asarray(rows, dtype=np.intp).reshape(-1)
        if np.array_equal(rows, np.arange(self.dim)):
            return self
        return self.mapped(SelectMap(rows, self.dim))

    def scaled(self, factor: np.ndarray, offset: np.ndarray, factor_error: np.ndarray,
               offset_error: np.ndarray) -> 'ImplicitStar':
        """The image under x -> s x + t, entry by entry, for every s within
        factor_error of factor and every t within offset_error of offset."""
        error = _add_dir(_mul_dir(factor_error, self._step.size, 1.0), offset_error, 1.0)
        return self.combined([(self, DiagonalMap(factor))], offset, error if error.any() else None)

    def plus(self, other: 'ImplicitStar', sign: float = 1.0) -> 'ImplicitStar':
        """The sums x + sign y of the entries of both sets for one input."""
        if other.dim != self.dim:
            raise ValueError(f"the sum of sets of {self.dim} and {other.dim} entries")
        return self.combined([(self, identity(self.dim)), (other, DiagonalMap(np.full(self.dim, sign)))],
                             np.zeros(self.dim))

    @classmethod
    def stacked(cls, pieces: Sequence['ImplicitStar']) -> 'ImplicitStar':
        """The entries of every set, one set after the other."""
        ends = np.cumsum([0] + [s.dim for s in pieces])
        return cls.combined([(s, SelectMap(np.arange(s.dim), s.dim, start + np.arange(s.dim), ends[-1]))
                             for s, start in zip(pieces, ends)], np.zeros(ends[-1]))

    def within_band(self, error: np.ndarray, low: np.ndarray, high: np.ndarray,
                    sums: Optional[Tuple[np.ndarray, float]] = None) -> 'ImplicitStar':
        """All y with low <= y <= high and |y - x| <= error for a point x of
        this set, entry by entry. An entry whose error is not below half of its
        interval is a variable over the interval.

        `sums` holds entries of the shape (groups, n), none of them twice, and a
        number: the exact y of each group sum to it. Bounds use that, and the
        sets computed from this one keep it for this one."""
        s = self._step
        middle, half = outward_center_radius(low, high)
        error = np.asarray(error, dtype=np.float64).reshape(-1)
        tied = np.isfinite(error) & (error < half)
        error = np.where(tied, error, half)
        if s.kept is None and not s.error.any() and s.terms:      # an affine map: no step of its own
            terms, constant = s.terms, s.constant
        else:
            terms, constant = [(s, identity(s.dim))], np.zeros(s.dim)
        return ImplicitStar(_Step(terms, np.where(tied, constant, middle), error, tied, low, high,
                                  sums if _KNOWN_SUMS else None))

    def ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of every entry, two arrays of `dim` numbers."""
        s = self._step
        if s.estimate is None:
            batch = max(1, _BATCH_BYTES // (8 * s.widest))
            low, high = np.empty(s.dim), np.empty(s.dim)
            for start in range(0, s.dim, batch):
                at = np.arange(start, min(start + batch, s.dim))
                G = np.zeros((at.size, s.dim))
                G[np.arange(at.size), at] = 1.0
                low[at], high[at] = _bounds(s, G)
            s.estimate = low, high
            s.size = np.minimum(s.size, np.maximum(np.abs(low), np.abs(high)))
        low, high = s.estimate
        return (np.maximum(low, s.low), np.minimum(high, s.high)) if _CUT_TO_INTERVAL else (low, high)

    def bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """The same as ranges().

        Args:
            lp_solver: Not used. Every set type takes it; this one solves no LP.
        """
        return self.ranges()

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The same as ranges(): the bounds of this set need no LP."""
        return self.ranges()

    def function_bounds(self, C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of the linear functions C x, one per row of C."""
        C, _ = affine_operands(C, None, self.dim, finite=True)
        found: List[Tuple[np.ndarray, np.ndarray]] = []
        batch = max(1, _BATCH_BYTES // (8 * self._step.widest))
        for start in range(0, C.shape[0], batch):
            found.append(_bounds(self._step, C[start:start + batch]))
        return np.concatenate([f[0] for f in found]), np.concatenate([f[1] for f in found])


__all__ = ['ImplicitStar', 'product_rest', 'DiagonalMap', 'GroupedMap', 'SelectMap', 'identity']
