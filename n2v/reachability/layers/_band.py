"""
The band around an affine map: how the star rules enclose a smooth function
of their inputs under smooth_method 'band'.

Around the middle of the ranges of its inputs, a smooth function is an affine
map of the inputs plus a rest that is of second order in the widths of the
ranges. With R a bound of the rest over the ranges, the result is

    y = W x + b + R e,    e in [-1, 1],

one new predicate variable e per entry. The affine part stays over the
variables of the inputs, so what ties two entries of y to each other and to
the inputs is kept up to first order. The entry also lies in the interval
[low, high] that the function has over the ranges alone. Where the interval
estimate of the affine form leaves that interval by more than a tenth of its
width (_CUT), a row cuts it, and where R is no smaller than half the interval,
the entry is a variable over the interval. So an entry is hardly wider than
the interval, which is what the rules that return a box give.

Elementwise function (curve_band)
    Two parallel lines around the graph over [l, u], with the slope of the
    chord.

Product (entry_product_band, product_band)
    With x in q -+ r and y in k -+ s,
        x y = q y + k x - q k + (x - q) (y - k),
    and the last term is at most r s in size. A matrix product adds the affine
    parts and the rests over the contraction index. For an ImplicitStar the last
    term is bounded with what ties x to y (implicit_star.product_rest). It need
    not be the same on both sides then, and its middle goes into the constant.

Softmax (softmax_band)
    Per entry the better of two forms, for a point s = c + t of the logit box
    around its middle c, with A the softmax and J_ik = A_i ([i = k] - A_k):

    Mean value: A_i(s) = A_i(c) + sum_k J_ik t_k with J_ik a mean over the
    segment from c to s, which lies in the box. Each A_i lies in its range over
    the box, which bounds J_ik by [J-, J+]. The affine map uses the middle of
    these bounds, and the rest is at most the sum of their half widths times
    the half widths h of the logits.

    Second order: A_i(s) = A_i(c) + sum_k J_ik(c) t_k + R_i, and at some point
    of the segment, with m = sum_k A_k t_k,
        2 R_i = A_i ((t_i - m)^2 - sum_k A_k (t_k - m)^2).
    So 2 R_i is at least -A_i V and at most A_i D_i^2, where V bounds the
    variance and D_i bounds |t_i - m| = |sum_k A_k (t_i - t_k)|. Which rest is
    smaller depends on the box, so each entry takes its own.

Floating point. Star.affine_map bounds the rounding of the affine part,
together with the rounding radii of the inputs, in the radius of its result,
and band_star adds that radius to R. Every other number here is computed with
directed rounding or covered by a bound of its error, which goes into R too.

Every function here takes a Star or an ImplicitStar. The affine part is named
by its structure (n2v.sets.structured_maps). A Star multiplies its generators
with the matrix of it, an ImplicitStar stores it. The entries of an
ImplicitStar with a bound of the rest are ImplicitStar.within_band, which also
takes that the values of a softmax sum to 1.
"""

from typing import Optional, Tuple, Union

import numpy as np

from n2v.errors import UnsupportedError
from n2v.reachability.layers._join import over_one_system
from n2v.reachability.rule import RuleOptions
from n2v.sets import ImplicitStar, Star
from n2v.sets._rounding import widened
from n2v.sets.structured_maps import DiagonalMap, GroupedMap, identity
from n2v.sets import implicit_star
from n2v.sets.free_lines import CurveRest, ProductRest
from n2v.sets.implicit_star import product_rest
from n2v.utils.lpsolver import _bound_lp_solver, _outward_lp_ranges
from n2v.utils.ns_certificate import _add_dir, _mul_dir, outward_center_radius
from n2v.utils.predicate_cone import append_rows

# An entry whose interval is narrower than this gets no variable of its own:
# it is its middle, with the half width in the rounding radius. A variable
# this narrow is below what the LP solvers resolve.
_NARROW = 1e-12

# A row that cuts an entry to its interval is added only where the affine form
# leaves the interval by more than this share of its width. For a small set
# nearly every entry leaves it by a sliver. Those rows do not tighten the LP
# bounds of the output (measured on transformer blocks), and with a variable
# per entry they were most of the memory of a run.
_CUT = 0.1


AnyStar = Union[Star, ImplicitStar]


def mapped(s: AnyStar, W, b: Optional[np.ndarray] = None) -> AnyStar:
    """The image of a star under x -> W x + b for a structured map W."""
    return s.mapped(W, b) if isinstance(s, ImplicitStar) else s.affine_map(W.dense(), b)


def _sum_of_maps(sa: AnyStar, A, sb: AnyStar, B, b: np.ndarray) -> AnyStar:
    """A x + B y + b for x in sa and y in sb, with structured maps A and B."""
    if isinstance(sa, ImplicitStar):
        return ImplicitStar.combined([(sa, A), (sb, B)], b)
    return _stacked(sa, sb).affine_map(np.hstack([A.dense(), B.dense()]), b)


def band_star(line: AnyStar, error: np.ndarray, low: np.ndarray, high: np.ndarray,
              sums: Optional[Tuple[np.ndarray, float]] = None) -> AnyStar:
    """The star of all y with low <= y <= high and |y - x| <= error, entry by
    entry, for a point x of the set that `line` stands for.

    An entry is the stored value of `line` plus a new variable in [-r, r],
    with r the error plus the rounding radius of the entry. So the radius does
    not travel on: an affine map adds up radii as if they were independent
    of each other in the worst way, and over a few layers of a transformer
    that grows without limit, while variables cancel. A row cuts the entry at
    an end of [low, high] that its interval estimate passes by more than _CUT
    times the width of that interval. An entry
    whose interval is no wider than _NARROW, or whose r is below that share of
    it, gets no variable: the width goes to the rounding radius.

    Args:
        line: The affine part, one entry per entry of the result.
        error: At least the distance of the exact value from the exact
            affine part, entry by entry. An entry that is not finite is a
            variable over [low, high] of its own.
        low, high: Finite bounds of the exact value.
        sums: Groups of entries and the number that the exact values of each
            sum to (ImplicitStar.within_band). A Star does not use it.
    """
    if isinstance(line, ImplicitStar):
        return line.within_band(error, low, high, sums)
    m, n = line.dim, line.num_generators
    rest = _add_dir(np.asarray(error, dtype=np.float64).reshape(-1), line.rounding_radius.reshape(-1), 1.0)
    middle, half = outward_center_radius(low, high)
    point = half <= _NARROW
    alone = ~point & ~(np.isfinite(rest) & (rest < half))
    tied = ~point & ~alone
    thin = tied & (rest <= _NARROW * half)
    free = np.flatnonzero(alone | (tied & ~thin))
    k = free.size
    V = np.zeros((m, n + 1 + k))
    V[tied, :n + 1] = line.V[tied]
    V[~tied, 0] = middle[~tied]
    V[free, n + 1 + np.arange(k)] = np.where(alone, half, rest)[free]
    radius = np.where(point, half, np.where(thin, rest, 0.0))
    lb = np.full(n, -np.inf) if line.predicate_lb is None else np.asarray(line.predicate_lb).reshape(-1)
    ub = np.full(n, np.inf) if line.predicate_ub is None else np.asarray(line.predicate_ub).reshape(-1)
    lb, ub = np.concatenate([lb, -np.ones(k)]).reshape(-1, 1), np.concatenate([ub, np.ones(k)]).reshape(-1, 1)
    d = np.asarray(line.d, dtype=np.float64).reshape(-1, 1)
    C = np.hstack([np.asarray(line.C, dtype=np.float64).reshape(d.size, n), np.zeros((d.size, k))])
    star = Star._trusted(V, C, d, lb, ub, rounding_radius=radius)
    least, most = (np.asarray(end).reshape(-1) for end in star._stored_estimate())
    slack = _CUT * (high - low)
    above = np.flatnonzero(tied & ~(most <= high + slack))
    below = np.flatnonzero(tied & ~(least >= low - slack))
    rows = np.vstack([V[above, 1:], -V[below, 1:]])
    rhs = np.concatenate([_add_dir(_add_dir(high[above], -V[above, 0], 1.0), radius[above], 1.0),
                          _add_dir(_add_dir(V[below, 0], -low[below], 1.0), radius[below], 1.0)])
    # A caller can know tighter ends than the star, so the rows are shared ones.
    C = append_rows(np.vstack([C, rows]), line, local=False)
    return Star._trusted(V, C, np.vstack([d, rhs.reshape(-1, 1)]), lb, ub, rounding_radius=radius)


def finite_ranges(star: AnyStar, options: RuleOptions) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Bounds of the exact entries of a star, or None where one is not
    finite: the interval estimate, with options.ranges 'lp' cut to a pair of
    LPs per entry, padded outward. For an ImplicitStar the bounds of its
    backward pass, which are finite."""
    if isinstance(star, ImplicitStar):
        if options.ranges != 'estimate':
            raise UnsupportedError(f"ranges={options.ranges!r}: an ImplicitStar has no variables for an LP")
        return star.ranges()
    if options.ranges not in ('estimate', 'lp'):
        raise ValueError(f"unknown ranges {options.ranges!r}: the band reads 'estimate' or 'lp'")
    radius = star.rounding_radius
    lo, hi = (np.asarray(end).reshape(-1) for end in widened(*star._stored_estimate(), radius))
    if options.ranges == 'lp':
        stored = star._stored_ranges(lp_solver=_bound_lp_solver(options.lp_solver))
        l, u = (np.asarray(end).reshape(-1) for end in widened(*_outward_lp_ranges(*stored, star.V), radius))
        lo, hi = np.maximum(lo, l), np.minimum(hi, u)
    return (lo, hi) if np.all(np.isfinite(lo) & np.isfinite(hi)) else None


def _stacked(sa: Star, sb: Star) -> Star:
    """The entries of sa followed by those of sb, over one predicate system
    (over_one_system)."""
    a, b = over_one_system(sa, sb)
    return Star._trusted(np.vstack([a.V, b.V]), a.C, a.d, a.predicate_lb, a.predicate_ub,
                         rounding_radius=np.concatenate([a.rounding_radius.reshape(-1),
                                                         b.rounding_radius.reshape(-1)]))


def entry_product_band(sa: AnyStar, sb: AnyStar, ranges: Tuple[np.ndarray, ...], within=None, sums=None) -> AnyStar:
    """The product of two stars of one dimension, entry by entry.

    Args:
        ranges: Finite bounds of the exact entries of sa (low, high) and of
            sb (low, high).
        within: Bounds of the exact products that the caller knows, or None.
        sums: Sums of the exact products that the caller knows (band_star).
    """
    a, b, c, d = (np.asarray(end, dtype=np.float64).reshape(-1) for end in ranges)
    (q, r), (k, s) = outward_center_radius(a, b), outward_center_radius(c, d)
    ends = [(a, c), (a, d), (b, c), (b, d)]
    low = np.min([_mul_dir(x, y, -1.0) for x, y in ends], axis=0)
    high = np.max([_mul_dir(x, y, 1.0) for x, y in ends], axis=0)
    if within is not None:
        low, high = np.maximum(low, within[0]), np.minimum(high, within[1])
    middle = _mul_dir(q, k, -1.0), _mul_dir(q, k, 1.0)
    if isinstance(sa, ImplicitStar):
        each = np.arange(sa.dim).reshape(-1, 1, 1)
        rest, constant, error = _product_rest(sa, q, r, sb, k, s, each, each, middle)
    else:
        constant, off = outward_center_radius(*middle)
        rest, constant, error = None, -constant, _add_dir(_mul_dir(r, s, 1.0), off, 1.0)
    return _with_rest(band_star(_sum_of_maps(sa, DiagonalMap(k), sb, DiagonalMap(q), constant), error, low, high, sums), rest)


def _with_rest(star: AnyStar, rest) -> AnyStar:
    """The same set, whose entries may also take lines of their own (free_lines)."""
    if rest is not None:
        star._step.rest = rest
    return star


def _product_rest(sa: ImplicitStar, q, r, sb: ImplicitStar, k, s, L: np.ndarray, R: np.ndarray, middle):
    """What lines of one's own need, or None, and middle and half width of the
    rest of sums of products (product_rest) less their `middle`."""
    keep = [] if implicit_star._IMPROVE is not None and L.shape[2] <= implicit_star._PAIRS_UP_TO else None
    low, high = product_rest(sa, q, r, sb, k, s, L, R, keep)
    shape = low.shape
    rest = None if keep is None else ProductRest(sa._step, sb._step, L, R, q[L], r[L], k[R], s[R], *keep, low, high,
                                                 [end.reshape(shape) for end in middle])
    return (rest, *_middle_and_error((low, high), middle))


def _middle_and_error(rest: Tuple[np.ndarray, np.ndarray], product: Tuple[np.ndarray, np.ndarray]
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Middle and half width of rest - product, for bounds of both."""
    return outward_center_radius(_add_dir(rest[0].reshape(-1), -product[1].reshape(-1), -1.0),
                                 _add_dir(rest[1].reshape(-1), -product[0].reshape(-1), 1.0))


def curve_band(star: AnyStar, f, lo: np.ndarray, hi: np.ndarray) -> AnyStar:
    """f of each entry of a star, for a _curve.SmoothFunction: the first line
    below the graph and the first one above it have the slope of the chord.
    lo, hi are finite bounds of the exact entries."""
    lines = f.lines(lo, hi)
    (slope, below, _), (other, above, _) = lines.lower[0], lines.upper[0]
    if not np.array_equal(slope, other):
        raise ValueError("the first two lines around the graph are not parallel")
    middle, gap = outward_center_radius(below, above)
    keep = isinstance(star, ImplicitStar) and implicit_star._IMPROVE is not None
    return _with_rest(band_star(mapped(star, DiagonalMap(slope), middle), gap, lines.low, lines.high),
                      CurveRest(star._step, f.support, lo, hi) if keep else None)


def _shifted(star: AnyStar, c: np.ndarray) -> AnyStar:
    """The star of x - c. An ImplicitStar stores c. In a Star each stored difference is off by at most 2**-53 of
    its size, which the rounding radius takes."""
    if isinstance(star, ImplicitStar):
        return star.mapped(identity(star.dim), -c)
    V = star.V.copy()
    V[:, 0] = V[:, 0] - c
    return Star._trusted(V, star.C, star.d, star.predicate_lb, star.predicate_ub, rounding_radius=_add_dir(
        star.rounding_radius.reshape(-1), _mul_dir(np.abs(V[:, 0]), 2.0 ** -53, 1.0), 1.0))


def _mean_value_band(star: AnyStar, at: np.ndarray, M: np.ndarray, D: np.ndarray, c: np.ndarray,
                     h: np.ndarray, value: Tuple[np.ndarray, np.ndarray], low: np.ndarray,
                     high: np.ndarray, total: Optional[float] = None) -> AnyStar:
    """The band of a function of each group of entries (the rows of `at`)
    whose Jacobian lies in M -+ D over the box c -+ h, with `value` bounds of
    the function at c. `total` is the sum of its exact values, where known."""
    groups = at[:, None, :]
    W = GroupedMap(M, groups, groups, shape=(star.dim, star.dim))
    middle, off = outward_center_radius(*(end.reshape(-1) for end in value))
    error = np.zeros(star.dim)
    error[at] = _row_sums(D, h[at])
    return band_star(mapped(_shifted(star, c), W, middle), _add_dir(error, off, 1.0), low.reshape(-1), high.reshape(-1),
                     None if total is None else (at, total))


def product_band(sa: AnyStar, sb: AnyStar, left: Tuple[int, ...], right: Tuple[int, ...],
                 ranges: Tuple[np.ndarray, ...], low: np.ndarray, high: np.ndarray,
                 interval_product) -> AnyStar:
    """The matrix product of two stars of the tensor shapes left and right.

    Args:
        ranges: Finite bounds of the exact entries of sa (low, high) and of
            sb (low, high).
        low, high: The interval product over those ranges.
        interval_product: Outward rounded product of two interval matrices.
    """
    q, r = outward_center_radius(ranges[0].reshape(left), ranges[1].reshape(left))
    k, s = outward_center_radius(ranges[2].reshape(right), ranges[3].reshape(right))
    batch = np.broadcast_shapes(left[:-2], right[:-2])
    rows, inner, columns = left[-2], left[-1], right[-1]

    def matrices(v, tail):
        return np.broadcast_to(v, batch + tail).reshape((-1,) + tail)
    # Entry (i, j) of a product is row i of the left matrix times the middle
    # of column j on the right, plus column j on the right times the middle of
    # row i on the left.
    out = np.arange(low.size).reshape(-1, rows, columns)
    from_left = GroupedMap(matrices(k, (inner, columns)).swapaxes(1, 2), out,
                           matrices(np.arange(sa.dim).reshape(left), (rows, inner)), shape=(low.size, sa.dim))
    from_right = GroupedMap(matrices(q, (rows, inner)), out.swapaxes(1, 2),
                            matrices(np.arange(sb.dim).reshape(right), (inner, columns)).swapaxes(1, 2),
                            shape=(low.size, sb.dim))
    middle = interval_product(q, q, k, k)
    if isinstance(sa, ImplicitStar):
        rest, constant, error = _product_rest(sa, q.reshape(-1), r.reshape(-1), sb, k.reshape(-1), s.reshape(-1),
                                              from_left.columns, from_right.columns, middle)
    else:
        constant, off = outward_center_radius(*(end.reshape(-1) for end in middle))
        rest, constant, error = None, -constant, _add_dir(interval_product(r, r, s, s)[1].reshape(-1), off, 1.0)
    return _with_rest(band_star(_sum_of_maps(sa, from_left, sb, from_right, constant), error, low, high), rest)


def softmax_band(star: AnyStar, shape: Tuple[int, ...], axis: int, lo: np.ndarray, hi: np.ndarray,
                 low: np.ndarray, high: np.ndarray, softmax_bounds) -> AnyStar:
    """The softmax along `axis` of a star of logits of the tensor shape `shape`.

    Args:
        lo, hi: Finite bounds of the exact logits.
        low, high: The bounds of the softmax over them.
        softmax_bounds: Outward rounded bounds of the softmax of a logit box.
    """
    def groups(v):
        return np.moveaxis(v.reshape(shape), axis, -1).reshape(-1, shape[axis])
    at = groups(np.arange(star.dim))
    c, h = outward_center_radius(lo, hi)
    al, au = groups(low), groups(high)
    value = [groups(end) for end in softmax_bounds(c.reshape(shape), c.reshape(shape), axis=axis)]
    M, D = _softmax_slopes(al, au)
    M_at_c, D_at_c = _softmax_slopes(*value)
    least, most = _softmax_rest(al, au, h[at])
    rest = _add_dir(_row_sums(D_at_c, h[at]), 0.5 * _add_dir(most, -least, 1.0), 1.0)
    second = rest < _row_sums(D, h[at])
    value = (np.where(second, _add_dir(value[0], least, -1.0), value[0]),
             np.where(second, _add_dir(value[1], most, 1.0), value[1]))
    M, D = (np.where(second[:, :, None], new, old) for new, old in ((M_at_c, M), (D_at_c, D)))
    # The values are in the order of the groups, the entries of the star in that of the tensor.
    ordered = [np.empty(star.dim) for _ in value]
    for end, given in zip(ordered, value):
        end[at] = given
    return _mean_value_band(star, at, M, D, c, h, ordered, low, high, total=1.0)


def _softmax_slopes(al: np.ndarray, au: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Middle and half width of the Jacobian of a softmax whose values lie in
    [al, au], per group: -A_i A_k off the diagonal, A_i (1 - A_i) on it."""
    j_low = -_mul_dir(au[:, :, None], au[:, None, :], 1.0)
    j_high = -_mul_dir(al[:, :, None], al[:, None, :], -1.0)
    ends = (_mul_dir(al, _add_dir(1.0, -al, -1.0), -1.0), _mul_dir(au, _add_dir(1.0, -au, -1.0), -1.0))
    tops = (_mul_dir(al, _add_dir(1.0, -al, 1.0), 1.0), _mul_dir(au, _add_dir(1.0, -au, 1.0), 1.0))
    e = np.arange(al.shape[1])
    j_low[:, e, e] = np.maximum(np.minimum(*ends), 0.0)
    j_high[:, e, e] = np.where((al <= 0.5) & (au >= 0.5), 0.25, np.maximum(*tops))
    return outward_center_radius(j_low, j_high)


def _row_sums(D: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Upper bounds of sum_k D[b, i, k] h[b, k], for numbers >= 0."""
    steps, total = _mul_dir(D, h[:, None, :], 1.0), np.zeros(D.shape[:2])
    for k in range(D.shape[2]):
        total = _add_dir(total, steps[:, :, k], 1.0)
    return total


def _softmax_rest(al: np.ndarray, au: np.ndarray, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of R_i of the module docstring, for logits within h of the point
    of the expansion and values in [al, au], per group."""
    B, n = al.shape
    e = np.arange(n)
    # |t_i - m| <= (1 - A_i) h_i + sum_{k != i} A_k h_k, and <= h_i + max h.
    weights = np.repeat(au[:, None, :], n, axis=1)
    weights[:, e, e] = _add_dir(1.0, -al, 1.0)
    most = np.minimum(_row_sums(weights, h), _add_dir(h, h.max(axis=1, keepdims=True), 1.0))
    # The variance is at most sum_k A_k (t_k - a)^2 for every a: a = 0, and a = t_i for each i.
    square = _mul_dir(h, h, 1.0)
    apart = _add_dir(h[:, :, None], h[:, None, :], 1.0)
    apart[:, e, e] = 0.0
    around = np.concatenate([_row_sums(au[:, None, :], square), _row_sums(_mul_dir(apart, apart, 1.0), au),
                             square.max(axis=1, keepdims=True)], axis=1)
    return (-0.5 * _mul_dir(au, around.min(axis=1, keepdims=True), 1.0),
            0.5 * _mul_dir(au, _mul_dir(most, most, 1.0), 1.0))
