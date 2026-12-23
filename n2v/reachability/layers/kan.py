"""
The rules of a KAN layer, y_q = sum_p phi_{q,p}(x_p).

A KAN layer has one nonlinear function per edge. Two facts make star sets work
well for it. All edges that leave input p read the same number x_p and have
their pieces between the same knots, so cutting the star at the knots of x_p
resolves all of them together: the number of stars depends on the input width
and the grid, never on the output width. And the sum over the edges is an
affine map, which a star follows exactly.

A layer of spline order 1 without base branch is piecewise linear and has the
layer word PiecewiseLinearKAN. Its exact rule cuts the star at the knots, and
in each cell every edge is affine. Every other layer has the word KANLinear
and an approximate rule only: each edge is held between two parallel lines
over the range of its input. With the option kan_split the star is cut at the
knots first, which gives more stars and a tighter union.

Rounding. The pieces of the splines are computed in float64, and every bound
of an edge is widened by an allowance for that (`_allowance`). What the set
arithmetic rounds goes into the rounding radius, as in the rule of a Linear
layer. A range from an LP is moved outward by its safety margin and can then
end just behind a knot. Such an overhang is not worth a star of its own: the
line of the neighbouring cell is used there, and its error is added
(`_settled`).

A layer acts on the last axis of its input, as a Linear does.

Reference: Wooding and Johnson, "Formal Verification of Kolmogorov-Arnold
Networks", ICLR 2027.
"""

from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from n2v.errors import UnsupportedError
from n2v.nn.kan import KANLinear
from n2v.nn.kan_bounds import EdgeFunctions
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.nn.layer_ops.linear_reach import _refuse_rows
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, ImageStar, ImageZono, Star, Zono
from n2v.utils.ns_certificate import _add_dir

# The largest number of stars that kan_split makes of one star when
# kan_max_stars is not given.
DEFAULT_MAX_STARS = 4096
# kan_tighten=None adds rows for each relaxed edge up to this many edges.
TIGHTEN_LIMIT = 256
# How far a range may reach behind a knot, relative to 1 + |knot|, and still
# be counted to the cell before it. An LP bound is moved outward by 1e-7.
_OVERHANG = 1e-6
_EPS = float(np.finfo(np.float64).eps)


class _Leaf(NamedTuple):
    """A star with the range [lo, hi] of each input, and how far an input can
    lie outside that range."""
    star: Star
    lo: np.ndarray
    hi: np.ndarray
    over: np.ndarray


class _Edges(NamedTuple):
    """slope x + off_lo <= phi(x) <= slope x + off_hi and lo <= phi(x) <= hi
    for every edge, (outputs, inputs). An edge with off_lo == off_hi is taken
    as affine, and `error` is how far it can be from that line."""
    slope: np.ndarray
    off_lo: np.ndarray
    off_hi: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    error: np.ndarray


# ------------------------------------------------------------------ the edges

def _allowance(layer: KANLinear, size: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """For each edge, more than the float64 evaluation of its pieces and of
    the line `slope x + offset` can be off for |x| <= size.

    The Taylor coefficients of a piece, times the powers of the cell width,
    add up to about 3^k times the largest spline weight at most."""
    k = layer.spline_order
    weights = np.abs(layer.spline_weight.detach().cpu().double().numpy()).max(axis=-1)
    knots = layer.grid.detach().cpu().double().numpy()
    reach = size + np.diff(knots, axis=1).max(axis=1)
    total = 3.0 ** k * weights + np.abs(slope) * reach
    if layer.base_weight is not None:
        total = total + np.abs(layer.base_weight.detach().cpu().double().numpy()) * (1.0 + size)
    return 64.0 * (k + 1) * _EPS * total + 2.0 ** -1060


def _relaxed(layer: KANLinear, edges: EdgeFunctions, leaves: List[_Leaf]) -> List[_Edges]:
    """The lines of every edge on every leaf, in one vectorized pass."""
    lo = np.array([leaf.lo for leaf in leaves])
    hi = np.array([leaf.hi for leaf in leaves])
    over = np.array([leaf.over for leaf in leaves])
    r = edges.relax(lo, hi)
    size = np.maximum(np.abs(lo), np.abs(hi)) + over
    error = np.array([_allowance(layer, s, a) for s, a in zip(size, r.slope)])
    if over.any():
        # Behind the range the edge leaves its line by at most
        # (|phi'| + |slope|) times the overhang.
        steepest = np.max(np.abs(edges.derivative_range(lo - over, hi + over)), axis=0)
        error = error + (steepest + np.abs(r.slope)) * over[:, None, :] * (1.0 + 1e-6)
    curved = r.off_lo != r.off_hi
    out = []
    for i in range(len(leaves)):
        wide = np.where(curved[i], error[i], 0.0)
        out.append(_Edges(
            r.slope[i], _add_dir(r.off_lo[i], -wide, -1.0) if wide.any() else r.off_lo[i],
            _add_dir(r.off_hi[i], wide, 1.0) if wide.any() else r.off_hi[i],
            _add_dir(r.lo[i], -error[i], -1.0), _add_dir(r.hi[i], error[i], 1.0),
            np.where(curved[i], 0.0, error[i])))
    return out


def _sum(values: np.ndarray, direction: float) -> np.ndarray:
    """The sum over the last axis, rounded up (+1) or down (-1)."""
    slack = 4.0 * (values.shape[-1] + 1) * _EPS * np.abs(values).sum(axis=-1)
    return _add_dir(values.sum(axis=-1), direction * slack, direction)


def _check(layer: KANLinear, sets: List, node: NodeInputs, rule: str) -> None:
    for s in sets:
        if isinstance(s, (ImageStar, ImageZono)):
            raise UnsupportedError(
                f"{rule} does not answer a KANLinear on an {type(s).__name__}. Put a Flatten in front of the layer")
        if s.dim != layer.in_features:
            raise ValueError(f"The KANLinear takes {layer.in_features} entries, and the set has {s.dim}")
    _refuse_rows(sets, node, layer.in_features, layer.out_features, rule)
    record_layer_neurons(sets)


# ------------------------------------------------------------------ the ranges

def _constraints_are_redundant(star: Star) -> bool:
    """Whether the predicate box alone implies C a <= d up to rounding. The
    interval bounds are then as good as an LP. It only saves LPs."""
    if star.C.size == 0:
        return True
    top = np.maximum(star.C, 0) @ star.predicate_ub + np.minimum(star.C, 0) @ star.predicate_lb
    return bool(np.all(top <= star.d + 1e-12 * (1.0 + np.abs(star.d))))


def _ranges(star: Star, edges: EdgeFunctions, options: RuleOptions,
            known: Optional[Tuple] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of every input. LPs run only where a tighter range can change
    the result: an input whose edges are all affine over the estimate needs
    none."""
    lo, hi = star.estimate_bounds()
    if known is not None:
        lo = np.maximum(lo, np.asarray(known[0], dtype=np.float64).reshape(-1))
        hi = np.minimum(hi, np.asarray(known[1], dtype=np.float64).reshape(-1))
        hi = np.maximum(lo, hi)
    if _constraints_are_redundant(star):
        return lo, hi
    if edges.is_piecewise_affine:
        pieces = edges.pieces(lo[None], hi[None])
        index = np.flatnonzero(np.bincount(pieces.p, minlength=edges.n_in) > 1)
    else:
        index = np.flatnonzero(hi > lo)
    if len(index):
        part = Star._trusted(star.V[index], star.C, star.d, star.predicate_lb, star.predicate_ub,
                             rounding_radius=star.rounding_radius[index])
        low, high = part.bounds(lp_solver=options.lp_solver)
        lo[index], hi[index] = np.maximum(lo[index], low), np.minimum(hi[index], high)
        hi = np.maximum(lo, hi)
    return lo, hi


def _settled(edges: EdgeFunctions, lo: np.ndarray, hi: np.ndarray,
             over: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ranges without a short end behind a knot, and the length of what
    was cut off."""
    a, b = lo.copy(), hi.copy()
    for p, t in enumerate(edges.knots):
        near = _OVERHANG * (1.0 + np.abs(t))
        near = np.minimum(near, 1e-3 * np.diff(t).min())
        i = int(np.searchsorted(t, a[p], side='right'))
        if i < len(t) and t[i] - a[p] <= near[i] and t[i] < b[p]:
            a[p] = t[i]
        i = int(np.searchsorted(t, b[p], side='left')) - 1
        if i >= 0 and b[p] - t[i] <= near[i] and t[i] > a[p]:
            b[p] = t[i]
    cut = np.maximum(a - lo, hi - b) * (1.0 + 4.0 * _EPS)
    return a, b, cut if over is None else np.maximum(cut, over)


# ------------------------------------------------------------------ the cuts

def _split(first: _Leaf, edges: EdgeFunctions, options: RuleOptions, exact: bool) -> List[_Leaf]:
    """The star cut at the knots of one input after another.

    The ranges of the later inputs are computed again after a cut, since the
    inputs of a deeper layer depend on each other. Every point of the star is
    in one of the leaves."""
    cap = options.kan_max_stars
    if cap is None and not exact:
        cap = DEFAULT_MAX_STARS
    leaves = [first]
    for p in range(edges.n_in):
        done = []
        for number, leaf in enumerate(leaves):
            star, lo, hi, over = leaf
            pieces = edges.pieces(lo[None], hi[None])
            mine = np.flatnonzero(pieces.p == p)
            if cap is not None and len(done) + len(mine) + len(leaves) - number - 1 > cap:
                if exact:
                    raise RuntimeError(
                        f"The exact image of this KAN layer needs more than kan_max_stars={cap} stars "
                        f"(input {p + 1} of {edges.n_in}). Raise kan_max_stars, or use method='approx' "
                        f"with kan_split=True, which keeps to the number")
                done.append(leaf)
                continue
            if len(mine) == 1:
                done.append(leaf)
                continue
            for i in mine:
                a, b = float(pieces.a[i]), float(pieces.b[i])
                cut = _restricted(star, p, a if a > lo[p] else None, b if b < hi[p] else None)
                low, high, out = lo.copy(), hi.copy(), over.copy()
                low[p], high[p] = a, b
                if p + 1 < edges.n_in and not _constraints_are_redundant(cut):
                    # The entries up to p keep their cells.
                    new_low, new_high = _ranges(cut, edges, options)
                    new_low, new_high, new_out = _settled(edges, np.maximum(lo - over, new_low),
                                                          np.minimum(hi + over, new_high))
                    rest = np.arange(edges.n_in) > p
                    ordered = rest & (new_low <= new_high)
                    low[ordered], high[ordered] = new_low[ordered], new_high[ordered]
                    out[ordered] = new_out[ordered]
                done.append(_Leaf(cut, low, high, out))
        leaves = done
    return leaves


def _restricted(star: Star, p: int, a: Optional[float], b: Optional[float]) -> Star:
    """The star cut by a <= x_p <= b; None leaves out a side."""
    unit = np.zeros((1, star.dim))
    unit[0, p] = 1.0
    rows, sides = [], []
    if b is not None:
        rows.append(unit)
        sides.append(b)
    if a is not None:
        rows.append(-unit)
        sides.append(-a)
    out = star.intersect_half_space(np.vstack(rows), np.array(sides))
    # Where x_p = c + r a_j reads one variable, as for every input box, the cut
    # also narrows the bounds of that variable. The interval bounds then stay
    # exact, and the first layer needs no LP.
    entries = np.flatnonzero(star.V[p, 1:])
    if len(entries) == 1:
        j, c, r = entries[0], star.V[p, 0], star.V[p, 1 + entries[0]]
        radius = star.rounding_radius[p]
        ends = []
        for side, sign in ((a, -1.0), (b, 1.0)):
            if side is None:
                ends.append(sign * np.inf)
                continue
            slack = 8.0 * _EPS * (abs(side) + abs(c) + radius)
            ends.append(side + sign * (radius + slack) - c)
        low, high = sorted(end / r for end in ends)
        with np.errstate(invalid='ignore'):
            low, high = low - 4.0 * _EPS * abs(low), high + 4.0 * _EPS * abs(high)
        plb, pub = star.predicate_lb.copy(), star.predicate_ub.copy()
        if np.isfinite(low):
            plb[j, 0] = max(plb[j, 0], low)
        if np.isfinite(high):
            pub[j, 0] = min(pub[j, 0], high)
        if plb[j, 0] <= pub[j, 0]:
            out = Star._trusted(out.V, out.C, out.d, plb, pub, rounding_radius=out.rounding_radius)
    return out


# ------------------------------------------------------------------ the image

def _image(star: Star, r: _Edges, tighten: Optional[bool]) -> Star:
    """The output star of one leaf.

    An affine edge joins the affine map. A relaxed edge adds a new variable
    delta = phi(x) - slope x in [off_lo, off_hi]."""
    relaxed = r.off_lo != r.off_hi
    fixed = np.where(relaxed, 0.0, r.off_lo)
    mapped = star.affine_map(r.slope, fixed.sum(axis=1))
    lost = _add_dir(_sum(r.error, 1.0), 4.0 * (fixed.shape[1] + 1) * _EPS * np.abs(fixed).sum(axis=1), 1.0)
    radius = _add_dir(mapped.rounding_radius, lost, 1.0)
    if not relaxed.any():
        return Star._trusted(mapped.V, mapped.C, mapped.d, mapped.predicate_lb, mapped.predicate_ub,
                             rounding_radius=radius)

    per_edge = int(relaxed.sum()) <= TIGHTEN_LIMIT if tighten is None else tighten
    if per_edge:
        q, p = np.nonzero(relaxed)
        lo, hi = r.off_lo[q, p], r.off_hi[q, p]
    else:
        # Without rows of their own the variables of one output appear only as
        # their sum, so one variable per output loses nothing.
        q = np.flatnonzero(relaxed.any(axis=1))
        lo = _sum(np.where(relaxed, r.off_lo, 0.0), -1.0)[q]
        hi = _sum(np.where(relaxed, r.off_hi, 0.0), 1.0)[q]
    count, old = len(q), star.num_generators
    pick = np.zeros((mapped.dim, count))
    pick[q, np.arange(count)] = 1.0
    eye = np.eye(count)
    C, d = [np.hstack([star.C, np.zeros((star.C.shape[0], count))])], [star.d.reshape(-1)]
    rows = None
    if per_edge:                                  # lo <= slope x_p + delta <= hi
        lines = np.zeros((count, star.dim))
        lines[np.arange(count), p] = r.slope[q, p]
        line = star.affine_map(lines)
        rows, center, spread = np.hstack([line.V[:, 1:], eye]), line.V[:, 0], line.rounding_radius
        low, high = r.lo[q, p], r.hi[q, p]
    elif tighten is None:                         # the same, added up per output
        rows, center, spread = np.hstack([mapped.V[q, 1:], eye]), mapped.V[q, 0], radius[q]
        low, high = _sum(r.lo, -1.0)[q], _sum(r.hi, 1.0)[q]
    if rows is not None:
        C += [rows, -rows]
        d += [_add_dir(_add_dir(high, -center, 1.0), spread, 1.0),
              _add_dir(_add_dir(center, -low, 1.0), spread, 1.0)]
    return Star._trusted(
        np.hstack([mapped.V, pick]), np.vstack(C).reshape(-1, old + count), np.concatenate(d).reshape(-1, 1),
        np.vstack([star.predicate_lb, lo[:, None]]), np.vstack([star.predicate_ub, hi[:, None]]),
        rounding_radius=radius)


def _stars(layer: KANLinear, sets: List[Star], node: NodeInputs, options: RuleOptions, exact: bool) -> List[Star]:
    edges = EdgeFunctions(layer)
    leaves = []
    for star in sets:
        leaf = _Leaf(star, *_settled(edges, *_ranges(star, edges, options, node.bounds)))
        leaves += _split(leaf, edges, options, exact) if exact or options.kan_split else [leaf]
    return [_image(leaf.star, lines, options.kan_tighten)
            for leaf, lines in zip(leaves, _relaxed(layer, edges, leaves))]


# ------------------------------------------------------------------ the rules

def piecewise_linear_kan_star_exact(layer: KANLinear, sets: List[Star], node: NodeInputs,
                                    options: RuleOptions) -> List[Star]:
    """The image of each star under a piecewise linear KAN layer: one star per
    cell of the grid that the star meets, over the predicate variables of the
    input.

    Args:
        layer: A KANLinear of spline order 1 without base branch.
        sets: The input stars.
        node: Reads `bounds`, optional bounds of the input, and `shapes`.
        options: Reads `lp_solver` and `kan_max_stars`, the largest number of
            stars that one star may become; None sets no limit.

    Raises:
        RuntimeError: More than kan_max_stars stars are needed.
    """
    _check(layer, sets, node, 'piecewise_linear_kan_star_exact')
    return _stars(layer, sets, node, options, exact=True)


def kan_star_approx(layer: KANLinear, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Stars that hold the image of each star under a KAN layer.

    Args:
        layer: Any KANLinear.
        sets: The input stars.
        node: Reads `bounds`, optional bounds of the input, and `shapes`.
        options: Reads `lp_solver` and the three options of a KAN layer.
            `kan_split` cuts the star at the knots first; without it one star
            comes out for each star. `kan_max_stars` limits the stars that one
            star may become (4096 by default); inputs that would need more are
            relaxed over their whole range. `kan_tighten` also bounds each
            relaxed edge by its own range, with one variable and four rows per
            edge; None does so up to 256 relaxed edges.
    """
    _check(layer, sets, node, 'kan_star_approx')
    return _stars(layer, sets, node, options, exact=False)


def kan_zono_approx(layer: KANLinear, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """A zonotope that holds the image of each zonotope: the chord of every
    edge, and one new generator per output for the errors."""
    _check(layer, sets, node, 'kan_zono_approx')
    edges = EdgeFunctions(layer)
    out = []
    for z in sets:
        leaf = _Leaf(z, *_settled(edges, *z.bounds()))
        r, = _relaxed(layer, edges, [leaf])
        lo, hi = _sum(r.off_lo - r.error, -1.0), _sum(r.off_hi + r.error, 1.0)
        middle = lo + 0.5 * (hi - lo)
        half = np.maximum(_add_dir(hi, -middle, 1.0), _add_dir(middle, -lo, 1.0))
        mapped = z.affine_map(r.slope, middle)
        out.append(Zono._trusted(mapped.center, np.hstack([mapped.generators, np.diag(half)[:, half > 0]]),
                                 rounding_radius=mapped.rounding_radius))
    return out


def kan_box_approx(layer: KANLinear, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """The box of the ranges of all edges. The inputs of a box are
    independent, so one layer alone loses almost nothing."""
    _check(layer, sets, node, 'kan_box_approx')
    edges = EdgeFunctions(layer)
    out = []
    for box in sets:
        lo, hi = (end.reshape(-1).copy() for end in (box.lb, box.ub))
        r, = _relaxed(layer, edges, [_Leaf(box, lo, hi, np.zeros_like(lo))])
        out.append(Box(_sum(r.lo, -1.0), _sum(r.hi, 1.0)))
    return out


# A layer word of the table has rules of its own name. The three rules above
# hold for every KANLinear, so those of a piecewise-linear layer call them.

def piecewise_linear_kan_star_approx(layer: KANLinear, sets: List[Star], node: NodeInputs,
                                     options: RuleOptions) -> List[Star]:
    """`kan_star_approx`, for a layer that is piecewise linear."""
    return kan_star_approx(layer, sets, node, options)


def piecewise_linear_kan_zono_approx(layer: KANLinear, sets: List[Zono], node: NodeInputs,
                                     options: RuleOptions) -> List[Zono]:
    """`kan_zono_approx`, for a layer that is piecewise linear."""
    return kan_zono_approx(layer, sets, node, options)


def piecewise_linear_kan_box_approx(layer: KANLinear, sets: List[Box], node: NodeInputs,
                                    options: RuleOptions) -> List[Box]:
    """`kan_box_approx`, for a layer that is piecewise linear."""
    return kan_box_approx(layer, sets, node, options)
