"""What the rules of Sigmoid and Tanh share.

Both functions are S-shaped: increasing, convex below 0 and concave above
it, so that the slope is largest at 0 and falls with the distance from 0.
The rules here read such a function from an SCurve: its float64 value,
bounds of its exact value and of its exact slope at float64 points, its
value and slope at 0, and its range. Each layer file states its own
function, and how far the float64 value may be from the exact one.

Every bound and row that the rules store is computed from those bounds
with rounding toward the side that keeps the exact function inside
(n2v.utils.ns_certificate); where a stored number is rounded to nearest,
the rounding radius of the result covers it (n2v.sets._rounding). So the
returned set holds the exact image of every exact input, not only of its
float64 evaluation.
"""

from dataclasses import dataclass
from typing import Callable, Tuple, Union

import numpy as np

from n2v.profiling import count
from n2v.sets import Box, Star, Zono
from n2v.sets._rounding import radius_after_scaling, widened
from n2v.sets.base import next_token
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.lpsolver import _bound_lp_solver, _outward_lp_ranges
from n2v.utils.ns_certificate import (_add_dir, _div_dir, _mul_dir, outward_center_radius,
                                      stored_row_slack)

Bounds = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class SCurve:
    """An S-shaped function, as the rules of this module read it.

    Attributes:
        value: The float64 value at every entry of an array, with no float
            warning at any float64 input, the infinities included.
        enclosure: A lower and an upper bound of the exact value at every
            entry of an array of float64 points, inside the range.
        slope: A lower and an upper bound of the exact slope at every entry
            of an array of float64 points, the lower one at least 0.
        at_zero: The value at 0, a float64 number.
        slope_at_zero: The slope at 0, the largest slope, a float64 number.
        low: The lower end of the range.
        high: The upper end of the range.
    """

    value: Callable[[np.ndarray], np.ndarray]
    enclosure: Bounds
    slope: Bounds
    at_zero: float
    slope_at_zero: float
    low: float
    high: float


def _largest_slope(curve: SCurve, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """An upper bound of the slope on [lo, hi], per entry, for finite ends:
    the slope at 0 where 0 is inside, else the upper bound of the slope at
    the end nearer to 0."""
    nearer = np.where(hi < 0.0, hi, lo)
    above = np.minimum(curve.slope(nearer)[1], curve.slope_at_zero)
    return np.where((lo <= 0.0) & (hi >= 0.0), curve.slope_at_zero, above)


def _constant_radius(curve: SCurve, c: np.ndarray, value: np.ndarray, lo: np.ndarray,
                     hi: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """The rounding radius of the float64 value f(c) of an entry with one
    stored value c, which [lo, hi] holds with the input's radius: the
    distance from f(c) to the ends of the enclosure of the exact f(c), plus
    the largest slope on [lo, hi] times the input's radius, rounded up."""
    low, high = curve.enclosure(c)
    own = np.maximum(_add_dir(value, -low, 1.0), _add_dir(high, -value, 1.0))
    return _add_dir(own, _mul_dir(_largest_slope(curve, lo, hi), radius, 1.0), 1.0)


# --------------------------------------------------------------------------- #
# Star                                                                          #
# --------------------------------------------------------------------------- #
def s_curve_star(star: Union[Star, ImageStar], curve: SCurve,
                 lp_solver: str) -> Union[Star, ImageStar]:
    """The relaxation of an S-shaped function f on one Star or ImageStar. An
    ImageStar comes back as an ImageStar of its shape.

    Each entry x_i = c_i + V_i a of the stored star gets a range [l, u]:
    the LP optimum of each side, solved by HiGHS whatever `lp_solver` names
    (_bound_lp_solver) and padded outward (_outward_lp_ranges); the star's
    interval estimate where an LP gives no optimum. The range is then
    widened by the entry's rounding radius, so that it holds every exact
    input. Then, per entry:

    - No generator: the entry is one value c. The output entry is the
      float64 value f(c), with a rounding radius that covers its error and
      the largest slope on [l, u] times the input's radius. No variable.
    - A range that is not finite: a new variable y over the range of f,
      with no row; the output's radius is 0 there.
    - Otherwise: a new variable y in [f(l), f(u)], related to x by the rows
      of NNV's multiStepLogSig_NoSplit and multiStepTanSig_NoSplit:
        u <= 0, where f is convex: f lies above its tangents and below its
        chords, so y >= the tangents at l and at u, and y <= the chord.
        l >= 0, where f is concave: the same with the sides exchanged.
        l < 0 < u: f' is smallest at an end, so for a slope d from 0 to
        min(f'(l), f'(u)), f(x) - d x does not fall on [l, u]: y >=
        f(l) + d (x - l) and y <= f(u) + d (x - u). Two more rows go
        through the points where these two lines meet the tangent at 0,
        f(0) + f'(0) x. The lower one runs from that point on the first
        line to (u, f(u)). On [g, u], with g where the lines meet, f lies
        above the tangent at 0 up to 0 and above its chord from 0 to u
        after it; these two lines form a concave function, which lies
        above its chord, the row. On [l, g] the row lies below the first
        line: its slope is at least that of the chord from 0 to u, which
        is at least d. The upper row runs from the point on the second
        line to (l, f(l)), by the same argument with the sides exchanged.
      The output's rounding radius there is the largest slope on [l, u]
      times the input's radius: the stored output holds f of every stored
      input, and the exact input is within the radius of a stored one.

    Why the rows hold in floating point. A row is a line through an anchor
    a (l or u) with a slope s, and holds the graph of the exact f on
    [l, u]. Its value at a is the end of the enclosure of f(a) on the side
    of the row. Its slope is the end of an enclosure that turns the line
    away from the graph: of the slope at a for a tangent; for a chord, the
    slope from the enclosed values at l and u, each operation rounded
    toward the side of the row; for the two rows through the tangent at 0,
    the largest slope that interval arithmetic gives over the enclosures
    of f(l) and f(u). A row whose interval arithmetic meets a divisor that
    may be 0 or below is left out; the other rows and the box of y hold the
    graph. Written over the predicate variables, x = c_i + V_i a, the row's
    coefficients and right-hand side are rounded float64 sums, and the
    right-hand side is raised by a bound of that rounding over the
    predicate box (stored_row_slack). A row that states nothing after that
    (a slack or a coefficient that is not finite) is left out.

    A star of dimension 0 is returned over the same arrays. An empty star
    is not tested for emptiness. The input's rows and predicate variables
    come first in the result; a variable without a bound gets -inf or
    +inf. The result keeps the input's token when no variable is added,
    and has a new one otherwise.

    Args:
        star: A Star or an ImageStar.
        curve: The function.
        lp_solver: The solver named for the range LPs, already resolved.

    Returns:
        One Star, or one ImageStar of the input's shape.
    """
    if isinstance(star, ImageStar):
        result = _relaxed_star(star.to_star(), curve, lp_solver)
        return result.to_image_star(star.height, star.width, star.num_channels)
    return _relaxed_star(star, curve, lp_solver)


def _relaxed_star(I: Star, curve: SCurve, lp_solver: str) -> Star:
    """s_curve_star of a flat star."""
    if I.dim == 0:
        return Star._trusted(I.V, I.C, I.d, I.predicate_lb, I.predicate_ub,
                             rounding_radius=I.rounding_radius, token=I.token)
    l, u = _ranges(I, lp_solver)
    n = I.nVar
    radius = I.rounding_radius
    no_generator = ~np.any(I.V[:, 1:] != 0.0, axis=1)
    bounded = np.isfinite(l) & np.isfinite(u)
    constant = no_generator & bounded
    relaxed = ~no_generator & bounded
    new = np.flatnonzero(~constant)

    # Profiler: smooth activations relax every varying neuron (no split),
    # summed across the per-star population. n_neurons (static layer size) is
    # recorded once at the layer level.
    count("n_constant", int(np.count_nonzero(no_generator)))
    count("n_relaxed", int(np.count_nonzero(~no_generator)))

    V = np.zeros((I.dim, n + 1 + new.size))
    out_radius = np.zeros(I.dim)
    c = I.V[constant, 0]
    V[constant, 0] = curve.value(c)
    out_radius[constant] = _constant_radius(curve, c, V[constant, 0], l[constant], u[constant],
                                            radius[constant])
    if new.size == 0:
        return Star._trusted(V, I.C, I.d, I.predicate_lb, I.predicate_ub,
                             rounding_radius=out_radius, token=I.token)
    V[new, 1 + n + np.arange(new.size)] = 1.0
    out_radius[relaxed] = _mul_dir(_largest_slope(curve, l[relaxed], u[relaxed]),
                                   radius[relaxed], 1.0)

    # The box of the new variables, in the order of `new`.
    ends = _Ends(curve, l[relaxed], u[relaxed])
    box_lo = np.full(new.size, curve.low)
    box_hi = np.full(new.size, curve.high)
    column = np.flatnonzero(relaxed[new])
    box_lo[column] = ends.fl_lo
    box_hi[column] = ends.fu_hi

    rows, rhs = _relaxation_rows(I, curve, ends, np.flatnonzero(relaxed), n + column,
                                 n + new.size)
    C = np.vstack([np.hstack([I.C, np.zeros((I.C.shape[0], new.size))]), rows])
    d = np.vstack([I.d, rhs.reshape(-1, 1)])
    lb = np.full((n, 1), -np.inf) if I.predicate_lb is None else I.predicate_lb
    ub = np.full((n, 1), np.inf) if I.predicate_ub is None else I.predicate_ub
    return Star._trusted(V, C, d, np.vstack([lb, box_lo.reshape(-1, 1)]),
                         np.vstack([ub, box_hi.reshape(-1, 1)]),
                         rounding_radius=out_radius, token=next_token())


def _ranges(I: Star, lp_solver: str) -> Tuple[np.ndarray, np.ndarray]:
    """[l, u] per entry: LP ranges of the stored star, padded outward, then
    widened by the rounding radius, so that they hold every exact input."""
    lb_est, ub_est = I.estimate_ranges()
    lb_est, ub_est = lb_est.reshape(-1), ub_est.reshape(-1)
    solver = _bound_lp_solver(lp_solver)
    l = np.empty(I.dim)
    u = np.empty(I.dim)
    for i in range(I.dim):
        low, high = I.get_range(i, solver)
        l[i] = lb_est[i] if low is None else low
        u[i] = ub_est[i] if high is None else high
    l, u = _outward_lp_ranges(l, u, I.V)
    return widened(l, u, I.rounding_radius)


class _Ends:
    """The enclosures of f and of its slope at the ends l and u of the
    ranges of the relaxed entries."""

    def __init__(self, curve: SCurve, l: np.ndarray, u: np.ndarray):
        self.l, self.u = l, u
        self.fl_lo, self.fl_hi = curve.enclosure(l)
        self.fu_lo, self.fu_hi = curve.enclosure(u)
        self.dl_lo, self.dl_hi = curve.slope(l)
        self.du_lo, self.du_hi = curve.slope(u)


def _relaxation_rows(I: Star, curve: SCurve, e: _Ends, entries: np.ndarray,
                     columns: np.ndarray, width: int) -> Tuple[np.ndarray, np.ndarray]:
    """The rows of the relaxed entries (s_curve_star), `width` columns: the
    input's predicate variables, then the new variables. Relaxed entry k is
    row entries[k] of the star and owns the variable of column columns[k]."""
    l, u = e.l, e.u
    below = u <= 0.0
    above = l >= 0.0
    crossing = ~(below | above)
    d = np.maximum(np.minimum(e.dl_lo, e.du_lo), 0.0)
    df0 = curve.slope_at_zero
    gap_lo, gap_hi = _add_dir(df0, -d, -1.0), _add_dir(df0, -d, 1.0)
    usable = crossing & (gap_lo > 0.0)
    lower = _through_tangent(curve, l, e.fl_lo, e.fl_hi, u, e.fu_hi, d, gap_lo, gap_hi, -1.0)
    upper = _through_tangent(curve, u, e.fu_lo, e.fu_hi, l, e.fl_lo, d, gap_lo, gap_hi, 1.0)
    # (entries, slope, anchor, value at the anchor, +1 for y <= line, -1 for y >= line)
    lines = [
        (below, e.dl_lo, l, e.fl_lo, -1.0),
        (below, e.du_hi, u, e.fu_lo, -1.0),
        (below, _chord_slope(l, u, e.fl_hi, e.fu_hi, 1.0), l, e.fl_hi, 1.0),
        (above, e.dl_hi, l, e.fl_hi, 1.0),
        (above, e.du_lo, u, e.fu_hi, 1.0),
        (above, _chord_slope(l, u, e.fl_lo, e.fu_lo, -1.0), l, e.fl_lo, -1.0),
        (crossing, d, l, e.fl_lo, -1.0),
        (crossing, d, u, e.fu_hi, 1.0),
        (usable & np.isfinite(lower), lower, u, e.fu_lo, -1.0),
        (usable & np.isfinite(upper), upper, l, e.fl_hi, 1.0),
    ]
    magnitude, weight = I._term_magnitude()
    n = I.nVar
    blocks, rhs_blocks = [], []
    for chosen, slope, anchor, value, side in lines:
        k = np.flatnonzero(chosen)
        if k.size == 0:
            continue
        i = entries[k]
        s, a, v = slope[k], anchor[k], value[k]
        # side +1: y - s V_i a <= s (c_i - a) + v;  -1: s V_i a - y <= s (a - c_i) - v
        rows = np.zeros((k.size, width))
        with np.errstate(over='ignore', invalid='ignore'):
            rows[:, :n] = (-side * s)[:, None] * I.V[i, 1:]
            rows[np.arange(k.size), columns[k]] = side
            size = np.abs(s) * magnitude[i] + np.abs(s) * np.abs(a) + np.abs(v)
            rhs = side * (s * (I.V[i, 0] - a) + v) + stored_row_slack(size, 2, 3, weight - 1.0)
        keep = np.isfinite(rhs) & np.all(np.isfinite(rows), axis=1)
        blocks.append(rows[keep])
        rhs_blocks.append(rhs[keep])
    if not blocks:
        return np.zeros((0, width)), np.zeros(0)
    return np.vstack(blocks), np.concatenate(rhs_blocks)


def _chord_slope(l: np.ndarray, u: np.ndarray, f_l: np.ndarray, f_u: np.ndarray,
                 side: float) -> np.ndarray:
    """(f_u - f_l) / (u - l) rounded toward side * inf: the numerator
    rounded toward that side, and the divisor rounded the way that moves
    the quotient there."""
    rise = _add_dir(f_u, -f_l, side)
    run = np.where(rise >= 0.0, _add_dir(u, -l, -side), _add_dir(u, -l, side))
    return _div_dir(rise, run, side)


def _quotient(num_lo: np.ndarray, num_hi: np.ndarray, den_lo: np.ndarray,
              den_hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds of n / m for n in [num_lo, num_hi] and m in [den_lo, den_hi],
    den_lo above 0, rounded outward."""
    lo = _div_dir(num_lo, np.where(num_lo >= 0.0, den_hi, den_lo), -1.0)
    hi = _div_dir(num_hi, np.where(num_hi >= 0.0, den_lo, den_hi), 1.0)
    return lo, hi


def _through_tangent(curve: SCurve, a: np.ndarray, fa_lo: np.ndarray, fa_hi: np.ndarray,
                     b: np.ndarray, fb_far: np.ndarray, d: np.ndarray, gap_lo: np.ndarray,
                     gap_hi: np.ndarray, side: float) -> np.ndarray:
    """An upper bound of the slope of the row through (b, f(b)) and the
    point where the tangent at 0 meets the line f(a) + d (x - a), by
    interval arithmetic over the enclosure [fa_lo, fa_hi] of f(a); fb_far
    is the end of the enclosure of f(b) that raises the slope. side -1 is
    the lower row (a = l, b = u, fb_far the upper end), +1 the upper row
    (a = u, b = l, fb_far the lower end). NaN where a divisor may be 0 or
    below, or where gap_lo, the lower bound of f'(0) - d, is not above 0.

    The lines meet at g = (f(a) - d a - f(0)) / (f'(0) - d), and the slope
    is (f(b) - f(0) - f'(0) g) / (b - g).
    """
    f0, df0 = curve.at_zero, curve.slope_at_zero
    num_lo = _add_dir(_add_dir(fa_lo, -_mul_dir(d, a, 1.0), -1.0), -f0, -1.0)
    num_hi = _add_dir(_add_dir(fa_hi, -_mul_dir(d, a, -1.0), 1.0), -f0, 1.0)
    g_lo, g_hi = _quotient(num_lo, num_hi, np.where(gap_lo > 0.0, gap_lo, np.nan), gap_hi)
    if side < 0:
        # (f(u) - f(0) - f'(0) g) / (u - g), u above g
        rise = _add_dir(_add_dir(fb_far, -f0, 1.0), -_mul_dir(df0, g_lo, -1.0), 1.0)
        run_lo, run_hi = _add_dir(b, -g_hi, -1.0), _add_dir(b, -g_lo, 1.0)
    else:
        # (f(0) + f'(0) g - f(l)) / (g - l), g above l
        rise = _add_dir(_add_dir(f0, _mul_dir(df0, g_hi, 1.0), 1.0), -fb_far, 1.0)
        run_lo, run_hi = _add_dir(g_lo, -b, -1.0), _add_dir(g_hi, -b, 1.0)
    slope = _div_dir(rise, np.where(rise >= 0.0, run_lo, run_hi), 1.0)
    return np.where(run_lo > 0.0, slope, np.nan)


# --------------------------------------------------------------------------- #
# Zonotope                                                                      #
# --------------------------------------------------------------------------- #
def s_curve_zono(zono: Union[Zono, ImageZono], curve: SCurve) -> Union[Zono, ImageZono]:
    """An enclosure of the image of an S-shaped function f on one Zono or
    ImageZono that keeps the input's generators. An ImageZono comes back as
    an ImageZono of its shape.

    Per entry, [l, u] are the bounds of the zonotope with its rounding
    radius (bounds()), so they hold every exact input. Then:

    - No generator: the entry is one value c. The output entry is the
      float64 value f(c), with a rounding radius that covers its error and
      the largest slope on [l, u] times the input's radius. No generator.
    - Bounds that are not finite: the range of f, as one new generator;
      the input's radius is not carried there.
    - Otherwise: lambda is the lower end of the smaller of the slope
      enclosures at l and u, at least 0. The slope of f is smallest at an
      end of [l, u], so f(x) - lambda x does not fall there, and lies in
      [f(l) - lambda l, f(u) - lambda u]; that interval is computed from
      the enclosures of f(l) and f(u) with rounding outward, and has the
      center mu and the half-width beta (outward_center_radius). The output
      entry is lambda c + mu + lambda V e + beta e', e and e' in [-1, 1]:
      the input's generators times lambda, which keeps entries that share
      a generator tied, and one new generator.

    The rounding radius of the output is that of the map x -> lambda x + mu
    on the stored zonotope (radius_after_scaling): its own rounding, and
    lambda times the input's radius, since the exact input is within the
    radius of a stored point and f(x) - lambda x is held for every x of
    [l, u].

    Args:
        zono: A Zono or an ImageZono.
        curve: The function.

    Returns:
        One Zono, or one ImageZono of the input's shape.
    """
    if isinstance(zono, ImageZono):
        result = _enclosed_zono(zono.to_zono(), curve)
        return result.to_image_zono(zono.height, zono.width, zono.num_channels)
    return _enclosed_zono(zono, curve)


def _enclosed_zono(Z: Zono, curve: SCurve) -> Zono:
    """s_curve_zono of a flat zonotope."""
    l, u = Z.bounds()
    c = Z.c[:, 0]
    radius = Z.rounding_radius
    no_generator = ~np.any(Z.V != 0.0, axis=1)
    bounded = np.isfinite(l) & np.isfinite(u)
    constant = no_generator & bounded
    relaxed = ~no_generator & bounded

    factor = np.zeros(Z.dim)
    bias = np.zeros(Z.dim)
    band = np.zeros(Z.dim)
    lr, ur = l[relaxed], u[relaxed]
    slope = np.maximum(np.minimum(curve.slope(lr)[0], curve.slope(ur)[0]), 0.0)
    low = _add_dir(curve.enclosure(lr)[0], -_mul_dir(slope, lr, 1.0), -1.0)
    high = _add_dir(curve.enclosure(ur)[1], -_mul_dir(slope, ur, -1.0), 1.0)
    factor[relaxed] = slope
    bias[relaxed], band[relaxed] = outward_center_radius(low, high)
    middle, half = outward_center_radius(np.array([curve.low]), np.array([curve.high]))
    bias[~bounded], band[~bounded] = middle[0], half[0]
    bias[constant] = curve.value(c[constant])

    center = factor * c + bias
    V = factor[:, None] * Z.V
    out_radius = radius_after_scaling(factor, bias, Z._term_magnitude(), 1.0 + Z.V.shape[1],
                                      np.where(bounded, radius, 0.0))
    out_radius[constant] = _constant_radius(curve, c[constant], bias[constant], l[constant],
                                            u[constant], radius[constant])
    banded = np.flatnonzero(~constant)
    columns = np.zeros((Z.dim, banded.size))
    columns[banded, np.arange(banded.size)] = band[banded]
    return Zono._trusted(center.reshape(-1, 1), np.hstack([V, columns]),
                         rounding_radius=out_radius)


# --------------------------------------------------------------------------- #
# Box                                                                           #
# --------------------------------------------------------------------------- #
def s_curve_box(box: Box, curve: SCurve) -> Box:
    """The image of a Box under an increasing function f: [lower end of the
    enclosure of f(lb), upper end of that of f(ub)], which holds the exact
    image."""
    return Box._trusted(curve.enclosure(box.lb)[0], curve.enclosure(box.ub)[1])
