"""
What the rules of Sin and Cos share.

Each rule returns a set that holds f(x) for every point x of its input set,
f being sin or cos, under the accuracy premise below.

The accuracy premise. np.sin and np.cos are taken to be faithful: the true
value lies strictly between the two float64 neighbors of the computed one,
so its error is below one unit in the last place (np.spacing of its size).
Every value and slope the rules use is moved outward by that one unit. Measured
with numpy 2.3.3 on 111,062 arguments per function from 1e-300 to 2**52, among
them values next to the powers of two, and on 22,000 from 2**52 to 1e300: the
largest error is 0.514 of a unit for np.sin and 0.561 for np.cos, and no value
is unfaithful; the bound of one unit leaves a margin of 1.8 over the
measurement.

The range over an interval [l, u] (trig_range). An interval that is
infinite, at least 2 pi wide, or reaches 2**52 in size gets [-1, 1].
Otherwise the values at the two ends are moved one unit outward, and the end
that a maximum or a minimum inside reaches is exactly 1 or -1; the extrema
lie at (k + 1/2) pi for sin and k pi for cos, and _points_inside finds every
one of them in [l, u].

The Star rule. Each entry x of the input gets the range [l, u] of an LP,
padded outward. An entry with l == u (all its generators zero) is the stored
value of f there, and its rounding radius holds the error of that value. Any
other entry gets a new variable z bounded by the range of f over [l, u].
Where [l, u] holds no extremum and no inflection point (k pi for sin,
(k + 1/2) pi for cos), f is monotone with one curvature: f'' = -f, so f is
convex where it is below 0 and concave where it is above. Such an entry also
gets the two tangents at l and u on one side of z and the chord through
(l, f(l)) and (u, f(u)) on the other. Each of these three rows is moved
outward by a bound on the error of the values and slopes it uses and by the
slack of `stored_row_slack` for its own rounding; a row whose slack is
unbounded (an input variable with no bound) is left out.

The rounding radius. |f'| <= 1, so the radius of each input entry passes on
to its output entry. A Box has no radius: its bounds are rounded outward.
"""

from typing import Callable, List, NamedTuple, Optional

import numpy as np
import torch

from n2v.sets import Box, Star, Zono
from n2v.sets._rounding import abs_times
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.lpsolver import _bound_lp_solver, _outward_lp_ranges
from n2v.utils.ns_certificate import _ETA, _add_dir, _mul_dir, outward_center_radius, stored_row_slack
from n2v.utils.predicate_cone import append_rows

# float64(2 pi) lies below 2 pi, and rounding is monotone, so every interval
# whose true width is at least 2 pi has a computed width of at least this.
_TWO_PI = 2.0 * np.pi
# The test of _points_inside needs k + 1/2 to be a float64 number, which holds
# while |k| < 2**52, so for |x| below about 1.4e16. An interval that reaches
# 2**52 in size, well below that, gets [-1, 1] and no extremum is located.
_LARGE = 2.0 ** 52


class Trig(NamedTuple):
    """One of the two functions: its name, the torch function of its layer,
    the function and its derivative on float64 arrays, and where its
    extrema and inflection points lie: at (k + extremum_at) pi, a maximum
    for even k and a minimum for odd k, and at (k + inflection_at) pi."""

    name: str
    torch_function: Callable
    function: Callable
    derivative: Callable
    extremum_at: float
    inflection_at: float


SIN = Trig('Sin', torch.sin, np.sin, np.cos, 0.5, 0.0)
COS = Trig('Cos', torch.cos, np.cos, lambda x: -np.sin(x), 0.0, 0.5)


def check_layer(layer, trig: Trig) -> None:
    """Refuse a layer whose function is not the function of these rules.

    Raises:
        ValueError: The layer's `function` is not `trig.torch_function`.
    """
    function = getattr(layer, 'function', None)
    if function is trig.torch_function:
        return
    name = getattr(function, '__name__', None)
    got = type(layer).__name__ if name is None else f"{type(layer).__name__} of the function {name}"
    raise ValueError(
        f"The {trig.name} rules need a layer whose function is "
        f"torch.{trig.torch_function.__name__}, got {got}")


def _narrow(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Where [lo, hi] is finite, narrower than 2 pi and inside (-2**52,
    2**52): the entries whose range is not simply [-1, 1]."""
    with np.errstate(over='ignore', invalid='ignore'):
        return (np.isfinite(lo) & np.isfinite(hi)
                & (np.maximum(np.abs(lo), np.abs(hi)) < _LARGE) & (hi - lo < _TWO_PI))


def _points_inside(lo: np.ndarray, hi: np.ndarray, at: float):
    """Whether [lo, hi] holds a point (k + at) pi of an even k, and one of an
    odd k: two boolean arrays. For entries of _narrow only.

    The point is computed as p = (k + at) * float64(pi): k + at is a float64
    number (|k| < 2**52), so p is the exact product q = (k + at) float64(pi)
    rounded once. The true point t = (k + at) pi differs from q by less than
    0.36 of the gap between the float64 numbers next to t (pi - float64(pi)
    is 3.9e-17 of pi), and p differs from q by at most half a gap. So p and
    t are less than one gap apart, no float64 number lies strictly between
    them, and lo <= t <= hi implies lo <= p <= hi. The inclusive test of p
    therefore finds every true point with no term for the drift of p; a p
    inside for a t just outside only widens the answer.
    """
    k_first = np.floor(lo / np.pi - at) - 1.0
    k_last = np.ceil(hi / np.pi - at) + 1.0
    even = np.zeros(lo.shape, dtype=bool)
    odd = np.zeros(lo.shape, dtype=bool)
    span = int(np.max(k_last - k_first)) if lo.size else -1
    for step in range(span + 1):
        k = k_first + step
        p = (k + at) * np.pi
        inside = (k <= k_last) & (lo <= p) & (p <= hi)
        even |= inside & (np.mod(k, 2.0) == 0.0)
        odd |= inside & (np.mod(k, 2.0) == 1.0)
    return even, odd


def trig_range(trig: Trig, lo, hi):
    """An interval per entry that holds trig.function(x) for every real x in
    [lo, hi]: two float64 arrays (ylo, yhi).

    An interval that is infinite, at least 2 pi wide, or reaches 2**52 in
    size gets [-1, 1]. Otherwise the values at the two ends are moved one
    unit in the last place outward and the end that a maximum or a minimum
    inside reaches is exactly 1 or -1.

    Raises:
        ValueError: An end is NaN.
    """
    lo = np.asarray(lo, dtype=np.float64).reshape(-1)
    hi = np.asarray(hi, dtype=np.float64).reshape(-1)
    nan = np.isnan(lo) | np.isnan(hi)
    if nan.any():
        raise ValueError(
            f"{trig.name}: an end of the interval of entry {int(np.flatnonzero(nan)[0])} is NaN")
    ylo = np.full(lo.shape, -1.0)
    yhi = np.full(lo.shape, 1.0)
    narrow = _narrow(lo, hi)
    if narrow.any():
        l, u = lo[narrow], hi[narrow]
        at_l, at_u = trig.function(l), trig.function(u)
        low = np.maximum(np.nextafter(np.minimum(at_l, at_u), -np.inf), -1.0)
        high = np.minimum(np.nextafter(np.maximum(at_l, at_u), np.inf), 1.0)
        maxima, minima = _points_inside(l, u, trig.extremum_at)
        high[maxima] = 1.0
        low[minima] = -1.0
        ylo[narrow], yhi[narrow] = low, high
    return ylo, yhi


def _one_curvature(trig: Trig, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Where [lo, hi] holds no extremum and no inflection point: the function
    is monotone there and has one curvature."""
    out = np.zeros(lo.shape, dtype=bool)
    narrow = _narrow(lo, hi)
    if narrow.any():
        l, u = lo[narrow], hi[narrow]
        extremum = np.logical_or(*_points_inside(l, u, trig.extremum_at))
        inflection = np.logical_or(*_points_inside(l, u, trig.inflection_at))
        out[narrow] = ~(extremum | inflection)
    return out


# --------------------------------------------------------------------------
# Star
# --------------------------------------------------------------------------

def reach_stars(trig: Trig, sets: List, lp_solver: Optional[str]) -> List:
    """The Star rule of the module docstring on each set of the list."""
    out = []
    for s in sets:
        star = s.to_star() if isinstance(s, ImageStar) else s
        res = _one_star(trig, star, lp_solver)
        if isinstance(s, ImageStar):
            res = ImageStar._from_star(res, s.height, s.width, s.num_channels)
        out.append(res)
    return out


def _one_star(trig: Trig, I: Star, lp_solver: Optional[str]) -> Optional[Star]:
    """The Star rule on one star: the input's variables and rows first, then
    one new variable per entry that is not constant."""
    if I is None or I.dim == 0:
        return I
    N, n = I.dim, I.num_generators

    # The LP ranges, padded outward (_outward_lp_ranges): they are the box of
    # the relaxation. An LP with no optimum (an unbounded entry, a star that
    # is empty, a solve that gave no answer) leaves (-inf, inf), so the entry
    # gets [-1, 1] and no row; the input's rows are carried, so an empty star
    # gives an empty result. An entry whose generators are all zero keeps its
    # exact value, so lbs == ubs marks a constant.
    solver = _bound_lp_solver(lp_solver)
    lbs = np.full(N, -np.inf)
    ubs = np.full(N, np.inf)
    for i in range(N):
        lo, hi = I._stored_range(i, solver)
        if lo is not None and hi is not None:
            lbs[i], ubs[i] = lo, hi
    lbs, ubs = _outward_lp_ranges(lbs, ubs, I.V)
    radius = np.asarray(I.rounding_radius, dtype=np.float64).reshape(-1)

    constant = lbs == ubs
    vary = np.flatnonzero(~constant)
    m = len(vary)

    # |f'| <= 1, so the radius of the input passes on. A constant entry is
    # stored as the float64 value of the function, and its radius also holds
    # the error of that value (the accuracy premise).
    value = trig.function(lbs[constant])
    new_V = np.zeros((N, n + 1 + m))
    new_V[constant, 0] = value
    new_V[vary, n + 1 + np.arange(m)] = 1.0
    new_radius = radius.copy()
    new_radius[constant] = _add_dir(np.spacing(np.abs(value)), radius[constant], 1.0)

    if I.predicate_lb is not None:
        plb = np.asarray(I.predicate_lb, dtype=np.float64).reshape(-1, 1)
        pub = np.asarray(I.predicate_ub, dtype=np.float64).reshape(-1, 1)
    else:
        plb = np.full((n, 1), -np.inf)
        pub = np.full((n, 1), np.inf)
    extent = np.maximum(np.abs(plb), np.abs(pub)).reshape(-1)

    C_old = (np.asarray(I.C, dtype=np.float64).reshape(-1, n)
             if np.asarray(I.C).size else np.zeros((0, n)))
    d_old = np.asarray(I.d, dtype=np.float64).reshape(-1)
    rows = [np.hstack([C_old, np.zeros((C_old.shape[0], m))])]
    rhs = [d_old]

    z_lb, z_ub = trig_range(trig, lbs[vary], ubs[vary])
    relaxed = _one_curvature(trig, lbs[vary], ubs[vary])
    for j in np.flatnonzero(relaxed):
        i = vary[j]
        coef, z_coef, b = relaxation_rows(trig, lbs[i], ubs[i], I.V[i, 0], I.V[i, 1:], extent)
        block = np.zeros((len(b), n + m))
        block[:, :n] = coef
        block[:, n + j] = z_coef
        stated = np.isfinite(b)
        rows.append(block[stated])
        rhs.append(b[stated])

    new_C = append_rows(np.vstack(rows), I)
    new_d = np.concatenate(rhs).reshape(-1, 1)
    new_plb = np.vstack([plb, z_lb.reshape(-1, 1)])
    new_pub = np.vstack([pub, z_ub.reshape(-1, 1)])
    return Star._trusted(new_V, new_C, new_d, new_plb, new_pub,
                         rounding_radius=new_radius)


def relaxation_rows(trig: Trig, l: float, u: float, center: float, generators: np.ndarray,
                    extent: np.ndarray):
    """The two tangents and the chord of an entry x = center + generators @ a
    on which the function has one curvature over [l, u], as three rows over
    (a, z) with z the entry's new variable.

    Each right-hand side is moved outward by a bound on the error of the
    function's values and slopes (the accuracy premise) and by the slack of
    `stored_row_slack` for the rounding of the row itself, both rounded up.
    `extent` bounds each |a_j|; a row whose slack is +inf (an unbounded a_j
    under a generator that is not zero) has the right-hand side +inf and
    states nothing.

    Returns:
        (coefficients of a, shape (3, len(generators)); coefficients of z,
        shape (3,); right-hand sides, shape (3,)).
    """
    f_l, f_u = trig.function(l), trig.function(u)
    width = _add_dir(u, -l, 1.0)
    # f'' = -f: convex where the function is below 0, concave where above.
    convex = trig.function((l + u) / 2.0) < 0.0
    lines = []
    for anchor, value in ((l, f_l), (u, f_u)):
        slope = trig.derivative(anchor)
        error = _add_dir(np.spacing(np.abs(value)),
                         _mul_dir(np.spacing(np.abs(slope)), width, 1.0), 1.0)
        lines.append((-1.0 if convex else 1.0, slope, anchor, value, error))
    # The line through (l, f_l) and (u, f_l + secant (u - l)) misses the
    # computed f_u by at most 3 roundings of the secant's three operations,
    # below 2**-51 (|f_l| + |f_u|), and by eta (u - l) if the secant is
    # subnormal.
    secant = (f_u - f_l) / (u - l)
    error = _add_dir(
        _add_dir(max(np.spacing(np.abs(f_l)), np.spacing(np.abs(f_u))),
                 _mul_dir(2.0 ** -51, _add_dir(np.abs(f_l), np.abs(f_u), 1.0), 1.0), 1.0),
        _mul_dir(_ETA, width, 1.0), 1.0)
    lines.append((1.0 if convex else -1.0, secant, l, f_l, error))

    coef = np.zeros((3, generators.size))
    z_coef = np.zeros(3)
    b = np.zeros(3)
    product_of = (generators != 0.0).astype(np.float64).reshape(1, -1)
    for k, (side, slope, anchor, value, error) in enumerate(lines):
        # side +1: z <= value + slope (x - anchor) + error;
        # side -1: z >= value + slope (x - anchor) - error.
        coef[k] = -side * slope * generators
        z_coef[k] = side
        stored = side * ((value - slope * anchor) + slope * center)
        magnitude = abs_times(coef[k].reshape(1, -1), extent,
                              plus=np.array([abs(slope * anchor) + abs(value) + abs(slope * center)]))
        slack = stored_row_slack(magnitude, 2, 3, abs_times(product_of, extent))
        b[k] = _add_dir(_add_dir(stored, error, 1.0), slack, 1.0)[0]
    return coef, z_coef, b


# --------------------------------------------------------------------------
# Zono and Box: the range of each entry
# --------------------------------------------------------------------------

def reach_zonos(trig: Trig, sets: List) -> List:
    """The range of the function over each entry's interval, as a zonotope
    with one generator per entry."""
    out = []
    for z in sets:
        lo, hi = z._stored_bounds()
        zlo, zhi = trig_range(trig, lo, hi)
        c, r = outward_center_radius(zlo, zhi)
        c = c.reshape(-1, 1)
        rad = np.diag(r)
        # |f'| <= 1: the radius of the input passes on.
        radius = np.array(z.rounding_radius, dtype=np.float64)
        if isinstance(z, ImageZono):
            out.append(ImageZono._trusted(c, rad, z.height, z.width, z.num_channels,
                                          rounding_radius=radius))
        else:
            out.append(Zono._trusted(c, rad, rounding_radius=radius))
    return out


def reach_boxes(trig: Trig, sets: List) -> List:
    """The range of the function over each entry's interval."""
    out = []
    for b in sets:
        zlo, zhi = trig_range(trig, b.lb, b.ub)
        out.append(Box._trusted(zlo.reshape(-1, 1), zhi.reshape(-1, 1)))
    return out
