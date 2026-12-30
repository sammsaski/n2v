"""What the rules of elementwise functions share whose graph is enclosed by lines.

The functions here need not be monotone: GELU and SiLU fall and then rise,
with one convex stretch between two concave ones. A rule gives a Function:
the float64 value, bounds of the exact value, and, for a range [l, u], lines
below and above the exact graph over [l, u]. This module turns the lines
into the rows of a Star, the band of a Zono and the interval of a Box.

SmoothFunction finds the lines of any function with a known bound of its
second derivative. For a slope s, the line s x + b lies below f on [l, u]
when b is at most the least value of g(x) = f(x) - s x there. Between two
neighboring knots p < q, g differs from its chord by at most
M (q - p)^2 / 8, where M bounds |f''| on [p, q], so g is at least
min(g(p), g(q)) minus that. The least of these numbers over all pairs of
knots is b. This holds for every s, so the slopes may be chosen freely: only
the intercepts carry the proof, and only they are computed with directed
rounding. The slopes are those of the convex hull of the graph at l and at
u, and the slope of the chord. Where f is convex these are the tangents at
the ends and the tangent parallel to the chord; where it is concave all
three are the chord.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol, Tuple, Union

import numpy as np

from n2v.errors import UnsupportedError
from n2v.profiling import count
from n2v.reachability.layers._band import curve_band, finite_ranges
from n2v.reachability.layers._s_curve import _ranges
from n2v.reachability.rule import RuleOptions
from n2v.sets import Box, ImplicitStar, Star, Zono
from n2v.sets._rounding import radius_after_scaling, widened
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.ns_certificate import (_U, _add_dir, _mul_dir, outward_center_radius,
                                      stored_row_slack)
from n2v.utils.predicate_cone import append_rows

Bounds = Tuple[np.ndarray, np.ndarray]
Line = Tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Lines:
    """Lines around the graph of a function over the ranges of n entries.

    Attributes:
        lower: Triples (slope, intercept, used) of n entries each. Where
            used, slope x + intercept <= f(x) on the entry's range.
        upper: The same with >=.
        low: A lower bound of f on each range.
        high: An upper bound of f on each range.
    """

    lower: List[Line]
    upper: List[Line]
    low: np.ndarray
    high: np.ndarray


class Function(Protocol):
    """An elementwise function, as the rules of this module read it."""

    low: float                       # the ends of the range of the function
    high: float

    def value(self, x: np.ndarray) -> np.ndarray:
        """The float64 value at finite points."""

    def enclosure(self, x: np.ndarray) -> Bounds:
        """Bounds of the exact value at finite float64 points."""

    def spread(self, l: np.ndarray, u: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """An upper bound of |f(x) - f(y)| for x, y in [l, u] with |x - y| <= radius."""

    def lines(self, l: np.ndarray, u: np.ndarray) -> Lines:
        """Lines around the graph over finite ranges [l, u]."""

    def check_domain(self, l: np.ndarray, u: np.ndarray) -> None:
        """Refuse ranges [l, u] that leave the domain."""


# --------------------------------------------------------------------------- #
# Functions with a bounded second derivative                                    #
# --------------------------------------------------------------------------- #
_STEPS = 64            # equal steps over each range
_FAR = np.array([9.0, 10.0, 12.0, 14.0, 17.0, 20.0, 25.0, 30.0, 40.0])
# Fixed knots, where the curvature of GELU, SiLU and Erf is.
_FOCUS = np.concatenate([-_FAR, np.linspace(-8.0, 8.0, 129), _FAR])
_BLOCK = 4096          # entries whose knots are held at once
_ROUND_UP = 1.0 + 2.0 ** -20            # covers the rounding of a curvature bound


@dataclass(frozen=True)
class SmoothFunction:
    """A function whose second derivative is bounded between its kinks.

    Attributes:
        value, enclosure, low, high: As in Function. The least and the
            largest value need not be taken.
        curvature: An upper bound of |f''| on [p, q], entry by entry, for
            float64 arrays p <= q with no kink strictly between them. A
            relative error of 2^-20 is allowed for.
        steepness: An upper bound of |f'|.
        kinks: The points where f has no second derivative.
        increasing: Whether f is nowhere decreasing; its bounds on [l, u] are
            then f(l) and f(u).
    """

    value: Callable[[np.ndarray], np.ndarray]
    enclosure: Callable[[np.ndarray], Bounds]
    curvature: Callable[[np.ndarray, np.ndarray], np.ndarray]
    steepness: float
    low: float
    high: float
    kinks: Tuple[float, ...] = ()
    increasing: bool = False

    def check_domain(self, l: np.ndarray, u: np.ndarray) -> None:
        """Every number is in the domain."""

    def spread(self, l: np.ndarray, u: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """See Function."""
        return _mul_dir(self.steepness, radius, 1.0)

    def lines(self, l: np.ndarray, u: np.ndarray) -> Lines:
        """See Function."""
        if l.size <= _BLOCK:
            return self._lines(l, u)
        parts = [self._lines(l[k:k + _BLOCK], u[k:k + _BLOCK]) for k in range(0, l.size, _BLOCK)]

        def joined(side):
            return [tuple(np.concatenate(p) for p in zip(*same))
                    for same in zip(*(getattr(part, side) for part in parts))]
        return Lines(joined("lower"), joined("upper"), np.concatenate([p.low for p in parts]),
                     np.concatenate([p.high for p in parts]))

    def _knots(self, l: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Points x of each range, one range per column: any that include l, u
        and the kinks inside. With them bounds of f there, and between two
        neighbours a bound of what f - (a line) can be beyond both."""
        steps = np.linspace(0.0, 1.0, _STEPS + 1)[:, None]
        fixed = np.concatenate([_FOCUS, np.asarray(self.kinks, dtype=np.float64)])[:, None]
        with np.errstate(over='ignore', invalid='ignore'):
            spaced = (1.0 - steps) * l + steps * u
        x = np.sort(np.concatenate([np.clip(spaced, l, u), np.clip(fixed, l, u),
                                    l[None], u[None]]), axis=0)
        f_lo, f_hi = self.enclosure(x)
        gap = _add_dir(x[1:], -x[:-1], 1.0)
        bend = self.curvature(x[:-1], x[1:]) * _ROUND_UP
        return x, f_lo, f_hi, _mul_dir(0.125 * bend, _mul_dir(gap, gap, 1.0), 1.0)      # M (q - p)^2 / 8

    def support(self, l: np.ndarray, u: np.ndarray) -> 'Support':
        """Bounds of f(x) - t x over each range for any slopes t."""
        return Support(*self._knots(l, u))

    def _lines(self, l: np.ndarray, u: np.ndarray) -> Lines:
        x, f_lo, f_hi, bend = self._knots(l, u)

        def least(slope):
            """A lower bound of f(x) - slope x over each range."""
            g = _add_dir(f_lo, -_mul_dir(slope, x, 1.0), -1.0)
            return np.min(_add_dir(np.minimum(g[:-1], g[1:]), -bend, -1.0), axis=0)

        def largest(slope):
            """An upper bound of f(x) - slope x over each range."""
            g = _add_dir(f_hi, -_mul_dir(slope, x, -1.0), 1.0)
            return np.max(_add_dir(np.maximum(g[:-1], g[1:]), bend, 1.0), axis=0)

        middle = 0.5 * f_lo + 0.5 * f_hi
        flat = np.zeros(l.size)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            far = 1e-6 * (u - l)
            from_l = np.where(x - l > far, (middle - middle[0]) / (x - l), np.nan)
            to_u = np.where(u - x > far, (middle[-1] - middle) / (u - x), np.nan)
        chord = _finite(from_l[-1])
        first = [np.fmin.reduce(from_l), np.fmax.reduce(from_l)]
        last = [np.fmax.reduce(to_u), np.fmin.reduce(to_u)]
        lower = _distinct([chord, _finite(first[0]), _finite(last[0])], self.steepness, least)
        upper = _distinct([chord, _finite(first[1]), _finite(last[1])], self.steepness, largest)
        low, high = (f_lo[0], f_hi[-1]) if self.increasing else (least(flat), largest(flat))
        return Lines(lower, upper, np.maximum(low, self.low), np.minimum(high, self.high))


class Support:
    """Bounds of f(x) - t x over ranges, for a row of slopes t at a time."""

    def __init__(self, x: np.ndarray, f_lo: np.ndarray, f_hi: np.ndarray, bend: np.ndarray):
        self.x, self.f_lo, self.f_hi, self.bend = x, f_lo, f_hi, bend
        self.sizes = tuple(np.max(np.abs(v), axis=0) for v in (x, np.maximum(np.abs(f_lo), np.abs(f_hi)), bend))

    def least(self, t: np.ndarray) -> np.ndarray:
        """Lower bounds, of the shape (rows, ranges) of t."""
        return self._below(self.f_lo, t)

    def largest(self, t: np.ndarray) -> np.ndarray:
        """Upper bounds."""
        return -self._below(-self.f_hi, -t)

    def _below(self, f: np.ndarray, t: np.ndarray) -> np.ndarray:
        out = np.empty(t.shape)
        step = max(1, (1 << 15) // max(1, t.shape[1]))
        x, y, bend = self.sizes
        with np.errstate(over='ignore', invalid='ignore'):                      # a slope may be no number
            for k in range(0, len(t), step):
                g = f[:, None] - t[k:k + step] * self.x[:, None]
                out[k:k + step] = np.min(np.minimum(g[:-1], g[1:]) - self.bend[:, None], axis=0)
            # Four roundings, each of a number of at most this size.
            return out - (8.0 * _U * (y + np.abs(t) * x + bend) + 2.0 ** -900)


def _finite(slope: np.ndarray) -> np.ndarray:
    """The slope, or 0 where it is not a finite number: any slope will do."""
    return np.where(np.isfinite(slope), slope, 0.0)


def _distinct(slopes: List[np.ndarray], steepness: float, intercept) -> List[Line]:
    """The lines of the slopes; a slope that repeats an earlier one is not used."""
    lines = []
    for k, slope in enumerate(slopes):
        used = np.ones(slope.size, dtype=bool)
        for earlier in slopes[:k]:
            used &= np.abs(slope - earlier) > 1e-7 * steepness
        lines.append((slope, intercept(slope), used))
    return lines


# --------------------------------------------------------------------------- #
# Star                                                                          #
# --------------------------------------------------------------------------- #
def curve_star(star: Union[Star, ImageStar], f: Function, lp_solver: str,
               options: Optional[RuleOptions] = None) -> Union[Star, ImageStar]:
    """The relaxation of f on one Star or ImageStar. An ImageStar comes back
    as an ImageStar of its shape.

    Each entry gets a range [l, u] that holds every exact input: the LP
    optimum of each side, padded outward, or the interval bound over the
    predicate box where that is tighter, widened by the entry's rounding
    radius. Then, per entry:

    - No generator: the entry is one value c. The output entry is the
      float64 value f(c), with a rounding radius that covers its error and
      the spread of f over the input's radius. No variable.
    - A range that is not finite: a new variable over the range of f, with
      no row; the output's radius is 0 there.
    - Otherwise: a new variable y in [low, high] with the rows
      y >= s x + b and y <= s x + b of f.lines(l, u). The output's radius is
      the spread of f over the input's radius: the stored output holds f of
      every stored input, and the exact input is within the radius of one.

    A row is written over the predicate variables, x = c + V a. Its
    coefficients and right-hand side are rounded float64 sums, and the
    right-hand side is raised by a bound of that rounding over the predicate
    box (stored_row_slack). A row that is not finite after that is left out;
    the other rows and the box of y hold the graph.

    The input's rows and predicate variables come first in the result. A
    star of dimension 0 is returned over the same arrays. An empty star is
    not tested for emptiness.

    With options.smooth_method 'band' and a SmoothFunction, an entry is the
    chord of f plus a bound of the rest instead (_band.curve_band), where
    every range is finite.
    """
    if isinstance(star, ImplicitStar):
        if not isinstance(f, SmoothFunction):
            raise UnsupportedError("an ImplicitStar takes a function with a bound of its second derivative")
        return curve_band(star, f, *(finite_ranges(star, options) if options is not None else star.ranges()))
    flat = star.to_star() if isinstance(star, ImageStar) else star
    band = options is not None and options.smooth_method == 'band' and isinstance(f, SmoothFunction)
    ranges = finite_ranges(flat, options) if band and flat.dim else None
    result = _relaxed_star(flat, f, lp_solver) if ranges is None else curve_band(flat, f, *ranges)
    if isinstance(star, ImageStar):
        return ImageStar._from_star(result, star.height, star.width, star.num_channels)
    return result


def _relaxed_star(I: Star, f: Function, lp_solver: str) -> Star:
    """curve_star of a flat star."""
    if I.dim == 0:
        return Star._trusted(I.V, I.C, I.d, I.predicate_lb, I.predicate_ub,
                             rounding_radius=I.rounding_radius)
    l, u = _tight_ranges(I, lp_solver)
    f.check_domain(l, u)
    n = I.num_generators
    radius = I.rounding_radius
    no_generator = ~np.any(I.V[:, 1:] != 0.0, axis=1)
    bounded = np.isfinite(l) & np.isfinite(u)
    constant = no_generator & bounded
    relaxed = ~no_generator & bounded
    new = np.flatnonzero(~constant)
    count("n_constant", int(np.count_nonzero(no_generator)))
    count("n_relaxed", int(np.count_nonzero(~no_generator)))

    V = np.zeros((I.dim, n + 1 + new.size))
    out_radius = np.zeros(I.dim)
    V[constant, 0], out_radius[constant] = _constant(f, I.V[constant, 0], l[constant],
                                                     u[constant], radius[constant])
    if new.size == 0:
        return Star._trusted(V, I.C, I.d, I.predicate_lb, I.predicate_ub,
                             rounding_radius=out_radius)
    V[new, 1 + n + np.arange(new.size)] = 1.0
    out_radius[relaxed] = f.spread(l[relaxed], u[relaxed], radius[relaxed])

    lines = f.lines(l[relaxed], u[relaxed])
    box_lo = np.full(new.size, f.low)
    box_hi = np.full(new.size, f.high)
    column = np.flatnonzero(relaxed[new])
    box_lo[column] = lines.low
    box_hi[column] = lines.high
    rows, rhs = _rows(I, lines, np.flatnonzero(relaxed), n + column, n + new.size)
    C = append_rows(np.vstack([np.hstack([I.C, np.zeros((I.C.shape[0], new.size))]), rows]), I)
    d = np.vstack([I.d, rhs.reshape(-1, 1)])
    lb = np.full((n, 1), -np.inf) if I.predicate_lb is None else I.predicate_lb
    ub = np.full((n, 1), np.inf) if I.predicate_ub is None else I.predicate_ub
    return Star._trusted(V, C, d, np.vstack([lb, box_lo.reshape(-1, 1)]),
                         np.vstack([ub, box_hi.reshape(-1, 1)]),
                         rounding_radius=out_radius)


def _tight_ranges(I: Star, lp_solver: str, stored=None) -> Tuple[np.ndarray, np.ndarray]:
    """The ranges of _s_curve._ranges, cut to the interval bounds over the
    predicate box. Both hold every exact input. The pad of an LP optimum moves
    a bound of 0 below 0, which the interval bound does not. `stored` are the
    padded LP ranges of the stored star, for a caller that has them."""
    l, u = _ranges(I, lp_solver) if stored is None else widened(*stored, I.rounding_radius)
    low, high = widened(*I._stored_estimate(), I.rounding_radius)
    return np.maximum(l, low), np.minimum(u, high)


def _constant(f: Function, c: np.ndarray, l: np.ndarray, u: np.ndarray,
              radius: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The float64 value at c, and a radius that covers its error and the
    exact inputs, which lie in [l, u] within `radius` of c."""
    value = f.value(c)
    low, high = f.enclosure(c)
    own = np.maximum(_add_dir(value, -low, 1.0), _add_dir(high, -value, 1.0))
    return value, _add_dir(own, f.spread(l, u, radius), 1.0)


def _rows(I: Star, lines: Lines, entries: np.ndarray, columns: np.ndarray,
          width: int) -> Tuple[np.ndarray, np.ndarray]:
    """The rows of the relaxed entries over `width` predicate variables.
    Relaxed entry k is row entries[k] of the star and owns the variable of
    column columns[k]."""
    magnitude, weight = I._term_magnitude()
    n = I.num_generators
    blocks, rhs_blocks = [np.zeros((0, width))], [np.zeros(0)]
    for side, group in ((-1.0, lines.lower), (1.0, lines.upper)):
        for slope, intercept, used in group:
            k = np.flatnonzero(used & np.isfinite(slope) & np.isfinite(intercept))
            i, s, b = entries[k], slope[k], intercept[k]
            # side +1: y - s V_i a <= s c_i + b;  -1: s V_i a - y <= -s c_i - b
            rows = np.zeros((k.size, width))
            with np.errstate(over='ignore', invalid='ignore'):
                rows[:, :n] = (-side * s)[:, None] * I.V[i, 1:]
                rows[np.arange(k.size), columns[k]] = side
                size = np.abs(s) * magnitude[i] + np.abs(b)
                rhs = side * (s * I.V[i, 0] + b) + stored_row_slack(size, 2, 3, weight - 1.0)
            keep = np.isfinite(rhs) & np.all(np.isfinite(rows), axis=1)
            blocks.append(rows[keep])
            rhs_blocks.append(rhs[keep])
    return np.vstack(blocks), np.concatenate(rhs_blocks)


# --------------------------------------------------------------------------- #
# Zonotope                                                                      #
# --------------------------------------------------------------------------- #
def curve_zono(zono: Union[Zono, ImageZono], f: Function) -> Union[Zono, ImageZono]:
    """An enclosure of the image of f on one Zono or ImageZono that keeps
    the input's generators. An ImageZono comes back as an ImageZono of its
    shape.

    An entry with a finite range [l, u] is mapped to s x + [b, t], with s
    the slope and b, t the intercepts of the first lines below and above the
    graph (f.lines), which share the slope of the chord: the input's
    generators times s, and one new generator for the band. An entry with no
    generator becomes the value of f, and one without finite bounds the
    range of f. The rounding is carried as in _s_curve.s_curve_zono.

    Raises:
        UnsupportedError: An entry has no finite bounds and f has no finite
            range.
    """
    if isinstance(zono, ImageZono):
        result = _enclosed_zono(zono.to_zono(), f)
        return ImageZono._from_zono(result, zono.height, zono.width, zono.num_channels)
    return _enclosed_zono(zono, f)


def _enclosed_zono(Z: Zono, f: Function) -> Zono:
    """curve_zono of a flat zonotope."""
    l, u = Z.bounds()
    f.check_domain(l, u)
    c = Z.center.reshape(-1)
    radius = Z.rounding_radius
    no_generator = ~np.any(Z.generators != 0.0, axis=1)
    bounded = np.isfinite(l) & np.isfinite(u)
    if not np.all(bounded) and not np.isfinite([f.low, f.high]).all():
        raise UnsupportedError(
            "a zonotope without finite bounds has no enclosure under a function without a "
            "finite range. Use a Star, or an input set with finite bounds")
    constant = no_generator & bounded
    relaxed = ~no_generator & bounded

    factor = np.zeros(Z.dim)
    bias = np.zeros(Z.dim)
    band = np.zeros(Z.dim)
    lines = f.lines(l[relaxed], u[relaxed])
    slope, low, _ = lines.lower[0]
    factor[relaxed] = slope
    bias[relaxed], band[relaxed] = outward_center_radius(low, lines.upper[0][1])
    if not np.all(bounded):
        middle, half = outward_center_radius(np.array([f.low]), np.array([f.high]))
        bias[~bounded], band[~bounded] = middle[0], half[0]
    bias[constant], own = _constant(f, c[constant], l[constant], u[constant], radius[constant])

    V = factor[:, None] * Z.generators
    out_radius = radius_after_scaling(factor, bias, Z._term_magnitude(), 1.0 + Z.num_generators,
                                      np.where(bounded, radius, 0.0))
    out_radius[constant] = own
    banded = np.flatnonzero(~constant)
    columns = np.zeros((Z.dim, banded.size))
    columns[banded, np.arange(banded.size)] = band[banded]
    return Zono._trusted((factor * c + bias).reshape(-1, 1), np.hstack([V, columns]),
                         rounding_radius=out_radius)


# --------------------------------------------------------------------------- #
# Box                                                                           #
# --------------------------------------------------------------------------- #
def curve_box(box: Box, f: Function) -> Box:
    """Bounds of f on each entry of a Box. An entry without finite bounds
    gets the range of f."""
    l, u = np.asarray(box.lb).reshape(-1), np.asarray(box.ub).reshape(-1)
    f.check_domain(l, u)
    low, high = np.full(l.size, f.low), np.full(l.size, f.high)
    bounded = np.isfinite(l) & np.isfinite(u)
    lines = f.lines(l[bounded], u[bounded])
    low[bounded], high[bounded] = lines.low, lines.high
    return Box._trusted(low.reshape(box.lb.shape), high.reshape(box.ub.shape))


def monotone_box(box: Box, f: Function, rising: bool = True) -> Box:
    """The image of a Box under an f that nowhere falls, or with `rising`
    False nowhere rises: f at the two ends of each entry, rounded outward. At
    an infinite end `f.enclosure` has to give the limit of f."""
    l, u = np.asarray(box.lb).reshape(-1), np.asarray(box.ub).reshape(-1)
    f.check_domain(l, u)
    first, last = (l, u) if rising else (u, l)
    return Box._trusted(f.enclosure(first)[0].reshape(box.lb.shape), f.enclosure(last)[1].reshape(box.ub.shape))
