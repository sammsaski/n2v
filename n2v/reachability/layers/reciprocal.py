"""
Reciprocal, 1 / x. An RMSNorm in an ONNX file multiplies by one, or divides 1 by the norm.

On x > 0 the reciprocal is convex, so it lies below its chord. For every
m > 0 it lies above the line 2 sqrt(m) - m x, which is its tangent at
1 / sqrt(m): 1 / x + m x >= 2 sqrt(m) by the inequality of the arithmetic and
the geometric mean. The lines below are three of these, touching at the ends
of the range and at the point where the tangent is parallel to the chord. On
x < 0 the graph is that of x > 0 turned about 0.

A set with an entry whose range holds 0 is refused.
"""

from typing import List, Optional

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import Lines, curve_star, curve_zono, monotone_box
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, ImplicitStar, Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.utils.ns_certificate import _add_dir, _div_dir, _mul_dir


def _lines_right(l: np.ndarray, u: np.ndarray):
    """The three lines below and the chord above 1 / x on [l, u], l > 0. The
    chord is followed by two lines that are not used."""
    with np.errstate(under='ignore', over='ignore'):
        chord, steep, flat = 1.0 / l / u, 1.0 / l / l, 1.0 / u / u
    every, apart = np.ones(l.size, dtype=bool), u > l

    def under(m, used):
        m = np.where(np.isfinite(m), m, 0.0)
        return -m, 2.0 * np.maximum(np.nextafter(np.sqrt(m), -np.inf), 0.0), used
    # A convex function minus a line is largest at an end of the range.
    top = np.maximum(*(_add_dir(_div_dir(1.0, x, 1.0), _mul_dir(chord, x, 1.0), 1.0)
                       for x in (l, u)))
    line = (-chord, top)
    return ([under(chord, every), under(steep, apart), under(flat, apart)],
            [(*line, every), (*line, ~every), (*line, ~every)])


class _Reciprocal:
    """The reciprocal, as the rules of _curve.py read it."""

    low, high = -np.inf, np.inf

    @staticmethod
    def value(x: np.ndarray) -> np.ndarray:
        """See _curve.Function."""
        return 1.0 / x

    @staticmethod
    def enclosure(x: np.ndarray):
        """The quotient rounded down and up."""
        return _div_dir(1.0, x, -1.0), _div_dir(1.0, x, 1.0)

    @staticmethod
    def spread(l: np.ndarray, u: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """radius / t^2, with t the end nearer to 0."""
        t = np.minimum(np.abs(l), np.abs(u))
        # Two quotients, since t * t underflows for t below 1.5e-162.
        return _div_dir(_div_dir(radius, t, 1.0), t, 1.0)

    def lines(self, l: np.ndarray, u: np.ndarray) -> Lines:
        """See the module docstring. A negative range [l, u] is read as
        [-u, -l]: where s t + b is below 1 / t there, s x - b is above 1 / x
        here, and the other way around."""
        negative = u < 0.0
        below, above = _lines_right(np.where(negative, -u, l), np.where(negative, -l, u))
        lower, upper = [], []
        for (s, b, used), (s_top, b_top, used_top) in zip(below, above):
            lower.append((np.where(negative, s_top, s), np.where(negative, -b_top, b),
                          np.where(negative, used_top, used)))
            upper.append((np.where(negative, s, s_top), np.where(negative, -b, b_top),
                          np.where(negative, used, used_top)))
        return Lines(lower, upper, self.enclosure(u)[0], self.enclosure(l)[1])

    @staticmethod
    def check_domain(l: np.ndarray, u: np.ndarray) -> None:
        """Refuse a range that holds 0."""
        holds = (l <= 0.0) & (u >= 0.0)
        if np.any(holds):
            k = int(np.argmax(holds))
            raise UnsupportedError(
                f"the reciprocal of a set whose entry {k} ranges over [{l[k]:.6g}, {u[k]:.6g}], "
                f"which holds 0. A smaller input set, or a tighter method before this layer, may "
                f"keep the entry away from 0")


RECIPROCAL = _Reciprocal()


def reciprocal_sets(sets: List, lp_solver: Optional[str] = None) -> List:
    """An enclosure of the reciprocal of each set, for the rules of Div."""
    solver = resolve_lp_solver(lp_solver)
    return [curve_star(s, RECIPROCAL, solver) if isinstance(s, (Star, ImageStar, ImplicitStar))
            else monotone_box(s, RECIPROCAL, rising=False) if isinstance(s, Box)
            else curve_zono(s, RECIPROCAL) for s in sets]


def reciprocal_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Reciprocal on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: Reciprocal has no parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: Only `lp_solver` is read: the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = RECIPROCAL
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver) for star in sets]


def reciprocal_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """Reciprocal on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of reciprocal_star_approx; `options` is not read."""
    f = RECIPROCAL
    return [curve_zono(zono, f) for zono in sets]


def reciprocal_box_exact(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """Reciprocal on Boxes: the reciprocals of the two ends, rounded outward (monotone_box).
    The arguments are those of reciprocal_star_approx; `options` is not read."""
    f = RECIPROCAL
    return [monotone_box(box, f, rising=False) for box in sets]
