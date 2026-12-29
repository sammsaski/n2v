"""
Sqrt, the square root. RMSNorm and a LayerNorm that is spelled out divide by one.

The square root is concave, so it lies above its chord. For every slope
s > 0 it lies below the line s x + 1 / (4 s), which is its tangent at
1 / (4 s^2): sqrt(x) = (2 s sqrt(x)) / (2 s) <= (4 s^2 x + 1) / (4 s). The
lines above are three of these, touching at the ends of the range and at the
point where the tangent is parallel to the chord. numpy's sqrt is rounded
correctly (IEEE 754), so its neighbors enclose the exact value.

A negative number has no square root, and the network returns nan there. A
set with a negative entry in its range is refused.
"""

from typing import List

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import Lines, curve_star, curve_zono, monotone_box
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _add_dir, _div_dir, _mul_dir


class _SquareRoot:
    """The square root, as the rules of _curve.py read it."""

    low, high = 0.0, np.inf

    @staticmethod
    def value(x: np.ndarray) -> np.ndarray:
        """See _curve.Function."""
        return np.sqrt(x)

    @staticmethod
    def enclosure(x: np.ndarray):
        """The neighbors of the float64 value; at 0 it is exact."""
        root = np.sqrt(x)
        return (np.where(x == 0.0, root, np.nextafter(root, -np.inf)),
                np.where(x == 0.0, root, np.nextafter(root, np.inf)))

    def spread(self, l: np.ndarray, u: np.ndarray, radius: np.ndarray) -> np.ndarray:
        """The smaller of sqrt(radius) and radius / (2 sqrt(l))."""
        by_slope = _div_dir(radius, _mul_dir(2.0, self.enclosure(l)[0], -1.0), 1.0)
        return np.where(radius == 0.0, 0.0, np.minimum(self.enclosure(radius)[1], by_slope))

    def lines(self, l: np.ndarray, u: np.ndarray) -> Lines:
        """See the module docstring."""
        low, high = self.enclosure(l)[0], self.enclosure(u)[1]
        root_l, root_u = np.sqrt(l), np.sqrt(u)
        with np.errstate(divide='ignore'):
            chord = np.where(root_l + root_u > 0.0, 1.0 / (root_l + root_u), 1.0)
            at_l = np.where(root_l > 0.0, 0.5 / root_l, np.inf)
            at_u = np.where(root_u > 0.0, 0.5 / root_u, np.inf)
        # A concave function minus a line is least at an end of the range.
        under = np.minimum(_add_dir(low, -_mul_dir(chord, l, 1.0), -1.0),
                           _add_dir(self.enclosure(u)[0], -_mul_dir(chord, u, 1.0), -1.0))

        def above(slope, used):
            return slope, _div_dir(1.0, _mul_dir(4.0, slope, -1.0), 1.0), used
        apart = u > l
        upper = [above(chord, np.ones(l.size, dtype=bool)),
                 above(np.where(np.isfinite(at_l), at_l, 1.0), apart & np.isfinite(at_l)),
                 above(np.where(np.isfinite(at_u), at_u, 1.0), apart & np.isfinite(at_u))]
        return Lines([(chord, under, np.ones(l.size, dtype=bool))], upper, low, high)

    @staticmethod
    def check_domain(l: np.ndarray, u: np.ndarray) -> None:
        """Refuse a range that holds a negative number."""
        if np.any(l < 0.0):
            raise UnsupportedError(
                f"Sqrt of a set whose entry {int(np.argmin(l))} reaches down to {np.min(l):.6g}: a "
                f"negative number has no square root. A smaller input set, or a tighter method "
                f"before this layer, may keep the entry at 0 or above")


SQRT = _SquareRoot()


def sqrt_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Sqrt on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: Sqrt has no parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: Only `lp_solver` is read: the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = SQRT
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver) for star in sets]


def sqrt_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """Sqrt on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of sqrt_star_approx; `options` is not read."""
    f = SQRT
    return [curve_zono(zono, f) for zono in sets]


def sqrt_box_exact(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """Sqrt on Boxes: the square roots of the two ends, rounded outward (monotone_box).
    The arguments are those of sqrt_star_approx; `options` is not read."""
    f = SQRT
    return [monotone_box(box, f) for box in sets]
