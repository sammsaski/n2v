"""
Clip, min(max(x, a), b) with constant bounds a <= b, either of which may be
missing. OLMo 0724 clips queries, keys and values with it.

Clip is piecewise linear, with a kink at a and at b. The rules are those of
_curve.py with no curvature, so a line through the knots is exact. Under
smooth_method 'band' (_band.py) an entry whose range has no kink inside is
mapped by the one line that Clip is there, without a new variable.
"""

from typing import List

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import SmoothFunction, curve_star, curve_zono, monotone_box
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import exact_float64


def _function(layer) -> SmoothFunction:
    """Clip with the bounds of the module, `min_val` and `max_val`."""
    low, high = getattr(layer, 'min_val', None), getattr(layer, 'max_val', None)
    a = -np.inf if low is None else float(exact_float64('min_val', low))
    b = np.inf if high is None else float(exact_float64('max_val', high))
    if not a <= b:
        raise UnsupportedError(f"Clip with the bounds {a} and {b}: the lower one must not be above the upper one")

    def value(x):
        return np.clip(x, a, b)
    return SmoothFunction(value=value, enclosure=lambda x: (value(x), value(x)),
                          curvature=lambda p, q: np.zeros(np.shape(p)), steepness=1.0, low=a, high=b,
                          kinks=tuple(k for k in (a, b) if np.isfinite(k)),
                          increasing=True)


def clip_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Clip on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: The Clip module; its two bounds are read.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `lp_solver` is the solver of the LPs that give the range of
            each entry, None for the solver of the settings. `smooth_method`
            and, with 'band', `ranges` are read as in _band.py.

    Returns:
        One set per input set, in order.
    """
    f = _function(layer)
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def clip_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """Clip on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of clip_star_approx; `options` is not read."""
    f = _function(layer)
    return [curve_zono(zono, f) for zono in sets]


def clip_box_exact(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """Clip on Boxes: the ends clipped (monotone_box).
    The arguments are those of clip_star_approx; `options` is not read."""
    f = _function(layer)
    return [monotone_box(box, f) for box in sets]
