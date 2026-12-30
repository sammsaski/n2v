"""
Erf, the error function 2 / sqrt(pi) int_0^x exp(-t^2) dt. An ONNX file spells
GELU with it.

Erf is increasing, convex below 0 and concave above it. The rules are those
of _curve.py. Its second derivative, -4 / sqrt(pi) x exp(-x^2), has its
largest size at |x| = 1 / sqrt(2), 0.96788, and falls after that.

Accuracy assumed: scipy's erf is within 16 units of roundoff (2^-49),
relative to the exact value. (Measured: 3.)
"""

from typing import List

import numpy as np
from scipy.special import erf

from n2v.config import resolve_lp_solver
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import SmoothFunction, curve_box, curve_star, curve_zono
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _ETA, _add_dir


def _enclosure(x: np.ndarray):
    """The float64 value moved outward (module docstring), inside [-1, 1]."""
    value = erf(x)
    error = np.abs(value) * 2.0 ** -48 + np.where(x == 0.0, 0.0, _ETA)
    return (np.maximum(_add_dir(value, -error, -1.0), -1.0),
            np.minimum(_add_dir(value, error, 1.0), 1.0))


def _curvature(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """See the module docstring."""
    near = np.where((p <= 0.0) & (q >= 0.0), 0.0, np.minimum(np.abs(p), np.abs(q)))
    with np.errstate(under='ignore'):
        tail = 2.256758334191026 * near * np.exp(-np.minimum(near, 1e3) ** 2)
    return np.where(near >= 0.7072, tail, 0.9679)


ERF = SmoothFunction(value=erf, enclosure=_enclosure, curvature=_curvature,
                     steepness=1.1283791670955128, low=-1.0, high=1.0, increasing=True)


def erf_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """Erf on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: Erf has no parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = ERF
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def erf_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """Erf on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of erf_star_approx; `options` is not read."""
    f = ERF
    return [curve_zono(zono, f) for zono in sets]


def erf_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """Erf on Boxes: bounds of the image, entry by entry (curve_box).
    The arguments are those of erf_star_approx; `options` is not read."""
    f = ERF
    return [curve_box(box, f) for box in sets]
