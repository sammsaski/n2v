"""
SiLU (Swish), x sigmoid(x): the activation of the gated MLP in OLMo, Llama,
Mistral and Qwen models.

SiLU falls until x = -1.278..., where it takes its least value, and rises
after it. It is convex between the two zeros of its second derivative, near
-2.4 and 2.4, and concave outside. The rules are those of _curve.py.

The second derivative is s'(x) (2 - x tanh(x / 2)) with s = sigmoid. Its
largest size is 1/2, at 0. For |x| >= 2.4 its size is s'(x) (x tanh(x / 2) - 2),
which is below |x| exp(-|x|), a function that falls from |x| = 1 on.
"""

from typing import List

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.nn.layer_ops.sigmoid_reach import SIGMOID, sigmoid
from n2v.reachability.layers._curve import SmoothFunction, curve_box, curve_star, curve_zono
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _mul_dir


def times_factor(x: np.ndarray, low: np.ndarray, high: np.ndarray):
    """Bounds of x t for a factor t in [low, high], low at least 0."""
    at_low, at_high = np.where(x >= 0.0, low, high), np.where(x >= 0.0, high, low)
    return _mul_dir(x, at_low, -1.0), _mul_dir(x, at_high, 1.0)


def _enclosure(x: np.ndarray):
    """x times the enclosure of sigmoid(x)."""
    return times_factor(x, *SIGMOID.enclosure(x))


def _curvature(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """See the module docstring."""
    near = np.where((p <= 0.0) & (q >= 0.0), 0.0, np.minimum(np.abs(p), np.abs(q)))
    with np.errstate(under='ignore'):
        return np.where(near >= 2.4, near * np.exp(-near), 0.5)


SILU = SmoothFunction(value=lambda x: x * sigmoid(x), enclosure=_enclosure, curvature=_curvature,
                      steepness=1.1, low=-0.2784645427610739, high=np.inf)


def silu_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """SiLU on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: Not read: SiLU has no parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = SILU
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def silu_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """SiLU on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of silu_star_approx; `options` is not read."""
    f = SILU
    return [curve_zono(zono, f) for zono in sets]


def silu_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """SiLU on Boxes: bounds of the image, entry by entry (curve_box).
    The arguments are those of silu_star_approx; `options` is not read."""
    f = SILU
    return [curve_box(box, f) for box in sets]
