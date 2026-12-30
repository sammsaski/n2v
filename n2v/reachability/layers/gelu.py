"""
GELU, x P(x) with P the distribution function of the standard normal
distribution, and its approximation 0.5 x (1 + tanh(g(x))) with
g(x) = sqrt(2 / pi) (x + 0.044715 x^3), which vision encoders such as SigLIP use.
A file that spells GELU out with Erf and a rounded constant computes x P(k x)
with k within 1e-6 of 1 (n2v.utils.erf_gelu).

They fall until x = -0.752, where they take their least value, and rise
after it. They are convex near 0 and concave outside. The rules are those of
_curve.py.

Second derivatives. For GELU it is p(x) (2 - x^2), with p the normal density.
Its largest size is 2 p(0) = 0.79789 at 0. For |x| >= sqrt(2) its size,
p(x) (x^2 - 2), is largest at |x| = 2, where it is 0.10798, and falls after
that. The approximation is x s(z) with s = sigmoid and z = 2 g(x), so its
second derivative is 2 s'(z) z' + x (s''(z) z'^2 + s'(z) z''). It is at most
0.798 in size (at 0; tests/soundness/test_soundness_curves.py proves it).
Since |s''| <= s' <= exp(-|z|), and |z|, z' and |z''| grow with |x|, its size
on an interval is at most exp(-|z|) at the end nearer to 0 times
2 z' + |x| (z'^2 + |z''|) at the other end.

x P(k x) is GELU(k x) / k. So its first derivative is that of GELU at k x, and
its second derivative is k times that of GELU at k x.

Accuracy assumed: scipy's ndtr is within (4 + x^2) 2^-50 of P(x), relative to
it. (Measured: 3 units of roundoff near 0 and 2,072 at x = -37, where this
allows about 11,000.) A result below 1e-290 is given that much room instead.
"""

from functools import lru_cache
from typing import List

import numpy as np
from scipy.special import ndtr

from n2v.config import resolve_lp_solver
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.nn.layer_ops.sigmoid_reach import SIGMOID, sigmoid
from n2v.reachability.layers._curve import SmoothFunction, curve_box, curve_star, curve_zono
from n2v.reachability.layers.silu import times_factor
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.erf_gelu import ErfGELU
from n2v.utils.ns_certificate import _add_dir, _mul_dir

_DENSITY_AT_0 = 0.3989422804014327       # 1 / sqrt(2 pi)
_SCALE = 1.5957691216057308              # 2 sqrt(2 / pi), rounded to nearest
_CUBIC = 0.044715


def _nearest_to_0(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The least |x| on [p, q]."""
    return np.where((p <= 0.0) & (q >= 0.0), 0.0, np.minimum(np.abs(p), np.abs(q)))


# --------------------------------------------------------------------------- #
# GELU                                                                          #
# --------------------------------------------------------------------------- #
def _probability(x: np.ndarray, side: float) -> np.ndarray:
    """A bound of P(x) on the side given (module docstring)."""
    with np.errstate(under='ignore', over='ignore'):
        p = ndtr(x)
        error = np.minimum(p * (4.0 + x * x) * 2.0 ** -50, 1.0) + 1e-290
    return np.clip(_add_dir(p, side * error, side), 0.0, 1.0)


def _exact_enclosure(x: np.ndarray):
    """x times bounds of P(x)."""
    return times_factor(x, _probability(x, -1.0), _probability(x, 1.0))


def _exact_curvature(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """See the module docstring."""
    return _bend(_nearest_to_0(p, q))


def _bend(near: np.ndarray) -> np.ndarray:
    """The largest size of the second derivative of GELU on |x| >= near."""
    with np.errstate(under='ignore', over='ignore'):
        tail = _DENSITY_AT_0 * np.exp(-0.5 * np.minimum(near, 1e3) ** 2) * (near ** 2 - 2.0)
    return np.where(near >= 2.0, tail, np.where(near >= 1.4143, 0.108, 0.7979))


# --------------------------------------------------------------------------- #
# The tanh approximation                                                        #
# --------------------------------------------------------------------------- #
def _argument(x: np.ndarray, side: float) -> np.ndarray:
    """2 g(x) rounded toward side * inf, with both constants rounded away from
    0 or toward it so that the exact ones are covered."""
    size = np.abs(x)
    out = np.where(x >= 0.0, side, -side)                # the direction for |x|
    cubic = np.where(out > 0.0, np.nextafter(_CUBIC, 1.0), np.nextafter(_CUBIC, 0.0))
    scale = np.where(out > 0.0, np.nextafter(_SCALE, 2.0), np.nextafter(_SCALE, 0.0))

    def times(a, b):
        return np.where(out > 0.0, _mul_dir(a, b, 1.0), _mul_dir(a, b, -1.0))
    cube = times(times(times(size, size), size), cubic)
    total = np.where(out > 0.0, _add_dir(size, cube, 1.0), _add_dir(size, cube, -1.0))
    return np.copysign(times(scale, total), x)


def _tanh_value(x: np.ndarray) -> np.ndarray:
    with np.errstate(over='ignore'):
        return x * sigmoid(_SCALE * (x + _CUBIC * x ** 3))


def _tanh_enclosure(x: np.ndarray):
    """x times bounds of sigmoid(2 g(x)); sigmoid is increasing."""
    return times_factor(x, SIGMOID.enclosure(_argument(x, -1.0))[0],
                        SIGMOID.enclosure(_argument(x, 1.0))[1])


def _tanh_curvature(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """See the module docstring."""
    near, far = _nearest_to_0(p, q), np.maximum(np.abs(p), np.abs(q))
    with np.errstate(under='ignore', over='ignore', invalid='ignore'):
        first = _SCALE * (1.0 + 3.0 * _CUBIC * far ** 2)
        second = 6.0 * _SCALE * _CUBIC * far
        tail = (np.exp(-_SCALE * (near + _CUBIC * near ** 3))
                * (2.0 * first + far * (first ** 2 + second)))
    return np.where(near >= 1.0, np.fmin(tail, 0.798), 0.798)


GELU = SmoothFunction(value=lambda x: x * ndtr(x), enclosure=_exact_enclosure,
                      curvature=_exact_curvature, steepness=1.13,
                      low=-0.16997120747990371, high=np.inf)
GELU_TANH = SmoothFunction(value=_tanh_value, enclosure=_tanh_enclosure,
                           curvature=_tanh_curvature, steepness=1.13,
                           low=-0.17004075057125407, high=np.inf)


@lru_cache(maxsize=16)
def _scaled_gelu(low: float, high: float) -> SmoothFunction:
    """x P(k x) for a k in [low, high], near 1 (module docstring)."""
    def enclosure(x):
        near, far = np.where(x >= 0.0, low, high), np.where(x >= 0.0, high, low)
        return times_factor(x, _probability(_mul_dir(x, near, -1.0), -1.0), _probability(_mul_dir(x, far, 1.0), 1.0))
    return SmoothFunction(value=lambda x: x * ndtr(0.5 * (low + high) * x), enclosure=enclosure,
                          curvature=lambda p, q: high * _bend(low * _nearest_to_0(p, q)), steepness=GELU.steepness,
                          low=float(np.nextafter(GELU.low / low, -np.inf)), high=np.inf)


def _function(layer) -> SmoothFunction:
    """The function that the module computes."""
    if isinstance(layer, ErfGELU):
        return _scaled_gelu(*layer.scale)
    return GELU_TANH if getattr(layer, 'approximate', 'none') == 'tanh' else GELU


def gelu_star_approx(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """GELU on Stars and ImageStars: an enclosure of the image by lines below
    and above the graph (curve_star of n2v.reachability.layers._curve).

    Args:
        layer: The GELU module; `approximate` is read, or the constant of an
            ErfGELU.
        sets: The input Stars; an ImageStar comes back as an ImageStar.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings.

    Returns:
        One set per input set, in order.
    """
    f = _function(layer)
    lp_solver = resolve_lp_solver(options.lp_solver)
    record_layer_neurons(sets)
    return [curve_star(star, f, lp_solver, options) for star in sets]


def gelu_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """GELU on Zonos and ImageZonos: per entry, the input times the slope of the
    chord, plus a new generator for the rest (curve_zono). The arguments are
    those of gelu_star_approx; `options` is not read."""
    f = _function(layer)
    return [curve_zono(zono, f) for zono in sets]


def gelu_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """GELU on Boxes: bounds of the image, entry by entry (curve_box).
    The arguments are those of gelu_star_approx; `options` is not read."""
    f = _function(layer)
    return [curve_box(box, f) for box in sets]
