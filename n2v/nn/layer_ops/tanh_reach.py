"""
Tanh activation reachability operations.

Approximate reachability for Tanh using linear relaxation.
Translated from MATLAB NNV TanSig.m (multiStepTanSig_NoSplit).

Tanh is smooth and not piecewise linear, so a Star or a Zono has no exact
image under it. The rules for those sets are the ones Tanh shares with
Sigmoid (n2v.reachability.layers._s_curve); this file states the function
as they read it, TANH. Under smooth_method 'band' a Star goes through the
curve rule of n2v.reachability.layers._curve instead.

Accuracy assumed: numpy's tanh is accurate to a few units in the last
place, not correctly rounded: within the relative error that
_widen_relative allows for four roundings, plus one 2^-1074.
"""

from typing import List

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.nn.layer_ops.sigmoid_reach import sigmoid_curvature
from n2v.reachability.layers._curve import SmoothFunction, curve_star
from n2v.reachability.layers._s_curve import SCurve, s_curve_box, s_curve_star, s_curve_zono
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _add_dir, _mul_dir, _widen_relative


def _tanh(x: np.ndarray) -> np.ndarray:
    """numpy's tanh in float64. No input raises a float warning."""
    return np.tanh(np.asarray(x, dtype=np.float64))


def _enclosure(x: np.ndarray):
    """Bounds of the exact tanh at float64 points: the float64 value moved
    outward as _widen_relative does for four roundings (exact at 0), then
    clipped to [-1, 1]."""
    x = np.asarray(x, dtype=np.float64)
    value = _tanh(x)
    lo, hi = _widen_relative(value, value, x, x, 4)
    return np.clip(lo, -1.0, 1.0), np.clip(hi, -1.0, 1.0)


def _slope(x: np.ndarray):
    """Bounds of the exact slope 1 - tanh(x)^2 at float64 points, from the
    enclosure of |tanh(x)|, with every operation rounded outward. In
    saturation, where tanh rounds to 1, the lower bound is 0 and the upper
    one a few units of 2^-53: wide, but it holds, where the float64 value
    of 1 - t^2 is 0 from x = 19."""
    lo, hi = _enclosure(x)
    size_lo = np.where((lo <= 0.0) & (hi >= 0.0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    size_hi = np.maximum(np.abs(lo), np.abs(hi))
    return (np.maximum(_add_dir(1.0, -_mul_dir(size_hi, size_hi, 1.0), -1.0), 0.0),
            np.minimum(_add_dir(1.0, -_mul_dir(size_lo, size_lo, -1.0), 1.0), 1.0))


TANH = SCurve(value=_tanh, enclosure=_enclosure, slope=_slope,
              at_zero=0.0, slope_at_zero=1.0, low=-1.0, high=1.0)

# The same function for the rules of _curve.py, which the band reads. With
# tanh(x) = 2 sigmoid(2 x) - 1, tanh''(x) = 8 sigmoid''(2 x).
_SMOOTH = SmoothFunction(value=_tanh, enclosure=_enclosure,
                         curvature=lambda p, q: 8.0 * sigmoid_curvature(2.0 * p, 2.0 * q),
                         steepness=1.0, low=-1.0, high=1.0, increasing=True)


def tanh_star_approx(
    layer,
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Star]:
    """Tanh on Stars and ImageStars: an enclosure of the image, by the
    tangent and chord relaxation of NNV's multiStepTanSig_NoSplit
    (s_curve_star of n2v.reachability.layers._s_curve).

    Args:
        layer: The Tanh module of the node, or None. Not read: Tanh has no
            parameter.
        sets: The input Stars; an ImageStar comes back as an ImageStar of
            its shape.
        node: Not read.
        options: `smooth_method` and, with 'band', `ranges` are read as in
            _band.py. `lp_solver` is the solver of the LPs that give
            the range of each entry, None for the solver of the settings. A
            name that is not a solver is refused before any set is read, and
            a solver that is not a HiGHS method is replaced by HiGHS for
            these LPs.

    Returns:
        One set per input set, in order. A set of dimension 0 is returned
        as it is; an entry without finite bounds gets a new variable over
        the range of tanh.

    Raises:
        ValueError: `options.lp_solver` names no solver that can run.

    Sound in floating point: every row and box end is rounded outward
    from proven bounds of the exact tanh and its slope, the value of an
    entry with one input value carries a radius that covers its rounding,
    and the input's rounding radius is carried, times the largest slope.
    """
    lp_solver = resolve_lp_solver(options.lp_solver)
    # Profiler: static neuron count, once per layer (no-op when disabled)
    record_layer_neurons(sets)
    if options.smooth_method == 'band':
        return [curve_star(star, _SMOOTH, lp_solver, options) for star in sets]
    return [s_curve_star(star, TANH, lp_solver) for star in sets]


def tanh_zono_approx(
    layer,
    sets: List[Zono],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Zono]:
    """Tanh on Zonos and ImageZonos: an enclosure of the image. Per
    entry, the input times the smallest slope of tanh on the entry's
    range, plus a new generator for the rest (s_curve_zono of
    n2v.reachability.layers._s_curve). Entries that share a generator stay
    tied.

    Args:
        layer: The Tanh module of the node, or None. Not read.
        sets: The input Zonos; an ImageZono comes back as an ImageZono of
            its shape.
        node: Not read.
        options: Not read.

    Returns:
        One set per input set, in order. Nothing is refused: an entry
        without finite bounds gets the range of tanh, and a set of
        dimension 0 is returned as it is.

    Sound in floating point: the band is computed from proven bounds of the
    exact tanh and its slope on bounds that hold the input's rounding
    radius, rounded outward, and the rounding of the scaling and the
    input's radius times the slope are carried in the output's radius.
    """
    return [s_curve_zono(zono, TANH) for zono in sets]


def tanh_box_exact(
    layer,
    sets: List[Box],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Box]:
    """Tanh on Boxes. Tanh is increasing, so the image of [lb, ub] is
    [tanh(lb), tanh(ub)].

    Args:
        layer: The Tanh module of the node, or None. Not read.
        sets: The input Boxes.
        node: Not read.
        options: Not read.

    Returns:
        One Box per input Box, in order, inside [-1, 1]. An infinite bound
        gives -1 or 1.

    Sound in floating point: each bound is the end of the proven enclosure
    of the exact tanh at that bound, rounded outward.
    """
    return [s_curve_box(box, TANH) for box in sets]
