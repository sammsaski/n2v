"""
Sigmoid activation reachability operations.

Approximate reachability for Sigmoid using linear relaxation.
Translated from MATLAB NNV LogSig.m (multiStepLogSig_NoSplit).

Sigmoid is smooth and not piecewise linear, so a Star or a Zono has no
exact image under it. The rules for those sets are the ones Sigmoid shares
with Tanh (n2v.reachability.layers._s_curve); this file states the function
as they read it, SIGMOID. Under smooth_method 'band' a Star goes through the
curve rule of n2v.reachability.layers._curve instead.

Accuracy assumed: numpy's exp is accurate to a few units in the last place,
not correctly rounded. With the addition and the division of `sigmoid`,
the float64 value is then within a relative error far below the one that
_widen_relative allows for four roundings, plus one 2^-1074 for underflow.
"""

from typing import List

import numpy as np

from n2v.config import resolve_lp_solver
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.reachability.layers._curve import SmoothFunction, curve_star
from n2v.reachability.layers._s_curve import SCurve, s_curve_box, s_curve_star, s_curve_zono
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.ns_certificate import _mul_dir, _widen_relative


def sigmoid(x: np.ndarray) -> np.ndarray:
    """The logistic function 1 / (1 + exp(-x)) in float64, entry by entry.

    Only `exp(-|x|)` is evaluated, which cannot overflow, so no input raises
    a float warning: +inf gives 1 and -inf gives 0. Below about -745 the
    value underflows to 0, without a warning.
    """
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(under='ignore'):
        e = np.exp(-np.abs(x))
    return np.where(x >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))


def _enclosure(x: np.ndarray):
    """Bounds of the exact sigmoid at float64 points: the float64 value
    moved outward as _widen_relative does for four roundings (exact at 0,
    where the value 1/2 is exact), then clipped to [0, 1]. Below about -745
    the upper bound is 2^-1074, not 0."""
    x = np.asarray(x, dtype=np.float64)
    value = sigmoid(x)
    lo, hi = _widen_relative(value, value, x, x, 4)
    return np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)


def _slope(x: np.ndarray):
    """Bounds of the exact slope at float64 points. The slope is
    sigmoid(x) sigmoid(-x), a product of two positive factors, so it lies
    between the products of the lower ends and of the upper ends of their
    enclosures, each rounded outward. (The form s (1 - s) is useless here:
    1 - s loses every digit once s rounds to 1, from x = 37.)"""
    x = np.asarray(x, dtype=np.float64)
    a_lo, a_hi = _enclosure(x)
    b_lo, b_hi = _enclosure(-x)
    return (np.maximum(_mul_dir(a_lo, b_lo, -1.0), 0.0),
            np.minimum(_mul_dir(a_hi, b_hi, 1.0), 0.25))


SIGMOID = SCurve(value=sigmoid, enclosure=_enclosure, slope=_slope,
                 at_zero=0.5, slope_at_zero=0.25, low=0.0, high=1.0)


def sigmoid_curvature(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """An upper bound of ``|sigmoid''|`` on [p, q]. With ``e = exp(-|x|)`` the size of
    the second derivative is e (1 - e) / (1 + e)^3. It is largest at
    ``|x|`` = log(2 + sqrt(3)) = 1.3170, where it is 1 / (6 sqrt(3)) = 0.096225,
    and falls after that."""
    near = np.where((p <= 0.0) & (q >= 0.0), 0.0, np.minimum(np.abs(p), np.abs(q)))
    with np.errstate(under='ignore'):
        e = np.exp(-near)
    return np.where(near >= 1.3170, e * (1.0 - e) / (1.0 + e) ** 3, 0.09623)


# The same function for the rules of _curve.py, which the band reads.
_SMOOTH = SmoothFunction(value=sigmoid, enclosure=_enclosure, curvature=sigmoid_curvature,
                         steepness=0.25, low=0.0, high=1.0, increasing=True)


def sigmoid_star_approx(
    layer,
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Star]:
    """Sigmoid on Stars and ImageStars: an enclosure of the image, by the
    tangent and chord relaxation of NNV's multiStepLogSig_NoSplit
    (s_curve_star of n2v.reachability.layers._s_curve).

    Args:
        layer: The Sigmoid module of the node, or None. Not read: Sigmoid
            has no parameter.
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
        the range of sigmoid.

    Raises:
        ValueError: `options.lp_solver` names no solver that can run.

    Sound in floating point: every row and box end is rounded outward
    from proven bounds of the exact sigmoid and its slope, the value of an
    entry with one input value carries a radius that covers its rounding,
    and the input's rounding radius is carried, times the largest slope.
    """
    lp_solver = resolve_lp_solver(options.lp_solver)
    # Profiler: static neuron count, once per layer (no-op when disabled)
    record_layer_neurons(sets)
    if options.smooth_method == 'band':
        return [curve_star(star, _SMOOTH, lp_solver, options) for star in sets]
    return [s_curve_star(star, SIGMOID, lp_solver) for star in sets]


def sigmoid_zono_approx(
    layer,
    sets: List[Zono],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Zono]:
    """Sigmoid on Zonos and ImageZonos: an enclosure of the image. Per
    entry, the input times the smallest slope of sigmoid on the entry's
    range, plus a new generator for the rest (s_curve_zono of
    n2v.reachability.layers._s_curve). Entries that share a generator stay
    tied.

    Args:
        layer: The Sigmoid module of the node, or None. Not read.
        sets: The input Zonos; an ImageZono comes back as an ImageZono of
            its shape.
        node: Not read.
        options: Not read.

    Returns:
        One set per input set, in order. Nothing is refused: an entry
        without finite bounds gets the range of sigmoid, and a set of
        dimension 0 is returned as it is.

    Sound in floating point: the band is computed from proven bounds of the
    exact sigmoid and its slope on bounds that hold the input's rounding
    radius, rounded outward, and the rounding of the scaling and the
    input's radius times the slope are carried in the output's radius.
    """
    return [s_curve_zono(zono, SIGMOID) for zono in sets]


def sigmoid_box_exact(
    layer,
    sets: List[Box],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Box]:
    """Sigmoid on Boxes. Sigmoid is increasing, so the image of [lb, ub] is
    [sigmoid(lb), sigmoid(ub)].

    Args:
        layer: The Sigmoid module of the node, or None. Not read.
        sets: The input Boxes.
        node: Not read.
        options: Not read.

    Returns:
        One Box per input Box, in order, inside [0, 1]. An infinite bound
        gives 0 or 1.

    Sound in floating point: each bound is the end of the proven enclosure
    of the exact sigmoid at that bound, rounded outward.
    """
    return [s_curve_box(box, SIGMOID) for box in sets]
