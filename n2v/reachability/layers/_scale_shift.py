"""
The map x -> s x + t, entry by entry, on a set: the shared part of the
BatchNorm rules and of the walk's arithmetic with a constant.

The caller knows the real scale s and shift t only through the float64
numbers factor and offset and the bounds es >= |s - factor| and
et >= |t - offset|, one of each per entry (zeros for a scale and a shift
that are float64 numbers themselves). Each function computes the image under
the float64 map and adds to the rounding radius the rounding of that
computation and es |x| + et, so the result with its radius holds the image
under the real map.
"""

from typing import Union

import numpy as np

from n2v._budget import check_time
from n2v.sets import Box, ImplicitStar, Star, Zono
from n2v.sets._rounding import radius_after_scaling
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.ns_certificate import _add_dir, _mul_dir, rounded_sum_error


def refuse_overflow(factor: np.ndarray, offset: np.ndarray) -> None:
    """Raise ValueError where the float64 scale or shift is not finite: a set
    cannot hold such a map."""
    if not (np.all(np.isfinite(factor)) and np.all(np.isfinite(offset))):
        raise ValueError("The scale or the shift of an entry overflows in float64")


def scale_shift_radius(factor: np.ndarray, offset: np.ndarray, magnitude: np.ndarray, weight: float,
            radius: np.ndarray, es: np.ndarray, et: np.ndarray) -> np.ndarray:
    """
    The rounding radius of the image of a set with this term
    magnitude, weight and radius, entry by entry: that of the map
    x -> factor x + offset computed in float64 (radius_after_scaling), plus
    es (magnitude + radius) + et, rounded upward. An entry x of the exact
    input set has |x| <= magnitude + radius, and then
    |(s x + t) - (factor x + offset)| <= es |x| + et.
    """
    mapped = radius_after_scaling(factor, offset, magnitude, weight, radius)
    fold = _add_dir(_mul_dir(es, _add_dir(magnitude, radius, 1.0), 1.0), et, 1.0)
    return _add_dir(mapped, fold, 1.0)


def scaled_star(star: Star, factor: np.ndarray, offset: np.ndarray, es: np.ndarray,
                 et: np.ndarray) -> Star:
    """The image of a flat star: each row of V times its factor, the
    offset added to the center; the same predicate system."""
    refuse_overflow(factor, offset)
    with np.errstate(over='ignore', invalid='ignore'):
        V = star.V * factor[:, np.newaxis]
        V[:, 0] += offset
    check_time()        # on a large star each of these steps takes seconds
    if not np.all(np.isfinite(V)):
        raise ValueError("The image of the star under the scale and shift has an entry that overflows")
    check_time()
    magnitude, weight = star._term_magnitude()
    radius = scale_shift_radius(factor, offset, magnitude, weight, star.rounding_radius, es, et)
    return Star._trusted(V, star.C, star.d, star.predicate_lb, star.predicate_ub,
                         rounding_radius=radius)


def scaled_zono(zono: Zono, factor: np.ndarray, offset: np.ndarray, es: np.ndarray,
                 et: np.ndarray) -> Zono:
    """The image of a flat zonotope: the center and each row of the
    generators times its factor, the offset added to the center."""
    refuse_overflow(factor, offset)
    with np.errstate(over='ignore', invalid='ignore'):
        c = zono.center * factor
        c += offset
        V = zono.generators * factor[:, np.newaxis]
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(V))):
        raise ValueError("The image of the zonotope under the scale and shift has an entry that overflows")
    radius = scale_shift_radius(factor, offset, zono._term_magnitude(), 1.0 + zono.num_generators,
                     zono.rounding_radius, es, et)
    return Zono._trusted(c, V, rounding_radius=radius)


def _box_end(x: np.ndarray, factor: np.ndarray, offset: np.ndarray, es: np.ndarray,
             et: np.ndarray, d: float) -> np.ndarray:
    """
    One end of the Box, rounded toward d * inf: fl(fl(factor x) + offset) for
    the input end x that gives it, moved by the rounding of those two
    operations (rounded_sum_error; a product with a zero factor is exact,
    and 0 times an infinite end is 0) and by es |x| + et. An end that cannot
    be computed (an overflow, an infinite scale or shift) is d * inf, never
    NaN.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        product = factor * x
        product = np.where(np.isnan(product), 0.0, product)
        value = product + offset
        magnitude = np.abs(product) + np.abs(offset)
    products = ((factor != 0.0) & (x != 0.0)).astype(np.int64)
    error = rounded_sum_error(magnitude, products, products + 1)
    error = _add_dir(error, _add_dir(_mul_dir(es, np.abs(x), 1.0), et, 1.0), 1.0)
    return _add_dir(value, d * error, d)


def scaled_box(box: Box, factor: np.ndarray, offset: np.ndarray, es: np.ndarray,
                et: np.ndarray) -> Box:
    """The image of a Box. The real scale has the sign of the float64 scale
    (a zero included; the callers see to that), so a scale with the sign bit
    set takes its lower end from the upper input end."""
    lb, ub = box.lb.reshape(-1), box.ub.reshape(-1)
    negative = np.signbit(factor)
    lo = _box_end(np.where(negative, ub, lb), factor, offset, es, et, -1.0)
    hi = _box_end(np.where(negative, lb, ub), factor, offset, es, et, 1.0)
    return Box._trusted(lo.reshape(-1, 1), hi.reshape(-1, 1))


def scale_shift(s: Union[Star, Zono, Box, ImplicitStar], factor: np.ndarray, offset: np.ndarray,
                es: np.ndarray = None, et: np.ndarray = None) -> Union[Star, Zono, Box, ImplicitStar]:
    """
    The image of one set under x -> s x + t, entry by entry.

    Args:
        s: A Star, a Zono, a Box, an ImplicitStar, an ImageStar or an
            ImageZono.
        factor: The float64 scale of every entry, in the set's stored order
            (height, width, channel for an image set).
        offset: The float64 shift of every entry, in the same order.
        es: A bound on |real scale - factor| per entry; zeros when left out.
        et: A bound on |real shift - offset| per entry; zeros when left out.

    Returns:
        A set of the same type and shape. A Star keeps its predicate system.

    Raises:
        ValueError: A scale, a shift or an entry of the result overflows.
        TypeError: A set of another type.
    """
    factor = np.asarray(factor, dtype=np.float64).reshape(-1)
    offset = np.asarray(offset, dtype=np.float64).reshape(-1)
    es = np.zeros_like(factor) if es is None else np.asarray(es, dtype=np.float64).reshape(-1)
    et = np.zeros_like(factor) if et is None else np.asarray(et, dtype=np.float64).reshape(-1)
    if isinstance(s, ImplicitStar):
        refuse_overflow(factor, offset)
        return s.scaled(factor, offset, es, et)
    if isinstance(s, ImageStar):
        flat = scaled_star(s.to_star(), factor, offset, es, et)
        return ImageStar._from_star(flat, s.height, s.width, s.num_channels)
    if isinstance(s, ImageZono):
        flat = scaled_zono(s.to_zono(), factor, offset, es, et)
        return ImageZono._from_zono(flat, s.height, s.width, s.num_channels)
    if isinstance(s, Star):
        return scaled_star(s, factor, offset, es, et)
    if isinstance(s, Zono):
        return scaled_zono(s, factor, offset, es, et)
    if isinstance(s, Box):
        return scaled_box(s, factor, offset, es, et)
    raise TypeError(f"scale_shift takes a Star, a Zono or a Box, got {type(s).__name__}")
