"""
The rules of BatchNorm1d and BatchNorm2d in evaluation mode, one per set type.

In evaluation mode the layer maps each entry x of channel c to s x + t, with
the scale s = gamma / sqrt(var + eps) and the shift t = beta - s mean of that
channel, read from the layer's running statistics (which it must have) and
its weight and bias. The rules map by the float64 scale and shift of each
channel and account for two roundings: that of the map itself, and the
distance of the float64 scale and shift from the real-number s and t, which
_fold_with_bounds bounds per channel.

Users: the table of rules (n2v/reachability/registry.py), with one rule for
each of the seven set types, and the graph walk's handler of a flat set with
a tensor shape (n2v/nn/reach.py), which reads _get_bn_params, _bn_fold_mag
and _batchnorm_single_box.
"""

import torch.nn as nn
import numpy as np
from typing import List, Tuple, Union

from n2v.errors import ModelError
from n2v.sets import Star, Zono, Box, Hexatope, Octatope
from n2v.sets._rounding import radius_after_scaling
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.ns_certificate import (_ETA, _add_dir, _div_dir, _mul_dir, _widen_sum,
                                      rounded_sum_error)
from n2v.reachability.layers._parameters import float64_params
from n2v.reachability.rule import NodeInputs, RuleOptions


def _parameters(layer: Union[nn.BatchNorm1d, nn.BatchNorm2d]) -> Tuple[np.ndarray, ...]:
    """
    The running mean and variance, the weight and the bias of the layer,
    per channel, as float64 arrays, and eps as a float. A layer without
    affine parameters has the weight 1 and the bias 0.

    Widening float32 parameters to float64 is exact, so the values are those
    of the layer.

    Raises:
        NotImplementedError: The layer has no running statistics
            (track_running_stats=False): it normalizes each batch by its own
            statistics even in evaluation mode, so it is no affine map.
        ModelError: A running mean, weight, bias or eps is not finite, or
            the running variance plus eps is not positive in a channel (NaN
            included): the layer has no real-number value there.
    """
    if layer.running_mean is None or layer.running_var is None:
        raise NotImplementedError(
            f"{type(layer).__name__} without running statistics "
            f"(track_running_stats=False) normalizes by batch statistics; "
            f"it is not supported")
    mean = layer.running_mean.detach().cpu().double().numpy()
    var = layer.running_var.detach().cpu().double().numpy()
    if layer.weight is not None:
        weight, bias = float64_params(layer)
        gamma = weight.numpy()
        beta = bias.numpy() if bias is not None else np.zeros_like(mean)
    else:
        gamma, beta = np.ones_like(mean), np.zeros_like(mean)
    eps = float(layer.eps)
    name = type(layer).__name__
    for label, values in (("running mean", mean), ("weight", gamma), ("bias", beta)):
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            raise ModelError(
                f"{name}: the {label} of channel {bad[0]} is {values[bad[0]]}; "
                f"n2v needs finite parameters")
    if not np.isfinite(eps):
        raise ModelError(f"{name}: eps is {eps}; n2v needs finite parameters")
    # The sign of the rounded sum is the sign of the exact sum, so this test
    # is exact. A variance of +inf passes: torch answers it (the channel is
    # the constant bias), and so does n2v.
    with np.errstate(over='ignore', invalid='ignore'):
        bad = np.flatnonzero(~(var + eps > 0.0))
    if bad.size:
        raise ModelError(
            f"{name}: the running variance of channel {bad[0]} plus eps is "
            f"{var[bad[0]]} + {eps}, not a positive number; the layer divides "
            f"by its square root")
    return mean, var, gamma, beta, eps


def _fold(mean: np.ndarray, var: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
          eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """The scale gamma / sqrt(var + eps) and the shift beta - scale * mean
    per channel, computed in float64 (round to nearest). A scale or a shift
    that overflows is infinite, or NaN where an infinite scale meets a mean
    of 0."""
    with np.errstate(over='ignore', invalid='ignore'):
        scale = gamma / np.sqrt(var + eps)
        shift = beta - scale * mean
    return scale, shift


def _get_bn_params(layer: Union[nn.BatchNorm1d, nn.BatchNorm2d]) -> Tuple[np.ndarray, np.ndarray]:
    """
    The scale and the shift of the layer per channel, computed in float64
    with no bound on their rounding (_fold). The graph walk's handler of a
    flat set with a tensor shape reads them.

    Raises:
        The refusals of _parameters.
    """
    return _fold(*_parameters(layer))


def _fold_with_bounds(layer: Union[nn.BatchNorm1d, nn.BatchNorm2d]) -> Tuple[np.ndarray, ...]:
    """
    The float64 scale and shift of every channel (_fold) and two bounds,
    es >= |scale - s| and et >= |shift - t|, on their distance from the
    real-number scale s and shift t of the layer.

    s and t are enclosed by interval arithmetic in which every operation is
    rounded outward; the square root, which float64 rounds to nearest, is
    moved one ulp outward. Each bound is the larger distance from the
    float64 value to an end of its enclosure, rounded upward. The bounds
    cover an underflow of the scale or of the product scale * mean (an
    operation rounded outward moves past 0 to the smallest subnormal), and
    they are 0 where both ends are exact: gamma 0 gives s = 0, and beta 0
    with a mean of 0 gives t = 0. A bound is never NaN; it is infinite where
    the scale or the shift overflows.

    Returns:
        (scale, shift, es, et): four float64 arrays, one entry per channel.

    Raises:
        The refusals of _parameters.
    """
    mean, var, gamma, beta, eps = _parameters(layer)
    scale, shift = _fold(mean, var, gamma, beta, eps)
    # var + eps > 0, so both ends of its enclosure are positive, and so is
    # the lower end of the root (sqrt of at least 2^-1074, one ulp lower).
    total_lo, total_hi = _add_dir(var, eps, -1.0), _add_dir(var, eps, 1.0)
    root_lo = np.where(np.isinf(total_lo), np.inf, np.nextafter(np.sqrt(total_lo), 0.0))
    root_hi = np.nextafter(np.sqrt(total_hi), np.inf)
    # gamma / root falls as the root grows for gamma >= 0, and rises for gamma < 0.
    up = gamma >= 0.0
    s_lo = np.where(up, _div_dir(gamma, root_hi, -1.0), _div_dir(gamma, root_lo, -1.0))
    s_hi = np.where(up, _div_dir(gamma, root_lo, 1.0), _div_dir(gamma, root_hi, 1.0))
    # s * mean over [s_lo, s_hi], then t = beta - s * mean.
    up = mean >= 0.0
    p_lo = np.where(up, _mul_dir(s_lo, mean, -1.0), _mul_dir(s_hi, mean, -1.0))
    p_hi = np.where(up, _mul_dir(s_hi, mean, 1.0), _mul_dir(s_lo, mean, 1.0))
    t_lo, t_hi = _add_dir(beta, -p_hi, -1.0), _add_dir(beta, -p_lo, 1.0)
    es = np.maximum(_add_dir(s_hi, -scale, 1.0), _add_dir(scale, -s_lo, 1.0))
    et = np.maximum(_add_dir(t_hi, -shift, 1.0), _add_dir(shift, -t_lo, 1.0))
    return scale, shift, es, et


def _channels(layer: Union[nn.BatchNorm1d, nn.BatchNorm2d], s, node: NodeInputs,
              features: int) -> np.ndarray:
    """
    The channel of every entry of the set s, in the order the set stores its
    entries.

    An image set stores (height, width, channel), so entry k is in channel
    k mod C. A flat set is read through the tracked shape of the node's
    tensor when that shape is (N, C, ...) with as many entries as the set
    (row-major order, the channel axis second). Without such a shape a flat
    set of exactly C entries has one entry per channel, a Box under a layer
    of one feature has every entry in that feature, and a flat set of 0
    entries stands for a tensor with no entries, such as (0, C) under
    BatchNorm1d or (0, C, H, W) under BatchNorm2d, which torch answers.

    Raises:
        ModelError: An image set whose channel count is not the layer's
            feature count, or a flat set that none of these readings fits.
    """
    name = f"{type(layer).__name__}({features})"
    if isinstance(s, (ImageStar, ImageZono)):
        if s.num_channels != features:
            raise ModelError(
                f"{name} on an image set of {s.num_channels} channels "
                f"(height {s.height}, width {s.width}): the layer has one "
                f"parameter per channel")
        return np.tile(np.arange(features), s.height * s.width)
    shape = tuple(int(size) for size in node.shapes[0]) if node.shapes else None
    if (shape is not None and len(shape) >= 2 and shape[1] == features
            and int(np.prod(shape)) == s.dim):
        per_channel = int(np.prod(shape[2:]))
        return (np.arange(s.dim) // per_channel) % features
    if s.dim == features:
        return np.arange(features)
    if features == 1 and isinstance(s, Box):
        return np.zeros(s.dim, dtype=np.intp)
    if s.dim == 0:
        return np.zeros(0, dtype=np.intp)
    raise ModelError(
        f"{name} on a flat set of {s.dim} entries"
        + (f" with the tensor shape {shape}" if shape is not None else
           " without a tensor shape")
        + f": no reading puts the entries in {features} channels")


def _per_entry(layer: Union[nn.BatchNorm1d, nn.BatchNorm2d], s, node: NodeInputs,
               fold: Tuple[np.ndarray, ...]) -> Tuple[np.ndarray, ...]:
    """The scale, shift, es and et of _fold_with_bounds at the channel of
    every entry of s, in the order s stores its entries (_channels)."""
    channel = _channels(layer, s, node, len(fold[0]))
    return tuple(values[channel] for values in fold)


def _refuse_overflow(factor: np.ndarray, offset: np.ndarray) -> None:
    """Raise ValueError where the float64 scale or shift is not finite: the
    fold overflows, and a set cannot hold such a map."""
    if not (np.all(np.isfinite(factor)) and np.all(np.isfinite(offset))):
        raise ValueError("The scale or the shift of a channel overflows in float64")


def _radius(factor: np.ndarray, offset: np.ndarray, magnitude: np.ndarray, weight: float,
            radius: np.ndarray, es: np.ndarray, et: np.ndarray) -> np.ndarray:
    """
    The rounding radius of the layer's image of a set with this term
    magnitude, weight and radius, entry by entry: that of the map
    x -> factor x + offset computed in float64 (radius_after_scaling), plus
    es (magnitude + radius) + et, rounded upward. An entry x of the exact
    input set has |x| <= magnitude + radius, and then
    |(s x + t) - (factor x + offset)| <= es |x| + et.
    """
    mapped = radius_after_scaling(factor, offset, magnitude, weight, radius)
    fold = _add_dir(_mul_dir(es, _add_dir(magnitude, radius, 1.0), 1.0), et, 1.0)
    return _add_dir(mapped, fold, 1.0)


def _scaled_star(star: Star, factor: np.ndarray, offset: np.ndarray, es: np.ndarray,
                 et: np.ndarray) -> Star:
    """The layer's image of a flat star: each row of V times its factor, the
    offset added to the center; the same predicate system and token."""
    _refuse_overflow(factor, offset)
    with np.errstate(over='ignore', invalid='ignore'):
        V = star.V * factor[:, np.newaxis]
        V[:, 0] += offset
    if not np.all(np.isfinite(V)):
        raise ValueError("The image of the star under the BatchNorm has an entry that overflows")
    magnitude, weight = star._term_magnitude()
    radius = _radius(factor, offset, magnitude, weight, star.rounding_radius, es, et)
    return Star._trusted(V, star.C, star.d, star.predicate_lb, star.predicate_ub,
                         rounding_radius=radius, token=star.token)


def _scaled_zono(zono: Zono, factor: np.ndarray, offset: np.ndarray, es: np.ndarray,
                 et: np.ndarray) -> Zono:
    """The layer's image of a flat zonotope: the center and each row of the
    generators times its factor, the offset added to the center."""
    _refuse_overflow(factor, offset)
    with np.errstate(over='ignore', invalid='ignore'):
        c = zono.c * factor[:, np.newaxis]
        c[:, 0] += offset
        V = zono.V * factor[:, np.newaxis]
    if not (np.all(np.isfinite(c)) and np.all(np.isfinite(V))):
        raise ValueError("The image of the zonotope under the BatchNorm has an entry that overflows")
    radius = _radius(factor, offset, zono._term_magnitude(), 1.0 + zono.V.shape[1],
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


def _scaled_box(box: Box, factor: np.ndarray, offset: np.ndarray, es: np.ndarray,
                et: np.ndarray) -> Box:
    """The layer's image of a Box. The real scale has the sign of gamma,
    which is the sign of the float64 scale (a zero included), so a scale
    with the sign bit set takes its lower end from the upper input end."""
    lb, ub = box.lb.reshape(-1), box.ub.reshape(-1)
    negative = np.signbit(factor)
    lo = _box_end(np.where(negative, ub, lb), factor, offset, es, et, -1.0)
    hi = _box_end(np.where(negative, lb, ub), factor, offset, es, et, 1.0)
    return Box._trusted(lo.reshape(-1, 1), hi.reshape(-1, 1))


def _with_fold_error(mapped: Union[Hexatope, Octatope], source: Union[Hexatope, Octatope],
                     es: np.ndarray, et: np.ndarray) -> Union[Hexatope, Octatope]:
    """
    `mapped`, the image of `source` under the float64 map, with
    es max(|lb|, |ub|) + et added to its rounding radius, rounded upward,
    where [lb, ub] is the estimate of the bounds of `source`, which holds
    its radius. The result is built over the arrays, the rows and the box
    of the variables of `mapped`.
    """
    lb, ub = source.estimate_bounds()
    fold = _add_dir(_mul_dir(es, np.maximum(np.abs(lb), np.abs(ub)), 1.0), et, 1.0)
    if not np.any(fold):
        return mapped
    radius = _add_dir(mapped.rounding_radius, fold, 1.0)
    rows = mapped.dcs if isinstance(mapped, Hexatope) else mapped.utvpi
    return type(mapped)._trusted(mapped.center, mapped.generators, rows, rounding_radius=radius,
                                 variable_box=mapped._variable_box)


def _bn_fold_mag(layer: Union[nn.BatchNorm1d, nn.BatchNorm2d],
                 scale: np.ndarray) -> np.ndarray:
    """Per-feature magnitude ``|beta| + |scale * mean|`` of the terms folded
    into the BatchNorm shift, for the rounding bound of
    :func:`_batchnorm_single_box`.

    It is 0 exactly where both folded terms are exact zeros of the
    real-number layer (``beta = 0``, and ``mean = 0`` or ``gamma = 0``), and
    at least the smallest subnormal elsewhere. That floor adds nothing to
    the bound in float64 (the bound multiplies it by a relative error); the
    margin for a product that underflowed comes from the count of products
    in _batchnorm_single_box. Nothing here bounds an underflow of the scale
    itself.

    Args:
        layer: PyTorch BatchNorm layer (eval mode)
        scale: The folded scale from :func:`_get_bn_params`

    Returns:
        1D array of shape ``(num_features,)``
    """
    mu, _, gamma, beta, _ = _parameters(layer)
    mag = np.abs(beta) + np.abs(scale * mu)
    exact_zero = (beta == 0.0) & ((mu == 0.0) | (gamma == 0.0))
    return np.where(exact_zero, 0.0, np.maximum(mag, _ETA))


def batchnorm_star_exact(
    layer: Union[nn.BatchNorm1d, nn.BatchNorm2d],
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Star]:
    """
    The image of each Star or ImageStar under the layer in evaluation mode,
    y = s x + t per channel: exact in real arithmetic, over the same
    predicate system (the token is kept).

    Each entry is scaled by the float64 scale of its channel and the shift
    added to the center. The result is sound in floating point because its
    rounding radius holds the input's radius times the scale, the rounding
    of the map, and the distance of the float64 scale and shift from the
    real ones (es (T + r) + et, with T the input's term magnitude).

    Args:
        layer: The BatchNorm layer in evaluation mode. Its running mean and
            variance, weight, bias and eps give s and t.
        sets: The input Star or ImageStar sets
        node: The tracked tensor shape (node.shapes[0]) is read for a flat
            star: an (N, C, ...) shape with as many entries as the star
            gives each entry its channel.
        options: Not read: the rule solves no LP and reports nothing.

    Returns:
        One set of the input's type per input set.

    Raises:
        NotImplementedError: The layer has no running statistics.
        ModelError: Degenerate statistics (_parameters), an image set whose
            channel count is not the feature count, or a flat star of
            another length than the feature count, and not of 0 entries,
            without a fitting shape.
        ValueError: The float64 scale or shift, or an entry of the result,
            overflows.
        TypeError: A set that is neither a Star nor an ImageStar.
    """
    fold = _fold_with_bounds(layer)
    output_stars = []
    for star in sets:
        if isinstance(star, ImageStar):
            flat = _scaled_star(star.to_star(), *_per_entry(layer, star, node, fold))
            output_stars.append(flat.to_image_star(star.height, star.width, star.num_channels))
        elif isinstance(star, Star):
            output_stars.append(_scaled_star(star, *_per_entry(layer, star, node, fold)))
        else:
            raise TypeError(f"batchnorm_star_exact expects Star or ImageStar, got {type(star)}")
    return output_stars


def batchnorm_zono_exact(
    layer: Union[nn.BatchNorm1d, nn.BatchNorm2d],
    sets: List[Zono],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Zono]:
    """
    The image of each Zono or ImageZono under the layer in evaluation mode,
    y = s x + t per channel: exact in real arithmetic.

    The center and the generators of each entry are scaled by the float64
    scale of its channel and the shift added to the center. The result is
    sound in floating point because its rounding radius holds the input's
    radius times the scale, the rounding of the map, and the distance of the
    float64 scale and shift from the real ones (es (T + r) + et, with T the
    input's term magnitude).

    Args:
        layer: The BatchNorm layer in evaluation mode. Its running mean and
            variance, weight, bias and eps give s and t.
        sets: The input Zono or ImageZono sets
        node: The tracked tensor shape (node.shapes[0]) is read for a flat
            zonotope, as for batchnorm_star_exact.
        options: Not read: the rule solves no LP and reports nothing.

    Returns:
        One set of the input's type per input set.

    Raises:
        NotImplementedError: The layer has no running statistics.
        ModelError: As batchnorm_star_exact.
        ValueError: The float64 scale or shift, or an entry of the result,
            overflows.
        TypeError: A set that is neither a Zono nor an ImageZono.
    """
    fold = _fold_with_bounds(layer)
    output_zonos = []
    for zono in sets:
        if isinstance(zono, ImageZono):
            flat = _scaled_zono(zono.to_zono(), *_per_entry(layer, zono, node, fold))
            output_zonos.append(flat.to_image_zono(zono.height, zono.width, zono.num_channels))
        elif isinstance(zono, Zono):
            output_zonos.append(_scaled_zono(zono, *_per_entry(layer, zono, node, fold)))
        else:
            raise TypeError(f"batchnorm_zono_exact expects Zono or ImageZono, got {type(zono)}")
    return output_zonos


def batchnorm_box_exact(
    layer: Union[nn.BatchNorm1d, nn.BatchNorm2d],
    sets: List[Box],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Box]:
    """
    The image of each Box under the layer in evaluation mode, y = s x + t
    per channel: exact in real arithmetic (the image of a box under a map
    of each entry is a box).

    Each end is the float64 image of the input end that gives it (the upper
    one where the scale is negative). The result is sound in floating point
    because each end is moved outward by a bound on the rounding of its
    product and sum and by es |x| + et for the distance of the float64 scale
    and shift from the real ones; an end with only exact zero terms stays
    exact, and 0 times an infinite input end is 0.

    Args:
        layer: The BatchNorm layer in evaluation mode. Its running mean and
            variance, weight, bias and eps give s and t.
        sets: The input Boxes
        node: The tracked tensor shape (node.shapes[0]) is read as for
            batchnorm_star_exact; without it a layer of one feature applies
            to every entry.
        options: Not read: the rule solves no LP and reports nothing.

    Returns:
        One Box per input Box.

    Raises:
        NotImplementedError: The layer has no running statistics.
        ModelError: As batchnorm_star_exact.
    """
    fold = _fold_with_bounds(layer)
    return [_scaled_box(box, *_per_entry(layer, box, node, fold)) for box in sets]


def _batchnorm_single_box(
    box: Box,
    scale: np.ndarray,
    shift: np.ndarray,
    fold_mag: np.ndarray,
) -> Box:
    """
    Apply BatchNorm to a single Box.

    For each dimension i:
        new_lb[i] = scale[i] * box.lb[i] + shift[i]  if scale[i] >= 0
                   = scale[i] * box.ub[i] + shift[i]  if scale[i] < 0
        new_ub[i] = scale[i] * box.ub[i] + shift[i]  if scale[i] >= 0
                   = scale[i] * box.lb[i] + shift[i]  if scale[i] < 0

    The bounds are rounded outward by a bound on the rounding of the map
    and of the folded scale and shift, relative to the magnitudes of their
    terms; it does not cover a scale that underflows. The graph walk's
    handler of a flat set with a tensor shape calls it.

    Args:
        box: Input Box
        scale: Per-feature scale factors (dim,)
        shift: Per-feature shift values (dim,)
        fold_mag: Per-feature ``|beta| + |scale * mean|``, the magnitude of
            the terms folded into ``shift``, 0 only where those terms are
            exact zeros (:func:`_bn_fold_mag`). ``|shift|`` would not do:
            the rounding of ``beta - scale * mean`` scales with the terms,
            not with their difference.

    Returns:
        Output Box
    """
    scale_col = scale.reshape(-1, 1)  # (dim, 1)
    shift_col = shift.reshape(-1, 1)  # (dim, 1)

    # Compute both products
    prod_lb = scale_col * box.lb  # (dim, 1)
    prod_ub = scale_col * box.ub  # (dim, 1)

    # Element-wise min/max to handle negative scales
    new_lb = np.minimum(prod_lb, prod_ub) + shift_col
    new_ub = np.maximum(prod_lb, prod_ub) + shift_col

    # Rounding: gamma_8 over the magnitudes of every term covers the
    # add/sqrt/divide of the scale, the multiply/subtract of the shift and
    # the two roundings of the map. Each direction is charged for the input
    # endpoint it uses, so an infinite endpoint on one side leaves the other
    # bound finite, and a bound whose terms are all exact zeros stays exact.
    fold_col = np.asarray(fold_mag, dtype=np.float64).reshape(-1, 1)
    x_lo = np.where(scale_col >= 0, box.lb, box.ub)   # endpoint of the min
    x_hi = np.where(scale_col >= 0, box.ub, box.lb)   # endpoint of the max
    mag_lo = np.abs(scale_col) * np.abs(x_lo) + fold_col
    mag_hi = np.abs(scale_col) * np.abs(x_hi) + fold_col
    count_lo = np.where((x_lo == 0) & (fold_col == 0), 0, 6)
    count_hi = np.where((x_hi == 0) & (fold_col == 0), 0, 6)
    new_lb = _widen_sum(new_lb, new_lb, mag_lo, count_lo)[0]
    new_ub = _widen_sum(new_ub, new_ub, mag_hi, count_hi)[1]

    return Box(new_lb, new_ub)


def batchnorm_hexatope_exact(layer: Union[nn.BatchNorm1d, nn.BatchNorm2d], sets: List[Hexatope],
                             node: NodeInputs, options: RuleOptions) -> List[Hexatope]:
    """
    The image of each Hexatope under the layer in evaluation mode,
    y = s x + t per entry: exact in real arithmetic, over the same rows.

    Each set is mapped by its affine_map with the float64 scales of the
    entries' channels on the diagonal and their shifts. The result is sound
    in floating point because the map's radius holds the input's radius and
    the rounding of the map, and es M + et is added to it for the distance
    of the float64 scale and shift from the real ones (M the larger size of
    the ends of the input's bound estimate).

    Args:
        layer: The BatchNorm layer in evaluation mode
        sets: The input Hexatopes
        node: The tracked tensor shape (node.shapes[0]) is read as for
            batchnorm_star_exact.
        options: Not read.

    Returns:
        One Hexatope per input set.

    Raises:
        NotImplementedError: The layer has no running statistics.
        ModelError: As batchnorm_star_exact.
        ValueError: The float64 scale or shift, or an entry of the result,
            overflows.
    """
    fold = _fold_with_bounds(layer)
    output_sets = []
    for s in sets:
        factor, offset, es, et = _per_entry(layer, s, node, fold)
        mapped = s.affine_map(np.diag(factor), offset.reshape(-1, 1))
        output_sets.append(_with_fold_error(mapped, s, es, et))
    return output_sets


def batchnorm_octatope_exact(layer: Union[nn.BatchNorm1d, nn.BatchNorm2d], sets: List[Octatope],
                             node: NodeInputs, options: RuleOptions) -> List[Octatope]:
    """
    The image of each Octatope under the layer in evaluation mode,
    y = s x + t per entry: exact in real arithmetic, over the same rows.

    Each set is mapped as in batchnorm_hexatope_exact, and the result is
    sound in floating point for the same reason.

    Args:
        layer: The BatchNorm layer in evaluation mode
        sets: The input Octatopes
        node: The tracked tensor shape (node.shapes[0]) is read as for
            batchnorm_star_exact.
        options: Not read.

    Returns:
        One Octatope per input set.

    Raises:
        NotImplementedError: The layer has no running statistics.
        ModelError: As batchnorm_star_exact.
        ValueError: The float64 scale or shift, or an entry of the result,
            overflows.
    """
    fold = _fold_with_bounds(layer)
    output_sets = []
    for s in sets:
        factor, offset, es, et = _per_entry(layer, s, node, fold)
        mapped = s.affine_map(np.diag(factor), offset.reshape(-1, 1))
        output_sets.append(_with_fold_error(mapped, s, es, et))
    return output_sets
