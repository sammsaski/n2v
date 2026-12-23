"""
The global average pool: the mean of each channel of an image over its
height and width.

The rules answer nn.AdaptiveAvgPool2d with an output of one pixel and the
two ONNX GlobalAveragePool classes, on an ImageStar and on an ImageZono.
The mean is a linear map without a bias, so the result is the exact image
of the input in real arithmetic; the float64 rounding of the mean is carried
on the result's rounding radius.

An nn.AdaptiveAvgPool2d whose output is larger than one pixel and divides
the image is the average pool over equal blocks, and is answered by the
AvgPool2d rule of the set type.
"""

import numpy as np
import torch.nn as nn
from typing import List, Optional
from n2v.errors import ModelError, UnsupportedError
from n2v.nn.layer_ops.avgpool2d_reach import avgpool2d_star_exact, avgpool2d_zono_exact
from n2v.sets import ImageStar, ImageZono
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets._rounding import radius_after_linear_map

# Profiler hook (no-op when profiling is disabled)
from n2v.profiling import region, OPERATION


def global_avgpool_star_exact(
    layer,
    sets: List[ImageStar],
    node: NodeInputs,
    options: RuleOptions,
) -> List[ImageStar]:
    """
    The global average pool of image stars: the exact image of each star.

    Every channel of the result is the mean of that channel over the height
    and the width. The center and every generator take the same mean, so
    the result is an ImageStar of one pixel over the input's predicate
    variables, rows and bounds.

    Args:
        layer: nn.AdaptiveAvgPool2d, whose output size is read as torch
            reads it (an int k is (k, k), None keeps that axis), or one of
            the two ONNX GlobalAveragePool classes, which average the whole
            image.
        sets: ImageStars.
        node: Not read.
        options: Not read: the rule reports nothing and solves no LP for a
            star with a finite predicate box (see below for one without).

    Returns:
        One ImageStar per input star, in order: of height and width 1, or of
        the output size of an nn.AdaptiveAvgPool2d that divides the image
        into equal blocks.

    Raises:
        UnsupportedError: A set is not an ImageStar (a flat set has no image
            shape), or the output size of nn.AdaptiveAvgPool2d does not
            divide the image into equal blocks.
        ModelError: The output size of nn.AdaptiveAvgPool2d is one that
            torch cannot apply.
        ValueError: An image has height or width 0, or the float64 sum of a
            channel overflows.

    Sound in floating point: the rounding of the float64 mean and the mean
    of the input's rounding radius are bounded from above and stored as the
    result's rounding radius, so the result with its radius holds the exact
    image of the exact input. A star without a finite predicate box (only a
    direct call can hand one over; reach_layer gives every star a finite
    box) is answered too: its term magnitude is taken over the box that its
    rows prove, by LPs with the solver of the settings, and where no finite
    box exists the radius is infinite in the channels that an unbounded
    variable reaches.
    """
    output_stars = []
    for star in sets:
        _require_image_set(layer, star, ImageStar)
        blocks = _block_pool(layer, star.height, star.width)
        if blocks is not None:
            output_stars.extend(avgpool2d_star_exact(blocks, [star], node, options))
            continue
        with region("global_avgpool", OPERATION):
            output_star = _global_avgpool_imagestar(star)
        output_stars.append(output_star)
    return output_stars


def global_avgpool_zono_exact(
    layer,
    sets: List[ImageZono],
    node: NodeInputs,
    options: RuleOptions,
) -> List[ImageZono]:
    """
    The global average pool of image zonotopes: the exact image of each
    zonotope.

    Every channel of the result is the mean of that channel over the height
    and the width. The center and every generator take the same mean, so
    the result is an ImageZono of one pixel with one generator for each
    generator of the input (a zonotope without generators is answered too).

    Args:
        layer: nn.AdaptiveAvgPool2d, whose output size is read as torch
            reads it (an int k is (k, k), None keeps that axis), or one of
            the two ONNX GlobalAveragePool classes, which average the whole
            image.
        sets: ImageZonos.
        node: Not read.
        options: Not read: the rule solves no LP and reports nothing.

    Returns:
        One ImageZono per input zonotope, in order: of height and width 1,
        or of the output size of an nn.AdaptiveAvgPool2d that divides the
        image into equal blocks.

    Raises:
        UnsupportedError: A set is not an ImageZono (a flat set has no image
            shape), or the output size of nn.AdaptiveAvgPool2d does not
            divide the image into equal blocks.
        ModelError: The output size of nn.AdaptiveAvgPool2d is one that
            torch cannot apply.
        ValueError: An image has height or width 0, or the float64 sum of a
            channel overflows.

    Sound in floating point: the rounding of the float64 mean and the mean
    of the input's rounding radius are bounded from above and stored as the
    result's rounding radius, so the result with its radius holds the exact
    image of the exact input.
    """
    output_zonos = []
    for zono in sets:
        _require_image_set(layer, zono, ImageZono)
        blocks = _block_pool(layer, zono.height, zono.width)
        if blocks is not None:
            output_zonos.extend(avgpool2d_zono_exact(blocks, [zono], node, options))
            continue
        output_zono = _global_avgpool_imagezono(zono)
        output_zonos.append(output_zono)
    return output_zonos


def _require_image_set(layer, s, image_class) -> None:
    """Refuse a set that is not of the image class the rule answers: a flat
    set has no image shape to average over."""
    if not isinstance(s, image_class):
        raise UnsupportedError(
            f"{type(layer).__name__}: this global average pool rule answers an "
            f"{image_class.__name__} and has no rule for the set type "
            f"{type(s).__name__}; a flat set has no image shape to average over")


def _block_pool(layer, height: int, width: int) -> Optional[nn.AvgPool2d]:
    """The average pool over equal blocks that an nn.AdaptiveAvgPool2d is on
    an image of height x width, or None when the layer averages the whole
    image. The output size is read as torch reads it: an int k is (k, k),
    and None keeps the length of that axis. Where the output size divides
    the image, output pixel i of an axis reads the block
    [i * k, (i + 1) * k) of k = length / size entries, which is an average
    pool with that kernel and stride. The two ONNX classes have no output
    size: they average the whole image.

    Raises:
        ModelError: The output size is one that torch cannot apply.
        UnsupportedError: The output size does not divide the image into
            equal blocks.
    """
    if not isinstance(layer, nn.AdaptiveAvgPool2d):
        return None
    size = layer.output_size
    pair = (size, size) if isinstance(size, int) else size
    if not (isinstance(pair, (tuple, list)) and len(pair) == 2
            and all(v is None or (isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                                  and v >= 0) for v in pair)):
        raise ModelError(
            f"{layer!r}: torch cannot apply this output size; an adaptive average pool "
            f"needs an int or a pair of ints at least 0, each of which may be None")
    out = (height if pair[0] is None else int(pair[0]), width if pair[1] is None else int(pair[1]))
    if out == (1, 1):
        return None
    if 0 in out or height % out[0] or width % out[1]:
        raise UnsupportedError(
            f"{layer!r} on an image of {height} x {width} has no rule: an output of "
            f"{out[0]} x {out[1]} does not divide the image into equal blocks")
    return nn.AvgPool2d(kernel_size=(height // out[0], width // out[1]))


def _require_pixels(s) -> None:
    """Refuse an image of height or width 0: the mean over no pixel has no
    value (torch gives NaN)."""
    if s.height == 0 or s.width == 0:
        raise ValueError(
            f"global average pool of an image of {s.height} x {s.width}: the image has no "
            f"pixel, so the mean of a channel has no value")


def _require_finite(*arrays) -> None:
    """Refuse a result whose float64 sum of a channel overflowed."""
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError(
            "global average pool: the image of the set has an entry that overflows "
            "(the float64 sum of a channel is not finite)")


def _mean_radius(magnitude: np.ndarray, weight: float, radius: np.ndarray) -> np.ndarray:
    """The rounding radius of the channel means, (1, 1, C).

    magnitude is the term magnitude of the input set and radius its
    rounding radius, both (H, W, C); weight is that of the term magnitude.

    np.mean adds the n = H * W entries of a channel in float64 and divides
    the sum once by n. Against the exact mean its error is at most
    gamma_n M + eta / 2, with M the mean of the magnitudes of the entries;
    at a predicate point the center and the generators times the variables
    add up to gamma_n times the mean of the term magnitude plus weight
    times eta / 2. radius_after_linear_map with n terms that are all
    products, the model of a row of n entries 1 / n, bounds more than that.
    One pixel is its own mean: no rounding, and the radius passes on.
    """
    n = magnitude.shape[0] * magnitude.shape[1]
    with np.errstate(over='ignore', invalid='ignore'):
        scale = np.mean(magnitude, axis=(0, 1))
        spread = np.mean(radius, axis=(0, 1)) if np.any(radius) else None
    products = n if n > 1 else 0
    return radius_after_linear_map(scale, spread, n, products, weight).reshape(1, 1, -1)


def _global_avgpool_imagestar(input_star: ImageStar) -> ImageStar:
    """
    The global average pool of one ImageStar.

    V is (H, W, C, nVar+1). Average over H and W dims:
    V_out[0, 0, c, k] = mean(V[:, :, c, k])

    The predicate system is unchanged, so the result shares the input's
    rows and bounds.
    """
    _require_pixels(input_star)
    V = input_star.V  # (H, W, C, nVar+1)

    # Average over spatial dims (0, 1), keep (C, nVar+1)
    with np.errstate(over='ignore', invalid='ignore'):
        V_out = np.ascontiguousarray(np.mean(V, axis=(0, 1), keepdims=True))  # (1, 1, C, nVar+1)
    _require_finite(V_out)

    magnitude, weight = input_star.to_star()._term_magnitude()
    radius = _mean_radius(magnitude.reshape(V.shape[:3]), weight, input_star.rounding_radius)
    return ImageStar._trusted(
        V_out,
        input_star.C,
        input_star.d,
        input_star.predicate_lb,
        input_star.predicate_ub,
        rounding_radius=radius,
    )


def _global_avgpool_imagezono(input_zono: ImageZono) -> ImageZono:
    """
    The global average pool of one ImageZono.

    c is (H*W*C, 1), V is (H*W*C, n_gen).
    Reshape to (H, W, C, ...), average over H and W, flatten back.
    """
    _require_pixels(input_zono)
    h, w, c = input_zono.height, input_zono.width, input_zono.num_channels
    n_gen = input_zono.num_generators

    c_img = input_zono.center       # (H, W, C)
    V_img = input_zono.generators   # (H, W, C, n_gen)

    # Average over spatial dims
    with np.errstate(over='ignore', invalid='ignore'):
        c_out = np.mean(c_img, axis=(0, 1), keepdims=True)    # (1, 1, C)
        V_out = np.mean(V_img, axis=(0, 1), keepdims=True)    # (1, 1, C, n_gen)
    _require_finite(c_out, V_out)

    # Flatten back; the sizes are given, since a zonotope may have no generator
    c_flat = c_out.reshape(c, 1)        # (C, 1)
    V_flat = V_out.reshape(c, n_gen)    # (C, n_gen)

    magnitude = input_zono.to_zono()._term_magnitude()
    radius = _mean_radius(magnitude.reshape(h, w, c), 1.0 + n_gen, input_zono.rounding_radius)
    return ImageZono._trusted(c_flat, V_flat, 1, 1, c, rounding_radius=radius)
