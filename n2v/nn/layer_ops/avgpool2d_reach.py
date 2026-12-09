"""
The rules of AvgPool2d: nn.AvgPool2d, and the ONNX AveragePool that the
loader turns into one.

Average pooling is linear and has no bias: each output entry is the sum of
the input entries in its window over a divisor that depends on the window,
not on the data. The rules of the ImageStar and the ImageZono therefore
return the exact image in real arithmetic: the center and every generator
are pooled alike, over the same predicate variables. They pool in float64 by
the layer's own torch operation, so the windows and the divisors are the
layer's (padding, ceil_mode, count_include_pad, divisor_override). The
rounding of that arithmetic is bounded and carried in the rounding radius of
the result, with the radius of the input (n2v.sets._rounding).

A Box, a Hexatope or an Octatope carries no image shape on which to place
the windows; their rules are not written and refuse.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
from functools import partial
from typing import List
from n2v.sets import Star, ImageStar, ImageZono, Box, Hexatope, Octatope
from n2v.reachability.layers._image_maps import map_basis_columns
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.errors import ModelError, UnsupportedError
from n2v.sets._rounding import radius_after_linear_map

# Profiler hook (no-op when profiling is disabled)
from n2v.profiling import region, OPERATION


def _check_ceil_mode_divisor(layer: nn.AvgPool2d, in_hw, out_hw) -> None:
    """Refuse a pool whose border divisor torch and ONNX disagree on.

    With ``ceil_mode=True`` the last window along an axis can overhang the
    padded input. With ``count_include_pad=True`` torch divides such a
    window by its part inside the padded input, while ONNX AveragePool (as
    onnxruntime evaluates it) divides by the full kernel area. onnx2torch
    copies both flags into ``nn.AvgPool2d``, so a converted layer then
    computes a different function than the ONNX model, and the layer
    cannot tell which of the two is meant; verifying either could certify
    a property the other violates. ``divisor_override`` exists only in
    torch and fixes every divisor, so it is not affected."""
    if not (layer.ceil_mode and layer.count_include_pad) \
            or layer.divisor_override is not None:
        return
    kernel, stride = _pair(layer.kernel_size), _pair(layer.stride)
    padding = _pair(layer.padding)
    for n, o, k, s, p in zip(in_hw, out_hw, kernel, stride, padding):
        if (int(o) - 1) * s + k > int(n) + 2 * p:
            raise NotImplementedError(
                "AvgPool2d with ceil_mode=True and count_include_pad=True "
                "has a window that overhangs the padded input; torch and "
                "ONNX AveragePool divide that window differently")


def _pair_of(value, name: str, layer: nn.AvgPool2d):
    """A kernel size, stride or padding of the layer as (height, width), read
    as torch reads it: one number for both axes, or a sequence of one or two
    numbers."""
    if isinstance(value, (tuple, list)):
        if len(value) in (1, 2):
            return int(value[0]), int(value[-1])
        raise ModelError(f"{layer}: the {name} must be one number or two, got {value!r}")
    return int(value), int(value)


def _output_size(layer: nn.AvgPool2d, chw) -> tuple:
    """The height and width of the layer's output on an image of shape
    (C, H, W), by torch's rule for the length of a pooled axis.

    Raises:
        ModelError: torch cannot apply the layer to such an image: an image
            with no row or no column (torch refuses it for every pool), a
            kernel size or a stride below 1, a negative padding or one above
            half the kernel, a divisor of 0, or an axis with no window.
    """
    kernel = _pair_of(layer.kernel_size, "kernel size", layer)
    stride = layer.stride
    stride = kernel if stride is None or (isinstance(stride, (tuple, list)) and not stride) \
        else _pair_of(stride, "stride", layer)
    padding = _pair_of(layer.padding, "padding", layer)

    def refuse(reason):
        return ModelError(f"{layer} cannot be applied to an image of (C, H, W) = {chw}: {reason}")

    if chw[1] == 0 or chw[2] == 0:
        raise refuse("the image has no row or no column, and torch refuses such an image for "
                     "every pool")
    if layer.divisor_override is not None and layer.divisor_override == 0:
        raise refuse("the divisor is 0")
    size = []
    for n, k, s, p, axis in zip(chw[1:], kernel, stride, padding, ("height", "width")):
        if k < 1 or s < 1:
            raise refuse(f"the kernel size and the stride along the {axis} must be at least 1")
        if p < 0 or 2 * p > k:
            raise refuse(f"the padding along the {axis} must be between 0 and half the kernel size")
        out = (n + 2 * p - k + (s - 1 if layer.ceil_mode else 0)) // s + 1
        if layer.ceil_mode and (out - 1) * s >= n + p:
            # torch drops a last window that would start in the padding
            out -= 1
        if out < 1:
            raise refuse(f"the kernel does not fit the padded image along the {axis}")
        size.append(out)
    return tuple(size)


def _avg_pool(layer: nn.AvgPool2d, x: torch.Tensor) -> torch.Tensor:
    """The layer's own average pooling of an NCHW batch.

    Padding, ceil_mode, count_include_pad and divisor_override are all
    passed through, so every border window is divided exactly as the layer
    divides it. ONNX AveragePool defaults to count_include_pad=0 (a border
    window averages only its in-image entries); padding by hand and then
    pooling with padding=0 would divide by the full kernel area instead. The
    divisor of each output position does not depend on the data, so the op
    is linear and applies column-wise to a star or zonotope basis exactly.

    Before torch runs, the layer is checked against the image: a layer that
    torch cannot apply to it, or an image without a row or a column, which
    torch refuses for every pool, raises ModelError, and a layer whose
    divisor is ambiguous between torch and ONNX raises NotImplementedError
    (_check_ceil_mode_divisor)."""
    out_hw = _output_size(layer, tuple(int(v) for v in x.shape[-3:]))
    _check_ceil_mode_divisor(layer, x.shape[-2:], out_hw)
    return F.avg_pool2d(x, layer.kernel_size, stride=layer.stride,
                        padding=layer.padding, ceil_mode=layer.ceil_mode,
                        count_include_pad=layer.count_include_pad,
                        divisor_override=layer.divisor_override)


def _pool_columns(layer: nn.AvgPool2d, pool, V: np.ndarray) -> np.ndarray:
    """pool(layer, .) applied to every basis column of V, (H, W, C, n), in
    float64. An image without channels has a pooled image without channels;
    torch refuses such a tensor, so its shape comes from _output_size."""
    h, w, c, n = V.shape
    if c == 0:
        h_out, w_out = _output_size(layer, (c, h, w))
        return np.zeros((h_out, w_out, 0, n))
    return map_basis_columns(partial(pool, layer), V)


def _abs_pool(layer: nn.AvgPool2d, x: torch.Tensor) -> torch.Tensor:
    """The pool with the size of each divisor in place of the divisor: the
    window sum over |divisor|. Applied to sizes of entries, it gives the
    size that the pool can reach, also under a negative divisor_override."""
    divisor = layer.divisor_override
    return F.avg_pool2d(x, layer.kernel_size, stride=layer.stride,
                        padding=layer.padding, ceil_mode=layer.ceil_mode,
                        count_include_pad=layer.count_include_pad,
                        divisor_override=None if divisor is None else abs(divisor))


def _pooled_radius(layer: nn.AvgPool2d, magnitude: np.ndarray, weight: float,
                   radius: np.ndarray) -> np.ndarray:
    """The rounding radius of the pooled set, (H', W', C).

    Each output entry is a window sum divided once, at most kh * kw terms
    and one division: kh * kw + 1 roundings, counted as that many terms that
    all can round (n2v.sets._rounding, radius_after_linear_map). The pool of
    the sizes applied to the term magnitude bounds what the rounding scales
    with; applied to the input radius it carries that radius through the
    pool.

    Args:
        layer: The pool
        magnitude: The term magnitude of the input set, (H, W, C)
        weight: The weight of the input set's predicate variables
        radius: The rounding radius of the input set, (H, W, C)
    """
    kh, kw = _pair_of(layer.kernel_size, "kernel size", layer)
    terms = kh * kw + 1
    carried = bool(np.any(radius))
    columns = np.stack([magnitude, radius] if carried else [magnitude], axis=3)
    pooled = _pool_columns(layer, _abs_pool, columns)
    return radius_after_linear_map(pooled[..., 0], pooled[..., 1] if carried else None,
                                   terms, terms, weight)


def _refuse_overflow(layer: nn.AvgPool2d, pooled: np.ndarray) -> None:
    """Refuse a result with an entry that overflowed (a window sum under a
    small divisor can)."""
    if not np.all(np.isfinite(pooled)):
        raise ValueError(f"The image of the set under {layer} has an entry that overflows")


def _no_image_shape(layer: nn.AvgPool2d, s, rule_set: str) -> UnsupportedError:
    """The refusal of a set that the rule does not take."""
    return UnsupportedError(
        f"{layer} has no rule for a set of type {type(s).__name__} here: this rule takes an "
        f"{rule_set}, whose image shape places the windows of the pool")


def _not_written(layer: nn.AvgPool2d, kind: str) -> UnsupportedError:
    """The refusal of a set type whose rule is not written."""
    return UnsupportedError(
        f"{layer} has no rule for a set of type {kind}: the rule is not written, because "
        f"such a set carries no image shape on which to place the windows of the pool")


def avgpool2d_star_exact(
    layer: nn.AvgPool2d,
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions
) -> List[Star]:
    """
    The image of each ImageStar under the pool, exact in real arithmetic.

    The center and every generator are pooled; the rows and the predicate
    bounds are the input's (shared), so the result keeps the input's
    provenance token. An image without channels gives the pooled image
    shape without channels.

    Sound in floating point: the rounding of the window sums and the
    divisions, bounded per entry from the term magnitude of the input, and
    the input's radius carried through the pool with the size of each
    divisor, make the rounding radius of the result, which with it holds the
    exact image of the exact input. On a direct call with a star whose
    predicate box is not finite, an entry that an unbounded variable reaches
    gets an infinite radius.

    Args:
        layer: The pool
        sets: The input ImageStars
        node: Not read; the pool needs nothing from the node besides its
            first operand.
        options: Not read; the image of a pool does not depend on any
            option of the run.

    Returns:
        One ImageStar per input set, in the order of the list.

    Raises:
        UnsupportedError: a set that is not an ImageStar.
        ModelError: torch cannot apply the layer to the image: a kernel
            larger than the padded image, a padding above half the kernel, a
            kernel size or a stride below 1, a negative padding, a divisor
            of 0, or an image without a row or a column, which torch refuses
            for every pool.
        NotImplementedError: ceil_mode and count_include_pad with a last
            window that overhangs the padded input, which torch and ONNX
            AveragePool divide differently.
        ValueError: an entry of the result that overflows.
    """
    output_stars = []
    for star in sets:
        if not isinstance(star, ImageStar):
            raise _no_image_shape(layer, star, "ImageStar")
        with region("avgpool2d", OPERATION):
            output_star = _avgpool2d_imagestar_4d(layer, star)
        output_stars.append(output_star)
    return output_stars


def _avgpool2d_imagestar_4d(layer: nn.AvgPool2d, input_star: ImageStar) -> ImageStar:
    """The image of one ImageStar under the pool, with its rounding radius
    (avgpool2d_star_exact). The pool applies to the 4D V, (H, W, C, nVar+1),
    column by column: pool(c + V a) = pool(c) + pool(V) a."""
    # V is 4D: (H, W, C, nVar+1) -> (H_out, W_out, C, nVar+1)
    V_out = _pool_columns(layer, _avg_pool, input_star.V)
    _refuse_overflow(layer, V_out)
    magnitude, weight = input_star.to_star()._term_magnitude()
    radius = _pooled_radius(layer, magnitude.reshape(input_star.get_image_shape()), weight,
                            input_star.rounding_radius)
    # The predicate system is the input's, so the result keeps its token.
    return ImageStar._trusted(V_out, input_star.C, input_star.d, input_star.predicate_lb,
                              input_star.predicate_ub, rounding_radius=radius,
                              token=input_star.token)


def avgpool2d_zono_exact(layer: nn.AvgPool2d, sets: List[ImageZono], node: NodeInputs,
                         options: RuleOptions) -> List[ImageZono]:
    """
    The image of each ImageZono under the pool, exact in real arithmetic.

    The center and the generators are pooled in one pass. An image without
    channels gives the pooled image shape without channels.

    Sound in floating point: the rounding of the window sums and the
    divisions, bounded per entry from the term magnitude of the input, and
    the input's radius carried through the pool with the size of each
    divisor, make the rounding radius of the result, which with it holds the
    exact image of the exact input.

    Args:
        layer: The pool
        sets: The input ImageZonos
        node: Not read; the pool needs nothing from the node besides its
            first operand.
        options: Not read; the image of a pool does not depend on any
            option of the run.

    Returns:
        One ImageZono per input set, in the order of the list.

    Raises:
        UnsupportedError: a set that is not an ImageZono.
        ModelError, NotImplementedError, ValueError: as avgpool2d_star_exact.
    """
    output_zonos = []
    for zono in sets:
        if not isinstance(zono, ImageZono):
            raise _no_image_shape(layer, zono, "ImageZono")
        h_in, w_in, c_in = zono.height, zono.width, zono.num_channels
        n_gen = zono.V.shape[1]

        # Pool the center and the generators in one pass, image layout (H, W, C, n)
        basis = np.hstack([zono.c, zono.V]).reshape(h_in, w_in, c_in, n_gen + 1)
        pooled = _pool_columns(layer, _avg_pool, basis)
        _refuse_overflow(layer, pooled)
        h_out, w_out = pooled.shape[:2]
        radius = _pooled_radius(layer, zono.to_zono()._term_magnitude().reshape(h_in, w_in, c_in),
                                1.0 + n_gen, zono.rounding_radius)
        pooled = pooled.reshape(h_out * w_out * c_in, n_gen + 1)
        output_zono = ImageZono._trusted(
            np.ascontiguousarray(pooled[:, :1]), np.ascontiguousarray(pooled[:, 1:]),
            h_out, w_out, c_in, rounding_radius=radius)
        output_zonos.append(output_zono)

    return output_zonos


def avgpool2d_box_approx(layer: nn.AvgPool2d, sets: List[Box], node: NodeInputs,
                         options: RuleOptions) -> List[Box]:
    """
    The rule of the pool for a Box: not written, so it always refuses.

    The rule would be interval arithmetic over the windows, which mixes
    entries and so gives a box that holds the image. A flat Box carries no
    image shape on which to place the windows.

    Args:
        layer: The pool
        sets: The input Boxes
        node: Not read.
        options: Not read.

    Raises:
        UnsupportedError: always.
    """
    raise _not_written(layer, "Box")


def avgpool2d_hexatope_exact(layer: nn.AvgPool2d, sets: List[Hexatope], node: NodeInputs,
                             options: RuleOptions) -> List[Hexatope]:
    """
    The rule of the pool for a Hexatope: not written, so it always refuses.

    The rule would be the pool as an affine map of the center and the
    generators, exact in real arithmetic. A Hexatope carries no image shape
    on which to place the windows.

    Args:
        layer: The pool
        sets: The input Hexatopes
        node: Not read.
        options: Not read.

    Raises:
        UnsupportedError: always.
    """
    raise _not_written(layer, "Hexatope")


def avgpool2d_octatope_exact(layer: nn.AvgPool2d, sets: List[Octatope], node: NodeInputs,
                             options: RuleOptions) -> List[Octatope]:
    """
    The rule of the pool for an Octatope: not written, so it always refuses.

    The rule would be the pool as an affine map of the center and the
    generators, exact in real arithmetic. An Octatope carries no image shape
    on which to place the windows.

    Args:
        layer: The pool
        sets: The input Octatopes
        node: Not read.
        options: Not read.

    Raises:
        UnsupportedError: always.
    """
    raise _not_written(layer, "Octatope")
