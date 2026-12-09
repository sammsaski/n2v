"""
Reachability of nn.Upsample and of the ONNX Resize (onnx2torch's OnnxResize)
in nearest mode by integer factors.

With factors (f_h, f_w), output pixel (i, j, c) is a copy of input pixel
(i // f_h, j // f_w, c): the block copy. The rules return the exact image of
an ImageStar or an ImageZono under it, copying the stored entries and their
rounding radius and keeping the predicate system. These are refused:
another mode, factors that are not integers, an input image of height or
width 0 (torch refuses such a tensor), an nn.Upsample that gives neither an
output size nor a scale factor (torch refuses such a layer), an nn.Upsample
that gives an output size when the node gives no scales or sizes, a flat
set, a Box, and, where
the node gives the attributes of a Resize, a crop or rounding rules whose
index map is not the block copy (an attribute the node does not give is
unknown and is not checked). A factor below
1, which torch refuses to run, is refused only in the scales of a Resize:
elsewhere 0 gives an image of height or width 0, and a negative factor
raises ValueError.
"""

import math
from fractions import Fraction
from functools import lru_cache

import numpy as np
import torch.nn as nn
from onnx2torch.node_converters.resize import OnnxResize
from typing import List, Optional, Tuple

from n2v.errors import ModelError, UnsupportedError
from n2v.sets import Star, Box
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.reachability.rule import NodeInputs, RuleOptions


def _upsample_factors(layer: nn.Upsample, h_in: int, w_in: int) -> Tuple[int, int]:
    """The integer factors (height, width) of an nn.Upsample on an input of
    h_in x w_in pixels: its scale_factor, or, when the layer gives an output
    size instead, that size divided by the input's height and width.

    Raises:
        NotImplementedError: A factor is not an integer, or the output size
            is not a whole multiple of the input.
    """
    if layer.scale_factor is None:
        size = layer.size
        h_out, w_out = (size, size) if isinstance(size, int) else (size[0], size[1])
        if h_out % h_in or w_out % w_in:
            raise NotImplementedError(
                f"Upsample size {size} is not a whole multiple of the input "
                f"{h_in}x{w_in}"
            )
        return h_out // h_in, w_out // w_in
    sf = layer.scale_factor
    if isinstance(sf, (int, float)):
        factor_h = factor_w = sf
    else:
        factor_h, factor_w = sf[0], sf[1]
    scale_h, scale_w = int(factor_h), int(factor_w)
    if scale_h != factor_h or scale_w != factor_w:
        raise NotImplementedError(
            f"Only integer scale factors are supported, got {sf}"
        )
    return scale_h, scale_w


def _scale_factors_from_onnx(scales, sizes, h_in: int, w_in: int,
                             channels: Optional[int] = None):
    """The integer factors (height, width) given by the scales or the sizes
    input of an ONNX Resize, whose entries are in the order (batch, channel,
    height, width); None when neither is given (an input of fewer than two
    entries counts as not given). The scales come first.

    Raises:
        NotImplementedError: Scales that change the batch or the channel
            entry, or whose height or width factor is not an integer of at
            least 1; sizes whose height or width is not an integer multiple
            of the input's.
        UnsupportedError: Sizes of four entries whose batch entry is not 1 or
            whose channel entry is not `channels` (checked when `channels` is
            given).
    """
    if scales is not None and len(scales) >= 2:
        if [float(s) for s in scales[:-2]] != [1.0] * (len(scales) - 2):
            raise NotImplementedError(
                f"Resize must not scale batch/channel dims, got scales={scales}"
            )
        sh, sw = scales[-2], scales[-1]
        scale_h, scale_w = int(round(sh)), int(round(sw))
        if scale_h != sh or scale_w != sw or scale_h < 1 or scale_w < 1:
            raise NotImplementedError(
                f"Only integer upsampling scale factors are supported, "
                f"got scales={scales}"
            )
        return scale_h, scale_w

    if sizes is not None and len(sizes) >= 2:
        if channels is not None and len(sizes) == 4 and (
                int(sizes[0]) != 1 or int(sizes[1]) != channels):
            raise UnsupportedError(
                f"Resize sizes {sizes} change the batch or the channel count of the "
                f"input (1, {channels}, {h_in}, {w_in}); the rule copies pixels within "
                f"each channel only"
            )
        h_out, w_out = int(sizes[-2]), int(sizes[-1])
        if h_out % h_in or w_out % w_in:
            raise NotImplementedError(
                f"Resize sizes {sizes} are not an integer multiple of the "
                f"input {h_in}x{w_in}"
            )
        return h_out // h_in, w_out // w_in

    return None


_HALF = Fraction(1, 2)
_COORDINATE_RULES = ('half_pixel', 'pytorch_half_pixel', 'align_corners',
                     'asymmetric', 'tf_half_pixel_for_nn')
_NEAREST_RULES = ('round_prefer_floor', 'round_prefer_ceil', 'floor', 'ceil')


def _source_index(ctm: str, nearest_mode: str, x: int, factor: int, n_in: int) -> int:
    """The input index that output index x reads along one axis of an ONNX
    Resize in nearest mode, by the formula of the ONNX specification, in
    exact fractions: the input coordinate of x under the coordinate rule,
    rounded by the nearest rule and clamped to the input."""
    n_out = factor * n_in
    if ctm == 'asymmetric':
        coordinate = Fraction(x, factor)
    elif ctm == 'tf_half_pixel_for_nn':
        coordinate = (x + _HALF) / factor
    elif ctm == 'align_corners':
        coordinate = Fraction(x * (n_in - 1), n_out - 1) if n_out > 1 else Fraction(0)
    elif ctm == 'pytorch_half_pixel' and n_out == 1:
        coordinate = Fraction(0)
    else:
        coordinate = (x + _HALF) / factor - _HALF
    whole = math.floor(coordinate)
    part = coordinate - whole
    if part == 0 or nearest_mode == 'floor':
        index = whole
    elif nearest_mode == 'ceil':
        index = whole + 1
    elif nearest_mode == 'round_prefer_floor':
        index = whole if part <= _HALF else whole + 1
    else:
        index = whole if part < _HALF else whole + 1
    return min(max(index, 0), n_in - 1)


@lru_cache(maxsize=None)
def _is_block_copy(ctm: str, nearest_mode: str, factor: int, n_in: int) -> bool:
    """Whether output index x reads input index x // factor for every x of
    one axis."""
    return all(_source_index(ctm, nearest_mode, x, factor, n_in) == x // factor
               for x in range(factor * n_in))


def _check_rounding_rule(ctm: str, nearest_mode: str, factors: Tuple[int, int],
                         lengths: Tuple[int, int]) -> None:
    """Refuse a pair of rules whose index map is not the block copy.

    Raises:
        UnsupportedError: A rule is not one of the ONNX specification, or
            output (i, j) does not read input (i // factor_h, j // factor_w).
    """
    if ctm not in _COORDINATE_RULES or nearest_mode not in _NEAREST_RULES:
        raise UnsupportedError(
            f"Resize with coordinate_transformation_mode '{ctm}' and nearest_mode "
            f"'{nearest_mode}' has no rule; known are {_COORDINATE_RULES} and {_NEAREST_RULES}"
        )
    for factor, n_in in zip(factors, lengths):
        if not _is_block_copy(ctm, nearest_mode, factor, n_in):
            raise UnsupportedError(
                f"Resize with coordinate_transformation_mode '{ctm}' and nearest_mode "
                f"'{nearest_mode}' at factors {factors} on an input of {lengths[0]}x"
                f"{lengths[1]} reads other pixels than the block copy, the only map "
                f"the rule has"
            )


def _resolve_scale_factors(layer: nn.Module, h_in: int, w_in: int, channels: int,
                           node: NodeInputs) -> Tuple[int, int]:
    """The integer factors (height, width) of the block copy that the layer
    computes on an input of h_in x w_in pixels and `channels` channels. An
    image of height or width 0 is refused first, as torch refuses such a
    tensor; then the mode is checked before anything else is read.

    An nn.Upsample copies by its own scale_factor; scales or sizes in the
    node's constants must agree with it. An nn.Upsample that gives an output
    size instead is answered only when the node gives scales or sizes: the
    size must be a whole multiple of the input, and the constants must agree
    with the factors of that multiple. An OnnxResize reads the constants
    'scales' or 'sizes' of its node, which its module does not hold, and the
    arguments 'coordinate_transformation_mode' and 'nearest_mode' of the
    node: 'tf_crop_and_resize' is refused, and when both are given their
    index map must be the block copy. An argument that is not given is
    unknown, and the factors alone decide.

    Raises:
        NotImplementedError: The layer is neither an nn.Upsample nor an
            OnnxResize, its mode is not nearest, or its factors are not
            integers or cannot be read (an OnnxResize without scales or
            sizes, an nn.Upsample that gives an output size and a node
            without scales or sizes).
        UnsupportedError: See `_scale_factors_from_onnx` and
            `_check_rounding_rule`; an nn.Upsample handed other factors than
            its own; a crop.
        ModelError: The image has height or width 0, or an nn.Upsample
            gives neither an output size nor a scale factor (torch refuses
            both).
    """
    if h_in == 0 or w_in == 0:
        raise ModelError(
            f"{type(layer).__name__} cannot be applied to an image of height {h_in} "
            f"and width {w_in}: torch refuses an input of height or width 0"
        )
    if isinstance(layer, nn.Upsample):
        if layer.mode != 'nearest':
            raise NotImplementedError(
                f"Only nearest-neighbor upsampling is supported, got '{layer.mode}'"
            )
        if layer.size is None and layer.scale_factor is None:
            raise ModelError(
                f"{type(layer).__name__} gives neither an output size nor a scale "
                f"factor; torch refuses to run such a layer"
            )
        graph = _scale_factors_from_onnx(
            node.constants.get('scales'), node.constants.get('sizes'), h_in, w_in)
        if layer.scale_factor is None and graph is None:
            raise NotImplementedError(
                "Upsample with an explicit output size is answered only with the "
                "scales or sizes of its node; use scale_factor instead"
            )
        factors = _upsample_factors(layer, h_in, w_in)
        if graph is not None and graph != factors:
            raise UnsupportedError(
                f"{type(layer).__name__} copies by its own factors {factors}; the scales or "
                f"sizes of the node give {graph}, which no rule of an Upsample module reads"
            )
        return factors
    if isinstance(layer, OnnxResize):
        if layer.onnx_mode != 'nearest':
            raise NotImplementedError(
                f"Only nearest-neighbor resize is supported, got '{layer.onnx_mode}'"
            )
        ctm = node.arguments.get('coordinate_transformation_mode')
        nearest_mode = node.arguments.get('nearest_mode')
        if ctm == 'tf_crop_and_resize':
            raise UnsupportedError(
                "Resize with coordinate_transformation_mode 'tf_crop_and_resize' "
                "has no rule: its output depends on the region of interest"
            )
        factors = _scale_factors_from_onnx(
            node.constants.get('scales'), node.constants.get('sizes'), h_in, w_in, channels)
        if factors is None:
            raise NotImplementedError(
                "Cannot determine Resize scale factors from the module alone "
                "(OnnxResize needs scales/sizes from the ONNX graph); expected "
                "resize_scales to be supplied by the reach driver"
            )
        if ctm is not None and nearest_mode is not None:
            _check_rounding_rule(ctm, nearest_mode, factors, (h_in, w_in))
        return factors
    raise NotImplementedError(
        f"Cannot extract scale factors from layer type: {type(layer).__name__}"
    )


def _repeat_blocks(array: np.ndarray, scale_h: int, scale_w: int) -> np.ndarray:
    """The block copy of an array whose first two axes are height and width:
    entry (i, j, ...) of the result is entry (i // scale_h, j // scale_w, ...)
    of `array`. A new C-order array of the same type."""
    return np.repeat(np.repeat(array, scale_h, axis=0), scale_w, axis=1)


def upsample_star_exact(layer: nn.Module, sets: List, node: NodeInputs,
                        options: RuleOptions) -> List:
    """The exact image of each ImageStar under the block copy of nearest
    upsampling: V copied by blocks along height and width, the predicate
    system (C, d and the predicate bounds) kept with the input's provenance
    token.

    Sound in floating point: a copy does no arithmetic, so every stored entry
    of the result is a stored entry of the input, and the rounding radius of
    each entry is copied with it. An empty set, a predicate box that is not
    finite and an image without channels (a set of dimension 0) are copied
    as they are. An image of height or width 0 is refused, as torch refuses
    such a tensor.

    Args:
        layer: nn.Upsample or OnnxResize in nearest mode.
        sets: ImageStars.
        node: The constants 'scales' and 'sizes' and the arguments
            'coordinate_transformation_mode' and 'nearest_mode', read as
            `_resolve_scale_factors` says. The other fields are not read.
        options: Not read.

    Returns:
        One ImageStar per input set, of (H scale_h, W scale_w, C) entries.

    Raises:
        NotImplementedError: The layer has no block copy here (see
            `_resolve_scale_factors`, whose UnsupportedError is a
            NotImplementedError), or a set is a flat Star, which has no
            image shape.
        ModelError: A set is an image of height or width 0, or the layer
            is an nn.Upsample that gives neither an output size nor a scale
            factor.
        TypeError: A set is neither an ImageStar nor a Star (a direct call
            only: the entry refuses a list of two set types).
    """
    output_stars = []

    for star in sets:
        if isinstance(star, ImageStar):
            scale_h, scale_w = _resolve_scale_factors(
                layer, star.height, star.width, star.num_channels, node)

            output_star = ImageStar._trusted(
                _repeat_blocks(star.V, scale_h, scale_w),
                star.C, star.d, star.predicate_lb, star.predicate_ub,
                rounding_radius=_repeat_blocks(star.rounding_radius, scale_h, scale_w),
                token=star.token)
            output_stars.append(output_star)
        elif isinstance(star, Star):
            raise NotImplementedError(
                "Upsample on flat Star requires known spatial dimensions. "
                "Use ImageStar for spatial operations."
            )
        else:
            raise TypeError(f"upsample_star_exact expects Star or ImageStar, got {type(star)}")

    return output_stars


def upsample_zono_exact(layer: nn.Module, sets: List, node: NodeInputs,
                        options: RuleOptions) -> List:
    """The exact image of each ImageZono under the block copy of nearest
    upsampling: the center and every generator copied by blocks along height
    and width.

    Sound in floating point: a copy does no arithmetic, so every stored entry
    of the result is a stored entry of the input, and the rounding radius of
    each entry is copied with it. A set without generators and an image
    without channels (a set of dimension 0) are copied as they are. An image
    of height or width 0 is refused, as torch refuses such a tensor.

    Args:
        layer: nn.Upsample or OnnxResize in nearest mode.
        sets: ImageZonos.
        node: The constants 'scales' and 'sizes' and the arguments
            'coordinate_transformation_mode' and 'nearest_mode', read as
            `_resolve_scale_factors` says. The other fields are not read.
        options: Not read.

    Returns:
        One ImageZono per input set, of (H scale_h, W scale_w, C) entries.

    Raises:
        NotImplementedError: The layer has no block copy here (see
            `_resolve_scale_factors`, whose UnsupportedError is a
            NotImplementedError), or a set is not an ImageZono (a flat Zono
            has no image shape).
        ModelError: A set is an image of height or width 0, or the layer
            is an nn.Upsample that gives neither an output size nor a scale
            factor.
    """
    output_zonos = []

    for zono in sets:
        if isinstance(zono, ImageZono):
            scale_h, scale_w = _resolve_scale_factors(
                layer, zono.height, zono.width, zono.num_channels, node)

            h_in, w_in, c_in = zono.height, zono.width, zono.num_channels
            n_gen = zono.V.shape[1]

            # The stored rows are in the order (height, width, channel).
            c_up = _repeat_blocks(zono.c.reshape(h_in, w_in, c_in, 1), scale_h, scale_w)
            V_up = _repeat_blocks(zono.V.reshape(h_in, w_in, c_in, n_gen), scale_h, scale_w)

            # Explicit sizes: a set without generators has V of size 0, from
            # which reshape cannot infer the entry count.
            n_out = h_in * scale_h * w_in * scale_w * c_in
            output_zono = ImageZono._trusted(
                c_up.reshape(n_out, 1), V_up.reshape(n_out, n_gen),
                h_in * scale_h, w_in * scale_w, c_in,
                rounding_radius=_repeat_blocks(zono.rounding_radius, scale_h, scale_w))
            output_zonos.append(output_zono)
        else:
            raise NotImplementedError(
                "Upsample on flat Zono requires known spatial dimensions. "
                "Use ImageZono for spatial operations."
            )

    return output_zonos


def upsample_box_exact(layer: nn.Module, sets: List[Box], node: NodeInputs,
                       options: RuleOptions) -> List[Box]:
    """Refuses every call: a Box carries no image shape, so the height and
    width that the factors apply to are not known. Its rule would copy the
    interval of each entry to its block.

    Args:
        layer: nn.Upsample or OnnxResize.
        sets: Boxes.
        node: Not read.
        options: Not read.

    Raises:
        NotImplementedError: Always.
    """
    raise NotImplementedError(
        "Upsample on Box requires known spatial dimensions. "
        "Use ImageStar or ImageZono for spatial operations."
    )
