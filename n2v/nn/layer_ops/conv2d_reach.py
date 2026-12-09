"""
The rules of Conv2d.

A convolution without its bias is a linear map of the image. The image of a
set under the layer is therefore exact in real arithmetic: the center takes
the convolution plus the bias, and each generator the convolution without
the bias, over the same predicate variables. The convolution is that of
nn.Conv2d (`_conv_forward`), with the layer's padding mode, stride,
dilation and groups. A layer whose class or instance replaces
`_conv_forward` is refused: the rounding radius of the rules describes the
convolution of nn.Conv2d alone.

Conv2d has a rule for the image star and one for the image zonotope. The
rules for a Box, a Hexatope and an Octatope refuse until they are written:
each needs the image shape of the entries of a flat set.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Callable, List, Optional, Tuple
from n2v.errors import ModelError, UnsupportedError
from n2v.sets import Box, ImageStar, ImageZono, Hexatope, Octatope
from n2v.reachability.layers._image_maps import kernel_area, map_basis_columns
from n2v.reachability.layers._parameters import float64_params
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets._rounding import radius_after_linear_map

# Profiler hook (no-op when profiling is disabled)
from n2v.profiling import region, count, OPERATION, is_enabled


def _conv2d_op(layer: nn.Conv2d,
               weight: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """The layer's convolution, without bias, as a function of an NCHW
    batch. ``_conv_forward`` applies the layer's own padding mode: a mode
    other than 'zeros' copies border entries before a padding-free
    convolution (still linear), and zero-padding instead would convolve a
    different function."""
    def conv(x: torch.Tensor) -> torch.Tensor:
        return layer._conv_forward(x, weight, None)
    return conv


def _check_stock_convolution(layer: nn.Conv2d, rule: str) -> None:
    """Refuse a layer whose convolution is not that of nn.Conv2d.

    The rules map every column by the layer's `_conv_forward` and bound the
    rounding of the convolution of nn.Conv2d. A class or an instance that
    replaces `_conv_forward` may compute another function, or round in
    another way, so it is refused whatever its replacement computes.

    Raises:
        UnsupportedError: The class of the layer or the layer itself
            replaces `_conv_forward`.
    """
    if (getattr(type(layer), '_conv_forward', None) is not nn.Conv2d._conv_forward
            or '_conv_forward' in vars(layer)):
        raise UnsupportedError(
            f"{rule} maps the convolution of nn.Conv2d only, and {type(layer).__name__} replaces "
            f"_conv_forward (by its class or on the instance): the rounding radius of the rule "
            f"describes the convolution of nn.Conv2d alone")


def _parameters(layer: nn.Conv2d) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The weight and the bias (or None) in float64. A layer without input
    channels gets no bias: torch maps an image without channels to an
    output without channels, whatever the layer's output channels."""
    weight, bias = float64_params(layer)
    if layer.in_channels == 0:
        bias = None
    return weight, bias


def _no_rule(item, position: int, rule: str, takes: str) -> UnsupportedError:
    """The refusal of a set that a rule of Conv2d has no answer for."""
    return UnsupportedError(
        f"{rule} maps {takes}, and set {position} of the list is of type "
        f"{type(item).__name__}: Conv2d has a rule under the method 'exact' for an ImageStar and "
        f"an ImageZono only, because a convolution needs the image shape of the set")


def _check_image_fits(layer: nn.Conv2d, height: int, width: int, channels: int) -> None:
    """Refuse an image that torch cannot convolve with the layer, before any
    torch call.

    The conditions are torch's, per spatial axis, with the two pads of the
    axis as the layer applies them: the axis is not empty; zero padding
    takes no negative pad; reflect padding needs each pad below the size of
    the axis, and circular padding each pad at most that size; in every
    mode the padded axis must hold the dilated kernel. A negative pad of the
    other modes crops. An image without channels (a layer without input
    channels) is the exception: torch pads it in neither the reflect nor
    the replicate mode, and an empty axis is allowed when the padding fills
    it.

    Raises:
        ModelError: The image has another channel count than the layer
            takes, or torch cannot pad or convolve it; the message names
            the layer, the image size and the condition.
    """
    size = f"height {height}, width {width}, channels {channels}"
    if channels != layer.in_channels:
        raise ModelError(
            f"{layer!r} cannot be applied to the image of the set ({size}): the layer takes "
            f"{layer.in_channels} channels")
    w_lo, w_hi, h_lo, h_hi = layer._reversed_padding_repeated_twice
    mode = layer.padding_mode
    if channels == 0 and mode in ('reflect', 'replicate'):
        raise ModelError(
            f"{layer!r} cannot be applied to the image of the set ({size}): torch pads no image "
            f"without channels in the {mode} mode")
    axes = (("height", height, h_lo, h_hi, layer.kernel_size[0], layer.dilation[0]),
            ("width", width, w_lo, w_hi, layer.kernel_size[1], layer.dilation[1]))
    for axis, n, lo, hi, kernel, dilation in axes:
        span = dilation * (kernel - 1) + 1
        if n < 1 and channels > 0:
            problem = f"the {axis} is 0"
        elif mode == 'zeros' and min(lo, hi) < 0:
            problem = f"the zero padding ({lo}, {hi}) of the {axis} is negative"
        elif mode == 'reflect' and max(lo, hi) >= n:
            problem = f"the reflect padding ({lo}, {hi}) of the {axis} is not below the {axis}"
        elif mode == 'circular' and max(lo, hi) > n:
            problem = f"the circular padding ({lo}, {hi}) of the {axis} exceeds the {axis}"
        elif n + lo + hi < span:
            problem = (f"the padded {axis} {n + lo + hi} is smaller than the dilated kernel, "
                       f"which spans {span}")
        else:
            continue
        raise ModelError(f"{layer!r} cannot be applied to the image of the set ({size}): {problem}")


def _absolute_convolution(layer: nn.Conv2d, abs_weight: torch.Tensor,
                          X: np.ndarray) -> np.ndarray:
    """The layer's convolution by the absolute weights of every column of X,
    (H, W, C, k), whose numbers are not negative: sum_j |w_ij| x_j per output
    entry, as torch's float64 sums, (H', W', C', k). Zero times +inf counts
    as zero: an entry is +inf where a weight that is not zero meets a +inf."""
    finite = np.isfinite(X)
    sums = map_basis_columns(_conv2d_op(layer, abs_weight), np.where(finite, X, 0.0),
                             kernel_area(layer))
    if not finite.all():
        meets = map_basis_columns(_conv2d_op(layer, (abs_weight != 0.0).to(torch.float64)),
                                  (~finite).astype(np.float64), kernel_area(layer))
        sums = np.where(meets > 0.0, np.inf, sums)
    return sums


def _rounding_radius(layer: nn.Conv2d, weight: torch.Tensor, bias: Optional[torch.Tensor],
                     magnitude: np.ndarray, weight_sum: float, radius: np.ndarray) -> np.ndarray:
    """The rounding radius of the image of one set under the layer, (H', W',
    C'), by the rule of a linear map that is not written as a matrix
    (radius_after_linear_map of n2v.sets._rounding).

    Each output entry of the center and of a generator is a float64 sum of
    at most (in_channels / groups) * kh * kw products of a weight and an
    input entry, and the center adds the bias. The scale of an entry is the
    convolution of the input's term magnitude by the absolute weights plus
    the absolute bias, and its spread the convolution of the input's radius
    by the absolute weights; both are float64 sums of the convolution's own
    terms.

    Args:
        magnitude: The term magnitude of the input, (H, W, C); +inf allowed
        weight_sum: 1 + sum_j max|a_j| over the predicate variables
        radius: The rounding radius of the input, (H, W, C)
    """
    terms = kernel_area(layer) * (layer.in_channels // layer.groups)
    # Both columns go through one call even when the radius is 0: torch's
    # float64 convolution of a single image can run far slower than that of
    # two.
    sums = _absolute_convolution(layer, weight.abs(), np.stack([magnitude, radius], axis=-1))
    scale = sums[..., 0]
    biased = None
    if bias is not None:
        b = bias.numpy()
        with np.errstate(over='ignore'):
            scale = scale + np.abs(b)
        biased = np.broadcast_to(b != 0.0, scale.shape)
    spread = sums[..., 1] if np.any(radius) else None
    return radius_after_linear_map(scale, spread, terms, terms, weight_sum, biased)


def _check_finite(layer: nn.Conv2d, *arrays: np.ndarray) -> None:
    """Refuse a result with an entry that is not finite."""
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError(
            f"The image of the set under {layer!r} has an entry that is not finite: an entry "
            f"overflows, or a weight or the bias of the layer is not finite")


def conv2d_star_exact(
    layer: nn.Conv2d,
    sets: List[ImageStar],
    node: NodeInputs,
    options: RuleOptions
) -> List[ImageStar]:
    """
    The image of each image star under the layer, exact in real arithmetic.

    The center is convolved and takes the bias, each generator is convolved
    without it, and the predicate system (variables, rows and bounds) is
    the input's, so each result keeps the input's provenance token. A star
    whose predicate box is not finite is answered too; an entry fed by a
    variable without a finite bound then gets the radius +inf. A layer
    without input channels maps an image without channels to the shape of
    torch's output, which has no channel either.

    Sound in floating point: the convolution runs in float64, and the
    rounding radius of each result bounds the rounding of that arithmetic
    and carries the input's radius through the convolution by the absolute
    weights.

    Args:
        layer: The nn.Conv2d
        sets: Image stars
        node: Not read; the convolution needs nothing from the node besides
            its first operand.
        options: Not read; the image of a convolution does not depend on
            any option of the run.

    Returns:
        One image star per input set, in the order of the list.

    Raises:
        UnsupportedError: The layer's class or the layer replaces
            `_conv_forward`; or a set is not an image star.
        ModelError: torch cannot apply the layer to the image of a set:
            another channel count, an empty axis, or a padding or a
            dilated kernel that does not fit (_check_image_fits).
        ValueError: An entry of a result is not finite (an overflow, or a
            parameter of the layer that is not finite).
    """
    _check_stock_convolution(layer, "conv2d_star_exact")
    output_stars = []

    for position, star in enumerate(sets):
        if isinstance(star, ImageStar):
            with region("conv2d", OPERATION):
                output_star = _conv2d_imagestar_4d(layer, star)
                # FLOPs: 2 mul-adds per (output element x kernel x in_channels),
                # applied to every basis column (center + generators).
                if is_enabled():
                    kh, kw = (layer.kernel_size if isinstance(layer.kernel_size, tuple)
                              else (layer.kernel_size, layer.kernel_size))
                    out_elems = (output_star.height * output_star.width
                                 * output_star.num_channels)
                    n_cols = output_star.V.shape[-1]
                    # each output channel connects to in_channels/groups inputs
                    count("flops",
                          2 * out_elems * n_cols * kh * kw
                          * (layer.in_channels // layer.groups))
        else:
            raise _no_rule(star, position, "conv2d_star_exact", "image stars")

        output_stars.append(output_star)

    return output_stars


def _conv2d_imagestar_4d(layer: nn.Conv2d, input_star: ImageStar) -> ImageStar:
    """
    The image of one image star under the layer.

    Every column of V, (H, W, C, nVar + 1), is convolved without the bias
    in float64 (map_basis_columns), and the bias is added to the center
    column. The result is built over the input's predicate system, with
    the rounding radius of the arithmetic and the input's token.

    Args:
        layer: The nn.Conv2d
        input_star: The image star

    Returns:
        The image star of the image
    """
    # V is already 4D: (H, W, C_in, nVar+1)
    V = input_star.V
    _check_image_fits(layer, *V.shape[:3])

    weight, bias = _parameters(layer)

    # (H_out, W_out, C_out, nVar+1); the bias belongs to the center only
    V_out = map_basis_columns(_conv2d_op(layer, weight), V, kernel_area(layer))
    if bias is not None:
        with np.errstate(over='ignore', invalid='ignore'):
            V_out[:, :, :, 0] += bias.numpy()
    _check_finite(layer, V_out)
    magnitude, weight_sum = input_star.to_star()._term_magnitude()
    radius = _rounding_radius(layer, weight, bias, magnitude.reshape(V.shape[:3]), weight_sum,
                              input_star.rounding_radius)

    # The predicate system is the input's, so the result keeps its token.
    return ImageStar._trusted(V_out, input_star.C, input_star.d, input_star.predicate_lb,
                              input_star.predicate_ub, rounding_radius=radius,
                              token=input_star.token)


def conv2d_zono_exact(layer: nn.Conv2d, sets: List[ImageZono], node: NodeInputs,
                      options: RuleOptions) -> List[ImageZono]:
    """
    The image of each image zonotope under the layer, exact in real
    arithmetic.

    The center is convolved and takes the bias, and each generator is
    convolved without it. A layer without input channels maps an image
    without channels to the shape of torch's output, which has no channel
    either.

    Sound in floating point: the convolution runs in float64, and the
    rounding radius of each result bounds the rounding of that arithmetic
    and carries the input's radius through the convolution by the absolute
    weights.

    Args:
        layer: The nn.Conv2d
        sets: Image zonotopes
        node: Not read; the convolution needs nothing from the node besides
            its first operand.
        options: Not read; the image of a convolution does not depend on
            any option of the run.

    Returns:
        One image zonotope per input set, in the order of the list.

    Raises:
        UnsupportedError: The layer's class or the layer replaces
            `_conv_forward`; or a set is not an image zonotope.
        ModelError: torch cannot apply the layer to the image of a set:
            another channel count, an empty axis, or a padding or a
            dilated kernel that does not fit (_check_image_fits).
        ValueError: An entry of a result is not finite (an overflow, or a
            parameter of the layer that is not finite).
    """
    _check_stock_convolution(layer, "conv2d_zono_exact")
    output_zonos = []

    for position, zono in enumerate(sets):
        if isinstance(zono, ImageZono):
            image_zono = zono
        else:
            raise _no_rule(zono, position, "conv2d_zono_exact", "image zonotopes")

        output_zono = _conv2d_single_imagezono(layer, image_zono)
        output_zonos.append(output_zono)

    return output_zonos


def _conv2d_single_imagezono(layer: nn.Conv2d, input_zono: ImageZono) -> ImageZono:
    """
    The image of one image zonotope under the layer, with the rounding
    radius of the arithmetic.

    Args:
        layer: The nn.Conv2d
        input_zono: The image zonotope

    Returns:
        The image zonotope of the image
    """
    h_in = input_zono.height
    w_in = input_zono.width
    c_in = input_zono.num_channels

    _check_image_fits(layer, h_in, w_in, c_in)

    # Zono: x = c + V*alpha, where -1 <= alpha_i <= 1
    # c shape: (h*w*c, 1), V shape: (h*w*c, n_gen)

    n_gen = input_zono.V.shape[1]

    weight, bias = _parameters(layer)
    conv = _conv2d_op(layer, weight)

    # Convolve center (plus bias) and generators in float64, image layout
    c_out = map_basis_columns(conv, input_zono.c.reshape(h_in, w_in, c_in, 1))
    if bias is not None:
        with np.errstate(over='ignore', invalid='ignore'):
            c_out[:, :, :, 0] += bias.numpy()
    h_out, w_out, c_out_channels = c_out.shape[:3]
    V_out = map_basis_columns(conv, input_zono.V.reshape(h_in, w_in, c_in, n_gen),
                              kernel_area(layer))

    _check_finite(layer, c_out, V_out)
    magnitude = input_zono.to_zono()._term_magnitude().reshape(h_in, w_in, c_in)
    radius = _rounding_radius(layer, weight, bias, magnitude, 1.0 + n_gen,
                              input_zono.rounding_radius)

    # Flatten back
    c_flat = c_out.reshape(-1, 1)
    V_flat = V_out.reshape(h_out * w_out * c_out_channels, n_gen)
    return ImageZono._trusted(c_flat, V_flat, h_out, w_out, c_out_channels,
                              rounding_radius=radius)


def _refuse_flat(sets: List, set_name: str, method: str) -> List:
    """The answer of a rule that is not written yet: the empty list for an
    empty list, otherwise UnsupportedError."""
    if sets:
        raise UnsupportedError(
            f"Conv2d has no rule for the set type {set_name} under the method {method!r} yet: "
            f"the rule needs the image shape (height, width, channels) of the entries of the "
            f"flat set, which the set does not carry")
    return []


def conv2d_box_approx(layer: nn.Conv2d, sets: List[Box], node: NodeInputs,
                      options: RuleOptions) -> List[Box]:
    """
    The rule of Conv2d for Boxes, not written yet: it refuses.

    The rule would be interval arithmetic through the convolution, a box
    that holds the image. It needs the image shape of the entries of the
    flat box, which a Box does not carry.

    Args:
        layer: The nn.Conv2d
        sets: Boxes
        node: Not read
        options: Not read

    Returns:
        The empty list for an empty list; no set otherwise.

    Raises:
        UnsupportedError: The list holds a set.
    """
    return _refuse_flat(sets, "Box", "approx")


def conv2d_hexatope_exact(layer: nn.Conv2d, sets: List[Hexatope], node: NodeInputs,
                          options: RuleOptions) -> List[Hexatope]:
    """
    The rule of Conv2d for Hexatopes, not written yet: it refuses.

    The rule would be the convolution applied to the center and the
    generators, exact in real arithmetic. It needs the image shape of the
    entries of the flat set, which a Hexatope does not carry.

    Args:
        layer: The nn.Conv2d
        sets: Hexatopes
        node: Not read
        options: Not read

    Returns:
        The empty list for an empty list; no set otherwise.

    Raises:
        UnsupportedError: The list holds a set.
    """
    return _refuse_flat(sets, "Hexatope", "exact")


def conv2d_octatope_exact(layer: nn.Conv2d, sets: List[Octatope], node: NodeInputs,
                          options: RuleOptions) -> List[Octatope]:
    """
    The rule of Conv2d for Octatopes, not written yet: it refuses.

    The rule would be the convolution applied to the center and the
    generators, exact in real arithmetic. It needs the image shape of the
    entries of the flat set, which an Octatope does not carry.

    Args:
        layer: The nn.Conv2d
        sets: Octatopes
        node: Not read
        options: Not read

    Returns:
        The empty list for an empty list; no set otherwise.

    Raises:
        UnsupportedError: The list holds a set.
    """
    return _refuse_flat(sets, "Octatope", "exact")
