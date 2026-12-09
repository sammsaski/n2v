"""
The rules of ConvTranspose2d: the transposed convolution of an image star or
an image zonotope.

Without its bias, a transposed convolution T is a linear map of the image,
so the image of the set {c + G a} under the layer is {T(c) + b + T(G) a}:
the center goes through the operation and gets the bias, and each generator
goes through it without the bias, over the same predicate variables. Both
rules return that image, exact in real arithmetic. The operation is torch's
F.conv_transpose2d with the layer's stride, padding, groups and dilation and
the output padding of the call, run in float64 on the float64 values of the
weights.

In float64 the arrays of the result round. The rounding radius of the result
bounds that rounding and carries the radius of the input through the
operation with the absolute weights (radius_after_linear_map of
n2v.sets._rounding). The bound holds for a sum of products added in any
order, which is what the transposed convolution of torch computes in float64
on the CPU (a matrix product and a scatter-add), not for an algorithm that
transforms the data first.
"""

import operator

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple

from n2v.errors import ModelError, UnsupportedError
from n2v.sets import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.reachability.layers._image_maps import kernel_area, map_basis_columns
from n2v.reachability.layers._parameters import float64_params
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets._rounding import radius_after_linear_map

# Profiler hook (no-op when profiling is disabled)
from n2v.profiling import region, count, OPERATION, is_enabled


def _output_padding(layer: nn.ConvTranspose2d, height: int, width: int,
                    output_size) -> Tuple[int, int]:
    """The output padding of the call: the layer's own, or, when the call
    gives an output_size, the one that reaches that size. torch's forward
    derives it the same way and then ignores the layer's attribute.

    Raises:
        ModelError: output_size has neither two entries (height, width) nor
            four (batch, channels, height, width), an entry is not an
            integer, or a size lies outside the sizes the layer reaches on
            this image, where torch raises ValueError.
    """
    if output_size is None:
        return tuple(layer.output_padding)
    try:
        size = [operator.index(entry) for entry in output_size]
    except TypeError as error:
        raise ModelError(
            f"{layer}: output_size {output_size!r} is not a sequence of integers") from error
    if len(size) == 4:
        size = size[2:]
    if len(size) != 2:
        raise ModelError(
            f"{layer}: output_size {output_size!r} must have 2 or 4 entries, "
            f"got {len(size)}")
    padding = []
    for axis, (name, n_in, requested) in enumerate(zip(("height", "width"), (height, width),
                                                       size)):
        smallest = ((n_in - 1) * layer.stride[axis] - 2 * layer.padding[axis]
                    + layer.dilation[axis] * (layer.kernel_size[axis] - 1) + 1)
        largest = smallest + layer.stride[axis] - 1
        if not smallest <= requested <= largest:
            raise ModelError(
                f"{layer}: output_size {output_size!r} asks for an output {name} of "
                f"{requested}, but on an image of height {height} and width {width} "
                f"the layer reaches an output {name} from {smallest} to {largest}")
        padding.append(requested - smallest)
    return tuple(padding)


def _checked_output_padding(layer: nn.ConvTranspose2d, channels: int, height: int, width: int,
                            output_size) -> Tuple[int, int]:
    """The output padding of the call (_output_padding), once the layer is
    known to apply to an image of this shape; no torch call is made before.

    Raises:
        ModelError: torch refuses the layer on the (1, channels, height,
            width) tensor: a padding mode other than zeros, a channel count
            other than that of the layer or of its weight, a kernel size,
            stride or dilation below 1, a negative padding or output padding,
            an output padding that is smaller than neither the stride nor
            the dilation, or an output of height or width 0 or less; or the
            output_size of the call is refused.
    """
    def refuse(reason: str) -> None:
        raise ModelError(
            f"{layer} cannot be applied to an image of {channels} channels, height {height} "
            f"and width {width}: {reason}")

    if layer.padding_mode != 'zeros':
        refuse(f"padding mode {layer.padding_mode!r}; torch applies a transposed "
               f"convolution only with zeros padding")
    if channels != layer.in_channels or channels != layer.weight.shape[0]:
        refuse(f"the layer takes {layer.in_channels} channels and its weight "
               f"{layer.weight.shape[0]}")
    # The kernel size is that of the weight, which is what the operation uses.
    kernel = tuple(layer.weight.shape[2:])
    for name, values, least in (("kernel size", kernel, 1), ("stride", layer.stride, 1),
                                ("dilation", layer.dilation, 1), ("padding", layer.padding, 0)):
        if min(values) < least:
            refuse(f"{name} {tuple(values)}; torch needs at least {least} on each axis")
    output_padding = _output_padding(layer, height, width, output_size)
    if min(output_padding) < 0:
        refuse(f"output padding {output_padding}; torch needs at least 0 on each axis")
    for axis in range(2):
        if not (output_padding[axis] < layer.stride[axis]
                or output_padding[axis] < layer.dilation[axis]):
            refuse(f"output padding {output_padding} is smaller than neither the stride "
                   f"{tuple(layer.stride)} nor the dilation {tuple(layer.dilation)}")
    size = [(n_in - 1) * layer.stride[axis] - 2 * layer.padding[axis]
            + layer.dilation[axis] * (kernel[axis] - 1) + output_padding[axis] + 1
            for axis, n_in in enumerate((height, width))]
    if min(size) <= 0:
        refuse(f"the output would have height {size[0]} and width {size[1]}")
    return output_padding


class _TransposedConvolution:
    """The layer's transposed convolution in float64, prepared once per call
    of a rule: the weight and the bias as the set arithmetic reads them, and
    what the rounding radius needs of them."""

    def __init__(self, layer: nn.ConvTranspose2d):
        self.layer = layer
        self.weight, bias = float64_params(layer)
        self.bias = None if bias is None else bias.numpy()
        self.abs_weight = self.weight.abs()
        self.abs_bias = None if bias is None else np.abs(self.bias)
        self.biased = None if bias is None else self.bias != 0.0
        # An output entry is a sum over the input channels of its group and
        # the taps of the kernel, at most one input entry per tap: at most
        # this many products, each counted as one that can round.
        channels, _, kh, kw = self.weight.shape
        self.terms = (channels // layer.groups) * kh * kw

    def apply(self, V: np.ndarray, output_padding: Tuple[int, int],
              weight: Optional[torch.Tensor] = None) -> np.ndarray:
        """The operation without bias on every column of a (H, W, C, n) V,
        in float64 (map_basis_columns of n2v.reachability.layers._image_maps):
        a (H', W', C', n) array. weight replaces the layer's weight."""
        layer = self.layer
        weight = self.weight if weight is None else weight

        def conv_t(x: torch.Tensor) -> torch.Tensor:
            return F.conv_transpose2d(
                x,
                weight,
                None,
                stride=layer.stride,
                padding=layer.padding,
                output_padding=output_padding,
                groups=layer.groups,
                dilation=layer.dilation,
            )

        return map_basis_columns(conv_t, V, kernel_area(layer))

    def rounding_radius(self, output_padding: Tuple[int, int], magnitude: np.ndarray,
                        weight: float, radius: np.ndarray) -> np.ndarray:
        """The rounding radius of the image (radius_after_linear_map of
        n2v.sets._rounding), as an image (H', W', C').

        Args:
            output_padding: The output padding of the call
            magnitude: The term magnitude of the set, (H, W, C)
            weight: 1 plus the sum of the largest sizes of the predicate
                variables whose bound is finite
            radius: The rounding radius of the set, (H, W, C)
        """
        carried = bool(np.any(radius))
        columns = np.stack([magnitude, radius], axis=-1) if carried else magnitude[..., None]
        finite = np.isfinite(columns)
        sums = self.apply(np.where(finite, columns, 0.0), output_padding, self.abs_weight)
        if not finite.all():
            # Zero times +inf counts as zero: an entry is +inf where a weight
            # that is not 0 meets an entry that is +inf.
            reached = self.apply((~finite).astype(np.float64), output_padding,
                                 (self.weight != 0.0).to(torch.float64))
            sums = np.where(reached > 0.0, np.inf, sums)
        scale = sums[..., 0]
        biased = None
        if self.abs_bias is not None:
            with np.errstate(over='ignore'):
                scale = scale + self.abs_bias
            biased = np.broadcast_to(self.biased, scale.shape).reshape(-1)
        spread = sums[..., 1].reshape(-1) if carried else None
        return radius_after_linear_map(scale.reshape(-1), spread, self.terms, self.terms, weight,
                                       biased).reshape(scale.shape)


def conv_transpose2d_star_exact(
    layer: nn.ConvTranspose2d,
    sets: List[ImageStar],
    node: NodeInputs,
    options: RuleOptions,
) -> List[ImageStar]:
    """The image of each ImageStar under the layer, exact in real arithmetic.

    The center goes through the transposed convolution and gets the bias,
    and each generator goes through it without the bias. The result keeps
    the predicate rows and bounds of the input, shared as they are, and its
    provenance token.

    Args:
        layer: The nn.ConvTranspose2d
        sets: The input ImageStars
        node: node.arguments['output_size'], when given, is the output size
            of the call: height and width, or the four sizes of a tensor.
            The output padding that reaches it replaces the layer's, as in
            torch's forward. Without it the layer's own output padding is
            used. Nothing else is read.
        options: Not read: the map is affine.

    Returns:
        One ImageStar per input set, in order.

    Raises:
        UnsupportedError: A set is not an ImageStar.
        ModelError: torch refuses the layer on the image the set stands for
            (a padding mode other than zeros, a channel count other than the
            layer's, a kernel size, stride or dilation below 1, a negative
            padding or output padding, an output padding smaller than neither
            the stride nor the dilation, an output with no entry), or refuses
            the output_size. No convolution runs before these checks.
        ValueError: An entry of the result overflows.

    A star without a finite predicate box (only on a direct call: the entry
    first gives every star a finite box or refuses it) is answered; its
    radius is +inf in the entries that a variable without a bound reaches.
    A star that may be empty is mapped like any other. torch has no output
    for an image of height, width or channels 0: the rule raises ModelError
    where the channel count does not fit the layer or the output would have
    no entry, and torch's RuntimeError otherwise.

    Sound in floating point: the result's rounding radius bounds the
    rounding of its float64 arrays and carries the input's radius, so the
    stored set widened by it holds the exact image of the exact input.
    """
    output_size = node.arguments.get('output_size')
    operation = _TransposedConvolution(layer)
    output_stars = []
    for star in sets:
        if not isinstance(star, ImageStar):
            raise UnsupportedError(
                f"ConvTranspose2d has no rule for a {type(star).__name__} here: this rule "
                f"takes an ImageStar. Give the input's image shape (height, width, "
                f"channels) so that the set is an ImageStar.")
        with region("conv_transpose2d", OPERATION):
            out = _conv_transpose2d_imagestar(operation, star, output_size)
            # FLOPs (input-driven MAC count for transposed conv, x2 for
            # mul-add, applied to every basis column).
            if is_enabled():
                kh, kw = (layer.kernel_size
                          if isinstance(layer.kernel_size, tuple)
                          else (layer.kernel_size, layer.kernel_size))
                in_elems = star.height * star.width * star.num_channels
                n_cols = out.V.shape[-1]
                count("flops",
                      2 * in_elems * (layer.out_channels // layer.groups)
                      * kh * kw * n_cols)
        output_stars.append(out)
    return output_stars


def _conv_transpose2d_imagestar(
    operation: _TransposedConvolution, input_star: ImageStar, output_size
) -> ImageStar:
    """The image of one ImageStar: its V (H, W, C, nVar + 1) through the
    operation in one pass, the bias on the center column."""
    V = input_star.V
    output_padding = _checked_output_padding(operation.layer, V.shape[2], V.shape[0], V.shape[1],
                                             output_size)

    # Center and generators together; the bias belongs to the center only
    V_out = operation.apply(V, output_padding)
    with np.errstate(over='ignore', invalid='ignore'):
        if operation.bias is not None:
            V_out[:, :, :, 0] += operation.bias
    if not np.all(np.isfinite(V_out)):
        raise ValueError("The image of the set under this ConvTranspose2d has an entry "
                         "that overflows")
    magnitude, weight = input_star.to_star()._term_magnitude()
    radius = operation.rounding_radius(output_padding, magnitude.reshape(V.shape[:3]), weight,
                                       input_star.rounding_radius)
    return ImageStar._trusted(V_out, input_star.C, input_star.d, input_star.predicate_lb,
                              input_star.predicate_ub, rounding_radius=radius,
                              token=input_star.token)


def conv_transpose2d_zono_exact(
    layer: nn.ConvTranspose2d, sets: List[ImageZono], node: NodeInputs,
    options: RuleOptions
) -> List[ImageZono]:
    """The image of each ImageZono under the layer, exact in real arithmetic.

    The center goes through the transposed convolution and gets the bias,
    and each generator goes through it without the bias.

    Args:
        layer: The nn.ConvTranspose2d
        sets: The input ImageZonos
        node: node.arguments['output_size'], when given, is the output size
            of the call, read as by the ImageStar rule. Nothing else is read.
        options: Not read: the map is affine.

    Returns:
        One ImageZono per input set, in order.

    Raises:
        UnsupportedError: A set is not an ImageZono.
        ModelError: torch refuses the layer on the image the set stands for,
            or refuses the output_size, as for the ImageStar rule.
        ValueError: An entry of the result overflows.

    torch has no output for an image of height, width or channels 0: the
    rule raises ModelError where the channel count does not fit the layer or
    the output would have no entry, and torch's RuntimeError otherwise.

    Sound in floating point: the result's rounding radius bounds the
    rounding of its float64 arrays and carries the input's radius, so the
    stored set widened by it holds the exact image of the exact input.
    """
    output_size = node.arguments.get('output_size')
    operation = _TransposedConvolution(layer)
    output_zonos = []
    for zono in sets:
        if not isinstance(zono, ImageZono):
            raise UnsupportedError(
                f"ConvTranspose2d has no rule for a {type(zono).__name__} here: this rule "
                f"takes an ImageZono. Give the input's image shape (height, width, "
                f"channels) so that the set is an ImageZono.")
        output_zonos.append(_conv_transpose2d_imagezono(operation, zono, output_size))
    return output_zonos


def _conv_transpose2d_imagezono(
    operation: _TransposedConvolution, input_zono: ImageZono, output_size
) -> ImageZono:
    """The image of one ImageZono: its center, with the bias, and its
    generators through the operation."""
    h_in = input_zono.height
    w_in = input_zono.width
    c_in = input_zono.num_channels
    output_padding = _checked_output_padding(operation.layer, c_in, h_in, w_in, output_size)

    n_gen = input_zono.V.shape[1]

    c_out = operation.apply(input_zono.c.reshape(h_in, w_in, c_in, 1), output_padding)
    with np.errstate(over='ignore', invalid='ignore'):
        if operation.bias is not None:
            c_out[:, :, :, 0] += operation.bias
    h_out, w_out, c_out_channels = c_out.shape[:3]
    V_out = operation.apply(input_zono.V.reshape(h_in, w_in, c_in, n_gen), output_padding)
    if not (np.all(np.isfinite(c_out)) and np.all(np.isfinite(V_out))):
        raise ValueError("The image of the set under this ConvTranspose2d has an entry "
                         "that overflows")
    magnitude = input_zono.to_zono()._term_magnitude()
    radius = operation.rounding_radius(output_padding, magnitude.reshape(h_in, w_in, c_in),
                                       1.0 + n_gen, input_zono.rounding_radius)

    return ImageZono._trusted(
        c_out.reshape(-1, 1),
        V_out.reshape(h_out * w_out * c_out_channels, n_gen),
        h_out, w_out, c_out_channels,
        rounding_radius=radius,
    )
