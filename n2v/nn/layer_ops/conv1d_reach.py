"""
The rules of a 1-D convolution (nn.Conv1d) on a Star, a Zono and a Box.

A flat set stands for one signal of in_channels channels, its entries in
the row-major (channel, position) order of the tensor; the result is in the
(channel, position) order of the layer's output. The signal length is read
from the tracked shape of the input when the node carries one, and is the
set's size over the channel count otherwise. An image set stands for a
(1, C, H, W) tensor, which a Conv1d does not take; no rule answers it, nor
a set of another type. On a direct call with a list of several set types,
each set is mapped by the rule of its own type.

The convolution without its bias is linear, so the image of a star or a
zonotope is the convolution of its center and of each generator, plus the
bias on the center: the layer's own convolution (its padding mode
included) runs on the columns in float64. No matrix of the layer is built.
A layer whose class or instance replaces the convolution of nn.Conv1d
(_conv_forward) is refused, even when the replacement computes the same
function: the rounding bound below describes that convolution only.

Floating point. Each output entry of a float64 convolution is a sum of the
products of the weights with the entries of its window (an entry that the
padding copies is one product per copy), plus the bias; torch computes it
on the CPU by unfolding the windows and a matrix product, so in some order,
and the bound of a rounded sum holds for every order. The rounding radius
of the result is that bound (n2v.sets._rounding, radius_after_linear_map):
the convolution with the absolute weights, applied to the term magnitude of
the set and to its rounding radius, with the counts of the weights per
output channel. The rule of a Box bounds the same sums and rounds each end
outward.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from n2v.errors import ModelError, UnsupportedError
from n2v.profiling import OPERATION, count, is_enabled, region
from n2v.reachability.layers._image_maps import map_basis_columns
from n2v.reachability.layers._parameters import float64_params
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, ImageStar, ImageZono, Star, Zono
from n2v.sets._rounding import radius_after_linear_map
from n2v.utils.ns_certificate import _outward_both


def _refuse_set_type(s) -> None:
    """Refuse an image set, which stands for a (1, C, H, W) tensor that a
    Conv1d does not take, and a set of a type that no rule here maps."""
    if isinstance(s, (ImageStar, ImageZono)):
        raise UnsupportedError(
            f"Conv1d has no rule for an {type(s).__name__}: the set stands for a (1, C, H, W) "
            f"tensor, and a Conv1d takes a (batch, channel, length) tensor")
    if not isinstance(s, (Star, Zono, Box)):
        raise UnsupportedError(
            f"Conv1d has no rule for the set type {type(s).__name__}; its rules take a Star, a "
            f"Zono or a Box")


def _signal_length(layer: nn.Conv1d, s, node: NodeInputs) -> int:
    """The length L of the signal that the flat set stands for.

    With a tracked shape (node.shapes[0]) the set stands for a tensor of
    that shape: (1, in_channels, L), or the unbatched (in_channels, L),
    with in_channels * L entries. Without one it stands for one signal of
    in_channels channels, and L is the set's size over the channel count.

    Raises:
        ModelError: The tracked shape has a rank other than 2 or 3, another
            channel count than the layer, or another entry count than the
            set.
        UnsupportedError: The tracked shape is a batch of more than one
            signal.
        ValueError: Without a tracked shape, the channel count does not
            divide the set's size.
    """
    c_in = layer.in_channels
    if node.shapes:
        shape = tuple(node.shapes[0])
        if len(shape) not in (2, 3):
            raise ModelError(
                f"Conv1d takes a tensor of (batch, channel, length) or (channel, length); the "
                f"tracked shape of its input is {shape}")
        if len(shape) == 3 and shape[0] != 1:
            raise UnsupportedError(
                f"Conv1d on a batch of {shape[0]} signals (tracked shape {shape}): a set stands "
                f"for one sample")
        if shape[-2] != c_in:
            raise ModelError(
                f"Conv1d with in_channels {c_in} on a tensor of {shape[-2]} channels (tracked "
                f"shape {shape})")
        if shape[-2] * shape[-1] != s.dim:
            raise ModelError(
                f"The tracked shape {shape} of the Conv1d input has {shape[-2] * shape[-1]} "
                f"entries, the {type(s).__name__} has {s.dim}")
        return shape[-1]
    length = s.dim // c_in
    if c_in * length != s.dim:
        raise ValueError(
            f"{type(s).__name__} dimension {s.dim} is not divisible by "
            f"Conv1d in_channels {c_in}"
        )
    return length


def _output_length(layer: nn.Conv1d, weight: torch.Tensor, length: int) -> int:
    """The output length of the layer on a signal of `length`, as torch
    computes it.

    Raises:
        ModelError: torch refuses a signal of that length (shorter than the
            window, or empty).
    """
    probe = torch.zeros((1, layer.in_channels, length), dtype=torch.float64)
    try:
        with torch.no_grad():
            return int(layer._conv_forward(probe, weight, None).shape[-1])
    except RuntimeError as error:
        raise ModelError(
            f"torch does not apply this Conv1d to a signal of length {length}: {error}") from None


def _refuse_replaced_convolution(layer: nn.Conv1d) -> None:
    """Refuse a layer that does not convolve with the convolution of
    nn.Conv1d (_conv_forward), by its class or on the instance: the rounding
    bound of this module describes the arithmetic of that convolution only."""
    if type(layer)._conv_forward is not nn.Conv1d._conv_forward or '_conv_forward' in vars(layer):
        raise UnsupportedError(
            f"{type(layer).__name__} replaces _conv_forward, the convolution of nn.Conv1d; the "
            f"Conv1d rules bound the rounding of that convolution only")


def _convolve(layer: nn.Conv1d, weight: torch.Tensor, columns: np.ndarray,
              length: int) -> np.ndarray:
    """The layer's convolution without bias, with `weight`, applied to each
    column of `columns` (C_in * L rows, in the (channel, position) order),
    in float64. Returns the (C_out * L_out, k) columns of the output."""
    c_in = layer.in_channels

    def conv(x: torch.Tensor) -> torch.Tensor:
        signals = x.reshape(x.shape[0], c_in, length)
        return layer._conv_forward(signals, weight, None).flatten(1)[:, :, None, None]

    # One signal per column, written as an image of one pixel whose channels
    # are the entries of the signal, so the columns go through the shared
    # batched map.
    n, k = columns.shape
    out = map_basis_columns(conv, columns.reshape(1, 1, n, k), layer.kernel_size[0])
    return out.reshape(-1, k)


def _counts(weight: torch.Tensor, l_out: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per output entry: how many products its sum has that are not an exact
    zero (the nonzero weights of its channel), and how many of those can
    round (the weights other than 1 and -1)."""
    w = weight.numpy().reshape(weight.shape[0], -1)
    terms = np.count_nonzero(w, axis=1)
    products = terms - np.count_nonzero(np.abs(w) == 1.0, axis=1)
    return np.repeat(terms, l_out), np.repeat(products, l_out)


def _conv_of_magnitudes(layer: nn.Conv1d, abs_weight: torch.Tensor, values: List[np.ndarray],
                        length: int) -> List[np.ndarray]:
    """The convolution with the absolute weights of each vector of numbers
    that are not negative, an entry of +inf allowed: +inf where a nonzero
    weight meets a +inf, otherwise the float64 sum."""
    columns = []
    for v in values:
        infinite = np.isinf(v)
        columns += [np.where(infinite, 0.0, v), infinite.astype(np.float64)]
    with np.errstate(over='ignore', invalid='ignore'):
        out = _convolve(layer, abs_weight, np.stack(columns, axis=1), length)
    return [np.where(out[:, 2 * i + 1] > 0.0, np.inf, out[:, 2 * i]) for i in range(len(values))]


def _radius(layer: nn.Conv1d, weight: torch.Tensor, bias: Optional[np.ndarray],
            magnitude: np.ndarray, set_weight: float, radius: np.ndarray, length: int,
            l_out: int) -> np.ndarray:
    """The rounding radius of the convolution of a set with term magnitude
    `magnitude`, predicate weight `set_weight` and rounding radius `radius`
    (n2v.sets._rounding, radius_after_linear_map)."""
    abs_weight = weight.abs()
    carried = bool(np.any(radius))
    sums = _conv_of_magnitudes(layer, abs_weight, [magnitude, radius] if carried else [magnitude],
                               length)
    scale = sums[0]
    biased = None
    if bias is not None:
        with np.errstate(over='ignore'):
            scale = scale + np.abs(bias)
        biased = bias != 0.0
    terms, products = _counts(weight, l_out)
    return radius_after_linear_map(scale, sums[1] if carried else None, terms, products,
                                   set_weight, biased)


def _map_columns(layer: nn.Conv1d, weight: torch.Tensor, bias: Optional[np.ndarray],
                 columns: np.ndarray, length: int, what: str) -> np.ndarray:
    """The convolution of each column, the bias added to column 0 (the
    center).

    Raises:
        ValueError: An entry of the result overflows.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        out = _convolve(layer, weight, columns, length)
        if bias is not None:
            out[:, 0] += bias
    if is_enabled():
        # Two operations per product: a window of kernel_size entries in
        # each of the in_channels / groups channels, per output entry and
        # column.
        count("flops", 2 * out.size * layer.kernel_size[0] * (layer.in_channels // layer.groups))
    if not np.all(np.isfinite(out)):
        raise ValueError(f"The image of the {what} under this Conv1d has an entry that overflows")
    return out


def _star_image(layer, weight, bias, s: Star, length: int, l_out: int) -> Star:
    """The image of a star: the same predicate, so it keeps the token."""
    V = _map_columns(layer, weight, bias, s.V, length, "star")
    magnitude, set_weight = s._term_magnitude()
    radius = _radius(layer, weight, bias, magnitude, set_weight, s.rounding_radius, length, l_out)
    return Star._trusted(V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                         rounding_radius=radius, token=s.token)


def _zono_image(layer, weight, bias, s: Zono, length: int, l_out: int) -> Zono:
    """The image of a zonotope."""
    out = _map_columns(layer, weight, bias, np.hstack([s.c, s.V]), length, "zonotope")
    radius = _radius(layer, weight, bias, s._term_magnitude(), 1.0 + s.V.shape[1],
                     s.rounding_radius, length, l_out)
    return Zono._trusted(np.ascontiguousarray(out[:, :1]), np.ascontiguousarray(out[:, 1:]),
                         rounding_radius=radius)


def _box_image(layer, weight, bias, s: Box, length: int, l_out: int) -> Box:
    """A box around the image of a box, each end rounded outward.

    An end of output entry i is b_i plus, per product of its window, the
    weight times the end of the input entry that the weight's sign picks;
    an entry that the padding copies counts once per copy. The sums are
    those of n2v.utils.ns_certificate.outward_interval_bounds, with a
    convolution in place of the matrix product, and their ends are moved
    outward by the same function. An infinite bias makes both ends of its
    entries infinite.
    """
    bounds = np.stack([s.lb.reshape(-1), s.ub.reshape(-1)], axis=1)
    finite = np.isfinite(bounds)
    center = np.zeros((l_out * layer.out_channels, 1)) if bias is None else bias.reshape(-1, 1)
    infinite_bias = np.isinf(center)
    center = np.where(infinite_bias, 0.0, center)
    ends = np.where(finite, bounds, 0.0)
    nonzero = (ends != 0.0) | ~finite
    # Pairs of columns (lower end, upper end): the end, its size, a product
    # that is not an exact zero, a product that can round, an infinite end.
    columns = np.hstack([ends, np.abs(ends), nonzero, nonzero & (np.abs(ends) != 1.0) & finite,
                         ~finite]).astype(np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        P = _convolve(layer, weight.clamp(min=0.0), columns, length).reshape(-1, 5, 2)
        # A negative weight meets the upper end in the lower bound.
        N = _convolve(layer, weight.clamp(max=0.0), columns, length).reshape(-1, 5, 2)[:, :, ::-1]
        # The products of each sum that are not an exact zero, at most.
        k = _convolve(layer, (weight != 0.0).to(torch.float64), np.ones((s.dim, 1)), length)
        out = _outward_both(center, P[:, 0] + N[:, 0], P[:, 1] - N[:, 1],
                            (P[:, 2] > 0.0) | (N[:, 2] < 0.0), (P[:, 3] > 0.0) | (N[:, 3] < 0.0),
                            infinite_bias | (P[:, 4] > 0.0) | (N[:, 4] < 0.0), k.astype(np.int64))
    return Box._trusted(np.ascontiguousarray(out[:, :1]), np.ascontiguousarray(out[:, 1:]))


def _refuse_non_finite(weight: torch.Tensor, bias: Optional[torch.Tensor], s) -> None:
    """Refuse a weight that is NaN or infinite, a bias that is NaN, and a
    bias that is infinite unless the set is a Box (whose ends then are)."""
    if not torch.isfinite(weight).all():
        raise ValueError("The weight of the Conv1d holds NaN or an infinite entry")
    if bias is not None and torch.isnan(bias).any():
        raise ValueError("The bias of the Conv1d holds NaN")
    if bias is not None and not isinstance(s, Box) and torch.isinf(bias).any():
        raise ValueError("The bias of the Conv1d holds an infinite entry")


def _conv1d_each(layer: nn.Conv1d, sets: List, node: NodeInputs) -> List:
    """The image of every set of the list under the layer, in the order of
    the list; each set is mapped by the rule of its own type."""
    _refuse_replaced_convolution(layer)
    weight, bias = float64_params(layer)
    images = []
    for s in sets:
        _refuse_set_type(s)
        _refuse_non_finite(weight, bias, s)
        length = _signal_length(layer, s, node)
        l_out = _output_length(layer, weight, length)
        b = None if bias is None else np.repeat(bias.numpy(), l_out)
        image = _star_image if isinstance(s, Star) else _zono_image if isinstance(s, Zono) else _box_image
        with region("conv1d", OPERATION):
            images.append(image(layer, weight, b, s, length, l_out))
    return images


def conv1d_star_exact(layer: nn.Conv1d, sets: List[Star], node: NodeInputs,
                      options: RuleOptions) -> List[Star]:
    """
    The image of each star under the convolution: exact in real arithmetic.

    The center and every generator are convolved, the bias is added to the
    center, and the predicate is the input's (so the result keeps its
    token). In floating point the result holds the exact image within its
    rounding radius: the radius of the input carried through the
    convolution with the absolute weights, plus a bound on the rounding of
    the convolution (module docstring). The radius is infinite in an entry
    that a predicate variable without a finite bound reaches.

    Args:
        layer: The nn.Conv1d layer, in evaluation mode
        sets: The input stars, each one signal in (channel, position) order
        node: node.shapes[0], when given, is the tracked shape of the input
            tensor; nothing else is read.
        options: Not read: no option changes this rule.

    Returns:
        One star per input star, in the order of the list.

    Raises:
        UnsupportedError: The layer's class or instance replaces
            _conv_forward; a set is not a Star, a Zono or a Box (an
            ImageStar or an ImageZono among them); or the tracked shape is
            a batch of more than one signal.
        ModelError: The tracked shape does not fit the layer or the set, or
            torch refuses a signal of that length.
        ValueError: Without a tracked shape, the channel count does not
            divide a star's size; a weight is NaN or infinite, or the bias
            is NaN or infinite; an entry of the image overflows.
    """
    return _conv1d_each(layer, sets, node)


def conv1d_zono_exact(layer: nn.Conv1d, sets: List[Zono], node: NodeInputs,
                      options: RuleOptions) -> List[Zono]:
    """
    The image of each zonotope under the convolution: exact in real
    arithmetic.

    The center and every generator are convolved and the bias is added to
    the center. In floating point the result holds the exact image within
    its rounding radius: the radius of the input carried through the
    convolution with the absolute weights, plus a bound on the rounding of
    the convolution (module docstring).

    Args:
        layer: The nn.Conv1d layer, in evaluation mode
        sets: The input zonotopes, each one signal in (channel, position)
            order
        node: node.shapes[0], when given, is the tracked shape of the input
            tensor; nothing else is read.
        options: Not read: no option changes this rule.

    Returns:
        One zonotope per input zonotope, in the order of the list.

    Raises:
        UnsupportedError: The layer's class or instance replaces
            _conv_forward; a set is not a Star, a Zono or a Box (an
            ImageStar or an ImageZono among them); or the tracked shape is
            a batch of more than one signal.
        ModelError: The tracked shape does not fit the layer or the set, or
            torch refuses a signal of that length.
        ValueError: Without a tracked shape, the channel count does not
            divide a zonotope's size; a weight is NaN or infinite, or the
            bias is NaN or infinite; an entry of the image overflows.
    """
    return _conv1d_each(layer, sets, node)


def conv1d_box_approx(layer: nn.Conv1d, sets: List[Box], node: NodeInputs,
                      options: RuleOptions) -> List[Box]:
    """
    A box around the image of each box under the convolution. In real
    arithmetic an end of an output entry is the bias plus, per product of
    its window, the weight times the end of the input interval that the
    weight's sign picks: the range of that entry over the box, except that
    an entry that the padding brings into the window more than once is taken
    once per copy (wider where its copies meet weights of both signs). The
    box is larger than the image when outputs share input entries.

    Each end is a float64 sum moved outward by a bound on its rounding, so
    the box holds the exact image. An end that meets an infinite input end
    through a nonzero weight, or an infinite bias, is infinite.

    Args:
        layer: The nn.Conv1d layer, in evaluation mode
        sets: The input boxes, each one signal in (channel, position) order
        node: node.shapes[0], when given, is the tracked shape of the input
            tensor; nothing else is read.
        options: Not read: no option changes this rule.

    Returns:
        One box per input box, in the order of the list.

    Raises:
        UnsupportedError: The layer's class or instance replaces
            _conv_forward; a set is not a Star, a Zono or a Box (an
            ImageStar or an ImageZono among them); or the tracked shape is
            a batch of more than one signal.
        ModelError: The tracked shape does not fit the layer or the set, or
            torch refuses a signal of that length.
        ValueError: Without a tracked shape, the channel count does not
            divide a box's size; a weight is NaN or infinite, or the bias is
            NaN.
    """
    return _conv1d_each(layer, sets, node)
