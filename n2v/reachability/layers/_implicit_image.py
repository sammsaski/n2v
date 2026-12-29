"""
The rules of an ImplicitStar for the layers of a convolutional network.

An ImplicitStar is flat: its entries are those of the tensor in row-major order,
so an image is (batch, channel, row, column), and its shape is the tracked shape
of the node. A batch of several images and an image without a batch axis are
answered as well.

Convolutions, pools that average, and batch normalization are linear, and the
others copy entries. Each is a map of n2v.sets.structured_maps, exact in real
arithmetic, and the pass back through a convolution is the transposed
convolution with the same weight. Max pooling is not linear: a window in which
one entry is the largest for sure is that entry, and any other window follows
one of its entries within a band. The geometry of a layer (padding, windows,
factors) is read by the functions that serve the rules of the image star.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair

from n2v.errors import ModelError, UnsupportedError
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.nn.layer_ops import conv1d_reach, conv2d_reach, conv_transpose2d_reach, maxpool2d_reach
from n2v.nn.layer_ops.avgpool2d_reach import _check_ceil_mode_divisor, _output_size
from n2v.nn.layer_ops.batchnorm_reach import _fold_with_bounds, _per_entry
from n2v.nn.layer_ops.global_avgpool_reach import _block_pool
from n2v.nn.layer_ops.pad_reach import _extract_padding
from n2v.nn.layer_ops.upsample_reach import _resolve_scale_factors
from n2v.reachability.layers._band import finite_ranges
from n2v.reachability.layers._parameters import float64_params
from n2v.reachability.layers._scale_shift import scale_shift
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import ImplicitStar
from n2v.sets.structured_maps import ConvMap, SelectMap
from n2v.utils.ns_certificate import _add_dir, outward_center_radius


def _images(s: ImplicitStar, node: NodeInputs, layer, axes: int = 2) -> Tuple[int, Tuple[int, ...]]:
    """How many images the set holds, and the shape of one: (channels, rows,
    columns), or (channels, length) for axes = 1.

    Raises:
        UnsupportedError: The shape of the tensor is not known, or it is not
            that of images, or it has no entry.
    """
    shape = tuple(int(n) for n in node.shapes[0]) if node.shapes else None
    if shape is None or len(shape) not in (axes + 1, axes + 2) or int(np.prod(shape)) != s.dim or s.dim == 0:
        raise UnsupportedError(
            f"{type(layer).__name__} on an ImplicitStar of {s.dim} entries: the rule needs the shape of a "
            f"tensor with {axes} axes after the channels, and the tensor's shape is {shape}")
    return (1, shape) if len(shape) == axes + 1 else (shape[0], shape[1:])


def _padded(s: ImplicitStar, images: int, image: Tuple[int, ...], pads, mode: str, value: Optional[float]
            ) -> Tuple[ImplicitStar, Tuple[int, ...]]:
    """torch.nn.functional.pad: every entry of the result copies an entry or
    holds the constant. torch pads the numbers of the entries."""
    index = torch.arange(s.dim, dtype=torch.float64).reshape(images, *image)
    constant = mode == 'constant'
    try:
        padded = F.pad(index, list(pads), mode=mode, value=-1.0 if constant else None)
    except (RuntimeError, NotImplementedError, ValueError) as error:
        raise ModelError(f"torch refuses the pad {tuple(pads)} in mode {mode!r} on an image of the "
                         f"shape {image}: {error}") from error
    source = padded.reshape(-1).numpy().astype(np.intp)
    copied = source >= 0
    out = s.mapped(SelectMap(source[copied], s.dim, np.flatnonzero(copied), source.size),
                   np.where(copied, 0.0, value) if constant else None)
    return out, tuple(padded.shape[1:])


def _convolved(layer, s: ImplicitStar, images: int, image: Tuple[int, ...]) -> ImplicitStar:
    """The convolution of images with one or two axes. The map of a
    convolution puts the same zeros on both sides of an axis; any other
    padding is a map before it."""
    weight, bias = _parameters(layer)
    pads, mode = tuple(layer._reversed_padding_repeated_twice), layer.padding_mode     # the last axis first
    if mode != 'zeros' or pads[::2] != pads[1::2]:
        s, image = _padded(s, images, image, pads, 'constant' if mode == 'zeros' else mode, 0.0)
        pads = (0,) * len(pads)
    stride, padding, dilation = tuple(layer.stride), pads[::2][::-1], tuple(layer.dilation)
    if len(image) == 2:                                         # a signal is an image of one row
        weight, image = weight[:, :, None], (image[0], 1, image[1])
        stride, padding, dilation = (1, *stride), (0, *padding), (1, *dilation)
    W = ConvMap(weight, image, stride, padding, dilation, layer.groups, images)
    return s.mapped(W, _per_channel(bias, images, W.made))


def _per_channel(bias: Optional[np.ndarray], images: int, made: Tuple[int, int, int]) -> Optional[np.ndarray]:
    """The bias at every entry of the output."""
    return None if bias is None else np.tile(np.repeat(bias, made[1] * made[2]), images)


def _parameters(layer) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Weight and bias in float64. The set refuses a step with an entry that is not finite."""
    return tuple(None if p is None else p.numpy() for p in float64_params(layer))


def conv2d_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions
                          ) -> List[ImplicitStar]:
    """Conv2d in every padding mode."""
    conv2d_reach._check_stock_convolution(layer, 'conv2d_implicit_exact')
    out = []
    for s in sets:
        images, (channels, height, width) = _images(s, node, layer)
        conv2d_reach._check_image_fits(layer, height, width, channels)
        out.append(_convolved(layer, s, images, (channels, height, width)))
    return out


def conv1d_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions
                          ) -> List[ImplicitStar]:
    """Conv1d in every padding mode."""
    conv1d_reach._refuse_replaced_convolution(layer)
    out = []
    for s in sets:
        images, (channels, length) = _images(s, node, layer, axes=1)
        if channels != layer.in_channels:
            raise ModelError(f"{layer!r} takes {layer.in_channels} channels, and the tensor has {channels}")
        conv1d_reach._output_length(layer, float64_params(layer)[0], length)    # refuses what torch refuses
        out.append(_convolved(layer, s, images, (channels, length)))
    return out


def conv_transpose2d_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions
                                    ) -> List[ImplicitStar]:
    """ConvTranspose2d: the transpose of the convolution with the same weight."""
    out = []
    for s in sets:
        images, (channels, *size) = _images(s, node, layer)
        output_padding = conv_transpose2d_reach._checked_output_padding(
            layer, channels, *size, node.arguments.get('output_size'))
        weight, bias = _parameters(layer)
        made = (weight.shape[1] * layer.groups,
                *((n - 1) * stride - 2 * padding + dilation * (kernel - 1) + more + 1
                  for n, stride, padding, dilation, kernel, more in zip(
                      size, layer.stride, layer.padding, layer.dilation, weight.shape[2:], output_padding,
                      strict=True)))
        W = ConvMap(weight, made, layer.stride, layer.padding, layer.dilation, layer.groups, images, size)
        out.append(s.mapped(W.transposed(), _per_channel(bias, images, made)))
    return out


def _averaged(layer: nn.AvgPool2d, s: ImplicitStar, images: int, image: Tuple[int, int, int]) -> ImplicitStar:
    """The sum of every window over its divisor."""
    made = _output_size(layer, image)
    _check_ceil_mode_divisor(layer, image[1:], made)
    kernel, padding = _pair(layer.kernel_size), _pair(layer.padding)
    stride = _pair(layer.stride) if layer.stride else kernel
    # In ceil mode the last window may end after the padding.
    over = [max(0, (m - 1) * step + k - n - 2 * p)
            for m, step, k, n, p in zip(made, stride, kernel, image[1:], padding, strict=True)]
    within = [[min(i * step - p + k, n) - max(i * step - p, 0) for i in range(m)]
              for m, step, k, n, p in zip(made, stride, kernel, image[1:], padding, strict=True)]
    if any(over):
        (top, left), (below, right) = padding, over
        s, image = _padded(s, images, image, (left, left + right, top, top + below), 'constant', 0.0)
        padding = (0, 0)
    if layer.divisor_override is not None:
        divisor = np.array([float(layer.divisor_override)])
    elif layer.count_include_pad:
        divisor = np.array([float(kernel[0] * kernel[1])])
    else:
        divisor = np.outer(*within).reshape(-1).astype(np.float64)
    channels, same = image[0], bool(np.all(divisor == divisor[0]))
    weight = np.full((channels, 1, *kernel), 1.0 / divisor[0] if same else 1.0)
    out = s.mapped(ConvMap(weight, image, stride, padding, (1, 1), channels, images, made))
    if same:
        return out
    factor, zero = np.tile(1.0 / divisor, images * channels), np.zeros(out.dim)
    return out.scaled(factor, zero, np.spacing(factor), zero)


def avgpool2d_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions
                             ) -> List[ImplicitStar]:
    """AvgPool2d."""
    return [_averaged(layer, s, *_images(s, node, layer)) for s in sets]


def global_avgpool_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions
                                  ) -> List[ImplicitStar]:
    """The mean of every channel, or of equal blocks of it."""
    out = []
    for s in sets:
        images, image = _images(s, node, layer)
        out.append(_averaged(_block_pool(layer, *image[1:]) or nn.AvgPool2d(image[1:]), s, images, image))
    return out


def batchnorm_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions
                             ) -> List[ImplicitStar]:
    """BatchNorm1d and BatchNorm2d in evaluation mode: a scale and a shift per channel."""
    fold = _fold_with_bounds(layer)
    return [scale_shift(s, *_per_entry(layer, s, node, fold)) for s in sets]


def pad_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions) -> List[ImplicitStar]:
    """The pads of torch and of ONNX on the two axes of an image."""
    pads, mode, value = _extract_padding(layer, node)
    return [_padded(s, *_images(s, node, layer), pads, mode, value)[0] for s in sets]


def upsample_implicit_exact(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions
                            ) -> List[ImplicitStar]:
    """Nearest upsampling by whole factors: every entry copied to a block."""
    out = []
    for s in sets:
        images, (channels, height, width) = _images(s, node, layer)
        factors = _resolve_scale_factors(layer, height, width, channels, node)
        index = np.arange(s.dim).reshape(images, channels, height, width)
        out.append(s.selected(np.repeat(np.repeat(index, factors[0], axis=2), factors[1], axis=3)))
    return out


def maxpool2d_implicit_approx(layer, sets: List[ImplicitStar], node: NodeInputs, options: RuleOptions
                              ) -> List[ImplicitStar]:
    """MaxPool2d: each window follows one of its entries.

    For an entry x_j of a window, its largest entry y satisfies
    0 <= y - x_j <= max(0, max_{i != j} x_i - x_j), and that is at most
    d_j = max(0, max_{i != j} u_i - l_j) for the ranges [l, u] of the entries. The
    rule takes the entry with the least d_j. Where it is 0, y is x_j.
    """
    record_layer_neurons(sets)
    out = []
    for s in sets:
        images, (channels, height, width) = _images(s, node, layer)
        maxpool2d_reach._check_geometry(layer, height, width)
        maxpool2d_reach._check_supported(layer, height, width)
        cells = [cell for row in maxpool2d_reach._windows(layer, height, width) for cell in row]
        window = np.full((len(cells), max(map(len, cells))), -1)
        for place, cell in enumerate(cells):
            window[place, :len(cell)] = [h * width + w for h, w in cell]
        first = np.arange(images * channels).reshape(-1, 1, 1) * (height * width)
        there = np.broadcast_to(window >= 0, (images * channels, *window.shape)).reshape(-1, window.shape[1])
        entries = (first + np.maximum(window, 0)).reshape(there.shape)
        lo, hi = finite_ranges(s, options)
        low, high = np.where(there, lo[entries], -np.inf), np.where(there, hi[entries], -np.inf)
        each, best = np.arange(len(entries)), np.argmax(high, axis=1)
        most = high[each, best]
        others = np.broadcast_to(most[:, None], high.shape).copy()      # the largest upper end of the other entries
        rest = high.copy()
        rest[each, best] = -np.inf
        others[each, best] = rest.max(axis=1)
        gap = np.where(there, np.maximum(_add_dir(others, -low, 1.0), 0.0), np.inf)
        chosen = np.argmin(gap, axis=1)
        gap, rows = gap[each, chosen], entries[each, chosen]
        if not gap.any():
            out.append(s.selected(rows))
            continue
        middle, half = outward_center_radius(np.zeros(gap.size), gap)
        out.append(s.mapped(SelectMap(rows, s.dim), middle).within_band(half, low.max(axis=1), most))
    return out
