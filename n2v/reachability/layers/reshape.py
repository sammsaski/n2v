"""
Reshape: the entries of a tensor under another shape.

A reshape keeps the entries of its tensor in row-major order, so the target
decides only how the result is stored. Every rule here moves entries and
computes no number: the result is the exact image over the predicate system
of the input, every entry with the rounding radius it had.

The layer is the Reshape of an ONNX file, whose target is a constant of the
node (`node.constants['shape']`) and where a 0 entry copies the dimension of
the input at its place, or TensorReshape, which stands for Tensor.reshape and
Tensor.view of a traced torch network, where a 0 entry is a dimension with no
entries.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from onnx2torch.node_converters.reshape import OnnxReshape

from n2v.reachability.layers._layout import (
    entry_count,
    reshape_box,
    reshape_flat_star,
    reshape_flat_zono,
    reshape_image_star,
    reshape_image_zono,
)
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono


class TensorReshape(nn.Module):
    """Tensor.reshape and Tensor.view of torch as a layer. The walk of a
    traced network puts it in the place of the method call."""

    def forward(self, input_tensor: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
        return input_tensor.reshape(tuple(shape))


def _output_shape(target_shape: Tuple[int, ...], total: int,
                          input_shape: Optional[Tuple[int, ...]],
                          copies_zero: bool) -> Tuple[int, ...]:
    """The shape of the tensor a reshape of ``total`` entries returns.

    With ``copies_zero`` (ONNX Reshape) a 0 entry of the target is the
    input's dimension at the same place. An entry of -1 is what the other
    entries leave of ``total``.

    Raises:
        NotImplementedError: A 0 entry copies a dimension that
            ``input_shape`` does not give.
        ValueError: The target does not hold ``total`` entries.
    """
    shape = [int(v) for v in target_shape]
    if copies_zero:
        for axis, entry in enumerate(shape):
            if entry != 0:
                continue
            if input_shape is None or axis >= len(input_shape):
                raise NotImplementedError(
                    f"Reshape to {tuple(shape)} copies dimension {axis} of its input, whose "
                    f"tensor shape is not on record")
            shape[axis] = int(input_shape[axis])
    refusal = ValueError(f"Cannot reshape {total} entries to shape {tuple(int(v) for v in target_shape)}")
    if shape.count(-1) > 1:
        raise refusal
    if -1 in shape:
        known = int(np.prod([entry for entry in shape if entry != -1], dtype=np.int64))
        if known <= 0 or total % known:
            raise refusal
        shape[shape.index(-1)] = total // known
    if any(entry < 0 for entry in shape) or int(np.prod(shape, dtype=np.int64)) != total:
        raise refusal
    return tuple(shape)


def reshape_sets(input_sets: List, target_shape: tuple,
                    force_flat: bool = False, *, input_shape=None,
                    copies_zero: bool = False) -> List:
    """
    Reshape sets to a new shape.

    A reshape keeps the entries of its tensor in row-major order, so the
    target decides only how the result is stored. A target that starts with
    a batch axis of one is stored by its remaining entries: three of them,
    (C, H, W), make an image set (ONNX uses NCHW format; ImageStar stores
    HWC internally). Any other target has no batch axis of one in front and
    is stored flat, in row-major order.

    Args:
        input_sets: List of input sets
        target_shape: The target of the node, with every entry of the output
            tensor (the batch entry included). One entry may be -1.
        force_flat: keep an already-flat set flat even for a 3-D target
            (non-image reshape, e.g. the transformer head-split). The caller
            sets this when the reshape does not feed a spatial (conv/pool)
            consumer; a reshape preserves ONNX row-major order, so staying
            flat is exact and avoids the CHW->HWC image reinterpretation.
        input_shape: The tensor shape of the node's input, which a 0 entry
            of an ONNX target copies from.
        copies_zero: A 0 entry of the target copies the input's dimension at
            its place (ONNX Reshape). Otherwise a 0 entry is a dimension
            with no entries (torch).

    Returns:
        List of reshaped sets

    Raises:
        NotImplementedError: A 0 entry copies a dimension of an input whose
            tensor shape is not on record.
        ValueError: The target does not hold the entries of the set.
    """
    output_sets = []
    if not input_sets:
        return output_sets

    total = entry_count(input_sets[0])
    output_shape = _output_shape(
        target_shape, total, input_shape if copies_zero else None, copies_zero)
    if len(output_shape) >= 2 and output_shape[0] == 1:
        spatial_shape = output_shape[1:]  # Remove batch dim
    else:
        spatial_shape = (total,)

    for s in input_sets:
        if isinstance(s, ImageStar):
            output_sets.append(reshape_image_star(s, spatial_shape))
        elif isinstance(s, ImageZono):
            output_sets.append(reshape_image_zono(s, spatial_shape))
        elif isinstance(s, Star):
            output_sets.append(reshape_flat_star(s, spatial_shape, force_flat))
        elif isinstance(s, Zono):
            output_sets.append(reshape_flat_zono(s, spatial_shape, force_flat))
        elif isinstance(s, Box):
            output_sets.append(reshape_box(s, spatial_shape))
        else:
            # For Hexatope/Octatope, reshape is just reinterpretation
            output_sets.append(s)

    return output_sets


def _reshape(layer, sets: List, node: NodeInputs) -> List:
    """The sets under the target of the node. An image set is returned only
    where a node that reads the result takes an image (node.feeds_image)."""
    target = tuple(int(v) for v in np.atleast_1d(np.asarray(node.constants.get('shape', ()))))
    return reshape_sets(sets, target, force_flat=not node.feeds_image,
                        input_shape=node.shapes[0] if node.shapes else None,
                        copies_zero=isinstance(layer, OnnxReshape))


def reshape_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Reshape of stars and image stars: the exact image.

    Args:
        layer: An ONNX Reshape or a TensorReshape.
        sets: The input stars or image stars.
        node: constants['shape'] is the target, with every entry of the
            output tensor. shapes[0] is the tracked shape of the input, which
            a 0 entry of an ONNX target copies from. feeds_image says whether
            a target (1, C, H, W) is returned as an image star.
        options: Not read.

    Returns:
        One set per input set.

    Raises:
        NotImplementedError: A 0 entry copies a dimension of an input whose
            tensor shape is not tracked.
        ValueError: The target does not hold the entries of the set.
    """
    return _reshape(layer, sets, node)


def reshape_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Reshape of zonotopes and image zonotopes: the exact image. Arguments
    and refusals as in reshape_star_exact."""
    return _reshape(layer, sets, node)


def reshape_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Reshape of boxes: the exact image. A box stays flat. Arguments and
    refusals as in reshape_star_exact."""
    return _reshape(layer, sets, node)


def reshape_hexatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Reshape of hexatopes: the exact image. A hexatope stays flat.
    Arguments and refusals as in reshape_star_exact."""
    return _reshape(layer, sets, node)


def reshape_octatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Reshape of octatopes: the exact image. An octatope stays flat.
    Arguments and refusals as in reshape_star_exact."""
    return _reshape(layer, sets, node)
