"""
Split: the chunks of a tensor along one axis.

Every entry of a chunk is one entry of the input, so the rules select entries
and compute no number: each chunk is the exact image over the predicate
system of the input, every entry with the rounding radius it had.

Split is the one layer with several outputs. Its rules return one item per
output of the node: the list of the sets of that chunk, or None for a chunk
with no entries. The sizes are a constant of the node
(`node.constants['split']`, opset 13 and later) or an attribute of the
module; without sizes the axis is cut into equal chunks, and with the
num_outputs of opset 18 the last chunk can be smaller. An image set is
split on its tensor (1, C, H, W); a flat set on the tracked shape of its
tensor (`node.shapes[0]`), and it is refused without one.
"""

from typing import List, Optional

import numpy as np
from onnx2torch.node_converters.split import OnnxSplit13

from n2v.reachability.layers._layout import (
    image_from_index_tensor,
    image_index_tensor,
    image_tensor_axis,
    select_entries,
)
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.onnx_modules import OnnxSplit18


def _split(layer, sets: List, node: NodeInputs) -> List[Optional[List]]:
    first = sets[0]
    if isinstance(layer, OnnxSplit13):
        sizes = node.constants.get('split')
        sizes = None if sizes is None else [int(v) for v in np.atleast_1d(sizes)]
    elif isinstance(layer, OnnxSplit18):
        sizes = None                    # follow from the length of the axis, below
    else:
        sizes = None if layer.split is None else list(layer.split)

    # The chunks are read on a tensor of positions, split along the true
    # tensor axis; each chunk is an exact selection of entries.
    image = isinstance(first, (ImageStar, ImageZono))
    if image:
        shape = (1, first.num_channels, first.height, first.width)
        axis = image_tensor_axis(layer.axis, "Split")
        for s in sets:
            if (1, s.num_channels, s.height, s.width) != shape:
                raise ValueError("Split: the pieces of its input differ in shape")
    else:
        if not node.shapes or len(node.shapes[0]) == 0:
            raise NotImplementedError(
                "Split of a flat set: the tensor shape of its input is not tracked, so its axis "
                "cannot be read; give input_shape")
        shape = tuple(int(v) for v in node.shapes[0])
        axis = layer.axis % len(shape)
    if isinstance(layer, OnnxSplit18):
        sizes = layer.chunk_sizes(shape[axis])
    elif sizes is None:
        num_splits = layer.num_splits
        if shape[axis] % num_splits != 0:
            raise ValueError(
                f"Split: axis length {shape[axis]} (shape {tuple(shape)}, axis {axis}) is not "
                f"divisible into {num_splits} equal chunks")
        sizes = [shape[axis] // num_splits] * num_splits
    if sum(sizes) != shape[axis]:
        raise ValueError(
            f"Split sizes {sizes} do not sum to axis length {shape[axis]} "
            f"(shape {tuple(shape)}, axis {axis})")
    if any(size < 0 for size in sizes):
        raise ValueError(f"Split: sizes {sizes}")
    cuts = np.cumsum(sizes)[:-1]
    if image:
        return [None if chunk.size == 0
                else [image_from_index_tensor(s, chunk, "Split") for s in sets]
                for chunk in np.split(image_index_tensor(first), cuts, axis=axis)]
    size = int(np.prod(shape))
    return [None if chunk.size == 0 else select_entries(sets, chunk.flatten(), size)
            for chunk in np.split(np.arange(size).reshape(shape), cuts, axis=axis)]


def split_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List[Optional[List]]:
    """Split of stars and image stars: the exact image of every chunk.

    Args:
        layer: The ONNX Split module; its axis, its number of outputs and,
            before opset 13, its sizes are read.
        sets: The input stars or image stars.
        node: constants['split'] holds the sizes where the node gives them.
            For a flat star, shapes[0] is the tracked shape of the input
            tensor.
        options: Not read.

    Returns:
        One item per output of the node: the sets of that chunk, one per
        input set, or None for a chunk with no entries.

    Raises:
        NotImplementedError: A flat star with no tracked shape, the batch
            axis of an image star, or a chunk of an image star that is not
            one image.
        ValueError: Sizes that do not fill the axis, an axis that does not
            divide into equal chunks, or pieces of different shapes.
    """
    return _split(layer, sets, node)


def split_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List[Optional[List]]:
    """Split of zonotopes and image zonotopes: the exact image of every
    chunk. Arguments, result and refusals as in split_star_exact."""
    return _split(layer, sets, node)


def split_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List[Optional[List]]:
    """Split of boxes: the exact image of every chunk. Arguments, result and
    refusals as in split_star_exact for a flat star."""
    return _split(layer, sets, node)
