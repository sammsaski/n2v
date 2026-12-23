"""
Slice: the entries of a tensor that an ONNX Slice keeps.

Every entry of the output is one entry of the input, so the rules select
entries and compute no number: the result is the exact image over the
predicate system of the input, every entry with the rounding radius it had.

A Slice of opset 10 or later reads its starts, ends, axes and steps from the
node (`node.constants`). A Slice of opset 9 or earlier stores them in the
module, all of step 1. An image set is sliced on its tensor (1, C, H, W) and
must stay one image. A flat set is sliced on the tracked shape of its tensor
(`node.shapes[0]`) and is refused without one.
"""

from typing import Callable, List

import numpy as np
import torch
from onnx2torch.node_converters.slice import OnnxSliceV9

from n2v.reachability.layers._layout import image_from_index_tensor, image_index_tensor, select_entries
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.onnx_modules import slice_positions


def _kept_by_slice(tensor: np.ndarray, starts: np.ndarray, ends: np.ndarray, axes: np.ndarray,
                steps: np.ndarray) -> np.ndarray:
    """The entries of `tensor` that an ONNX Slice of opset 10 or later
    keeps, by `slice_positions` along each of its axes."""
    if not len(starts) == len(ends) == len(axes) == len(steps):
        raise ValueError("Slice: starts, ends, axes and steps differ in length")
    for start, end, axis, step in zip(starts, ends, axes, steps):
        start, end, axis, step = int(start), int(end), int(axis), int(step)
        if step == 0 or not -tensor.ndim <= axis < tensor.ndim:
            raise ValueError(f"Slice: step {step} on axis {axis} of {tensor.ndim} axes")
        kept = slice_positions(start, end, step, tensor.shape[axis])
        tensor = np.take(tensor, np.array(kept, dtype=np.int64), axis=axis)
    return tensor


def _kept(layer, node: NodeInputs) -> Callable[[np.ndarray], np.ndarray]:
    """The function that returns, of a tensor of positions, the positions the
    Slice keeps."""
    if isinstance(layer, OnnxSliceV9):
        # Opset 9 and earlier: the slices are stored in the module, all of
        # step 1, where torch's indexing is the ONNX rule.
        def kept(index: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return layer(torch.from_numpy(index)).numpy()
        return kept
    given = {**node.arguments, **node.constants}
    if 'starts' not in given or 'ends' not in given:
        raise NotImplementedError("Slice: the node gives no starts and ends")
    values = {name: np.asarray(value, dtype=np.int64).reshape(-1) for name, value in given.items()}
    starts, ends = values['starts'], values['ends']
    axes = values.get('axes', np.arange(len(starts)))
    steps = values.get('steps', np.ones(len(starts), dtype=np.int64))

    def kept(index: np.ndarray) -> np.ndarray:
        return _kept_by_slice(index, starts, ends, axes, steps)
    return kept


def _slice(layer, sets: List, node: NodeInputs) -> List:
    kept = _kept(layer, node)
    if isinstance(sets[0], (ImageStar, ImageZono)):
        return [image_from_index_tensor(s, kept(image_index_tensor(s)), "Slice") for s in sets]
    if not node.shapes:
        raise NotImplementedError(
            "Slice of a flat set: the tensor shape of its input is not tracked, so its axes "
            "cannot be read; give input_shape")
    shape = tuple(int(v) for v in node.shapes[0])
    size = int(np.prod(shape))
    rows = kept(np.arange(size).reshape(shape)).reshape(-1)
    if rows.size == 0:
        raise NotImplementedError("Slice: the result has no entries")
    return select_entries(sets, rows, size)


def slice_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Slice of stars and image stars: the exact image.

    Args:
        layer: The ONNX Slice module.
        sets: The input stars or image stars.
        node: constants holds starts, ends and, where the node gives them,
            axes and steps. For a flat star, shapes[0] is the tracked shape
            of the input tensor.
        options: Not read.

    Returns:
        One set per input set, of the same type.

    Raises:
        NotImplementedError: A node of opset 10 or later that gives no
            starts and ends, a flat star with no tracked shape, a result
            with no entries, or a slice of an image star that does not leave
            one image.
        ValueError: starts, ends, axes and steps differ in length, a step is
            0, or the tracked shape does not have the star's number of
            entries.
    """
    return _slice(layer, sets, node)


def slice_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Slice of zonotopes and image zonotopes: the exact image. Arguments and
    refusals as in slice_star_exact."""
    return _slice(layer, sets, node)


def slice_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Slice of boxes: the exact image. Arguments and refusals as in
    slice_star_exact for a flat star."""
    return _slice(layer, sets, node)
