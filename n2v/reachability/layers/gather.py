"""
Gather: the entries of a tensor at constant indices along one axis.

Every entry of the output is one entry of the input (an index may repeat an
entry), so the rules select entries and compute no number: the result is the
exact image over the predicate system of the input, every entry with the
rounding radius it had. The indices are a constant of the node
(`node.constants['indices']`). The entries are read on the tracked shape of
the input tensor (`node.shapes[0]`), and the result is a flat set in the
row-major order of the output tensor.
"""

from typing import List

import numpy as np

from n2v.reachability.layers._layout import select_entries
from n2v.reachability.rule import NodeInputs, RuleOptions


def _gather(layer, sets: List, node: NodeInputs) -> List:
    if 'indices' not in node.constants:
        raise NotImplementedError("Gather: the node gives no constant indices")
    if not node.shapes:
        raise NotImplementedError(
            "Gather: the tensor shape of its input is not tracked, so its axis cannot be read; "
            "give input_shape")
    indices = np.asarray(node.constants['indices'], dtype=np.int64)
    shape = tuple(int(v) for v in node.shapes[0])
    axis = int(getattr(layer, '_axis', 0)) % len(shape)
    size = int(np.prod(shape))
    rows = np.take(np.arange(size).reshape(shape), indices, axis=axis).flatten()
    return select_entries(sets, rows, size)


def gather_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Gather of stars and image stars: the exact image, as flat stars.

    Args:
        layer: The ONNX Gather module; its axis is read.
        sets: The input stars or image stars.
        node: constants['indices'] holds the indices. shapes[0] is the
            tracked shape of the input tensor.
        options: Not read.

    Returns:
        One flat star per input set.

    Raises:
        NotImplementedError: No constant indices, or no tracked shape.
        ValueError: The tracked shape does not have the set's number of
            entries.
    """
    return _gather(layer, sets, node)


def gather_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Gather of zonotopes and image zonotopes: the exact image, as flat
    zonotopes. Arguments and refusals as in gather_star_exact."""
    return _gather(layer, sets, node)


def gather_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Gather of boxes: the exact image. Arguments and refusals as in
    gather_star_exact."""
    return _gather(layer, sets, node)
