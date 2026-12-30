"""
Inputs that a network reads only as whole numbers.

A detector whose input holds the position of a patch converts this position to
an integer before anything else (`Cast` to int64). Then the network has one
output for all inputs with the same whole part, a box of such inputs has
finitely many cases, and a verifier can go through all of them.
`reads_only_whole_part` shows this on the ONNX graph.
"""

import math
from typing import Dict, Optional

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


def _constants(graph) -> Dict[str, np.ndarray]:
    found = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            found[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)
    return found


def _selected(node, entries: np.ndarray, constants) -> Optional[np.ndarray]:
    """The entries that a Slice, a Gather or an Identity hands on, or None
    when they are not known from the file."""
    if node.op_type == "Identity":
        return entries
    others = [constants.get(name) for name in node.input[1:]]
    if any(name and value is None for name, value in zip(node.input[1:], others)) or not others:
        return None
    if node.op_type == "Gather":
        axis = next((a.i for a in node.attribute if a.name == "axis"), 0)
        return np.take(entries, others[0], axis=axis)
    if node.op_type == "Slice" and len(others) >= 2:
        starts, ends = (np.ravel(value) for value in others[:2])
        axes = np.ravel(others[2]) if len(others) > 2 and others[2] is not None else np.arange(starts.size)
        steps = np.ravel(others[3]) if len(others) > 3 and others[3] is not None else np.ones(starts.size, int)
        if np.any(steps <= 0):
            return None
        parts = [slice(None)] * entries.ndim
        for start, end, axis, step in zip(starts, ends, axes, steps):
            parts[int(axis)] = slice(int(start), int(end), int(step))
        return entries[tuple(parts)]
    return None


def reads_only_whole_part(path: str, marked) -> bool:
    """
    Whether the outputs of a network depend on the marked inputs only through
    their whole part, the number without its digits after the point.

    Args:
        path: The ONNX file, with one input tensor.
        marked: A bool for each entry of the flat input.

    Returns:
        True when each marked entry goes from the input through Slice, Gather
        and Identity only into a Cast to int32 or int64. False when it does
        not, or when the graph does not show it.
    """
    graph = onnx.load(path).graph
    constants = _constants(graph)
    inputs = [i for i in graph.input if i.name not in constants]
    if len(inputs) != 1 or any(a.HasField("g") or a.graphs for n in graph.node for a in n.attribute):
        return False
    marked = np.asarray(marked, dtype=bool).reshape(-1)
    shape = [d.dim_value or 1 for d in inputs[0].type.tensor_type.shape.dim]
    if int(np.prod(shape)) != marked.size:
        return False
    # For each tensor that still holds entries of the input, their numbers.
    holds = {inputs[0].name: np.arange(marked.size).reshape(shape)}
    outputs = {o.name for o in graph.output}
    for node in graph.node:
        for position, name in enumerate(node.input):
            if name not in holds or not marked[holds[name]].any():
                continue
            if node.op_type == "Shape":
                continue
            if node.op_type == "Cast" and node.attribute[0].i in (TensorProto.INT32, TensorProto.INT64):
                continue
            handed = _selected(node, holds[name], constants) if position == 0 else None
            if handed is None:
                return False
            holds[node.output[0]] = handed
    return not any(name in holds and marked[holds[name]].any() for name in outputs)


def whole_values(low: float, high: float, kind=np.float32) -> np.ndarray:
    """For each whole part of the numbers of a type in [low, high] one of
    these numbers, in the type."""
    low, high = float(kind(low)), float(kind(high))
    # Counted with whole numbers of Python: a count in the type itself repeats a number from 2^24 on.
    whole = np.array(range(math.trunc(low), math.trunc(high) + 1), dtype=np.float64)
    values = np.unique(np.clip(whole, low, high).astype(kind))
    if max(abs(low), abs(high)) < 2.0 ** 24:            # below it every whole number is a number of the type
        assert np.array_equal(np.trunc(values), whole)
    return values
