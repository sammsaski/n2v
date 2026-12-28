"""
A quantized ONNX network without its rounding, for a gradient search.

A network in the QDQ form rounds each value to 8 bits and back
(`QuantizeLinear`, then `DequantizeLinear`). That step has the slope 0, so no
gradient passes it. `without_rounding` leaves these steps out. The result is
another network: it says where to search, and never decides anything. Every
point of the search goes through the original file.
"""

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _dequantized(values, scale, zero, axis):
    """The numbers that a DequantizeLinear gives for stored integers."""
    if scale.size > 1:
        shape = [1] * values.ndim
        shape[axis] = scale.size
        scale, zero = scale.reshape(shape), zero.reshape(shape)
    return ((values.astype(np.int64) - zero.astype(np.int64)) * scale).astype(np.float32)


def without_rounding(path: str) -> onnx.ModelProto:
    """
    The network of a file with each QuantizeLinear and DequantizeLinear on
    values replaced by the values, and each DequantizeLinear on stored
    integers by the numbers it gives.

    Raises:
        ValueError: when a scale is no constant, or an integer tensor has
            another reader than a DequantizeLinear.
    """
    model = onnx.load(path)
    graph = model.graph
    constants = {t.name: t for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            constants[node.output[0]] = node.attribute[0].t
    rounded, nodes, added = {}, [], []
    for node in graph.node:
        if node.op_type == "QuantizeLinear":
            rounded[node.output[0]] = node.input[0]
        elif node.op_type == "DequantizeLinear":
            if node.input[0] in rounded:
                nodes.append(helper.make_node("Identity", [rounded[node.input[0]]], [node.output[0]]))
                continue
            if any(name not in constants for name in node.input):
                raise ValueError(f"{node.name or node.output[0]} reads integers that the file does not store")
            values, scale, *zero = (numpy_helper.to_array(constants[name]) for name in node.input)
            axis = next((a.i for a in node.attribute if a.name == "axis"), 1)
            numbers = _dequantized(values, scale, zero[0] if zero else np.zeros_like(scale, dtype=np.int64), axis)
            added.append(numpy_helper.from_array(numbers, node.output[0]))
        else:
            if any(name in rounded for name in node.input):
                raise ValueError(f"{node.op_type} reads rounded integers")
            nodes.append(node)
    if any(out.name in rounded for out in graph.output):
        raise ValueError("an output holds rounded integers")
    read = {name for node in nodes for name in node.input} | {out.name for out in graph.output}
    kept = [t for t in graph.initializer if t.name in read] + [t for t in added if t.name in read]
    new = helper.make_graph(nodes, graph.name, [i for i in graph.input if i.name not in constants or i.name in read],
                            graph.output, kept)
    result = helper.make_model(new, opset_imports=model.opset_import)
    result.ir_version = model.ir_version
    return result
