"""The ONNX files of an ``n2v verify`` run: checked against the query, prepared for n2v, and run in float64."""

import os
from typing import List, Optional

import numpy as np

from n2v.cli.spec import CLIError, Network


def _inputs(model) -> list:
    """The inputs of a model that a query has to declare.

    A file of IR version 3 or lower lists its weights among the inputs, because the format asked for it. From version
    4 on, an input with an initializer is an input with a default value, and the standard wants it declared
    (section 3.1.3).
    """
    if model.ir_version >= 4:
        return list(model.graph.input)
    weights = {i.name for i in model.graph.initializer}
    return [i for i in model.graph.input if i.name not in weights]


def _dims(value) -> Optional[List[Optional[int]]]:
    """The shape a file declares: None for an open axis, and None for the whole where it declares no shape."""
    tensor = value.type.tensor_type
    if not tensor.HasField("shape"):
        return None
    return [d.dim_value if d.dim_value > 0 else None for d in tensor.shape.dim]


def _listed(names: List[str]) -> str:
    return ", ".join(names[:10]) + (", ..." if len(names) > 10 else "")


def check_onnx(network: Network, path: str) -> None:
    """Refuse a file whose inputs and outputs are not those that the query declares, in number or in shape."""
    import onnx

    try:
        model = onnx.load(path, load_external_data=False)
    except Exception as error:    # protobuf raises types of its own
        raise CLIError(f"cannot read the ONNX file {path!r} of network {network.name!r}: {error}") from error
    problems = []
    for kind, declared, present in (("input", network.inputs, _inputs(model)),
                                    ("output", network.outputs, list(model.graph.output))):
        if len(declared) != len(present):
            problems.append(f"the query declares {len(declared)} {kind}(s), and the file has {len(present)}: "
                            + _listed([v.name for v in present]))
            stored = {i.name for i in model.graph.initializer}
            free = [v.name for v in present if v.name not in stored]
            if kind == "input" and len(declared) < len(present) and len(free) < len(present):
                problems.append(
                    f"{len(present) - len(free)} of these inputs have a value stored in the file"
                    + (f", all except {_listed(free)}" if free else "") + ", so they are probably weights. The "
                    "standard wants every input declared, those with a stored value included (VNN-LIB 2.1, section "
                    "3.1.3). If they are weights, remove them from the input list of the file. The guide \"How to "
                    "verify from the command line\" shows how")
            continue
        for tensor, value in zip(declared, present):
            dims = _dims(value)
            if dims is not None and (len(dims) != len(tensor.shape)
                                     or any(d not in (None, n) for d, n in zip(dims, tensor.shape))):
                shown = ",".join("?" if d is None else str(d) for d in dims)
                problems.append(f"{kind} {tensor.name!r} is declared with the shape {list(tensor.shape)}, and "
                                f"{value.name!r} has [{shown}] in the file")
    if problems:
        raise CLIError(f"the ONNX file {path} does not match network {network.name!r} of the query:\n  "
                       + "\n  ".join(problems))


def _set_shape(value, shape) -> None:
    dims = value.type.tensor_type.shape.dim
    del dims[:]
    for n in shape:
        dims.add().dim_value = n


def prepare_onnx(network: Network, path: str, folder: str) -> str:
    """The file that n2v loads: `path`, or a changed copy in `folder` where n2v could not take the file as it is.

    - The query gives the size of every open axis, so the copy has the shapes of the query.
    - n2v searches over inputs with a first axis of 1. An input without one gets it, and a Reshape takes it away.
      The order of the entries stays the same.
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(path)
    x, y = _inputs(model)[0], model.graph.output[0]
    source, target = network.inputs[0], network.outputs[0]
    is_open = [dims is None or None in dims for dims in (_dims(x), _dims(y))]
    no_batch_axis = len(source.shape) < 2 or source.shape[0] != 1
    if not any(is_open) and not no_batch_axis:
        return path
    _set_shape(x, source.shape)
    _set_shape(y, target.shape)
    if no_batch_axis:
        inner, shape = "n2v_cli_input", "n2v_cli_shape"
        for node in model.graph.node:
            for i, name in enumerate(node.input):
                if name == x.name:
                    node.input[i] = inner
        model.graph.node.insert(0, helper.make_node("Reshape", [x.name, shape], [inner]))
        model.graph.initializer.append(numpy_helper.from_array(np.array(source.shape, dtype=np.int64), shape))
        _set_shape(x, (1, *source.shape) if source.shape else (1, 1))
    copy = os.path.join(folder, f"{network.name}.onnx")
    onnx.save(model, copy)
    return copy


def _in_float64(model) -> None:
    """Turn every float32 and float16 tensor and type of a model into float64. The weights keep their values."""
    from onnx import AttributeProto, TensorProto, helper, numpy_helper

    narrow = (TensorProto.FLOAT, TensorProto.FLOAT16)

    def widen(tensor):
        if tensor.data_type in narrow:
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float64), tensor.name))

    def walk(graph):
        for tensor in graph.initializer:
            widen(tensor)
        for value in [*graph.input, *graph.output, *graph.value_info]:
            if value.type.tensor_type.elem_type in narrow:
                value.type.tensor_type.elem_type = TensorProto.DOUBLE
        for node in graph.node:
            for a in list(node.attribute):
                if a.type == AttributeProto.TENSOR:
                    widen(a.t)
                elif a.type == AttributeProto.GRAPH:
                    walk(a.g)
                elif a.type == AttributeProto.GRAPHS:
                    for inner in a.graphs:
                        walk(inner)
                if node.op_type == "Cast" and a.name == "to" and a.i in narrow:
                    a.i = TensorProto.DOUBLE
                if node.op_type == "Constant" and a.name in ("value_float", "value_floats"):
                    values = np.float64(a.f if a.name == "value_float" else list(a.floats))
                    node.attribute.remove(a)
                    node.attribute.append(helper.make_attribute("value", numpy_helper.from_array(np.asarray(values))))

    walk(model.graph)


def forward64(path: str, x: np.ndarray) -> np.ndarray:
    """The output of the ONNX file at `x`, computed in float64.

    onnxruntime runs the graph where it has float64 kernels for it. It has none for Conv, for example. The reference
    implementation of ONNX runs the graph then. Neither is a part of n2v, so an error of n2v's own conversion of the
    file shows here.
    """
    import onnx
    import onnxruntime
    from onnx.reference import ReferenceEvaluator

    model = onnx.load(path)
    name = _inputs(model)[0].name
    _in_float64(model)
    feed = {name: np.asarray(x, dtype=np.float64)}
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 4
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    try:
        session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        output = session.run(None, feed)[0]
    except Exception:             # onnxruntime raises types of its own
        output = ReferenceEvaluator(model).run(None, feed)[0]
    output = np.asarray(output)
    if output.dtype != np.float64:
        raise CLIError(f"the output of {path} has the type {output.dtype} when it is computed in float64")
    return output
