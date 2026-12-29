"""A graph output that is one of several outputs of its node.

onnx2torch returns the whole tuple of a node with several outputs. An
Identity node behind each such graph output gives the converter a node of one
output.

Oracle: onnxruntime.
"""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

import n2v
from n2v.utils.model_loader import load_onnx
from tests.cell_support import assert_covered, flat_set, reach_model

_SIZES = {"A": 1, "B": 2, "C": 3}


def _file(tmp_path, outputs, opset=13, extra=()):
    """X of shape (1, 6) split into A, B and C of 1, 2 and 3 entries."""
    inits = [numpy_helper.from_array(np.int64([1, 2, 3]), "S")] if opset >= 13 else []
    node = (helper.make_node("Split", ["X", "S"], ["A", "B", "C"], axis=1) if opset >= 13
            else helper.make_node("Split", ["X"], ["A", "B", "C"], axis=1, split=[1, 2, 3]))
    graph = helper.make_graph(
        [node, *extra], "g", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 6])],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, [1, _SIZES.get(o, 3)]) for o in outputs], inits)
    path = str(tmp_path / "split.onnx")
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8), path)
    return path


def _onnxruntime(path, x):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"X": x.astype(np.float32)})


@pytest.mark.parametrize("opset", [11, 13])
@pytest.mark.parametrize("outputs", ["A", "B", "C", "CA", "BA", "AB", "CBA", "ABC"])
def test_the_outputs_are_those_of_the_file(tmp_path, outputs, opset):
    """Catches a module that returns another piece, all pieces, or the pieces
    in the order of the node."""
    path = _file(tmp_path, outputs, opset)
    x = np.arange(6, dtype=np.float32)[None] - 2
    got = load_onnx(path)(torch.from_numpy(x))
    got = [got] if isinstance(got, torch.Tensor) else list(got)
    want = _onnxruntime(path, x)
    assert len(got) == len(want)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(a.numpy(), b)


@pytest.mark.parametrize("kind", ["Star", "Zono", "Box"])
@pytest.mark.parametrize("output", "ABC")
def test_one_piece_is_reached(tmp_path, output, kind):
    path = _file(tmp_path, output)
    lo, hi = np.arange(6) - 3.0, np.arange(6) - 2.5
    sets = reach_model(load_onnx(path), flat_set(kind, lo, hi), "approx", output)
    points = lo + (hi - lo) * np.random.default_rng(0).integers(0, 9, size=(32, 6)) / 8
    outputs = [_onnxruntime(path, p[None])[0] for p in points]
    assert_covered(sets, outputs, output)
    np.testing.assert_allclose(sets[0].bounds()[0].reshape(-1), np.split(lo, [1, 3])["ABC".index(output)], atol=1e-5)


def test_a_piece_that_another_node_reads_too(tmp_path):
    """B is a graph output and the input of a Relu whose output is one too."""
    path = _file(tmp_path, "BR", extra=[helper.make_node("Relu", ["C"], ["R"])])
    x = np.arange(6, dtype=np.float32)[None] - 4
    for a, b in zip(load_onnx(path)(torch.from_numpy(x)), _onnxruntime(path, x)):
        np.testing.assert_array_equal(a.numpy(), b)


def test_verify_reads_one_piece(tmp_path):
    path = _file(tmp_path, "B")
    lo = np.arange(6.0)
    for bound, verdict in ((3.0, "UNSAT"), (2.25, "SAT")):     # the last entry of B is in [2, 2.5]
        above = n2v.HalfSpace(np.array([[0.0, -1.0]]), np.array([[-bound]]))
        assert n2v.verify(path, n2v.Spec.from_box(lo, lo + 0.5, above)).verdict == verdict


# --------------------------------------------------------------------------- #
# Optional outputs (the mask of Dropout, for example)                         #
# --------------------------------------------------------------------------- #
def _optional(tmp_path, op, inner, read=False):
    """X of shape (2, 1, 4, 4) through a node that names its second output:
    read by nobody, or (read) by a Cast. inner: a Neg reads the first one."""
    attributes = {"kernel_shape": [2, 2], "strides": [2, 2]} if op == "MaxPool" else {}
    shape = [2, 1, 2, 2] if op == "MaxPool" else [2, 1, 4, 4]
    second = [2, 1, 4, 1] if op == "LayerNormalization" else shape
    scale = ["scale"] if op == "LayerNormalization" else []
    nodes = [helper.make_node(op, ["X", *scale], ["F" if inner else "Y", "second"], **attributes)]
    outputs = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, shape)]
    if inner:
        nodes.append(helper.make_node("Neg", ["F"], ["Y"]))
    if read:
        nodes.append(helper.make_node("Cast", ["second"], ["Z"], to=TensorProto.FLOAT))
        outputs.append(helper.make_tensor_value_info("Z", TensorProto.FLOAT, second))
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 1, 4, 4])
    weights = [numpy_helper.from_array(np.arange(1, 5, dtype=np.float32), name) for name in scale]
    graph = helper.make_graph(nodes, "g", [x], outputs, weights)
    path = str(tmp_path / "optional.onnx")
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)
    return path


OPTIONAL = ["Dropout", "LayerNormalization", "MaxPool"]


@pytest.mark.parametrize("inner", [False, True], ids=["graph-output", "inner"])
@pytest.mark.parametrize("op", OPTIONAL)
def test_an_optional_output_that_nobody_reads(tmp_path, op, inner):
    """The converter's module returns the first output alone, and the graph
    around it would take entry 0 of the batch for it. Without the comparison
    with onnxruntime nothing else catches that."""
    path = _optional(tmp_path, op, inner)
    x = np.random.default_rng(0).uniform(-1, 1, (2, 1, 4, 4)).astype(np.float32)
    got = load_onnx(path, check_onnxruntime=False)(torch.from_numpy(x))
    np.testing.assert_allclose(got.detach().numpy(), _onnxruntime(path, x)[0], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("op", OPTIONAL)
def test_an_optional_output_that_is_read_is_refused(tmp_path, op):
    with pytest.raises(NotImplementedError):
        load_onnx(_optional(tmp_path, op, True, read=True), check_onnxruntime=False)
