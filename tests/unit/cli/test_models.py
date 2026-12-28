"""The ONNX files of `n2v verify`: the match with the query, the copies made for n2v, and the float64 run."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from n2v.cli import models, spec


def _network(x, y):
    return spec.Network("N", None, [spec.Tensor("X", "real", x)], [], [spec.Tensor("Y", "real", y)])


def test_shapes_are_compared_and_open_axes_take_any_size(make_onnx):
    """A query over another network answered, or a file with an open axis refused although the query sets it."""
    path = make_onnx([helper.make_node("Relu", ["x"], ["y"])], {}, ["batch", 2], [None, 2])
    models.check_onnx(_network((1, 2), (1, 2)), path)
    models.check_onnx(_network((3, 2), (3, 2)), path)
    for x, y in (((1, 3), (1, 2)), ((2,), (1, 2)), ((1, 2), (1, 1))):
        with pytest.raises(spec.CLIError, match="declared with the shape"):
            models.check_onnx(_network(x, y), path)


def test_an_input_with_a_default_value_has_to_be_declared(make_onnx):
    """Section 3.1.3: n2v fixes such an input at its default, so an unsat would be about another network than the
    query's. IR version 3 lists the weights as inputs, and the ACAS Xu files are of that version."""
    path = make_onnx([helper.make_node("Add", ["x", "b"], ["y"])], {"b": [[0, 0]]}, [1, 2], [1, 2])
    model = onnx.load(path)
    model.graph.input.append(helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 2]))
    for version, refused in ((8, True), (4, True), (3, False)):
        model.ir_version = version
        onnx.save(model, path)
        if refused:
            with pytest.raises(spec.CLIError, match=r"declares 1 input\(s\), and the file has 2: x, b") as error:
                models.check_onnx(_network((1, 2), (1, 2)), path)
            assert "1 of these inputs have a value stored in the file, all except x" in str(error.value)
        else:
            models.check_onnx(_network((1, 2), (1, 2)), path)


def test_a_file_that_n2v_takes_is_not_copied(relu_net, tmp_path):
    """A copy of a large file for nothing."""
    assert models.prepare_onnx(_network((1, 2), (1, 2)), relu_net, str(tmp_path)) == relu_net


@pytest.mark.parametrize("x, declared, first", [((1, 6), ["batch", "n"], (1, 6)), ((6,), [6], (1, 6)),
                                                ((2, 3), [None, 3], (1, 2, 3)), ((), [], (1, 1))])
def test_a_prepared_file_computes_the_same(make_onnx, tmp_path, x, declared, first):
    """Entries in another order or another function behind the added Reshape."""
    path = make_onnx([helper.make_node("Neg", ["x"], ["n"]), helper.make_node("Relu", ["n"], ["y"])], {}, declared,
                     declared)
    copy = models.prepare_onnx(_network(x, x), path, str(tmp_path / "."))
    values = np.random.default_rng(0).normal(size=x).astype(np.float32)
    original, prepared = (ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (path, copy))
    assert tuple(prepared.get_inputs()[0].shape) == first
    assert np.array_equal(prepared.run(None, {"x": values.reshape(first)})[0], original.run(None, {"x": values})[0])


@pytest.mark.parametrize("cast", [False, True])
def test_forward64_is_float64_throughout(make_onnx, cast):
    """A Conv, for which onnxruntime has no float64 kernel, or a Cast to float32 inside the graph, that drops the run
    to float32. A sat of the search is trusted because of this run."""
    rng = np.random.default_rng(1)
    weight, x = rng.normal(size=(2, 2, 1, 1)).astype(np.float32), rng.normal(size=(1, 2, 2, 3))
    middle = [helper.make_node("Cast", ["h"], ["c"], to=TensorProto.FLOAT)] if cast else \
        [helper.make_node("Identity", ["h"], ["c"])]
    path = make_onnx([helper.make_node("Conv", ["x", "W"], ["h"]), *middle, helper.make_node("Relu", ["c"], ["y"])],
                     {"W": weight}, [1, 2, 2, 3], [1, 2, 2, 3])
    expected = np.maximum(np.einsum("oihw,bijk->bojk", weight.astype(np.float64), x), 0)
    assert np.abs(models.forward64(path, x) - expected).max() < 1e-15


def test_forward64_reads_constants_inside_nodes(make_onnx):
    """A Constant node that stays float32 beside float64 tensors."""
    constant = numpy_helper.from_array(np.array([[0.1, 0.2]], np.float32))
    path = make_onnx([helper.make_node("Constant", [], ["a"], value=constant),
                      helper.make_node("Constant", [], ["b"], value_float=0.1),
                      helper.make_node("Add", ["x", "a"], ["h"]), helper.make_node("Add", ["h", "b"], ["y"])],
                     {}, [1, 2], [1, 2])
    x = np.array([[1 / 3, 2 / 3]])
    expected = x + np.float64(np.float32([[0.1, 0.2]])) + np.float64(np.float32(0.1))
    assert np.array_equal(models.forward64(path, x), expected)
