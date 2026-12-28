"""ONNX files as VNN-LIB's test suite writes them: an input without a batch
axis, and weights given by Constant nodes.

The first axis of such an input is an axis of the data. A search that stacks
its samples along it runs another function (a maximum over that axis would
mix the samples), so each sample is run on its own.

Oracle: onnxruntime on the same file.
"""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

import n2v
from n2v.utils.falsify import FalsifyConfig
from n2v.utils.model_loader import load_onnx
from tests.cell_support import assert_covered, flat_set, image_set, reach_model, replay_onnx, samples, save_onnx


def _node(op, *inputs, out="Y", **attributes):
    return helper.make_node(op, list(inputs), [out], **attributes)


def _above(size, entry, bound):
    """The unsafe set y[entry] >= bound."""
    row = np.zeros((1, size))
    row[0, entry] = -1.0
    return n2v.HalfSpace(row, np.array([[-float(bound)]]))


def _run(path, x):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    declared = session.get_inputs()[0]
    kind = np.float64 if declared.type == "tensor(double)" else np.float32
    return session.run(None, {declared.name: np.asarray(x, dtype=kind).reshape(declared.shape)})[0].reshape(-1)


# name: input shape, output shape, nodes, number of outputs, output entry, a bound that is reached and one that is not
_NETWORKS = {
    "one-entry": ([1], [1], [_node("Relu", "X")], 1, 0, 0.9, 1.1),
    "vector": ([3], [3], [_node("Neg", "X", out="N"), _node("Relu", "N")], 3, 1, -0.5, 0.1),
    # A maximum over the first axis: over two samples in a stack it is another function.
    "matrix": ([2, 3], [3], [_node("ReduceMax", "X", axes=[0], keepdims=0)], 3, 2, 0.9, 1.1),
    # The first axis of 1 is a batch axis here, as before.
    "batch-of-one": ([1, 3], [1, 3], [_node("Relu", "X")], 3, 0, 0.9, 1.1),
}


@pytest.mark.parametrize("name", _NETWORKS)
@pytest.mark.parametrize("method", ["random", "pgd", "apgd", "square"])
def test_a_counterexample_is_found_and_confirmed_by_onnxruntime(tmp_path, name, method):
    """Catches a search that refuses the file, and a counterexample whose
    output is not the one of the file."""
    shape, out, nodes, size, entry, reached, _ = _NETWORKS[name]
    path = save_onnx(tmp_path, nodes, shape, out)
    count = int(np.prod(shape))
    spec = n2v.Spec.from_box(np.zeros(count), np.ones(count), _above(size, entry, reached))
    result = n2v.falsify(path, spec, FalsifyConfig(method=method))
    assert result.verdict == "SAT", str(result)
    x, y = result.counterexample.x, result.counterexample.y
    assert x.shape == (count,) and (x >= 0).all() and (x <= 1).all()
    np.testing.assert_array_equal(y, _run(path, x))
    assert y[entry] >= reached


@pytest.mark.parametrize("name", _NETWORKS)
def test_an_unreachable_set_is_not_found(tmp_path, name):
    """The search runs, and it does not report a point outside the set."""
    shape, out, nodes, size, entry, _, unreached = _NETWORKS[name]
    path = save_onnx(tmp_path, nodes, shape, out)
    count = int(np.prod(shape))
    spec = n2v.Spec.from_box(np.zeros(count), np.ones(count), _above(size, entry, unreached))
    result = n2v.falsify(path, spec)
    assert result.verdict == "UNKNOWN"
    assert result.stages[0].outcome == "UNKNOWN", str(result)       # searched, not refused


def test_samples_are_not_mixed(tmp_path):
    """y is the maximum over the first axis, and y[2] <= 0.2 holds for 4 % of
    the box. Over all samples in one stack the maximum is near 1, so a search
    that stacks them finds nothing."""
    path = save_onnx(tmp_path, [_node("ReduceMax", "X", axes=[0], keepdims=0)], [2, 3], [3])
    unsafe = n2v.HalfSpace(np.array([[0.0, 0.0, 1.0]]), np.array([[0.2]]))
    result = n2v.falsify(path, n2v.Spec.from_box(np.zeros(6), np.ones(6), unsafe), FalsifyConfig(method="random"))
    assert result.verdict == "SAT", str(result)
    assert _run(path, result.counterexample.x)[2] <= 0.2


def test_the_descent_follows_the_gradient_of_the_one_sample(tmp_path):
    """The unsafe corner holds 7e-5 of the box, so the random samples miss it."""
    path = save_onnx(tmp_path, [_node("ReduceSum", "X", keepdims=1)], [6], [1])
    spec = n2v.Spec.from_box(np.zeros(6), np.ones(6), _above(1, 0, 5.4))
    assert n2v.falsify(path, spec, FalsifyConfig(method="random")).verdict == "UNKNOWN"
    result = n2v.falsify(path, spec, FalsifyConfig(method="pgd"))
    assert result.verdict == "SAT", str(result)
    assert _run(path, result.counterexample.x)[0] >= 5.4


def test_a_nonlinear_property_is_searched(tmp_path):
    path = save_onnx(tmp_path, [_node("Relu", "X")], [2], [2])
    prop = tmp_path / "p.vnnlib"
    prop.write_text("""(vnnlib-version <2.0>)
(declare-network N (declare-input X float32 [2]) (declare-output Y float32 [2]))
(assert (>= X[0] 0.0)) (assert (<= X[0] 2.0))
(assert (>= X[1] 0.0)) (assert (<= X[1] 2.0))
(assert (>= (* Y[0] Y[1]) 3.0))
""")
    result = n2v.falsify(path, str(prop))
    assert result.verdict == "SAT", str(result)
    y = _run(path, result.counterexample.x)
    assert y[0] * y[1] >= 3.0
    np.testing.assert_array_equal(result.counterexample.y, y)


def test_a_float64_file_is_searched_in_float64(tmp_path):
    """No float32 number lies in the box, so a search in float32 has no
    sample there."""
    path = save_onnx(tmp_path, [_node("MatMul", "X", "W")], [1], [1], inits={"W": np.array([[-1.0]])},
                     in_type=TensorProto.DOUBLE, out_type=TensorProto.DOUBLE)
    lo, hi = np.array([1 + 1e-12]), np.array([1 + 2e-12])
    result = n2v.falsify(path, n2v.Spec.from_box(lo, hi, _above(1, 0, -2.0)))
    assert result.verdict == "SAT", str(result)
    assert lo[0] <= result.counterexample.x[0] <= hi[0]


def test_the_handle_of_the_caller_is_left_as_it_is(tmp_path):
    """The proof reads the graph of the loaded module, which the search must
    not replace."""
    net = n2v.NeuralNetwork.from_onnx(save_onnx(tmp_path, [_node("Relu", "X")], [2], [2]))
    model = net.model
    spec = n2v.Spec.from_box(np.zeros(2), np.ones(2), _above(2, 0, 1.5))
    result = n2v.verify(net, spec)
    assert result.verdict == "UNSAT" and [s.outcome for s in result.stages] == ["UNKNOWN", "UNSAT"]
    assert net.model is model and net.input_size is None


def test_an_open_axis_is_still_refused(tmp_path):
    path = save_onnx(tmp_path, [_node("Relu", "X")], [2, "n"], [2, "n"])
    result = n2v.falsify(path, n2v.Spec.from_box(np.zeros(6), np.ones(6), _above(6, 0, 0.5)))
    assert result.stages[0].outcome == "unsupported" and "open axis" in result.stages[0].note


def test_a_property_of_another_size_is_named(tmp_path):
    path = save_onnx(tmp_path, [_node("Relu", "X")], [3], [3])
    with pytest.raises(ValueError, match=r"has 4 inputs.*\(3,\)"):
        n2v.falsify(path, n2v.Spec.from_box(np.zeros(4), np.ones(4), _above(3, 0, 0.5)))


def test_several_outputs_are_refused_by_the_search(tmp_path):
    graph = helper.make_graph(
        [_node("Relu", "X"), _node("Neg", "X", out="Z")], "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, [2]) for o in "YZ"])
    path = str(tmp_path / "two.onnx")
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), path)
    result = n2v.falsify(path, n2v.Spec.from_box(np.zeros(2), np.ones(2), _above(4, 0, 0.5)))
    assert result.stages[0].outcome == "unsupported" and "one tensor" in result.stages[0].note


@pytest.mark.parametrize("shape", [[2], [1, 2]], ids=["no-batch-axis", "batch-axis"])
@pytest.mark.parametrize("bound,verdict", [(2.0, "SAT"), (9.0, "UNKNOWN")])
def test_an_integer_output_is_searched(tmp_path, shape, bound, verdict):
    """An integer output has no gradient. Catches a descent that stops with
    an error of torch on the product of an integer and a float tensor."""
    path = save_onnx(tmp_path, [_node("Cast", "X", to=TensorProto.INT64)], shape, shape,
                     out_type=TensorProto.INT64)
    result = n2v.falsify(path, n2v.Spec.from_box(np.zeros(2), np.full(2, 5.0), _above(2, 1, bound)))
    assert result.verdict == verdict, str(result)
    assert result.stages[0].outcome == verdict


_RNG = np.random.default_rng(11)
_IMAGE = [1, 2, 4, 4]


def _eighths(*shape):
    return (_RNG.integers(-8, 9, size=shape) / 8).astype(np.float32)


# name: input shape, output shape, node, weights
_WEIGHTED = {
    "conv": (_IMAGE, [1, 3, 2, 2], _node("Conv", "X", "W", "B"), {"W": _eighths(3, 2, 3, 3), "B": _eighths(3)}),
    "conv-transpose": (_IMAGE, [1, 3, 5, 5], _node("ConvTranspose", "X", "W"), {"W": _eighths(2, 3, 2, 2)}),
    "gemm": ([1, 4], [1, 3], _node("Gemm", "X", "W", "B", transB=1), {"W": _eighths(3, 4), "B": _eighths(3)}),
    "batch-norm": (_IMAGE, _IMAGE, _node("BatchNormalization", "X", "S", "B", "M", "V"), {
        "S": _eighths(2), "B": _eighths(2), "M": _eighths(2), "V": np.array([0.5, 2.0], np.float32)}),
}


def _weighted(tmp_path, name):
    shape, out, node, weights = _WEIGHTED[name]
    constants = [helper.make_node("Constant", [], [k], value=numpy_helper.from_array(v)) for k, v in weights.items()]
    return shape, out, save_onnx(tmp_path, constants + [node], shape, out)


@pytest.mark.parametrize("name", _WEIGHTED)
def test_weights_from_constant_nodes_are_loaded(tmp_path, name):
    """Catches a converter that looks for the weights among the initializers
    only."""
    shape, _, path = _weighted(tmp_path, name)
    model = load_onnx(path)
    for x in samples(np.full(shape, -1.0), np.full(shape, 1.0), 5):
        got = model(torch.from_numpy(x.astype(np.float32))).detach().numpy().reshape(-1)
        np.testing.assert_allclose(got, _run(path, x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", _WEIGHTED)
def test_weights_from_constant_nodes_are_reached(tmp_path, name):
    """The outputs of onnxruntime are in the set."""
    shape, out, path = _weighted(tmp_path, name)
    image = len(shape) == 4
    lo = _RNG.integers(-8, 8, size=shape[1:]) / 8.0
    hi = lo + 0.25
    box = image_set("ImageStar", lo, hi) if image else flat_set("Star", lo, hi)
    sets = reach_model(load_onnx(path), box, "approx", name, input_shape=tuple(shape[1:]))
    assert_covered(sets, replay_onnx(path, samples(lo, hi, 32), shape), name, out_chw=tuple(out[1:]) if image else None)


def test_a_constant_that_is_read_twice_keeps_its_other_reader(tmp_path):
    """The constant is the weight of a Gemm and an operand of an Add."""
    weight = _eighths(3, 3)
    nodes = [helper.make_node("Constant", [], ["W"], value=numpy_helper.from_array(weight)),
             _node("Gemm", "X", "W", out="G"), _node("Add", "G", "W")]
    path = save_onnx(tmp_path, nodes, [3, 3], [3, 3])
    x = _eighths(3, 3)
    np.testing.assert_allclose(load_onnx(path)(torch.from_numpy(x)).detach().numpy(), x @ weight + weight, atol=1e-6)
