"""Networks with several input tensors: the runner searches a counterexample
by gradients, also through the 8-bit rounding of a quantized network, and
the original file decides. It never answers unsat."""

import math
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'vnncomp'))
import vnncomp_runner as R  # noqa: E402
from n2v.sets.halfspace import HalfSpace  # noqa: E402
from n2v.utils.dequantized import without_rounding  # noqa: E402

SIZE = 40


def _weights():
    rng = np.random.default_rng(0)
    return np.sign(rng.standard_normal((2, SIZE))).astype(np.float32)


def _network(tmp_path, quantized=False, integer_reader=False):
    """y = mean of w1 x1 + w2 x2 - 0.5 for x1 (1, SIZE) and x2 (1, SIZE). The
    quantized network rounds y to 8 bits, and gives 0 for each y below 0."""
    first, second = _weights()
    inits = {"shift": np.array([0.5], np.float32)}
    nodes = []
    for i, w in enumerate((first, second), start=1):
        if quantized:
            inits.update({f"W{i}": (w[:, None] * 100 + 120).astype(np.uint8),
                          f"s{i}": np.array(1 / 100 / SIZE, np.float32),
                          f"z{i}": np.array(120, np.uint8)})
            nodes.append(helper.make_node("DequantizeLinear", [f"W{i}", f"s{i}", f"z{i}"], [f"w{i}"]))
        else:
            inits[f"w{i}"] = w[:, None] / SIZE
        nodes.append(helper.make_node("MatMul", [f"X{i}", f"w{i}"], [f"a{i}"]))
    nodes += [helper.make_node("Add", ["a1", "a2"], ["b"]), helper.make_node("Sub", ["b", "shift"], ["c"])]
    if quantized:               # below 0 the 8 bits give 0, so the output is flat there
        inits.update(s=np.array(0.1, np.float32), z=np.array(0, np.uint8))
        nodes += [helper.make_node("QuantizeLinear", ["c", "s", "z"], ["q"]),
                  helper.make_node("DequantizeLinear", ["q", "s", "z"], ["Y"])]
        if integer_reader:
            nodes[-1] = helper.make_node("Cast", ["q"], ["Y"], to=TensorProto.FLOAT)
    else:
        nodes.append(helper.make_node("Identity", ["c"], ["Y"]))
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info(f"X{i}", TensorProto.FLOAT, [1, SIZE]) for i in (1, 2)],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1])],
        [numpy_helper.from_array(np.asarray(value), name) for name, value in inits.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = str(tmp_path / "net.onnx")
    onnx.save(model, path)
    return path


def _spec(tmp_path, unsafe, order=(1, 2)):
    lines = ["(vnnlib-version <2.0>)", "(declare-network f"]
    lines += [f"(declare-input X{i} real [1, {SIZE}])" for i in order] + ["(declare-output Y real [1, 1])", ")"]
    lines += [f"(assert (and (>= X{i}[0,{k}] -0.7) (<= X{i}[0,{k}] 0.7)))" for i in order for k in range(SIZE)]
    path = tmp_path / "p.vnnlib"
    path.write_text("\n".join([*lines, unsafe]) + "\n")
    return str(path)


def _values(text):
    blocks = {}
    for line in filter(None, text.split("\n")):
        if line[0] in "XY":
            values = blocks[line.split()[0]] = []
        else:
            values.append(float(line))
    return {name: np.array(values, np.float32) for name, values in blocks.items()}


@pytest.mark.parametrize("quantized", [False, True])
def test_a_counterexample_is_found_and_holds_in_the_file(tmp_path, quantized):
    """The largest output, 0.9, is reached in one corner of 80 inputs. The
    rounded output is flat in the middle."""
    path = _network(tmp_path, quantized)
    out = R.verify_instance(path, _spec(tmp_path, "(assert (> Y[0,0] 0.75))"), "any")
    assert out["result"] == R.RESULT_SAT
    got = _values(out["counterexample"])
    assert list(got) == ["X1", "X2", "Y"] and max(np.abs(got["X1"]).max(), np.abs(got["X2"]).max()) <= np.float32(0.7)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    y = session.run(None, {name: got[name].reshape(1, SIZE) for name in ("X1", "X2")})[0].item()
    assert y > 0.75 and got["Y"][0] == np.float32(y)


@pytest.mark.parametrize("quantized,expected", [(True, "unknown"), (False, "sat")])
def test_a_quantized_network_is_replayed_with_and_without_optimization(tmp_path, monkeypatch, quantized, expected):
    """The unoptimized replay gives 0 everywhere, as on a processor with other 8-bit kernels."""
    original = R.make_onnx_forward

    def make(path, optimized=True):
        forward = original(path, optimized)
        if optimized:
            return forward

        def other(x):
            return 0 * forward(x)
        other.input_type, other.input_shapes = forward.input_type, forward.input_shapes
        return other
    monkeypatch.setattr(R, "make_onnx_forward", make)
    monkeypatch.setattr(R, "_SLOPE_STARTS", 2)
    out = R.verify_instance(_network(tmp_path, quantized), _spec(tmp_path, "(assert (> Y[0,0] 0.75))"), "any")
    assert out["result"] == expected


@pytest.mark.parametrize("unsafe", ["(assert (> Y[0,0] 0.95))", "(assert (< Y[0,0] -1.95))"])
def test_a_property_that_holds_stays_open(tmp_path, monkeypatch, unsafe):
    monkeypatch.setattr(R, "_SLOPE_STARTS", 2)
    out = R.verify_instance(_network(tmp_path), _spec(tmp_path, unsafe), "any")
    assert out["result"] == R.RESULT_UNKNOWN and out["counterexample"] is None


def test_inputs_in_another_order_are_refused(tmp_path):
    """The shapes are equal here, so the check of the shapes cannot see the
    order. Another size can be seen, and ends the search."""
    spec = _spec(tmp_path, "(assert (> Y[0,0] 0.75))")
    text = open(spec, encoding="utf-8")
    with text:
        changed = text.read().replace(f"X2 real [1, {SIZE}]", f"X2 real [{SIZE}, 1]")
    for k in range(SIZE):
        changed = changed.replace(f"X2[0,{k}]", f"X2[{k},0]")
    (tmp_path / "p.vnnlib").write_text(changed)
    assert R.verify_instance(_network(tmp_path), spec, "any")["result"] == R.RESULT_UNKNOWN


def test_the_network_without_rounding_is_close_to_the_file(tmp_path):
    path = _network(tmp_path, quantized=True)
    plain = ort.InferenceSession(without_rounding(path).SerializeToString(), providers=["CPUExecutionProvider"])
    file = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    first, second = _weights()
    for scale in (0.35, 0.5, 0.7):
        fed = {"X1": scale * first[None], "X2": scale * second[None]}
        one, two = (session.run(None, fed)[0].item() for session in (plain, file))
        assert abs(one - (2 * scale - 0.5)) < 1e-5 and abs(one - two) <= 0.0501


def test_a_reader_of_the_integers_is_refused(tmp_path):
    with pytest.raises(ValueError, match="reads rounded integers"):
        without_rounding(_network(tmp_path, quantized=True, integer_reader=True))


def _sign_network(tmp_path):
    """The classes of a network with one input and two signs. Class 0 wins
    next to the middle, class 1 when enough of 40 signs change."""
    first = _weights()[0]
    rng = np.random.default_rng(1)
    inits = {"W": (first[:, None] * (1 + rng.random((SIZE, 8)))).astype(np.float32), "b": np.full(8, -25, np.float32),
             "V": np.array([[-1, 1]] * 8, np.float32)}
    nodes = [helper.make_node("MatMul", ["X", "W"], ["a"]), helper.make_node("Add", ["a", "b"], ["c"]),
             helper.make_node("Sign", ["c"], ["d"]), helper.make_node("MatMul", ["d", "V"], ["e"]),
             helper.make_node("Softmax", ["e"], ["Y"])]
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, SIZE])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        [numpy_helper.from_array(value, name) for name, value in inits.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = str(tmp_path / "sign.onnx")
    onnx.save(model, path)
    return path


@pytest.mark.parametrize("radius,expected", [(0.7, "sat"), (0.2, "unknown")])
def test_a_counterexample_behind_signs_is_found(tmp_path, monkeypatch, radius, expected):
    """The sum of a column of W is at most 80, so inputs up to 0.2 give at most 16 < 25."""
    monkeypatch.setattr(R, "_SLOPE_STARTS", 2)
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (2, None))
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [], "n_rand": 1})
    lines = [f"(declare-const X_{i} Real)" for i in range(SIZE)] + [f"(declare-const Y_{i} Real)" for i in range(2)]
    lines += [f"(assert (>= X_{i} -{radius}))\n(assert (<= X_{i} {radius}))" for i in range(SIZE)]
    spec = tmp_path / "p.vnnlib"
    spec.write_text("\n".join([*lines, "(assert (<= Y_0 Y_1))"]) + "\n")
    path = _sign_network(tmp_path)
    out = R.verify_instance(path, str(spec), "any")
    assert out["result"] == expected
    assert out["stages"][0]["note"] == "with replaced slopes"
    if expected == "sat":
        numbers = [float(line.split()[1].rstrip(")")) for line in out["counterexample"].replace("(X", "\nX").split("\n")
                   if line.startswith("X_")]
        x = np.array(numbers, np.float32)
        y = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"X": x[None]})[0][0]
        assert len(x) == SIZE and np.abs(x).max() <= np.float32(radius) and y[0] <= y[1]


def _far_and_near_signs(tmp_path):
    """Class 1 wins when the inputs follow a fixed direction and flip 8 signs that are close to 0. 32 signs with
    large arguments never flip, and their weights point the other way."""
    first = _weights()[0]
    near, far = np.tile(first[:, None], (1, 8)), np.tile(-20 * first[:, None], (1, 32))
    inits = {"W": np.hstack([near, far]).astype(np.float32),
             "b": np.repeat(np.float32([-0.8 * SIZE, 1000 * SIZE]), [8, 32]),
             "V": np.array([[-1, 1]] * 40, np.float32), "c": np.array([32, -32], np.float32)}
    nodes = [helper.make_node("MatMul", ["X", "W"], ["a"]), helper.make_node("Add", ["a", "b"], ["s"]),
             helper.make_node("Sign", ["s"], ["d"]), helper.make_node("MatMul", ["d", "V"], ["e"]),
             helper.make_node("Add", ["e", "c"], ["Y"])]
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, SIZE])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        [numpy_helper.from_array(value, name) for name, value in inits.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = str(tmp_path / "far.onnx")
    onnx.save(model, path)
    return path


@pytest.mark.parametrize("batches", [True, False])
def test_signs_that_cannot_flip_do_not_lead_the_search(tmp_path, monkeypatch, batches):
    monkeypatch.setattr(R, "_card_for_the_search", lambda: "cpu" if batches else None)
    monkeypatch.setattr(R, "_SLOPE_STARTS", 0 if batches else 8)
    path = _far_and_near_signs(tmp_path)
    box = {"lb": -np.ones(SIZE), "ub": np.ones(SIZE),
           "prop": [{"Hg": HalfSpace(np.array([[1.0, -1.0]]), np.zeros((1, 1)))}]}
    x, y = R._search_with_slopes(path, {"pairs": [box]}, [box])
    run = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    y = run.run(None, {"X": np.float32(x).reshape(1, -1)})[0][0]
    assert np.abs(x).max() <= 1 and y[0] <= y[1]


@pytest.mark.parametrize("batches", [True, False])
def test_the_search_behind_signs_runs_in_batches(tmp_path, monkeypatch, batches):
    """With a graphics card many points move at once. When the network does not run on a batch, single points do."""
    calls = []

    def attack(model, regions, shape, seconds, confirm, *, reference, device, **kwargs):
        calls.append((shape, device))
        # The search sees the values before the Softmax, and the file decides.
        assert not any(isinstance(m, torch.nn.Softmax) for m in model.modules())
        assert reference(np.zeros(SIZE)).shape == (1, 2)
        if not batches:
            return None, 0
        return real(model, regions, shape, seconds, confirm, reference=reference, device=device, **kwargs)
    real = R.attack
    monkeypatch.setattr(R, "attack", attack)
    monkeypatch.setattr(R, "_card_for_the_search", lambda: "cpu")
    monkeypatch.setattr(R, "_SLOPE_STARTS", 0 if batches else 2)
    path = _sign_network(tmp_path)
    box = {"lb": -np.ones(SIZE), "ub": np.ones(SIZE),
           "prop": [{"Hg": HalfSpace(np.array([[1.0, -1.0]]), np.zeros((1, 1)))}]}
    x, y = R._search_with_slopes(path, {"pairs": [box]}, [box])
    assert calls == [((SIZE,), "cpu")] and np.abs(x).max() <= 1
    run = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    y = run.run(None, {"X": np.float32(x).reshape(1, -1)})[0][0]
    assert y[0] <= y[1]


def test_the_slope_of_a_sign_keeps_the_shape_of_its_numbers():
    for shape in [(), (3,), (5, 2), (2, 3, 4, 4)]:
        x = torch.linspace(-1, 2, math.prod(shape)).reshape(shape).requires_grad_(True)
        y = R._SignWithSlope()(x)
        slope, = torch.autograd.grad(y.sum(), x)
        assert torch.equal(y, torch.sign(x)) and slope.shape == x.shape and (slope > 0).all()
