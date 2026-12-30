"""Properties over several inputs, several outputs, hidden nodes, and
relations between them.

A VNN-LIB 2.0 text may declare several tensors of one network, name the value
of a node inside it (declare-hidden), and compare several inputs, or an input
with an output. The reader puts all of it into rows over one output vector:
the declared outputs, then the hidden nodes, then the inputs where a row reads
them. load_onnx gives the network that output, and one input vector
(`n2v/utils/onnx_tensors.py`). The oracle is onnxruntime on the file as it was
saved, with the hidden nodes added to its outputs.
"""

from fractions import Fraction

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper

import n2v
from n2v.utils.load_vnnlib import load_vnnlib
from n2v.utils.model_loader import load_onnx
from n2v.utils.vnnlib2 import read_property

FLOAT = TensorProto.FLOAT


def _save(tmp_path, nodes, inputs, outputs, inits=None, types=None, name="net"):
    info = [[helper.make_tensor_value_info(n, (types or {}).get(n, FLOAT), list(s)) for n, s in part.items()]
            for part in (inputs, outputs)]
    graph = helper.make_graph(nodes, name, *info, [numpy_helper.from_array(np.asarray(a), k)
                                                   for k, a in (inits or {}).items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=10)
    onnx.checker.check_model(model)
    path = tmp_path / f"{name}.onnx"
    onnx.save(model, str(path))
    return str(path)


def _oracle(path, hidden=()):
    """x (one flat vector) to the outputs and the hidden nodes, one after another."""
    model = onnx.load(path)
    shapes = [[d.dim_value for d in v.type.tensor_type.shape.dim] for v in model.graph.input]
    names = [v.name for v in model.graph.input]
    model.graph.output.extend(helper.make_tensor_value_info(h, FLOAT, None) for h in hidden)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    ends = np.cumsum([int(np.prod(s)) for s in shapes])

    def run(x):
        parts = np.split(np.asarray(x, dtype=np.float32), ends[:-1])
        feeds = {n: p.reshape(s) for n, p, s in zip(names, parts, shapes)}
        return np.concatenate([np.asarray(y, dtype=np.float64).ravel() for y in session.run(None, feeds)])
    return run


def _text(tmp_path, declarations, asserts, name="p"):
    lines = ["(vnnlib-version <2.0>)", "(declare-network N", *declarations, ")", *(f"(assert {a})" for a in asserts)]
    path = tmp_path / f"{name}.vnnlib"
    path.write_text("\n".join(lines))
    return str(path)


def _box(names, low, high):
    return [f"(and (>= {n} {lo!r}) (<= {n} {hi!r}))" for n, lo, hi in zip(names, low, high)]


# Two inputs of different shapes, two outputs, two values inside.
_RNG = np.random.default_rng(5)
_W = {k: _RNG.normal(size=s).astype(np.float32)
      for k, s in {"A": (3, 4), "B": (4, 4), "C": (4, 2), "D": (4, 3)}.items()}
_INPUTS, _OUTPUTS = {"u": (1, 3), "v": (2, 2)}, {"p": (1, 2), "q": (3, 1)}
_DECLARED = ["(declare-input U float32 [1,3])", "(declare-input V float32 [2,2])",
             '(declare-hidden S float32 [1,4] "sum")', '(declare-hidden R float32 [1,4] "act")',
             "(declare-output P float32 [1,2])", "(declare-output Q float32 [3,1])"]
_X = [f"U[0,{i}]" for i in range(3)] + [f"V[{i},{j}]" for i in range(2) for j in range(2)]
_Y = [f"P[0,{i}]" for i in range(2)] + [f"Q[{i},0]" for i in range(3)] \
    + [f"S[0,{i}]" for i in range(4)] + [f"R[0,{i}]" for i in range(4)]


def _net(tmp_path):
    nodes = [helper.make_node("MatMul", ["u", "A"], ["a"]), helper.make_node("Reshape", ["v", "row"], ["w"]),
             helper.make_node("MatMul", ["w", "B"], ["b"]), helper.make_node("Add", ["a", "b"], ["sum"]),
             helper.make_node("Relu", ["sum"], ["act"]), helper.make_node("MatMul", ["act", "C"], ["p"]),
             helper.make_node("MatMul", ["act", "D"], ["d"]), helper.make_node("Reshape", ["d", "col"], ["q"])]
    shapes = {"row": np.array([1, 4]), "col": np.array([3, 1])}
    return _save(tmp_path, nodes, _INPUTS, _OUTPUTS, {**_W, **shapes})


def test_the_joined_network_is_the_function_of_the_file(tmp_path):
    path = _net(tmp_path)
    # A relation between an input and an output puts the inputs last.
    prop = load_vnnlib(_text(tmp_path, _DECLARED, _box(_X, [-1.0] * 7, [1.0] * 7) + ["(<= P[0,0] V[0,1])"]))
    model, run = load_onnx(path, tensors=prop["tensors"]), _oracle(path, ("sum", "act"))
    assert model.meta["onnx_input_shape"] == (1, 7)
    for x in np.random.default_rng(1).normal(size=(20, 7)).astype(np.float32):
        y = model(torch.from_numpy(x[None])).detach().numpy()
        assert y.shape == (1, 20)
        assert np.allclose(y[0], np.concatenate([run(x), x]), atol=1e-5)


def test_the_rows_read_the_outputs_then_the_hidden_nodes_then_the_inputs(tmp_path):
    prop = load_vnnlib(_text(tmp_path, _DECLARED, _box(_X, [-1.0] * 7, [1.0] * 7) + [
        "(<= Q[2,0] 1.5)", "(>= R[0,1] 0.25)", "(<= (+ U[0,2] (* 2.0 V[1,0])) 3.0)", "(< P[0,1] V[0,0])"]))
    (group,) = prop["pairs"][0]["prop"]
    want = np.zeros((4, 13 + 7))
    want[0, 4], want[1, 10], want[2, [15, 18]], want[3, [1, 16]] = 1, -1, (1, 2), (1, -1)
    assert np.array_equal(group["Hg"].G, want)
    assert group["Hg"].g.ravel().tolist() == [1.5, -0.25, 3.0, 0.0]
    assert group["Hg"].strict.tolist() == [False, False, False, True]


# name: the asserts besides the box, each with a threshold t, and the value that t bounds from below
_PROPERTIES = {
    "an output": ("(>= Q[1,0] {t!r})", lambda x, y: y[3]),
    "two outputs": ("(>= (+ P[0,0] (* -1.0 Q[2,0])) {t!r})", lambda x, y: y[0] - y[4]),
    "a hidden node": ("(>= S[0,2] {t!r})", lambda x, y: y[7]),
    "a hidden node and an output": ("(>= (- P[0,1] R[0,3]) {t!r})", lambda x, y: y[1] - y[12]),
    "an input and an output": ("(>= (- P[0,1] V[1,1]) {t!r})", lambda x, y: y[1] - x[6]),
    "an input and a hidden node": ("(>= (+ U[0,0] S[0,0]) {t!r})", lambda x, y: x[0] + y[5]),
    "several inputs": ("(>= (+ (* 0.5 U[0,1]) (* 0.75 V[0,0])) {t!r})", lambda x, y: 0.5 * x[1] + 0.75 * x[3]),
    "one of two": ("(or (>= S[0,2] {t!r}) (>= (+ U[0,1] V[0,0]) 9.0))", lambda x, y: y[7]),
}


@pytest.mark.parametrize("name", list(_PROPERTIES))
def test_a_verdict_agrees_with_the_file(tmp_path, name):
    """For thresholds below, near and above the largest sampled value of the
    box: a counterexample is one for onnxruntime, a proof has no sampled
    counterexample, and the ends are decided."""
    path, run = _net(tmp_path), _oracle(_net(tmp_path), ("sum", "act"))
    text, value = _PROPERTIES[name]
    low, high = np.full(7, -0.5), np.linspace(0.0, 0.5, 7)
    rng = np.random.default_rng(2)
    x = np.where(rng.uniform(size=(600, 7)) < 0.5, low, high)
    x[:200] = rng.uniform(low, high, size=(200, 7))
    seen = np.array([value(p, run(p)) for p in x])
    verdicts = []
    for t in (float(np.median(seen)), float(seen.max()) + 1e-3, float(seen.max()) + 20.0):
        spec = _text(tmp_path, _DECLARED, _box(_X, low.tolist(), high.tolist()) + [text.format(t=t)])
        result = n2v.verify(path, spec, methods=("falsify", "approx", "exact"))
        verdicts.append(result.verdict)
        if result.verdict == "SAT":
            point, y = result.counterexample.x, result.counterexample.y
            assert np.all(low <= point) and np.all(point <= high)
            assert value(point, run(point)) >= t - 1e-5
            assert y.shape == (5,) and np.allclose(y, run(point)[:5], atol=1e-5)
        elif result.verdict == "UNSAT":
            assert seen.max() < t
    assert verdicts[0] == "SAT" and verdicts[2] == "UNSAT"


def test_a_declared_shape_without_the_batch_axis_is_the_one_of_the_file(tmp_path):
    path = _save(tmp_path, [helper.make_node("Relu", ["x"], ["h"]), helper.make_node("Neg", ["h"], ["y"])],
                 {"x": (1, 2)}, {"y": (1, 2)})
    declared = ["(declare-input X float32 [2])", '(declare-hidden H float32 [2] "h")',
                "(declare-output Y float32 [2])"]
    box = _box(["X[0]", "X[1]"], [-1.0, 1.0], [1.0, 2.0])
    assert n2v.verify(path, _text(tmp_path, declared, box + ["(<= H[1] 0.5)"])).verdict == "UNSAT"
    result = n2v.verify(path, _text(tmp_path, declared, box + ["(>= H[1] 1.5)"]))
    assert result.verdict == "SAT" and result.counterexample.y.shape == (2,)


def test_an_axis_that_the_file_leaves_open_has_the_declared_length(tmp_path):
    path = _save(tmp_path, [helper.make_node("Relu", ["x"], ["h"]), helper.make_node("Neg", ["h"], ["y"])],
                 {"x": ("n", 2)}, {"y": ("n", 2)})
    names = [f"X[{i},{j}]" for i in range(3) for j in range(2)]
    declared = ["(declare-input X float32 [3,2])", '(declare-hidden H float32 [3,2] "h")',
                "(declare-output Y float32 [3,2])"]
    box = _box(names, [float(i) for i in range(6)], [i + 0.5 for i in range(6)])
    assert n2v.verify(path, _text(tmp_path, declared, box + ["(>= H[2,0] 4.75)"])).verdict == "UNSAT"
    assert n2v.verify(path, _text(tmp_path, declared, box + ["(>= H[2,0] 4.25)"])).verdict == "SAT"


def test_a_hidden_node_of_one_of_two_networks_is_refused(tmp_path):
    spec = tmp_path / "two.vnnlib"
    spec.write_text("""(vnnlib-version <2.0>)
(declare-network F (declare-input X float32 [1,1]) (declare-hidden H float32 [1,1] "h")
  (declare-output Y float32 [1,1]))
(declare-network G (declare-input Z float32 [1,1]) (declare-output W float32 [1,1]))
(assert (and (>= X[0,0] 0.0) (<= X[0,0] 1.0) (>= Z[0,0] 0.0) (<= Z[0,0] 1.0)))
(assert (<= H[0,0] W[0,0]))
""")
    with pytest.raises(ValueError, match="several networks"):
        load_vnnlib(str(spec))


def test_a_version_1_text_compares_inputs(tmp_path):
    """Its names have no shapes: those of the file are taken."""
    path = _save(tmp_path, [helper.make_node("Relu", ["x"], ["y"])], {"x": (1, 2)}, {"y": (1, 2)})
    lines = ["(declare-const X_0 Real)", "(declare-const X_1 Real)", "(declare-const Y_0 Real)",
             "(declare-const Y_1 Real)", *(f"(assert {a})" for a in _box(["X_0", "X_1"], [0.0] * 2, [1.0] * 2))]
    spec = tmp_path / "one.vnnlib"
    for row, verdict in (("(>= (+ X_0 X_1) 2.5)", "UNSAT"), ("(<= (+ X_0 0.5) Y_0)", "UNSAT"),
                         ("(>= (+ X_0 X_1) 1.0)", "SAT")):
        spec.write_text("\n".join([*lines, f"(assert {row})"]))
        result = n2v.verify(path, str(spec))
        assert result.verdict == verdict
    assert result.counterexample.y.shape == (2,)


def test_a_hidden_node_of_a_convolutional_network(tmp_path):
    kernel = np.ones((1, 1, 2, 2), np.float32)
    path = _save(tmp_path, [helper.make_node("Conv", ["x", "k"], ["c"]), helper.make_node("Relu", ["c"], ["r"]),
                            helper.make_node("MaxPool", ["r"], ["y"], kernel_shape=[2, 2])],
                 {"x": (1, 1, 3, 3)}, {"y": (1, 1, 1, 1)}, {"k": kernel})
    names = [f"X[0,0,{i},{j}]" for i in range(3) for j in range(3)]
    declared = ["(declare-input X float32 [1,1,3,3])", '(declare-hidden C float32 [1,1,2,2] "c")',
                "(declare-output Y float32 [1,1,1,1])"]
    box = _box(names, [0.0] * 9, [1.0] * 9)
    for bound, verdict in ((4.5, "UNSAT"), (3.5, "SAT")):
        spec = _text(tmp_path, declared, box + [f"(>= C[0,0,1,0] {bound})"])
        assert n2v.verify(path, spec).verdict == verdict


def test_a_nonlinear_property_reads_the_tensors_too(tmp_path):
    path = _net(tmp_path)
    box = _box(_X, [0.5] * 7, [1.0] * 7)
    spec = _text(tmp_path, _DECLARED, box + ["(<= (* V[0,1] U[0,0]) 0.2)", "(<= P[0,0] 1000.0)"])
    assert n2v.verify(path, spec).verdict == "UNSAT"
    spec = _text(tmp_path, _DECLARED, box + ["(>= (* V[0,1] U[0,0]) 0.2)", "(<= P[0,0] 1000.0)"])
    result = n2v.verify(path, spec)
    assert result.verdict == "SAT" and result.counterexample.y.shape == (5,)


def test_a_network_that_equals_another_needs_no_file_of_its_own(tmp_path):
    path = _save(tmp_path, [helper.make_node("Relu", ["x"], ["y"])], {"x": (1, 1)}, {"y": (1, 1)})
    lines = ["(vnnlib-version <2.0>)",
             "(declare-network F (declare-input X float32 [1,1]) (declare-output Y float32 [1,1]))",
             "(declare-network G ({} F) (declare-input Z float32 [1,1]) (declare-output W float32 [1,1]))",
             *(f"(assert {a})" for a in _box(["X[0,0]", "Z[0,0]"], [0.0, 2.0], [1.0, 3.0])),
             "(assert (<= W[0,0] Y[0,0]))"]
    spec = tmp_path / "two.vnnlib"
    spec.write_text("\n".join(lines).format("equal-to"))
    assert n2v.verify({"F": path}, str(spec)).verdict == "UNSAT"
    assert n2v.verify({"F": path, "G": path}, str(spec)).verdict == "UNSAT"
    spec.write_text("\n".join(lines).format("isomorphic-to"))
    with pytest.raises(ValueError, match="declares the networks"):
        n2v.verify({"F": path}, str(spec))


@pytest.mark.parametrize("change, message", [
    (lambda d: d[1:], "2 inputs"),
    (lambda d: d[:-1], "2 outputs"),
    (lambda d: [d[0], "(declare-input V float32 [4,1])", *d[2:]], "'v'"),
    (lambda d: [*d[:2], '(declare-hidden S float32 [1,4] "nowhere")', *d[4:]], "nowhere"),
    (lambda d: [*d[:2], '(declare-hidden S float32 [1,5] "sum")', *d[4:]], "'sum'"),
    (lambda d: [*d[:2], '(declare-hidden S float32 [1,3] "A")', *d[4:]], "'A'"),
])
def test_tensors_that_the_file_does_not_have_are_refused(tmp_path, change, message):
    declared = change(_DECLARED)
    names = [n for n in _X if any(f"declare-input {n[0]} " in d for d in declared)]
    if "(declare-input V float32 [4,1])" in declared:
        names = names[:3] + [f"V[{i},0]" for i in range(4)]
    spec = _text(tmp_path, declared, _box(names, [0.0] * len(names), [1.0] * len(names)) + ["(<= P[0,0] 0.0)"])
    with pytest.raises(ValueError, match=message):
        n2v.verify(_net(tmp_path), spec)


def test_a_torch_module_has_no_named_tensors(tmp_path):
    spec = _text(tmp_path, ["(declare-input X float32 [1,2])", '(declare-hidden H float32 [1,2] "h")',
                            "(declare-output Y float32 [1,2])"],
                 _box(["X[0,0]", "X[0,1]"], [0.0] * 2, [1.0] * 2) + ["(<= H[0,0] 0.0)"])
    with pytest.raises(ValueError, match="path of the ONNX file"):
        n2v.verify(nn.Linear(2, 2), spec)


def test_tensors_of_two_number_types_are_refused(tmp_path):
    path = _save(tmp_path, [helper.make_node("Relu", ["x"], ["y"]), helper.make_node("Cast", ["x"], ["z"], to=11)],
                 {"x": (1, 2)}, {"y": (1, 2), "z": (1, 2)}, types={"z": TensorProto.DOUBLE})
    spec = _text(tmp_path, ["(declare-input X float32 [1,2])", "(declare-output Y float32 [1,2])",
                            "(declare-output Z float64 [1,2])"],
                 _box(["X[0,0]", "X[0,1]"], [0.0] * 2, [1.0] * 2) + ["(<= Z[0,0] 0.0)"])
    with pytest.raises(NotImplementedError, match="number type"):
        n2v.verify(path, spec)


def test_a_property_of_one_input_and_one_output_declares_no_more(tmp_path):
    spec = _text(tmp_path, ["(declare-input X float32 [1,2])", "(declare-output Y float32 [1,2])"],
                 _box(["X[0,0]", "X[0,1]"], [0.0] * 2, [1.0] * 2) + ["(<= Y[0,0] 0.0)"])
    assert "tensors" not in load_vnnlib(spec)


def test_a_decimal_of_a_real_hidden_node_is_read_outward():
    """0.1 is no float64 number. A proof has to cover every hidden value up to the real 0.1."""
    text = """(vnnlib-version <2.0>)
    (declare-network N (declare-input X real [2]) (declare-hidden H real [2] "h") (declare-output Y real [1]))
    (assert (and (>= X[0] 0.1) (<= X[0] 0.3) (>= X[1] 0.0) (<= X[1] 1.0)))
    (assert (<= H[1] 0.1))
    (assert (>= H[0] 0.3))
    (assert (<= Y[0] 0.5))
    """
    wide = read_property(text)["pairs"][0]["outward"]
    rows = wide["prop"][0]["Hg"]
    for column, sign, decimal in ((2, 1, "0.1"), (1, -1, "0.3")):       # the hidden values follow the output
        at, = np.flatnonzero(rows.G[:, column])
        assert rows.G[at, column] == sign
        assert Fraction(float(rows.g[at, 0])) >= sign * Fraction(decimal)
    assert Fraction(float(wide["lb"][0])) <= Fraction("0.1")
    assert Fraction(float(wide["ub"][0])) >= Fraction("0.3")
