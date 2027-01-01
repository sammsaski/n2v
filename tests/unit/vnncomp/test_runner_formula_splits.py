"""The runner decides properties with products by splits over the graph."""
import os
import sys

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "vnncomp"))
import vnncomp_runner as R  # noqa: E402
from n2v.refine import decide  # noqa: E402


def save(path, layers):
    """x (1, 2) -> Gemm, ReLU, ..., Gemm -> y."""
    nodes, constants, last = [], [], "X"
    for i, (W, b) in enumerate(layers):
        constants += [numpy_helper.from_array(np.asarray(v, np.float32), f"{n}{i}") for n, v in (("W", W), ("b", b))]
        end = i == len(layers) - 1
        nodes.append(helper.make_node("Gemm", [last, f"W{i}", f"b{i}"], ["Y" if end else f"g{i}"], transB=1))
        if not end:
            nodes.append(helper.make_node("Relu", [f"g{i}"], [f"r{i}"]))
            last = f"r{i}"
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
                              [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1])], constants)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)
    return str(path)


def write(path, *assertions):
    box = [f"(assert (and (>= X[0,{i}] -1.0) (<= X[0,{i}] 1.0)))" for i in range(2)]
    path.write_text("\n".join(["(vnnlib-version <2.0>)", "(declare-network N", "  (declare-input X real [1, 2])",
                               "  (declare-output Y real [1, 1])", ")", *box, *assertions]) + "\n")
    return str(path)


@pytest.fixture
def curved(tmp_path):
    """y = |x0| + |x1| - 1 / 2, from four ReLUs."""
    signs = [[1, 0], [-1, 0], [0, 1], [0, -1]]
    return save(tmp_path / "n.onnx", [(signs, np.zeros(4)), (np.ones((1, 4)), [-0.5])])


def run(onnx_path, spec):
    return R.verify_instance(onnx_path, spec, "formula_demo", workers=1)


@pytest.fixture
def blind(monkeypatch):
    """No search for counterexamples, and no reach method."""
    from n2v.utils import verify_nonlinear
    monkeypatch.setattr(verify_nonlinear, "falsify_nonlinear", lambda *a, **k: None)
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [], "n_rand": 1})
    monkeypatch.setattr(R, "_FORMULA_SECONDS", 1.0)


def test_a_property_that_needs_splits_is_proved(curved, tmp_path):
    """(y + 1/2)^2 >= x0^2 + x1^2 holds everywhere. The reach sets alone do not show it."""
    spec = write(tmp_path / "p.vnnlib", "(assert (<= (* (+ Y[0,0] 0.5) (+ Y[0,0] 0.5)) "
                 "(- (+ (* X[0,0] X[0,0]) (* X[0,1] X[0,1])) 0.05)))")
    res = run(curved, spec)
    assert res["result"] == R.RESULT_UNSAT
    assert [(s["method"], s["outcome"]) for s in res["stages"]] == [("falsify", "UNKNOWN"), ("formula splits", "UNSAT")]


def test_a_counterexample_that_sampling_misses_is_found(curved, tmp_path, blind):
    spec = write(tmp_path / "p.vnnlib", "(assert (>= (* Y[0,0] X[0,0] X[0,1]) 1.499))")      # at (1, 1) and (-1, -1)
    res = run(curved, spec)
    assert res["result"] == R.RESULT_SAT and res["counterexample"]
    assert [(s["method"], s["outcome"]) for s in res["stages"]] == [("falsify", "UNKNOWN"), ("formula splits", "SAT")]


def test_a_point_on_a_strict_border_is_no_answer(curved, tmp_path):
    """The closure has the point (0, 0), and x0 > 0 excludes it."""
    spec = write(tmp_path / "p.vnnlib", "(assert (> X[0,0] 0.0))", "(assert (<= (* 100.0 X[0,0]) (- (* X[0,1] X[0,1]))))")
    res = run(curved, spec)
    assert res["result"] == R.RESULT_UNKNOWN
    assert res["stages"][1]["method"] == "formula splits" and "replay" in res["stages"][1]["note"]


def test_a_contradiction_needs_no_network(curved, tmp_path):
    spec = write(tmp_path / "p.vnnlib", "(assert (and (< Y[0,0] 1.0) (>= Y[0,0] 1.0) (>= (* Y[0,0] Y[0,0]) 0.0)))")
    res = run(curved, spec)
    assert res["result"] == R.RESULT_UNSAT
    assert res["stages"][-1]["method"] == "formula splits"


def test_an_input_fixed_at_a_decimal_is_no_contradiction(tmp_path, blind, monkeypatch):
    """The box of a proof holds x0 at the float32 number next to 0.1, which is above 0.1. y is 1 at x1 = 0.3217, on a
    tent that is 0.0002 wide."""
    monkeypatch.setattr(R, "_FORMULA_SECONDS", 10.0)
    k, peak, half = 1e4, 0.3217, 1e-4
    tent = save(tmp_path / "n.onnx", [([[0, k]] * 3, [-(peak - half) * k, -peak * k, -(peak + half) * k]),
                                      ([[1, -2, 1]], [0.0])])
    spec = write(tmp_path / "p.vnnlib", "(assert (== X[0,0] 0.1))", "(assert (>= (* Y[0,0] Y[0,0]) 0.25))")
    res = run(tent, spec)
    assert res["result"] == R.RESULT_SAT and res["counterexample"]
    assert [(s["method"], s["outcome"]) for s in res["stages"]] == [("falsify", "UNKNOWN"), ("formula splits", "SAT")]


@pytest.fixture
def limited(tmp_path):
    """relu(v) - relu(v - 100.1) is at most 100.1. In 32 bits it is above that for many inputs."""
    rng = np.random.default_rng(0)
    model = save(tmp_path / "n.onnx", [(rng.normal(size=(8, 2)) * 1000, np.zeros(8)),
                                       (np.tile(rng.random(8) + 0.1, (2, 1)), [0.0, -100.1]), ([[1.0, -1.0]], [0.0])])
    limit = float(np.float32(100.1))
    return model, write(tmp_path / "p.vnnlib", f"(assert (> (* Y[0,0] Y[0,0]) (* {limit!r} Y[0,0])))")


def test_what_a_run_in_32_bits_violates_is_violated(limited):
    assert run(*limited)["result"] == R.RESULT_SAT


def test_what_a_run_in_32_bits_violates_is_not_proved(limited, blind):
    res = run(*limited)
    assert res["result"] == R.RESULT_UNKNOWN
    assert [(s["method"], s["outcome"]) for s in res["stages"]] == [("falsify", "UNKNOWN"), ("formula splits", "UNKNOWN")]


def test_a_property_that_nothing_refutes_is_not_proved(curved, tmp_path, blind):
    """Without its "!=", the property holds everywhere, and that is no proof."""
    spec = write(tmp_path / "p.vnnlib", "(assert (!= (* Y[0,0] Y[0,0]) X[0,0]))")
    res = run(curved, spec)
    assert res["result"] == R.RESULT_UNKNOWN
    assert res["stages"][1]["outcome"] == "UNKNOWN" and "no comparison" in res["stages"][1]["note"]


def test_another_network_in_the_place_of_the_graph_is_noticed(curved, tmp_path, monkeypatch):
    spec = write(tmp_path / "p.vnnlib", "(assert (<= (* (+ Y[0,0] 0.5) (+ Y[0,0] 0.5)) "
                 "(- (+ (* X[0,0] X[0,0]) (* X[0,1] X[0,1])) 0.05)))")
    monkeypatch.setattr(decide, "agrees", lambda *a, **k: False)
    res = run(curved, spec)
    assert res["result"] == R.RESULT_UNKNOWN
    assert "differ" in res["stages"][1]["note"]
