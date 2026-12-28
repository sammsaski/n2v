"""The stage of the 2026 runner that proves a property over the signs of all ReLUs.

The network is the closed loop x -> (x^2, z^2 - x^2, z) with the next state z = x / 2 + (r(x) - r(-x)) / 4, which is
3 x / 4. So for x^2 <= 1 the second output is at most 0, and the last one at most 3 / 4."""

import os
import sys

import numpy as np
import pytest
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'vnncomp'))
import vnncomp_runner as R  # noqa: E402
from tests.cell_support import save_onnx  # noqa: E402


@pytest.fixture
def net(tmp_path):
    return save_onnx(tmp_path, [
        helper.make_node("MatMul", ["X", "W"], ["a"]), helper.make_node("Relu", ["a"], ["b"]),
        helper.make_node("MatMul", ["b", "V"], ["c"]), helper.make_node("Mul", ["X", "half"], ["h"]),
        helper.make_node("Add", ["h", "c"], ["z"]), helper.make_node("Mul", ["X", "X"], ["before"]),
        helper.make_node("Mul", ["z", "z"], ["after"]), helper.make_node("Sub", ["after", "before"], ["change"]),
        helper.make_node("Concat", ["before", "change", "z"], ["Y"], axis=1)], (1, 1), (1, 3),
        inits={"W": np.array([[1, -1]], np.float32), "V": np.array([[0.25], [-0.25]], np.float32),
               "half": np.array([0.5], np.float32)})


@pytest.fixture(autouse=True)
def only(monkeypatch):
    """No search, no reach method, and no answer from the splits over the graph."""
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [], "n_rand": 1})
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (2, None))
    monkeypatch.setattr(R, "_card_for_the_search", lambda: None)
    monkeypatch.setattr(R, "_split_graph", lambda *a, **k: ([], {}, 5))


def _spec(tmp_path, change, last, guard="(<= Y_0 1.0)"):
    path = tmp_path / "p.vnnlib"
    names = "\n".join(f"(declare-const {n} Real)" for n in ("X_0", "Y_0", "Y_1", "Y_2"))
    path.write_text(f"{names}\n(assert (>= X_0 -2.0))\n(assert (<= X_0 2.0))\n(assert {guard})\n"
                    f"(assert (or (>= Y_1 {change}) (>= Y_2 {last})))\n")
    return str(path)


def test_a_property_in_an_ellipsoid_is_proved(net, tmp_path):
    answer = R.verify_instance(net, _spec(tmp_path, 0.01, 0.76), "any")
    assert answer["result"] == "unsat"
    assert [(s["method"], s["outcome"]) for s in answer["stages"]] == [
        ("graph splits", "UNKNOWN"), ("signs of the ReLUs", "UNSAT")]


@pytest.mark.parametrize("change,last", [(-0.01, 0.76), (0.01, 0.74)])
def test_a_false_one_is_not(net, tmp_path, change, last):
    answer = R.verify_instance(net, _spec(tmp_path, change, last), "any")
    assert answer["result"] == "unknown"
    assert ("signs of the ReLUs", "UNKNOWN") in [(s["method"], s["outcome"]) for s in answer["stages"]]


def test_a_property_without_an_ellipsoid_goes_on(net, tmp_path):
    answer = R.verify_instance(net, _spec(tmp_path, 3.0, 2.0, "(>= Y_0 0.5)"), "any")
    assert "signs of the ReLUs" not in [s["method"] for s in answer["stages"]]


def test_an_error_of_the_stage_is_no_answer(net, tmp_path, monkeypatch):
    def broken(*a):
        raise RuntimeError("broken")
    monkeypatch.setattr(R, "prove_by_signs", broken)
    answer = R.verify_instance(net, _spec(tmp_path, 0.01, 0.76), "any")
    assert answer["result"] == "unknown"
    assert ("signs of the ReLUs", "error") in [(s["method"], s["outcome"]) for s in answer["stages"]]


def test_a_region_with_too_many_choices_stays_open(net, tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_GRAPH_CHOICES", 1)
    monkeypatch.setattr(R, "prove_by_signs", lambda *a: pytest.fail("more choices than the limit"))
    answer = R.verify_instance(net, _spec(tmp_path, 0.01, 0.76), "any")
    assert answer["result"] == "unknown"
    assert "signs of the ReLUs" not in [s["method"] for s in answer["stages"]]
