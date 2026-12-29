"""n2v.verify with the method 'split' on properties with products of inputs and outputs, and with "!=".

The network of most tests is y = |x0| + |x1| - 1/2 on [-1, 1]^2, for which (y + 1/2)^2 >= x0^2 + x1^2 holds everywhere.
"""

import time

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v import _budget
from n2v._api import verify as api
from n2v.refine import decide
from n2v.utils.load_vnnlib import load_vnnlib

_SQUARE = "(* (+ Y[0,0] 0.5) (+ Y[0,0] 0.5))"
_CIRCLE = "(+ (* X[0,0] X[0,0]) (* X[0,1] X[0,1]))"
HOLDS = f"(assert (<= {_SQUARE} (- {_CIRCLE} 0.05)))"
VIOLATED = f"(assert (>= {_SQUARE} (+ {_CIRCLE} 1.95)))"            # only near the corners


def _net(dtype=torch.float64):
    net = nn.Sequential(nn.Linear(2, 4, bias=False), nn.ReLU(), nn.Linear(4, 1)).to(dtype).eval()
    with torch.no_grad():
        net[0].weight[:] = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        net[2].weight[:], net[2].bias[:] = 1.0, -0.5
    return net


@pytest.fixture
def write(tmp_path):
    def to(*assertions, ends=("-1.0", "1.0")):
        box = [f"(assert (and (>= X[0,{i}] {ends[0]}) (<= X[0,{i}] {ends[1]})))" for i in range(2)]
        path = tmp_path / "p.vnnlib"
        path.write_text("\n".join(["(vnnlib-version <2.0>)", "(declare-network N", "  (declare-input X real [1, 2])",
                                   "  (declare-output Y real [1, 1])", ")", *box, *assertions]) + "\n")
        return str(path)
    return to


def _split(net, spec, **options):
    return n2v.verify(net, spec, methods="split", **options)


def test_it_proves_what_the_reach_sets_do_not(write):
    spec = write(HOLDS)
    assert n2v.verify(_net(), spec, methods="approx").verdict == "UNKNOWN"
    result = _split(_net(), spec)
    assert result.verdict == "UNSAT" and "free of unsafe points" in result.stages[0].note


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_a_counterexample_is_an_input_at_which_the_formula_holds(write, dtype):
    result = _split(_net(dtype), write(VIOLATED))
    x, y = result.counterexample.x, result.counterexample.y
    assert result.verdict == "SAT" and np.abs(x).max() <= 1.0
    assert np.allclose(y, np.abs(x).sum() - 0.5) and (y[0] + 0.5) ** 2 >= x @ x + 1.95


def test_every_assertion_and_every_choice_counts(write):
    assert _split(_net(), write(VIOLATED, "(assert (<= X[0,0] 0.0))")).verdict == "SAT"
    assert _split(_net(), write(VIOLATED, "(assert (<= (* X[0,0] X[0,0]) 0.5))")).verdict == "UNSAT"
    for other in ("(>= X[0,0] 2.0)", "(>= (* Y[0,0] Y[0,0]) 9.0)", "(<= (* X[0,1] X[0,1]) -1.0)", HOLDS[8:-1]):
        assert _split(_net(), write(f"(assert (or {other} {VIOLATED[8:-1]}))")).verdict == "SAT", other


def test_a_comparison_that_nothing_refutes_is_no_proof(write):
    """Without its "!=" the assertion always holds."""
    result = _split(_net(), write("(assert (!= (* Y[0,0] Y[0,0]) X[0,0]))"))
    assert result.verdict == "UNKNOWN" and "no comparison" in result.stages[0].note


def test_comparisons_that_contradict_each_other(write):
    result = _split(_net(), write("(assert (>= Y[0,0] 1.0))", "(assert (< Y[0,0] 1.0))", "(assert (!= Y[0,0] X[0,0]))"))
    assert result.verdict == "UNSAT" and "contradict" in result.stages[0].note


def test_a_property_that_is_only_just_true_stays_open(write, monkeypatch):
    """At x = 0 the sides differ by 1e-9. The bounds also hold for a run in 32 bits, whose rounding is larger. The
    search ends by its own time, not by a limit of the call."""
    monkeypatch.setattr(api, "_SPLIT_SECONDS", 0.5)
    result = _split(_net(), write(f"(assert (<= {_SQUARE} (- {_CIRCLE} 0.000000001)))"))
    assert result.verdict == "UNKNOWN" and result.counterexample is None
    assert result.stages[0].outcome == "UNKNOWN" and "in 0.5 s" in result.stages[0].note


def test_too_many_choices_are_unsupported(write, monkeypatch):
    monkeypatch.setattr(decide, "GRAPH_CHOICES", 1)
    result = _split(_net(), write(f"(assert (or (>= X[0,0] 0.5) {VIOLATED[8:-1]}))"))
    assert result.verdict == "UNKNOWN" and result.stages[0].outcome == "unsupported"
    assert "more than 1 sets" in result.stages[0].note


def test_time_that_is_over_is_a_timeout(write, monkeypatch):
    monkeypatch.setattr(decide, "split_formula", lambda *args, **more: time.sleep(0.12) or ("UNKNOWN", None, ""))
    result = _split(_net(), write(HOLDS), timeout=0.1)
    assert result.verdict == "UNKNOWN" and result.stages[-1].outcome == "timeout"


def test_a_candidate_that_the_model_does_not_confirm_decides_nothing(write, monkeypatch):
    monkeypatch.setattr(decide, "split_formula", lambda *args, **options: ("SAT", np.zeros(2), "a candidate"))
    result = _split(_net(), write(HOLDS))
    assert result.verdict == "UNKNOWN" and "not confirm" in result.stages[0].note


def test_another_network_in_the_place_of_the_graph_is_noticed(write, monkeypatch):
    monkeypatch.setattr(decide, "agrees", lambda *args: False)
    result = _split(_net(), write(HOLDS))
    assert result.verdict == "UNKNOWN" and "differ" in result.stages[0].note


def test_a_proof_reads_the_outward_numbers(write, monkeypatch):
    """The nearest float64 of 0.1 lies above it, and that of 0.3 below it."""
    path, seen = write("(assert (<= (* Y[0,0] X[0,0]) 0.3))", ends=("0.1", "0.3")), []
    monkeypatch.setattr(decide, "split_formula", lambda *args, **options: seen.append(args) or ("UNKNOWN", None, ""))
    _split(_net(torch.float32), path)
    outward = load_vnnlib(path)["outward"]
    (_, _, assertions, lb, ub, _), = seen
    assert assertions == outward["assertions"] != load_vnnlib(path)["assertions"]
    assert (lb <= outward["lb"]).all() and (ub >= outward["ub"]).all() and lb[0] < 0.1
    assert (ub >= float(np.float32(0.3))).all()                 # and holds the inputs that a run in 32 bits can get


def test_what_it_does_not_take_is_named_and_the_next_method_runs(write):
    net = nn.Sequential(_net()[0], nn.Softmax(-1), _net()[2])
    result = n2v.verify(net, write(HOLDS), methods=("split", "falsify"))
    assert (result.stages[0].method, result.stages[0].outcome) == ("split", "unsupported")
    assert "Softmax" in result.stages[0].note and len(result.stages) == 2


def test_the_time_of_the_search(write, monkeypatch):
    seen = []
    monkeypatch.setattr(decide, "split_formula", lambda *args, **more: seen.append(args[5]) or ("UNKNOWN", None, ""))
    _split(_net(), write(HOLDS), timeout=7.0)
    result = _split(_net(), write(HOLDS))
    assert 6.0 < seen[0] <= 7.0 and seen[1] == api._SPLIT_SECONDS
    assert "in 60 s, the time of this method without a time limit" in result.stages[0].note


@pytest.mark.parametrize("assertion, verdict", [(HOLDS, "UNSAT"), (VIOLATED, "SAT")])
def test_time_that_runs_out_proves_nothing(write, monkeypatch, assertion, verdict):
    class Clock:
        """Stands still for `readings` readings, then it is past every limit."""
        def __init__(self, readings):
            self.left, self.read = readings, 0

        def __call__(self):
            self.read += 1
            return 0.0 if self.read <= self.left else 1e9
    path = write(assertion)
    monkeypatch.setattr(_budget, "_clock", whole := Clock(1e9))
    assert _split(_net(), path, timeout=5.0).verdict == verdict and whole.read > 15
    for readings in np.unique(np.linspace(1, whole.read - 1, 60).astype(int)):
        monkeypatch.setattr(_budget, "_clock", Clock(readings))
        result = _split(_net(), path, timeout=5.0)
        assert result.verdict == "UNKNOWN" and result.stages[-1].outcome == "timeout", readings
