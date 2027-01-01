"""The stage of the 2026 runner that splits the input box of a chain of Linear
and ReLU layers.

The network of most tests is y = |x| = relu(x) + relu(-x) on [-1, 1], where
the first bounds decide nothing and splits decide everything.
"""

import os
import signal
import sys
import time

import numpy as np
import pytest
import torch
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'vnncomp'))
import vnncomp_runner as R  # noqa: E402
from n2v.refine import decide  # noqa: E402
from n2v.refine.chain import linear_relu_chain  # noqa: E402
from n2v.sets.halfspace import HalfSpace  # noqa: E402
from n2v.utils.model_loader import load_onnx  # noqa: E402
from tests.cell_support import replay_onnx, save_onnx  # noqa: E402


def _abs_net(tmp_path):
    return save_onnx(tmp_path, [helper.make_node("MatMul", ["X", "W"], ["a"]), helper.make_node("Relu", ["a"], ["b"]),
                                helper.make_node("MatMul", ["b", "V"], ["Y"])], (1, 1), (1, 1),
                     inits={"W": np.array([[1, -1]], np.float32), "V": np.ones((2, 1), np.float32)})


def _spec(tmp_path, unsafe, low=-1.0, high=1.0):
    path = tmp_path / "p.vnnlib"
    path.write_text(f"(declare-const X_0 Real)\n(declare-const Y_0 Real)\n(assert (>= X_0 {low}))\n"
                    f"(assert (<= X_0 {high}))\n{unsafe}\n")
    return str(path)


def _at_least(value):
    return HalfSpace(np.array([[-1.0]]), np.array([-value]))


def _at_most(value):
    return HalfSpace(np.array([[1.0]]), np.array([value]))


@pytest.fixture
def splits_only(monkeypatch):
    """No search and no reach method: only the splits can decide."""
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [], "n_rand": 1})
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (2, None))


def _only(monkeypatch, name):
    """Only this one of the searches by splits."""
    stages = R._split_stages
    monkeypatch.setattr(R, "_split_stages", lambda chain: [s for s in stages(chain) if s[0] == name])


@pytest.mark.parametrize("name", ["input splits", "phase splits"])
def test_unsat_is_proved_by_splits(tmp_path, splits_only, monkeypatch, name):
    _only(monkeypatch, name)
    out = R.verify_instance(_abs_net(tmp_path), _spec(tmp_path, "(assert (>= Y_0 1.01))"), "any")
    assert out["result"] == R.RESULT_UNSAT
    assert [(s["method"], s["outcome"]) for s in out["stages"]][1:] == [(name, "UNSAT")]


@pytest.mark.parametrize("name", ["input splits", "phase splits"])
def test_a_counterexample_is_replayed_and_written(tmp_path, splits_only, monkeypatch, name):
    _only(monkeypatch, name)
    net = _abs_net(tmp_path)
    out = R.verify_instance(net, _spec(tmp_path, "(assert (>= Y_0 0.75))"), "any")
    assert out["result"] == R.RESULT_SAT and "X_0" in out["counterexample"]
    x = float(out["counterexample"].split("X_0")[1].split(")")[0])
    assert -1.0 <= x <= 1.0 and replay_onnx(net, [np.array([x])], (1, 1))[0][0] >= 0.75


def test_a_counterexample_that_the_replay_refuses_is_not_written(tmp_path, splits_only, monkeypatch):
    monkeypatch.setattr(R, "_replayed_witness", lambda *a: None)
    out = R.verify_instance(_abs_net(tmp_path), _spec(tmp_path, "(assert (>= Y_0 0.75))"), "any")
    assert out["result"] == R.RESULT_UNKNOWN and out["counterexample"] is None


def test_another_network_goes_on_to_the_reach_methods(tmp_path, splits_only, monkeypatch):
    monkeypatch.setattr(R, "_graph_of", lambda *a: None)
    net = save_onnx(tmp_path, [helper.make_node("Sigmoid", ["X"], ["Y"])], (1, 1), (1, 1))
    out = R.verify_instance(net, _spec(tmp_path, "(assert (>= Y_0 2.0))"), "any")
    assert out["result"] == R.RESULT_UNKNOWN and "input splits" not in [s["method"] for s in out["stages"]]


def test_an_error_in_the_splits_is_no_verdict(tmp_path, splits_only, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("planted")
    net, spec = _abs_net(tmp_path), _spec(tmp_path, "(assert (>= Y_0 1.01))")
    monkeypatch.setattr(decide, "verify_refine_phases", broken)
    out = R.verify_instance(net, spec, "any")                                    # the other search still runs
    assert out["result"] == R.RESULT_UNSAT and out["stages"][-1]["method"] == "input splits"
    monkeypatch.setattr(decide, "verify_refine_input_crown", broken)
    assert R.verify_instance(net, spec, "any")["result"] == R.RESULT_UNKNOWN


def test_a_later_search_gets_only_the_open_regions(tmp_path, splits_only, monkeypatch):
    """One search proves the first region, the other one the second."""
    seen = []

    def search(proves):
        def run(chain, lb, ub, groups, seconds):
            seen.append((proves, float(lb[0]), seconds))
            return ("UNSAT" if lb[0] == proves else "UNKNOWN"), None
        return run
    monkeypatch.setattr(R, "_split_stages", lambda chain: [("a", search(-1.0), 0.5), ("b", search(0.0), 0.5)])
    monkeypatch.setattr(R, "_share_of_time", lambda share: 40.0)
    spec = _spec(tmp_path, "(assert (or (and (>= X_0 -1.0) (<= X_0 0.0) (>= Y_0 1.01)) "
                           "(and (>= X_0 0.0) (<= X_0 1.0) (>= Y_0 1.01))))")
    out = R.verify_instance(_abs_net(tmp_path), spec, "any")
    assert out["result"] == R.RESULT_UNSAT
    assert [s[:2] for s in seen] == [(-1.0, -1.0), (-1.0, 0.0), (0.0, 0.0)] and seen[-1][2] > 39.0


@pytest.mark.parametrize("groups, expected", [
    ([[_at_least(1.1)]], "UNSAT"),
    ([[_at_least(0.5)]], "SAT"),
    ([[_at_least(1.1), _at_least(1.2)]], "UNSAT"),            # one or the other, both out of reach
    ([[_at_least(1.1), _at_least(0.5)]], "SAT"),              # the second is reached
    ([[_at_least(0.5)], [_at_least(1.1)]], "UNSAT"),          # both at once, the second out of reach
])
def test_groups_are_met_together_and_half_spaces_one_by_one(tmp_path, groups, expected):
    chain = linear_relu_chain(load_onnx(_abs_net(tmp_path)), (1, 1))
    assert R._split_inputs(chain, [-1.0], [1.0], groups, 20.0)[0] == expected


def _count_calls(monkeypatch):
    calls, real = [], decide.verify_refine_input_crown

    def counted(box, chain, specs, **kwargs):
        calls.append(len(specs))
        return real(box, chain, specs, **kwargs)
    monkeypatch.setattr(decide, "verify_refine_input_crown", counted)
    return calls


def test_the_conditions_share_one_tree(tmp_path, monkeypatch):
    """A classifier with ten classes has nine conditions, and the bounds of a
    part serve all of them."""
    calls = _count_calls(monkeypatch)
    chain = linear_relu_chain(load_onnx(_abs_net(tmp_path)), (1, 1))
    assert R._split_inputs(chain, [-1.0], [1.0], [[_at_least(1.1 + k) for k in range(9)]], 20.0) == ("UNSAT", None)
    assert calls == [9]


@pytest.mark.parametrize("reached", range(5))
def test_no_condition_is_lost_between_batches(tmp_path, monkeypatch, reached):
    monkeypatch.setattr(decide, "CHOICES", 2)
    calls = _count_calls(monkeypatch)
    chain = linear_relu_chain(load_onnx(_abs_net(tmp_path)), (1, 1))
    group = [_at_least(1.1) for _ in range(5)]
    assert R._split_inputs(chain, [-1.0], [1.0], [group], 20.0)[0] == "UNSAT" and calls == [2, 2, 1]
    group[reached] = _at_least(0.5)
    assert R._split_inputs(chain, [-1.0], [1.0], [group], 20.0)[0] == "SAT"


def test_two_groups_that_are_reached_apart_are_proved(tmp_path):
    """|x| >= 0.8 and |x| <= 0.2: each group alone is reached, both together are not."""
    chain = linear_relu_chain(load_onnx(_abs_net(tmp_path)), (1, 1))
    for groups in ([[_at_least(0.8)], [_at_most(0.2)]], [[_at_least(0.8), _at_least(1.5)], [_at_most(0.2)]]):
        assert R._split_inputs(chain, [-1.0], [1.0], groups, 20.0) == ("UNSAT", None)


def test_a_candidate_lies_in_every_group(tmp_path):
    """0.4 <= |x| <= 0.6, or |x| >= 2 in place of the first bound."""
    chain = linear_relu_chain(load_onnx(_abs_net(tmp_path)), (1, 1))
    outcome, x = R._split_inputs(chain, [-1.0], [1.0], [[_at_least(2.0), _at_least(0.4)], [_at_most(0.6)]], 20.0)
    assert outcome == "SAT" and 0.4 <= abs(float(x[0])) <= 0.6


def test_a_candidate_meets_the_constraints_on_the_input(tmp_path):
    """|x| >= 0.5 with x <= 0 on [-1, 1]: a candidate is negative, on either side of a split."""
    chain = linear_relu_chain(load_onnx(_abs_net(tmp_path)), (1, 1))
    for sign in (1.0, -1.0):
        rows = (np.array([[sign]]), np.array([0.0]))
        outcome, x = R._split_inputs(chain, [-1.0], [1.0], [[_at_least(0.5)]], 20.0, rows=rows)
        assert outcome == "SAT" and sign * x[0] <= -0.5


def test_other_bounds_are_used(tmp_path):
    chain = linear_relu_chain(load_onnx(_abs_net(tmp_path)), (1, 1))

    def bounds(*args, **kwargs):
        raise MemoryError("the card is full")
    with pytest.raises(MemoryError, match="the card is full"):
        R._split_inputs(chain, [-1.0], [1.0], [[_at_least(1.1)]], 20.0, bounds=bounds)


def test_the_box_is_the_one_the_checker_accepts(tmp_path, splits_only):
    """The float32 value next to 0.1 is larger than 0.1, and the checker takes
    it as an input. The property is violated there and nowhere in [0, 0.1]."""
    end = float(np.float32(0.1))
    assert end > 0.1
    spec = _spec(tmp_path, f"(assert (>= Y_0 {(0.1 + end) / 2!r}))", low=0.0, high=0.1)
    assert R.verify_instance(_abs_net(tmp_path), spec, "any")["result"] != R.RESULT_UNSAT


def test_every_region_must_be_proved(tmp_path, splits_only):
    unsafe = ("(assert (or (and (>= X_0 -1.0) (<= X_0 0.0) (>= Y_0 1.01)) "
              "(and (>= X_0 0.0) (<= X_0 1.0) (>= Y_0 {}))))")
    net = _abs_net(tmp_path)
    assert R.verify_instance(net, _spec(tmp_path, unsafe.format(1.01)), "any")["result"] == R.RESULT_UNSAT
    assert R.verify_instance(net, _spec(tmp_path, unsafe.format(0.5)), "any")["result"] == R.RESULT_SAT


def test_a_region_that_takes_its_time_leaves_some_for_the_next(tmp_path, splits_only, monkeypatch):
    """The first region is undecided and the second holds a counterexample."""
    given = []

    def splits(chain, lb, ub, groups, seconds):
        given.append(seconds)
        return ("UNKNOWN", None) if len(given) == 1 else ("SAT", np.array([0.75]))
    monkeypatch.setattr(R, "_split_stages", lambda chain: [("input splits", splits, 0.5)])
    monkeypatch.setattr(R, "_share_of_time", lambda share: 40.0)
    spec = _spec(tmp_path, "(assert (or (and (>= X_0 -1.0) (<= X_0 0.0) (>= Y_0 1.01)) "
                           "(and (>= X_0 0.0) (<= X_0 1.0) (>= Y_0 0.5))))")
    assert R.verify_instance(_abs_net(tmp_path), spec, "any")["result"] == R.RESULT_SAT
    assert 19.0 < given[0] <= 20.0 and 39.0 < given[1] <= 40.0


def test_an_input_set_too_large_for_the_host_proves_nothing(tmp_path, splits_only, monkeypatch):
    monkeypatch.setattr(R, "_MAX_INPUT_BASIS_BYTES", 8)
    out = R.verify_instance(_abs_net(tmp_path), _spec(tmp_path, "(assert (>= Y_0 1.01))"), "any")
    assert out["result"] == R.RESULT_UNKNOWN


@pytest.mark.parametrize("n, widths, parts", [
    (5, (50, 50, 5), 1024),                       # as many as the engine takes by default
    (784, (250, 250, 10), 2**29 // (8 * 250 * 784)),
    (3072, (4096, 10), 4),
    (3072, (20000, 10), 1),
])
def test_wide_networks_are_split_in_smaller_waves(n, widths, parts):
    layers = []
    for rows in widths:
        layers += [torch.nn.Linear(n, rows, device="meta"), torch.nn.ReLU()]
        n = rows
    assert decide.wave_size(torch.nn.Sequential(*layers)) == parts
    assert decide.wave_size(torch.nn.Sequential(*layers), 10) == parts


def test_many_conditions_take_memory_too():
    net = torch.nn.Sequential(torch.nn.Linear(784, 250, device="meta"))
    assert decide.wave_size(net, 1000) == 2**29 // (8 * 1000 * 784)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="no alarm on this platform")
def test_the_splits_take_a_share_of_the_time_left():
    saved = signal.signal(signal.SIGALRM, lambda *a: None)
    try:
        signal.setitimer(signal.ITIMER_REAL, 100.0)
        assert 45.0 < R._share_of_time(0.5) <= 50.0 and 9.0 < R._share_of_time(0.1) <= 10.0
        signal.setitimer(signal.ITIMER_REAL, 0)
        assert R._share_of_time(0.5) == R._SPLIT_SECONDS_WITHOUT_ALARM
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, saved)


def test_one_hidden_layer_splits_phases_first():
    def stages(*sizes):
        layers = []
        for n, m in zip(sizes[:-1], sizes[1:]):
            layers += [torch.nn.Linear(n, m, device="meta"), torch.nn.ReLU()]
        return [(name, share) for name, _, share in R._split_stages(torch.nn.Sequential(*layers[:-1]))]
    assert stages(30, 128, 2) == [("phase splits", 0.8), ("input splits", 0.5)]
    assert stages(5, 50, 50, 5) == [("input splits", 0.5), ("phase splits", 0.25)]
    assert stages(784, 256, 256, 10) == [("input splits", 0.1), ("phase splits", 0.25)]


def test_phase_splits_leave_many_choices_to_others(tmp_path, monkeypatch):
    chain = linear_relu_chain(load_onnx(_abs_net(tmp_path)), (1, 1))
    groups = [[_at_least(1.1), _at_least(1.2)], [_at_least(1.3), _at_least(1.4)]]
    assert R._split_phases(chain, [-1.0], [1.0], groups, 20.0) == ("UNSAT", None)
    monkeypatch.setattr(decide, "CHOICES", 3)
    assert R._split_phases(chain, [-1.0], [1.0], groups, 20.0) == ("UNKNOWN", None)


def test_the_time_given_is_kept(tmp_path):
    """|x| <= -1e-9 is out of reach by less than the bounds of a part resolve
    in a short time; the search ends with the time and proves nothing false."""
    chain = linear_relu_chain(load_onnx(_abs_net(tmp_path)), (1, 1))
    began = time.monotonic()
    outcome, _ = R._split_inputs(chain, [-1.0], [1.0], [[_at_most(-1e-9)]], 0.0)
    assert outcome == "UNKNOWN" and time.monotonic() - began < 5.0
