"""The stage of the 2026 runner that searches for counterexamples from many starts at once, here on the processor.

The network is y = |x_0 - 1/2| + |x_1| on [-1, 1]^2: least at (1/2, 0) with 0."""

import os
import sys

import numpy as np
import pytest
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'vnncomp'))
import benchmark_configs  # noqa: E402
import vnncomp_runner as R  # noqa: E402
from tests.cell_support import replay_onnx, save_onnx  # noqa: E402

BOX = [(-1.0, 1.0)] * 2


@pytest.fixture
def net(tmp_path):
    nodes = [helper.make_node("Gemm", ["X", "W", "b"], ["a"]), helper.make_node("Relu", ["a"], ["r"]),
             helper.make_node("MatMul", ["r", "V"], ["Y"])]
    return save_onnx(tmp_path, nodes, (1, 2), (1, 1),
                     inits={"W": np.array([[1, -1, 0, 0], [0, 0, 1, -1]], np.float32),
                            "b": np.array([-0.5, 0.5, 0, 0], np.float32), "V": np.ones((4, 1), np.float32)})


@pytest.fixture
def alone(monkeypatch):
    """The batched search on the processor for a short time, and no other stage that could answer."""
    monkeypatch.setattr(R, "_card_for_the_search", lambda: "cpu")
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [], "n_rand": 1})
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (2, None))
    monkeypatch.setattr(R, "_split_stages", lambda chain: [])
    monkeypatch.setattr(R, "_split_graph", lambda *a: ([], [], 0))
    monkeypatch.setattr(R, "_share_of_time", lambda share: 0.5)


def _spec(tmp_path, *regions):
    """Each region is (box, threshold): unsafe is y <= threshold in the box."""
    path = tmp_path / "p.vnnlib"
    parts = "\n".join("(and " + " ".join(f"(>= X_{i} {lo}) (<= X_{i} {hi})" for i, (lo, hi) in enumerate(box))
                      + f" (<= Y_0 {t}))" for box, t in regions)
    path.write_text("(declare-const X_0 Real)\n(declare-const X_1 Real)\n(declare-const Y_0 Real)\n"
                    f"(assert (or\n{parts}\n))\n")
    return str(path)


def _point(answer):
    return np.array([[float(answer["counterexample"].split(f"X_{i}")[1].split(")")[0]) for i in (0, 1)]], np.float32)


def test_a_counterexample(net, tmp_path, alone):
    answer = R.verify_instance(net, _spec(tmp_path, (BOX, 0.01)), "any")
    assert answer["result"] == "sat"
    assert [s["method"] for s in answer["stages"]] == ["batched search"]
    x = _point(answer)
    assert np.abs(x).max() <= 1 and replay_onnx(net, x, (1, 2))[0].item() <= 0.01


def test_no_counterexample_is_never_an_answer(net, tmp_path, alone):
    answer = R.verify_instance(net, _spec(tmp_path, (BOX, -0.01)), "any")
    assert answer["result"] == "unknown"
    assert {s["outcome"] for s in answer["stages"] if s["method"] == "batched search"} == {"UNKNOWN"}
    assert answer["stages"][-1]["method"] == "batched search"       # it gets the time that is left


def test_the_region_of_the_counterexample(net, tmp_path, alone):
    left, right = [(-1.0, 0.0), (-1.0, 1.0)], [(0.0, 1.0), (-1.0, 1.0)]
    answer = R.verify_instance(net, _spec(tmp_path, (left, 0.4), (right, 0.1)), "any")
    assert answer["result"] == "sat" and "region 1" in answer["stages"][-1]["note"]
    assert _point(answer)[0, 0] >= 0


def test_a_point_that_the_replay_refuses_is_not_reported(net, tmp_path, alone, monkeypatch):
    monkeypatch.setattr(R, "_replayed_witness", lambda *a: None)
    assert R.verify_instance(net, _spec(tmp_path, (BOX, 1.0)), "any")["result"] == "unknown"


def test_an_error_in_the_search_does_not_end_the_run(net, tmp_path, alone, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no memory")
    monkeypatch.setattr(R, "attack", broken)
    answer = R.verify_instance(net, _spec(tmp_path, (BOX, 1.0)), "any")
    assert answer["result"] == "unknown" and answer["stages"][0]["outcome"] == "error"
    assert "falsify" in [s["method"] for s in answer["stages"]]


def test_without_a_card_the_stage_does_not_run(net, tmp_path, alone, monkeypatch):
    monkeypatch.setattr(R, "_card_for_the_search", lambda: None)
    answer = R.verify_instance(net, _spec(tmp_path, (BOX, 1.0)), "any")
    assert "batched search" not in [s["method"] for s in answer["stages"]]


@pytest.mark.parametrize("threshold,result", [(-0.01, "unsat"), (0.01, "sat")])
def test_the_engine_comes_before_the_search_from_single_points(net, tmp_path, alone, monkeypatch, threshold, result):
    config = {"reach_methods": [("split", {}), ("approx", {})], "n_rand": 1}
    monkeypatch.setattr(R, "get_config", lambda *a, **k: config)
    monkeypatch.setattr(R, "_share_of_time", lambda share: 5.0)
    answer = R.verify_instance(net, _spec(tmp_path, (BOX, threshold)), "any")
    assert answer["result"] == result
    assert [s["method"] for s in answer["stages"]] == ["batched search"] + ["split"] * (result == "unsat")


def test_the_engine_runs_once(net, tmp_path, alone, monkeypatch):
    calls = []

    def stage(method, *a, **k):
        calls.append(method)
        return R._stage(method, "UNKNOWN", 0.0)
    monkeypatch.setattr(R, "_engine_stage", stage)
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [("split", {}), ("split", {})], "n_rand": 1})
    R.verify_instance(net, _spec(tmp_path, (BOX, -0.01)), "any")
    assert calls == ["split", "split"]                              # each entry of the configuration once


@pytest.mark.parametrize("category,left,first", [
    ("soundnessbench_2026", 150.0, [2.0, 25.0]), ("soundnessbench", 40.0, [2.0, 12.0]), ("cifar100_2024", 100.0, [2.0]),
    ("cifar100_2024", 10.0, [1.0])])
def test_the_time_of_the_first_searches(net, tmp_path, alone, monkeypatch, category, left, first):
    """The setting of the category itself, through `get_config`, and a share of the time as the limit."""
    seconds = []
    monkeypatch.setattr(R, "get_config", lambda *a, **k: benchmark_configs.get_config(category))
    monkeypatch.setattr(R, "_share_of_time", lambda share: share * left)
    monkeypatch.setattr(R, "_engine_stage", lambda method, *a, **k: R._stage(method, "UNKNOWN", 0.0))
    monkeypatch.setattr(R, "attack", lambda model, regions, shape, limit, *a, **k:
                        (seconds.append(limit), (None, 9))[1])
    R.verify_instance(net, _spec(tmp_path, (BOX, -0.01)), "any")
    assert seconds[:len(first)] == pytest.approx(first) and len(seconds) > len(first)


@pytest.mark.parametrize("proved_by", [1, 2, None])
def test_a_long_search_waits_for_a_short_proof_attempt(net, tmp_path, alone, monkeypatch, proved_by):
    """A category that sets a longer search: the short one, a short proof, the long search, then the proof."""
    calls = []

    def engine(method, path, open_pairs, input_type, options, share=1.0, witnesses=None):
        calls.append(("proof", share))
        done = sum(kind == "proof" for kind, _ in calls) == proved_by
        return R._stage(method, "UNSAT" if done else "UNKNOWN", R.time.time())

    def nothing(model, boxes, shape, seconds, *a, **k):
        calls.append(("search", seconds))
        return None, 7
    monkeypatch.setattr(R, "_engine_stage", engine)
    monkeypatch.setattr(R, "attack", nothing)
    monkeypatch.setattr(R, "_share_of_time", lambda share: 1000.0 * share)
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {
        "reach_methods": [("split", {}), ("approx", {})], "n_rand": 1, "search_seconds": 25.0})
    answer = R.verify_instance(net, _spec(tmp_path, (BOX, -1.0)), "any")
    wanted = [("search", R._ATTACK_SECONDS), ("proof", R._ENGINE_SHARE_SHORT),
              ("search", 25.0), ("proof", R._ENGINE_SHARE)]
    if proved_by is None:
        assert calls[:4] == wanted
    else:
        assert answer["result"] == "unsat" and calls == wanted[:2 * proved_by]
