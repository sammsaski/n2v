"""The stage of the 2026 runner that splits the input box over the graph of
operations.

The network of most tests is y = x^2 - |x| on [-1, 1], least at 1/2 with
-1/4: no chain of layers, and the first bounds decide nothing."""

import os
import sys

import numpy as np
import pytest
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'vnncomp'))
import vnncomp_runner as R  # noqa: E402
from n2v.refine import decide  # noqa: E402
from n2v.refine.graph import GraphNet  # noqa: E402
from tests.cell_support import replay_onnx, save_onnx  # noqa: E402


@pytest.fixture
def net(tmp_path):
    return save_onnx(tmp_path, [helper.make_node("MatMul", ["X", "W"], ["a"]), helper.make_node("Relu", ["a"], ["b"]),
                                helper.make_node("MatMul", ["b", "V"], ["c"]), helper.make_node("Mul", ["X", "X"], ["d"]),
                                helper.make_node("Sub", ["d", "c"], ["Y"])], (1, 1), (1, 1),
                     inits={"W": np.array([[1, -1]], np.float32), "V": np.ones((2, 1), np.float32)})


@pytest.fixture
def only(monkeypatch):
    """No search and no reach method."""
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [], "n_rand": 1})
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (2, None))


def _spec(tmp_path, unsafe, low=-1.0, high=1.0):
    path = tmp_path / "p.vnnlib"
    path.write_text(f"(declare-const X_0 Real)\n(declare-const Y_0 Real)\n(assert (>= X_0 {low}))\n"
                    f"(assert (<= X_0 {high}))\n{unsafe}\n")
    return str(path)


def _many(tmp_path, thresholds):
    """Region i is [i, i + 1] / n, with the unsafe outputs y <= thresholds[i]."""
    n, path = len(thresholds), tmp_path / "p.vnnlib"
    parts = "\n".join(f"(and (>= X_0 {i / n}) (<= X_0 {(i + 1) / n}) (<= Y_0 {t}))" for i, t in enumerate(thresholds))
    path.write_text(f"(declare-const X_0 Real)\n(declare-const Y_0 Real)\n(assert (or\n{parts}\n))\n")
    return str(path)


def _least(i, n):
    x = np.clip(0.5, i / n, (i + 1) / n)
    return x * x - x


def test_an_easy_property_is_proved_before_the_search(net, tmp_path, only, monkeypatch):
    monkeypatch.setattr(R, "falsify", lambda *a, **k: pytest.fail("a search before the easy proof"))
    answer = R.verify_instance(net, _spec(tmp_path, "(assert (<= Y_0 -0.2501))"), "any")
    assert answer["result"] == "unsat"
    assert [s["method"] for s in answer["stages"]] == ["graph splits"]


@pytest.mark.parametrize("card", [False, True])
def test_a_property_that_needs_more_time_is_proved_after_the_search(net, tmp_path, only, monkeypatch, card):
    split, calls = R._split_graph, []

    def recorded(net, pairs, kind, seconds, steps=("easy", "rest")):
        calls.append((steps, seconds))
        return ([], {}, 5) if steps == ("easy",) else split(net, pairs, kind, seconds, steps)
    monkeypatch.setattr(R, "_split_graph", recorded)
    monkeypatch.setattr(R, "_card_for_the_search", lambda: None)
    devices = []
    verify = R.verify_regions
    monkeypatch.setattr(R, "verify_regions", lambda net, *a, **k: (devices.append(net.device), verify(net, *a, **k))[1])
    monkeypatch.setattr(R.torch.cuda, "is_available", lambda: card)
    monkeypatch.setattr(GraphNet, "on", lambda self, device: self)
    answer = R.verify_instance(net, _spec(tmp_path, "(assert (<= Y_0 -0.2501))"), "any")
    assert answer["result"] == "unsat"
    assert [s["method"] for s in answer["stages"]] == ["graph splits", "falsify", "graph splits"]
    assert [c[0] for c in calls] == [("easy",), ("rest",)] and len(devices) == 1


def test_a_property_with_hundreds_of_alternatives(net, tmp_path, only):
    alternatives = " ".join(f"(<= Y_0 {-0.26 - i / 1000})" for i in range(600))
    answer = R.verify_instance(net, _spec(tmp_path, f"(assert (or {alternatives}))"), "any")
    assert answer["result"] == "unsat" and answer["stages"][-1]["method"] == "graph splits"


@pytest.mark.parametrize("threshold", [-0.2499, -0.1, 0.0])
def test_a_property_that_fails(net, tmp_path, only, threshold):
    answer = R.verify_instance(net, _spec(tmp_path, f"(assert (<= Y_0 {threshold}))"), "any")
    assert answer["result"] == "sat" and answer["stages"][-1]["method"] == "graph splits"
    x = float(answer["counterexample"].split("X_0")[1].split(")")[0])
    assert replay_onnx(net, np.array([[x]], np.float32), (1, 1))[0].item() <= threshold


def test_every_threshold_is_answered_right(net, tmp_path, only):
    for threshold in np.linspace(-0.3, -0.2, 21):
        answer = R.verify_instance(net, _spec(tmp_path, f"(assert (<= Y_0 {threshold}))"), "any")["result"]
        assert answer in (("unsat", "unknown") if threshold < -0.25 else ("sat", "unknown"))
        assert answer != "unknown" or abs(threshold + 0.25) < 1e-6


def test_many_regions_are_proved_before_the_search(net, tmp_path, only, monkeypatch):
    def search(*a, **k):
        raise AssertionError("the search ran")
    monkeypatch.setattr(R, "falsify", search)
    n = 40
    path = _many(tmp_path, [_least(i, n) - 1e-3 for i in range(n)])
    answer = R.verify_instance(net, path, "any")
    assert answer["result"] == "unsat" and [s["method"] for s in answer["stages"]] == ["graph splits"]


@pytest.mark.parametrize("bad", [0, 17, 39])
def test_one_false_region_of_many_is_found(net, tmp_path, only, bad):
    n = 40
    path = _many(tmp_path, [_least(i, n) + (1e-3 if i == bad else -1e-3) for i in range(n)])
    answer = R.verify_instance(net, path, "any")
    assert answer["result"] == "sat"
    x = float(answer["counterexample"].split("X_0")[1].split(")")[0])
    assert bad / n - 1e-9 <= x <= (bad + 1) / n + 1e-9


@pytest.mark.parametrize("shift", [-1e-3, 1e-3])
@pytest.mark.parametrize("n", [1, 20])
def test_regions_that_stay_open_are_not_proved(net, tmp_path, only, monkeypatch, n, shift):
    """Without time nothing is decided, whether the property holds or not."""
    monkeypatch.setattr(R, "_SPLIT_SECONDS_WITHOUT_ALARM", 0.0)
    answer = R.verify_instance(net, _many(tmp_path, [_least(i, n) + shift for i in range(n)]), "any")
    stage = next(s for s in answer["stages"] if s["method"] == "graph splits")
    assert answer["result"] == "unknown" and stage["outcome"] == "UNKNOWN"
    assert stage["note"].startswith(f"{n} of {n} regions not proved")


def test_the_search_sees_only_the_open_regions(net, tmp_path, only, monkeypatch):
    seen = []
    monkeypatch.setattr(R, "falsify", lambda model, lb, ub, *a, **k: (seen.append(float(np.ravel(lb)[0])), (2, None))[1])
    monkeypatch.setattr(R, "_split_graph", lambda net, pairs, *a: ([i for i in pairs if i not in (3, 7)], {}, 1))
    answer = R.verify_instance(net, _many(tmp_path, [-9.0] * 20), "any")
    assert answer["result"] == "unknown" and seen == [3 / 20, 7 / 20]


@pytest.mark.parametrize("splits,searched", [(True, 0), (False, 20)])
def test_the_search_has_a_limit_only_after_the_splits(net, tmp_path, only, monkeypatch, splits, searched):
    seen = []
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (seen.append(1), (2, None))[1])
    monkeypatch.setattr(R, "_split_graph", lambda *a: ([], {}, 1))
    monkeypatch.setattr(R, "_SPLIT_SECONDS_WITHOUT_ALARM", -1.0)
    if not splits:
        monkeypatch.setattr(R, "_graph_of", lambda *a: None)
    R.verify_instance(net, _many(tmp_path, [-9.0] * 20), "any")
    assert len(seen) == searched


def test_a_candidate_that_the_replay_refuses_is_no_answer(net, tmp_path, only, monkeypatch):
    monkeypatch.setattr(R, "_replayed_witness", lambda *a, **k: None)
    for path in (_spec(tmp_path, "(assert (<= Y_0 -0.1))"), _many(tmp_path, [0.0] * 20)):
        assert R.verify_instance(net, path, "any")["result"] == "unknown"


def test_a_graph_with_other_values_is_not_used(net, tmp_path, only, monkeypatch):
    lower = decide.lower_graph

    def wrong(*args):
        graph = lower(*args)
        graph.ops[-1].b = graph.ops[-1].b + 0.01
        return graph
    monkeypatch.setattr(decide, "lower_graph", wrong)
    answer = R.verify_instance(net, _spec(tmp_path, "(assert (<= Y_0 -0.2501))"), "any")
    assert answer["result"] == "unknown" and [s["method"] for s in answer["stages"]] == ["falsify"]


def test_an_error_leaves_the_question_to_the_other_stages(net, tmp_path, only, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("no memory")
    monkeypatch.setattr(R, "verify_regions", fail)
    answer = R.verify_instance(net, _many(tmp_path, [-9.0] * 20), "any")
    assert answer["result"] == "unknown" and [s["method"] for s in answer["stages"]] == ["graph splits", "falsify"]


def test_a_dense_chain_with_one_region_keeps_its_own_splits(tmp_path, only):
    rng = np.random.default_rng(0)
    path = save_onnx(tmp_path, [helper.make_node("MatMul", ["X", "W"], ["a"]), helper.make_node("Relu", ["a"], ["b"]),
                                helper.make_node("MatMul", ["b", "V"], ["Y"])], (1, 1), (1, 1),
                     inits={"W": rng.normal(size=(1, 8)).astype(np.float32), "V": rng.normal(size=(8, 1)).astype(np.float32)})
    answer = R.verify_instance(path, _spec(tmp_path, "(assert (<= Y_0 -100))"), "any")
    assert answer["result"] == "unsat" and "graph splits" not in [s["method"] for s in answer["stages"]]


def test_a_chain_with_many_zeros_goes_over_the_graph(tmp_path, only):
    """Its matrices are kept dense, but only the entries that are not zero count."""
    rng = np.random.default_rng(0)
    W, V = (rng.normal(size=size).astype(np.float32) * (np.add.outer(*map(np.arange, size)) % 3 == 0)
            for size in ((1, 9), (9, 1)))
    path = save_onnx(tmp_path, [helper.make_node("MatMul", ["X", "W"], ["a"]), helper.make_node("Relu", ["a"], ["b"]),
                                helper.make_node("MatMul", ["b", "V"], ["Y"])], (1, 1), (1, 1), inits={"W": W, "V": V})
    model = R.load_onnx(path)
    net = decide.lower_graph(model, (1, 1), [])
    assert all(linear.dense for op in net.ops for linear in op.maps)
    answer = R.verify_instance(path, _spec(tmp_path, "(assert (<= Y_0 -100))"), "any")
    assert answer["result"] == "unsat" and [s["method"] for s in answer["stages"]] == ["graph splits"]


@pytest.mark.parametrize("settled", ["all", "some", "none", "none, and the card fails"])
def test_a_card_gets_only_what_the_processor_leaves(net, tmp_path, only, monkeypatch, settled):
    """With a graphics card the splits begin on the processor. Its answers stay, and the card is not
    called without a region."""
    monkeypatch.setattr(R, "prove_by_signs", lambda *a: None)
    verify, calls = R.verify_regions, []

    class Net:
        plain = ()

        def __init__(self, net, device):
            self.net, self.device = net, device

        def on(self, device):
            return Net(self.net, device)

    def recorded(net, regions, seconds, **options):
        calls.append((net.device, len(regions)))
        assert regions and seconds > 0
        if net.device == "cuda" and "fails" in settled:
            raise RuntimeError("no memory")
        if len(calls) == 1 and settled != "all":
            return verify(net.net, regions, seconds, max_boxes=len(regions) if settled == "some" else 0)
        return verify(net.net, regions, seconds, **options)
    graph_of = R._graph_of
    monkeypatch.setattr(R, "_graph_of", lambda *a: (Net(graph_of(*a)[0], "cpu"), 0.9))
    monkeypatch.setattr(R, "verify_regions", recorded)
    monkeypatch.setattr(R.torch.cuda, "is_available", lambda: True)
    least = [_least(i, 8) for i in range(8)]
    spec = _many(tmp_path, [v - (0.2 if i % 2 else 0.001) for i, v in enumerate(least)])
    assert R.verify_instance(net, spec, "any")["result"] == "unsat"
    assert calls[0] == ("cpu", 8) and len(calls) == {"all": 1, "some": 2, "none": 2}.get(settled, 3)
    assert settled == "all" or calls[1][0] == "cuda" and (calls[1][1] == 8) == (settled != "some")
    assert "fails" not in settled or calls[2] == ("cpu", 8)
    calls.clear()
    spec = _many(tmp_path, [v + (0.001 if i == 5 else -0.001) for i, v in enumerate(least)])
    assert R.verify_instance(net, spec, "any")["result"] == "sat"
