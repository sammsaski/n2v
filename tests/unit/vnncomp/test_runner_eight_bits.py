"""The runner's search in a quantized network where the 8-bit kernels of many processors clip sums.

The two hidden numbers are h1 = 127 (x_a + x_b) with both products next to each other, and h2 = 127 x_a. Node by node
y = h1 - 0.9 h2 grows with both inputs. With clipped sums h1 is at most 128.5, and then y falls when x_a grows. For
x_a = x_b = x (all in steps of 2):

    x              0.3   0.5   0.65    1
    node by node  41.8  70.4   91.6  139.4
    clipped       41.8  70.4   53.6   13.4
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'vnncomp'))
import vnncomp_runner as R  # noqa: E402
from tests.unit.utils.test_eight_bit import _File, _processor_clips, _runtime  # noqa: E402
from tests.unit.vnncomp import test_runner_joint_inputs as joint  # noqa: E402

PAIRS = 10


@pytest.fixture
def net(tmp_path):
    """The mean of y over ten pairs of inputs."""
    f, w = _File(), np.zeros((2 * PAIRS, 2))
    w[:, 0], w[0::2, 1] = 127, 127
    y = f.add("MatMul", f.round("x", 1 / 255), f.weights(w, 1 / PAIRS))
    y = f.add("MatMul", f.round(y, 2.0), f.weights(np.array([[100], [-90]]), 0.01))
    return f.save(tmp_path / "n.onnx", [1, 2 * PAIRS], y, [1, 1])


def _spec(tmp_path, least):
    n = 2 * PAIRS
    lines = [f"(declare-const X_{i} Real)" for i in range(n)] + ["(declare-const Y_0 Real)"]
    lines += [f"(assert (>= X_{i} 0.3))\n(assert (<= X_{i} 1.0))" for i in range(n)]
    path = tmp_path / "p.vnnlib"
    path.write_text("\n".join([*lines, f"(assert (>= Y_0 {least}))"]) + "\n")
    return str(path)


def _search(net, spec, monkeypatch, card="cpu"):
    monkeypatch.setattr(R, "_card_for_the_search", lambda: card)
    prop = R.load_vnnlib(spec)
    return R._search_with_slopes(net, prop, prop["pairs"])


def test_the_table_above(net):
    for value, plain, clipped in ((0.3, 41.8, 41.8), (0.5, 70.4, 70.4), (0.65, 91.6, 53.6), (1, 139.4, 13.4)):
        x = np.full((1, 2 * PAIRS), value, np.float32)
        assert _runtime(net, x, optimized=False) == pytest.approx(plain, abs=2.5)
        assert _runtime(net, x) == pytest.approx(clipped if _processor_clips() else plain, abs=2.5)


def test_the_point_is_a_counterexample_in_both_runs(net, tmp_path, monkeypatch):
    """The middle of the box, 0.65, is one node by node only. The slope there leads to a larger x_a, which has to
    become smaller for the run with clipped sums."""
    spec = _spec(tmp_path, 62)
    x, y = _search(net, spec, monkeypatch)
    x = np.asarray(x, np.float32).reshape(1, -1)
    assert (x >= np.float32(0.3)).all() and (x <= 1).all() and y == _runtime(net, x)
    assert _runtime(net, x) >= 62 and _runtime(net, x, optimized=False) >= 62
    assert R.EightBitNetwork(net)([R.torch.as_tensor(x)], {}) >= 62
    if _processor_clips():
        monkeypatch.setattr(R, "_SLOPE_STARTS", 3)
        assert _search(net, spec, monkeypatch, card=None) is None, "the search along one of the two finds it as well"


def test_a_counterexample_in_one_run_is_none(net, tmp_path, monkeypatch):
    """Node by node y reaches 139. With clipped sums it is at most 128.5 - 0.9 * 127 * 0.3 = 94.2."""
    monkeypatch.setattr(R, "_SLOPE_STARTS", 2)
    prop = R.load_vnnlib(_spec(tmp_path, 100))
    assert R._search_in_eight_bits(net, prop, prop["pairs"], "cpu") is None


def test_the_clipped_sums_can_hide_the_way(tmp_path, monkeypatch):
    """y = - h1 is -128.5 with clipped sums in the whole middle of the box, without a slope. Only the slope node by
    node leads to y >= -140 in both runs."""
    f = _File()
    y = f.add("MatMul", f.round("x", 1 / 255), f.weights(np.full((2 * PAIRS, 1), -127), 1 / PAIRS))
    y = f.add("MatMul", f.round(y, 2.0, 200), f.weights(np.array([[100]]), 0.01))
    net = f.save(tmp_path / "n.onnx", [1, 2 * PAIRS], y, [1, 1])
    monkeypatch.setattr(R, "_SLOPE_STARTS", 1)
    x, _ = _search(net, _spec(tmp_path, -140), monkeypatch)
    x = np.asarray(x, np.float32).reshape(1, -1)
    assert _runtime(net, x) >= -140 and _runtime(net, x, optimized=False) >= -140


@pytest.mark.parametrize("refusing", [(0,), (1,), (0, 1)])
def test_both_replays_decide(net, tmp_path, monkeypatch, refusing):
    """One of the two runs refuses every point. All points that they see are in the box."""
    monkeypatch.setattr(R, "_SLOPE_STARTS", 1)
    seen = []

    def replay(run, prop, groups, x, lb, ub):
        seen.append(x)
        return None if (len(seen) - 1) % 2 in refusing else (x, 0.0)
    monkeypatch.setattr(R, "_replayed_witness", replay)
    prop = R.load_vnnlib(_spec(tmp_path, 62))
    assert R._search_in_eight_bits(net, prop, prop["pairs"], "cpu") is None
    points = np.array(seen)
    assert len(points) > 20 and points.min() >= np.float32(0.3) and points.max() <= 1


def test_a_file_without_a_model_goes_to_the_other_search(net, tmp_path, monkeypatch):
    def refuse(*a):
        raise ValueError("no model of Loop")
    monkeypatch.setattr(R, "EightBitNetwork", refuse)
    assert _search(net, _spec(tmp_path, 40), monkeypatch) is not None


def test_several_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_card_for_the_search", lambda: "cpu")
    calls = []
    search = R._search_in_eight_bits
    monkeypatch.setattr(R, "_search_in_eight_bits", lambda *a: calls.append(search(*a)) or calls[-1])
    joint.test_a_counterexample_is_found_and_holds_in_the_file(tmp_path, True)
    assert len(calls) == 1 and calls[0] is not None
