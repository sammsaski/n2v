"""The 2026 runner on properties over two networks: counterexamples are
written with the tensors of both networks and hold in ONNX Runtime, proofs
come from splits of the shared inputs, and what is not covered stays open."""

import os
import pathlib
import sys

import numpy as np
import onnxruntime as ort
import pytest
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'vnncomp'))
import vnncomp_runner as R  # noqa: E402
from n2v.refine import decide  # noqa: E402
from n2v.refine.pair import coupled_chain  # noqa: E402
from n2v.sets.halfspace import HalfSpace  # noqa: E402
from tests.cell_support import save_onnx  # noqa: E402


def _network(tmp_path, name, shift=0.0):
    """relu(x0 - x1) + relu(x1 - x0) + 0.1 x1 + shift = |x0 - x1| + 0.1 x1 + shift."""
    return save_onnx(tmp_path, [
        helper.make_node("Gemm", ["X", "W", "b"], ["a"]), helper.make_node("Relu", ["a"], ["r"]),
        helper.make_node("Gemm", ["r", "V", "c"], ["Y"])], (1, 2), (1, 1), name=name, inits={
            "W": np.array([[1, -1, 0], [-1, 1, 0.1]], np.float32), "b": np.array([0, 0, 1], np.float32),
            "V": np.ones((3, 1), np.float32), "c": np.array([shift - 1], np.float32)})


def _instance(tmp_path, unsafe, shift, coupling="(== X_f[0,0] X_g[0,0]) (== X_f[0,1] X_g[0,1])"):
    spec = tmp_path / "p.vnnlib"
    net = "(declare-input X_{0} real [1,2]) (declare-output Y_{0} real [1,1])"
    spec.write_text(f"(vnnlib-version <2.0>)\n(declare-network f {net.format('f')})\n"
                    f"(declare-network g (isomorphic-to f) {net.format('g')})\n"
                    "(assert (and (>= X_f[0,0] -0.7) (<= X_f[0,0] 1.0) (>= X_f[0,1] -1.0) (<= X_f[0,1] 0.3)))\n"
                    "(assert (and (>= X_g[0,0] -0.7) (<= X_g[0,0] 1.0) (>= X_g[0,1] -1.0) (<= X_g[0,1] 0.3)))\n"
                    f"(assert (and {coupling}))\n(assert {unsafe})\n")
    return repr([("f", _network(tmp_path, "f")), ("g", _network(tmp_path, "g", shift))]), str(spec)


def _replayed(witness, onnx_arg):
    """The inputs of a written counterexample and the outputs of ONNX Runtime."""
    blocks, name = {}, None
    for line in filter(None, witness.splitlines()):
        if line[0] in "XY":
            name = line.split()[0]
            blocks[name] = []
        else:
            blocks[name].append(float(line))
    assert list(blocks) == ["X_f", "Y_f", "X_g", "Y_g"]
    outputs = []
    for (name, path) in eval(onnx_arg):  # noqa: S307 - the literal of the test itself
        run = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        x = np.array(blocks[f"X_{name}"], np.float32).reshape(1, 2)
        outputs.append(float(run.run(None, {"X": x})[0].item()))
    return blocks, outputs


# |g - f| is 0.02 everywhere: the bounds of f and g on their own do not show it.
_FAR = "(or (> Y_g[0,0] (+ Y_f[0,0] {0})) (< Y_g[0,0] (- Y_f[0,0] {0})))"


def test_a_small_difference_is_proved_by_splits(tmp_path):
    onnx_arg, spec = _instance(tmp_path, _FAR.format(0.03), shift=0.02)
    out = R.verify_relational_instance(onnx_arg, spec, "any")
    assert out["result"] == R.RESULT_UNSAT
    assert out["stages"][-1]["method"] == "input splits"


@pytest.mark.parametrize("search", [True, False], ids=["search", "splits"])
def test_a_counterexample_has_the_tensors_of_both_networks(tmp_path, monkeypatch, search):
    """Both stages that can find one write it so that it holds in ONNX
    Runtime, with inputs that are equal as numbers of the networks' type."""
    if not search:
        monkeypatch.setattr(R, "FalsifyConfig", lambda n_samples: "approx")
    onnx_arg, spec = _instance(tmp_path, _FAR.format(0.015), shift=0.02)
    out = R.verify_relational_instance(onnx_arg, spec, "any")
    assert out["result"] == R.RESULT_SAT
    assert out["stages"][-1]["method"] == ("falsify" if search else "input splits")
    blocks, (f, g) = _replayed(out["counterexample"], onnx_arg)
    assert np.array_equal(np.float32(blocks["X_f"]), np.float32(blocks["X_g"]))
    assert abs(g - f) > 0.015


def test_the_whole_shared_box_is_searched(tmp_path, monkeypatch):
    """Y_g is below -0.045 only next to X = (-0.7, -0.7), at the lower end of X[0,0]."""
    monkeypatch.setattr(R, "FalsifyConfig", lambda n_samples: "approx")
    onnx_arg, spec = _instance(tmp_path, "(<= Y_g[0,0] -0.045)", shift=0.02)
    out = R.verify_relational_instance(onnx_arg, spec, "any")
    assert out["result"] == R.RESULT_SAT and out["stages"][-1]["method"] == "input splits"


def test_a_counterexample_that_the_replay_refuses_is_not_written(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "check_witness", lambda *a, **k: None)
    onnx_arg, spec = _instance(tmp_path, _FAR.format(0.015), shift=0.02)
    out = R.verify_relational_instance(onnx_arg, spec, "any")
    assert out["result"] == R.RESULT_UNKNOWN and not out["counterexample"]


def test_an_error_in_the_splits_leaves_the_other_stages(tmp_path, monkeypatch):
    def fails(*a, **k):
        raise RuntimeError("planted")
    monkeypatch.setattr(R, "_split_pair", fails)
    onnx_arg, spec = _instance(tmp_path, "(> Y_g[0,0] (+ Y_f[0,0] 50.0))", shift=0.02)
    out = R.verify_relational_instance(onnx_arg, spec, "any")
    assert [stage["method"] for stage in out["stages"]] == ["falsify", "input splits", "approx"]
    assert out["result"] == R.RESULT_UNSAT


@pytest.mark.parametrize("memory", [True, False], ids=["memory", "no memory"])
def test_a_card_gets_the_splits_and_the_processor_when_it_fails(tmp_path, monkeypatch, memory):
    devices, waves = [], []

    class Pair:
        def __init__(self, pair):
            self.pair = pair

        def __getattr__(self, name):
            return getattr(self.pair, name)

        def bounds(self, device):
            devices.append(device)
            if device == "cuda" and not memory:
                raise RuntimeError("no memory")
            return self.pair.bounds()
    split = decide.verify_refine_input_crown
    monkeypatch.setattr(R, "coupled_chain", lambda *a, **k: Pair(coupled_chain(*a, **k)))
    monkeypatch.setattr(decide, "verify_refine_input_crown", lambda *a, **k: (waves.append(k["wave"]), split(*a, **k))[1])
    monkeypatch.setattr(R, "_card_for_the_search", lambda: "cuda")
    out = R.verify_relational_instance(*_instance(tmp_path, _FAR.format(0.03), shift=0.02), "any")
    assert out["result"] == R.RESULT_UNSAT and out["stages"][-1]["method"] == "input splits"
    assert devices == (["cuda"] if memory else ["cuda", "cpu"])
    assert waves[0] == (R._PAIR_WAVE_ON_A_CARD if memory else R._PAIR_WAVE)


@pytest.mark.parametrize("coupling", [
    "(<= (+ X_f[0,0] X_f[0,1]) X_g[0,0]) (== X_f[0,1] X_g[0,1])",        # no order of two inputs
    "(<= X_f[0,0] X_g[0,0]) (== X_f[0,1] X_g[0,1])"])
def test_a_counterexample_far_from_equal_inputs_is_never_missed(tmp_path, coupling):
    """X_g[0,0] may be larger than X_f[0,0], so the outputs can differ by much
    more than for equal inputs. A stage that reads the coupling as an
    equality proves the property."""
    onnx_arg, spec = _instance(tmp_path, _FAR.format(0.5), shift=0.02, coupling=coupling)
    assert R.verify_relational_instance(onnx_arg, spec, "any")["result"] != R.RESULT_UNSAT


def test_gradient_steps_lead_from_the_border_into_the_unsafe_set(tmp_path):
    from n2v.refine.chain import linear_relu_chain
    from n2v.utils.model_loader import load_onnx
    chains = [linear_relu_chain(load_onnx(_network(tmp_path, name, shift)), (1, 2))
              for name, shift in (("f", 0.0), ("g", 0.02))]
    rows = np.zeros((4, 4))
    rows[[0, 1, 2, 3], [0, 2, 1, 3]], rows[[0, 1, 2, 3], [2, 0, 3, 1]] = 1.0, -1.0
    pair = coupled_chain(chains, np.full(4, -1.0), np.ones(4), HalfSpace(rows, np.zeros((4, 1))))
    unsafe = [[HalfSpace(np.array([[-1.0, 0.0]]), np.array([[-1.0]]))]]       # Y_f >= 1
    start = np.array([0.5, -0.5 / 1.1 * 1.0])
    deeper = R._further_inside(pair, start, unsafe)
    value = [abs(z[0] - z[1]) + 0.1 * z[1] for z in (start, deeper)]
    assert value[1] > max(1.5, value[0]) and np.all(np.abs(deeper) <= 1)


def test_a_counterexample_at_the_rounded_end_of_a_box_keeps_equal_inputs(tmp_path):
    """0.6 is no float32 number, and the nearest one lies outside the box.
    X_g has no bound of its own. The written inputs are equal all the same."""
    onnx_arg, spec = _instance(tmp_path, "(>= Y_g[0,0] 1.5)", shift=0.02)
    lines = pathlib.Path(spec).read_text().split("\n")
    text = "\n".join(line for line in lines if ">= X_g" not in line).replace("<= X_f[0,0] 1.0", "<= X_f[0,0] 0.6")
    pathlib.Path(spec).write_text(text)
    from n2v.utils import load_vnnlib
    x = np.array([0.6, -1.0, 0.6, -1.0], np.float32).astype(np.float64)
    paths = [path for _, path in eval(onnx_arg)]  # noqa: S307
    written = R._relational_witness(paths, load_vnnlib(spec), x, spec)
    blocks, (_, g) = _replayed(written, onnx_arg)
    assert blocks["X_f"] == blocks["X_g"] and g >= 1.5
