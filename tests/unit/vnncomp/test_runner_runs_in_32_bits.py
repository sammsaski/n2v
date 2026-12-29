"""The option for proofs that also hold for a run of the network in 32 bits. It is off unless it is asked for."""
import json
import os
import sys

import numpy as np
import pytest
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "vnncomp"))
import vnncomp_runner as R  # noqa: E402
from n2v.refine import decide  # noqa: E402
from tests.cell_support import save_onnx  # noqa: E402
from tests.unit.vnncomp.test_runner_formula_splits import curved, save, write  # noqa: E402, F401

LIMIT = float(np.float32(100.1))


@pytest.fixture
def limited(tmp_path):
    """relu(v) - relu(v - 100.1) is at most 100.1. In 32 bits it is above that for many inputs."""
    rng = np.random.default_rng(0)
    return save(tmp_path / "n.onnx", [(rng.normal(size=(8, 2)) * 1000, np.zeros(8)),
                                      (np.tile(rng.random(8) + 0.1, (2, 1)), [0.0, -100.1]), ([[1.0, -1.0]], [0.0])])


@pytest.fixture
def blind(monkeypatch):
    """No search for counterexamples, and no reach method."""
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [], "n_rand": 1})
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (2, None))


def above(tmp_path, limit):
    path = tmp_path / "p.vnnlib"
    path.write_text("".join(f"(declare-const {v} Real)\n" for v in ("X_0", "X_1", "Y_0"))
                    + "".join(f"(assert (>= X_{i} -1.0))\n(assert (<= X_{i} 1.0))\n" for i in range(2))
                    + f"(assert (>= Y_0 {limit!r}))\n")
    return str(path)


def test_without_the_option_a_proof_is_about_exact_numbers(limited, tmp_path, blind):
    assert R.verify_instance(limited, above(tmp_path, LIMIT + 1e-5), "any", workers=1)["result"] == "unsat"


def test_with_the_option_the_same_property_is_not_proved(limited, tmp_path, blind, monkeypatch):
    monkeypatch.setattr(R, "_GRAPH_EASY", 0.5)
    monkeypatch.setattr(R, "_share_of_time", lambda share: 1.0)
    answer = R.verify_instance(limited, above(tmp_path, LIMIT + 1e-5), "any", workers=1, runs_in_32_bits=True)
    assert answer["result"] == "unknown"
    assert "graph splits" in [s["method"] for s in answer["stages"]]


def test_the_search_shows_why(limited, tmp_path):
    """A run in 32 bits violates the property that holds in exact numbers."""
    answer = R.verify_instance(limited, above(tmp_path, LIMIT + 1e-5), "any", workers=1, runs_in_32_bits=True)
    assert answer["result"] == "sat" and answer["counterexample"]


def test_a_proof_with_the_option_says_what_it_covers(limited, tmp_path, blind):
    answer = R.verify_instance(limited, above(tmp_path, LIMIT + 60.0), "any", workers=1, runs_in_32_bits=True)
    assert answer["result"] == "unsat"
    assert answer["stages"][-1]["method"] == "graph splits" and "32 bits" in answer["stages"][-1]["note"]


@pytest.mark.parametrize("asked", [False, True])
def test_only_methods_that_cover_such_a_run_may_prove(limited, tmp_path, monkeypatch, asked):
    called = []

    def other(name, value):
        return lambda *a, **k: called.append(name) or value
    methods = [("split", {}), ("approx", {})]
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": methods, "n_rand": 1})
    monkeypatch.setattr(decide, "_GRAPH_SPARSER", 0)            # splits over the graph also for this chain
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (2, None))
    monkeypatch.setattr(R, "_split_graph", lambda *a, **k: ([], {}, 1))
    monkeypatch.setattr(R, "_engine_stage", other("engine", {"method": "split", "outcome": "UNKNOWN", "note": ""}))
    monkeypatch.setattr(R, "_whole_cases", other("whole", None))
    monkeypatch.setattr(R, "_split_stages", other("chain", ()))
    monkeypatch.setattr(R, "prove_by_signs", other("signs", None))
    monkeypatch.setattr(R, "create_input_set", other("reach", None))
    answer = R.verify_instance(limited, above(tmp_path, LIMIT + 60.0), "any", workers=1, runs_in_32_bits=asked)
    assert answer["result"] == "unknown"
    assert set(called) == (set() if asked else {"engine", "whole", "chain", "signs", "reach"})


def test_forward_passes_do_not_cover_it(limited, tmp_path, monkeypatch):
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [("forward", {})], "n_rand": 1})
    monkeypatch.setattr(R, "_few_inputs_of_convolutions", lambda *a: True)
    monkeypatch.setattr(R, "_engine_stage", lambda *a, **k: pytest.fail("a proof in exact numbers"))
    monkeypatch.setattr(R, "_split_graph", lambda *a, **k: ([], {}, 1))
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (2, None))
    answer = R.verify_instance(limited, above(tmp_path, LIMIT + 60.0), "any", workers=1, runs_in_32_bits=True)
    assert answer["result"] == "unknown"


def test_an_operation_without_a_known_error_is_named(tmp_path, blind):
    net = save_onnx(tmp_path, [helper.make_node("Sigmoid", ["X"], ["Y"])], (1, 1), (1, 1))
    spec = tmp_path / "p.vnnlib"
    spec.write_text("(declare-const X_0 Real)\n(declare-const Y_0 Real)\n"
                    "(assert (>= X_0 -1.0))\n(assert (<= X_0 1.0))\n(assert (>= Y_0 2.0))\n")
    assert R.verify_instance(net, str(spec), "any", workers=1)["result"] == "unsat"
    answer = R.verify_instance(net, str(spec), "any", workers=1, runs_in_32_bits=True)
    assert answer["result"] == "unknown"
    assert any("sigmoid" in s["note"] and "32 bits" in s["note"] for s in answer["stages"])


def test_networks_with_attention_are_not_covered(limited, tmp_path, monkeypatch):
    monkeypatch.setattr(R, "verify_vit_instance", lambda *a, **k: pytest.fail("a proof in exact numbers"))
    answer = R.verify_instance(limited, above(tmp_path, LIMIT + 60.0), "vit_demo", workers=1, runs_in_32_bits=True)
    assert answer["result"] == "unknown" and "32 bits" in answer["reason"]


def test_a_property_with_products_uses_only_the_splits(curved, tmp_path, monkeypatch):  # noqa: F811
    from n2v.utils import verify_nonlinear
    spec = write(tmp_path / "p.vnnlib", "(assert (<= (* (+ Y[0,0] 0.5) (+ Y[0,0] 0.5)) "
                 "(- (+ (* X[0,0] X[0,0]) (* X[0,1] X[0,1])) 0.05)))")
    monkeypatch.setattr(verify_nonlinear, "verify_nonlinear_reach", lambda *a, **k: pytest.fail("exact numbers"))
    answer = R.verify_instance(curved, spec, "formula_demo", workers=1, runs_in_32_bits=True)
    assert answer["result"] == "unsat" and answer["stages"][-1]["method"] == "formula splits"
    monkeypatch.setattr(R, "_split_formula", lambda *a, **k: ("UNKNOWN", None, ""))
    assert R.verify_instance(curved, spec, "formula_demo", workers=1, runs_in_32_bits=True)["result"] == "unknown"


@pytest.mark.parametrize("flag", [[], ["--runs-in-32-bits"]])
def test_the_command_line_has_a_flag(limited, tmp_path, monkeypatch, blind, flag):
    out, log = tmp_path / "out.txt", tmp_path / "log.json"
    monkeypatch.setattr(sys, "argv", ["runner", "any", limited, above(tmp_path, LIMIT + 60.0), str(out), "60",
                                      *flag, "--log", str(log)])
    assert R.main() == 0
    assert out.read_text() == "unsat"
    assert ("32 bits" in json.loads(log.read_text())["reason"]) == bool(flag)


def test_pairs_of_networks_are_not_covered(tmp_path, monkeypatch):
    out, log = tmp_path / "out.txt", tmp_path / "log.json"
    monkeypatch.setattr(R, "verify_relational_instance", lambda *a, **k: pytest.fail("a proof in exact numbers"))
    monkeypatch.setattr(sys, "argv", ["runner", "any", "[('f', 'a.onnx'), ('g', 'b.onnx')]", "p.vnnlib", str(out), "60",
                                      "--runs-in-32-bits", "--log", str(log)])
    assert R.main() == 0
    assert out.read_text() == "unknown" and "32 bits" in json.loads(log.read_text())["reason"]
