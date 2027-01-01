"""The benchmark suite under ``benchmarks/``: instance lists, the run driver, the comparison of two
runs, the reference answers, the plots and the independent witness check.

Most tests run no verifier. The manifest tests draw from a made-up benchmark folder; the driver
tests replace the two per-instance functions of ``benchmarks/run.py`` by stand-ins, so they
exercise the scheduling and the records only; the comparison tests work on rows written here. The
witness tests replay small ONNX files built here on onnxruntime. One test drives the real
competition runner on two such files from end to end.
"""
import csv
import json
import os

import numpy as np
import pytest

import onnx
from onnx import TensorProto, helper, numpy_helper

from benchmarks import compare, manifest, plot, run, witness
from benchmarks.reference import build as reference

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the competition runner needs Linux or macOS")

CORPUS = os.environ.get(
    "N2V_VNNCOMP_BENCHMARKS",
    os.path.expanduser("~/v/other/VNNCOMP/vnncomp2026_benchmarks/benchmarks"))
STANDARD = os.path.join(os.path.dirname(manifest.__file__), "manifests", "standard.csv")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _bench_root(tmp_path, sizes, timeout=100):
    """A benchmark checkout with ``sizes[name]`` instances per benchmark; the files are not created."""
    root = tmp_path / "bench"
    for name, n in sizes.items():
        folder = root / "benchmarks" / name / "2.0"
        folder.mkdir(parents=True)
        with open(folder / "instances.csv", "w") as f:
            for i in range(n):
                f.write(f"onnx/m{i}.onnx,vnnlib/p{i}.vnnlib,{timeout}\n")
    return str(root)


def _affine_onnx(path, W, b):
    """``Y = X @ W.T + b`` in float32, X of shape [1, n] and Y of shape [1, m]."""
    W = np.asarray(W, np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["X", "W", "B"], ["Y"], transB=1)], "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, W.shape[1]])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, W.shape[0]])],
        [numpy_helper.from_array(W, "W"), numpy_helper.from_array(np.asarray(b, np.float32), "B")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return str(path)


def _spec_v2(path, n_in, n_out, asserts):
    with open(path, "w") as f:
        f.write("(vnnlib-version <2.0>)\n(declare-network N\n"
                f"    (declare-input X float32 [1, {n_in}])\n"
                f"    (declare-output Y float32 [1, {n_out}])\n)\n"
                + "".join(f"(assert {a})\n" for a in asserts))
    return str(path)


def _witness_v2(x, y):
    return (f"X float32 [1,{len(x)}]\n" + "".join(f"{v!r}\n" for v in x)
            + f"Y float32 [1,{len(y)}]\n" + "".join(f"{v!r}\n" for v in y))


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- #
# Manifests
# --------------------------------------------------------------------------- #
def test_the_same_seed_and_list_give_the_same_manifest(tmp_path):
    """Two draws with one seed are equal, row for row; another seed draws other instances.
    Catches a draw that depends on anything but the seed and the benchmark's name."""
    root = _bench_root(tmp_path, {"alpha": 40, "beta": 30})
    first = manifest.select(root, ["alpha", "beta"], per_benchmark=5, seed=3)
    assert first == manifest.select(root, ["alpha", "beta"], per_benchmark=5, seed=3)
    assert len(first) == 10 and {b for b, *_ in first} == {"alpha", "beta"}
    assert first != manifest.select(root, ["alpha", "beta"], per_benchmark=5, seed=4)


def test_adding_a_benchmark_leaves_the_other_draws_unchanged(tmp_path):
    """The draw of a benchmark is the same whether it is selected alone, first or last.
    Catches one random stream shared by all benchmarks."""
    root = _bench_root(tmp_path, {"alpha": 40, "beta": 30, "gamma": 20})
    alone = manifest.select(root, ["beta"], per_benchmark=4, seed=0)
    among = manifest.select(root, ["alpha", "beta", "gamma"], per_benchmark=4, seed=0)
    assert [r for r in among if r[0] == "beta"] == alone


def test_a_draw_keeps_file_order_and_takes_every_instance_of_a_small_benchmark(tmp_path):
    root = _bench_root(tmp_path, {"alpha": 40, "tiny": 2})
    rows = manifest.select(root, ["alpha", "tiny"], per_benchmark=6, seed=0)
    alpha = [int(onnx_cell[6:-5]) for b, onnx_cell, _, _ in rows if b == "alpha"]
    assert alpha == sorted(alpha) and len(set(alpha)) == 6
    assert [r[1] for r in rows if r[0] == "tiny"] == ["onnx/m0.onnx", "onnx/m1.onnx"]


def test_a_manifest_is_read_back_as_written(tmp_path):
    rows = [("alpha", "onnx/a.onnx", "vnnlib/a.vnnlib", 116.0),
            ("rel", "[('f', 'onnx/f.onnx'), ('g', 'onnx/g.onnx')]", "vnnlib/r.vnnlib", 30.5)]
    path = str(tmp_path / "m.csv")
    manifest.write_manifest(path, rows, {"seed": 7, "vnnlib_version": "2.0"})
    meta, back = manifest.read_manifest(path)
    assert back == rows and meta == {"seed": "7", "vnnlib_version": "2.0"}


@pytest.mark.corpus
@pytest.mark.skipif(not os.path.isdir(CORPUS), reason="benchmark corpus not available")
def test_the_seed_0_draw_reproduces_the_standard_manifest():
    """``benchmarks/manifests/standard.csv`` is the draw of 3 instances per benchmark with seed 0.
    Catches a change of the selection rule that would silently change the standard instances."""
    _, stored = manifest.read_manifest(STANDARD)
    assert manifest.select(os.path.dirname(CORPUS), per_benchmark=3, seed=0) == stored


# --------------------------------------------------------------------------- #
# The run driver, with stand-ins for the verifier and the witness check
# --------------------------------------------------------------------------- #
class _Verifier:
    """A stand-in for ``run.run_instance`` that answers from a table and records its calls."""

    def __init__(self, answers=None):
        self.answers, self.calls = answers or {}, []

    def __call__(self, inst, out_dir, workers):
        self.calls.append(inst.key)
        result = self.answers.get(inst.onnx, "unknown")
        return result, 1.5, "X float32 [1,1]\n0.0\n" if result == "sat" else None


def _accept(inst, out_dir, witness_text):
    return "yes", ""


def _manifest_of(tmp_path, root, name, per_benchmark=None):
    path = str(tmp_path / f"{name}.csv")
    rows = manifest.select(root, per_benchmark=per_benchmark,
                           benchmarks=sorted(os.listdir(os.path.join(root, "benchmarks"))))
    manifest.write_manifest(path, rows, {"vnnlib_version": "2.0"})
    return path, rows


def test_a_run_records_one_row_per_instance_with_its_settings(tmp_path):
    """Every instance of the manifest gets one row with the result, the time limit after scale and
    cap, the witness check of a sat, and the commit; the manifest and the run record are written.
    Catches a time limit recorded before the cap, and a row without its instance key."""
    root = _bench_root(tmp_path, {"alpha": 3, "beta": 2}, timeout=100)
    path, rows = _manifest_of(tmp_path, root, "all")
    verifier = _Verifier({"onnx/m0.onnx": "sat", "onnx/m1.onnx": "unsat"})
    out = str(tmp_path / "out")
    tally = run.main(["--bench-root", root, "--manifest", path, "--timeout-scale", "0.5", "--timeout-cap", "40",
                      "--concurrency", "2", "--workers", "3", "--out", out],
                     run_instance=verifier, check_witness=_accept)
    written = _rows(os.path.join(out, "results.csv"))
    assert list(written[0]) == run.RESULT_COLUMNS
    assert sorted((r["benchmark"], r["onnx"], r["vnnlib"]) for r in written) == sorted(r[:3] for r in rows)
    assert {r["timeout"] for r in written} == {"40"}          # min(100 * 0.5, 40)
    by_model = {(r["benchmark"], r["onnx"]): r for r in written}
    assert by_model["alpha", "onnx/m0.onnx"]["result"] == "sat"
    assert by_model["alpha", "onnx/m0.onnx"]["witness_ok"] == "yes"
    assert by_model["alpha", "onnx/m1.onnx"]["result"] == "unsat"
    assert by_model["alpha", "onnx/m1.onnx"]["witness_ok"] == ""
    assert by_model["alpha", "onnx/m2.onnx"]["result"] == "unknown"
    assert all(r["seconds"] == "1.500" and r["config"] for r in written)
    assert dict(tally) == {"sat": 2, "unsat": 2, "unknown": 1, "rejected witness": 0}
    meta, kept = manifest.read_manifest(os.path.join(out, "manifest.csv"))
    assert kept == rows and meta["timeout_scale"] == "0.5" and meta["timeout_cap"] == "40 s"
    with open(os.path.join(out, "run.json")) as f:
        record = json.load(f)
    (session,) = record["sessions"]
    assert session["instances"] == 5 and session["results"]["sat"] == 2
    assert session["concurrency"] == 2 and session["workers"] == 3
    assert {r["config"] for r in written} <= set(record["configs"])


def test_resume_skips_recorded_rows(tmp_path):
    """A second session with ``--resume`` runs only the instances that ``results.csv`` lacks and
    appends to it; without ``--resume`` an existing run is refused. Catches a resumed run that
    repeats or overwrites recorded instances."""
    root = _bench_root(tmp_path, {"alpha": 4})
    first_path, first_rows = _manifest_of(tmp_path, root, "first", per_benchmark=2)
    all_path, all_rows = _manifest_of(tmp_path, root, "all")
    out = str(tmp_path / "out")
    args = ["--bench-root", root, "--out", out, "--concurrency", "1"]
    run.main(args + ["--manifest", first_path], run_instance=_Verifier(), check_witness=_accept)
    with pytest.raises(SystemExit, match="--resume"):
        run.main(args + ["--manifest", all_path], run_instance=_Verifier(), check_witness=_accept)
    second = _Verifier()
    run.main(args + ["--manifest", all_path, "--resume"], run_instance=second, check_witness=_accept)
    assert sorted(second.calls) == sorted(set(r[:3] for r in all_rows) - set(r[:3] for r in first_rows))
    written = _rows(os.path.join(out, "results.csv"))
    assert sorted((r["benchmark"], r["onnx"], r["vnnlib"]) for r in written) == sorted(r[:3] for r in all_rows)
    with open(os.path.join(out, "run.json")) as f:
        sessions = json.load(f)["sessions"]
    assert [s["already_recorded"] for s in sessions] == [0, 2]


def test_a_failing_instance_is_recorded_as_an_error_and_the_run_goes_on(tmp_path):
    root = _bench_root(tmp_path, {"alpha": 3})
    path, _ = _manifest_of(tmp_path, root, "all")

    def verifier(inst, out_dir, workers):
        if inst.onnx == "onnx/m1.onnx":
            raise RuntimeError("the stand-in broke")
        return "unsat", 0.1, None

    out = str(tmp_path / "out")
    run.main(["--bench-root", root, "--manifest", path, "--out", out], run_instance=verifier, check_witness=_accept)
    assert sorted(r["result"] for r in _rows(os.path.join(out, "results.csv"))) == ["error", "unsat", "unsat"]


def test_the_benchmark_checkout_must_be_named(tmp_path, monkeypatch):
    monkeypatch.delenv("N2V_BENCH_ROOT", raising=False)
    with pytest.raises(SystemExit):
        run.main(["--out", str(tmp_path / "out")], run_instance=_Verifier(), check_witness=_accept)


def test_a_sat_without_a_witness_is_a_rejected_witness(tmp_path):
    root = _bench_root(tmp_path, {"alpha": 1})
    inst = run.Instance(root, "2.0", "alpha", "onnx/m0.onnx", "vnnlib/p0.vnnlib", 100.0, 1.0, 0.0)
    assert run.check_witness(inst, str(tmp_path), None)[0] == "no"


def test_instances_with_a_long_common_prefix_get_different_file_names(tmp_path):
    """Catches two witnesses or logs written to one file because a long name was cut."""
    root = _bench_root(tmp_path, {"alpha": 1})
    long_name = "vnnlib/" + "p" * 300
    a = run.Instance(root, "2.0", "alpha", "onnx/m0.onnx", long_name + "_1.vnnlib", 100.0, 1.0, 0.0)
    b = run.Instance(root, "2.0", "alpha", "onnx/m0.onnx", long_name + "_2.vnnlib", 100.0, 1.0, 0.0)
    assert a.tag != b.tag and len(a.tag) < 200


# --------------------------------------------------------------------------- #
# The witness check
# --------------------------------------------------------------------------- #
@pytest.fixture
def sum_instance(tmp_path):
    """y = x0 + x1 on [0, 1]^2 with the unsafe region y >= 1.5."""
    model = _affine_onnx(tmp_path / "sum.onnx", [[1.0, 1.0]], [0.0])
    spec = _spec_v2(tmp_path / "sum.vnnlib", 2, 1,
                    ["(>= X[0,0] 0.0)", "(<= X[0,0] 1.0)", "(>= X[0,1] 0.0)", "(<= X[0,1] 1.0)", "(>= Y[0,0] 1.5)"])
    return model, spec


def test_a_counterexample_is_accepted(sum_instance):
    assert witness.check_witness(*sum_instance, _witness_v2([1.0, 0.75], [1.75])) == ("yes", "")


def test_the_written_outputs_are_ignored_and_the_replay_decides(sum_instance):
    """The point (0.25, 0.25) replays to 0.5, which is safe, whatever output the witness claims,
    and a true counterexample is accepted with a wrong written output. Catches a check that
    trusts the outputs of the tool it checks."""
    assert witness.check_witness(*sum_instance, _witness_v2([0.25, 0.25], [1.75]))[0] == "no"
    assert witness.check_witness(*sum_instance, _witness_v2([1.0, 0.75], [0.0]))[0] == "yes"


def test_an_input_outside_the_box_is_rejected(sum_instance):
    assert witness.check_witness(*sum_instance, _witness_v2([1.25, 0.75], [2.0]))[0] == "no"


@pytest.mark.parametrize("text, why", [
    ("X float32 [1,2]\n1.0\n0.75\n", "the output tensor is missing"),
    ("Y float32 [1,1]\n1.75\nX float32 [1,2]\n1.0\n0.75\n", "the tensors are not in declaration order"),
    ("X float32 [2]\n1.0\n0.75\nY float32 [1,1]\n1.75\n", "the shape is not the declared one"),
    ("X float32 [1,2]\n1.0\nY float32 [1,1]\n1.75\n", "a value is missing"),
    ("X float32 [1,2]\n1.0\nzero\nY float32 [1,1]\n1.75\n", "a value is not a number"),
    ("", "the witness is empty"),
])
def test_a_malformed_witness_is_rejected(sum_instance, text, why):
    word, note = witness.check_witness(*sum_instance, text)
    assert word == "no" and note.startswith("malformed witness"), why


def test_tensors_out_of_declaration_order_are_malformed_also_when_their_shapes_agree(tmp_path):
    """The identity with X and Y of one shape, and a witness that writes Y before X. Catches a
    check that pairs the blocks with the declarations by position alone and so replays the
    written output as the input."""
    model = _affine_onnx(tmp_path / "id.onnx", [[1.0]], [0.0])
    spec = _spec_v2(tmp_path / "id.vnnlib", 1, 1, ["(>= X[0,0] 0.0)", "(<= X[0,0] 1.0)", "(>= Y[0,0] 0.5)"])
    assert witness.check_witness(model, spec, "X float32 [1,1]\n0.75\nY float32 [1,1]\n0.75\n") == ("yes", "")
    word, note = witness.check_witness(model, spec, "Y float32 [1,1]\n0.75\nX float32 [1,1]\n0.75\n")
    assert word == "no" and note.startswith("malformed witness")


def test_a_point_at_the_float32_rounding_of_a_bound_is_accepted_with_a_note(tmp_path):
    """The identity on [0.1, 0.3] with the unsafe region y >= 0.30000001: over the reals no input
    is unsafe. The float32 number nearest to 0.3 is 0.30000001192..., above 0.3 as written, and
    the model returns it. The competition's comparison rounds the bound to float32 and accepts the
    point; the check says yes and notes that the point fails on the numbers as written. The next
    float32 number above it is outside under both rules. Catches a check that calls the first point
    wrong, or that accepts it without saying so."""
    model = _affine_onnx(tmp_path / "id.onnx", [[1.0]], [0.0])
    spec = _spec_v2(tmp_path / "id.vnnlib", 1, 1, ["(>= X[0,0] 0.1)", "(<= X[0,0] 0.3)", "(>= Y[0,0] 0.30000001)"])
    assert float(np.float32(0.3)) > 0.3
    assert witness.check_witness(model, spec, _witness_v2([0.3], [0.3])) == ("yes", witness.ONLY_AT_MODEL_TYPE)
    above = float(np.nextafter(np.float32(0.3), np.float32(1.0)))
    assert witness.check_witness(model, spec, _witness_v2([above], [above]))[0] == "no"
    assert witness.check_witness(model, spec, _witness_v2([0.25], [0.25]))[0] == "no"


def test_a_point_that_only_the_numbers_as_written_accept_is_accepted_with_a_note(tmp_path):
    """The reverse disagreement. The identity on [0.1, 0.5] with the unsafe region y > 0.3: the
    input 0.3 reaches the model as the float32 number 0.30000001192..., which is above 0.3 as
    written, so the point is a counterexample of the text. Rounded to float32 the bound equals the
    output, and ``>`` fails: the competition's comparison rejects the point. The check says yes
    and names the rule that rejects. Catches a check that hides either disagreement."""
    model = _affine_onnx(tmp_path / "id.onnx", [[1.0]], [0.0])
    spec = _spec_v2(tmp_path / "id.vnnlib", 1, 1, ["(>= X[0,0] 0.1)", "(<= X[0,0] 0.5)", "(> Y[0,0] 0.3)"])
    assert witness.check_witness(model, spec, _witness_v2([0.3], [0.3])) == ("yes", witness.ONLY_AS_WRITTEN)
    assert witness.check_witness(model, spec, _witness_v2([0.4], [0.4])) == ("yes", "")


def test_a_1_0_witness_is_checked_against_a_1_0_spec(tmp_path):
    model = _affine_onnx(tmp_path / "sum.onnx", [[1.0, 1.0]], [0.0])
    spec = str(tmp_path / "sum.vnnlib")
    with open(spec, "w") as f:
        f.write("(declare-const X_0 Real)\n(declare-const X_1 Real)\n(declare-const Y_0 Real)\n"
                "(assert (>= X_0 0.0))\n(assert (<= X_0 1.0))\n(assert (>= X_1 0.0))\n(assert (<= X_1 1.0))\n"
                "(assert (>= Y_0 1.5))\n")
    assert witness.check_witness(model, spec, "((X_0 1.0)\n (X_1 0.75)\n (Y_0 1.75))\n") == ("yes", "")
    assert witness.check_witness(model, spec, "((X_0 0.25)\n (X_1 0.25)\n (Y_0 1.75))\n")[0] == "no"
    assert witness.check_witness(model, spec, "((X_0 1.0)\n (X_2 0.75))\n")[0] == "no"


def test_what_the_check_cannot_judge_is_left_unchecked(sum_instance):
    """Two networks, or a witness in the format of the other VNN-LIB version: the check claims
    nothing. Catches a guess reported as yes or no."""
    model, spec = sum_instance
    assert witness.check_witness("[('f', 'onnx/f.onnx'), ('g', 'onnx/g.onnx')]", spec, "")[0] == "unchecked"
    assert witness.check_witness(model, spec, "((X_0 1.0)\n (X_1 0.75))\n")[0] == "unchecked"
    assert witness.check_witness(model + ".missing", spec, _witness_v2([1.0, 0.75], [1.75]))[0] == "unchecked"


# --------------------------------------------------------------------------- #
# The comparison of two runs
# --------------------------------------------------------------------------- #
def _run_rows(*rows):
    """Rows as ``compare.load`` returns them, from tuples (name, result, seconds[, witness_ok[, note]])."""
    out = {}
    for name, result, seconds, *witness_columns in rows:
        ok, note = (witness_columns + ["", ""])[:2]
        out["bench", f"onnx/{name}.onnx", f"vnnlib/{name}.vnnlib"] = {
            "result": result, "seconds": str(seconds), "witness_ok": ok, "witness_note": note}
    return out


def test_every_kind_of_difference_is_reported_in_its_class():
    """One instance per class: a flip, a lost and a newly solved instance, a change between two
    undecided words, a time that moved, and an instance on one side only. Catches a flip counted
    as an ordinary change, and a lost instance hidden among the timeouts."""
    baseline = _run_rows(("flip", "sat", 1), ("lost", "unsat", 1), ("new", "timeout", 120), ("noise", "unknown", 100),
                         ("same", "unsat", 10.0), ("slower", "sat", 10.0), ("gone", "sat", 1))
    now = _run_rows(("flip", "unsat", 1), ("lost", "timeout", 120), ("new", "sat", 5, "yes"),
                    ("noise", "timeout", 120), ("same", "unsat", 11.0), ("slower", "sat", 20.0, "yes"),
                    ("added", "unknown", 1))
    c = compare.compare(now, baseline)
    names = lambda items: [key[1][5:-5] for key, *_ in items]
    assert names(c.flips) == ["flip"] and names(c.lost) == ["lost"] and names(c.newly_solved) == ["new"]
    assert names(c.undecided_changes) == ["noise"] and names(c.time_gaps) == ["slower"]
    assert [k[1] for k in c.only_in_run] == ["onnx/added.onnx"] and [k[1] for k in c.only_in_baseline] == ["onnx/gone.onnx"]
    assert sorted(c.time_ratios) == [1.1, 2.0]
    assert c.wrong
    report = compare.render(c, with_baseline=True)
    assert "FLIPS between sat and unsat (one of the two is wrong): 1" in report
    assert "bench | flip.onnx | flip.vnnlib: baseline sat, run unsat" in report


def test_two_equal_runs_differ_in_nothing():
    rows = _run_rows(("a", "sat", 3.0, "yes"), ("b", "unsat", 4.0), ("c", "timeout", 120.0))
    c = compare.compare(rows, rows)
    assert not c.wrong and c.time_ratios == [1.0, 1.0]
    assert not (c.flips or c.lost or c.newly_solved or c.undecided_changes or c.time_gaps
                or c.only_in_run or c.only_in_baseline or c.rejected_witnesses)


def test_a_rejected_witness_is_wrong_with_or_without_a_baseline():
    rows = _run_rows(("bad", "sat", 1, "no", "the assertions do not hold"), ("good", "sat", 1, "yes"),
                     ("edge", "sat", 1, "yes", witness.ONLY_AT_MODEL_TYPE), ("unjudged", "sat", 1, ""))
    for baseline in (None, rows):
        c = compare.compare(rows, baseline)
        assert [key[1] for key, _ in c.rejected_witnesses] == ["onnx/bad.onnx"] and c.wrong
        assert c.noted_witnesses == [(("bench", "onnx/edge.onnx", "vnnlib/edge.vnnlib"), witness.ONLY_AT_MODEL_TYPE)]


def test_the_exit_code_is_1_only_when_something_is_wrong(tmp_path, capsys):
    def folder(name, rows):
        os.makedirs(tmp_path / name)
        with open(tmp_path / name / "results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=run.RESULT_COLUMNS, restval="")
            writer.writeheader()
            for (benchmark, onnx_cell, vnnlib_cell), row in rows.items():
                writer.writerow(dict(row, benchmark=benchmark, onnx=onnx_cell, vnnlib=vnnlib_cell))
        return str(tmp_path / name)

    base = folder("base", _run_rows(("a", "sat", 1, "yes"), ("b", "unknown", 5)))
    better = folder("better", _run_rows(("a", "sat", 1, "yes"), ("b", "unsat", 5)))
    flipped = folder("flipped", _run_rows(("a", "unsat", 1), ("b", "unknown", 5)))
    assert compare.main([better, "--baseline", base]) == 0
    assert "newly solved (decided in the run, not in the baseline): 1" in capsys.readouterr().out
    assert compare.main([flipped, "--baseline", base]) == 1
    assert compare.main([base]) == 0


# --------------------------------------------------------------------------- #
# Reference answers and plots
# --------------------------------------------------------------------------- #
def _tools_dir(tmp_path, answers):
    """A folder of published results: `answers[tool]` is a list of (name, result word, seconds),
    written as the competition writes them, under another checkout and compressed names."""
    for tool, rows in answers.items():
        (tmp_path / "tools" / tool).mkdir(parents=True)
        with open(tmp_path / "tools" / tool / "bench.csv", "w") as f:
            for name, word, seconds in rows:
                f.write(f"bench,vnncomp2025_benchmarks/benchmarks/bench/onnx/{name}.onnx.gz,"
                        f"vnncomp2025_benchmarks/benchmarks/bench/vnnlib/{name}.vnnlib.gz,1.0,{word},{seconds}\n")
    return str(tmp_path / "tools")


def test_the_reference_answer_is_the_majority_of_the_decided_answers(tmp_path):
    """API unit test of `reference/build.py`. Four tools on four instances: three against one is
    the majority, two against two is contested, an instance that only timed out gets no row, and
    one decided answer is enough. Catches a tie counted for one side, and an undecided word
    counted as a vote."""
    tools = _tools_dir(tmp_path, {
        "alpha_beta_crown": [("a", "sat", 1), ("b", "sat", 1), ("c", "timeout", 9), ("d", "holds", 2)],
        "neuralsat": [("a", "sat", 1), ("b", "unsat", 1), ("c", "unknown", 9)],
        "nnenum": [("a", "violated", 1), ("b", "unsat", 1), ("c", "timeout", 9)],
        "pyrat": [("a", "unsat", 1), ("b", "sat", 1), ("c", "error", 9)]})
    out = str(tmp_path / "reference.csv")
    assert reference.main([tools, "--out", out]) == 0
    assert compare.load_reference(out) == {
        ("bench", "a.onnx", "a.vnnlib"): "sat", ("bench", "b.onnx", "b.vnnlib"): "contested",
        ("bench", "d.onnx", "d.vnnlib"): "unsat"}


def test_a_result_that_the_reference_contradicts_is_wrong():
    """API unit test of `compare(reference=...)`. The run decides `a` against the reference and
    `b` with it; `c` is contested there, `d` is not decided here and `e` has no reference
    answer. Only `a` is contradicted. Catches a contested or missing answer counted as a
    contradiction, and a contradiction that does not make the comparison wrong."""
    now = _run_rows(("a", "unsat", 1), ("b", "sat", 1, "yes"), ("c", "sat", 1, "yes"), ("d", "timeout", 9),
                    ("e", "unsat", 1))
    answers = {("bench", f"{name}.onnx", f"{name}.vnnlib"): answer
               for name, answer in (("a", "sat"), ("b", "sat"), ("c", "contested"), ("d", "sat"))}
    c = compare.compare(now, reference=answers)
    assert c.contradicted == [(("bench", "onnx/a.onnx", "vnnlib/a.vnnlib"), "sat", "unsat")]
    assert c.with_reference == 3 and c.wrong
    assert not compare.compare(now).wrong


def test_the_plots_and_the_summary_are_written(tmp_path):
    """API unit test of `plot.py`. A run of four instances, one of them contradicted by the
    reference, beside one published tool: the overall plot and the benchmark's plot are written,
    and the summary counts the contradicted result as wrong and not as solved. Catches a wrong
    result drawn as a solved instance."""
    tools = _tools_dir(tmp_path, {"alpha_beta_crown": [("a", "sat", 3), ("b", "sat", 4), ("d", "unsat", 5)]})
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with open(run_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=run.RESULT_COLUMNS, restval="", lineterminator="\n")
        writer.writeheader()
        for key, row in _run_rows(("a", "unsat", 1), ("b", "sat", 2, "yes"), ("c", "unsat", 3),
                                  ("d", "timeout", 9)).items():
            writer.writerow(dict(row, benchmark=key[0], onnx=key[1], vnnlib=key[2]))
    answers = tmp_path / "reference.csv"
    answers.write_text("benchmark,onnx,vnnlib,answer,sat,unsat\nbench,a.onnx,a.vnnlib,sat,3,1\n")
    out = tmp_path / "out"
    assert plot.main([str(run_dir), "--reference", str(answers), "--reference-times", tools,
                      "--out", str(out)]) == 0
    assert sorted(os.listdir(out / "plots")) == ["cactus_bench.png", "cactus_overall.png"]
    total = _rows(str(out / "summary.csv"))[-1]
    assert (total["benchmark"], total["instances"], total["wrong"]) == ("all", "4", "1")
    assert (total["solved by n2v"], total["solved by alpha_beta_crown"]) == ("2", "3")


# --------------------------------------------------------------------------- #
# End to end, through the competition runner
# --------------------------------------------------------------------------- #
def test_a_run_through_the_real_runner_decides_and_checks_a_witness(tmp_path):
    """Two instances of y = x0 + x1 on [0, 1]^2 in a made-up benchmark folder: the unsafe region
    y >= 1.5 is reached (sat, and the witness check accepts the runner's witness), the unsafe region
    y >= 2.5 is not (unsat). Each row names the stage that decided it. Catches a driver that no longer
    starts the runner, reads its result file or its record wrongly, or hands the wrong files to the
    witness check."""
    folder = tmp_path / "bench" / "benchmarks" / "test" / "2.0"
    os.makedirs(folder / "onnx")
    os.makedirs(folder / "vnnlib")
    _affine_onnx(folder / "onnx" / "sum.onnx", [[1.0, 1.0]], [0.0])
    box = ["(>= X[0,0] 0.0)", "(<= X[0,0] 1.0)", "(>= X[0,1] 0.0)", "(<= X[0,1] 1.0)"]
    _spec_v2(folder / "vnnlib" / "reached.vnnlib", 2, 1, box + ["(>= Y[0,0] 1.5)"])
    _spec_v2(folder / "vnnlib" / "safe.vnnlib", 2, 1, box + ["(>= Y[0,0] 2.5)"])
    with open(folder / "instances.csv", "w") as f:
        f.write("onnx/sum.onnx,vnnlib/reached.vnnlib,60\nonnx/sum.onnx,vnnlib/safe.vnnlib,60\n")
    out = str(tmp_path / "out")
    run.main(["--bench-root", str(tmp_path / "bench"), "--benchmarks", "test", "--concurrency", "2",
              "--workers", "1", "--out", out])
    by_spec = {r["vnnlib"]: r for r in _rows(os.path.join(out, "results.csv"))}
    assert by_spec["vnnlib/reached.vnnlib"]["result"] == "sat"
    assert by_spec["vnnlib/reached.vnnlib"]["witness_ok"] == "yes"
    assert by_spec["vnnlib/safe.vnnlib"]["result"] == "unsat"
    assert by_spec["vnnlib/reached.vnnlib"]["decided_by"] == "falsify"
    assert by_spec["vnnlib/safe.vnnlib"]["decided_by"] == "input splits"
    assert len(os.listdir(os.path.join(out, "counterexamples"))) == 1
    assert compare.main([out]) == 0
