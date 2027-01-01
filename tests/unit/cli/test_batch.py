"""`n2v batch`: the list of questions, one process per question, the table of results and a run that goes on.

The questions run in processes of a fork server, which has never used torch's thread pool. The processes that hang,
crash or take too much memory are stubs in place of `n2v.verify`.
"""

import csv
import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import n2v
from n2v.cli import batch, vnnlib_cli
from n2v.cli._question import ask
from n2v.cli.batch import Question, read_questions
from n2v.cli.settings import UsageError

# A child process imports the stubs under this name. It gets sys.path from here.
sys.path.append(str(Path(__file__).parent))
import batch_stubs  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "darwin", reason="macOS can stop a process that was started by fork")

REPO = Path(__file__).resolve().parents[3]
LINUX = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")


# y = (relu(x0 - x1), relu(x0 + x1)) on x in [0, 1]^2, so y1 is at most 2.
def _property(limit):
    return f"""(declare-const X_0 Real) (declare-const X_1 Real) (declare-const Y_0 Real) (declare-const Y_1 Real)
(assert (>= X_0 0.0)) (assert (<= X_0 1.0)) (assert (>= X_1 0.0)) (assert (<= X_1 1.0))
(assert (>= Y_1 {limit}))
"""


@pytest.fixture
def folder(tmp_path, relu_net):
    """A folder like one of the competition: onnx/, vnnlib/ and instances.csv with three questions."""
    (tmp_path / "onnx").mkdir()
    (tmp_path / "vnnlib").mkdir()
    shutil.move(relu_net, tmp_path / "onnx" / "net.onnx")
    for name, limit in (("holds", 2.5), ("violated", 1.0), ("edge", 1.9)):
        (tmp_path / "vnnlib" / f"{name}.vnnlib").write_text(_property(limit))
    (tmp_path / "instances.csv").write_text("onnx/net.onnx,vnnlib/holds.vnnlib,30\n"
                                            "onnx/net.onnx,./vnnlib/violated.vnnlib,30.0\n\n"
                                            "onnx/net.onnx,vnnlib/edge.vnnlib,30\n")
    return tmp_path


def _rows(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


# ---------------------------------------------------------------------------
# The list
# ---------------------------------------------------------------------------

def test_the_list_of_the_competition(folder):
    first, second, third = read_questions(str(folder / "instances.csv"))
    assert first == Question("onnx/net.onnx", "vnnlib/holds.vnnlib", 30.0, str(folder / "onnx" / "net.onnx"),
                             str(folder / "vnnlib" / "holds.vnnlib"))
    assert (second.vnnlib, second.timeout) == ("./vnnlib/violated.vnnlib", 30.0)
    assert third.vnnlib == "vnnlib/edge.vnnlib"


def test_two_networks_and_a_row_without_a_limit(folder):
    (folder / "instances.csv").write_text(
        "\"[('f', 'onnx/net.onnx'), ('g', 'onnx/net.onnx')]\",vnnlib/holds.vnnlib,7\n"
        "onnx/net.onnx,vnnlib/edge.vnnlib\n")
    both, one = read_questions(str(folder / "instances.csv"))
    net = str(folder / "onnx" / "net.onnx")
    assert both.network == {"f": net, "g": net} and both.onnx.startswith("[('f'") and one.timeout is None


def test_a_question_that_is_there_twice_runs_once(folder):
    # The list of sat_relu in VNN-COMP 2026 holds two questions twice.
    text = (folder / "instances.csv").read_text()
    (folder / "instances.csv").write_text(text + "onnx/net.onnx,vnnlib/holds.vnnlib,30\n")
    assert [q.vnnlib for q in read_questions(str(folder / "instances.csv"))] == [
        "vnnlib/holds.vnnlib", "./vnnlib/violated.vnnlib", "vnnlib/edge.vnnlib"]


def test_a_file_that_is_there_only_with_gz(folder):
    plain = folder / "vnnlib" / "holds.vnnlib"
    with gzip.open(str(plain) + ".gz", "wb") as file:
        file.write(plain.read_bytes())
    plain.unlink()
    question = read_questions(str(folder / "instances.csv"))[0]
    assert question.property == str(plain) + ".gz" and question.vnnlib == "vnnlib/holds.vnnlib"


@pytest.mark.parametrize("text, words", [
    ("", "no question"), ("a.onnx\n", "line 1"), ("onnx/net.onnx,vnnlib/holds.vnnlib,30,9\n", "line 1"),
    ("onnx/net.onnx,vnnlib/holds.vnnlib,30\nonnx/none.onnx,vnnlib/holds.vnnlib,30\n", "line 2.*none.onnx"),
    ("onnx/net.onnx,vnnlib/none.vnnlib,30\n", "none.vnnlib"), ("onnx/net.onnx,vnnlib/holds.vnnlib,soon\n", "soon"),
    ("onnx/net.onnx,vnnlib/holds.vnnlib,0\n", "'0'"), ("onnx/net.onnx,vnnlib/holds.vnnlib,inf\n", "'inf'"),
    ("\"[('f', 3)]\",vnnlib/holds.vnnlib,3\n", "line 1"), ("\"[__import__('os')]\",vnnlib/holds.vnnlib,3\n", "line 1"),
    ("\"[('f', 'onnx/net.onnx'), ('f', 'onnx/net.onnx')]\",vnnlib/holds.vnnlib,3\n", "twice"),
    ("onnx/net.onnx,vnnlib/holds.vnnlib,30\nonnx/net.onnx,vnnlib/holds.vnnlib,40\n", "line 2.*line 1")])
def test_a_wrong_list_is_refused_with_its_line(text, words, folder):
    (folder / "instances.csv").write_text(text)
    with pytest.raises(UsageError, match=words):
        read_questions(str(folder / "instances.csv"))


# ---------------------------------------------------------------------------
# Real runs
# ---------------------------------------------------------------------------

def test_an_input_fixed_at_a_decimal_is_rounded_like_the_checker_of_the_competition(folder):
    """No number of 32 bits is 0.1, so no input of the network lies in the box as it is written."""
    text = _property(1.0).replace("(assert (>= X_0 0.0)) (assert (<= X_0 1.0))", "(assert (= X_0 0.1))")
    assert "(assert (= X_0 0.1))" in text
    (folder / "vnnlib" / "fixed.vnnlib").write_text(text)
    (folder / "instances.csv").write_text("onnx/net.onnx,vnnlib/fixed.vnnlib,30\n")
    (folder / "written.toml").write_text('counterexample_box = "as_written"\n')
    verdicts = {}
    for name, flags in (("rounded", []), ("written", ["--config", str(folder / "written.toml")])):
        out = folder / f"{name}.csv"
        vnnlib_cli.main(["batch", str(folder / "instances.csv"), "--out", str(out), "--workers", "1", *flags])
        (row,) = _rows(out)
        verdicts[name] = row["verdict"]
    assert verdicts == {"rounded": "sat", "written": "unknown"}


def test_a_run_writes_one_row_per_question_with_its_settings(folder, capfd):
    out = folder / "results.csv"
    assert vnnlib_cli.main(["batch", str(folder / "instances.csv"), "--out", str(out), "--jobs", "2",
                            "--workers", "1"]) == 0
    rows = {row["vnnlib"]: row for row in _rows(out)}
    assert {name: row["verdict"] for name, row in rows.items()} == {
        "vnnlib/holds.vnnlib": "unsat", "./vnnlib/violated.vnnlib": "sat", "vnnlib/edge.vnnlib": "sat"}
    assert rows["vnnlib/holds.vnnlib"]["method"] == "split" and rows["./vnnlib/violated.vnnlib"]["method"] == "falsify"
    assert all(0 < float(row["seconds"]) < 30 and row["repeat"] == "0" for row in rows.values())
    assert rows["vnnlib/holds.vnnlib"]["counterexample"] == ""
    with np.load(folder / rows["./vnnlib/violated.vnnlib"]["counterexample"], allow_pickle=False) as found:
        assert found["x"].shape == (2,) and found["y"][1] >= 1.0
        assert np.allclose(found["y"], [max(found["x"][0] - found["x"][1], 0), found["x"].sum()], atol=1e-6)
    settings = json.loads((folder / "results.settings.json").read_text())
    assert [list(m)[0] if isinstance(m, dict) else m for m in settings["verify"]["methods"]] == [
        "falsify", "split", "backward", "approx", "exact"] and settings["n2v"]["version"]
    assert settings["verify"]["counterexample_box"] == "input_type"
    printed = capfd.readouterr().out
    assert "3 questions" in printed and "2 sat" in printed and "1 unsat" in printed and "results.csv" in printed


def test_repeats_have_their_own_seeds_and_a_file_sets_the_methods(folder):
    (folder / "run.toml").write_text('repeat = 3\nseed = 5\n'
                                     'methods = [{falsify = {method = "random", n_samples = 1}}]\n')
    (folder / "instances.csv").write_text("onnx/net.onnx,vnnlib/violated.vnnlib,30\n")
    out = folder / "results.csv"
    batch.main([str(folder / "instances.csv"), "--out", str(out), "--config", str(folder / "run.toml"), "--jobs", "1"])
    rows = _rows(out)
    assert [row["repeat"] for row in rows] == ["0", "1", "2"] and {row["method"] for row in rows} <= {"falsify", ""}
    points = [tuple(np.load(folder / row["counterexample"])["x"]) for row in rows if row["counterexample"]]
    assert len(set(points)) == len(points), "one random sample per run, so equal points mean equal seeds"


# ---------------------------------------------------------------------------
# Processes that do not answer
# ---------------------------------------------------------------------------

def _questions(tmp_path, *names, timeout=60.0):
    return [Question("net", name, timeout, str(tmp_path / "net"), name) for name in names]


def _gone(pids, within=10.0):
    """Whether all processes end in this time. A killed one still exists for a moment."""
    def alive(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False
    until = time.monotonic() + within
    while any(map(alive, pids)) and time.monotonic() < until:
        time.sleep(0.05)
    return not any(map(alive, pids))


def _run(tmp_path, questions, ask, **options):
    out = tmp_path / "out.csv"
    code = batch.run(questions, str(out), {}, ask=ask, **{"jobs": 2, "workers": 1, "grace": 0.3, **options})
    return code, _rows(out)


@LINUX
def test_a_question_that_hangs_is_stopped_with_everything_it_started(tmp_path):
    began = time.monotonic()
    code, rows = _run(tmp_path, _questions(tmp_path, "a", "b", timeout=1.5), batch_stubs.hangs)
    assert [row["verdict"] for row in rows] == ["timed-out", "timed-out"] and time.monotonic() - began < 30
    pids = [int(p) for name in "ab" for p in (tmp_path / f"net.{name}.pid").read_text().split()]
    assert len(pids) == 4 and _gone(pids)
    assert code == 0


def test_an_answer_after_the_limit_does_not_count(tmp_path):
    _, rows = _run(tmp_path, _questions(tmp_path, "a", timeout=1.0), batch_stubs.is_late, grace=20.0)
    assert rows[0]["verdict"] == "timed-out" and float(rows[0]["seconds"]) >= 1.5


def test_an_answer_counts_from_the_moment_when_it_was_there(tmp_path, monkeypatch):
    """The command may be busy with another question when an answer comes."""
    read = batch._Running.result

    def busy(self, grace, memory):
        if not self.seconds() > 2.5:
            return None
        return read(self, grace, memory)
    monkeypatch.setattr(batch._Running, "result", busy)
    _, rows = _run(tmp_path, _questions(tmp_path, "a", timeout=2.0), batch_stubs.answers, grace=20.0)
    assert rows[0]["verdict"] == "unsat" and float(rows[0]["seconds"]) < 2.0


@LINUX
def test_a_crash_that_leaves_a_helper_is_an_error(tmp_path):
    began = time.monotonic()
    code, rows = _run(tmp_path, _questions(tmp_path, "a", timeout=None), batch_stubs.dies_and_leaves_a_helper)
    assert rows[0]["verdict"] == "error" and "signal 11" in rows[0]["note"] and code == 1
    assert time.monotonic() - began < 30


@pytest.mark.parametrize("limit", [1e-6, 0.3])
def test_the_note_of_a_stopped_question_is_that_of_verify(limit):
    """A limit that ends the loading of the files, and one that ends the exact method."""
    data = REPO / "examples" / "tutorial" / "data" / "acasxu"
    question = Question("", "", limit, str(data / "ACASXU_run2a_1_5_batch_2000.onnx"), str(data / "prop_3.vnnlib"))
    with n2v.config_context():            # the child process sets the number of workers for itself
        verdict, method, note, found = ask(question, {"methods": ("exact",), "timeout": limit}, 1)
    assert (verdict, method, found) == ("timed-out", "", None) and note.startswith("the time limit of")


def test_a_crash_and_an_exception_are_errors_of_one_question(tmp_path):
    code, rows = _run(tmp_path, _questions(tmp_path, "a", "b"), batch_stubs.dies)
    assert [row["verdict"] for row in rows] == ["error", "error"] and "signal 11" in rows[0]["note"] and code == 1
    (tmp_path / "out.csv").unlink()
    code, rows = _run(tmp_path, _questions(tmp_path, "a"), batch_stubs.raises)
    assert rows[0]["verdict"] == "error" and code == 1
    assert rows[0]["note"] == "RuntimeError: no such layer, \"X\"", "one line, so that the table stays readable"


@LINUX
@pytest.mark.parametrize("work", [batch_stubs.eats, batch_stubs.eats_in_a_child])
def test_a_question_over_the_memory_limit_is_stopped(work, tmp_path):
    """The memory of the worker processes counts as well."""
    _, rows = _run(tmp_path, _questions(tmp_path, "a", timeout=40.0), work, memory=1.0)
    assert rows[0]["verdict"] == "memory" and "1 GiB" in rows[0]["note"]


def test_a_failed_allocation_is_the_verdict_memory(tmp_path):
    _, rows = _run(tmp_path, _questions(tmp_path, "a"), batch_stubs.cannot_allocate)
    assert rows[0]["verdict"] == "memory"


# ---------------------------------------------------------------------------
# A run that goes on
# ---------------------------------------------------------------------------

def test_a_second_run_does_only_what_is_missing(tmp_path):
    _, rows = _run(tmp_path, _questions(tmp_path, "a", "b"), batch_stubs.raises)
    _, rows = _run(tmp_path, _questions(tmp_path, "a", "b", "c"), batch_stubs.answers)
    assert sorted((row["vnnlib"], row["verdict"]) for row in rows) == [("a", "error"), ("b", "error"), ("c", "unsat")]


def test_a_question_that_runs_again_leaves_the_counterexamples_of_the_others(tmp_path):
    """A user deletes one row to run its question again."""
    _, rows = _run(tmp_path, _questions(tmp_path, "a", "b", "c"), batch_stubs.finds, jobs=1)
    lines = (tmp_path / "out.csv").read_text().splitlines(keepends=True)
    (tmp_path / "out.csv").write_text("".join(line for line in lines if ",b," not in line))
    _, rows = _run(tmp_path, _questions(tmp_path, "a", "b", "c"), batch_stubs.finds, jobs=1)
    assert sorted(row["vnnlib"] for row in rows) == ["a", "b", "c"]
    for row in rows:
        with np.load(tmp_path / row["counterexample"], allow_pickle=False) as found:
            assert found["x"] == [ord(row["vnnlib"])]


def test_a_row_with_another_time_limit_is_no_answer(tmp_path):
    """The limit stands in the list, or in the settings for all rows."""
    _run(tmp_path, _questions(tmp_path, "a", timeout=30.0), batch_stubs.answers)
    with pytest.raises(UsageError, match="a limit of 30 and now 60"):
        _run(tmp_path, _questions(tmp_path, "a", "b", timeout=60.0), batch_stubs.answers)
    with pytest.raises(UsageError, match="a limit of 30 and now none"):
        _run(tmp_path, _questions(tmp_path, "a", timeout=None), batch_stubs.answers)
    assert len(_rows(tmp_path / "out.csv")) == 1
    _, rows = _run(tmp_path, _questions(tmp_path, "a", "b", timeout=30.0), batch_stubs.answers)
    assert [row["timeout"] for row in rows] == ["30", "30"]


def test_a_half_written_last_row_is_done_again(tmp_path):
    _run(tmp_path, _questions(tmp_path, "a", "b"), batch_stubs.answers, jobs=1)
    text = (tmp_path / "out.csv").read_text()
    (tmp_path / "out.csv").write_text(text[:-9])
    _, rows = _run(tmp_path, _questions(tmp_path, "a", "b"), batch_stubs.answers)
    assert [(row["vnnlib"], row["verdict"], row["note"]) for row in rows] == [("a", "unsat", "a stub"),
                                                                            ("b", "unsat", "a stub")]


def test_another_computer_is_refused(tmp_path):
    """The seconds of one table have to be comparable."""
    _run(tmp_path, _questions(tmp_path, "a"), batch_stubs.answers)
    path = tmp_path / "out.settings.json"
    path.write_text(path.read_text().replace('"processor": "', '"processor": "another '))
    with pytest.raises(UsageError, match="processor"):
        _run(tmp_path, _questions(tmp_path, "a", "b"), batch_stubs.answers)


def test_other_settings_or_another_table_are_refused(tmp_path):
    _run(tmp_path, _questions(tmp_path, "a"), batch_stubs.answers)
    with pytest.raises(UsageError, match="seed"):
        batch.run(_questions(tmp_path, "a", "b"), str(tmp_path / "out.csv"), {"seed": 3}, jobs=1, workers=1,
                  ask=batch_stubs.answers)
    (tmp_path / "mine.csv").write_text("name,price\nbread,3\n")
    with pytest.raises(UsageError, match="mine.csv"):
        batch.run(_questions(tmp_path, "a"), str(tmp_path / "mine.csv"), {}, jobs=1, workers=1, ask=batch_stubs.answers)
    assert (tmp_path / "mine.csv").read_text() == "name,price\nbread,3\n"


def _command(folder, stub):
    """A process that runs the first two questions with a stub, as `n2v batch` would."""
    script = folder / "go.py"
    script.write_text(f"""
import sys
import batch_stubs
from n2v.cli import batch
if __name__ == "__main__":
    questions = batch.read_questions(sys.argv[1])[:2]
    sys.exit(batch.run(questions, sys.argv[2], {{}}, jobs=1, workers=1, ask=batch_stubs.{stub}))
""")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), str(Path(__file__).parent)]))
    return subprocess.Popen([sys.executable, str(script), str(folder / "instances.csv"), str(folder / "out.csv")],
                            env=env, stderr=subprocess.PIPE, text=True)


def test_a_process_that_has_answered_ends_by_itself(folder):
    """A process that is killed after its answer leaves its semaphores behind, and Python warns about them."""
    process = _command(folder, "answers_and_ends_slowly")
    _, errors = process.communicate(timeout=60)
    assert process.returncode == 0 and "resource_tracker" not in errors and "leaked" not in errors


@LINUX
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGKILL])
def test_a_stopped_command_leaves_no_process_and_a_table_that_can_go_on(signum, folder):
    """SIGKILL gives the command no chance to clean up, so a question also ends by itself when the command is gone."""
    process = _command(folder, "second_hangs")
    pid_file = folder / "hangs.pid"
    until = time.monotonic() + 60
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < until:
        time.sleep(0.1)
    process.send_signal(signum)
    _, errors = process.communicate(timeout=20)
    if signum == signal.SIGTERM:
        assert process.returncode == 128 + signal.SIGTERM and "goes on from here" in errors
    assert _gone([int(pid_file.read_text())])
    assert [row["verdict"] for row in _rows(folder / "out.csv")] == ["unsat"]


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arguments", [
    [], ["--jobs", "0"], ["--timeout", "0"], ["--timeout", "nan"], ["--memory", "-1"], ["--repeat", "0"],
    ["--methods", "magic"], ["--config", "none.toml"], ["--seed", "-1"]])
def test_wrong_flags_are_refused_before_the_work(arguments, folder, capsys):
    out = [] if not arguments else ["--out", str(folder / "results.csv")]
    with pytest.raises(SystemExit) as stop:
        batch.main([str(folder / "instances.csv"), *out, *arguments])
    assert stop.value.code == 2 and not (folder / "results.csv").exists() and "n2v batch" in capsys.readouterr().err


def test_a_list_is_data_and_never_code(tmp_path):
    """The network column holds a Python list. Whoever sends a list of questions must not get a program run with it."""
    mark = tmp_path / "ran"
    text = f"[('f', __import__('pathlib').Path({str(mark)!r}).touch() or 'net.onnx')]"
    with open(tmp_path / "instances.csv", "w", newline="") as file:
        csv.writer(file).writerow([text, "holds.vnnlib", "3"])
    with pytest.raises(UsageError, match="line 1"):
        read_questions(str(tmp_path / "instances.csv"))
    assert not mark.exists()
