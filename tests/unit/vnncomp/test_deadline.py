"""The process that keeps the time limit of an instance.

The limit covers the whole program: loading the libraries, and steps that no
alarm interrupts because they run in native code. The tests with a small
script replace the verification by such a step, so they need no network and no
torch. The last two run the real runner.
"""

import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

VNNCOMP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "vnncomp"))
sys.path.insert(0, VNNCOMP)
import deadline  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")

# native code that keeps Python's lock, so no signal handler runs
STUCK = "import ctypes; ctypes.PyDLL(None).sleep(30)"
START = f"import sys\nsys.path.insert(0, {VNNCOMP!r})\nimport deadline\ndeadline.supervise(sys.argv[1:])\n"


def run(tmp_path, work, timeout, *more):
    """The program `work` behind the supervisor: exit code, seconds, output, results file or None."""
    script, results = tmp_path / "script.py", tmp_path / "results.txt"
    script.write_text(f"{START}results = sys.argv[4]\n{work}\n")
    start = time.monotonic()
    done = subprocess.run([sys.executable, str(script), "category", "model.onnx", "spec.vnnlib", str(results),
                           str(timeout), *more], capture_output=True, text=True, timeout=60)
    written = results.read_text() if results.exists() else None
    return done.returncode, time.monotonic() - start, done.stdout, written


def test_a_step_that_no_alarm_interrupts_ends_before_the_limit(tmp_path):
    log = tmp_path / "log.json"
    code, seconds, out, written = run(tmp_path, STUCK, 2, "--log", str(log))
    assert (code, out.strip(), written) == (0, "timeout", "timeout")
    assert seconds < 10   # the step takes 30 s
    record = json.loads(log.read_text())
    assert (record["result"], record["decided_by"], record["stages"]) == ("timeout", "", [])
    assert 1.5 < record["seconds"] < 2.0 and seconds > record["seconds"] and "time limit" in record["reason"]


def test_an_answer_in_time_stays_as_it_is(tmp_path):
    code, seconds, out, written = run(tmp_path, "open(results, 'w').write('unsat'); print('unsat')", 20)
    assert (code, out.strip(), written) == (0, "unsat", "unsat")
    assert seconds < 5


@pytest.mark.parametrize("work,code", [("sys.exit(3)", 3), ("import os; os.kill(os.getpid(), 9)", 128 + 9)],
                         ids=["exit", "killed"])
def test_an_end_without_an_answer_is_not_called_a_timeout(tmp_path, work, code):
    """A crash and the system's memory killer must not look like a time limit."""
    assert run(tmp_path, work, 20)[::2] == (code, "") and not (tmp_path / "results.txt").exists()


def test_a_half_written_answer_is_replaced_at_the_limit(tmp_path):
    work = "f = open(results, 'w'); f.write('sat\\n((X_0 0.'); f.flush(); " + STUCK
    assert run(tmp_path, work, 1)[3] == "timeout"


def test_leaving_skips_the_slow_end_of_the_libraries(tmp_path):
    """An answer that is written must not be lost because Python still tidies up at the limit."""
    work = ("import atexit, time; atexit.register(time.sleep, 30); open(results, 'w').write('unsat'); "
            "print('unsat'); deadline.leave(4)")
    code, seconds, out, written = run(tmp_path, work, 20)
    assert (code, out.strip(), written) == (4, "unsat", "unsat") and seconds < 5


@pytest.mark.parametrize("end", ["sys.exit(0)", STUCK], ids=["ended", "killed"])
def test_temporary_files_of_the_work_are_removed(tmp_path, monkeypatch, end):
    """The unpacked copy of a compressed network can have gigabytes."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    where = tmp_path / "where"
    work = f"import tempfile; name = tempfile.mkstemp()[1]; open({str(where)!r}, 'w').write(name); {end}"
    run(tmp_path, work, 1)
    assert where.read_text().startswith(str(scratch))
    assert list(scratch.iterdir()) == []


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")
def test_the_work_ends_with_its_supervisor(tmp_path):
    """The harness may kill only the process that it started."""
    script, pid = tmp_path / "script.py", tmp_path / "pid"
    script.write_text(f"{START}import os, time\nname = {str(pid)!r}\nopen(name + '.new', 'w').write(str(os.getpid()))\n"
                      "os.rename(name + '.new', name)\ntime.sleep(30)\n")
    p = subprocess.Popen([sys.executable, str(script), "c", "o", "v", str(tmp_path / "r"), "30"],
                         env=dict(os.environ, TMPDIR=str(tmp_path)))
    while not pid.exists():
        time.sleep(0.01)
    worker = int(pid.read_text())
    assert worker != p.pid
    p.send_signal(signal.SIGKILL)
    p.wait()
    for _ in range(300):
        try:
            state = pathlib.Path(f"/proc/{worker}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            state = "gone"
        if state in ("gone", "Z"):
            return
        time.sleep(0.01)
    pytest.fail(f"the work still runs, state {state}")


@pytest.mark.parametrize("argv", [[], ["c", "o", "v", "r"], ["c", "o", "v", "r", "soon"]],
                         ids=["none", "four", "no-number"])
def test_wrong_arguments_are_left_to_the_program(monkeypatch, argv):
    monkeypatch.setattr(os, "fork", lambda: pytest.fail("forked"))
    deadline.supervise(argv)


@pytest.mark.parametrize("at", [0, 2, 5])
def test_the_log_option_may_stand_anywhere(at):
    plain = ["c", "o", "v", "r", "60"]
    assert deadline.arguments(plain[:at] + ["--log", "file"] + plain[at:]) == (plain, "file")
    assert deadline.arguments(plain) == (plain, None)


@pytest.mark.parametrize("timeout,left", [(100, 88.5), (10, -1.5), (5, -5.75)])
def test_time_for_the_work(monkeypatch, timeout, left):
    """10 s are gone. The kill comes 1 s before the limit, or a tenth of a short one; the work ends before that."""
    monkeypatch.setattr(time, "monotonic", lambda: 1010.0)
    assert deadline.time_left(timeout, 1000.0) == pytest.approx(left)


RUNNER = os.path.join(VNNCOMP, "vnncomp_runner.py")


def instance(tmp_path):
    """y = x on [0, 1], unsafe y >= 2: proved without a search."""
    import onnx
    from onnx import TensorProto, helper
    value = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1])  # noqa: E731
    graph = helper.make_graph([helper.make_node("Relu", ["X"], ["Y"])], "g", [value("X")], [value("Y")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(tmp_path / "model.onnx"))
    (tmp_path / "spec.vnnlib").write_text("(declare-const X_0 Real)\n(declare-const Y_0 Real)\n"
                                          "(assert (>= X_0 0.0))\n(assert (<= X_0 1.0))\n(assert (>= Y_0 2.0))\n")
    return [sys.executable, RUNNER, "demo", *(str(tmp_path / f) for f in ("model.onnx", "spec.vnnlib", "out.txt"))]


def test_loading_the_libraries_counts(tmp_path):
    """The libraries take longer than 0.3 s, so no answer is possible, and the program does not wait for them."""
    log = tmp_path / "log.json"
    done = subprocess.run(instance(tmp_path) + ["0.3", "--log", str(log)], capture_output=True, text=True, timeout=120)
    record = json.loads(log.read_text())
    assert record["seconds"] < 0.6 and "no alarm" in record["reason"]
    assert (done.returncode, done.stdout.strip(), (tmp_path / "out.txt").read_text()) == (0, "timeout", "timeout")


def test_the_runner_answers_and_records_the_whole_time(tmp_path):
    log, start = tmp_path / "log.json", time.monotonic()
    done = subprocess.run(instance(tmp_path) + ["100", "--log", str(log)], capture_output=True, text=True, timeout=120)
    whole, record = time.monotonic() - start, json.loads(log.read_text())
    answer = (done.returncode, done.stdout.strip(), (tmp_path / "out.txt").read_text())
    assert answer == (0, "unsat", "unsat"), done.stderr[-2000:]
    assert record["result"] == "unsat" and whole - 1.0 < record["seconds"] <= whole
