"""The `n2v` command: its options, its output, its exit codes and its child process.

The tests in this process give the child a stub in place of the verification. A real run that is forked from here
could hang, because earlier tests have used torch's thread pool.
"""

import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
import time
import tomllib
from pathlib import Path

import pytest

import n2v
from n2v.cli import _worker, vnnlib_cli
from n2v.cli.capabilities import CAPABILITIES
from n2v.cli.spec import CLIError

REPO = Path(__file__).resolve().parents[3]
ACASXU = REPO / "examples" / "tutorial" / "data" / "acasxu"


def test_name_and_version(capsys):
    """Section 6.2. The version is the one of the package."""
    assert vnnlib_cli.main(["--name"]) == 0 and capsys.readouterr().out == vnnlib_cli.NAME + "\n"
    assert vnnlib_cli.main(["--version"]) == 0 and capsys.readouterr().out == n2v.__version__ + "\n"


def test_every_capability_of_the_standard_is_answered(capsys):
    """Section 6.4: a solver answers all of these. --onnx-operators-unsat-proofs is asked only of a solver that writes
    proofs."""
    flags = """onnx-opset-versions onnx-element-types onnx-operators vnnlib-versions hidden-node-theories
        multiple-input-output-theories multiple-network-theories multiple-node-comparison-theories
        arithmetic-complexity-theories optimised-disjunctive-reasoning serialise-assignments unsat-proofs""".split()
    assert set(flags) == set(CAPABILITIES)
    for flag in flags:
        assert vnnlib_cli.main(["supports", f"--{flag}"]) == 0
        assert capsys.readouterr().out == "".join(line + "\n" for line in CAPABILITIES[flag])
    assert CAPABILITIES["vnnlib-versions"] == ["2.0", "2.1"] and CAPABILITIES["unsat-proofs"] == ["false"]


@pytest.mark.parametrize("arguments", [
    [], ["verify"], ["supports"], ["supports", "--unknown"], ["supports", "--hidden"],
    ["supports", "--unsat-proofs", "--vnnlib-versions"], ["--version", "supports", "--unsat-proofs"],
    ["verify", "q", "--timeout", "0"], ["verify", "q", "--timeout", "nan"], ["verify", "q", "--time", "5"],
    ["verify", "q", "--workers", "-1"], ["verify", "q", "--serialise-assignments", ""],
    ["verify", "q", "--unsat-proofs", "proof"], ["verify", "q", "--methods", "guess"],
    ["verify", "q", "--methods", ""]])
def test_wrong_usage(arguments, capsys):
    """A guess at what was meant. A proof that is asked for and not written has to be an error as well."""
    with pytest.raises(SystemExit) as stop:
        vnnlib_cli.main(arguments)
    assert stop.value.code == 2
    printed = capsys.readouterr()
    assert printed.out == "" and printed.err != ""


@pytest.fixture
def run(monkeypatch, capfd):
    """Run `n2v verify` with `stub` as the work of the child: (exit code, stdout, stderr)."""
    def call(stub, *options):
        monkeypatch.setattr(_worker, "verify", stub)
        code = vnnlib_cli.main(["verify", "query.vnnlib", *options])
        printed = capfd.readouterr()
        return code, printed.out, printed.err
    return call


def test_stdout_holds_the_answer_alone(run, capfd):
    """Output of a library on stdout, before the verdict: from Python and from below it. After the run, stdout is
    what it was."""
    def noisy(*_):
        print("from Python")
        os.system("echo from a program")
        return ["sat", "X real [1]", "0.5"]
    code, out, err = run(noisy)
    assert (code, out) == (0, "sat\nX real [1]\n0.5\n")
    assert "from Python" in err and "from a program" in err
    print("afterwards")
    assert capfd.readouterr().out == "afterwards\n"


def test_the_options_reach_the_work(run, monkeypatch):
    """An option that is parsed and dropped. The limit counts from the start of the process, so its age goes off."""
    monkeypatch.setattr(vnnlib_cli, "_process_age", lambda: 30.0)

    def echo(query, networks, workers, folder, scratch, methods, deadline):
        left = None if deadline is None else 50 < deadline - time.monotonic() < 70
        return [query, *networks, str(workers), folder, str(os.path.isdir(scratch)), str(methods), str(left)]
    _, out, _ = run(echo, "--network", "f=a=b.onnx", "--network", "g=c", "--workers", "3",
                    "--serialise-assignments", "out", "--methods", "falsify, split", "--timeout", "100")
    assert out.splitlines() == ["query.vnnlib", "f=a=b.onnx", "g=c", "3", "out", "True", "('falsify', 'split')", "True"]
    assert run(echo, "--serialise-assignments", "out")[1].splitlines()[-2:] == \
        ["('falsify', 'split', 'backward', 'approx', 'exact')", "None"]


def _user_error(*_):
    raise CLIError("a wrong query")


def _bug(*_):
    raise KeyError("a bug")


def _killed(*_):
    os.kill(os.getpid(), signal.SIGKILL)


@pytest.mark.parametrize("stub, message", [(_user_error, "a wrong query"), (_bug, "KeyError: 'a bug'"),
                                           (_killed, "the verifier ended without an answer (exit code -9)")])
def test_every_failure_is_an_error(run, stub, message):
    """Section 6.3.2: a message on stderr and an exit code other than zero, never a verdict. A child killed for its
    memory must not leave the parent waiting."""
    code, out, err = run(stub)
    assert (code, out) == (1, "") and f"n2v: error: {message}" in err


def test_a_child_that_is_gone_already(run, monkeypatch):
    """macOS answers "not permitted" to a signal for a group whose last process has ended."""
    def refuse(group, signum):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(os, "killpg", refuse)
    assert run(lambda *_: ["unsat"])[:2] == (0, "unsat\n")


@pytest.mark.parametrize("command", [["verify", "query.vnnlib"], ["batch", "list.csv", "--out", "out.csv"]])
def test_a_system_without_fork(monkeypatch, capfd, command):
    """Windows: a message that says what to use instead, before any work."""
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    with pytest.raises(SystemExit) as stopped:
        vnnlib_cli.main(command)
    printed = capfd.readouterr()
    assert stopped.value.code == 2 and printed.out == ""
    assert "needs Linux" in printed.err and "n2v.verify" in printed.err


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in "ZX"
    except (FileNotFoundError, ProcessLookupError):    # gone before the open, or before the read
        return False


def _wait_until(condition, seconds=20):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "the wait is over"
        time.sleep(0.05)


def _slow(pids):
    """Work that starts a process of its own, writes both process ids and does not end."""
    def work(*_):
        helper = subprocess.Popen(["sleep", "600"])
        pids.with_suffix(".part").write_text(f"{os.getpid()} {helper.pid}")
        pids.with_suffix(".part").rename(pids)
        time.sleep(600)
    return work


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads /proc")
def test_the_timeout_stops_every_process(run, tmp_path):
    """Workers that go on after `timed-out`, or a run that waits for the child to end by itself."""
    began = time.monotonic()
    code, out, _ = run(_slow(tmp_path / "pids"), "--timeout", "1")
    assert (code, out) == (0, "timed-out\n") and time.monotonic() - began < 10
    _wait_until(lambda: not any(_alive(p) for p in (tmp_path / "pids").read_text().split()))


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads /proc")
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP, signal.SIGKILL])
def test_no_process_outlives_the_command(tmp_path, signum):
    """A verifier without a deadline that keeps its cores after its command was stopped. SIGKILL leaves the command
    no time to clean up, so the child has to notice."""
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent(f"""
        import os, subprocess, sys, time
        from pathlib import Path
        from n2v.cli import _worker, vnnlib_cli
        def work(*_):
            helper = subprocess.Popen(["sleep", "600"])
            Path({str(tmp_path / "part")!r}).write_text(f"{{os.getpid()}} {{helper.pid}}")
            os.rename({str(tmp_path / "part")!r}, {str(tmp_path / "pids")!r})
            time.sleep(600)
        _worker.verify = work
        sys.exit(vnnlib_cli.main(["verify", "query.vnnlib"]))
    """))
    command = subprocess.Popen([sys.executable, str(driver)], env={**os.environ, "PYTHONPATH": str(REPO)},
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _wait_until((tmp_path / "pids").exists, 60)
    command.send_signal(signum)
    out, err = command.communicate(timeout=20)
    assert out == ""
    if signum == signal.SIGKILL:
        assert command.returncode == -signum
    else:
        assert command.returncode == 128 + signum and "stopped by signal" in err
    _wait_until(lambda: not any(_alive(p) for p in (tmp_path / "pids").read_text().split()))


def _n2v(*arguments, **options):
    return subprocess.run([sys.executable, "-m", "n2v", *map(str, arguments)], text=True, timeout=120,
                          stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": str(REPO)}, **options)


def test_a_whole_run(tmp_path):
    """The path that the other tests cut in two: the real command on the ACAS Xu query of the guide, from another
    folder. A child that is forked with torch loaded must not hang."""
    done = _n2v("verify", ACASXU / "prop_2_v2.vnnlib", "--network",
                f"acasxu={ACASXU / 'ACASXU_run2a_2_1_batch_2000.onnx'}", "--timeout", 100, "--workers", 2,
                cwd=tmp_path, stderr=subprocess.PIPE)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert (lines[0], lines[1], lines[7], len(lines)) == ("sat", "X real [1,1,1,5]", "Y real [1,5]", 13)
    y = [float(v) for v in lines[8:]]
    assert y[0] == max(y)


def test_an_answer_with_stderr_closed(tmp_path, make_query, relu_net):
    """The next file that is opened takes the number of a closed stderr, so the log went to stdout or the run ended.
    The query has an empty box, which takes no verification."""
    query = make_query("(assert (<= X[0,0] 0.0))\n(assert (>= X[0,0] 1.0))")
    done = _n2v("verify", query, "--network", f"N={relu_net}", cwd=tmp_path, preexec_fn=lambda: os.close(2))
    assert (done.returncode, done.stdout) == (0, "unsat\n")


def test_the_installed_command():
    """Section 6.1: the solver is one executable. The target of the entry point has to exist."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    module, _, name = project["scripts"]["n2v"].partition(":")
    assert getattr(sys.modules[module], name) is vnnlib_cli.main
    assert any(d.startswith("vnnlib") for d in project["dependencies"])
