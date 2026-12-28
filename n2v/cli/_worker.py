"""Child process that runs n2v's existing VNN-COMP verification pipeline.

Invoked by :mod:`n2v.cli.vnnlib_cli` as
``python <path>/n2v/cli/_worker.py JOB.json RESULT.json`` in its own session, with
fd 1 already pointing at stderr, so nothing it (or torch / onnx2torch / LP
solvers / C extensions) prints can reach the CLI's stdout.

It reuses ``examples/Submission/VNN_COMP2026/vnncomp_runner.py`` unchanged:
the runner is loaded by file path and its module-level
``format_counterexample`` is wrapped so that the RAW witness vectors that the
runner already re-validated with onnxruntime are captured for the CLI.
"""

from __future__ import annotations

import os
import sys

# Launched by file path: drop this file's directory from sys.path so sibling
# modules (spec.py, ...) can never shadow top-level packages.
if sys.path and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)

import importlib.util  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNNER_PATH = os.environ.get("N2V_RUNNER_PATH") or os.path.join(
    REPO_ROOT, "examples", "Submission", "VNN_COMP2026", "vnncomp_runner.py")


def _load_runner():
    if not os.path.isfile(RUNNER_PATH):
        raise RuntimeError(f"n2v VNN-COMP runner not found at {RUNNER_PATH} "
                           "(set N2V_RUNNER_PATH)")
    spec = importlib.util.spec_from_file_location("n2v_vnncomp_runner", RUNNER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _test_sleep(seconds: float) -> None:
    """TEST-ONLY hook (env N2V_CLI_TEST_SLEEP): simulate a slow verifier that
    also owns a helper process, so the CLI's timeout + process-group kill can
    be tested.  The helper's PID is written to N2V_CLI_TEST_PIDFILE."""
    helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
    pidfile = os.environ.get("N2V_CLI_TEST_PIDFILE")
    if pidfile:
        with open(pidfile, "w") as f:
            f.write(f"{os.getpid()}\n{helper.pid}\n")
    time.sleep(seconds)


def run(job: dict) -> dict:
    import numpy as np

    sleep_s = os.environ.get("N2V_CLI_TEST_SLEEP")
    if sleep_s:
        _test_sleep(float(sleep_s))

    runner = _load_runner()
    captured = {}
    original = runner.format_counterexample

    def capture(input_vec, output_vec, vnnlib_path=None):
        captured["input"] = np.asarray(input_vec, dtype=np.float64).ravel().tolist()
        captured["output"] = np.asarray(output_vec, dtype=np.float64).ravel().tolist()
        return original(input_vec, output_vec, vnnlib_path)

    runner.format_counterexample = capture   # resolved as a module global

    nets = job["networks"]                   # [[name, onnx_path], ...]
    if len(nets) == 1:
        res = runner.verify_instance(nets[0][1], job["vnnlib"], job["category"],
                                     workers=job.get("workers"))
    else:
        res = runner.verify_relational_instance(
            repr([(n, p) for n, p in nets]), job["vnnlib"], job["category"])
    verdict = res["result"]
    return {"verdict": verdict,
            "witness": captured if verdict == "sat" and captured else None,
            "error": None}


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    job_path, result_path = argv[1], argv[2]
    os.dup2(2, 1)                 # belt and braces: fd 1 -> stderr
    sys.stdout = sys.stderr
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="n2v[worker]: %(levelname)s: %(message)s", force=True)
    with open(job_path) as f:
        job = json.load(f)
    try:
        result = run(job)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        result = {"verdict": None, "witness": None,
                  "error": f"{type(e).__name__}: {e}"}
    tmp = result_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, result_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
