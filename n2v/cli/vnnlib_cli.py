"""VNN-LIB 2.0 standard command-line interface for n2v (standard chapter 5).

    python -m n2v --name | --version
    python -m n2v verify QUERY [--network NAME=PATH]... [--timeout SECONDS]
                             [--serialise-assignments DIR]
                             [--category C] [--workers N] [--assume-real]
    python -m n2v supports --<capability>

Architecture (verify):
  parent (this module)                       child (n2v.cli._worker)
  ------------------------------------------ ----------------------------------
  official `vnnlib` parser: parse/type-check
  --network / ONNX / soundness / fragment
    checks (section 5.3.2)  -> error, exit 1
  spawn child in its own session, fd1->stderr ->  vnncomp_runner.verify_instance
  wait until --timeout; on expiry kill the        (falsify -> reach), witness
    whole process group -> `timed-out`            captured, result JSON to file
  re-run witness on the raw ONNX (onnxruntime),
  exact re-check against the query, print the
  verdict + assignment on the REAL stdout.

stdout hygiene: during `verify`, fd 1 is pointed at stderr; only the final
answer is written to a saved duplicate of the original stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time

from n2v.cli.capabilities import CAPABILITIES

FULL_NAME = "n2v: Neural Network Verification Tool for Python/PyTorch"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_worker.py")
KILL_GRACE_S = 2.0

VERDICTS = {"sat": "sat", "unsat": "unsat", "unknown": "unknown",
            "timeout": "timed-out"}


def _version() -> str:
    import n2v
    return n2v.__version__


def _seconds(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number of seconds: {text!r}")
    if not math.isfinite(v):            # `nan` / `inf` parse as floats
        raise argparse.ArgumentTypeError(f"invalid number of seconds: {text!r}")
    if v <= 0:
        raise argparse.ArgumentTypeError("timeout must be positive")
    return v


def _positive_int(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {text!r}")
    if v < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return v


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="n2v", description="n2v -- VNN-LIB 2.0 standard command-line interface")
    p.add_argument("--name", action="store_true", help="print the solver's full name")
    p.add_argument("--version", action="store_true", help="print the solver's version")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    v = sub.add_parser("verify", help="verify a VNN-LIB 2.0 query")
    v.add_argument("query", help="path to the VNN-LIB 2.0 query file")
    v.add_argument("--network", action="append", default=[], metavar="NAME=PATH",
                   help="map a declared network to its ONNX file (repeatable)")
    v.add_argument("--timeout", type=_seconds, default=None, metavar="SECONDS",
                   help="wall-clock limit; prints `timed-out` when exceeded")
    # `--assignments` is the spelling in the standard's usage block (section
    # 5.3, PDF p.42); the option itself is specified as --serialise-assignments.
    v.add_argument("--serialise-assignments", "--assignments",
                   dest="serialise_assignments", metavar="DIR", default=None,
                   help="write a satisfying assignment as <DIR>/<var>.pb TensorProtos")
    ns = v.add_argument_group("non-standard options")
    ns.add_argument("--category", default=None,
                    help="n2v benchmark strategy (examples/VNN-COMP/benchmark_configs.py)")
    ns.add_argument("--workers", type=_positive_int, default=None,
                    help="parallel LP workers (default: all cores)")

    # TODO: get rid of docs with --assume-real flag

    
    # Section 5.1 calls the second command `capabilities`; section 5.4 names
    # it `supports`.  Accept both.
    s = sub.add_parser("supports", aliases=["capabilities"],
                       help="report a capability (standard section 5.4)")
    g = s.add_mutually_exclusive_group(required=True)
    for flag in CAPABILITIES:
        g.add_argument(f"--{flag}", dest="capability", action="store_const", const=flag)
    return p


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------

def _process_age() -> float:
    """Seconds since this process started (Linux /proc; 0 if unavailable)."""
    try:
        with open("/proc/self/stat") as f:
            start_ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        return max(0.0, time.clock_gettime(time.CLOCK_BOOTTIME)
                   - start_ticks / os.sysconf("SC_CLK_TCK"))
    except Exception:  # noqa: BLE001
        return 0.0


class _Interrupted(Exception):
    def __init__(self, signum):
        super().__init__(signum)
        self.signum = signum


def _isolate_stdout():
    """Point fd 1 at stderr; return a file object on the ORIGINAL stdout."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(saved, "w")


def _kill_group(proc: subprocess.Popen, grace: float = KILL_GRACE_S) -> None:
    """SIGTERM the child's whole process group, then SIGKILL after a grace."""
    pgid = proc.pid                          # start_new_session => pgid == pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and proc.poll() is None:
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)       # stragglers (pool workers, ...)
    except ProcessLookupError:
        pass
    proc.wait()


def _run_child(job: dict, deadline):
    """Run the worker; return (result_dict | None, timed_out, returncode)."""
    with tempfile.TemporaryDirectory(prefix="n2v-cli-") as td:
        job_path = os.path.join(td, "job.json")
        res_path = os.path.join(td, "result.json")
        with open(job_path, "w") as f:
            json.dump(job, f)
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO_ROOT + (os.pathsep + env["PYTHONPATH"]
                                         if env.get("PYTHONPATH") else "")
        fired = []

        def on_signal(signum, _frame):
            if not fired:                    # later signals: cleanup is underway
                fired.append(signum)
                raise _Interrupted(signum)

        # Handlers go in BEFORE the spawn so a signal can never orphan the child.
        old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
        proc = None
        timed_out = False
        try:
            proc = subprocess.Popen(
                # Run the worker by path (not `-m`): it reaches its first line
                # without importing the n2v package (torch), so it is cheap to
                # start and to kill.
                [sys.executable, WORKER_PATH, job_path, res_path],
                stdin=subprocess.DEVNULL, stdout=2, stderr=2,
                start_new_session=True, env=env)
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            if proc is not None:
                _kill_group(proc, grace=KILL_GRACE_S
                            if timed_out or proc.returncode is None else 0.0)
            for s, h in old.items():
                signal.signal(s, h)
        if timed_out:
            return None, True, proc.returncode
        try:
            with open(res_path) as f:
                return json.load(f), False, proc.returncode
        except (OSError, ValueError):
            return None, False, proc.returncode


def _assignment_from_witness(query, net_paths, witness):
    """Build the full assignment (every declared variable) from the runner's
    raw witness input.  Every candidate X is paired with the Y the model
    computes AT THAT X under the declared semantics:

    * `real` input: float64 forward pass of the raw ONNX graph
      (:func:`spec.forward64`), tried first on the exact witness, then on its
      float32-rounded value;
    * a floating-point type (only reachable with --assume-real): onnxruntime
      in the model's own element type on the value actually fed.

    The pair is then re-checked exactly (rationals) against every assertion.
    Returns the env, or None if no candidate satisfies the query."""
    import numpy as np
    import onnxruntime as ort
    from n2v.cli import spec

    if len(query.networks) != 1:
        return None
    net = query.networks[0]
    din, dout = net.inputs[0], net.outputs[0]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    path = net_paths[net.name]
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    ort_np = {"tensor(float)": np.float32, "tensor(double)": np.float64,
              "tensor(float16)": np.float16}
    i_meta = next((i for i in sess.get_inputs() if i.name == din.onnx_name),
                  sess.get_inputs()[0])
    o_names = [o.name for o in sess.get_outputs()]
    o_name = dout.onnx_name if dout.onnx_name in o_names else o_names[0]
    x = np.asarray(witness["input"], dtype=np.float64).reshape(din.shape)
    x_feed = x.astype(ort_np.get(i_meta.type, np.float32))
    y_feed = np.asarray(sess.run([o_name], {i_meta.name: x_feed})[0])

    def as_decl(arr, d):
        return np.asarray(arr).reshape(d.shape).astype(spec.NUMPY_DTYPES[d.dtype])

    if din.dtype == "real":
        pairs = []
        for xc in dict.fromkeys((x.tobytes(), x_feed.astype(np.float64).tobytes())):
            xc = np.frombuffer(xc, dtype=np.float64).reshape(din.shape)
            pairs.append((xc, lambda xc=xc: spec.forward64(
                path, i_meta.name, o_name, xc, y_ref=y_feed)))
    else:
        pairs = [(x_feed, lambda: y_feed)]
    for xc, y_of in pairs:
        y = y_of()
        env = {din.name: as_decl(xc, din), dout.name: as_decl(y, dout)}
        if spec.satisfies(query, env):
            return env
    return None


def cmd_verify(args) -> int:
    from n2v.cli import spec

    t_start = time.monotonic()
    out = _isolate_stdout()

    def err(msg):
        print(f"n2v: error: {msg}", file=sys.stderr, flush=True)
        return 1

    try:
        query = spec.load_query(args.query)
        net_paths = spec.resolve_networks(query, args.network)
        spec.check_fragment(query)
        for net in query.networks:
            spec.check_onnx(net, net_paths[net.name])
        nonreal = spec.check_soundness(query, args.assume_real)
        if args.serialise_assignments and os.path.exists(args.serialise_assignments) \
                and not os.path.isdir(args.serialise_assignments):
            raise spec.CLIError(f"--serialise-assignments {args.serialise_assignments!r} "
                                "exists and is not a directory")
    except spec.CLIError as e:
        return err(str(e))
    if nonreal:
        print("n2v: warning: --assume-real: analysing "
              f"{', '.join(sorted({d.dtype for d in nonreal}))} as real "
              "(NOT sound w.r.t. floating-point semantics)", file=sys.stderr)
    for reason in spec.unverified_features(query, net_paths):
        print(f"n2v: warning: {reason}", file=sys.stderr)
    if query.header_rewritten:
        print("n2v: note: accepted `(vnnlib-version 2.0)` header "
              "(normalised to `<2.0>`)", file=sys.stderr)

    # --timeout bounds the whole invocation: discount the interpreter/torch
    # start-up already spent and keep ~1 s for the process-group kill.
    deadline = None if args.timeout is None else \
        t_start + max(1.0, args.timeout - _process_age() - 1.0)
    with tempfile.TemporaryDirectory(prefix="n2v-q-") as qdir:
        # Hand n2v the query re-printed from the official AST (normalised
        # header, whitespace, comments), under the original basename.
        vnnlib_path = os.path.join(qdir, os.path.basename(query.path))
        with open(vnnlib_path, "w") as f:
            f.write(spec.canonical_text(query))
        job = {"vnnlib": vnnlib_path,
               "networks": [[n.name, net_paths[n.name]] for n in query.networks],
               "category": args.category, "workers": args.workers}
        try:
            result, timed_out, rc = _run_child(job, deadline)
        except _Interrupted as e:
            err(f"interrupted by signal {e.signum}; verifier stopped")
            return 128 + e.signum

    if timed_out:
        verdict, env = "timed-out", None
    elif result is None:
        return err(f"verifier process exited abnormally (exit code {rc}) "
                   "without a result")
    elif result.get("error"):
        return err(f"verification failed: {result['error']}")
    else:
        verdict = VERDICTS.get(result["verdict"], "unknown")
        env = None
        if verdict == "sat":
            witness = result.get("witness")
            try:
                env = witness and _assignment_from_witness(query, net_paths, witness)
            except Exception as e:  # noqa: BLE001
                print(f"n2v: warning: witness replay failed: {e}", file=sys.stderr)
                env = None
            if env is None:
                print("n2v: warning: the verifier reported sat but its witness "
                      "could not be re-validated against the query on the raw "
                      "ONNX model; reporting unknown", file=sys.stderr)
                verdict = "unknown"

    lines = [verdict]
    if verdict == "sat":
        if args.serialise_assignments:
            files = spec.serialise_assignment(query, env, args.serialise_assignments)
            print(f"n2v: wrote {len(files)} assignment file(s) to "
                  f"{args.serialise_assignments}", file=sys.stderr)
        else:
            lines.extend(spec.format_assignment(query, env))
    out.write("\n".join(lines) + "\n")
    out.flush()
    return 0


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.name or args.version:
        if args.command:
            parser.error("--name/--version cannot be combined with a command")
        if args.name:
            print(FULL_NAME)
        if args.version:
            print(_version())
        return 0
    if args.command in ("supports", "capabilities"):
        print("\n".join(CAPABILITIES[args.capability]))
        return 0
    if args.command == "verify":
        return cmd_verify(args)
    parser.print_usage(sys.stderr)
    print("n2v: error: a command (verify, supports) or --name/--version is required",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
