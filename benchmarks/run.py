#!/usr/bin/env python3
"""Run n2v on a list of VNN-COMP instances, one process per instance, and record the results.

The instances come from a manifest (``--manifest FILE``) or are selected here: every instance
of the named benchmarks, or ``--per-benchmark N`` of each, drawn with ``--seed``. The list that
ran is written to ``<out>/manifest.csv``, so a later run can repeat exactly the same instances.

Each instance goes through the competition runner (``vnncomp/vnncomp_runner.py``) in a process
group of its own. Its time limit is the official timeout of the instance times
``--timeout-scale``, at most ``--timeout-cap``. The runner stops itself at that limit; a group
that is still alive ``KILL_MARGIN`` seconds later is killed and recorded as a timeout. Every
``sat`` is checked by ``benchmarks/witness.py``, which replays the witness on onnxruntime and
evaluates the spec text without n2v.

Outputs in ``<out>``:

* ``manifest.csv``: the instances, with how they were chosen;
* ``results.csv``: one row per instance (the columns are ``RESULT_COLUMNS``), appended as
  instances finish, so an interrupted run loses nothing and ``--resume`` skips recorded rows;
* ``run.json``: the commit and state of the n2v tree, the library versions, the machine, the
  settings of every session of the run, and each benchmark's configuration entry by its hash;
* ``counterexamples/``: the witness of every ``sat``;
* `stages/`: the runner's record of each run (its `--log`): the stage that decided and one row per stage;
* ``logs/``: the runner's output for an instance that gave no result.

Usage:
    python benchmarks/run.py --bench-root DIR --manifest benchmarks/manifests/smoke.csv \\
        --timeout-cap 120 --out benchmarks/runs/smoke
    python benchmarks/run.py --bench-root DIR --benchmarks acasxu_2023 --per-benchmark 5 --seed 1

``--bench-root`` is a checkout of the VNN-COMP benchmark repository (the folder that holds
``benchmarks/``); the environment variable ``N2V_BENCH_ROOT`` is read when it is not given.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_REPO) not in sys.path:      # so that ``benchmarks.manifest`` imports when this file is run as a script
    sys.path.insert(0, str(_REPO))
from benchmarks import manifest as manifests  # noqa: E402

RUNNER = _REPO / "vnncomp" / "vnncomp_runner.py"
WITNESS_CHECK = _HERE / "witness.py"

RESULT_COLUMNS = [
    "benchmark", "onnx", "vnnlib",  # the instance, as its manifest row names it (relative to the benchmark's folder)
    "timeout",                      # the time limit this run gave the instance, in seconds
    "result",                       # sat, unsat, unknown, timeout or error
    "seconds",                      # wall time of the instance's process
    "decided_by", "reason",         # the method of the stage that decided, and one line of reason
    "witness_ok",                   # for a sat: yes or no from the witness check; empty when it claims nothing
    "witness_note",                 # the witness check's note
    "config",                       # hash of the benchmark's configuration entry; run.json holds the entry
    "n2v_commit", "dirty",          # the commit of the n2v tree and whether it had uncommitted changes
]
RESULTS = ("sat", "unsat", "unknown", "timeout", "error")
KILL_MARGIN = 120.0           # seconds a process group may outlive its time limit before it is killed
WITNESS_CHECK_TIMEOUT = 900.0   # seconds; the largest specs take about a minute to read
VERSIONED_PACKAGES = ("numpy", "scipy", "torch", "onnx", "onnxruntime", "onnx2torch", "highspy")

_STOP = threading.Event()     # set by SIGINT or SIGTERM: finish the instances in flight, start no more


class Instance:
    """One manifest row with the paths and the time limit of this run."""

    def __init__(self, bench_root, version, benchmark, onnx, vnnlib, official_timeout, scale, cap):
        self.benchmark, self.onnx, self.vnnlib = benchmark, onnx, vnnlib
        self.timeout = official_timeout * scale
        if cap:
            self.timeout = min(self.timeout, cap)
        folder = os.path.dirname(manifests.instances_csv(bench_root, benchmark, version))
        self.vnnlib_path = os.path.normpath(os.path.join(folder, vnnlib))
        # A relational instance names its networks in a list literal, which the runner resolves
        # against the folder of the spec; it is handed over as it stands.
        self.relational = onnx.startswith("[")
        self.onnx_arg = onnx if self.relational else os.path.normpath(os.path.join(folder, onnx))

    @property
    def key(self):
        return (self.benchmark, self.onnx, self.vnnlib)

    @property
    def tag(self):
        """A file name for this instance: readable, and unique through a hash of the full key."""
        text = "__".join(self.key)
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in text)
        return f"{safe[:150]}-{hashlib.sha256(text.encode()).hexdigest()[:10]}"


# --------------------------------------------------------------------------- #
# One instance
# --------------------------------------------------------------------------- #
def run_instance(inst, out_dir, workers):
    """Run one instance through the competition runner. Returns ``(result, seconds, witness)``.

    ``result`` is the first line of the file the runner writes, or the first line of its output
    when the file is empty, and ``error`` when neither is a result word. ``witness`` is the rest
    of that file for a ``sat``, otherwise None.
    """
    tmp = os.path.join(out_dir, "tmp")
    os.makedirs(tmp, exist_ok=True)
    result_file = os.path.join(tmp, inst.tag + ".out")
    with open(result_file, "w") as f:
        f.write("")
    env = dict(os.environ, N2V_WORKERS=str(workers))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")   # the runner parallelizes over LPs; nested BLAS threads would oversubscribe
    record = _record_path(out_dir, inst)
    os.makedirs(os.path.dirname(record), exist_ok=True)
    if os.path.exists(record):      # of an earlier run of this instance
        os.remove(record)
    cmd = [sys.executable, str(RUNNER), inst.benchmark, inst.onnx_arg, inst.vnnlib_path, result_file,
           repr(inst.timeout), "--log", record]
    started = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True, text=True)
    try:
        output, _ = proc.communicate(timeout=inst.timeout + KILL_MARGIN)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        output, _ = proc.communicate()
        _write_log(out_dir, inst, "killed after the time limit and the margin", output)
        return "timeout", time.time() - started, None
    finally:
        _kill_group(proc)           # the runner's workers must not outlive it
    seconds = time.time() - started
    try:
        with open(result_file) as f:
            lines = f.read().splitlines()
        os.remove(result_file)
    except OSError:
        lines = []
    result = "".join(lines[0].split()).lower() if lines else ""
    if result not in RESULTS:
        printed = (output or "").strip().splitlines()
        result = printed[0].strip().lower() if printed else ""
    if result not in RESULTS:
        _write_log(out_dir, inst, f"no result (exit code {proc.returncode})", output)
        return "error", seconds, None
    witness = "\n".join(lines[1:]) + "\n" if result == "sat" and len(lines) > 1 else None
    return result, seconds, witness


def _record_path(out_dir, inst):
    return os.path.join(out_dir, "stages", inst.tag + ".json")


def _decided_by(out_dir, inst):
    """`(decided_by, reason)` from the runner's record of the instance: the method of the stage that
    decided, and one line of reason. Two empty strings when the runner left no record."""
    try:
        with open(_record_path(out_dir, inst)) as f:
            record = json.load(f)
    except (OSError, ValueError):
        return "", ""
    return str(record.get("decided_by", "")), " ".join(str(record.get("reason", "")).split())


def _kill_group(proc):
    """Kill the instance's process group, which the instance leads and which may outlive it."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _write_log(out_dir, inst, why, output):
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    with open(os.path.join(out_dir, "logs", inst.tag + ".log"), "w") as f:
        f.write(f"# {why}\n# benchmark={inst.benchmark}\n# onnx={inst.onnx}\n# vnnlib={inst.vnnlib}\n"
                f"# timeout={inst.timeout}\n\n{output or ''}")


def check_witness(inst, out_dir, witness):
    """Save the witness of a ``sat`` and have it checked in a process of its own.

    Returns ``(witness_ok, note)``: ``yes`` or ``no`` from the check, and an empty ``witness_ok``
    when the check claims nothing (a relational instance, a check that failed or ran out of time).
    """
    if witness is None:
        return "no", "the runner wrote sat without a witness"
    os.makedirs(os.path.join(out_dir, "counterexamples"), exist_ok=True)
    path = os.path.join(out_dir, "counterexamples", inst.tag + ".ce")
    with open(path, "w") as f:
        f.write(witness)
    cmd = [sys.executable, str(WITNESS_CHECK), inst.onnx_arg, inst.vnnlib_path, path]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=WITNESS_CHECK_TIMEOUT)
    except subprocess.TimeoutExpired:
        return "", f"the witness check ran out of time ({WITNESS_CHECK_TIMEOUT:g} s)"
    answer = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
    word, _, note = answer.partition(" ")
    if word in ("yes", "no"):
        return word, note
    if word == "unchecked":
        return "", note
    return "", f"the witness check failed (exit code {done.returncode}): {done.stderr.strip()[-200:]}"


# --------------------------------------------------------------------------- #
# The record of the run
# --------------------------------------------------------------------------- #
def _git(*args, cwd=_REPO):
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def tree_state():
    """``(commit, dirty, tree_hash)`` of the n2v checkout; empty strings outside a git checkout.

    ``tree_hash`` covers the uncommitted changes and the untracked files, so two runs on the same
    commit with different working trees can be told apart.
    """
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return "", "", ""
    digest = hashlib.sha256(_git("diff", "--binary", "HEAD") or b"")
    untracked = (_git("ls-files", "-o", "--exclude-standard", "-z") or b"").split(b"\0")
    for name in sorted(n for n in untracked if n):
        digest.update(name)
        try:
            digest.update((_REPO / os.fsdecode(name)).read_bytes())
        except OSError:
            pass
    dirty = bool(_git("status", "--porcelain"))
    return commit.decode().strip()[:12], "yes" if dirty else "no", digest.hexdigest()[:16]


def config_entries(benchmarks):
    """``{benchmark: (hash, entry)}`` of the runner's configuration for each benchmark."""
    spec = importlib.util.spec_from_file_location("_runner_benchmark_configs",
                                                  RUNNER.parent / "benchmark_configs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entries = {}
    for b in benchmarks:
        entry = json.dumps(module.get_config(b), sort_keys=True, default=repr)
        entries[b] = (hashlib.sha256(entry.encode()).hexdigest()[:12], json.loads(entry))
    return entries


def _versions():
    found = {"python": platform.python_version()}
    for name in VERSIONED_PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _memory_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    except (ValueError, OSError):
        return None


def write_run_record(out_dir, session, configs):
    """Add this session to ``run.json`` (a resumed run has several sessions)."""
    path = os.path.join(out_dir, "run.json")
    record = {"sessions": [], "configs": {}}
    if os.path.isfile(path):
        with open(path) as f:
            record = json.load(f)
    record["sessions"].append(session)
    record["configs"].update({digest: entry for digest, entry in configs.values()})
    with open(path, "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")


def recorded_keys(results_csv):
    """The instances that ``results.csv`` already holds."""
    if not os.path.isfile(results_csv):
        return set()
    with open(results_csv, newline="") as f:
        return {(r["benchmark"], r["onnx"], r["vnnlib"]) for r in csv.DictReader(f)}


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench-root", default=os.environ.get("N2V_BENCH_ROOT"),
                    help="checkout of the VNN-COMP benchmark repository (default: $N2V_BENCH_ROOT)")
    ap.add_argument("--manifest", help="run exactly the instances of this manifest")
    ap.add_argument("--benchmarks", nargs="*", help="benchmarks to select from (default: the 34 of 2026)")
    ap.add_argument("--per-benchmark", type=int, help="random instances per benchmark (default: all)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the selection (default 0)")
    ap.add_argument("--version", default=None, help="VNN-LIB version folder (default: the manifest's, else 2.0)")
    ap.add_argument("--timeout-scale", type=float, default=1.0, help="multiply every official timeout")
    ap.add_argument("--timeout-cap", type=float, default=0.0, help="upper limit of a timeout in seconds (0: none)")
    ap.add_argument("--concurrency", type=int, default=8, help="instances that run at once (default 8)")
    ap.add_argument("--workers", type=int, default=14, help="worker processes per instance (default 14)")
    ap.add_argument("--out", help="output folder (default: benchmarks/runs/<time>)")
    ap.add_argument("--resume", action="store_true", help="continue a run: skip the instances results.csv holds")
    args = ap.parse_args(argv)
    if not args.bench_root:
        ap.error("--bench-root or the environment variable N2V_BENCH_ROOT is required")
    if args.manifest and (args.benchmarks or args.per_benchmark is not None):
        ap.error("--manifest names the instances; --benchmarks and --per-benchmark select them. Give one.")
    return args


def load_instances(args):
    """``(meta, rows)`` of the manifest of this run: read from ``--manifest`` or selected by seed."""
    if args.manifest:
        meta, rows = manifests.read_manifest(args.manifest)
        meta = dict(meta, source=os.path.basename(args.manifest))
    else:
        version = args.version or "2.0"
        rows = manifests.select(args.bench_root, args.benchmarks, args.per_benchmark, args.seed, version)
        meta = {"selection": "seeded per benchmark (benchmarks/manifest.py)", "seed": args.seed,
                "per_benchmark": args.per_benchmark or "all", "vnnlib_version": version,
                "benchmarks": len(args.benchmarks or manifests.BENCHMARKS_2026)}
    if args.version:
        meta["vnnlib_version"] = args.version
    meta.setdefault("vnnlib_version", "2.0")
    meta["timeout_scale"] = f"{args.timeout_scale:g}"
    meta["timeout_cap"] = f"{args.timeout_cap:g} s" if args.timeout_cap else "none"
    return meta, rows


def main(argv=None, run_instance=run_instance, check_witness=check_witness):
    """Run the instances and write the records. Returns the count of each result of this session.

    ``run_instance`` and ``check_witness`` can be replaced, which the tests use to run the
    scheduling and the records without a verifier.
    """
    args = parse_args(argv)
    out_dir = os.path.abspath(args.out or _HERE / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    results_csv = os.path.join(out_dir, "results.csv")
    if os.path.isfile(results_csv) and not args.resume:
        sys.exit(f"{results_csv} exists. Pass --resume to continue that run, or choose another --out.")
    os.makedirs(out_dir, exist_ok=True)

    meta, rows = load_instances(args)
    instances = [Instance(args.bench_root, meta["vnnlib_version"], b, onnx, vnnlib, timeout,
                          args.timeout_scale, args.timeout_cap) for b, onnx, vnnlib, timeout in rows]
    manifests.write_manifest(os.path.join(out_dir, "manifest.csv"), rows, meta)
    done = recorded_keys(results_csv)
    todo = [i for i in instances if i.key not in done]

    commit, dirty, tree_hash = tree_state()
    configs = config_entries(sorted({i.benchmark for i in instances}))
    session = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n2v_commit": commit, "dirty": dirty, "tree_hash": tree_hash,
        "versions": _versions(),
        "machine": {"platform": platform.platform(), "cpus": os.cpu_count(), "memory_gb": _memory_gb()},
        "concurrency": args.concurrency, "workers": args.workers,
        "timeout_scale": args.timeout_scale, "timeout_cap": args.timeout_cap or None,
        "instances": len(instances), "already_recorded": len(instances) - len(todo),
    }
    print(f"{len(instances)} instances, {len(instances) - len(todo)} already recorded, {len(todo)} to run; "
          f"{args.concurrency} at once with {args.workers} workers each; n2v {commit or 'unknown'}"
          f"{' with uncommitted changes' if dirty == 'yes' else ''}\n  out: {out_dir}", flush=True)

    _STOP.clear()
    handlers = {}
    if threading.current_thread() is threading.main_thread():
        for s in (signal.SIGINT, signal.SIGTERM):
            handlers[s] = signal.signal(s, lambda *_: _STOP.set())
    tally, started = Counter(), time.time()

    def one(inst):
        result, seconds, witness = run_instance(inst, out_dir, args.workers)
        ok, note = check_witness(inst, out_dir, witness) if result == "sat" else ("", "")
        return result, seconds, ok, note, _decided_by(out_dir, inst)

    new_file = not os.path.isfile(results_csv) or os.path.getsize(results_csv) == 0
    with open(results_csv, "a", newline="") as f, ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        if new_file:
            writer.writeheader()
            f.flush()
        waiting, running = iter(todo), {}
        for inst in waiting:
            running[pool.submit(one, inst)] = inst
            if len(running) >= args.concurrency:
                break
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                inst = running.pop(future)
                try:
                    result, seconds, ok, note, (decided_by, reason) = future.result()
                except Exception as e:  # noqa: BLE001 - one broken instance must not end the run
                    result, seconds, ok, note, decided_by, reason = "error", 0.0, "", "", "", ""
                    _write_log(out_dir, inst, f"the driver failed: {e!r}", "")
                writer.writerow({
                    "benchmark": inst.benchmark, "onnx": inst.onnx, "vnnlib": inst.vnnlib,
                    "timeout": f"{inst.timeout:g}", "result": result, "seconds": f"{seconds:.3f}",
                    "decided_by": decided_by, "reason": reason, "witness_ok": ok, "witness_note": note,
                    "config": configs[inst.benchmark][0], "n2v_commit": commit, "dirty": dirty})
                f.flush()
                tally[result] += 1
                tally["rejected witness"] += ok == "no"
                print(f"[{sum(tally[r] for r in RESULTS):>4d}/{len(todo)}] {result:<8s}{seconds:7.1f}s  "
                      f"{inst.benchmark}/{os.path.basename(inst.vnnlib)}"
                      f"{'  WITNESS REJECTED: ' + note if ok == 'no' else ''}", flush=True)
                if not _STOP.is_set():
                    nxt = next(waiting, None)
                    if nxt is not None:
                        running[pool.submit(one, nxt)] = nxt

    for s, handler in handlers.items():
        signal.signal(s, handler)
    try:
        os.rmdir(os.path.join(out_dir, "tmp"))      # the runner's result files; empty once every instance is read
    except OSError:
        pass
    session["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    session["results"] = {r: tally[r] for r in RESULTS}
    session["stopped_early"] = _STOP.is_set()
    write_run_record(out_dir, session, configs)
    print(f"{'stopped early (continue with --resume)' if _STOP.is_set() else 'done'} in "
          f"{(time.time() - started) / 60:.1f} min: " + ", ".join(f"{r} {tally[r]}" for r in RESULTS)
          + (f"; REJECTED WITNESSES {tally['rejected witness']}" if tally["rejected witness"] else ""))
    return tally


if __name__ == "__main__":
    main()
