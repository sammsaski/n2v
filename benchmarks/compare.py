#!/usr/bin/env python3
"""Compare a benchmark run with a stored baseline run and with reference answers, instance by instance.

The run and the baseline are folders written by `benchmarks/run.py`. Instances are matched by
(benchmark, onnx, vnnlib). The report lists:

* the result counts of both runs, and the instances only one of them holds;
* **flips**: decided as ``sat`` in one run and ``unsat`` in the other, so one of the two is wrong;
* **rejected witnesses**: a ``sat`` of the run whose witness the independent check refused;
* **contradicted results**: a `sat` or `unsat` of the run where the reference file
  (`--reference`, written by `benchmarks/reference/build.py`) holds the other answer;
* witnesses accepted with a note: the check's two comparison rules disagree on the point
  (see ``benchmarks/witness.py``);
* **lost** and **newly solved** instances: decided in one run and not in the other;
* instances undecided in both under different words (unknown, timeout, error), which near a
  time limit is noise;
* the times of the instances decided the same way in both: the ratio run / baseline, and each
  instance whose time moved by more than ``TIME_GAP_SECONDS`` and ``TIME_GAP_SHARE`` of the baseline.

The exit code is 1 when there is a flip, a rejected witness or a contradicted result, and 0
otherwise. Without `--baseline` only the run's own counts, its rejected witnesses and its
contradicted results are reported.

Usage:
    python benchmarks/compare.py benchmarks/runs/smoke --baseline benchmarks/baselines/pre-redesign/smoke
    python benchmarks/compare.py benchmarks/runs/standard --reference benchmarks/reference/vnncomp2025.csv
"""
import argparse
import csv
import os
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field

DECIDED = ("sat", "unsat")
TIME_GAP_SECONDS = 2.0
TIME_GAP_SHARE = 0.25


def load(run_dir):
    """The rows of ``<run_dir>/results.csv`` by instance key."""
    with open(os.path.join(run_dir, "results.csv"), newline="") as f:
        return {(r["benchmark"], r["onnx"], r["vnnlib"]): r for r in csv.DictReader(f)}


def reference_key(benchmark, onnx, vnnlib):
    """The key of an instance in a reference file: the benchmark name, and of each file the path
    below its last `onnx/` or `vnnlib/` folder without `.gz`. A checkout of another year, a
    version folder and a compressed copy name the same instance. The benchmark name is kept whole:
    a benchmark that a later year renamed is another benchmark."""
    def below(path, folder):
        path = path.strip().replace("\\", "/")
        path = path[:-3] if path.endswith(".gz") else path
        at = ("/" + path).rfind("/" + folder + "/")
        return path if at < 0 else path[at + len(folder) + 1:]
    return benchmark.strip(), below(onnx, "onnx"), below(vnnlib, "vnnlib")


def load_reference(path):
    """The answers of a reference file by `reference_key`: `sat`, `unsat` or `contested`."""
    with open(path, newline="") as f:
        return {(r["benchmark"], r["onnx"], r["vnnlib"]): r["answer"] for r in csv.DictReader(f)}


@dataclass
class Comparison:
    """What differs between a run and a baseline; every list holds instance keys or tuples that start with one."""
    run_counts: Counter
    baseline_counts: Counter
    only_in_run: list = field(default_factory=list)
    only_in_baseline: list = field(default_factory=list)
    flips: list = field(default_factory=list)                 # (key, baseline result, run result)
    rejected_witnesses: list = field(default_factory=list)    # (key, note)
    contradicted: list = field(default_factory=list)          # (key, reference answer, run result)
    with_reference: int = 0                                   # instances of the run that the reference answers
    noted_witnesses: list = field(default_factory=list)       # (key, note) of an accepted witness
    lost: list = field(default_factory=list)                  # (key, baseline result, run result)
    newly_solved: list = field(default_factory=list)          # (key, baseline result, run result)
    undecided_changes: list = field(default_factory=list)     # (key, baseline result, run result)
    time_ratios: list = field(default_factory=list)           # run seconds / baseline seconds
    time_gaps: list = field(default_factory=list)             # (key, result, baseline seconds, run seconds)

    @property
    def wrong(self):
        return bool(self.flips or self.rejected_witnesses or self.contradicted)


def compare(run, baseline=None, reference=None):
    """Compare the rows of a run with those of a baseline (both as `load` returns them) and with
    reference answers (as `load_reference` returns them)."""
    baseline = baseline or {}
    c = Comparison(Counter(r["result"] for r in run.values()), Counter(r["result"] for r in baseline.values()))
    for key, row in sorted(run.items()):
        if row["result"] == "sat" and row.get("witness_ok") == "no":
            c.rejected_witnesses.append((key, row.get("witness_note", "")))
        if row["result"] == "sat" and row.get("witness_ok") == "yes" and row.get("witness_note"):
            c.noted_witnesses.append((key, row["witness_note"]))
        answer = (reference or {}).get(reference_key(*key))
        c.with_reference += answer in DECIDED
        if answer in DECIDED and row["result"] in DECIDED and row["result"] != answer:
            c.contradicted.append((key, answer, row["result"]))
    if not baseline:
        return c
    c.only_in_run = sorted(set(run) - set(baseline))
    c.only_in_baseline = sorted(set(baseline) - set(run))
    for key in sorted(set(run) & set(baseline)):
        before, now = baseline[key]["result"], run[key]["result"]
        if before != now:
            change = (key, before, now)
            if before in DECIDED and now in DECIDED:
                c.flips.append(change)
            elif before in DECIDED:
                c.lost.append(change)
            elif now in DECIDED:
                c.newly_solved.append(change)
            else:
                c.undecided_changes.append(change)
        elif now in DECIDED:
            t_before, t_now = float(baseline[key]["seconds"]), float(run[key]["seconds"])
            c.time_ratios.append(t_now / max(t_before, 1e-9))
            if abs(t_now - t_before) > max(TIME_GAP_SECONDS, TIME_GAP_SHARE * t_before):
                c.time_gaps.append((key, now, t_before, t_now))
    return c


def _name(key):
    benchmark, onnx, vnnlib = key
    return f"{benchmark} | {os.path.basename(onnx)} | {os.path.basename(vnnlib)}"


def _counts(counter):
    return ", ".join(f"{word} {counter[word]}" for word in ("sat", "unsat", "unknown", "timeout", "error")
                     if counter[word]) or "no rows"


def render(c, with_baseline, with_reference=False):
    """The report as text."""
    lines = [f"run:      {sum(c.run_counts.values())} instances: {_counts(c.run_counts)}"]
    if with_baseline:
        lines.append(f"baseline: {sum(c.baseline_counts.values())} instances: {_counts(c.baseline_counts)}")
        lines.append(f"instances only in the run: {len(c.only_in_run)}; only in the baseline: {len(c.only_in_baseline)}")
        lines += [f"    run only: {_name(k)}" for k in c.only_in_run]
        lines += [f"    baseline only: {_name(k)}" for k in c.only_in_baseline]
        for title, changes in (("FLIPS between sat and unsat (one of the two is wrong)", c.flips),
                               ("lost (decided in the baseline, not in the run)", c.lost),
                               ("newly solved (decided in the run, not in the baseline)", c.newly_solved),
                               ("undecided in both, under different words", c.undecided_changes)):
            lines.append(f"{title}: {len(changes)}")
            lines += [f"    {_name(k)}: baseline {before}, run {now}" for k, before, now in changes]
    lines.append(f"REJECTED WITNESSES (a sat whose witness the independent check refused): {len(c.rejected_witnesses)}")
    lines += [f"    {_name(k)}: {note}" for k, note in c.rejected_witnesses]
    lines.append(f"sat witnesses accepted with a note (the two comparison rules disagree): {len(c.noted_witnesses)}")
    lines += [f"    {_name(k)}: {note}" for k, note in c.noted_witnesses]
    if with_reference:
        lines.append(f"CONTRADICTED BY THE REFERENCE (decided here, the other answer there): {len(c.contradicted)} "
                     f"of the {c.with_reference} instances that the reference answers")
        lines += [f"    {_name(k)}: reference {answer}, run {now}" for k, answer, now in c.contradicted]
    if with_baseline:
        if c.time_ratios:
            lines.append(f"decided the same way in both: {len(c.time_ratios)}; time ratio run / baseline: "
                         f"median {statistics.median(c.time_ratios):.2f}, min {min(c.time_ratios):.2f}, "
                         f"max {max(c.time_ratios):.2f}")
        lines.append(f"same result, time apart by more than {TIME_GAP_SECONDS:g} s and "
                     f"{TIME_GAP_SHARE:.0%} of the baseline: {len(c.time_gaps)}")
        lines += [f"    {_name(k)}: {result}, baseline {before:.1f} s, run {now:.1f} s"
                  for k, result, before, now in c.time_gaps]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="folder of the run to judge")
    ap.add_argument("--baseline", help="folder of the run to compare with")
    ap.add_argument("--reference", help="file of reference answers, as benchmarks/reference/build.py writes it")
    args = ap.parse_args(argv)
    c = compare(load(args.run), load(args.baseline) if args.baseline else None,
                load_reference(args.reference) if args.reference else None)
    print(render(c, with_baseline=bool(args.baseline), with_reference=bool(args.reference)))
    return 1 if c.wrong else 0


if __name__ == "__main__":
    sys.exit(main())
