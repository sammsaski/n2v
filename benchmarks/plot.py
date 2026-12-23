#!/usr/bin/env python3
"""Cactus plots and a summary table of a benchmark run.

`RUN` is a folder written by `benchmarks/run.py`. An instance counts as solved when the run
decided it (`sat` or `unsat`) and the result is not wrong: its witness was not rejected, and
the reference file (`--reference`), when given, does not hold the other answer.

With `--reference-times TOOLS_DIR` (the folder that `benchmarks/reference/build.py` reads) the
plots and the table also show each tool of `COLORS` on the instances of the run: an instance
counts as solved by a tool when the tool decided it and the reference does not hold the other
answer.

Outputs in `--out` (the run folder when it is not given):

* `plots/cactus_overall.png` and `plots/cactus_<benchmark>.png`: the number of solved
  instances against the time each took, sorted, with the time on a logarithmic axis;
* `SUMMARY.md` and `summary.csv`: per benchmark the instances, the result counts, the wrong
  results and the solved counts.

Usage:
    python benchmarks/plot.py benchmarks/runs/standard --reference benchmarks/reference/vnncomp2025.csv
"""
import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:      # so that `benchmarks.compare` imports when this file is run as a script
    sys.path.insert(0, str(_REPO))
from benchmarks.compare import DECIDED, compare, load, load_reference, reference_key  # noqa: E402
from benchmarks.reference.build import verdict  # noqa: E402

RUN = "n2v"
# One fixed color per series, in this order. A tool without an entry is not drawn.
COLORS = {RUN: "#257de0", "alpha_beta_crown": "#f47230", "neuralsat": "#00b894", "nnenum": "#f2a600",
          "pyrat": "#ee7fac", "cora": "#008a17", "sobolbox": "#6a4ce2", "nnv": "#ec4647"}
INK, QUIET_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RESULT_WORDS = ("sat", "unsat", "unknown", "timeout", "error")


def solved_by_run(run, reference=None):
    """`[(benchmark, seconds)]` of the instances the run solved."""
    c = compare(run, reference=reference)
    wrong = {key for key, *_ in c.rejected_witnesses + c.contradicted}
    return [(key[0], float(row["seconds"])) for key, row in run.items()
            if row["result"] in DECIDED and key not in wrong]


def solved_by_tool(folder, keys, reference=None):
    """`[(benchmark, seconds)]` of the instances of `keys` (reference keys) that the tool of the
    results folder `folder` solved."""
    out = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".csv"):
            continue
        with open(os.path.join(folder, name), newline="") as f:
            for row in csv.reader(f):
                if len(row) < 6 or not verdict(row[4]):
                    continue
                key = reference_key(row[0], row[1], row[2])
                answer = (reference or {}).get(key)
                if key in keys and not (answer in DECIDED and answer != verdict(row[4])):
                    out.append((key[0], float(row[5])))
    return out


def cactus(path, series, title):
    """Write one cactus plot. `series` maps a name of `COLORS` to the seconds of its solved
    instances."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for name in COLORS:
        seconds = sorted(max(s, 1e-2) for s in series.get(name, ()))
        if seconds:
            ax.plot(range(1, len(seconds) + 1), seconds, color=COLORS[name], linewidth=2,
                    solid_capstyle="round", solid_joinstyle="round", zorder=3 if name == RUN else 2,
                    label=f"{name} ({len(seconds)})")
    ax.set_yscale("log")
    ax.set_xlabel("instances solved", color=QUIET_INK)
    ax.set_ylabel("seconds", color=QUIET_INK)
    drawn = [name for name in COLORS if series.get(name)]
    ax.set_title(title if len(drawn) != 1 else f"{title}: {drawn[0]}, {len(series[drawn[0]])} solved",
                 color=INK, loc="left")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=QUIET_INK)
    if len(drawn) > 1:
        ax.legend(frameon=False, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def summary(run, solved, reference=None):
    """One row per benchmark of the run, and a row `all`: the instances, the result counts, the
    wrong results, and the solved count of every series of `solved` (a name to
    `[(benchmark, seconds)]`)."""
    c = compare(run, reference=reference)
    wrong = Counter(key[0] for key, *_ in c.rejected_witnesses + c.contradicted)
    rows = []
    for benchmark in sorted({key[0] for key in run}) + ["all"]:
        mine = [row for key, row in run.items() if benchmark in (key[0], "all")]
        count = Counter(row["result"] for row in mine)
        row = {"benchmark": benchmark, "instances": len(mine), **{word: count[word] for word in RESULT_WORDS},
               "wrong": sum(wrong.values()) if benchmark == "all" else wrong[benchmark]}
        for name, pairs in solved.items():
            row[f"solved by {name}"] = sum(1 for b, _ in pairs if benchmark in (b, "all"))
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="folder of the run")
    ap.add_argument("--reference", help="file of reference answers, as benchmarks/reference/build.py writes it")
    ap.add_argument("--reference-times", help="folder with one folder of results files per tool")
    ap.add_argument("--out", help="where the plots and the summary are written (default: the run folder)")
    args = ap.parse_args(argv)
    out = args.out or args.run
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)

    run = load(args.run)
    reference = load_reference(args.reference) if args.reference else None
    solved = {RUN: solved_by_run(run, reference)}
    if args.reference_times:
        keys = {reference_key(*key) for key in run}
        for name in COLORS:
            folder = os.path.join(args.reference_times, name)
            if name != RUN and os.path.isdir(folder):
                solved[name] = solved_by_tool(folder, keys, reference)

    cactus(os.path.join(out, "plots", "cactus_overall.png"),
           {name: [s for _, s in pairs] for name, pairs in solved.items()}, "All benchmarks of the run")
    for benchmark in sorted({key[0] for key in run}):
        series = {name: [s for b, s in pairs if b == benchmark] for name, pairs in solved.items()}
        if any(series.values()):
            cactus(os.path.join(out, "plots", f"cactus_{benchmark}.png"), series, benchmark)

    rows = summary(run, solved, reference)
    columns = list(rows[0])
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(out, "SUMMARY.md"), "w") as f:
        f.write("| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n")
        f.writelines("| " + " | ".join(str(row[column]) for column in columns) + " |\n" for row in rows)
    print(f"{rows[-1]['solved by ' + RUN]} of {len(run)} instances solved, {rows[-1]['wrong']} wrong; "
          f"plots and summary in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
