#!/usr/bin/env python3
"""Build the reference answers of a VNN-COMP year from the published results of its tools.

The reference answer of an instance is the consensus of the tools that are sound and complete
(`TOOLS`): the majority of their decided answers. A tie is `contested`. An instance that none
of them decided gets no row.

`TOOLS_DIR` holds one folder per tool, and in it one file per benchmark in the format of the
competition's results (no header: benchmark, network, property, prepare time, result, run time).
The file that is written has the columns `benchmark`, `onnx`, `vnnlib` (the instance, as
`benchmarks/compare.py` keys it), `answer` (`sat`, `unsat` or `contested`) and the
votes `sat` and `unsat`.

Usage:
    python benchmarks/reference/build.py TOOLS_DIR --out benchmarks/reference/vnncomp2025.csv
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:      # so that `benchmarks.compare` imports when this file is run as a script
    sys.path.insert(0, str(_REPO))
from benchmarks.compare import reference_key  # noqa: E402

TOOLS = ("alpha_beta_crown", "neuralsat", "nnenum", "pyrat")
COLUMNS = ["benchmark", "onnx", "vnnlib", "answer", "sat", "unsat"]


def verdict(word):
    """`sat` or `unsat` for a decided result word of the competition (`violated` and `holds`
    are its other spellings), None for every other word."""
    word = (word or "").strip().lower()
    if word in ("sat", "violated"):
        return "sat"
    if word in ("unsat", "holds"):
        return "unsat"
    return None


def read_tool(folder):
    """The decided answers of one tool: `{instance key: 'sat' or 'unsat'}` from every results file
    in `folder`."""
    answers = {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".csv"):
            continue
        with open(os.path.join(folder, name), newline="") as f:
            for row in csv.reader(f):
                if len(row) >= 5 and verdict(row[4]):
                    answers[reference_key(row[0], row[1], row[2])] = verdict(row[4])
    return answers


def consensus(votes):
    """The answer of a list of decided answers: the majority, `contested` on a tie, None when the
    list is empty."""
    count = Counter(votes)
    if count["sat"] == count["unsat"]:
        return "contested" if votes else None
    return "sat" if count["sat"] > count["unsat"] else "unsat"


def build(tools_dir, tools=TOOLS):
    """The rows of the reference file, sorted by instance."""
    votes = defaultdict(list)
    for tool in tools:
        for key, answer in read_tool(os.path.join(tools_dir, tool)).items():
            votes[key].append(answer)
    return [{"benchmark": key[0], "onnx": key[1], "vnnlib": key[2], "answer": consensus(answers),
             "sat": answers.count("sat"), "unsat": answers.count("unsat")}
            for key, answers in sorted(votes.items())]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tools_dir", help="folder with one folder of results files per tool")
    ap.add_argument("--out", required=True, help="the reference file to write")
    args = ap.parse_args(argv)
    rows = build(args.tools_dir)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    count = Counter(row["answer"] for row in rows)
    print(f"{len(rows)} instances: sat {count['sat']}, unsat {count['unsat']}, contested {count['contested']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
