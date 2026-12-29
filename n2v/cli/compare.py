"""`n2v compare`: what changed between two tables of `n2v batch`, or of VNN-COMP.

    n2v compare old.csv new.csv

One of the two or both can be a `results.csv` of the competition, which has no header and six columns: benchmark,
network, property, seconds to prepare, result, seconds. It does not hold the time limits, so an answer that came after
the limit counts here, but not in the scoring of the competition.

A question that is sat in one row and unsat in another is a contradiction. It comes first in the output and
gives the exit code 1. One of the two answers is wrong, or they differ by the rounding of a run: a sat is an output that
the network gave when it ran in its own number type, and an unsat speaks about the network without rounding.
"""

import argparse
import collections
import csv
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from n2v.cli.batch import VERDICTS, UsageError, changed_settings, read_table, settings_path

_ANSWERS = ("sat", "unsat")


def _official_verdict(result: str) -> str:
    """The verdict of `n2v batch` for a result of the competition."""
    result = result.strip().lower()
    if result in ("sat", "unsat", "unknown"):
        return result
    if result in ("timeout", "run_instance_timeout"):
        return "timed-out"
    if result.startswith(("error", "no_result", "prepare_instance")):
        return "error"
    raise UsageError(f"unknown result {result!r} in a table of the competition")


def _inside(text: str, folder: str) -> str:
    """The paths of a network column or a property column without everything up to the folder `onnx` or `vnnlib`."""
    return re.sub(rf"(?:[^'\"]*/)?{folder}/", "", text).removeprefix("./")


def _official(path: str) -> Optional[List[Dict[str, str]]]:
    """The rows of a table of the competition with the columns of `n2v batch` and their `benchmark`, or None for
    another file."""
    try:
        with open(path, newline="", encoding="utf-8") as file:
            lines = list(csv.reader(file))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    if not lines or any(len(line) != 6 for line in lines):
        return None
    rows, folder_of, seen = [], {}, collections.Counter()
    for benchmark, onnx, vnnlib, _, result, seconds in lines:
        name = _inside(onnx, "onnx"), _inside(vnnlib, "vnnlib")
        folder = vnnlib.rpartition("/vnnlib/")[0]
        if folder_of.setdefault(name, folder) != folder:
            raise UsageError(f"{path}: {' '.join(name)} is a question in {folder_of[name]} and in {folder}. "
                             "Compare one benchmark at a time")
        rows.append({"benchmark": benchmark, "onnx": name[0], "vnnlib": name[1], "repeat": str(seen[name]),
                     "verdict": _official_verdict(result), "seconds": seconds or "nan"})
        seen[name] += 1
    return rows


def _read(old: str, new: str) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """The rows of both tables. If one is of the competition, both get the short names of the questions, and a table of
    the competition keeps only the benchmarks of which the other table has a question."""
    official = [_official(path) for path in (old, new)]
    tables = [read_table(path) if rows is None else rows for path, rows in zip((old, new), official)]
    if official == [None, None]:
        return tables[0], tables[1]
    names = []
    for rows in tables:
        for row in rows:
            row["onnx"], row["vnnlib"] = _inside(row["onnx"], "onnx"), _inside(row["vnnlib"], "vnnlib")
        names.append({(row["onnx"], row["vnnlib"]) for row in rows})
    for i, rows in enumerate(official):
        if rows is not None:
            asked = {row["benchmark"] for row in rows if (row["onnx"], row["vnnlib"]) in names[1 - i]}
            tables[i] = [row for row in rows if row["benchmark"] in asked]
    return tables[0], tables[1]


def _settings(path: str) -> Dict[str, Any]:
    try:
        return json.loads(settings_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):       # a table can come without its settings
        return {}


def _name(row: Mapping[str, str]) -> str:
    run = "" if row["repeat"] == "0" else f", run {row['repeat']}"
    return f"{row['onnx']} {row['vnnlib']}{run}"


def _change(old: Mapping[str, str], new: Mapping[str, str]) -> str:
    return (f"  {_name(old)}: {old['verdict']} ({float(old['seconds']):.1f} s), "
            f"now {new['verdict']} ({float(new['seconds']):.1f} s)")


def _contradictions(tables: List[List[Dict[str, str]]]) -> List[str]:
    """One line per question with both answers, over all runs of both tables."""
    answers = collections.defaultdict(lambda: (set(), set()))
    for number, rows in enumerate(tables):
        for row in rows:
            if row["verdict"] in _ANSWERS:
                answers[row["onnx"], row["vnnlib"]][number].add(row["verdict"])
    lines = []
    for (onnx, vnnlib), (old, new) in answers.items():
        if len(old | new) > 1:
            inside = [name for name, own in (("first", old), ("second", new)) if len(own) > 1]
            text = (f"sat and unsat in the {' and in the '.join(inside)} table" if inside
                    else f"{min(old)}, now {min(new)}")
            lines.append(f"  {onnx} {vnnlib}: {text}")
    return lines


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("old", metavar="OLD", help="a table of n2v batch, or a results.csv of VNN-COMP")
    parser.add_argument("new", metavar="NEW", help="the table to compare with it")


def command(args: argparse.Namespace) -> int:
    """`n2v compare` with its parsed arguments: print the changes, and return 1 for a contradiction, 0 without one."""
    old_rows, new_rows = _read(args.old, args.new)
    old = {(r["onnx"], r["vnnlib"], r["repeat"]): r for r in old_rows}
    new = {(r["onnx"], r["vnnlib"], r["repeat"]): r for r in new_rows}
    both = [(old[key], new[key]) for key in old if key in new]
    if not both:
        raise UsageError(f"{args.old} and {args.new} have no question in common")
    contradictions = _contradictions([old_rows, new_rows])
    if contradictions:
        plural = "S" if len(contradictions) > 1 else ""
        print(f"{len(contradictions)} CONTRADICTION{plural}: sat and unsat for the same question")
        print(*contradictions, sep="\n")
    else:
        print("no contradiction")

    counts = [collections.Counter(row["verdict"] for row in rows) for rows in (old_rows, new_rows)]
    width = max(len(v) for v in VERDICTS) + 2
    print()
    for verdict in VERDICTS:
        if counts[0][verdict] or counts[1][verdict]:
            print(f"{verdict:{width}}{counts[0][verdict]:6}{counts[1][verdict]:6}")

    gained = [(a, b) for a, b in both if a["verdict"] not in _ANSWERS and b["verdict"] in _ANSWERS]
    lost = [(a, b) for a, b in both if a["verdict"] in _ANSWERS and b["verdict"] not in _ANSWERS]
    for name, rows in (("gained", gained), ("lost", lost)):
        print(f"\n{len(rows)} {name}", *(_change(a, b) for a, b in rows), sep="\n")
    kept = [(float(a["seconds"]), float(b["seconds"])) for a, b in both
            if a["verdict"] in _ANSWERS and b["verdict"] in _ANSWERS]
    print(f"\n{len(kept)} answered in both: {sum(a for a, _ in kept):.1f} s, now {sum(b for _, b in kept):.1f} s")

    alone = len(old) - len(both), len(new) - len(both)
    if any(alone):
        print(f"{alone[0]} {'question is' if alone[0] == 1 else 'questions are'} only in the first table, {alone[1]} "
              f"{'is' if alone[1] == 1 else 'are'} only in the second")
    changes = changed_settings(_settings(args.old), _settings(args.new))
    if changes:
        print("\nother settings", *(f"  {name}: {a!r}, now {b!r}" for name, a, b in changes), sep="\n")
    return int(bool(contradictions))
