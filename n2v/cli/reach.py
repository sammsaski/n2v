"""`n2v reach`: bounds of the outputs of a network over the input regions of a property.

    n2v reach PROPERTY --network PATH [--method approx|exact] [--out FILE] [--timeout SECONDS] [--workers N]

The unsafe outputs of the property play no part. The bounds hold for every input of a region, and the printed decimals
are rounded outward.
"""

import argparse
import csv
import decimal
import math
import os
import sys
import time
from typing import List, Tuple

import numpy as np

from n2v import _budget
from n2v._api.verify import reach_region
from n2v.cli.settings import UsageError, read_methods
from n2v.errors import UnsupportedError
from n2v.nn import NeuralNetwork
from n2v.specs import Spec
from n2v.utils.load_vnnlib import load_vnnlib

_DIGITS = 6


def outward(value: float, up: bool) -> str:
    """The value with six digits, rounded up for an upper bound and down for a lower one."""
    if not math.isfinite(value):
        return str(value)
    context = decimal.Context(prec=_DIGITS, rounding=decimal.ROUND_CEILING if up else decimal.ROUND_FLOOR)
    shown = context.create_decimal(decimal.Decimal(float(value))).normalize(context)
    return "0" if shown == 0 else f"{shown:f}" if -5 <= shown.adjusted() <= 8 else f"{shown:e}"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("property", metavar="PROPERTY", help="a VNN-LIB file, whose input regions are taken")
    parser.add_argument("--network", action="append", default=[], metavar="PATH",
                        help="the ONNX file; NAME=PATH as for n2v verify works too")
    parser.add_argument("--method", choices=("approx", "exact"), default="approx",
                        help="approx for sets that hold every output, exact for the reachable set itself; approx by "
                             "default")
    parser.add_argument("--out", metavar="FILE", help="write the bounds to a CSV file as well, with every digit")
    parser.add_argument("--timeout", type=float, metavar="SECONDS", help="stop after this time; no limit by default")
    parser.add_argument("--workers", type=int, default=1, metavar="N",
                        help="the cores of the exact method; 1 by default")


def _network(paths: List[str]) -> str:
    if len(paths) != 1:
        raise UsageError(f"n2v reach takes one --network, got {len(paths)}")
    path = paths[0]
    if not os.path.isfile(path) and "=" in path:
        path = path.split("=", 1)[1]
    if not os.path.isfile(path):
        raise UsageError(f"there is no network {path}")
    return path


def _print(name: str, low: np.ndarray, high: np.ndarray) -> None:
    rows = [(f"Y_{i}", outward(a, False), outward(b, True)) for i, (a, b) in enumerate(zip(low, high))]
    rows.insert(0, ("", "lower", "upper"))
    widths = [max(len(row[k]) for row in rows) for k in range(3)]
    print(name)
    for row in rows:
        print("  ".join([row[0].ljust(widths[0]), row[1].rjust(widths[1]), row[2].rjust(widths[2])]))


def command(args: argparse.Namespace) -> int:
    """`n2v reach` with its parsed arguments."""
    path = _network(args.network)
    if args.timeout is not None and not 0 < args.timeout < math.inf:
        raise UsageError(f"--timeout is a positive number of seconds, got {args.timeout!r}")
    if args.workers < 1:
        raise UsageError(f"--workers is at least 1, got {args.workers}")
    config, = read_methods([args.method], args.workers)
    results: List[Tuple[np.ndarray, np.ndarray]] = []
    lines: List[str] = []
    try:
        with _budget.time_limit(args.timeout):
            declared = load_vnnlib(args.property)
            if declared.get("format") in ("nonlinear", "relational"):
                raise UnsupportedError(f"{args.property} is no linear property of one network")
            regions = Spec.from_vnnlib(declared).regions
            net = NeuralNetwork.from_onnx(path)
            for index, region in enumerate(regions):
                started = time.monotonic()
                _, sets = reach_region(net, region, config)
                results.append(tuple(np.asarray(b).reshape(-1) for b in sets.bounds()))
                count = f"{len(sets)} set{'' if len(sets) == 1 else 's'}"
                lines.append(f"region {index + 1} of {len(regions)}: {args.method}, {count}, "
                             f"{time.monotonic() - started:.1f} s")
    except _budget.TimeIsUp:
        print(f"n2v reach: the time limit of {args.timeout:g} s was over", file=sys.stderr)
        return 1
    except (UnsupportedError, OSError, ValueError) as error:
        print(f"n2v reach: {error}", file=sys.stderr)
        return 1
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("region", "output", "lower", "upper"))
            for index, (low, high) in enumerate(results):
                writer.writerows((index, i, repr(float(a)), repr(float(b))) for i, (a, b) in enumerate(zip(low, high)))
    for line, (low, high) in zip(lines, results):
        _print(line, low, high)
    return 0
