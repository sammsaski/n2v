"""Benchmark of the closed-loop reachability of n2v.nncs on nonlinear plants from the examples of NNV.

Each system runs with the default settings. "Widths of the sets" are those of the last sample, one per state, and
"simulated" is the spread of 200 trajectories there. No set can be narrower than the simulated spread, so the two
show how much the method adds. "Runs outside" counts the trajectories that leave the bounds at a sample; it must be 0.

Run (under a minute; the rows run in parallel processes):

    python benchmarks/nncs/run_nonlinear.py [--jobs 4]
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "control"))
import systems  # noqa: E402

RUNS = [("cruise control with friction", "cruise_control", dict(friction=True, substeps=2)),
        ("single pendulum", "single_pendulum", {}),
        ("mountain car", "mountain_car", {}),
        *((f"Sherlock {number}", "sherlock", dict(number=number)) for number in (1, 2, 3, 4))]


def row(label, name, options):
    """One line of the table."""
    problem = getattr(systems, name)(**options)
    reference = problem.reference or None
    if problem.unsafe is None:
        verdict, reach = "-", problem.system.reach(problem.initial, problem.steps, reference=reference)
    else:
        result = problem.system.verify(problem.initial, problem.unsafe, problem.steps, reference=reference)
        verdict, reach = result.verdict, result.reach
    lb, ub = reach.bounds()
    starts = np.random.default_rng(1).uniform(*problem.initial.bounds(), size=(200, problem.initial.dim))
    runs = problem.system.simulate(starts, problem.steps, reference=reference).states[:, :len(lb)]
    outside = int(np.sum(np.any((runs < lb) | (runs > ub), axis=(1, 2))))

    def text(widths):
        return ", ".join(f"{width:.3g}" for width in widths)
    return (f"| {label} | {problem.steps} | {verdict} | {reach.seconds:.1f} | {text(ub[-1] - lb[-1])} | "
            f"{text(np.ptp(runs[:, -1], axis=0))} | {outside} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=4, help="processes to use")
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        rows = [pool.submit(row, *run) for run in RUNS]
        print("| System | Steps | Verdict | Time (s) | Widths of the sets | Simulated | Runs outside |")
        print("|---|---|---|---|---|---|---|")
        for line in rows:
            print(line.result(), flush=True)


if __name__ == "__main__":
    main()
