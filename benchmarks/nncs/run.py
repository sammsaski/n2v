"""Benchmark of the closed-loop reachability of n2v.nncs on two control systems from the examples of NNV.

The first table verifies each system with the settings a user would choose from. Every run is checked against 100
simulated trajectories, which must lie in its bounds.

The second table shows what the shared variables are worth. n2v keeps the state and the control of a step over the
same predicate variables. It is compared with two simpler ways to take a step:
  box          the state is replaced by its box after every step, as NNV's LinearNNCS does for 'approx-star'
  independent  the control is added as if it did not depend on the state, a Minkowski sum

Run (about a minute; the rows run in parallel processes):

    python benchmarks/nncs/run.py [--jobs 4]
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import n2v

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "control"))
import systems  # noqa: E402

ZONOTOPE = n2v.ReachConfig(method="approx", bounds_prepass="zonotope")
# What NNCS uses by default: a linear program for the input of every ReLU.
TIGHT = n2v.ReachConfig(method="approx", relax_method="area", relax_factor=1e-9)
ESTIMATES = n2v.ReachConfig(method="approx")
EXPRESSIONS = {"cruise_control": ("distance margin (m)", np.array([[1, 0, 0, -1, -1.4, 0]]), 10.0),
               "inverted_pendulum": ("state 1", np.array([[1.0, 0, 0, 0]]), 0.0)}

RUNS = [
    ("cruise_control", 50, "approx", {}),
    ("cruise_control", 50, "approx, max_variables=60", dict(max_variables=60)),
    ("cruise_control", 50, "approx, zonotope prepass", dict(config=ZONOTOPE)),
    ("cruise_control", 50, "approx, estimates", dict(config=ESTIMATES)),
    ("cruise_control", 10, "exact", dict(method="exact")),
    ("inverted_pendulum", 30, "approx", {}),
    ("inverted_pendulum", 30, "exact", dict(method="exact")),
]
STEPS = {"cruise_control": (1, 5, 10, 20, 50), "inverted_pendulum": (1, 5, 10, 20, 30)}
WAYS = ("shared", "box", "independent")


def verify(name, steps, label, options):
    """One row of the first table."""
    problem = getattr(systems, name)()
    reference = problem.reference or None
    result = problem.system.verify(problem.initial, problem.unsafe, steps, reference=reference, **options)
    lb, ub = result.reach.bounds()
    starts = np.random.default_rng(1).uniform(*problem.initial.bounds(), size=(100, problem.initial.dim))
    runs = problem.system.simulate(starts, steps, reference=reference).states[:, :len(lb)]
    outside = int(np.sum(np.any((runs < lb) | (runs > ub), axis=(1, 2))))
    _, W, offset = EXPRESSIONS[name]
    low, high = (bound[-1, 0] - offset for bound in result.reach.bounds(W))
    most = max(len(stars) for stars in result.reach.states)
    return (f"| {name} | {steps} | {label} | {result.verdict} | {result.seconds:.1f} | {most} | "
            f"[{low:.4g}, {high:.4g}] | {outside} |")


def widths(name, way):
    """The width of the expression at the times of STEPS, None where the run was stopped."""
    problem = getattr(systems, name)()
    plant, system = problem.system.plant, problem.system
    W, reference, out = EXPRESSIONS[name][1], np.array(problem.reference), []
    started = time.perf_counter()
    if way == "shared":
        lb, ub = system.reach(problem.initial, max(STEPS[name]), reference=reference).bounds(W)
        return [float(ub[k, 0] - lb[k, 0]) for k in STEPS[name]]
    reads = np.vstack([np.zeros((reference.size, plant.num_states)), plant.C])
    offset = np.concatenate([reference, np.zeros(plant.num_outputs)])
    state = problem.initial.to_star()
    n, m = plant.num_states, plant.num_inputs
    for k in range(1, max(STEPS[name]) + 1):
        if way == "box":
            state = n2v.Box(*state.bounds()).to_star()
            # One step from a box, through the public class: nothing is shared with the step before.
            state, = system.reach(state, 1, reference=reference).states[1]
        else:
            control, = n2v.reach(system.controller, state.affine_map(reads, offset), "approx", config=TIGHT)
            held = control.affine_map(np.vstack([np.zeros((n, m)), np.eye(m)]))
            state, _ = plant.reach_step(state.affine_map(np.eye(n + m, n)).minkowski_sum(held), k)
        if k in STEPS[name]:
            low, high = state.affine_map(W).bounds()
            out.append(float(high[0] - low[0]))
        if time.perf_counter() - started > 40 or state.num_generators > 1500:
            break
    return out + [None] * (len(STEPS[name]) - len(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=4, help="processes to use")
    jobs = parser.parse_args().jobs
    with ProcessPoolExecutor(jobs) as pool:
        rows = [pool.submit(verify, *run) for run in RUNS]
        cells = {(name, way): pool.submit(widths, name, way) for name in STEPS for way in WAYS}
        print("| System | Steps | Method | Verdict | Time (s) | Stars | Final range | Runs outside |")
        print("|---|---|---|---|---|---|---|---|")
        for row in rows:
            print(row.result(), flush=True)
        for name, steps in STEPS.items():
            print(f"\nWidth of the {EXPRESSIONS[name][0]} after a number of steps, {name}:\n")
            print("| Way | " + " | ".join(map(str, steps)) + " |\n|---|" + "---|" * len(steps))
            for way in WAYS:
                values = ("stopped" if v is None else f"{v:.4g}" for v in cells[name, way].result())
                print(f"| {way} | " + " | ".join(values) + " |", flush=True)


if __name__ == "__main__":
    main()
