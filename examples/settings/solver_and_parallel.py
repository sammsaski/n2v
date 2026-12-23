"""Choose the LP solver and run in parallel, with a small timed run of each.

n2v solves linear programs (LPs) wherever a bound of a star is needed: to decide on which side of 0 a ReLU neuron's
input lies, and to answer bounds(). The script
1. prints the five settings of the process (n2v.get_config);
2. runs one exact reach and its bounds query with each of the three HiGHS methods, and shows the three ways to name
   a solver: for the process, for a with block, for one run or one query; then names a CVXPY solver;
3. runs the exact method on one process and on worker processes (ReachConfig parallel and n_workers);
4. answers one bounds query over 100 outputs on one thread and on several threads (n2v.set_parallel).
Every change of a setting happens inside n2v.config_context, so the script leaves the settings as it found them.

Run (about 30 seconds on one machine):

    python examples/settings/solver_and_parallel.py
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn

import n2v

# The worker processes and threads of the parallel runs below.
WORKERS = min(4, os.cpu_count() or 1)


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n=== {text} ===")


def small_network():
    """4 inputs, two hidden layers of 16 ReLU neurons, 3 outputs; weights drawn with a fixed seed."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))
    return model.eval()


def wide_network():
    """20 inputs, two hidden layers of 100 ReLU neurons, 100 outputs; weights drawn with a fixed seed."""
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(20, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU(), nn.Linear(100, 100))
    return model.eval()


def box_star(dimension, radius):
    """The box [-radius, radius]^dimension as a Star."""
    return n2v.Star.from_bounds(np.full(dimension, -radius), np.full(dimension, radius))


def timed_bounds(result, **arguments):
    """The bounds of a reach result and the seconds they took."""
    start = time.perf_counter()
    lower, upper = result.bounds(**arguments)
    return lower, upper, time.perf_counter() - start


def choose_the_solver(model):
    """Part 2: the three HiGHS methods on one exact run, and the ways to name a solver."""
    heading("The LP solver")
    input_set = box_star(4, 0.25)
    # 'highs' lets HiGHS choose its method, 'highs-ds' is its dual simplex and 'highs-ipm' its interior point method.
    # 'highs' runs on the direct HiGHS interface (highspy, where it is installed), which builds one model for a batch
    # of LPs over the same rows; the other two run through scipy.optimize.linprog.
    print(f"{'solver':<10} {'sets':>5} {'reach s':>8} {'bounds s':>9}   output bounds")
    results = {}
    for solver in ("highs", "highs-ds", "highs-ipm"):
        # One run and one query with a named solver: ReachConfig(lp_solver=...) and bounds(lp_solver=...).
        config = n2v.ReachConfig(method="exact", lp_solver=solver)
        result = n2v.reach(model, input_set, "exact", config=config)
        lower, upper, seconds = timed_bounds(result, lp_solver=solver)
        results[solver] = (lower, upper)
        print(f"{solver:<10} {len(result):5d} {result.seconds:8.3f} {seconds:9.3f}   "
              f"{np.round(lower, 4)} to {np.round(upper, 4)}")
    same = all(np.allclose(results[name][0], results["highs"][0]) and np.allclose(results[name][1], results["highs"][1])
               for name in results)
    print(f"the three methods give the same bounds (to numpy's default tolerance): {same}")

    # The solver of every LP that names none, for the whole process ...
    with n2v.config_context():  # only saves the settings, and restores them at the end of the block
        n2v.set_lp_solver("highs-ds")
        print(f"\nafter n2v.set_lp_solver('highs-ds'): lp_solver = {n2v.get_config()['lp_solver']!r}")
    # ... or for the length of a with block.
    with n2v.config_context(lp_solver="highs-ipm"):
        print(f"inside n2v.config_context(lp_solver='highs-ipm'): lp_solver = {n2v.get_config()['lp_solver']!r}")
    print(f"after both blocks: lp_solver = {n2v.get_config()['lp_solver']!r}")

    # A solver that CVXPY runs is named by its CVXPY name. A bound is still computed with HiGHS: n2v proves each
    # bound from the multipliers that HiGHS returns, and logs a warning that says so.
    print("\nNaming a CVXPY solver, CLARABEL:", flush=True)
    try:
        with n2v.config_context(lp_solver="CLARABEL"):
            result = n2v.reach(model, input_set, "exact")
            lower, upper, seconds = timed_bounds(result)
        print(f"  {len(result)} sets, the same bounds as with 'highs': "
              f"{np.allclose(lower, results['highs'][0]) and np.allclose(upper, results['highs'][1])}")
    except n2v.UnsupportedError as refusal:
        print(f"  refused: {refusal}")


def worker_processes(model):
    """Part 3: the exact method on one process and on worker processes."""
    heading("Worker processes for the exact method")
    input_set = box_star(4, 0.5)
    # With a ReachConfig, its fields parallel and n_workers decide. Without one, the settings decide: after
    # n2v.set_parallel(True) the exact rule also uses worker processes, as many as the setting n_workers.
    runs = [("one process", n2v.ReachConfig(method="exact")),
            (f"{WORKERS} processes", n2v.ReachConfig(method="exact", parallel=True, n_workers=WORKERS))]
    for name, config in runs:
        result = n2v.reach(model, input_set, "exact", config=config)
        print(f"{name:<12} {len(result)} sets in {result.seconds:.2f} seconds")
    print("\nThe record of the last run: the stars that enter a ReLU layer are shared among the workers, so ReLU_2,")
    print("which receives one star, runs on one process, and ReLU_4 on all of them.")
    print(result.record)


def threads_for_bounds():
    """Part 4: one bounds query over 100 outputs on one thread and on several threads."""
    heading("Threads for the LPs of a bounds query")
    result = n2v.reach(wide_network(), box_star(20, 0.05), "approx")
    print(f"the approximate reach gives {len(result)} star with {result.sets[0].dim} outputs: "
          f"bounds() solves two LPs per output")
    with n2v.config_context():
        for enabled, workers in ((False, 1), (True, WORKERS)):
            n2v.set_parallel(enabled, n_workers=workers)
            lower, upper, seconds = timed_bounds(result)
            print(f"n2v.set_parallel({enabled}, n_workers={workers}): {seconds:.2f} seconds")
    print(f"\nsettings after the block: {n2v.get_config()}")
    print("By default ('auto') a query over at least parallel_threshold outputs runs on threads, with at most")
    print("n_workers of them.")


def main():
    heading("The settings of the process")
    print(n2v.get_config())

    model = small_network()
    choose_the_solver(model)
    worker_processes(model)
    threads_for_bounds()


if __name__ == "__main__":
    main()
