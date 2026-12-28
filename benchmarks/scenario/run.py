"""Scenario approach: how sharp are its bounds, and when is it the better choice?

    python benchmarks/scenario/run.py

1. Bounds      scenario against Clopper-Pearson for a fixed specification.
2. Reach sets  the same total number of model evaluations for every method, on
               ReLU networks with 2 to 50 outputs, checked on fresh samples.
3. One input   robustness of a digit classifier around single test images.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from n2v import NeuralNetwork
from n2v.probabilistic import (
    clopper_pearson_upper,
    clopper_pearson_verify,
    max_violations,
    scenario_max_violations,
    scenario_upper,
    scenario_verify,
)
from n2v.sets import Box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clopper_pearson"))
from run import numpy_fn, train_digits_cnn  # noqa: E402

BETA = 1e-6


def bounds():
    """The two bounds next to each other. The scenario bound covers more cases and is a little larger."""
    print("1. Upper bound on the violation probability, N = 1000, beta = 1e-6\n")
    print(f"{'violations':>11}{'scenario':>10}{'Clopper-Pearson':>17}")
    for k in (0, 5, 16, 20, 100):
        print(f"{k:>11}{scenario_upper(k, 1000, BETA):>10.3%}"
              f"{clopper_pearson_upper(k, 1000, BETA):>17.3%}")
    print(f"\nviolations allowed at 5%: scenario {scenario_max_violations(1000, BETA, .05)}, "
          f"Clopper-Pearson {max_violations(1000, BETA, .05)}\n")


def reach_sets(budget=4000):
    """Coverage and width for a growing number of outputs, with the same number of model evaluations."""
    print(f"2. Reach sets of 10-64-64-d ReLU networks, {budget} model evaluations each\n")
    print(f"{'d':>4}  {'method':<18}{'coverage':>10}{'measured':>10}{'mean width':>12}{'time (s)':>10}")
    ok, box = True, Box(-np.ones(10), np.ones(10))
    for d in (2, 5, 10, 50):
        torch.manual_seed(d)
        module = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                               nn.Linear(64, d)).eval()
        net = NeuralNetwork(module)
        x = np.random.default_rng(99).uniform(-1, 1, size=(200_000, 10)).astype(np.float32)
        y = numpy_fn(module)(x)
        # Clopper-Pearson needs separate draws to shape the box, so it certifies with half of them.
        half = dict(n_samples=budget // 2, training_samples=budget // 2)
        for name, method, kw in (("scenario", "scenario", dict(n_samples=budget)),
                                 ("Clopper-Pearson", "clopper_pearson", half),
                                 ("  + 10% margin", "clopper_pearson", dict(half, margin=.1))):
            t = time.time()
            r = net.reach(box, method=method, beta=BETA, seed=0, **kw)
            t = time.time() - t
            inside = np.mean(np.all((y >= r.lb.ravel()) & (y <= r.ub.ravel()), axis=1))
            ok &= inside >= r.coverage - 3 * np.sqrt(r.epsilon / len(y))
            print(f"{d:>4}  {name:<18}{r.coverage:>10.3%}{inside:>10.3%}"
                  f"{np.mean(r.ub - r.lb):>12.3f}{t:>10.2f}")
    print()
    return ok


def single_inputs():
    """Certify a trained classifier around single images with both bounds."""
    print("3. Digit CNN, uniform noise of radius r around one test image, N = 1000\n")
    net, x_test, _ = train_digits_cnn()
    fn = numpy_fn(net)
    print(f"{'image':>6}{'r':>6}{'verdict':>10}{'scenario':>10}{'Clopper-Pearson':>17}  bound within 5%")
    for image in (0, 8, 11):
        x0 = x_test[image]
        label = fn(x0[None])[0].argmax()
        for r in (.2, .4, .6):
            def noisy(n, rng):
                return x0 + rng.uniform(-r, r, size=(n, *x0.shape)).astype(np.float32)
            a = scenario_verify(fn, noisy, lambda y: y.argmax(1) != label, seed=0)
            b = clopper_pearson_verify(fn, noisy, lambda y: y.argmax(1) != label, seed=0)
            within = [name for name, answer in (("scenario", a), ("Clopper-Pearson", b))
                      if answer.epsilon_total <= .05]
            print(f"{image:>6}{r:>6}{a.verdict:>10}{a.epsilon_total:>10.2%}{b.epsilon_total:>17.2%}"
                  f"  {' and '.join(within) or 'neither'}")
    print()


if __name__ == "__main__":
    torch.set_num_threads(1)
    start = time.time()
    bounds()
    ok = reach_sets()
    single_inputs()
    print(f"{'all bounds held' if ok else 'A BOUND FAILED'}, {time.time() - start:.0f} s")
    sys.exit(not ok)
