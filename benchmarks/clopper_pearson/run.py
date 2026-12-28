"""
Clopper-Pearson certification in n2v: validity, comparison and scale.

  1. sample design    violations tolerated and the smallest certifiable rate
  2. validity         certified bound against the true rate on random networks
  3. reach sets       clopper_pearson_reach against conformal_reach
  4. black box        noise robustness of a trained CNN, with a nested specification
                     (needs scikit-learn for its digits data)

Run:  python benchmarks/clopper_pearson/run.py          (about 20 s on one core)
Exits non-zero if a bound fails more often than its stated error rate allows.
"""

import sys
import time

import numpy as np
import torch
import torch.nn as nn

from n2v.probabilistic import (
    certify_violations, clopper_pearson_reach, clopper_pearson_upper, clopper_pearson_verify,
    conformal_reach, max_violations, min_samples, nested_violation_bounds,
)
from n2v.sets import Box, HalfSpace


def numpy_fn(net):
    """The network as a function on NumPy batches."""
    def fn(x):
        with torch.no_grad():
            return net(torch.as_tensor(x, dtype=torch.float32)).numpy()
    return fn


def design():
    """What a number of draws can certify, before any model is run."""
    print("1. Sample design at beta = 1e-6\n")
    print(f"{'N':>7} {'floor (k = 0)':>14} {'k allowed, tau = 5%':>20} {'k allowed, tau = 1%':>20}")
    for n in (300, 1000, 5000, 20000):
        k5, k1 = max_violations(n, 1e-6, .05), max_violations(n, 1e-6, .01)
        print(f"{n:>7} {clopper_pearson_upper(0, n, 1e-6):>14.3%} "
              f"{'-' if k5 is None else k5:>20} {'-' if k1 is None else k1:>20}")
    print(f"draws needed at tau = 5% with no violation: {min_samples(.05, 1e-6)}\n")


def validity(n_nets=40, repeats=25, beta=0.05):
    """Compare certificates with the true violation rate, estimated from 400,000 outputs per network."""
    print(f"2. Validity: {n_nets} random networks, {repeats} certificates each, beta = {beta}\n")
    box, misses, slack = Box(-np.ones(4), np.ones(4)), 0, []
    rng = np.random.default_rng(0)
    for i in range(n_nets):
        torch.manual_seed(i)
        fn = numpy_fn(nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 1)))
        y = fn(rng.uniform(-1, 1, size=(400_000, 4)))
        spec = HalfSpace([[-1.0]], [-np.quantile(y, 1 - rng.uniform(.001, .2))])
        truth = float(np.mean(-y <= spec.g))
        for s in range(repeats):
            c = clopper_pearson_verify(fn, box, spec, n_samples=1000, beta=beta, seed=s,
                                       batch_size=1000, check_oracle=False)
            misses += c.epsilon_total < truth
            slack.append(c.epsilon_total - truth)
    total = n_nets * repeats
    # Each bound may fail with probability beta. Three standard deviations allow for chance.
    limit = total * beta + 3 * np.sqrt(total * beta * (1 - beta))
    print(f"bounds below the true rate: {misses} of {total} (expected at most {total * beta:.0f}); "
          f"mean slack {np.mean(slack):.3%}\n")
    return misses <= limit


def reach_sets():
    """Coverage, width and time next to conformal prediction, and the coverage measured on fresh
    outputs.
    """
    print("3. Reach sets of a 10-100-100-5 ReLU network, 8,000 certification draws\n")
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(10, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU(),
                        nn.Linear(100, 5)).eval()
    box = Box(-np.ones(10), np.ones(10))
    y = numpy_fn(net)(np.random.default_rng(1).uniform(-1, 1, size=(400_000, 10)))
    rows = [
        ("conformal, naive", lambda: conformal_reach(net, box, m=8000, epsilon=.001,
                                                     surrogate='naive', seed=0)),
        ("Clopper-Pearson", lambda: clopper_pearson_reach(net, box, n_samples=8000, seed=0,
                                                          training_samples=4000)),
        ("Clopper-Pearson, 10% margin", lambda: clopper_pearson_reach(
            net, box, n_samples=8000, seed=0, training_samples=4000, margin=.1)),
    ]
    print(f"{'method':<29}{'coverage':>10}{'1 - confidence':>16}{'measured':>10}"
          f"{'mean width':>12}{'time (s)':>10}")
    ok = True
    for name, run in rows:
        t = time.perf_counter()
        r = run()
        t = time.perf_counter() - t
        inside = np.mean(np.all((y >= r.lb.ravel()) & (y <= r.ub.ravel()), axis=1))
        ok &= inside >= r.coverage - 3 * np.sqrt(r.epsilon / len(y))    # y is itself a sample
        print(f"{name:<29}{r.coverage:>10.4%}{1 - r.confidence:>16.1e}{inside:>10.4%}"
              f"{np.mean(r.ub - r.lb):>12.3f}{t:>10.2f}")
    print()
    return ok


def train_digits_cnn():
    """A small CNN on the 8x8 digits that ship with scikit-learn."""
    from sklearn.datasets import load_digits
    x, y = load_digits(return_X_y=True)
    x, y = torch.tensor(x / 16, dtype=torch.float32).view(-1, 1, 8, 8), torch.tensor(y)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.Flatten(),
                        nn.Linear(512, 10))
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    for _ in range(80):
        opt.zero_grad()
        nn.functional.cross_entropy(net(x[:1200]), y[:1200]).backward()
        opt.step()
    net.eval()
    return net, x[1200:].numpy(), y[1200:].numpy()


def black_box():
    """Certify a trained classifier under noise, as a function that can only be called.

    Both properties are counted on the same draws, which the bound on their gap needs."""
    print("4. Digit CNN under Gaussian input noise, one test image, N = 1000\n")
    net, x_test, _ = train_digits_cnn()
    fn, x0 = numpy_fn(net), x_test[8]
    order = np.argsort(-fn(x0[None])[0])
    label, top2 = order[0], order[:2]
    print(f"{'sigma':>6}{'k label':>9}{'k top-2':>9}{'bound label':>13}{'bound top-2':>13}"
          f"{'gap bound':>11}  certified at 5%")
    for sigma in (.1, .2, .25, .3, .35, .4):
        noise = np.random.default_rng(0).normal(0, sigma, size=(1000, *x0.shape))
        answers = fn(x0 + noise.astype(np.float32)).argmax(1)
        strict, loose = certify_violations(answers != label), certify_violations(~np.isin(answers, top2))
        b = nested_violation_bounds(strict.n_violations, loose.n_violations, 1000, 1e-6)
        names = [s for s, c in (("label", strict), ("top-2", loose)) if c.certified]
        print(f"{sigma:>6}{strict.n_violations:>9}{loose.n_violations:>9}"
              f"{strict.violation_bound:>13.2%}{loose.violation_bound:>13.2%}{b.gap:>11.2%}"
              f"  {', '.join(names) or 'neither'}")
    print()


if __name__ == "__main__":
    start = time.perf_counter()
    design()
    ok = validity() & reach_sets()
    black_box()
    print(f"{'all bounds held' if ok else 'A BOUND FAILED'}, {time.perf_counter() - start:.0f} s")
    sys.exit(0 if ok else 1)
