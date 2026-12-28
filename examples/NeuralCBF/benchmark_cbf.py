"""Benchmark neural CBF verification over plants and barrier architectures.

    python examples/NeuralCBF/benchmark_cbf.py
    python examples/NeuralCBF/benchmark_cbf.py --systems van-der-pol --out r.json
    python examples/NeuralCBF/benchmark_cbf.py --systems double-pendulum \
        --barriers tanh silu --bounds crown interval

For each plant, networks with tanh, SiLU and ReLU units and two kinds of KAN are
fitted to the same quadratic barrier (fixed seeds) and passed to the same
``verify_cbf`` call.  Every verdict is then checked independently:

* a VERIFIED barrier is searched for violations at ``--samples`` random states,
  and any hit is reported as an error;
* a counterexample is re-evaluated with autograd.

The plant with four states takes minutes and only runs when it is named.
"""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

from n2v.cbf import verify_cbf
from systems import SYSTEMS, architectures, controller, fit_barrier, regions


def slack(h, system, policy, alpha, X):
    """``h`` and ``dh/dt + alpha h`` at the rows of ``X``, without n2v bounds."""
    x = torch.as_tensor(X, dtype=torch.float64).requires_grad_()
    y = h(x)[:, 0]
    g, = torch.autograd.grad(y.sum(), x)
    g, y, n = g.numpy(), y.detach().numpy(), len(X)
    d = sum(g[:, i] * np.broadcast_to(f, n) for i, f in enumerate(system.f(X.T)))
    if system.g is not None:
        G = np.array([[np.broadcast_to(v, n) for v in row] for row in system.g(X.T)])
        v = np.einsum("ni,ijn->nj", g, G)
        if policy is None:
            d = d + np.maximum(v * system.u_lb, v * system.u_ub).sum(1)
        else:
            with torch.no_grad():
                d = d + (v * policy(torch.as_tensor(X)).numpy()).sum(1)
    return y, d + alpha * y


def is_consistent(result, h, system, policy, alpha, initial, unsafe, samples):
    """Check a verdict without n2v bounds: random states for a proof, the network and dynamics
    themselves for a counterexample.
    """
    rng = np.random.default_rng(1)
    if result.verdict == "VERIFIED":
        y, s = slack(h, system, policy, alpha,
                     rng.uniform(system.lb, system.ub, size=(samples, system.dim)))

        def h_on(box):
            X = rng.uniform(box.lb.ravel(), box.ub.ravel(), size=(samples // 10, system.dim))
            return slack(h, system, policy, alpha, X)[0]
        return bool(np.all(s[y >= 0] >= -1e-9) and np.all(h_on(initial) >= -1e-9)
                    and all(np.all(h_on(b) < 0) for b in unsafe))
    c = result.conditions["derivative"].counterexample
    if c is None:
        return True
    y, s = slack(h, system, policy, alpha, c[None])
    return bool(y[0] >= 0 and s[0] < 0)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--systems", nargs="+", choices=list(SYSTEMS),
                   default=["pendulum", "van-der-pol", "rigid-body"])
    p.add_argument("--barriers", nargs="+", choices=list(architectures(2)),
                   default=list(architectures(2)))
    p.add_argument("--bounds", nargs="+", choices=["crown", "interval"],
                   default=["crown"], help="give both to compare them")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--timeout", type=float, default=60.0, help="seconds per barrier")
    p.add_argument("--samples", type=int, default=200_000)
    p.add_argument("--out", type=Path, help="write the results as JSON")
    a = p.parse_args()
    rows = []
    for name in a.systems:
        system, P, K = SYSTEMS[name]()
        initial, unsafe = regions(system, P)
        modes = [("none", None)] if K is None else [("loop", controller(K)), ("best", None)]
        print(f"\n{name} ({system.dim} states)\n  {'barrier':<10} {'input':<6} {'bounds':<9} "
              f"{'verdict':<10} {'failed':<14} {'boxes':>8} {'time':>8}  check")
        for arch, net in architectures(system.dim).items():
            if arch not in a.barriers:
                continue
            h = fit_barrier(net, system, P)
            for (mode, policy), bounds in product(modes, a.bounds):
                start = time.perf_counter()
                r = verify_cbf(h, system, initial=initial, unsafe=unsafe, bounds=bounds,
                               controller=policy, alpha=a.alpha, timeout_s=a.timeout)
                seconds = time.perf_counter() - start
                bad = [c for c, v in r.conditions.items() if v.verdict != "VERIFIED"]
                ok = is_consistent(r, h, system, policy, a.alpha, initial, unsafe,
                                   a.samples)
                boxes = sum(c.boxes for c in r.conditions.values())
                rows.append({"system": name, "states": system.dim, "barrier": arch,
                             "input": mode, "bounds": bounds, "verdict": r.verdict,
                             "failed": bad, "boxes": boxes, "time_s": seconds,
                             "derivative": r.conditions["derivative"].verdict,
                             "consistent": ok})
                print(f"  {arch:<10} {mode:<6} {bounds:<9} {r.verdict:<10} "
                      f"{','.join(bad) or '-':<14} {boxes:>8} {seconds:>7.2f}s  "
                      f"{'ok' if ok else 'INCONSISTENT'}", flush=True)
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))
    if not all(r["consistent"] for r in rows):
        raise SystemExit("a verdict disagrees with the independent check")


if __name__ == "__main__":
    main()
