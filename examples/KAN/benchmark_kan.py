"""Benchmark every KAN method on trained networks with known answers.

    python examples/KAN/benchmark_kan.py                 # full run
    python examples/KAN/benchmark_kan.py --step 6        # every 6th query
    python examples/KAN/benchmark_kan.py --out results.json

Each network comes with queries and the verdicts of an independent
implementation (Wooding and Johnson, ICLR 2027).  The table reports, per method:

* ``ver`` / ``fal`` / ``unk``: verdicts;
* ``wrong``: verdicts contradicting a reference, which must be 0;
* ``tight``: mean certified margin relative to the best method, over the queries
  verified by at least one method (1 = as good as the best, negative = far from a
  proof on average). Not given for beta-crown, which stops as soon as the margin
  is positive;
* ``time``: mean seconds per query.

A second table measures how the exact star method scales with a layer's output
width: the number of stars does not change, because all edges that leave an
input are split together.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from n2v import HalfSpace, NeuralNetwork, Star
from n2v.nn import KAN, verify_kan
from n2v.utils import load_kan

DATA = Path(__file__).parents[2] / "tests" / "fixtures" / "kan"
NETWORKS = ["e1-annulus-pwl", "e1-annulus-cubic", "cs5-moons-pwl",
            "cs1-barrier-pwl", "cs1-barrier-cubic", "cs1-ctrl-pwl", "cs1-ctrl-cubic"]
SMOOTH = ["ibp", "crown", "alpha-crown", "beta-crown", "star-approx", "star-split"]
AFFINE = SMOOTH[:5] + ["star-exact", "milp"]
SAFE = {"ROBUST": "VERIFIED", "PROVED": "VERIFIED"}


def unsafe_set(d, i, n_out):
    """The unsafe outputs of query ``i`` as n2v half-spaces."""
    if "q_label" in d:                           # another class wins
        lab, eye = int(d["q_label"][i]), np.eye(n_out)
        return [HalfSpace(eye[[lab]] - eye[[j]], np.zeros((1, 1)))
                for j in range(n_out) if j != lab]
    mu, sd, rule = float(d["mu"][0]), float(d["sd"][0]), str(d["q_rule"][i])
    if rule == "sup_y_lt":                       # safe: mu + sd z < 0
        return HalfSpace([[-sd]], [[mu]])
    if rule == "inf_y_gt":                       # safe: mu + sd z > 0
        return HalfSpace([[sd]], [[-mu]])
    return [HalfSpace([[-sd]], [[mu - 14.0]]),   # safe: |mu + sd z| <= 14
            HalfSpace([[sd]], [[-mu - 14.0]])]


def reference(d, i):
    """The verdict that the data set stores for query ``i``, if one of its methods decided it."""
    for k in d:
        if k.startswith("ref_") and k.endswith("_verdict"):
            v = SAFE.get(str(d[k][i]), str(d[k][i]))
            if v != "UNKNOWN":
                return v
    return "UNKNOWN"


def run_network(name, step, timeout):
    """One row per method: verdicts, contradictions with the reference, tightness and time."""
    with np.load(DATA / f"{name}.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    net = load_kan(DATA / f"{name}.npz")
    queries = range(0, len(d["q_lo"]), step)
    methods = AFFINE if net[0].is_piecewise_affine else SMOOTH
    results = {m: [verify_kan(net, d["q_lo"][i], d["q_hi"][i],
                              unsafe_set(d, i, net[-1].out_features),
                              method=m, timeout_s=timeout) for i in queries]
               for m in methods}
    # The tightest certified margin per query. beta-crown stops as soon as it has a proof,
    # so its margins do not count.
    best = np.array([max((r[k].margin for m, r in results.items()
                          if m != "beta-crown" and r[k].margin is not None),
                         default=np.nan)
                     for k in range(len(queries))])
    rows = []
    for m, rs in results.items():
        verdicts = [r.verdict for r in rs]
        wrong = sum({v, reference(d, i)} == {"VERIFIED", "FALSIFIED"}
                    for v, i in zip(verdicts, queries))
        margin = np.array([np.nan if r.margin is None else r.margin for r in rs])
        use = best > 0
        rows.append({"network": name, "method": m, "queries": len(rs),
                     "verified": verdicts.count("VERIFIED"),
                     "falsified": verdicts.count("FALSIFIED"),
                     "unknown": verdicts.count("UNKNOWN"), "wrong": wrong,
                     "tightness": (None if m == "beta-crown"
                                   else float(np.mean(margin[use] / best[use]))),
                     "time_s": float(np.mean([r.time_s for r in rs]))})
    return rows


def width_scaling(widths=(2, 8, 32, 128)):
    """All edges of an input share its cells, so the number of stars does not depend on the
    width of the layer.
    """
    rows = []
    for w in widths:
        net = KAN([2, w], grid_size=5, spline_order=1, use_base=False).double()
        start = time.perf_counter()
        stars = NeuralNetwork(net).reach(Star.from_bounds([-0.5, -0.5], [0.5, 0.5]))
        rows.append({"outputs": w, "edges": 2 * w, "stars": len(stars),
                     "time_s": time.perf_counter() - start})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--networks", nargs="+", default=NETWORKS, choices=NETWORKS)
    p.add_argument("--step", type=int, default=1, help="use every STEP-th query")
    p.add_argument("--timeout", type=float, default=30.0, help="seconds per query")
    p.add_argument("--out", type=Path, help="write the results as JSON")
    a = p.parse_args()

    rows = []
    for name in a.networks:
        print(f"\n{name}\n  {'method':<12} {'ver':>4} {'fal':>4} {'unk':>4} "
              f"{'wrong':>5} {'tight':>7} {'time':>9}")
        for r in run_network(name, a.step, a.timeout):
            rows.append(r)
            tight = "-" if r["tightness"] is None else f"{r['tightness']:.3f}"
            print(f"  {r['method']:<12} {r['verified']:>4} {r['falsified']:>4} "
                  f"{r['unknown']:>4} {r['wrong']:>5} {tight:>7} "
                  f"{r['time_s']:>8.3f}s", flush=True)
    scaling = width_scaling()
    print("\nExact star reach of one [2, n_out] layer")
    for r in scaling:
        print(f"  n_out = {r['outputs']:>3}   {r['edges']:>3} nonlinear edges   "
              f"{r['stars']} stars   {r['time_s']:.3f}s")
    if a.out:
        a.out.write_text(json.dumps({"queries": rows, "width_scaling": scaling}, indent=1))
    if any(r["wrong"] for r in rows):
        raise SystemExit("a verdict contradicts its reference")


if __name__ == "__main__":
    main()
