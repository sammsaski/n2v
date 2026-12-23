"""Compare the set types of n2v on one small network: Box, Zono, Star (exact and approximate), Hexatope and Octatope.

The network has 4 inputs, two hidden layers of 10 ReLU neurons and 2 outputs, with fixed random weights. The input
region is the box [-0.3, 0.3]^4. The script
1. runs n2v.reach once for each set type and method and prints one table: the bounds of the two outputs, their
   widths, the number of output sets and the time;
2. prints what ran at the ReLU layers of each run, from the record of the run;
3. checks that every approximate result holds the exact one: its bounds contain the exact bounds, and its sets hold
   the outputs of sampled inputs and of the 16 corners of the box, which are points of the exact reachable set;
4. shows that, of these set types, the exact method takes only the Star, and how n2v.check_support says why.

Run (about 10 seconds on one machine):

    python examples/set_types/compare_set_types.py
"""

import itertools
import time

import numpy as np
import torch
import torch.nn as nn

import n2v

# The set type and the method of each run.
RUNS = [
    (n2v.Box, "approx"),
    (n2v.Zono, "approx"),
    (n2v.Star, "exact"),
    (n2v.Star, "approx"),
    (n2v.Hexatope, "approx"),
    (n2v.Octatope, "approx"),
]


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n=== {text} ===")


def build_network():
    """4 inputs, two hidden layers of 10 ReLU neurons, 2 outputs; weights drawn with a fixed seed.

    The weights are float64, so that the sets and the sampled outputs of the check are computed in the same
    arithmetic.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 10), nn.ReLU(), nn.Linear(10, 10), nn.ReLU(), nn.Linear(10, 2))
    return model.double().eval()


def run(model, set_type, method, lb, ub):
    """Reach the output sets of the box [lb, ub], given as a `set_type`, and take their bounds."""
    input_set = set_type.from_bounds(lb, ub)
    result = n2v.reach(model, input_set, method)
    start = time.perf_counter()
    lower, upper = result.bounds()
    bounds_seconds = time.perf_counter() - start
    return {"name": f"{set_type.__name__} {method}", "result": result, "lower": lower, "upper": upper,
            "bounds_seconds": bounds_seconds}


def print_table(rows, exact):
    """One line per run: the bounds of both outputs, their widths, the widths divided by the exact widths, the
    number of output sets, the time of the reach and of the bounds query."""
    exact_width = exact["upper"] - exact["lower"]
    print(f"{'set type, method':<16} {'output 1':>19} {'output 2':>19} {'widths':>15} {'x exact':>10} "
          f"{'sets':>5} {'reach s':>8} {'bounds s':>9}")
    for row in rows:
        lower, upper = row["lower"], row["upper"]
        width = upper - lower
        ratio = width / exact_width
        ranges = [f"[{lower[k]:7.4f}, {upper[k]:7.4f}]" for k in range(2)]
        print(f"{row['name']:<16} {ranges[0]:>19} {ranges[1]:>19} {width[0]:7.4f} {width[1]:7.4f} "
              f"{ratio[0]:4.2f} {ratio[1]:5.2f} {len(row['result']):5d} {row['result'].seconds:8.3f} "
              f"{row['bounds_seconds']:9.3f}")


def holds_points(result, points):
    """Whether every point lies in one of the sets of `result`, decided by contains() with its default tolerance 0.
    Each set is asked only about the points that no earlier set holds."""
    inside = np.zeros(len(points), dtype=bool)
    for output_set in result:
        if inside.all():
            break
        inside[~inside] = output_set.contains(points[~inside])
    return bool(inside.all())


def main():
    model = build_network()
    lb = np.full(4, -0.3)
    ub = np.full(4, 0.3)

    heading("One run per set type and method")
    rows = [run(model, set_type, method, lb, ub) for set_type, method in RUNS]
    exact = next(row for row in rows if row["result"].exact)
    print_table(rows, exact)
    print("widths: upper minus lower bound of output 1 and of output 2; x exact: each width divided by the exact one")

    heading("What ran at the ReLU layers (from the record of each run)")
    for row in rows:
        record = row["result"].record
        relu_layers = [layer for layer in record.layers if layer.reference.startswith("ReLU")]
        steps = ", ".join(f"{layer.reference} {layer.rule} {layer.sets_in} -> {layer.sets_out}"
                          for layer in relu_layers)
        print(f"{row['name']:<16} {steps}")
        print(f"{'':<16} {record.result}")
    print("The exact star rule splits a star at each ReLU neuron whose input can have both signs. The Hexatope and")
    print("Octatope rules split there too, but a piece can be larger than its part of the exact set, so their results")
    print("are approximate.")

    heading("Does every approximate result hold the exact one?")
    # 300 random inputs and the 16 corners of the box; their outputs are points of the exact reachable set.
    rng = np.random.default_rng(0)
    corners = np.array(list(itertools.product(*zip(lb, ub))))
    inputs = np.vstack([rng.uniform(lb, ub, size=(300, 4)), corners])
    with torch.no_grad():
        outputs = model(torch.from_numpy(inputs)).numpy()

    print(f"{'set type, method':<16} {'bounds contain the exact bounds':>32} {'sets hold the 316 outputs':>27}")
    for row in rows:
        contains_exact = bool(np.all(row["lower"] <= exact["lower"]) and np.all(row["upper"] >= exact["upper"]))
        bounds_text = "(reference)" if row is exact else ("yes" if contains_exact else "NO")
        points_text = "yes" if holds_points(row["result"], outputs) else "NO"
        print(f"{row['name']:<16} {bounds_text:>32} {points_text:>27}")

    heading("Of these set types, the exact method takes only the Star")
    for set_type in (n2v.Box, n2v.Zono, n2v.Hexatope, n2v.Octatope):
        try:
            n2v.reach(model, set_type.from_bounds(lb, ub), "exact")
        except n2v.UnsupportedError as refusal:
            print(f"{set_type.__name__:<9} refused: {refusal}")

    print("\nn2v.check_support names the layers without an exact rule, here for a Zono:")
    print(n2v.check_support(model, method="exact", set_type=n2v.Zono))


if __name__ == "__main__":
    main()
