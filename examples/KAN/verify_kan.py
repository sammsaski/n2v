"""Verify a trained KAN classifier in a few lines.

    python examples/KAN/verify_kan.py

Loads a bundled cubic KAN, compares the reachable sets of the star methods, and
proves or refutes robustness around two inputs.
"""

from pathlib import Path

import numpy as np

from n2v import HalfSpace, NeuralNetwork, Star
from n2v.nn import verify_kan
from n2v.utils import load_kan

MODELS = Path(__file__).parents[2] / "tests" / "fixtures" / "kan"


def main():
    # To verify your own network, use n2v.utils.convert_kan(model) for an
    # efficient-kan or pykan model, or build an n2v.nn.KAN directly.
    net = load_kan(MODELS / "e1-annulus-cubic.npz")
    print(net, "\n")

    x = np.array([0.1, -0.05])
    lb, ub = x - 0.05, x + 0.05

    # 1. Reachable sets, exactly as for any other n2v network
    for name, options in [("one star", {}), ("split at knots", {"kan_split": True})]:
        stars = NeuralNetwork(net).reach(Star.from_bounds(lb, ub), method="approx", **options)
        ranges = [s.get_ranges() for s in stars]
        lo = np.min([r[0] for r in ranges], axis=0).ravel()
        hi = np.max([r[1] for r in ranges], axis=0).ravel()
        print(f"{name:<15} {len(stars):>3} star(s)   y0 in [{lo[0]:7.3f}, {hi[0]:7.3f}]"
              f"   y1 in [{lo[1]:7.3f}, {hi[1]:7.3f}]")

    # 2. A property. The unsafe set is "class 1 scores at least as high as class 0".
    unsafe = HalfSpace(np.array([[1.0, -1.0]]), np.array([[0.0]]))
    print(f"\nIs class 0 certain within +-eps of {x}?")
    for eps in (0.05, 0.5):
        r = verify_kan(net, x - eps, x + eps, unsafe)
        detail = (f"margin {r.margin:.3f}" if r.margin is not None
                  else f"counterexample {np.round(r.counterexample, 4)}")
        print(f"  eps = {eps:<5} {r.verdict:<10} by {r.method:<6} {detail}  ({r.time_s:.2f} s)")


if __name__ == "__main__":
    main()
