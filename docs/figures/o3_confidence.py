"""Draw the confidence of the conformal statement against the number of calibration samples.

Usage: python o3_confidence.py OUT_DIR

The confidence is the one n2v attaches to a probabilistic box, read from `n2v.ProbabilisticBox`, with the rank
ell = m - 1 (the default) and three miscoverage levels. The script prints the values that the overview chapter
"Probabilistic reachability" quotes and writes o3_confidence.svg.
"""

import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "examples", "tutorial"))

import n2v  # noqa: E402
from plotting import GRID, TEXT, save  # noqa: E402

# One hue, darker for a smaller miscoverage level (a stronger statement).
LEVELS = [(0.05, "#33c29d", "-"), (0.01, "#008f73", "--"), (0.001, "#005443", "-.")]


def cut(value, places):
    """`value` with `places` decimals, cut off and never rounded up, as n2v prints a confidence."""
    return f"{math.floor(value * 10 ** places) / 10 ** places:.{places}f}"


def confidence(m, epsilon):
    """The confidence of a probabilistic box calibrated on m samples at rank m - 1."""
    return n2v.ProbabilisticBox(np.zeros(1), np.zeros(1), m=int(m), ell=int(m) - 1, epsilon=epsilon).confidence


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    sizes = np.unique(np.round(np.logspace(1, 5, 240)).astype(int))

    print("confidence with ell = m - 1, cut off after four decimals")
    print(f"  {'m':>6}  " + "  ".join(f"eps={epsilon:<6}" for epsilon, _, _ in LEVELS))
    for m in (100, 500, 1000, 5000, 8000, 10000):
        print(f"  {m:>6}  " + "  ".join(f"{cut(confidence(m, epsilon), 4):<10}" for epsilon, _, _ in LEVELS))

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for epsilon, color, linestyle in LEVELS:
        values = [confidence(m, epsilon) for m in sizes]
        ax.plot(sizes, values, color=color, linestyle=linestyle, linewidth=2, label=f"ε = {epsilon}")
        # Direct label where the curve crosses one half.
        crossing = sizes[np.searchsorted(values, 0.5)]
        ax.annotate(f"ε = {epsilon}", (crossing, 0.5), xytext=(6, 0), textcoords="offset points", color=TEXT,
                    fontsize=9, va="center")
    default = confidence(8000, 0.001)
    ax.plot([8000], [default], marker="o", markersize=7, color="#005443", linestyle="none")
    ax.annotate(f"defaults: m = 8000, ε = 0.001\nconfidence {cut(default, 5)}", (8000, default), xytext=(18, -58),
                textcoords="offset points", ha="left", color=TEXT, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": "#9c9c9c"})
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("calibration samples m (rank ℓ = m − 1)")
    ax.set_ylabel("confidence δ₂")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(title="miscoverage level", frameon=False, loc="lower right")
    fig.tight_layout()
    print("wrote", save(fig, out_dir, "o3_confidence.svg"))


if __name__ == "__main__":
    main()
