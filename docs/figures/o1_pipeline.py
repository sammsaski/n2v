"""Draw the pipeline of n2v for the front page of the overview: pipeline.svg.

A specification gives an input region and an unsafe region. The search for a counterexample runs on the network and the
input region. The reachability run turns the input region into an input set, maps it through the network one layer
at a time, and the output sets are checked against the unsafe region. Both paths end in a verdict.

Usage: python o1_pipeline.py OUT_DIR
"""

import os
import sys

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "tutorial"))
from plotting import COLORS, TEXT, save  # noqa: E402

CODE = "#555555"


def node(ax, x, y, width, height, title, detail, call, edge):
    """A rounded box centered at (x, y) with a title, a line of detail and the name of the n2v call below it."""
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                boxstyle="round,pad=0,rounding_size=1.2", facecolor="white", edgecolor=edge,
                                linewidth=1.6))
    ax.text(x, y + 1.4, title, ha="center", va="center", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.text(x, y - 1.6, detail, ha="center", va="center", fontsize=9, color=TEXT)
    if call:
        ax.text(x, y - height / 2 - 1.6, call, ha="center", va="center", fontsize=8.5, color=CODE,
                family="monospace")


def arrow(ax, points, color="#7a7a7a"):
    """A line through `points` with an arrowhead at the last one."""
    xs, ys = zip(*points)
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=1.3, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=12, color=color,
                                 linewidth=1.3, shrinkA=0, shrinkB=0))


def layer_chips(ax, x, y):
    """Small boxes f_1, f_2, ..., f_L inside the reachability box."""
    labels = ["$f_1$", "$f_2$", "$\\cdots$", "$f_L$"]
    spacing = 4.6
    first = x - spacing * (len(labels) - 1) / 2
    for index, label in enumerate(labels):
        cx = first + index * spacing
        if label != "$\\cdots$":
            ax.add_patch(FancyBboxPatch((cx - 1.6, y - 1.3), 3.2, 2.6, boxstyle="round,pad=0,rounding_size=0.5",
                                        facecolor="#eef4fc", edgecolor=COLORS["exact"], linewidth=1.0))
        ax.text(cx, y, label, ha="center", va="center", fontsize=9, color=TEXT)


def draw(out_dir, extension="svg"):
    fig, ax = plt.subplots(figsize=(11.8, 3.9))
    ax.set_xlim(0, 128)
    ax.set_ylim(-1, 39)
    ax.set_axis_off()

    main = 14.0
    node(ax, 10, 24, 18, 8, "Network $f$", "PyTorch or ONNX", "NeuralNetwork", COLORS["input"])
    node(ax, 10, 5, 18, 8, "Specification", "region $X$, unsafe $U$", "Spec", COLORS["input"])
    node(ax, 34, main, 16, 8, "Input set", "holds every $x \\in X$", "Star.from_bounds", COLORS["exact"])
    ax.add_patch(FancyBboxPatch((45, main - 4.6), 24, 9.2, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="white", edgecolor=COLORS["exact"], linewidth=1.6))
    ax.text(57, main + 2.4, "One rule per layer", ha="center", va="center", fontsize=10.5, color=TEXT,
            fontweight="bold")
    layer_chips(ax, 57, main - 1.6)
    ax.text(57, main - 6.2, "reach", ha="center", va="center", fontsize=8.5, color=CODE, family="monospace")
    node(ax, 80, main, 16, 8, "Output sets", "$\\hat{Y} \\supseteq f(X)$", "ReachResult", COLORS["exact"])
    node(ax, 100, main, 16, 8, "Check", "$\\hat{Y} \\cap U = \\emptyset$ ?", "verify", COLORS["unsafe"])
    node(ax, 119, main, 16, 8, "Verdict", "SAT, UNSAT\nor UNKNOWN", "VerifyResult", TEXT)

    # The network and the property feed both paths.
    gray = "#7a7a7a"
    ax.plot([19, 22], [24, 24], color=gray, linewidth=1.3)
    ax.plot([19, 22], [5, 5], color=gray, linewidth=1.3)
    ax.plot([22, 22], [5, 24], color=gray, linewidth=1.3)

    # The reachability path.
    arrow(ax, [(22, main), (26, main)])
    arrow(ax, [(42, main), (45, main)])
    arrow(ax, [(69, main), (72, main)])
    arrow(ax, [(88, main), (92, main)])
    arrow(ax, [(108, main), (111, main)])

    # The search for a counterexample.
    ax.add_patch(FancyBboxPatch((36, 31.5), 48, 6, boxstyle="round,pad=0,rounding_size=1.2", facecolor="white",
                                edgecolor=COLORS["unsafe"], linewidth=1.6))
    ax.text(60, 35.6, "Search for a counterexample", ha="center", va="center", fontsize=10.5, color=TEXT,
            fontweight="bold")
    ax.text(60, 33.1, "an input $x \\in X$ with $f(x) \\in U$", ha="center", va="center", fontsize=9,
            color=TEXT)
    ax.text(60, 29.9, "falsify", ha="center", va="center", fontsize=8.5, color=CODE, family="monospace")
    arrow(ax, [(22, 24), (22, 34.5), (36, 34.5)])
    arrow(ax, [(84, 34.5), (119, 34.5), (119, main + 4)])
    ax.text(101.5, 36.1, "a counterexample: SAT", ha="center", va="center", fontsize=8.5, color=TEXT)

    path = save(fig, out_dir, "pipeline." + extension)
    print("wrote", path)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python o1_pipeline.py OUT_DIR")
    draw(sys.argv[1])


if __name__ == "__main__":
    main()
