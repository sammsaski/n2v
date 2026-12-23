"""Draw a verification problem and how n2v answers it, for the page "What is n2v?": verification.svg.

Left, the input set: the box [-1, 1] x [-1, 1]. Middle, the tiny network of the tutorial, which the set is passed
through one layer at a time. Right, the reachable set, six stars, beside the unsafe outputs of the property
"the first output stays below 3.5". The reachable set misses the unsafe outputs, so the property holds.

Usage: python g1_verification.py OUT_DIR
"""

import os
import sys

from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "tutorial"))
import n2v  # noqa: E402
from plotting import COLORS, GRID, TEXT, draw_sets, save  # noqa: E402
from tiny_network import tiny_network  # noqa: E402

THRESHOLD = 3.5


def style(ax, title, xlabel, ylabel):
    """The common look of the two panels that show sets."""
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_network(ax):
    """The network as three columns of neurons, with the layer references of n2v between them."""
    ax.set_title("Neural network $f$", color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax.set_axis_off()
    sizes = [2, 3, 2]
    columns = [[(1.5 * column, (size - 1) / 2 - row) for row in range(size)] for column, size in enumerate(sizes)]
    for left, right in zip(columns, columns[1:]):
        for start in left:
            for end in right:
                ax.plot([start[0], end[0]], [start[1], end[1]], color="#b5b5b5", linewidth=1, zorder=1)
    for points in columns:
        xs, ys = zip(*points)
        ax.scatter(xs, ys, s=300, color="white", edgecolors=COLORS["input"], linewidths=1.4, zorder=2)
    for x, label in ((0.0, "inputs"), (1.5, "hidden neurons\n(ReLU)"), (3.0, "outputs")):
        ax.text(x, -1.75, label, ha="center", va="top", fontsize=9, color=TEXT)
    ax.set_xlim(-0.7, 3.7)
    ax.set_ylim(-2.6, 1.75)


def arrow(fig, start, end, label):
    """An arrow between two panels, in figure coordinates, with a label above it."""
    fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16,
                                   color="#7a7a7a", linewidth=1.6))
    fig.text((start[0] + end[0]) / 2, start[1] + 0.035, label, ha="center", va="bottom", fontsize=9, color=TEXT)


def draw(out_dir, name="verification.svg"):
    lower, upper = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
    input_set = n2v.Star.from_bounds(lower, upper)
    result = n2v.reach(tiny_network(), input_set, "exact")

    fig = plt.figure(figsize=(11.6, 3.7))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.45], wspace=0.5, left=0.06, right=0.985, top=0.86,
                            bottom=0.17)

    ax = fig.add_subplot(grid[0])
    style(ax, "Input set $X$", "input 1", "input 2")
    draw_sets(ax, [input_set], "input")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.text(0, 0, "every input\nof the box", ha="center", va="center", fontsize=9, color=TEXT)

    draw_network(fig.add_subplot(grid[1]))

    ax = fig.add_subplot(grid[2])
    style(ax, "Reachable set $f(X)$ and unsafe outputs $U$", "output 1", "output 2")
    ax.add_patch(Rectangle((THRESHOLD, -3), 3, 7, facecolor=COLORS["unsafe"], alpha=0.16, edgecolor="none"))
    ax.axvline(THRESHOLD, color=COLORS["unsafe"], linewidth=1.4)
    ax.text(THRESHOLD + 0.12, 2.25, "unsafe\noutputs $U$", ha="left", va="top", fontsize=9, color=COLORS["unsafe"])
    draw_sets(ax, result, "exact")
    ax.text(-1.85, -1.1, "reachable set $f(X)$,\nthe union of 6 stars", ha="left", va="center", fontsize=9,
            color=COLORS["exact"])
    ax.set_xlim(-2.0, 4.6)
    ax.set_ylim(-2.0, 2.5)

    arrow(fig, (0.268, 0.53), (0.335, 0.53), "")
    arrow(fig, (0.565, 0.53), (0.632, 0.53), "")
    fig.text(0.45, 0.045, "n2v passes the set through the network one layer at a time, as star sets", ha="center",
             va="center", fontsize=9.5, color=TEXT)
    fig.text(0.83, 0.045, "$f(X)$ misses $U$, so the property holds", ha="center", va="center", fontsize=9.5,
             color=TEXT)

    path = save(fig, out_dir, name)
    print("wrote", path)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python g1_verification.py OUT_DIR")
    draw(sys.argv[1])


if __name__ == "__main__":
    main()
