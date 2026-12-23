"""Draw the input region of the tiny network, the inputs whose output is unsafe, random tests and a counterexample.

The property: on the input box [-1, 1] x [-1, 1], output 1 must stay below 2. The inputs whose output 1 is 2 or
more are found by evaluating the network on a fine grid. Thirty random test inputs (seed 0) miss them, and the
search of n2v.falsify finds one. Written as o1_problem.svg.

Usage: python o1_problem.py OUT_DIR
"""

import os
import sys

import matplotlib.colors
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import n2v

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "tutorial"))
from plotting import COLORS, draw_box, new_axes, save  # noqa: E402
from tiny_network import tiny_network  # noqa: E402

THRESHOLD = 2.0
N_TESTS = 30


def light(color, share=0.6):
    """`color` mixed with white, `share` of white: the fill of a region whose outline has `color`."""
    return tuple(channel + (1 - channel) * share for channel in matplotlib.colors.to_rgb(color))


def output_1(model, points):
    """Output 1 of the network at each row of `points`."""
    with torch.no_grad():
        return model(torch.tensor(points, dtype=torch.float32)).numpy()[:, 0]


def draw(out_dir, extension="svg"):
    model = tiny_network()
    lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
    unsafe = n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-THRESHOLD]))
    spec = n2v.Spec.from_box(lb, ub, unsafe)

    result = n2v.falsify(model, spec)
    counterexample = result.counterexample
    print(result.verdict, "at x =", counterexample.x, "with y =", counterexample.y)

    tests = np.random.default_rng(0).uniform(lb, ub, size=(N_TESTS, 2))
    test_outputs = output_1(model, tests)
    print(f"{N_TESTS} random tests: largest output 1 is {test_outputs.max():.3f},",
          f"{int((test_outputs >= THRESHOLD).sum())} of them unsafe")

    grid = np.linspace(-1.0, 1.0, 801)
    x1, x2 = np.meshgrid(grid, grid)
    values = output_1(model, np.column_stack([x1.ravel(), x2.ravel()])).reshape(x1.shape)

    fig, ax = new_axes(xlabel="input 1", ylabel="input 2", figsize=(5.4, 4.6))
    ax.contourf(x1, x2, values, levels=[THRESHOLD, values.max() + 1], colors=[light(COLORS["unsafe"])])
    ax.contour(x1, x2, values, levels=[THRESHOLD], colors=[COLORS["unsafe"]], linewidths=1.4)
    draw_box(ax, lb, ub, "input")
    ax.scatter(tests[:, 0], tests[:, 1], s=16, color=COLORS["samples"], zorder=3)
    ax.scatter([counterexample.x[0]], [counterexample.x[1]], s=110, marker="X", color=COLORS["unsafe"],
               edgecolor="white", linewidth=0.8, zorder=4)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    handles = [
        Line2D([], [], color=COLORS["input"], linestyle="--", linewidth=1.4, label="input region $X$"),
        Patch(facecolor=light(COLORS["unsafe"]), edgecolor=COLORS["unsafe"],
              label=f"inputs with output 1 $\\geq {THRESHOLD:g}$"),
        Line2D([], [], color=COLORS["samples"], marker="o", linestyle="", markersize=4.5,
               label=f"{N_TESTS} random test inputs"),
        Line2D([], [], color=COLORS["unsafe"], marker="X", linestyle="", markersize=9,
               markeredgecolor="white", label="counterexample"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)
    path = save(fig, out_dir, "o1_problem." + extension)
    print("wrote", path)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python o1_problem.py OUT_DIR")
    draw(sys.argv[1])


if __name__ == "__main__":
    main()
