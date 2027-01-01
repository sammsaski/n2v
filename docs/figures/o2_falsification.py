"""Draw the figure of the overview chapter "Falsification".

    python docs/figures/o2_falsification.py OUT_DIR

Writes o2_falsification.svg to OUT_DIR: the input box of the tiny network with the contour lines of output 1, the
inputs whose output 1 is at least 2.0 (the unsafe inputs of the property with c = 2.0), 500 uniform samples of the
box, the counterexample that n2v.falsify returns for c = 2.0, and an inset of the corner (1, -1), where output 1
reaches its largest value 2.5 and the unsafe inputs of the property with c = 2.49 lie.

It also prints the table of the chapter: for each attack of n2v.FalsifyConfig and each threshold c, the number of
the seeds 0, 1 and 2 for which n2v.falsify finds a counterexample, and the seconds of the slowest search.
"""

import argparse
import os
import sys
import time

import matplotlib.colors
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "examples", "tutorial"))

import n2v  # noqa: E402
from plotting import COLORS, TEXT, new_axes, save  # noqa: E402
from tiny_network import tiny_network  # noqa: E402

LOWER = np.array([-1.0, -1.0])
UPPER = np.array([1.0, 1.0])
SEED = 0
ATTACKS = ("random", "pgd", "apgd", "square", "random+apgd", "strong")
THRESHOLDS = (2.0, 2.49, 2.75)
SEEDS = (0, 1, 2)


def fill(kind):
    """The fill color of a set of this kind: its color mixed with white, as plotting.draw_sets fills."""
    red, green, blue = matplotlib.colors.to_rgb(COLORS[kind])
    return (red + (1 - red) * 0.72, green + (1 - green) * 0.72, blue + (1 - blue) * 0.72)


def output_1(model, x1, x2):
    """Output 1 of the model on a grid of inputs."""
    points = torch.tensor(np.stack([x1.ravel(), x2.ravel()], axis=1), dtype=torch.float32)
    with torch.no_grad():
        return model(points)[:, 0].numpy().reshape(x1.shape)


def property_with_threshold(c):
    """The property "no input of the box has output 1 >= c"; its unsafe region is -y1 <= -c."""
    return n2v.Spec.from_box(LOWER, UPPER, n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-c])))


def draw_landscape(ax, model, lower, upper, threshold, levels, resolution):
    """Contour lines of output 1 and the inputs where it is at least `threshold`, on [lower, upper]."""
    x1, x2 = np.meshgrid(np.linspace(lower[0], upper[0], resolution), np.linspace(lower[1], upper[1], resolution))
    values = output_1(model, x1, x2)
    ax.contourf(x1, x2, values, levels=[threshold, values.max() + 1.0], colors=[fill("unsafe")])
    lines = ax.contour(x1, x2, values, levels=levels, colors=COLORS["input"], linewidths=0.8, linestyles="solid")
    ax.clabel(lines, fontsize=8, fmt="%g")


def attack_table(model):
    """Print, for each attack and threshold, how many seeds give a counterexample and the slowest search."""
    print(f"{'attack':<12}" + "".join(f"{'c = ' + str(c):>22}" for c in THRESHOLDS))
    for attack in ATTACKS:
        cells = []
        for c in THRESHOLDS:
            found, slowest = 0, 0.0
            for seed in SEEDS:
                started = time.perf_counter()
                result = n2v.falsify(model, property_with_threshold(c), n2v.FalsifyConfig(method=attack), seed=seed)
                slowest = max(slowest, time.perf_counter() - started)
                found += result.verdict == "SAT"
            cells.append(f"{found} of {len(SEEDS)} SAT, {slowest:.3f} s")
        print(f"{attack:<12}" + "".join(f"{cell:>22}" for cell in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", help="the folder the SVG file is written to")
    out_dir = parser.parse_args().out_dir

    model = tiny_network()
    found = n2v.falsify(model, property_with_threshold(2.0), seed=SEED)
    print(f"c = 2.0: {found.verdict}, counterexample x = {found.counterexample.x}, y = {found.counterexample.y}")
    attack_table(model)

    fig, ax = new_axes(xlabel="input 1", ylabel="input 2", figsize=(6.4, 5.4))
    draw_landscape(ax, model, LOWER, UPPER, 2.0, [-1.0, 1.0, 2.0], 401)
    samples = np.random.default_rng(SEED).uniform(LOWER, UPPER, size=(500, 2))
    ax.plot(samples[:, 0], samples[:, 1], linestyle="none", marker=".", markersize=3, color=COLORS["samples"])
    ax.plot(*found.counterexample.x, marker="o", markersize=7, color=COLORS["unsafe"], markeredgecolor="white",
            markeredgewidth=0.8)
    ax.plot([1.0], [-1.0], marker="x", markersize=8, markeredgewidth=1.8, color=TEXT, clip_on=False, zorder=5)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect("equal")

    # The corner (1, -1), enlarged: output 1 >= 2.49 only on a triangle of area 5e-5 there.
    inset = ax.inset_axes([1.12, 0.0, 0.42, 0.42])
    corner_lower, corner_upper = np.array([0.98, -1.0]), np.array([1.0, -0.94])
    draw_landscape(inset, model, corner_lower, corner_upper, 2.49, [2.47, 2.49], 201)
    inset.set_xlim(corner_lower[0], corner_upper[0])
    inset.set_ylim(corner_lower[1], corner_upper[1])
    inset.set_xticks([0.98, 1.0])
    inset.set_xticklabels(["0.98", "1"])
    inset.set_yticks([-1.0, -0.94])
    inset.set_yticklabels(["\u22121", "\u22120.94"])
    inset.tick_params(labelsize=7, pad=1)
    inset.set_title("the corner $(1, -1)$ enlarged", fontsize=9, color=TEXT, loc="left")

    handles = [Patch(facecolor=fill("unsafe"), edgecolor="none", label="output 1 $\\geq 2.0$ (inset: $\\geq 2.49$)"),
               Line2D([], [], color=COLORS["input"], linewidth=0.8, label="contour lines of output 1"),
               Line2D([], [], linestyle="none", marker=".", color=COLORS["samples"], label="500 uniform samples"),
               Line2D([], [], linestyle="none", marker="o", color=COLORS["unsafe"],
                      label="counterexample found for $c = 2.0$"),
               Line2D([], [], linestyle="none", marker="x", color=TEXT, markeredgewidth=1.8,
                      label="largest output 1: 2.5 at $(1, -1)$")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.08, 1.02), frameon=False)
    print("wrote", save(fig, out_dir, "o2_falsification.svg"))


if __name__ == "__main__":
    main()
