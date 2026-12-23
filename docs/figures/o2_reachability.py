"""Draw the figures of the overview chapters "Reachability, layer by layer" and "From sets to a verdict".

    python docs/figures/o2_reachability.py OUT_DIR

Writes three SVG files to OUT_DIR:

- o2_relu_neuron.svg: one ReLU neuron with input range [-1.5, 1.5], as the exact rule splits it and as the
  approximate rule encloses it in a triangle.
- o2_tiny_reach.svg: the six pieces of the input box of the tiny network and their images, the six exact output
  sets, drawn over the one approximate star.
- o2_thresholds.svg: the exact and the approximate output sets against the unsafe region "output 1 >= c" for
  c = 3.5, 2.75 and 2.0, with the output of the counterexample that n2v.verify finds for c = 2.0.

Every set in the figures is computed by n2v.reach on the tiny network of the tutorial.
"""

import argparse
import os
import sys

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "examples", "tutorial"))

import n2v  # noqa: E402
from n2v.sets.plot import star_vertices  # noqa: E402
from plotting import COLORS, TEXT, draw_sets, save  # noqa: E402
from tiny_network import tiny_network  # noqa: E402

LOWER = np.array([-1.0, -1.0])
UPPER = np.array([1.0, 1.0])
THRESHOLDS = (3.5, 2.75, 2.0)


def fill(kind):
    """The fill color of a set of this kind: its color mixed with white, as plotting.draw_sets fills."""
    red, green, blue = matplotlib.colors.to_rgb(COLORS[kind])
    return (red + (1 - red) * 0.72, green + (1 - green) * 0.72, blue + (1 - blue) * 0.72)


def unsafe_above(c):
    """The unsafe region "output 1 >= c", written as -y1 <= -c."""
    return n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-c]))


def vertices(star):
    """The corner points of a two-dimensional star and the dimension of the set they span (0, 1 or 2)."""
    points = star_vertices(star, n_directions=180)
    if len(points) == 1:
        return points, 0
    rank = np.linalg.matrix_rank(points - points.mean(axis=0), tol=1e-6)
    return points, int(rank)


def draw_exact_sets(ax, stars, label=None):
    """Draw exact output sets in the exact color: a polygon, a segment for a set of dimension 1 and a dot for a
    single point. Return the center of each set, for labels."""
    polygons, centers = [], []
    for star in stars:
        points, rank = vertices(star)
        centers.append(points.mean(axis=0))
        if rank == 2:
            polygons.append(star)
        elif rank == 1:
            direction = points[0] - points.mean(axis=0)
            along = (points - points.mean(axis=0)) @ direction
            ends = points[[int(np.argmin(along)), int(np.argmax(along))]]
            ax.plot(ends[:, 0], ends[:, 1], color=COLORS["exact"], linewidth=2.6, solid_capstyle="round")
        else:
            ax.plot(*points[0], marker="o", markersize=5, color=COLORS["exact"])
    draw_sets(ax, polygons, "exact", label=label)
    return centers


def input_pieces(box, exact):
    """The piece of the input box that each exact output star comes from.

    An exact rule keeps the predicate variables of its input star, and new variables are added after them, so the
    first two variables of every exact star are those of the input box. The box has center 0 and basis I, so these
    two variables are the inputs themselves.
    """
    pieces = []
    for star in exact:
        extra = star.V.shape[1] - box.V.shape[1]
        basis = np.hstack([box.V, np.zeros((box.dim, extra))])
        pieces.append(n2v.Star(basis, star.C, star.d, star.predicate_lb, star.predicate_ub))
    return pieces


def sign_pattern(model, point):
    """The signs of the three hidden neurons at an input point, as text such as (+, -, +)."""
    with torch.no_grad():
        hidden = model[0](torch.tensor(point, dtype=torch.float32)).numpy()
    return "(" + ", ".join("+" if value > 0 else "\u2212" for value in hidden) + ")"


def relu_neuron_figure(out_dir):
    """One neuron with input range [l, u] = [-1.5, 1.5]: the exact split and the triangle."""
    lower, upper = -1.5, 1.5
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    for ax, title in ((left, "exact rule: two pieces"), (right, "approximate rule: one triangle")):
        ax.set_title(title, color=TEXT, loc="left")
        ax.set_xlabel("neuron input $z$")
        ax.grid(True, color="#e4e4e4", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([lower, -0.5, 0.0, 0.5, upper])
        ax.set_xticklabels(["$l = -1.5$", "", "0", "0.5", "$u = 1.5$"])
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-0.35, 1.85)
    left.set_ylabel("neuron output $h$")

    # Exact: the piece z <= 0, where h = 0, and the piece z >= 0, where h = z.
    left.axvline(0.0, color=COLORS["input"], linewidth=1.0, linestyle=":")
    left.plot([lower, 0.0], [0.0, 0.0], color=COLORS["exact"], linewidth=2.6, solid_capstyle="round")
    left.plot([0.0, upper], [0.0, upper], color=COLORS["exact"], linewidth=2.6, solid_capstyle="round",
              label="graph of ReLU on $[l, u]$")
    left.text(-0.75, 0.12, "piece $z \\leq 0$:\n$h = 0$", ha="center", va="bottom", color=TEXT)
    left.text(0.95, 0.45, "piece $z \\geq 0$:\n$h = z$", ha="left", va="center", color=TEXT)

    # Approximate: the triangle h >= 0, h >= z, h <= u (z - l) / (u - l).
    corners = np.array([[lower, 0.0], [0.0, 0.0], [upper, upper]])
    right.fill(corners[:, 0], corners[:, 1], facecolor=fill("approx"), edgecolor=COLORS["approx"], linewidth=1.4)
    right.plot([lower, 0.0, upper], [0.0, 0.0, upper], color=COLORS["exact"], linewidth=2.6,
               solid_capstyle="round")
    right.plot([0.5, 0.5], [0.5, 1.0], color=TEXT, linewidth=1.2, marker="_", markersize=10)
    right.annotate("at $z = 0.5$ the triangle\nallows $h$ from 0.5 to 1.0", xy=(0.47, 0.95), xytext=(-1.7, 1.45),
                   color=TEXT, arrowprops=dict(arrowstyle="->", color=TEXT, linewidth=0.8))
    right.text(-0.45, 0.72, "$h \\leq \\dfrac{u}{u - l}\\,(z - l)$", color=COLORS["approx"], ha="right",
               va="bottom", fontsize=11)
    right.text(-0.75, -0.08, "$h \\geq 0$", color=COLORS["approx"], ha="center", va="top")
    right.text(1.15, 0.85, "$h \\geq z$", color=COLORS["approx"], ha="left", va="center")

    handles = [Line2D([], [], color=COLORS["exact"], linewidth=2.6, label="graph of ReLU on $[l, u]$"),
               Patch(facecolor=fill("approx"), edgecolor=COLORS["approx"], label="triangle of the approximate rule")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.1))
    return save(fig, out_dir, "o2_relu_neuron.svg")


def tiny_reach_figure(out_dir, model, box, exact, approx):
    """The six pieces of the input box (left) and their images, drawn over the approximate star (right). The pieces
    are numbered in the order of their sign patterns, - before +."""
    pairs = []
    for piece, star in zip(input_pieces(box, exact), exact):
        pattern = sign_pattern(model, vertices(piece)[0].mean(axis=0))
        pairs.append((pattern.replace("\u2212", "0").replace("+", "1"), pattern, piece, star))
    pairs.sort(key=lambda pair: pair[0])
    pieces = [pair[2] for pair in pairs]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.6))
    for ax in (left, right):
        ax.grid(True, color="#e4e4e4", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    left.set_xlabel("input 1")
    left.set_ylabel("input 2")
    left.set_title("the six pieces of the input box", color=TEXT, loc="left")
    right.set_xlabel("output 1")
    right.set_ylabel("output 2")
    right.set_title("their images and the approximate star", color=TEXT, loc="left")

    draw_sets(left, pieces, "input")
    for number, (_, pattern, piece, _) in enumerate(pairs, start=1):
        center = vertices(piece)[0].mean(axis=0)
        left.text(center[0], center[1], f"{number}\n{pattern}", ha="center", va="center", fontsize=9, color=TEXT)
    left.set_xlim(-1.1, 1.1)
    left.set_ylim(-1.1, 1.1)
    left.set_aspect("equal")

    draw_sets(right, approx, "approx")
    centers = draw_exact_sets(right, [pair[3] for pair in pairs])
    # Labels beside each image: the image of piece 1 is the point 0, those of pieces 2 and 3 are segments.
    shifts = {1: (-0.22, -0.25), 2: (-0.22, -0.22), 3: (-0.22, -0.22), 4: (0.1, 0.0), 5: (0.0, 0.1), 6: (0.05, 0.1)}
    for number, center in enumerate(centers, start=1):
        dx, dy = shifts.get(number, (0.0, 0.0))
        right.text(center[0] + dx, center[1] + dy, str(number), ha="center", va="center", fontsize=9, color=TEXT)
    right.axvline(2.5, color=COLORS["exact"], linewidth=1.0, linestyle="--")
    right.axvline(3.0, color=COLORS["approx"], linewidth=1.0, linestyle="--")
    right.text(2.47, 2.55, "2.5", color=COLORS["exact"], ha="right", va="bottom")
    right.text(3.03, 2.55, "3.0", color=COLORS["approx"], ha="left", va="bottom")
    right.set_xlim(-2.0, 3.6)
    right.set_ylim(-2.1, 2.9)
    right.set_aspect("equal")

    handles = [Patch(facecolor=fill("input"), edgecolor=COLORS["input"], label="piece of the input box"),
               Patch(facecolor=fill("exact"), edgecolor=COLORS["exact"], label="exact output sets"),
               Patch(facecolor=fill("approx"), edgecolor=COLORS["approx"], label="approximate star")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    return save(fig, out_dir, "o2_tiny_reach.svg")


def thresholds_figure(out_dir, model, exact, approx):
    """The output sets against the unsafe region output 1 >= c, one panel per threshold."""
    spec = n2v.Spec.from_box(LOWER, UPPER, unsafe_above(2.0))
    counterexample = n2v.verify(model, spec).counterexample
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.0), sharey=True)
    for ax, c in zip(axes, THRESHOLDS):
        ax.set_title(f"$c = {c}$", color=TEXT, loc="left")
        ax.set_xlabel("output 1")
        ax.grid(True, color="#e4e4e4", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.axvspan(c, 4.2, facecolor=fill("unsafe"), edgecolor="none")
        draw_sets(ax, approx, "approx")
        draw_exact_sets(ax, exact)
        ax.axvline(c, color=COLORS["unsafe"], linewidth=1.4, zorder=3)
        if c == 2.0:
            ax.plot(*counterexample.y, marker="o", markersize=6, color=COLORS["unsafe"],
                    markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        ax.set_xlim(-2.0, 4.2)
        ax.set_ylim(-2.1, 2.8)
    axes[0].set_ylabel("output 2")
    handles = [Patch(facecolor=fill("approx"), edgecolor=COLORS["approx"], label="approximate star"),
               Patch(facecolor=fill("exact"), edgecolor=COLORS["exact"], label="exact output sets"),
               Patch(facecolor=fill("unsafe"), edgecolor=COLORS["unsafe"], label="unsafe region: output 1 $\\geq c$"),
               Line2D([], [], marker="o", linestyle="none", color=COLORS["unsafe"],
                      label="output of the counterexample")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    return save(fig, out_dir, "o2_thresholds.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", help="the folder the SVG files are written to")
    out_dir = parser.parse_args().out_dir

    model = tiny_network()
    box = n2v.Star.from_bounds(LOWER, UPPER)
    exact = n2v.reach(model, box, "exact")
    approx = n2v.reach(model, box, "approx")
    print(f"exact: {len(exact)} stars, bounds {exact.bounds()}")
    print(f"approx: {len(approx)} star, bounds {approx.bounds()}")

    print("wrote", relu_neuron_figure(out_dir))
    print("wrote", tiny_reach_figure(out_dir, model, box, exact, approx))
    print("wrote", thresholds_figure(out_dir, model, exact, approx))


if __name__ == "__main__":
    main()
