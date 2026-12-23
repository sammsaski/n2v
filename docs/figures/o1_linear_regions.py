"""Draw the linear pieces of the tiny network on its input box and the image of each piece: o1_linear_regions.svg.

The hidden layer computes z = W1 x. Each hidden neuron is active (z_i >= 0) on one side of the line z_i = 0, so the
three lines cut the input box into pieces with a fixed pattern of active neurons. On a piece the network is the
linear map W2 D W1, where D is the diagonal matrix of the pattern. The pieces are stars cut out of the input box
with Star.intersect_half_space; their images are checked against the six sets of n2v.reach with the exact method.

Usage: python o1_linear_regions.py OUT_DIR
"""

import itertools
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import n2v
from n2v.sets.plot import star_vertices

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "tutorial"))
from plotting import COLORS, GRID, TEXT, draw_box, draw_sets, save  # noqa: E402
from tiny_network import tiny_network  # noqa: E402


def weights(model):
    """W1 and W2 of the tiny network as float64 arrays (it has no biases)."""
    return (model[0].weight.detach().double().numpy(), model[2].weight.detach().double().numpy())


def linear_pieces(box, w1):
    """The pieces of the box with a fixed pattern of active neurons, as (pattern, star) pairs.

    A pattern whose piece is only the point 0 (where all three lines meet) is left out.
    """
    pieces = []
    for pattern in itertools.product((1, 0), repeat=w1.shape[0]):
        # Active: z_i >= 0, written -W1[i] x <= 0. Inactive: W1[i] x <= 0.
        rows = np.array([-w1[i] if active else w1[i] for i, active in enumerate(pattern)])
        piece = box.intersect_half_space(rows, np.zeros(len(pattern)))
        if piece.is_empty():
            continue
        lower, upper = piece.bounds()
        if np.all(upper - lower < 1e-6):
            continue
        pieces.append((pattern, piece))
    return pieces


def label(pattern):
    return "".join(str(active) for active in pattern)


def draw_image(ax, star):
    """Draw the image of one piece: a polygon, a segment or a point. Return a point to put its label at."""
    points = star_vertices(star, n_directions=256)
    spread = points.max(axis=0) - points.min(axis=0)
    if np.all(spread < 1e-9):
        ax.plot(*points[0], marker="o", markersize=6, color=COLORS["exact"], zorder=3)
        return points[0]
    centered = points - points.mean(axis=0)
    if np.linalg.matrix_rank(centered, tol=1e-9) < 2:
        ends = points[[np.argmin(points[:, 0]), np.argmax(points[:, 0])]]
        ax.plot(ends[:, 0], ends[:, 1], color=COLORS["exact"], linewidth=2.4, solid_capstyle="round", zorder=3)
        return ends.mean(axis=0)
    draw_sets(ax, [star], "exact")
    return points.mean(axis=0)


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw(out_dir, extension="svg"):
    model = tiny_network()
    w1, w2 = weights(model)
    lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
    box = n2v.Star.from_bounds(lb, ub)
    pieces = linear_pieces(box, w1)
    images = [piece.affine_map(w2 @ np.diag(pattern) @ w1) for pattern, piece in pieces]

    exact = n2v.reach(model, box, "exact")
    found = sorted(tuple(np.round(np.concatenate(s.bounds()), 5)) for s in exact)
    ours = sorted(tuple(np.round(np.concatenate(s.bounds()), 5)) for s in images)
    if found != ours:
        raise SystemExit("the images of the pieces differ from the sets of the exact method")
    print(f"{len(pieces)} pieces; their images are the {len(exact)} sets of the exact method")
    for (pattern, piece), image in zip(pieces, images):
        lower, upper = image.bounds()
        print(f"  pattern {label(pattern)}: output 1 in [{lower[0]:.3g}, {upper[0]:.3g}],"
              f" output 2 in [{lower[1]:.3g}, {upper[1]:.3g}]")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.6), gridspec_kw={"wspace": 0.28})
    style(left, "input 1", "input 2")
    style(right, "output 1", "output 2")
    left.set_title("Input space", color=TEXT, loc="left")
    right.set_title("Output space", color=TEXT, loc="left")

    draw_sets(left, [piece for _, piece in pieces], "exact")
    draw_box(left, lb, ub, "input", linestyle="-")
    for pattern, piece in pieces:
        center = star_vertices(piece, n_directions=256).mean(axis=0)
        left.text(*center, label(pattern), ha="center", va="center", fontsize=10, color=TEXT)
    for i, row in enumerate(w1):
        direction = np.array([-row[1], row[0]])
        end = direction / np.abs(direction).max()
        left.plot([-end[0], end[0]], [-end[1], end[1]], color=COLORS["input"], linewidth=1.0, linestyle=":")
        left.text(*(end * 1.1), f"$z_{i + 1} = 0$", ha="center", va="center", fontsize=9, color=TEXT)
    left.set_xlim(-1.25, 1.25)
    left.set_ylim(-1.25, 1.25)

    offsets = {"000": (-0.3, -0.22), "001": (-0.3, -0.3), "010": (-0.3, -0.3)}
    for (pattern, _), image in zip(pieces, images):
        anchor = draw_image(right, image)
        dx, dy = offsets.get(label(pattern), (0.0, 0.0))
        right.text(anchor[0] + dx, anchor[1] + dy, label(pattern), ha="center", va="center", fontsize=10,
                   color=TEXT, zorder=4)
    right.set_xlim(-1.8, 2.8)
    right.set_ylim(-1.8, 2.3)

    path = save(fig, out_dir, "o1_linear_regions." + extension)
    print("wrote", path)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python o1_linear_regions.py OUT_DIR")
    draw(sys.argv[1])


if __name__ == "__main__":
    main()
