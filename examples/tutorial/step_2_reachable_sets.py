"""Step 2 of the n2v tutorial: reachable sets.

Reads the input set of the tiny network from a VNN-LIB file, the box [-1, 1] x [-1, 1], and computes its exact
reachable set: the run and its record, the output sets and their bounds, a check against the outputs of sampled
inputs, and three figures, the input box, the output sets and the sampled outputs.

Run:
    python examples/tutorial/step_2_reachable_sets.py [--save-dir DIR]

The figures go to DIR, or to an outputs/ folder beside this script.
"""

import argparse
import itertools
import os

import numpy as np
import torch

import n2v
from n2v.sets.plot import star_vertices
from plotting import COLORS, TEXT, draw_sets, new_axes, save
from tiny_network import tiny_network

PROPERTY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tiny_network", "property_1.vnnlib")


def bounds_from_vnnlib(path):
    """The lower and the upper bounds of the inputs, read from a VNN-LIB file."""
    spec = n2v.Spec.from_vnnlib(n2v.load_vnnlib(path))
    region = spec.regions[0]
    return region.lb, region.ub


def bounds_in_code():
    """The same bounds, written in code."""
    lower = np.array([-1.0, -1.0])
    upper = np.array([1.0, 1.0])
    return lower, upper


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n== {text} ==")


def show(name, lower, upper):
    """Print the range of the two output dimensions, rounded to three decimals."""
    lower, upper = np.round(lower, 3) + 0.0, np.round(upper, 3) + 0.0
    ranges = [f"dimension {i + 1} in [{low:6.3f}, {high:6.3f}]" for i, (low, high) in enumerate(zip(lower, upper))]
    print(f"{name}  {'   '.join(ranges)}")


def area_and_center(corners):
    """The area and the center of mass of a convex polygon whose corners are given in order."""
    x, y = corners[:, 0], corners[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = cross.sum() / 2
    if abs(area) < 1e-9:
        return 0.0, corners.mean(axis=0)
    center = np.array([((x + np.roll(x, -1)) * cross).sum(), ((y + np.roll(y, -1)) * cross).sum()]) / (6 * area)
    return abs(area), center


def linear_pieces(model, input_set):
    """The pieces of the input set on which no hidden neuron changes sign, as (signs, center) pairs.

    A piece is the input set cut by one half-space per hidden neuron. Pieces without area are left out: on this
    network two sign patterns hold only the point (0, 0).
    """
    weights = model[0].weight.detach().double().numpy()
    bias = model[0].bias.detach().double().numpy()
    pieces = []
    for signs in itertools.product((1.0, -1.0), repeat=len(weights)):
        signs = np.array(signs)
        # sign * (w x + b) >= 0 for each neuron, written as -sign * w x <= sign * b
        piece = input_set.intersect_half_space(-signs[:, None] * weights, signs * bias)
        corners = star_vertices(piece)
        if corners is None or len(corners) < 3:
            continue
        area, center = area_and_center(corners)
        if area > 1e-9:
            pieces.append(("".join("+" if s > 0 else "\u2212" for s in signs), center))
    return pieces


def draw_input_box(model, input_set, pieces, save_dir):
    """The input box with the three lines on which a hidden neuron is 0, and the sign pattern of each piece."""
    fig, ax = new_axes(xlabel="input 1", ylabel="input 2", figsize=(4.4, 4.2))
    draw_sets(ax, [input_set], "input", label="input box")
    weights = model[0].weight.detach().double().numpy()
    for number, (a, b) in enumerate(weights, start=1):
        # The line a x1 + b x2 = 0 runs through (0, 0); its two ends lie on the edge of the box.
        end = np.array([-b, a]) / np.abs([a, b]).max()
        end = end if end[0] + end[1] > 0 else -end
        ax.plot([-end[0], end[0]], [-end[1], end[1]], color=COLORS["input"], linestyle="--", linewidth=1,
                label="a hidden neuron is 0" if number == 1 else None)
        ax.annotate(f"$h_{number} = 0$", end, xytext=(3, 3), textcoords="offset points", color=TEXT, fontsize=9)
    for signs, center in pieces:
        ax.text(center[0], center[1], signs, ha="center", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(-1.2, 1.45)
    ax.set_ylim(-1.2, 1.3)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.14), frameon=False, ncol=2)
    return save(fig, save_dir, "step_2_input_box.svg")


def draw_exact_sets(ax, result, label):
    """The output sets of the exact run. A set without area is drawn as a thick line or a dot."""
    draw_sets(ax, result, "exact", label=label)
    for output_set in result:
        corners = star_vertices(output_set)
        extent = np.ptp(corners, axis=0)
        if extent.max() < 1e-6:
            ax.plot(*corners[0], marker="o", markersize=5, color=COLORS["exact"])
        elif np.linalg.svd(corners - corners.mean(axis=0), compute_uv=False)[-1] < 1e-6 * extent.max():
            ends = corners[[np.argmin(corners[:, 0]), np.argmax(corners[:, 0])]]
            ax.plot(ends[:, 0], ends[:, 1], color=COLORS["exact"], linewidth=2.4, solid_capstyle="round")


def draw_output_sets(model, result, pieces, save_dir):
    """The output sets of the exact run, each labeled with the signs of the piece it comes from."""
    fig, ax = new_axes(figsize=(4.4, 4.2))
    draw_exact_sets(ax, result, "output sets (exact method)")
    for signs, center in pieces:
        with torch.no_grad():
            image = model(torch.tensor(center[None], dtype=torch.float32)).numpy()[0]
        flat = signs.count("+") < 2
        ax.annotate(signs, image, xytext=(-6, -6) if flat else (0, 0), textcoords="offset points",
                    ha="right" if flat else "center", va="top" if flat else "center", fontsize=9, color=TEXT)
    ax.set_xlim(-1.8, 2.8)
    ax.set_ylim(-1.8, 2.3)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.14), frameon=False)
    return save(fig, save_dir, "step_2_output_sets.svg")


def draw_samples(result, outputs, corner_output, save_dir):
    """The outputs of the sampled inputs on top of the reachable set, and the output at the corner (1, -1)."""
    fig, ax = new_axes(xlabel="output dimension 1", ylabel="output dimension 2", figsize=(5.0, 4.4))
    draw_exact_sets(ax, result, "reachable set (exact method)")
    ax.scatter(outputs[:, 0], outputs[:, 1], s=7, color=COLORS["samples"], linewidths=0, zorder=3,
               label=f"outputs of {len(outputs)} sampled inputs")
    ax.plot(*corner_output, marker="o", markersize=7, markerfacecolor="white", markeredgecolor=COLORS["exact"],
            markeredgewidth=1.6, linestyle="none", zorder=4,
            label="largest output dimension 1, reached by no sample")
    ax.set_xlim(-1.8, 2.8)
    ax.set_ylim(-1.8, 2.3)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.14), frameon=False)
    return save(fig, save_dir, "step_2_samples.svg")


def main():
    parser = argparse.ArgumentParser(description="Step 2 of the n2v tutorial: reachable sets.")
    parser.add_argument("--save-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                        help="folder for the figures (default: outputs/ beside this script)")
    args = parser.parse_args()
    model = tiny_network()

    heading("The specification")
    # [specification]
    lower, upper = bounds_from_vnnlib(PROPERTY)
    print("lower bounds of the inputs:", lower)
    print("upper bounds of the inputs:", upper)
    # [specification-end]
    in_code = bounds_in_code()
    print("the bounds written in code are the same:",
          bool(np.array_equal(lower, in_code[0]) and np.array_equal(upper, in_code[1])))

    heading("The input set")
    # [input-set]
    input_set = n2v.Star.from_bounds(lower, upper)
    print(input_set)
    print("center c:", input_set.center)
    print("basis V:", input_set.generators.tolist())
    print("predicate bounds:", input_set.predicate_lb.ravel(), "to", input_set.predicate_ub.ravel())
    # [input-set-end]

    heading("The reach set and the record of the run")
    # [reach]
    result = n2v.reach(model, input_set, "exact")
    print(result.record)
    # [reach-end]

    heading("The output sets")
    # [sets]
    print("number of stars:", len(result))
    print("exact:", result.exact)
    for index, output_set in enumerate(result):
        show(f"star {index}", *output_set.bounds())
    # [sets-end]

    heading("Bounds of the result")
    # [bounds]
    show("bounds()         ", *result.bounds())
    show("estimate_bounds()", *result.estimate_bounds())
    # [bounds-end]

    heading("A check with sampled inputs")
    # [samples]
    rng = np.random.default_rng(0)
    inputs = rng.uniform(lower, upper, size=(500, 2))
    with torch.no_grad():
        outputs = model(torch.tensor(inputs, dtype=torch.float32)).double().numpy()
    inside = np.zeros(len(outputs), dtype=bool)
    for output_set in result:
        inside |= output_set.contains(outputs)
    print(f"{inside.sum()} of {len(outputs)} sampled outputs lie in one of the {len(result)} stars")
    print("largest value of output dimension 1 among the samples:", round(float(outputs[:, 0].max()), 3))
    with torch.no_grad():
        corner_output = model(torch.tensor([[1.0, -1.0]])).numpy()[0]
    print("output at the corner (1, -1):", corner_output)
    # [samples-end]

    pieces = linear_pieces(model, input_set)
    print("\nfigures:", os.path.basename(draw_input_box(model, input_set, pieces, args.save_dir)),
          os.path.basename(draw_output_sets(model, result, pieces, args.save_dir)),
          os.path.basename(draw_samples(result, outputs, corner_output, args.save_dir)))


if __name__ == "__main__":
    main()
