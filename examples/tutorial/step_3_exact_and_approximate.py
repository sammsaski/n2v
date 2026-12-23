"""Step 3 of the n2v tutorial: exact and approximate.

Runs the exact and the approximate method of the tiny network on the same input box and compares them, chooses the
method of a single layer with layer_methods, asks n2v.check_support which rule each layer gets, and shows what
happens when a layer has no exact rule: the tiny network with a Tanh layer after its last layer.

Run:
    python examples/tutorial/step_3_exact_and_approximate.py [--save-dir DIR]

The two figures go to DIR, or to an outputs/ folder beside this script.
"""

import argparse
import os

import numpy as np
import torch

import n2v
from n2v.sets.plot import star_vertices
from plotting import COLORS, TEXT, draw_polygon, draw_sets, new_axes, save
from tiny_network import tiny_network


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n== {text} ==")


def show(name, result):
    """Print the number of stars of a result and the range of its two output dimensions, to three decimals."""
    lower, upper = result.bounds()
    lower, upper = np.round(lower, 3) + 0.0, np.round(upper, 3) + 0.0
    stars = f"{len(result)} star{'' if len(result) == 1 else 's'}"
    print(f"{name}  {stars:7}  dimension 1 in [{lower[0]:6.3f}, {upper[0]:6.3f}]   "
          f"dimension 2 in [{lower[1]:6.3f}, {upper[1]:6.3f}]")


def draw_relaxation(lower, upper, example, save_dir):
    """The triangle that the approximate ReLU rule puts around one neuron whose input ranges over [lower, upper].

    `example` is one input of the neuron. The figure marks what the ReLU gives there and how far the triangle goes.
    """
    fig, ax = new_axes(xlabel="input of the neuron, $h$", ylabel="output of the neuron, $z$", figsize=(5.4, 3.9))
    top = upper * (example - lower) / (upper - lower)
    draw_polygon(ax, [(lower, 0.0), (upper, upper), (0.0, 0.0)], "approx", label="triangle of the approximate rule")
    ax.plot([lower, 0.0, upper], [0.0, 0.0, upper], color=COLORS["exact"], linewidth=2.4, solid_capstyle="round",
            label="ReLU, $z = \\max(0, h)$")
    ax.plot([example, example], [max(example, 0.0), top], color=TEXT, linewidth=1.0, linestyle=":")
    ax.plot(example, max(example, 0.0), marker="o", markersize=6, color=COLORS["exact"], linestyle="none")
    ax.plot(example, top, marker="o", markersize=6, color=COLORS["approx"], linestyle="none")
    ax.annotate(f"the triangle allows $z$ up to {top:g}", (example, top), xytext=(-8, 8), textcoords="offset points",
                ha="right", fontsize=9, color=TEXT)
    ax.annotate(f"the ReLU gives $z$ = {max(example, 0.0):g}", (example, max(example, 0.0)), xytext=(8, -12),
                textcoords="offset points", ha="left", fontsize=9, color=TEXT)
    high = lower + 0.87 * (upper - lower)
    ax.annotate("$z \\leq u\\,(h - l)\\,/\\,(u - l)$", (high, upper * (high - lower) / (upper - lower)),
                xytext=(-8, 8), textcoords="offset points", ha="right", fontsize=9, color=TEXT)
    ax.annotate("$z \\geq h$", (0.75 * upper, 0.75 * upper), xytext=(10, -10), textcoords="offset points",
                ha="left", fontsize=9, color=TEXT)
    ax.annotate("$z \\geq 0$", (lower / 2, 0.0), xytext=(0, -14), textcoords="offset points", ha="center",
                fontsize=9, color=TEXT)
    ax.set_xticks([lower, 0.0, example, upper],
                  [f"$l$ = \u2212{-lower:g}", "0", f"{example:g}", f"$u$ = {upper:g}"])
    ax.set_xlim(lower - 0.25, upper + 0.45)
    ax.set_ylim(-0.3, upper + 0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), frameon=False, ncol=2)
    return save(fig, save_dir, "step_3_relaxation.svg")


def draw_exact_and_approx(exact, approx, save_dir):
    """The approximate star, and the six exact sets on top of it; a set without area is a thick line or a dot."""
    fig, ax = new_axes(figsize=(5.0, 4.4))
    draw_sets(ax, approx, "approx", label="approximate method (1 star)")
    draw_sets(ax, exact, "exact", label="exact method (6 stars)")
    for output_set in exact:
        corners = star_vertices(output_set)
        extent = np.ptp(corners, axis=0)
        if extent.max() < 1e-6:
            ax.plot(*corners[0], marker="o", markersize=5, color=COLORS["exact"])
        elif np.linalg.svd(corners - corners.mean(axis=0), compute_uv=False)[-1] < 1e-6 * extent.max():
            ends = corners[[np.argmin(corners[:, 0]), np.argmax(corners[:, 0])]]
            ax.plot(ends[:, 0], ends[:, 1], color=COLORS["exact"], linewidth=2.4, solid_capstyle="round")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.14), frameon=False)
    return save(fig, save_dir, "step_3_exact_and_approx.svg")


def main():
    parser = argparse.ArgumentParser(description="Step 3 of the n2v tutorial: exact and approximate.")
    parser.add_argument("--save-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                        help="folder for the figures (default: outputs/ beside this script)")
    args = parser.parse_args()
    model = tiny_network()
    input_set = n2v.Star.from_bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))

    heading("The approximate method")
    # [approx]
    approx = n2v.reach(model, input_set, "approx")
    print(approx.record)
    print(approx[0])
    # [approx-end]
    # The first hidden neuron: its input ranges over [-1.5, 1.5] on the box and is 0.5 at the corner (1, -1).
    relaxation = draw_relaxation(-1.5, 1.5, 0.5, args.save_dir)

    heading("Exact and approximate")
    # [compare]
    exact = n2v.reach(model, input_set, "exact")
    show("exact ", exact)
    show("approx", approx)
    with torch.no_grad():
        print("output at the corner (1, -1):", model(torch.tensor([[1.0, -1.0]])).numpy()[0])
    # [compare-end]
    figure = draw_exact_and_approx(exact, approx, args.save_dir)

    heading("One layer approximate")
    # [layer-methods]
    config = n2v.ReachConfig(method="exact", layer_methods={"ReLU_2": "approx"})
    result = n2v.reach(model, input_set, "exact", config=config)
    print(result.record)
    # [layer-methods-end]

    heading("One layer exact")
    # [layer-methods-exact]
    config = n2v.ReachConfig(method="approx", layer_methods={"ReLU_2": "exact"})
    result = n2v.reach(model, input_set, "approx", config=config)
    print(result.record)
    # [layer-methods-exact-end]

    heading("What check_support reports")
    # [check-support]
    print(n2v.check_support(model, method="exact"))
    print()
    print(n2v.check_support(model, method="exact", layer_methods={"ReLU_2": "approx"}))
    # [check-support-end]

    heading("A network with a Tanh layer")
    # [tanh-model]
    tanh_model = torch.nn.Sequential(*tiny_network(), torch.nn.Tanh()).eval()
    print(n2v.NeuralNetwork(tanh_model))
    # [tanh-model-end]

    heading("The exact method is refused")
    # [refusal]
    try:
        n2v.reach(tanh_model, input_set, "exact")
    except n2v.UnsupportedError as refusal:
        print(refusal)
    # [refusal-end]

    heading("The gap before a run")
    # [gap]
    print(n2v.check_support(tanh_model, method="exact"))
    # [gap-end]

    heading("The approximation accepted at the Tanh layer")
    # [accept]
    config = n2v.ReachConfig(method="exact", layer_methods={"Tanh": "approx"})
    mixed = n2v.reach(tanh_model, input_set, "exact", config=config)
    print(mixed.record)
    show("exact ReLU, approximate Tanh", mixed)
    show("approximate everywhere      ", n2v.reach(tanh_model, input_set, "approx"))
    # [accept-end]

    print("\nfigures:", os.path.basename(relaxation), os.path.basename(figure))


if __name__ == "__main__":
    main()
