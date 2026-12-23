"""Extended tutorial: probabilistic reachability.

The conformal method runs the network on inputs drawn from the input box and returns a box that holds most of the
outputs, with a stated coverage and confidence. It reads no layer of the network, so it also applies where the sound
methods of the main tutorial do not. Its box is not sound: an output can lie outside it. The tiny network of steps 1 to 3
shows both sides, because its exact reachable set is known.

Run:
    python examples/tutorial/extended_probabilistic_reachability.py

The figure is written to --save-dir (default: outputs/ beside this script).
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Polygon

import n2v
from n2v.sets.plot import star_vertices
from plotting import COLORS, GRID, TEXT, draw_box, draw_sets, save
from tiny_network import tiny_network

HERE = os.path.dirname(os.path.abspath(__file__))


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n=== {text} ===")


def style(ax, xlabel="output 1", ylabel="output 2"):
    """Give a pair of axes the common look of the tutorial's figures."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw(exact, approx, prob_box, outputs, corner_output, save_dir):
    """Draw the approximate star, the exact sets, sampled outputs, the probabilistic box and the output of the corner
    x = (1, -1): the whole picture on the left, the region around that output on the right."""
    fig, (whole, zoom) = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    low, high = prob_box.bounds()
    window = ((2.2, 2.6), (-1.6, -1.2))
    near = np.all([(outputs[:, k] >= window[k][0]) & (outputs[:, k] <= window[k][1]) for k in range(2)], axis=0)
    for ax, shown in ((whole, outputs), (zoom, outputs[near])):
        draw_sets(ax, approx, "approx", label="approximate star")
        draw_sets(ax, exact, "exact", label="exact sets (6 stars)")
        # The dots are drawn as an image inside the SVG file, which keeps the file small.
        ax.plot(shown[:, 0], shown[:, 1], ".", color=COLORS["samples"], markersize=1.6, alpha=0.5, rasterized=True,
                label=f"outputs of {len(outputs):,} fresh samples")
        # Three exact stars are flat (a point and two segments); their outlines go over the samples to stay visible.
        for star in exact:
            ax.add_patch(Polygon(star_vertices(star), closed=True, fill=False, edgecolor=COLORS["exact"],
                                 linewidth=1.2, zorder=2.5))
        draw_box(ax, low, high, "probabilistic", label="probabilistic box", linestyle="-")
        ax.plot(*corner_output, "o", markerfacecolor="white", markeredgecolor=TEXT, markersize=7, zorder=4,
                label="output at x = (1, -1)")
        style(ax)
    whole.set_title("Output sets", color=TEXT, loc="left")
    whole.set_xlim(-1.9, 3.2)
    whole.set_ylim(-1.9, 2.7)
    zoom.set_title("Around the output of x = (1, -1)", color=TEXT, loc="left")
    zoom.set_xlim(*window[0])
    zoom.set_ylim(*window[1])
    handles, labels = whole.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return save(fig, save_dir, "probabilistic_box.svg")


def main():
    parser = argparse.ArgumentParser(description="Extended tutorial: probabilistic reachability.")
    parser.add_argument("--save-dir", default=os.path.join(HERE, "outputs"), help="folder for the figure")
    args = parser.parse_args()

    heading("the conformal method through n2v.reach")
    # [conformal]
    model = tiny_network()
    lower = np.array([-1.0, -1.0])
    upper = np.array([1.0, 1.0])
    config = n2v.ConformalReachConfig(m=1000, epsilon=0.01, seed=0)
    prob_box = n2v.reach(model, n2v.Box(lower, upper), "conformal", config=config)
    print(prob_box)
    # [conformal-end]

    heading("reading the probabilistic box")
    # [read]
    low, high = prob_box.bounds()
    print("lower bounds:", low)
    print("upper bounds:", high)
    print("coverage:", prob_box.coverage)
    print("confidence:", round(prob_box.confidence, 6))
    print(prob_box.get_guarantee_string())
    # [read-end]

    heading("the same samples, three values of epsilon")
    # [epsilon]
    for epsilon in (0.001, 0.01, 0.05):
        other = n2v.reach(model, n2v.Box(lower, upper), "conformal",
                          config=n2v.ConformalReachConfig(m=1000, epsilon=epsilon, seed=0))
        same_box = np.array_equal(other.lb, prob_box.lb) and np.array_equal(other.ub, prob_box.ub)
        print(f"epsilon {epsilon:<5}  same box: {same_box}  coverage {other.coverage:.3f}  "
              f"confidence {other.confidence:.4f}")
    # [epsilon-end]

    heading("beside the sound methods")
    # [compare]
    input_star = n2v.Star.from_bounds(lower, upper)
    exact = n2v.reach(model, input_star, "exact")
    approx = n2v.reach(model, input_star, "approx")
    rows = [("exact", exact.bounds()), ("approx", approx.bounds()), ("conformal", prob_box.bounds())]
    print(f"{'method':<10}  {'output 1':>16}  {'output 2':>16}")
    for name, (row_low, row_high) in rows:
        ranges = [f"[{row_low[k]:6.3f}, {row_high[k]:6.3f}]" for k in range(2)]
        print(f"{name:<10}  {ranges[0]:>16}  {ranges[1]:>16}")
    # [compare-end]

    heading("an empirical check with fresh samples")
    # [empirical]
    generator = np.random.default_rng(1)
    inputs = generator.uniform(lower, upper, size=(100_000, 2)).astype(np.float32)
    with torch.no_grad():
        outputs = model(torch.from_numpy(inputs)).numpy()
    inside = prob_box.contains(outputs)
    print(f"inside the box: {inside.sum()} of {len(inside)} fresh outputs, a share of {inside.mean():.4f}")
    # [empirical-end]

    heading("what the box does not give")
    # [not-sound]
    with torch.no_grad():
        corner_output = model(torch.tensor([[1.0, -1.0]])).numpy()[0]
    print("output at x = (1, -1):", corner_output)
    print("inside the probabilistic box:", prob_box.contains(corner_output))
    print("inside an exact set:", any(star.contains(corner_output) for star in exact))
    print("a Box:", isinstance(prob_box, n2v.Box))
    try:
        prob_box.to_star()
    except n2v.UnsupportedError as refusal:
        print("to_star() refused:", type(refusal).__name__)
    # [not-sound-end]

    heading("a model that is only a function")
    # [callable]
    weights_1 = model[0].weight.detach().numpy()
    weights_2 = model[2].weight.detach().numpy()

    def tiny_function(x):
        """The tiny network as a plain function: a batch of inputs in, a batch of outputs out, numpy arrays."""
        return np.maximum(x @ weights_1.T, 0.0) @ weights_2.T

    same = n2v.conformal_reach(tiny_function, n2v.Box(lower, upper), config)
    print(same)
    print("the same bounds as through n2v.reach:",
          np.array_equal(same.lb, prob_box.lb) and np.array_equal(same.ub, prob_box.ub))
    # [callable-end]

    path = draw(exact, approx, prob_box, outputs[:2000], corner_output, args.save_dir)
    print(f"\nfigure: {os.path.basename(path)}")


if __name__ == "__main__":
    main()
