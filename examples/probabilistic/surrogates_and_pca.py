"""The two surrogates of the conformal method, and its PCA option for models with many outputs.

The conformal method fits a surrogate to the outputs of training samples, measures how far the outputs of calibration
samples lie from it, and returns a box around the surrogate, widened by a margin that the calibration fixes:
- the naive surrogate is the mean of the training outputs, so its box is centered on that mean;
- the clipping block surrogate is the convex hull of the training outputs; the distance of a calibration output to
  the hull is found by a linear program, and the box is the bounding box of the training outputs plus the margin.
With pca_components=k, the training outputs are first reduced to k components; the surrogate works on the k
components, its box is mapped back to the outputs by interval arithmetic, and the distances are measured on the full
outputs.

The script
1. compares the two surrogates, and the number of training samples of the clipping block, on the tiny network of the
   tutorial (2 outputs), where the exact reachable set is known, and draws the boxes;
2. runs the clipping block with and without PCA on a network with 100 outputs, beside the naive surrogate.
Every box is checked on 20000 fresh samples.

Run (about 30 seconds on one machine; the figure is written to outputs/ beside this script):

    python examples/probabilistic/surrogates_and_pca.py
"""

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from matplotlib.patches import Polygon

import n2v
from n2v.sets.plot import star_vertices

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tutorial"))
from plotting import COLORS, draw_box, draw_sets, new_axes, save  # noqa: E402
from tiny_network import tiny_network  # noqa: E402


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n=== {text} ===")


def as_function(network):
    """The network as a function from an array of inputs, one per row, to an array of outputs, one per row."""
    def model(inputs):
        with torch.no_grad():
            return network(torch.as_tensor(inputs, dtype=torch.float32)).numpy()
    return model


def wide_network():
    """10 inputs, two hidden layers of 32 ReLU neurons, 100 outputs; weights drawn with a fixed seed."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 100))
    return model.eval()


def run(model, input_box, fresh_outputs, **settings):
    """One conformal run with m=1000 calibration samples and epsilon=0.01, the other settings as given. Returns the
    box, the seconds and the share of the fresh outputs that the box holds."""
    config = n2v.ConformalReachConfig(m=1000, epsilon=0.01, seed=0, **settings)
    start = time.perf_counter()
    box = n2v.conformal_reach(model, input_box, config)
    seconds = time.perf_counter() - start
    return box, seconds, float(np.mean(box.contains(fresh_outputs)))


def share_text(share, box):
    """The share of fresh outputs inside the box, marked when it is below the stated coverage."""
    mark = "  (below the stated coverage)" if share < box.coverage else ""
    return f"{share:.4f}{mark}"


def compare_surrogates():
    """Part 1: naive and clipping block on the tiny network, with the exact reachable set for reference."""
    heading("Naive and clipping block surrogates on the tiny network")
    network = tiny_network()
    model = as_function(network)
    lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
    rng = np.random.default_rng(1)
    fresh_outputs = model(rng.uniform(lb, ub, size=(20000, 2)))

    exact = n2v.reach(network, n2v.Star.from_bounds(lb, ub), "exact")
    exact_lower, exact_upper = exact.bounds()
    print(f"exact reachable set: output 1 in [{exact_lower[0]:.4f}, {exact_upper[0]:.4f}], "
          f"output 2 in [{exact_lower[1]:.4f}, {exact_upper[1]:.4f}]")

    runs = [("naive", None), ("clipping_block", 100), ("clipping_block", None), ("clipping_block", 2000)]
    print(f"\n{'surrogate':<15} {'training':>8} {'seconds':>7}   {'output 1':>18}   {'output 2':>18}   "
          f"{'mean width':>10}   share of fresh outputs inside")
    boxes = {}
    for surrogate, training_samples in runs:
        box, seconds, share = run(model, n2v.Box(lb, ub), fresh_outputs, surrogate=surrogate,
                                  training_samples=training_samples)
        low, high = box.bounds()
        training = training_samples if training_samples is not None else 1000 // 2
        print(f"{surrogate:<15} {training:8d} {seconds:7.2f}   [{low[0]:7.4f}, {high[0]:7.4f}]   "
              f"[{low[1]:7.4f}, {high[1]:7.4f}]   {np.mean(high - low):10.4f}   {share_text(share, box)}")
        if training_samples is None:
            boxes[surrogate] = box
    print("training: the number of training samples (None in the config gives m // 2 = 500)")
    print(f"every box states: {boxes['naive'].get_guarantee_string()}")

    low, high = boxes["naive"].bounds()
    print(f"\nThe naive box is centered on the mean of its training outputs, {np.round((low + high) / 2, 4)}, and the")
    print("outputs of this network do not lie symmetrically around their mean. The clipping block box is the")
    print("bounding box of its training outputs plus the margin. Here its box narrows as the number of training")
    print("samples grows, and the run takes longer: each of its linear programs has one variable per training sample.")

    path = draw_surrogates(exact, boxes, fresh_outputs[:2000])
    print(f"\nfigure: {os.path.relpath(path, HERE)}")


def draw_surrogates(exact, boxes, outputs):
    """Draw the exact reachable set, sampled outputs and the boxes of the two surrogates."""
    fig, ax = new_axes(title="Two surrogates on the tiny network", figsize=(6.2, 4.6))
    draw_sets(ax, exact, "exact", label="exact reachable set")
    for star in exact:  # outlines, so that the flat pieces (a point and two segments) show too
        ax.add_patch(Polygon(star_vertices(star), closed=True, fill=False, edgecolor=COLORS["exact"], linewidth=1.2,
                             zorder=2.5))
    ax.plot(outputs[:, 0], outputs[:, 1], ".", color=COLORS["samples"], markersize=1.6, alpha=0.5,
            label="outputs of 2,000 fresh samples")
    low, high = boxes["naive"].bounds()
    draw_box(ax, low, high, "probabilistic", label="box of the naive surrogate", linestyle="--")
    low, high = boxes["clipping_block"].bounds()
    draw_box(ax, low, high, "probabilistic", label="box of the clipping block surrogate", linestyle="-")
    ax.set_xlim(-2.2, 3.2)
    ax.set_ylim(-2.0, 3.4)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    return save(fig, os.path.join(HERE, "outputs"), "surrogates.svg")


def compare_pca():
    """Part 2: the clipping block with and without PCA on a network with 100 outputs, beside the naive surrogate."""
    heading("PCA on a network with 100 outputs")
    model = as_function(wide_network())
    lb, ub = np.zeros(10), np.ones(10)
    rng = np.random.default_rng(1)
    fresh_outputs = model(rng.uniform(lb, ub, size=(20000, 10)))

    runs = [("naive", None), ("clipping_block", None), ("clipping_block", 8), ("clipping_block", 16)]
    print(f"{'surrogate':<15} {'PCA components':>14} {'seconds':>7}   {'mean width':>10}   "
          f"share of fresh outputs inside")
    for surrogate, components in runs:
        box, seconds, share = run(model, n2v.Box(lb, ub), fresh_outputs, surrogate=surrogate,
                                  pca_components=components)
        low, high = box.bounds()
        print(f"{surrogate:<15} {str(components):>14} {seconds:7.2f}   {np.mean(high - low):10.4f}   "
              f"{share_text(share, box)}")
    print(f"every box states: {box.get_guarantee_string()}")
    print("\nWithout PCA each linear program of the clipping block has two rows per output (here 200); with PCA, two")
    print("rows per component. The box found in the components is mapped back to the 100 outputs by interval arithmetic.")


def main():
    compare_surrogates()
    compare_pca()


if __name__ == "__main__":
    main()
