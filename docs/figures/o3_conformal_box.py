"""Draw the probabilistic box of the tiny network for the two surrogates, beside the exact reachable set.

Usage: python o3_conformal_box.py OUT_DIR

The script computes the box twice: with `n2v.reach(..., "conformal")`, and step by step from the formulas of the
overview chapter "Probabilistic reachability". It stops with an error when the two differ, so the chapter and the
code cannot drift apart unnoticed. It prints the numbers that the chapter quotes and writes o3_conformal_box.svg.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import linprog

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "examples", "tutorial"))

import n2v  # noqa: E402
from plotting import COLORS, GRID, TEXT, draw_box, draw_sets, save  # noqa: E402
from tiny_network import tiny_network  # noqa: E402

LOWER = np.array([-1.0, -1.0])
UPPER = np.array([1.0, 1.0])
M = 1000          # calibration samples
EPSILON = 0.01    # miscoverage level
SEED = 0
FRESH = 100_000   # fresh inputs for the empirical check
DRAWN = 800       # of which this many are drawn


def outputs(model, inputs):
    """The outputs of the model for a batch of inputs, as a numpy array."""
    with torch.no_grad():
        return model(torch.as_tensor(inputs, dtype=torch.float32)).numpy()


def project_on_hull(y, vertices):
    """The point of the convex hull of `vertices` nearest to `y` in the max norm, by the linear program
    min z subject to |y - sum_j a_j v_j| <= z in every entry, sum_j a_j = 1, a >= 0."""
    t, n = vertices.shape
    cost = np.zeros(1 + t)
    cost[0] = 1.0
    rows = np.zeros((2 * n, 1 + t))
    rows[:n, 0] = -1.0
    rows[:n, 1:] = -vertices.T
    rows[n:, 0] = -1.0
    rows[n:, 1:] = vertices.T
    right = np.concatenate([-y, y])
    total = np.zeros((1, 1 + t))
    total[0, 1:] = 1.0
    solution = linprog(cost, A_ub=rows, b_ub=right, A_eq=total, b_eq=[1.0], bounds=[(0, None)] * (1 + t),
                       method="highs")
    return vertices.T @ solution.x[1:]


def conformal_steps(model, surrogate):
    """The steps of the chapter, one by one. Returns the box and the quantities on the way."""
    t, ell = M // 2, M - 1
    np.random.seed(SEED)
    training = outputs(model, np.random.uniform(LOWER, UPPER, size=(t, 2)).astype(np.float32))
    if surrogate == "clipping_block":
        scaling = outputs(model, np.random.uniform(LOWER, UPPER, size=(M // 10, 2)).astype(np.float32))
    calibration = outputs(model, np.random.uniform(LOWER, UPPER, size=(M, 2)).astype(np.float32))
    if surrogate == "naive":
        mean = training.mean(axis=0)
        low, high = mean, mean
        scale_errors = training - mean
        calibration_errors = calibration - mean
    else:
        low, high = training.min(axis=0), training.max(axis=0)
        scale_errors = scaling - np.array([project_on_hull(y, training) for y in scaling])
        calibration_errors = calibration - np.array([project_on_hull(y, training) for y in calibration])
    tau_star = max(1e-5 * np.abs(scale_errors).mean(), 1e-10)
    tau = np.maximum(tau_star, np.abs(scale_errors).max(axis=0))
    scores = np.max(np.abs(calibration_errors) / tau, axis=1)
    threshold = np.sort(scores)[ell - 1]
    return {"training": training, "surrogate": (low, high), "tau": tau, "threshold": threshold,
            "box": (low - tau * threshold, high + tau * threshold)}


def style(ax, title):
    """The common look of a panel."""
    ax.set_title(title, color=TEXT, loc="left")
    ax.set_xlabel("output 1")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    model = tiny_network()
    exact = n2v.reach(model, n2v.Star.from_bounds(LOWER, UPPER), "exact")
    exact_lb, exact_ub = exact.bounds()
    print(f"exact method: {len(exact)} stars, output 1 in [{exact_lb[0]:.4f}, {exact_ub[0]:.4f}], "
          f"output 2 in [{exact_lb[1]:.4f}, {exact_ub[1]:.4f}]")

    rng = np.random.default_rng(1)
    fresh = outputs(model, rng.uniform(LOWER, UPPER, size=(FRESH, 2)).astype(np.float32))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharex=True, sharey=True)
    for ax, surrogate, title in zip(axes, ("naive", "clipping_block"), ("Naive surrogate", "Clipping block surrogate")):
        config = n2v.ConformalReachConfig(surrogate=surrogate, m=M, epsilon=EPSILON, seed=SEED)
        pbox = n2v.reach(model, n2v.Box(LOWER, UPPER), "conformal", config=config)
        lb, ub = pbox.bounds()
        steps = conformal_steps(model, surrogate)
        if not np.allclose(steps["box"][0], lb, rtol=1e-5, atol=1e-6) or not np.allclose(steps["box"][1], ub, rtol=1e-5, atol=1e-6):
            raise SystemExit(f"{surrogate}: the steps of the chapter give {steps['box']}, n2v gives {(lb, ub)}")
        inside = np.mean(np.all((fresh >= lb) & (fresh <= ub), axis=1))
        low, high = steps["surrogate"]
        print(f"\n{surrogate}: t = {config.training_samples}, m = {config.m}, ell = {config.ell}, epsilon = {config.epsilon}")
        print(f"  surrogate box: output 1 in [{low[0]:.4f}, {high[0]:.4f}], output 2 in [{low[1]:.4f}, {high[1]:.4f}]")
        print(f"  tau = [{steps['tau'][0]:.4f}, {steps['tau'][1]:.4f}], threshold R_(ell) = {steps['threshold']:.4f}")
        print(f"  probabilistic box: output 1 in [{lb[0]:.4f}, {ub[0]:.4f}], output 2 in [{lb[1]:.4f}, {ub[1]:.4f}]")
        print(f"  {pbox!r}")
        print(f"  {pbox.get_guarantee_string()}")
        print(f"  share of {FRESH} fresh outputs inside the box: {inside:.5f}")
        print("  the steps of the chapter give the same box as n2v.reach")

        draw_sets(ax, exact, "exact", label="exact reachable set (6 stars)")
        ax.scatter(fresh[:DRAWN, 0], fresh[:DRAWN, 1], s=5, color=COLORS["samples"], alpha=0.6, linewidths=0,
                   label=f"outputs of {DRAWN:,} random inputs")
        if surrogate == "naive":
            ax.plot(low[0], low[1], marker="x", markersize=8, color=COLORS["probabilistic"], linestyle="none",
                    label="surrogate: mean of the training outputs")
        else:
            draw_box(ax, low, high, "probabilistic", label="surrogate box: bounds of the training outputs",
                     linestyle=":")
        draw_box(ax, lb, ub, "probabilistic", label="probabilistic box", linestyle="-")
        style(ax, title)
    axes[0].set_ylabel("output 2")
    entries = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    # Filled column by column: the first row reads exact set, outputs, probabilistic box; the second the surrogates.
    order = ["exact reachable set (6 stars)", "surrogate: mean of the training outputs",
             f"outputs of {DRAWN:,} random inputs", "surrogate box: bounds of the training outputs", "probabilistic box"]
    fig.legend([entries[label] for label in order], order, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.08), markerscale=1.5)
    fig.tight_layout()
    print("\nwrote", save(fig, out_dir, "o3_conformal_box.svg"))


if __name__ == "__main__":
    main()
