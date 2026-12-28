"""Verify a classifier whose middle layer is a neural ODE.

The data are points in the plane, one class inside a ring of the other. The script
1. trains a network of a Linear layer, a NeuralODE and a Linear layer, in a few seconds;
2. proves for 20 test points that no input within 0.03 changes the class, or finds one that does;
3. follows one input set through the block and draws the sets at every time, with simulated trajectories.

Run (about a minute on one machine):

    python examples/neural_ode/classifier.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import n2v
from n2v.nn import NeuralODE

RADIUS = 0.03


def rings(count, rng):
    """Points of class 0 near the center and of class 1 on a ring around it."""
    label = rng.integers(0, 2, count)
    distance = np.where(label == 0, rng.uniform(0.0, 0.5, count), rng.uniform(0.9, 1.4, count))
    angle = rng.uniform(0, 2 * np.pi, count)
    return torch.tensor(np.stack([distance * np.cos(angle), distance * np.sin(angle)], axis=1)), torch.tensor(label)


def train(points, labels):
    """Three features, so that the flow can lift the inner class out of the ring."""
    torch.manual_seed(0)
    dynamics = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 3))
    net = nn.Sequential(nn.Linear(2, 3), NeuralODE(dynamics, time=1.0, tolerance=1e-6), nn.Linear(3, 2)).double()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.03)
    for _ in range(150):
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(points), labels).backward()
        optimizer.step()
    # The coarse solves were for the training only. The sets need the default tolerance.
    net[1].tolerance = 1e-8
    return net.eval()


def draw(net, point, path):
    """Draw the first two features over the time of the block."""
    first, block = net[0], net[1]
    box = n2v.Box(point - RADIUS, point + RADIUS)
    inside, = n2v.reach(nn.Sequential(first).eval(), box.to_star(), "exact")
    times, lower, upper = n2v.nncs.reach_flow(block, inside).segment_bounds()
    starts = first(torch.tensor(np.random.default_rng(1).uniform(*box.bounds(), size=(20, 2)))).detach()
    grid = np.linspace(0, block.time, 21)
    runs = np.stack([starts.numpy()] + [NeuralODE(block.dynamics, time=t)(starts).detach().numpy() for t in grid[1:]])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharex=True)
    for i, ax in enumerate(axes):
        for (start, end), low, high in zip(times, lower[:, i], upper[:, i]):
            ax.fill_between([start, end], low, high, color="#f47230", alpha=0.35, linewidth=0)
        ax.plot(grid, runs[..., i], color="#666666", linewidth=0.7)
        ax.set_xlabel("time in the block")
        ax.set_ylabel(f"feature {i + 1}")
    axes[0].set_title("Reachable sets (orange) and simulations (gray)", fontsize=9, loc="left")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    print(f"Figure: {path}")


def main():
    rng = np.random.default_rng(0)
    net = train(*rings(300, rng))
    points, labels = rings(20, rng)
    print("=== The network ===")
    print(net)
    right = net(points).argmax(1) == labels
    print(f"{int(right.sum())} of {len(points)} test points are classified correctly")

    print(f"\n=== Is the class the same within {RADIUS}? ===")
    counts = {}
    for point, label in zip(points.numpy(), labels.tolist()):
        # Unsafe: the score of the other class is at least that of the right one.
        row = np.zeros((1, 2))
        row[0, label], row[0, 1 - label] = 1.0, -1.0
        spec = n2v.Spec.from_box(point - RADIUS, point + RADIUS, n2v.HalfSpace(row, [0.0]))
        answer = n2v.verify(net, spec, methods=("approx", "falsify"))
        counts[answer.verdict] = counts.get(answer.verdict, 0) + 1
    print(", ".join(f"{verdict}: {count}" for verdict, count in sorted(counts.items())))
    print("UNSAT is a proof for the exact solution of the differential equation")

    print("\n=== One input set on its way through the block ===")
    draw(net, points.numpy()[0],
         os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "classifier.png"))


if __name__ == "__main__":
    main()
