"""Verify a pendulum, a plant whose dynamics are a Python function.

The script
1. writes the dynamics as a function and builds the closed loop with an ONNX controller;
2. proves that the angle stays between 0.55 and 1.22 for one second, at every time;
3. starts with less speed and gets a trajectory that falls below 0.55;
4. draws the reachable sets of the angle and the speed, with simulated trajectories.

Run (about 10 seconds on one machine):

    python examples/control/pendulum.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import n2v
from systems import DATA


def dynamics(x, u):
    """The angle and the angular speed; a mass of 0.5 on a rod of length 0.5, and a gravity of 1."""
    return [x[1], 2 * np.sin(x[0]) + 8 * u[0]]


def draw(result, runs, path):
    """Draw the sets between the samples and the simulated trajectories in the plane of the two states."""
    _, lower, upper = result.reach.segment_bounds()
    fig, ax = plt.subplots(figsize=(5, 4))
    for low, high in zip(lower, upper):
        ax.add_patch(plt.Rectangle(low, *(high - low), color="#f47230", alpha=0.12, linewidth=0))
    ax.plot(runs.path_states[..., 0].T, runs.path_states[..., 1].T, color="#666666", linewidth=0.7)
    for angle in (0.55, 1.22):
        ax.axvline(angle, color="#dc3c3d")
    ax.set_xlabel("angle")
    ax.set_ylabel("angular speed")
    ax.set_title("Reachable sets (orange), simulations (gray), unsafe outside the red lines", fontsize=8, loc="left")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    print(f"Figure: {path}")


def main():
    plant = n2v.nncs.NonlinearODE(dynamics, num_states=2, num_inputs=1, control_period=0.05)
    system = n2v.nncs.NNCS(os.path.join(DATA, "single_pendulum_controller.onnx"), plant)
    unsafe = [n2v.HalfSpace([[-1, 0]], [-1.22]), n2v.HalfSpace([[1, 0]], [0.55])]     # angle >= 1.22 or <= 0.55

    print("=== Angle 1 to 1.2, speed 0 to 0.2 ===")
    print(plant)
    initial = n2v.Box([1.0, 0.0], [1.2, 0.2])
    result = system.verify(initial, unsafe, steps=20)
    print(result)
    _, lower, upper = result.reach.segment_bounds()
    print(f"The angle stays between {lower[:, 0].min():.3f} and {upper[:, 0].max():.3f}")

    print("\n=== Angle 0.96 to 1.2, speed -0.1 to 0.2 ===")
    answer = system.verify(n2v.Box([0.96, -0.1], [1.2, 0.2]), unsafe, steps=20)
    print(answer)
    print(f"It starts at angle {answer.counterexample.states[0, 0]:.3f} and speed "
          f"{answer.counterexample.states[0, 1]:.3f}")

    starts = np.random.default_rng(0).uniform(*initial.bounds(), size=(20, 2))
    draw(result, system.simulate(starts, 20),
         os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "pendulum.png"))


if __name__ == "__main__":
    main()
