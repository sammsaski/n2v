"""Verify an adaptive cruise control: a neural network steers a car that follows a braking one.

The script
1. builds the closed loop of a plant and an ONNX controller and simulates it;
2. proves that the car keeps its safe distance for 5 seconds, also between the samples of the controller;
3. starts 26 m closer and gets a trajectory that breaks the safe distance;
4. draws the margin to the safe distance over time, as reachable sets and as simulated trajectories.

Run (about 19 seconds on one machine):

    python examples/control/cruise_control.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from systems import cruise_control

# The margin to the safe distance: distance - (10 + 1.4 speed).
MARGIN = np.array([[1, 0, 0, -1, -1.4, 0]])


def draw(problem, times, lower, upper, path):
    """Draw the margin of the reachable sets and of 20 simulated trajectories."""
    starts = np.random.default_rng(0).uniform(*problem.initial.bounds(), size=(20, 6))
    runs = problem.system.simulate(starts, problem.steps, reference=problem.reference)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for (start, end), low, high in zip(times, lower[:, 0], upper[:, 0]):
        ax.fill_between([start, end], low, high, color="#f47230", alpha=0.35, linewidth=0)
    ax.plot(runs.path_times, (runs.path_states @ MARGIN[0]).T - 10, color="#666666", linewidth=0.7)
    ax.axhline(0, color="#dc3c3d")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("margin to the safe distance (m)")
    ax.set_title("Reachable sets (orange), simulations (gray), unsafe below the red line", fontsize=9, loc="left")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    print(f"Figure: {path}")


def main():
    problem = cruise_control()
    print("=== The closed loop ===")
    print(problem.system.plant)
    run = problem.system.simulate([100, 32, 0, 10.5, 30, 0], problem.steps, reference=problem.reference)
    print(f"One simulation: margin {(run.states @ MARGIN[0])[0] - 10:.1f} m at the start, "
          f"{(run.states @ MARGIN[0])[-1] - 10:.1f} m after 5 s")

    print("\n=== Lead car 90 to 110 m ahead ===")
    result = problem.system.verify(problem.initial, problem.unsafe, problem.steps, reference=problem.reference)
    print(result)
    print(result.reach)
    times, lower, upper = result.reach.segment_bounds(MARGIN)
    lower, upper = lower - 10, upper - 10
    print(f"The margin never falls below {lower.min():.1f} m")

    print("\n=== Lead car 64 to 70 m ahead ===")
    close = cruise_control(lead_position=(64.0, 70.0))
    answer = close.system.verify(close.initial, close.unsafe, close.steps, reference=close.reference)
    print(answer)
    print(f"It starts at {np.round(answer.counterexample.states[0], 2)}")

    draw(problem, times, lower, upper,
         os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "cruise_control.png"))


if __name__ == "__main__":
    main()
