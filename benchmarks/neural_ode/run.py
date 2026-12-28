"""Benchmark of the NeuralODE layer on the spirals of NNV and on random blocks.

The two spirals are neural ODEs with 2 states and 10 hidden neurons, one with linear and one with tanh dynamics,
followed for 10 time units as in NNV's examples. The random blocks show how the time grows with the size.

"Mean width" is that of the set at the end. "Simulated" is the spread of 500 trajectories there, which is far below
the true width for many states. "Outside" counts the trajectories that end outside the bounds; it must be 0.

Run (about a minute; the rows run in parallel processes):

    python benchmarks/neural_ode/run.py [--jobs 4]
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn

import n2v
from n2v.nn import NeuralODE

# From NNV, code/nnv/examples/NN/NeuralODEs/benchmark_dynamics: spiral.m and spiral_non.m.
LINEAR = (
    [[-0.32294768, 0.59955627], [0.47014388, -0.39748120], [-0.56326932, 0.33752987], [0.45147443, 0.31528524],
     [0.41403031, -0.47271276], [-0.12952870, -0.62095606], [-0.41343114, -0.45678866], [-0.33266136, 0.29245856],
     [0.50114638, 0.39612201], [0.47665390, 0.55137879]],
    [0.0038923009, 0.0037905588, 0.0017197595, -0.0033185149, 0.0024190384, -0.0013056855, 0.0011365928,
     -0.00042518601, -0.0025141449, 0.0010660964],
    [[-0.50525320, 0.34800902, -0.34015974, -0.40054744, 0.39193857, 0.59363592, 0.56743664, -0.33811751,
      -0.36945280, -0.46805024],
     [-0.41715327, 0.56257814, -0.56921810, 0.60423535, 0.53992182, -0.14412111, -0.45906776, -0.35295558,
      0.49238238, 0.43526673]],
    [-0.0013696412, 0.00060380378])
TANH = (
    [[0.2911133, 0.12008807], [-0.24582624, 0.23181419], [-0.25797904, 0.21687193], [-0.19282854, -0.2602416],
     [0.26780415, -0.20697702], [0.23462369, 0.2294843], [-0.2583547, 0.21444395], [-0.04514714, 0.29514763],
     [-0.15318371, -0.275755], [0.24873598, 0.21018365]],
    [0.0038677, -0.00026365, -0.007168970, 0.02469357, 0.01338706, 0.00856025, -0.00888401, 0.00516089,
     -0.00634514, -0.01914518],
    [[-0.58693904, -0.814841, -0.8175157, 0.97060364, 0.6908913, -0.92446184, -0.79249185, -1.1507587, 1.2072723,
      -0.7983982],
     [1.1564877, -0.8991244, -1.0774536, -0.6731967, 1.0154784, 0.8984464, -1.0766245, -0.238209, -0.5233613,
      0.8886671]],
    [-0.04129209, -0.01508532])


def spiral(weights, activation, substeps):
    """The spiral with the given weights, followed for 10 time units."""
    layers = [nn.Linear(2, 10), nn.Linear(10, 2)]
    with torch.no_grad():
        for layer, weight, bias in zip(layers, weights[::2], weights[1::2]):
            layer.weight, layer.bias = nn.Parameter(torch.tensor(weight)), nn.Parameter(torch.tensor(bias))
    return NeuralODE(nn.Sequential(*[layers[0], *activation, layers[1]]).double(), time=10.0, substeps=substeps)


def random_block(states, hidden, activation):
    """A block with normal weights, scaled so that the dynamics stay of order 1."""
    torch.manual_seed(0)
    layers = [nn.Linear(states, hidden), nn.Linear(hidden, states)]
    for layer, size in zip(layers, (states, hidden)):
        nn.init.normal_(layer.weight, std=size ** -0.5)
        nn.init.normal_(layer.bias, std=0.1)
    return NeuralODE(nn.Sequential(layers[0], *activation, layers[1]).double(), time=1.0)


def problem(name, radius):
    """(block, center of the input box)"""
    if name == "spiral, linear":
        return spiral(LINEAR, [], 1), np.array([2.0, 0.0])
    if name == "spiral, tanh":
        return spiral(TANH, [nn.Tanh()], 500), np.array([2.0, 0.0])
    kind, states, hidden = name.split()[1:]
    activation = {"linear": [], "tanh": [nn.Tanh()]}[kind]
    return (random_block(int(states), int(hidden), activation),
            np.random.default_rng(0).normal(size=int(states)))


ROWS = [("spiral, linear", 0.01), ("spiral, linear", 0.1), ("spiral, tanh", 0.01), ("spiral, tanh", 0.1),
        ("random tanh 10 20", 0.05), ("random tanh 40 80", 0.05), ("random linear 100 200", 0.05),
        ("random linear 676 676", 0.05)]


def row(name, radius):
    """One line of the table."""
    torch.set_num_threads(1)
    block, center = problem(name, radius)
    box = n2v.Box(center - radius, center + radius)
    net = nn.Sequential(block).eval()
    started = time.perf_counter()
    out, = n2v.reach(net, box.to_star(), "approx")
    seconds = time.perf_counter() - started
    lb, ub = out.estimate_bounds()          # no constraints, so the estimate is the exact bound
    points = np.random.default_rng(1).uniform(*box.bounds(), size=(500, len(center)))
    ends = net(torch.tensor(points)).detach().numpy()
    outside = int(np.sum(np.any((ends < lb - 1e-8) | (ends > ub + 1e-8), axis=1)))
    kind = "exact" if block.is_linear else "approx"
    return (f"| {name} | {radius} | {kind} | {seconds:.2f} | {np.mean(ub - lb):.4g} | "
            f"{np.mean(np.ptp(ends, axis=0)):.4g} | {outside} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=4, help="processes to use")
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        rows = [pool.submit(row, *arguments) for arguments in ROWS]
        print("| Block | Radius | Rule | Time (s) | Mean width | Simulated | Outside |")
        print("|---|---|---|---|---|---|---|")
        for line in rows:
            print(line.result(), flush=True)


if __name__ == "__main__":
    main()
