"""A first run of n2v, on a network small enough to check by hand.

The script follows the path of a verification with n2v:
1. load the neural network,
2. read the specification, an input set and a property, from a VNN-LIB file,
3. compute the reachable set of the input set,
4. verify the property.

Run it from the root of the repository:

    python examples/quickstart.py

The tutorial (docs/getting-started/tutorial) continues from here with the same network.
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn

import n2v

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tutorial", "data", "tiny_network")
PROPERTY_1 = os.path.join(DATA, "property_1.vnnlib")
PROPERTY_2 = os.path.join(DATA, "property_2.vnnlib")


# [network]
def tiny_network():
    """2 inputs, 3 hidden ReLU neurons, 2 outputs, fixed weights and no biases."""
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]))
        model[0].bias.zero_()
        model[2].weight.copy_(torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))
        model[2].bias.zero_()
    return model.eval()
# [network-end]


def heading(text):
    """Print the title of a part of the output."""
    print(f"\n== {text} ==")


def main():
    parser = argparse.ArgumentParser(description="A first run of n2v on a tiny network.")
    parser.add_argument("--save-dir", default=None,
                        help="accepted so that docs/regenerate.py can run every script alike; this script draws nothing")
    parser.parse_args()

    heading("The neural network")
    # [load]
    model = tiny_network()
    net = n2v.NeuralNetwork(model)
    print(net)
    # [load-end]

    heading("The specification")
    # [specification]
    spec = n2v.Spec.from_vnnlib(n2v.load_vnnlib(PROPERTY_1))
    region = spec.regions[0]
    print("lower bounds of the inputs:", region.lb)
    print("upper bounds of the inputs:", region.ub)

    input_set = n2v.Star.from_bounds(region.lb, region.ub)
    # [specification-end]

    heading("The reachable set")
    # [reach]
    result = n2v.reach(net, input_set, "exact")
    print(result.record)

    lower, upper = result.bounds()
    for dimension, (low, high) in enumerate(zip(lower, upper), start=1):
        print(f"output dimension {dimension} ranges over [{low:.4f}, {high:.4f}]")
    # [reach-end]

    heading("Property 1")
    # [verify]
    answer = n2v.verify(net, spec)
    print(answer)
    # [verify-end]

    heading("Property 2")
    # [violated]
    answer = n2v.verify(net, PROPERTY_2)
    print(answer)

    counterexample = answer.counterexample
    print("counterexample input:", np.round(counterexample.x, 4))
    print("its output:", np.round(counterexample.y, 4))
    # [violated-end]


if __name__ == "__main__":
    main()
