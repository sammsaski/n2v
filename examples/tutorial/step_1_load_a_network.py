"""Step 1 of the n2v tutorial: load a network.

Builds the tiny network of the tutorial in PyTorch, loads it into n2v and prints the table of its layers, with the
reference that n2v uses for each layer. Loads the same network from an ONNX file, asks n2v which rule each layer
has for a method and a set type, and draws the network with its layer references.

Run:
    python examples/tutorial/step_1_load_a_network.py [--save-dir DIR]

The figure goes to DIR, or to an outputs/ folder beside this script.
"""

import argparse
import os

import matplotlib.pyplot as plt
import torch

import n2v
from plotting import COLORS, TEXT, save
from tiny_network import ONNX_FILE, tiny_network


def heading(text):
    """Print the title of one part of the output."""
    print(f"\n== {text} ==")


def draw_network(model, save_dir):
    """The tiny network as columns of values, with the layer between two columns named by its n2v reference."""
    sizes = [model[0].in_features, model[0].out_features, model[0].out_features, model[2].out_features]
    names = ["input $x$", "$h = W_1 x$", "$\\max(0, h)$", "output $y$"]
    layers = ["Linear_1", "ReLU_2", "Linear_3"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.set_axis_off()
    nodes = [[(column, (size - 1) / 2 - row) for row in range(size)] for column, size in enumerate(sizes)]
    for column, layer in enumerate(layers):
        for start in nodes[column]:
            for end in nodes[column + 1]:
                if layer.startswith("ReLU") and start[1] != end[1]:
                    continue
                ax.plot([start[0], end[0]], [start[1], end[1]], color="#b5b5b5", linewidth=1, zorder=1)
        ax.text(column + 0.5, -1.75, layer, ha="center", va="center", fontsize=10, color=TEXT,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COLORS["input"]})
    for column, (points, name) in enumerate(zip(nodes, names)):
        xs, ys = zip(*points)
        ax.scatter(xs, ys, s=260, color="white", edgecolors=COLORS["input"], linewidths=1.4, zorder=2)
        ax.text(column, 1.65, name, ha="center", va="center", fontsize=10, color=TEXT)
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(-2.1, 1.95)
    return save(fig, save_dir, "step_1_tiny_network.svg")


def main():
    parser = argparse.ArgumentParser(description="Step 1 of the n2v tutorial: load a network.")
    parser.add_argument("--save-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                        help="folder for the figure (default: outputs/ beside this script)")
    args = parser.parse_args()

    heading("The PyTorch model")
    # [model]
    model = tiny_network()
    print(model)
    # [model-end]

    heading("Two outputs of the model")
    # [evaluate]
    inputs = torch.tensor([[1.0, -1.0], [-1.0, -1.0]])
    with torch.no_grad():
        print(model(inputs))
    # [evaluate-end]

    heading("The network in n2v, from the PyTorch model")
    # [load-pytorch]
    net = n2v.NeuralNetwork(model)
    print(net)
    # [load-pytorch-end]

    heading("The network in n2v, from the ONNX file")
    # [load-onnx]
    onnx_net = n2v.NeuralNetwork.from_onnx(ONNX_FILE)
    print(onnx_net)
    # [load-onnx-end]

    heading("The rules of the exact method on a star")
    # [support-exact]
    report = n2v.check_support(net, method="exact", set_type=n2v.Star)
    print(report)
    print("supported:", report.supported)
    # [support-exact-end]

    heading("The rules of the exact method on a zonotope")
    # [support-gap]
    report = n2v.check_support(net, method="exact", set_type=n2v.Zono)
    print(report)
    print("supported:", report.supported)
    # [support-gap-end]

    heading("The rules of the approximate method on a zonotope")
    # [support-approx]
    report = n2v.check_support(net, method="approx", set_type=n2v.Zono)
    print(report)
    print("supported:", report.supported)
    # [support-approx-end]

    print("\nfigure:", os.path.basename(draw_network(model, args.save_dir)))


if __name__ == "__main__":
    main()
