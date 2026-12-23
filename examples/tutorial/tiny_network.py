"""The tiny network of the tutorial: two inputs, three hidden ReLU neurons, two outputs, fixed weights.

On the input box [-1, 1] x [-1, 1] all three hidden neurons change sign, so the exact reachable set has six pieces.

Run as a script, it writes the network as an ONNX file, the one that step 1 loads:

    python examples/tutorial/tiny_network.py
"""

import os

import torch
import torch.nn as nn

ONNX_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tiny_network", "tiny_network.onnx")


def tiny_network():
    """Return the network in evaluation mode."""
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]))
        model[0].bias.zero_()
        model[2].weight.copy_(torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))
        model[2].bias.zero_()
    return model.eval()


def export_onnx(path=ONNX_FILE):
    """Write the network as an ONNX file that takes one input of two numbers."""
    one_input = torch.zeros(1, 2)
    torch.onnx.export(tiny_network(), one_input, path, input_names=["input"], output_names=["output"])
    return path


if __name__ == "__main__":
    print("wrote", export_onnx())
