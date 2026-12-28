"""Verify a neural control barrier function for the inverted pendulum.

    python examples/NeuralCBF/verify_cbf.py

Part 1 verifies a trained KAN barrier certificate together with its KAN
controller, and refutes the piecewise-linear version of the same barrier.
Part 2 fits a small tanh network and verifies it as a control barrier function,
with a controller in the loop and for the best admissible input.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from n2v import Box
from n2v.cbf import ControlAffineSystem, verify_cbf
from n2v.utils import load_kan
from systems import architectures, controller, fit_barrier, pendulum, regions

MODELS = Path(__file__).parents[2] / "tests" / "fixtures" / "kan"


def in_physical_units(name):
    """The stored networks map normalised states to normalised outputs."""
    d, net = np.load(MODELS / f"{name}.npz"), load_kan(MODELS / f"{name}.npz")
    pre, post = nn.Linear(2, 2).double(), nn.Linear(1, 1).double()
    with torch.no_grad():
        pre.weight.copy_(torch.diag(torch.as_tensor(1.0 / d["x_halfspan"])))
        pre.bias.copy_(torch.as_tensor(-d["x_center"] / d["x_halfspan"]))
        post.weight.fill_(float(d["sd"][0]))
        post.bias.fill_(float(d["mu"][0]))
    return nn.Sequential(pre, *net, post)


def kan_certificates():
    """The barrier and controller KANs of an inverted pendulum, order 3 and order 1."""
    b = np.pi / 4
    plant = ControlAffineSystem(
        f=lambda x: [x[1], 9.8 * np.sin(x[0])],
        g=lambda x: [[0.0], [1.0]],
        lb=[-b, -b], ub=[b, b], u_lb=[-14.0], u_ub=[14.0])
    unsafe = [Box([0.7, -b], [b, b]), Box([-b, -b], [-0.7, b]),
              Box([-b, 0.7], [b, b]), Box([-b, -b], [b, -0.7])]
    for kind in ("cubic", "pwl"):
        result = verify_cbf(
            in_physical_units(f"cs1-barrier-{kind}"), plant,
            controller=in_physical_units(f"cs1-ctrl-{kind}"),
            initial=Box([-0.15, -0.15], [0.15, 0.15]), unsafe=unsafe,
            safe_when="nonpositive",             # B <= 0 is the safe side here
            alpha=None)                          # condition on the boundary only
        print(f"--- {kind} KAN barrier and controller\n{result}\n")


def tanh_barrier():
    """A tanh barrier, with a given controller and with the best admissible input."""
    plant, P, K = pendulum()
    h = fit_barrier(architectures(2)["tanh"], plant, P)
    initial, unsafe = regions(plant, P)
    for title, policy in [("u = -Kx in the loop", controller(K)),
                          ("best admissible input", None)]:
        result = verify_cbf(h, plant, initial=initial, unsafe=unsafe,
                            controller=policy, alpha=1.0)
        print(f"--- tanh barrier, {title}\n{result}\n")


if __name__ == "__main__":
    kan_certificates()
    tanh_barrier()
