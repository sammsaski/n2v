"""Certified value and Jacobian bounds of a network over batches of boxes."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.cbf import NetworkEnclosure
from n2v.nn import KANLinear
from tests.fixtures.kan.helpers import random_kan


def mlp(act, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2, 6), act, nn.Linear(6, 5), act,
                         nn.Linear(5, 2)).double()


NETS = {
    "relu": lambda: mlp(nn.ReLU()),
    "leaky": lambda: mlp(nn.LeakyReLU(0.1)),
    "tanh": lambda: mlp(nn.Tanh()),
    "sigmoid": lambda: mlp(nn.Sigmoid()),
    "silu": lambda: mlp(nn.SiLU()),
    "kan-cubic": lambda: random_kan([2, 4, 2], seed=1),
    "kan-pwl": lambda: random_kan([2, 4, 2], seed=2, spline_order=1, use_base=False),
    "mixed": lambda: nn.Sequential(nn.Linear(2, 3), nn.Tanh(), KANLinear(3, 2)).double(),
}


def boxes(n, width, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.uniform(-2, 2, size=(n, 2))
    r = width * rng.uniform(0, 1, size=(n, 2))
    return c - r, c + r


@pytest.mark.parametrize("name", NETS)
@pytest.mark.parametrize("width", [1.0, 0.05])
def test_encloses_samples_and_autograd(name, width):
    net = NETS[name]().eval()
    lo, hi = boxes(50, width)
    b = NetworkEnclosure(net).bounds(lo, hi)
    rng = np.random.default_rng(1)
    for _ in range(40):
        x = torch.as_tensor(rng.uniform(lo, hi), dtype=torch.float64).requires_grad_()
        y = net(x)
        yn = y.detach().numpy()
        assert np.all(yn >= b.value_lo - 1e-9) and np.all(yn <= b.value_hi + 1e-9)
        for k in range(2):
            g, = torch.autograd.grad(y[:, k].sum(), x, retain_graph=True)
            assert np.all(g.numpy() >= b.jac_lo[:, k] - 1e-9)
            assert np.all(g.numpy() <= b.jac_hi[:, k] + 1e-9)


@pytest.mark.parametrize("name", NETS)
def test_converges_as_boxes_shrink(name):
    """Refinement must pay off, or branch and bound would never terminate."""
    net = NETS[name]().eval()
    c = np.random.default_rng(3).uniform(-1, 1, size=(20, 2))
    enc = NetworkEnclosure(net)
    wide = enc.bounds(c - 1e-1, c + 1e-1)
    fine = enc.bounds(c - 1e-3, c + 1e-3)
    assert np.all(fine.value_hi - fine.value_lo
                  <= 0.05 * (wide.value_hi - wide.value_lo) + 1e-9)


def test_values_beat_plain_interval_propagation():
    """The mean-value form makes small-box value bounds second-order tight."""
    net = NETS["tanh"]()
    lo, hi = boxes(50, 0.02)
    b = NetworkEnclosure(net).bounds(lo, hi)
    plain = NetworkEnclosure(net).bounds(lo, hi, centred=False)
    assert np.sum(b.value_hi - b.value_lo) < np.sum(plain.value_hi - plain.value_lo)


def test_unsupported_layer_raises():
    with pytest.raises(NotImplementedError, match="Softmax"):
        NetworkEnclosure(nn.Sequential(nn.Linear(2, 2), nn.Softmax(dim=1)))
