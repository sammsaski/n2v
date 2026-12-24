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
    "kan-pwl+base": lambda: random_kan([2, 3, 4, 2], seed=3, spline_order=1),
    "relu-kan": lambda: nn.Sequential(
        nn.Linear(2, 5), nn.ReLU(), KANLinear(5, 4, spline_order=1, use_base=False),
        nn.LeakyReLU(0.2), nn.Linear(4, 2)).double(),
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
@pytest.mark.parametrize("width", [1.0, 0.1])
def test_directional_derivatives(name, width):
    """Bounds of J v contain samples and are no looser than J times v."""
    net = NETS[name]().eval()
    lo, hi = boxes(50, width)
    v = np.random.default_rng(2).normal(size=(50, 2, 3))
    b = NetworkEnclosure(net).bounds(lo, hi, directions=v)
    assert b.dir_lo.shape == (50, 2, 3)
    pos, neg = np.maximum(v, 0), np.minimum(v, 0)
    assert np.all(b.dir_lo >= b.jac_lo @ pos + b.jac_hi @ neg - 1e-9)
    assert np.all(b.dir_hi <= b.jac_hi @ pos + b.jac_lo @ neg + 1e-9)
    rng = np.random.default_rng(1)
    for _ in range(40):
        x = torch.as_tensor(rng.uniform(lo, hi), dtype=torch.float64).requires_grad_()
        y = net(x)
        J = np.stack([torch.autograd.grad(y[:, k].sum(), x, retain_graph=True)[0].numpy()
                      for k in range(2)], 1)
        assert np.all(J @ v >= b.dir_lo - 1e-9) and np.all(J @ v <= b.dir_hi + 1e-9)


@pytest.mark.parametrize("name", NETS)
def test_converges_as_boxes_shrink(name):
    """Refinement must pay off, or branch and bound would never terminate."""
    net = NETS[name]().eval()
    c = np.random.default_rng(3).uniform(-1, 1, size=(20, 2))
    enc = NetworkEnclosure(net)
    wide = enc.bounds(c - 1e-1, c + 1e-1)
    fine = enc.bounds(c - 1e-3, c + 1e-3)
    assert np.all(fine.value_hi - fine.value_lo
                  <= 0.1 * (wide.value_hi - wide.value_lo) + 1e-9)


@pytest.mark.parametrize("kind", ["relu", "kan"])
def test_a_shared_kink_is_one_choice(kind):
    """x -> max(x, 0) reused by later units with opposite signs cancels to a
    constant derivative.  Bounding every reuse on its own gives [0, 2] - [0, 2]."""
    if kind == "relu":
        net = nn.Sequential(nn.Linear(1, 1, bias=False), nn.ReLU(), nn.Linear(1, 2),
                            nn.ReLU(), nn.Linear(2, 1)).double()
        with torch.no_grad():
            net[0].weight.fill_(1.0)
            net[2].weight.copy_(torch.tensor([[2.0], [2.0]]))
            net[2].bias.fill_(1.0)
            net[4].weight.copy_(torch.tensor([[1.0, -1.0]]))
    else:
        first = KANLinear(1, 2, grid_size=2, spline_order=1, use_base=False).double()
        with torch.no_grad():                    # knots -1, 0, 1: kinks at 0
            first.spline_weight.copy_(torch.tensor([[[0.0, 0.0, 2.0]]] * 2))
        net = nn.Sequential(first, nn.Linear(2, 1)).double()
        with torch.no_grad():
            net[1].weight.copy_(torch.tensor([[1.0, -1.0]]))
    b = NetworkEnclosure(net).bounds([[-0.1]], [[0.1]], directions=np.ones((1, 1, 1)))
    np.testing.assert_allclose([b.dir_lo[0, 0, 0], b.dir_hi[0, 0, 0]], 0.0, atol=1e-9)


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


@pytest.mark.parametrize("method", ["interval", "centred", "linear"])
def test_closed_knot(method):
    """The value at the right knot is 1 even if the slope rounds to 2**60."""
    layer = KANLinear(1, 1, 1, 1, False, (-1, 0)).double()
    layer.spline_weight.data[:] = torch.tensor([-2.**60, 1.])
    post = nn.Linear(1, 1, bias=False).double()
    post.weight.data.fill_(1)
    net = NetworkEnclosure(nn.Sequential(layer, post))
    lo, hi = [[-2.**-30]], [[0.]]
    if method == "linear":
        # The lower line for -h must stay below -1 at x = 0.
        p, q = net.linear_bounds(lo, hi, [[0.]], [[-1., 0.]])
        assert p.item() * 2.**-31 + q.item() <= -1.
    else:
        assert net.bounds(lo, hi, centred=method == "centred").value_hi.item() >= 1.


@pytest.mark.parametrize("sign", [-1., 1.])
def test_directional_cancellation(sign):
    linear = nn.Linear(3, 1, bias=False).double()
    linear.weight.data[:] = torch.tensor([2.**60, sign, -2.**60])
    b = NetworkEnclosure(linear).bounds([[0]*3], [[1]*3], directions=np.ones((1, 3, 1)))
    assert b.dir_lo.item() <= sign <= b.dir_hi.item()
