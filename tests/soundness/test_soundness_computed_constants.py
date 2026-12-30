"""Constants that a PyTorch model computes from its weights: scaled, masked, turned or normalized.

The walk computes such a constant itself. It must get the number that the network gets, in the number type of the
network, and must not change a weight.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v

N = 4

CONSTANTS = {
    "times a number": lambda net, x: x @ (net.matrix * 0.1),
    "a number times": lambda net, x: x @ (0.1 * net.matrix),
    "divided by a number": lambda net, x: x @ (net.matrix / 3.7),
    "minus a number": lambda net, x: x + (net.row - 0.1),
    "a number of the weights": lambda net, x: x @ (net.matrix / net.matrix.abs().max().item()),
    "a number by keyword": lambda net, x: x + torch.add(net.row, net.row, alpha=0.1),
    "t()": lambda net, x: F.relu(x @ net.matrix.t()),
    "T": lambda net, x: F.relu(x @ net.matrix.T),
    "transpose": lambda net, x: F.relu(x @ net.matrix.transpose(0, 1)),
    "permute": lambda net, x: F.relu(x @ net.matrix.permute((1, 0))),
    "view": lambda net, x: F.relu(net.layer(x)) + net.row.view(1, -1),
    "view of a shape": lambda net, x: F.relu(net.layer(x)) + net.row.view(1, net.matrix.size(0)),
    "sum by keyword": lambda net, x: F.relu(net.layer(x)) * net.matrix.sum(dim=0, keepdim=True),
    "exp": lambda net, x: F.relu(net.layer(x)) * net.row.exp(),
    "normalized columns": lambda net, x: F.relu(x @ (net.matrix / net.matrix.norm(dim=0))),
}


class _Net(nn.Module):
    def __init__(self, call):
        super().__init__()
        self.call, self.layer = call, nn.Linear(N, N)
        self.matrix, self.row = nn.Parameter(torch.randn(N, N)), nn.Parameter(torch.randn(N))

    def forward(self, x):
        return self.call(self, x)


def _net(call, dtype=torch.float64):
    torch.manual_seed(0)
    return _Net(call).to(dtype).eval()


@pytest.mark.parametrize("name", CONSTANTS)
def test_the_set_of_a_point_holds_the_output(name):
    """At a point the set has no width that could hide a constant in another number type."""
    net = _net(CONSTANTS[name])
    for x in np.random.default_rng(0).uniform(-1, 1, (5, N)):
        (star,) = n2v.reach(net, n2v.Star.from_bounds(x, x), "approx")
        with torch.no_grad():
            y = net(torch.tensor(x)[None]).numpy().ravel()
        lower, upper = (np.ravel(b) for b in star.bounds())
        assert np.allclose(lower, y, rtol=0, atol=1e-13) and np.allclose(upper, y, rtol=0, atol=1e-13)


@pytest.mark.parametrize("method", ["approx", "exact"])
def test_no_proof_at_an_unsafe_point(method):
    """0.1 in 32 bits is larger than 0.1, so a constant in 32 bits proved that an output of 0.1 is above 0.1."""
    net = _net(CONSTANTS["times a number"])
    with torch.no_grad():
        net.matrix.copy_(torch.eye(N))
    unsafe = n2v.HalfSpace(np.eye(N)[:1], np.array([0.1]))
    assert net(torch.ones(1, N, dtype=torch.float64))[0, 0] <= 0.1
    assert n2v.verify(net, n2v.Spec.from_box(np.ones(N), np.ones(N), unsafe), methods=method).verdict != "UNSAT"


def test_a_network_in_32_bits_keeps_its_numbers():
    """torch rounds the number to the type of the weights."""
    net = _net(CONSTANTS["times a number"], torch.float32)
    (star,) = n2v.reach(net, n2v.Star.from_bounds(np.eye(N)[0], np.eye(N)[0]), "approx")
    expected = (net.matrix * 0.1)[0].detach().double().numpy()
    assert np.allclose(np.ravel(star.bounds()[0]), expected, rtol=0, atol=1e-15)


WRITES = {
    "a method": lambda c: c.mul_(2.0),
    "a function": lambda c: torch.exp_(c),
    "out": lambda c: torch.add(c, c, out=c),
    "an entry": lambda c: c[0].mul_(3.0),
    "a part": lambda c: c.unbind(0)[1].mul_(4.0),
    "a turned view": lambda c: c.t().mul_(2.0),
    "data": lambda c: c.data.mul_(2.0),              # torch does not count this write as one into c
    "a turned view of data": lambda c: c.data.t().mul_(2.0),
    "inplace": lambda c: F.relu(c, True),
}


@pytest.mark.parametrize("name", WRITES)
@pytest.mark.parametrize("shape", [None, (N,)])
def test_a_constant_that_is_written_in_place_is_refused(name, shape):
    """One value per node is followed, so the walk would read the constant from before the write."""
    def after_it(net, x):
        constant = net.matrix.clone()
        WRITES[name](constant)
        return x @ constant

    def the_result(net, x):
        return x @ WRITES[name](net.matrix.clone())

    for call in (after_it, the_result):
        net = _net(call)
        before = net.matrix.detach().clone()
        with pytest.raises(NotImplementedError, match="in place"):
            n2v.reach(net, n2v.Star.from_bounds(-np.ones(N), np.ones(N)), "approx", input_shape=shape)
        assert torch.equal(before, net.matrix)


HIDDEN = {
    "a name for the operand": lambda net, c: torch.clamp_(input=c.data, max=0.1),
    "a list": lambda net, c: torch._foreach_mul_([c], 2.0),
    "a list of data": lambda net, c: torch._foreach_mul_([c.data], 2.0),
    "out by a view": lambda net, c: torch.neg(c, out=c.data.view(N, N)),
    "the weight itself": lambda net, c: torch._foreach_mul_([net.matrix.data], 2.0),
}


@pytest.mark.parametrize("name", HIDDEN)
def test_a_write_is_seen_in_the_memory(name):
    """No name of a call and none of its arguments shows these writes, so the run looks at the memory itself."""
    def after_it(net, x):
        constant = net.matrix.clone()
        HIDDEN[name](net, constant)
        return x @ constant + x @ net.matrix

    net = _net(after_it)
    before = net.matrix.detach().clone()
    with pytest.raises(NotImplementedError, match="in place"):
        n2v.reach(net, n2v.Star.from_bounds(-np.ones(N), np.ones(N)), "approx")
    assert torch.equal(before, net.matrix)


@pytest.mark.parametrize("write", [
    lambda net: net.weight.data.mul_(2.0),
    lambda net: torch._foreach_mul_([net.weight.data], 2.0),
], ids=["data", "a list of data"])
def test_a_forward_that_writes_its_weight_leaves_the_network_as_it_was(write):
    """A write through .data does not count as a change of the tensor, so its values are compared."""
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.arange(1.0, N * N + 1, dtype=torch.float64).reshape(N, N))

        def forward(self, x):
            write(self)
            return x @ self.weight

    net = Net().eval()
    before = net.weight.detach().clone()
    for call in (lambda: n2v.reach(net, n2v.Star.from_bounds(-np.ones(N), np.ones(N)), "approx"),
                 lambda: n2v.reach(net, n2v.Star.from_bounds(-np.ones(N), np.ones(N)), "approx", input_shape=(N,))):
        with pytest.raises(NotImplementedError, match="in place|from call to call"):
            call()
        assert torch.equal(before, net.weight)


def test_a_constant_may_be_added_in_place():
    """Only the memory that is written counts, and here that is the value of the layer."""
    net = _net(lambda net, x: net.layer(x).add_(net.row * 0.1))
    x = np.linspace(-1, 1, N)
    (star,) = n2v.reach(net, n2v.Star.from_bounds(x, x), "approx")
    with torch.no_grad():
        assert np.allclose(np.ravel(star.bounds()[0]), net(torch.tensor(x)[None]).numpy().ravel(), rtol=0, atol=1e-13)
