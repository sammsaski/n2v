"""The graph that the walk follows has to compute what the network computes.

Each network here gave a set of another function without an error (issue #117):
a write through memory that two tensors share, an optional argument that torch.fx
traces as an input, a hook on the whole network, and a batch norm that has a bias
and no weight.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v
from n2v.errors import UnsupportedError

LO, HI = np.array([-2.0, 1.0]), np.array([-1.0, 3.0])


def _assert_holds_outputs(net, method):
    """The set holds the outputs at the corners and at the centre of the box."""
    lower, upper = n2v.reach(net, n2v.Star.from_bounds(LO, HI), method).bounds()
    for x in ((LO[0], LO[1]), (LO[0], HI[1]), (HI[0], LO[1]), (HI[0], HI[1]), (LO + HI) / 2):
        with torch.no_grad():
            y = net(torch.tensor(np.array(x))[None]).numpy().ravel()
        assert np.all(lower <= y) and np.all(y <= upper), f"{y} at {x} is outside [{lower}, {upper}]"


class _Writes(nn.Module):
    """Writes into a tensor that shares its memory with z, then reads z."""

    def __init__(self, how, read_again=True):
        super().__init__()
        self.how, self.read_again = how, read_again
        self.flat, self.act = nn.Flatten(), nn.ReLU(inplace=True)

    def forward(self, x):
        z = x.clone()
        if self.how == "view":
            y = self.act(z.view(1, -1))
        elif self.how == "module":
            y = self.act(self.flat(z))
        elif self.how == "two views":
            y = self.act(z.view(1, 2, 1).view(1, 2))
        elif self.how == "keyword":
            y = F.relu(input=z, inplace=True)
        else:
            y = torch.sigmoid(x, out=z)
        return z if self.read_again else y


@pytest.mark.parametrize("method", ["approx", "exact"])
@pytest.mark.parametrize("how", ["view", "module", "two views", "keyword", "out"])
def test_a_tensor_that_is_overwritten_through_shared_memory_is_refused(how, method):
    if how == "out" and method == "exact":
        pytest.skip("sigmoid has no exact rule")
    with pytest.raises(NotImplementedError, match="in place"):
        n2v.reach(_Writes(how).double().eval(), n2v.Star.from_bounds(LO, HI), method)


@pytest.mark.parametrize("how", ["view", "module"])
def test_a_write_that_nobody_reads_later_still_has_a_set(how):
    _assert_holds_outputs(_Writes(how, read_again=False).double().eval(), "exact")


class _NeverUsed(nn.Module):
    def forward(self, x, mask=None):
        return F.relu(x)


@pytest.mark.parametrize("method", ["approx", "exact"])
def test_an_unused_optional_argument_changes_nothing(method):
    _assert_holds_outputs(_NeverUsed().eval(), method)


class _Branch(nn.Module):
    """Without a mask the first layer runs, with one the second."""

    def __init__(self):
        super().__init__()
        self.plain, self.masked = nn.Linear(2, 2), nn.Linear(2, 2)
        with torch.no_grad():
            self.plain.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, -1.0]]))
            self.plain.bias.copy_(torch.tensor([5.0, 7.0]))

    def forward(self, x, mask=None):
        return self.plain(x) if mask is None else self.masked(x)


class _KeywordBranch(_Branch):
    def forward(self, x, *, mask=None):
        return self.plain(x) if mask is None else self.masked(x)


# torch 2.8 reads this attribute itself when it traces keyword-only arguments
@pytest.mark.filterwarnings("ignore:co_lnotab is deprecated:DeprecationWarning")
@pytest.mark.parametrize("method", ["approx", "exact"])
@pytest.mark.parametrize("net", [_Branch, _KeywordBranch])
def test_an_optional_argument_has_its_default(net, method):
    _assert_holds_outputs(net().double().eval(), method)


def _with_hook():
    net = nn.Sequential(nn.Identity())
    net.register_forward_hook(lambda module, inputs, output: output + 5)
    return net


def _with_pre_hook():
    net = nn.Sequential(nn.Identity())
    net.register_forward_pre_hook(lambda module, inputs: (inputs[0] + 5,))
    return net


def _with_own_forward():
    net = nn.Sequential(nn.Identity())
    net.forward = lambda x: x + 5
    return net


class _OwnCall(nn.Sequential):
    def __call__(self, x):
        return super().__call__(x) + 5


def _traced_with_hook():
    net = torch.fx.symbolic_trace(nn.Sequential(nn.Identity()))
    net.register_forward_hook(lambda module, inputs, output: output + 5)
    return net


@pytest.mark.parametrize("make", [_with_hook, _with_pre_hook, _with_own_forward, lambda: _OwnCall(nn.Identity()),
                                  _traced_with_hook],
                         ids=["hook", "pre-hook", "own forward", "own call", "hook on a graph"])
def test_a_network_that_changes_its_own_call_is_refused(make):
    net = make().eval()
    assert net(torch.zeros(1, 2)).tolist() == [[5.0, 5.0]]
    with pytest.raises(UnsupportedError):
        n2v.reach(net, n2v.Star.from_bounds(LO, HI), "approx")
    with pytest.raises(UnsupportedError):
        n2v.NeuralNetwork(net).graph


@pytest.mark.parametrize("method", ["approx", "exact"])
def test_a_batch_norm_with_a_bias_and_no_weight(method):
    net = nn.Sequential(nn.BatchNorm1d(2))
    net[0].weight = None
    with torch.no_grad():
        net[0].bias.copy_(torch.tensor([2.0, -3.0]))
    _assert_holds_outputs(net.double().eval(), method)
