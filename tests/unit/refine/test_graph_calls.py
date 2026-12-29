"""The graph engine reads networks as they are written in PyTorch: methods and functions of tensors, and layers that
are a sum of ReLUs.

A layer that is read wrongly gives wrong proofs, so every network here is compared with its values, also at the
places where two pieces meet, and is then decided on both sides of its least value.
"""

import itertools

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v
from n2v.nn.reach import trace_model
from n2v.refine.graph import lower_graph

N = 4


class _Call(nn.Module):
    """call(self, x), with a layer and a constant matrix to use."""

    def __init__(self, call):
        super().__init__()
        self.call, self.layer = call, nn.Linear(N, N)
        self.matrix = nn.Parameter(torch.randn(N, N))
        self.register_buffer("waves", torch.arange(75.0).sin().reshape(25, 3).repeat(1, 2)[:, :N])

    def forward(self, x):
        return self.call(self, x)


def _image(net, x):
    return net.layer(x).view(1, 1, 2, 2)


def _larger(net, x):
    """Three channels of 5 x 5 entries, all different."""
    values = F.linear(net.layer(x), net.waves).view(1, 1, 5, 5)
    return torch.cat([values, values.transpose(2, 3) + 0.3, 0.5 - values], 1)


MOVES = {
    "view": lambda net, x: net.layer(x).view(1, 2, 2).view(x.size(0), -1) * x,
    "reshape": lambda net, x: torch.reshape(net.layer(x), (x.shape[0], 2, 2)).reshape(1, N),
    "transpose": lambda net, x: net.layer(x).view(1, 2, 2).transpose(1, 2).flatten(1),
    "swapaxes and movedim": lambda net, x: torch.movedim(net.layer(x).view(2, 1, 2).swapaxes(0, 2), 0, 1).reshape(1, N),
    "permute": lambda net, x: net.layer(x).view(1, 2, 2).permute(0, 2, 1).contiguous().view(1, -1),
    "slices": lambda net, x: net.layer(x)[:, 1:3] - x[..., ::2],
    "an entry": lambda net, x: net.layer(x)[0, 3].view(1, 1),
    "positions": lambda net, x: net.layer(x)[:, torch.tensor([3, 0, 0])],
    "a new axis": lambda net, x: net.layer(x)[:, None, :].squeeze(1),
    "chunk": lambda net, x: torch.cat(net.layer(x).chunk(2, 1)[::-1], 1),
    "split": lambda net, x: net.layer(x).split([1, 3], 1)[1],
    "unbind": lambda net, x: net.layer(x).view(2, 2).unbind(0)[1].view(1, 2),
    "stack": lambda net, x: torch.stack([net.layer(x), x, 2 * x], -1).flatten(1),
    "stack in front": lambda net, x: torch.stack([net.layer(x), x]).reshape(1, 8),
    "expand": lambda net, x: net.layer(x)[:, :1].expand(1, 3),
    "repeat": lambda net, x: net.layer(x).repeat(1, 2),
    "flip": lambda net, x: torch.flip(net.layer(x), [1]),
    "a stored layer": lambda net, x: F.linear(x, net.matrix, net.waves[0]) - F.linear(x, net.matrix),
    "a turned constant": lambda net, x: x @ net.matrix.t(),
    "upsample": lambda net, x: F.interpolate(_image(net, x), scale_factor=2).flatten(1),
}

BENDS = {
    "leaky_relu": lambda net, x: F.leaky_relu(net.layer(x), 0.1),
    "leaky_relu with a steep slope": lambda net, x: F.leaky_relu(net.layer(x), 1.7),
    "clamp": lambda net, x: torch.clamp(net.layer(x), -0.3, 0.2),
    "clamp from below": lambda net, x: net.layer(x).clamp(min=0.1),
    "clamp from above": lambda net, x: net.layer(x).clamp(max=-0.1),
    "hardtanh": lambda net, x: F.hardtanh(2 * net.layer(x)),
    "relu6": lambda net, x: F.relu6(9 * net.layer(x)),
    "abs": lambda net, x: net.layer(x).abs() - torch.abs(x),
    "maximum": lambda net, x: torch.maximum(net.layer(x), x),
    "minimum": lambda net, x: torch.minimum(net.layer(x), x),
    "max of two": lambda net, x: torch.max(net.layer(x), x) + torch.min(x, net.layer(x)),
    "amax and amin": lambda net, x: net.layer(x).amax(1, keepdim=True) - 2 * torch.amin(x, (1,), True),
    "mean": lambda net, x: net.layer(x).view(1, 2, 2).mean(2) + x.mean(1, keepdim=True),
    "mean over the first axis": lambda net, x: net.layer(x).view(1, 2, 2).mean(1),
    "ends over two axes": lambda net, x: _larger(net, x).amax((1, 3)).flatten(1) - _larger(net, x).amin((0, 2)).sum(),
    "the largest of all": lambda net, x: torch.amax(net.layer(x)).view(1, 1) + x[:, :1],
    "max pool": lambda net, x: F.max_pool2d(_image(net, x), 2).flatten(1),
    "max pool of an image": lambda net, x: F.max_pool2d(_larger(net, x), (3, 2), 2).flatten(1),
    "max pool with a border": lambda net, x: F.max_pool2d(_larger(net, x), 3, 2, 1).flatten(1),
    "average pool": lambda net, x: F.avg_pool2d(_larger(net, x), (2, 3), 1).flatten(1),
    "one average": lambda net, x: F.adaptive_avg_pool2d(_larger(net, x), 1).flatten(1),
}

NETS = {**MOVES, **BENDS}


def _net(name, seed=0):
    torch.manual_seed(seed)
    return _Call(NETS[name]).double().eval()


def _lowered(net):
    reasons = []
    graph = lower_graph(trace_model(net), (1, N), reasons)
    assert graph is not None, reasons
    return graph


def _points(net):
    """Random points, the corners of a box, and points at which entries of the layer are 0 or equal."""
    rng = np.random.default_rng(0)
    x = torch.tensor(np.vstack([rng.normal(size=(200, N)), list(itertools.product([-1.0, 0.0, 1.0], repeat=N))]))
    back = torch.linalg.pinv(net.layer.weight.detach())
    return torch.cat([x, (torch.sign(x[:81]) - net.layer.bias.detach()) @ back.T])


@pytest.mark.parametrize("name", NETS)
def test_the_operations_are_the_network(name):
    for seed in range(3):
        net = _net(name, seed)
        graph, x = _lowered(net), _points(net)
        with torch.no_grad():
            theirs = torch.cat([net(row[None]).reshape(1, -1) for row in x])
        assert torch.allclose(graph(x), theirs, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", MOVES)
def test_a_move_calculates_nothing(name):
    """Only the layers of the network calculate, so a chain without a nonlinear layer has one operation."""
    kinds = {op.kind for op in _lowered(_net(name)).ops}
    assert kinds <= {"input", "affine", *(["product"] if name == "view" else [])}


@pytest.mark.parametrize("name", BENDS)
def test_splits_decide_both_sides_of_the_least_value(name):
    net = _net(name, 1)
    axis = np.linspace(-1, 1, 21)
    grid = torch.tensor(np.array(list(itertools.product(axis, repeat=N)))[::3])
    y = _lowered(net)(grid).numpy()[:, 0]
    least, room = y.min(), 0.1 * (y.max() - y.min())
    assert room > 0
    for limit, verdict in ((least - room, "UNSAT"), (least + 0.01 * room, "SAT")):
        row = np.zeros((1, _lowered(net).outputs))
        row[0, 0] = 1.0
        spec = n2v.Spec.from_box(-np.ones(N), np.ones(N), n2v.HalfSpace(row, np.array([limit])))
        assert n2v.verify(net, spec, methods="split", timeout=60).verdict == verdict


def test_a_slope_and_an_end_are_the_numbers_of_the_run():
    """torch rounds 0.1 and 0.7 to the number type of the network, and so does the reader."""
    net = nn.Sequential(nn.Linear(1, 1, bias=False), nn.LeakyReLU(0.1), nn.Hardtanh(-5.0, 0.7)).eval()
    nn.init.ones_(net[0].weight)
    x = torch.tensor([[-1.0], [2.0]], dtype=torch.float64)
    single = torch.tensor([[-0.1], [0.7]], dtype=torch.float32).double()
    for number_type, expected in ((torch.float32, single), (torch.float64, torch.tensor([[-0.1], [0.7]], dtype=torch.float64))):
        values = lower_graph(trace_model(net.to(number_type)), (1, 1))(x)
        assert torch.allclose(values, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name, call", {
    "no order of the ends": lambda net, x: torch.clamp(net.layer(x), 0.5, -0.5),
    "a sorted tensor": lambda net, x: torch.sort(net.layer(x), 1)[0],
    "positions from the input": lambda net, x: net.layer(x)[:, torch.argsort(x[0])],
    "windows over the edge": lambda net, x: F.max_pool2d(_larger(net, x), 2, 2, ceil_mode=True).flatten(1),
    "an average with a border": lambda net, x: F.avg_pool2d(_larger(net, x), 3, 1, 1).flatten(1),
    "several averages": lambda net, x: F.adaptive_avg_pool2d(_larger(net, x), 2).flatten(1),
    "an average of each column": lambda net, x: F.adaptive_avg_pool2d(_image(net, x), (1, 2)).flatten(1),
    "a wider step": lambda net, x: F.max_pool2d(_larger(net, x), 2, 1, dilation=2).flatten(1),
    "a wider step in as many windows": lambda net, x: F.max_pool2d(_larger(net, x), 2, 4, dilation=2).flatten(1),
    "bilinear": lambda net, x: F.interpolate(_image(net, x), scale_factor=2, mode="bilinear").flatten(1),
}.items())
def test_other_calls_are_refused(name, call):
    torch.manual_seed(0)
    reasons = []
    assert lower_graph(trace_model(_Call(call).double().eval()), (1, N), reasons) is None and len(reasons) == 1
    assert ("the windows of MaxPool2d" in reasons[0]) == ("windows" in name or "step" in name)


def test_an_unknown_layer_is_refused_before_any_work(monkeypatch):
    """A large layer in front of it takes seconds to read, and all of that would be lost."""
    import n2v.refine.graph as module
    net = nn.Sequential(nn.Linear(N, N), nn.ReLU(), nn.GELU()).eval()
    monkeypatch.setattr(module, "_Reader", lambda *args: pytest.fail("the reader has started"))
    reasons = []
    assert lower_graph(trace_model(net), (1, N), reasons) is None and reasons == ["the module GELU"]


def test_an_unknown_layer_that_the_input_does_not_reach_does_not_matter():
    class Aside(nn.Module):
        def __init__(self):
            super().__init__()
            self.first, self.bend, self.start = nn.Linear(N, N), nn.GELU(), nn.Parameter(torch.ones(1, N))

        def forward(self, x):
            self.bend(self.start)
            return self.first(x)

    net = Aside().double().eval()
    traced = trace_model(net)
    assert any(node.target == "bend" for node in traced.graph.nodes)
    x = torch.randn(5, N, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(lower_graph(traced, (1, N))(x), net(x), rtol=1e-12, atol=1e-12)


def test_a_bend_counts_the_rounding_of_its_second_slope():
    """1 - 0.1 is no number of 64 bits, so its entry has one rounding more than an entry of the network."""
    from n2v.refine.graph import _constant, _Reader
    net = trace_model(nn.Sequential(nn.Linear(N, N)).double())
    x = next(iter(net.graph.nodes))
    reader = _Reader(net, {x: torch.zeros(1, N)}, x)
    entry = reader.of[x]
    as_given = reader.sum(reader.product(entry, _constant(0.1)), reader.product(reader.positive(entry), _constant(0.9)), 1.0)
    assert reader.bent(entry, 0.1).k == as_given.k + 1


def test_a_call_that_calculates_is_no_move(monkeypatch):
    """A move is known by its values, not only by its name."""
    import n2v.refine.graph as module
    for call in (torch.abs, torch.relu, lambda x: torch.sort(x, 1)[0], lambda x: (x + x.flip(1)) / 2):
        def turned(x, call=call):
            return call(x)
        monkeypatch.setattr(module, "_MOVING_CALLS", module._MOVING_CALLS | {turned})
        net = _Call(lambda net, x: net.layer(x)).double().eval()
        traced = trace_model(net)
        last = next(node for node in reversed(traced.graph.nodes) if node.op != "output")
        with traced.graph.inserting_after(last):
            new = traced.graph.call_function(turned, (last,))
        last.replace_all_uses_with(new, delete_user_cb=lambda user, new=new: user is not new)
        traced.recompile()
        assert lower_graph(traced, (1, N)) is None
