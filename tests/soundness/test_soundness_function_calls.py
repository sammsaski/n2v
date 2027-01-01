"""
Function and method calls in the forward of a PyTorch model.

``x + self.fc(x)``, ``torch.cat((a, b), 1)`` and ``x.softmax(-1)`` are calls of
functions, and the rules belong to layers. ``n2v.nn.function_calls`` puts the
layer in the place of the call. Three things can go wrong there, and each one
would make the sets describe another network: a wrong operand order, an
argument that is dropped (``alpha=2``), and an in-place call that also changes a
value which is read later.
"""

import operator

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v
from n2v import Box, Star, Zono
from n2v.nn.reach import trace_model
from n2v.sets import ImageStar


class Net(nn.Module):
    """Two layers whose outputs ``join`` combines. ``w`` is a stored tensor."""

    def __init__(self, join, inputs=3, width=4):
        super().__init__()
        self.a, self.b, self.join = nn.Linear(inputs, width), nn.Linear(inputs, width), join
        self.register_buffer("w", torch.tensor([0.5, -1.0, 2.0, 0.25]))

    def forward(self, x):
        return self.join(self, self.a(x), self.b(x))


def _iadd(s, p, q):
    p += q
    return p


def _imul(s, p, q):
    p *= 0.3
    return p + q


ANSWERED = {
    "a + b": lambda s, p, q: p + q,
    "a - b": lambda s, p, q: p - q,
    "b - relu(a)": lambda s, p, q: q - F.relu(p),
    "a * b": lambda s, p, q: p * q,
    "torch.add": lambda s, p, q: torch.add(p, q),
    "torch.sub": lambda s, p, q: torch.sub(p, q, alpha=1),
    "a.mul(b)": lambda s, p, q: p.mul(q),
    "a + 1": lambda s, p, q: p + 1,
    "1 - a": lambda s, p, q: 1 - p,
    "0.1 * a": lambda s, p, q: 0.1 * p,
    "a / 3": lambda s, p, q: p / 3,
    "a - w": lambda s, p, q: p - s.w,
    "w * a": lambda s, p, q: s.w * p,
    "torch.rsub": lambda s, p, q: torch.rsub(p, 2.0),
    "a += b": _iadd,
    "a *= 0.3": _imul,
    "-a": lambda s, p, q: -p,
    "a ** 2": lambda s, p, q: p ** 2,
    "a.pow(2)": lambda s, p, q: p.pow(2),
    "torch.square": lambda s, p, q: torch.square(p),
    "torch.cat": lambda s, p, q: torch.cat((p, q), dim=1),
    "torch.cat, dim -1": lambda s, p, q: torch.cat([q, p, q], -1),
    "torch.concat": lambda s, p, q: torch.concat((p, q), 1),
    "a.relu()": lambda s, p, q: p.relu(),
    "F.sigmoid": lambda s, p, q: F.sigmoid(p),
    "a.sigmoid()": lambda s, p, q: p.sigmoid(),
    "F.tanh": lambda s, p, q: F.tanh(p),
    "F.softmax": lambda s, p, q: F.softmax(p, dim=1),
    "torch.softmax": lambda s, p, q: torch.softmax(p, -1),
    "a.softmax(-1)": lambda s, p, q: p.softmax(-1),
    "torch.clamp": lambda s, p, q: torch.clamp(p, -0.5, 0.5),
    "a.clamp(min=0)": lambda s, p, q: p.clamp(min=0),
    "torch.clamp, max": lambda s, p, q: torch.clamp(p, max=0.2),
    "F.relu, in place": lambda s, p, q: F.relu(p + q, inplace=True),
    "F.leaky_relu": lambda s, p, q: F.leaky_relu(p, 0.2) + F.leaky_relu(q, negative_slope=0.1),
    "F.gelu": lambda s, p, q: F.gelu(p),
    "F.silu": lambda s, p, q: F.silu(p),
    "torch.flatten": lambda s, p, q: torch.flatten(p, 1) + q.flatten(start_dim=1),
    "F.relu6": lambda s, p, q: F.relu6(p),
    "F.hardtanh": lambda s, p, q: F.hardtanh(p, -0.3, 0.7),
    "torch.erf": lambda s, p, q: torch.erf(p),
    "torch.sin": lambda s, p, q: torch.sin(p),
    "a.cos()": lambda s, p, q: p.cos(),
    "sqrt(sigmoid)": lambda s, p, q: torch.sqrt(torch.sigmoid(p)),
    "mean over the entries": lambda s, p, q: p.mean(dim=1, keepdim=True),
    "sum over the entries": lambda s, p, q: torch.sum(p, 1, keepdim=True),
    "swish by hand": lambda s, p, q: p * torch.sigmoid(p),
    "two residual sums": lambda s, p, q: F.relu(p + q) + p,
}


def _points(net, lb, ub, count=400):
    x = lb + (ub - lb) * np.random.default_rng(5).uniform(size=(count, len(lb)))
    x[:2] = lb, ub
    with torch.no_grad():
        return net(torch.tensor(x)).reshape(count, -1).numpy()


@pytest.mark.parametrize("set_type", [Star, Zono, Box])
@pytest.mark.parametrize("name", ANSWERED)
def test_the_sets_hold_the_outputs(name, set_type):
    """Outputs of the network that torch runs lie in the sets, or the report
    names the gap and the run refuses the network. Stars answer every call of
    the list."""
    torch.manual_seed(3)
    net = Net(ANSWERED[name]).double().eval()
    lb, ub = np.array([-0.4, 0.1, -0.2]), np.array([0.3, 0.6, 0.5])
    box = Box(lb, ub) if set_type is Box else set_type.from_bounds(lb, ub)
    report = n2v.check_support(net, method="approx", set_type=set_type)
    if not report.supported:
        assert set_type is not Star, str(report)
        with pytest.raises(NotImplementedError):
            n2v.reach(net, box, "approx")
        return
    sets = n2v.reach(net, box, "approx")
    bounds = [s.bounds() for s in sets]
    lo = np.min([np.ravel(b[0]) for b in bounds], axis=0)
    hi = np.max([np.ravel(b[1]) for b in bounds], axis=0)
    y = _points(net, lb, ub)
    assert y.shape[1] == len(lo)
    assert (y >= lo - 1e-7).all() and (y <= hi + 1e-7).all()


@pytest.mark.parametrize("name", ["a + b", "a - b", "1 - a", "a / 3", "a += b", "torch.cat", "a - w", "-a"])
def test_affine_calls_are_exact(name):
    """The set of an affine call is exact: its bounds are reached at a vertex
    of the input box. A swapped operand or a dropped number would move them."""
    torch.manual_seed(4)
    net = Net(ANSWERED[name]).double().eval()
    lb, ub = np.array([-0.4, 0.1, -0.2]), np.array([0.3, 0.6, 0.5])
    sets = n2v.reach(net, Star.from_bounds(lb, ub), "exact")
    lo, hi = (np.ravel(b) for b in sets[0].bounds())
    corners = np.array(np.meshgrid(*zip(lb, ub))).reshape(3, -1).T
    with torch.no_grad():
        y = net(torch.tensor(corners)).numpy()
    np.testing.assert_allclose(lo, y.min(0), atol=1e-7)
    np.testing.assert_allclose(hi, y.max(0), atol=1e-7)


REFUSED = {
    "alpha": lambda s, p, q: torch.add(p, q, alpha=2),
    "alpha of a method": lambda s, p, q: p.sub(q, alpha=3),
    "rounding_mode": lambda s, p, q: torch.div(p, 2.0, rounding_mode="floor"),
    "out": lambda s, p, q: torch.add(p, q, out=p),
    "type of the softmax": lambda s, p, q: F.softmax(p, dim=1, dtype=torch.float32),
    "exp": lambda s, p, q: p.exp(),
    "max of two tensors": lambda s, p, q: torch.maximum(p, q),
    "one entry": lambda s, p, q: p[:, :1],
    "shape as a number": lambda s, p, q: p * p.size(1),
    "F.linear": lambda s, p, q: F.linear(p, torch.outer(s.w, s.w)),
    "floor division": lambda s, p, q: p // 2,
    "a slope read from a shape": lambda s, p, q: F.leaky_relu(p, p.size(1)),
    "bounds of a clamp that are tensors": lambda s, p, q: torch.clamp(p, min=s.w),
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_call_without_a_rule_is_a_gap_and_is_refused(name):
    """The report names the gap before a run, and the run stops there."""
    net = Net(REFUSED[name]).double().eval()
    box = Star.from_bounds(-np.ones(3), np.ones(3))
    report = n2v.check_support(net, method="approx")
    assert not report.supported and len(report.gaps) == 1, str(report)
    with pytest.raises(NotImplementedError):
        n2v.reach(net, box, "approx")


def _read_after(s, p, q):
    r = p
    p += q
    return p * 0.5 + r


def _view_read_after(s, p, q):
    r = p.view(-1, 4)
    p += q
    return r


def _view_changed(s, p, q):
    r = p.view(-1, 4)
    r *= q
    return p


def _method_read_after(s, p, q):
    r = p.transpose(0, 1)
    p.add_(q)
    return r.transpose(0, 1)


def _twice(s, p, q):
    r = p
    p += q
    p -= 0.5
    return r


def _view_read_after_relu(s, p, q):
    r = p.view(-1, 4)
    F.relu(p, inplace=True)
    return r + q


def _own_view(s, p, q):
    p *= p.view(-1, 4)
    return p + q


@pytest.mark.parametrize("call", [_read_after, _view_read_after, _view_changed, _method_read_after, _twice, _own_view,
                                  _view_read_after_relu])
def test_a_value_that_an_inplace_sum_changes_is_not_read_as_before(call):
    """``p += q`` changes every other name of the same memory. The walk keeps
    one set per node, so the network is refused, or the set of the changed
    value has to come out."""
    torch.manual_seed(6)
    net = Net(call).double().eval()
    lb, ub = -0.3 * np.ones(3), 0.4 * np.ones(3)
    try:
        sets = n2v.reach(net, Star.from_bounds(lb, ub), "approx")
    except NotImplementedError:
        return
    lo, hi = (np.ravel(b) for b in sets[0].bounds())
    y = _points(net, lb, ub)
    assert (y >= lo - 1e-7).all() and (y <= hi + 1e-7).all()


def test_an_input_that_is_changed_in_place_is_refused():
    """The caller reads the input again, for example as a counterexample."""
    class Shifted(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(3, 2)

        def forward(self, x):
            x += 1.0
            return self.fc(x)

    assert not n2v.check_support(Shifted().eval()).supported
    with pytest.raises(NotImplementedError):
        n2v.reach(Shifted().eval(), Star.from_bounds(-np.ones(3), np.ones(3)), "exact")


@pytest.mark.parametrize("whole", [False, True])
def test_a_shape_computed_from_sizes(whole):
    """``x.view(x.size(0), c * h * w)`` and ``x.view(y.size())`` with sizes that
    the forward reads."""
    class Flat(nn.Module):
        def __init__(self):
            super().__init__()
            self.c, self.fc = nn.Conv2d(1, 2, 3), nn.Linear(8, 2)

        def forward(self, x):
            h = self.c(x)
            size = h.size(1)
            size *= h.shape[2] * h.shape[3]
            flat = h.view(h.size(0), size)
            return self.fc(h.view(flat.size()) if whole else flat)

    torch.manual_seed(1)
    net = Flat().double().eval()
    lb, ub = np.zeros((4, 4, 1)), np.full((4, 4, 1), 0.1)
    model = n2v.NeuralNetwork(net, input_size=(1, 4, 4))
    assert n2v.check_support(model, method="exact").supported
    lo, hi = (np.ravel(b) for b in n2v.reach(model, ImageStar.from_bounds(lb, ub), "exact")[0].bounds())
    x = 0.1 * np.random.default_rng(0).uniform(size=(300, 16))
    with torch.no_grad():
        y = net(torch.tensor(x.reshape(-1, 1, 4, 4))).numpy()
    assert (y >= lo - 1e-9).all() and (y <= hi + 1e-9).all()


def test_a_number_has_the_type_of_the_network():
    """torch rounds the number 0.1 to the type of the tensor. In a float32
    network the factor is the float32 number next to 0.1, as in the ONNX file
    of the network."""
    net = Net(lambda s, p, q: p * 0.1).eval()
    nn.init.zeros_(net.a.weight), nn.init.ones_(net.a.bias)
    lo, hi = n2v.reach(net, Star.from_bounds(np.zeros(3), np.ones(3)), "exact")[0].bounds()
    assert np.ravel(lo)[0] <= float(np.float32(0.1)) <= np.ravel(hi)[0]
    assert abs(np.ravel(hi)[0] - 0.1) > 1e-10


def test_the_graph_of_the_caller_stays_as_it_was():
    """A traced graph is given by reference. The layers go into a copy."""
    traced = torch.fx.symbolic_trace(Net(lambda s, p, q: p + q).eval())
    before = traced.code, len(list(traced.modules())), len(list(traced.buffers()))
    n2v.reach(traced, Star.from_bounds(-np.ones(3), np.ones(3)), "exact")
    n2v.check_support(traced)
    assert (traced.code, len(list(traced.modules())), len(list(traced.buffers()))) == before


def test_a_residual_network_of_images():
    """The block of a ResNet, with the sum written in place as torchvision
    writes it, and the pools as functions."""
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.c2 = nn.Conv2d(1, 2, 3, padding=1), nn.Conv2d(2, 2, 3, padding=1)
            self.bn, self.fc = nn.BatchNorm2d(2), nn.Linear(2, 2)

        def forward(self, x):
            h = F.relu(self.c1(x))
            out = self.bn(self.c2(h))
            out += h
            out = F.avg_pool2d(F.max_pool2d(F.relu(out), 2), 2)
            return self.fc(torch.flatten(out, 1))

    torch.manual_seed(1)
    net = Block().double().eval()
    rng = np.random.default_rng(2)
    center = rng.uniform(size=(1, 4, 4))
    lb, ub = center - 0.02, center + 0.02
    model = n2v.NeuralNetwork(net, input_size=(1, 4, 4))
    assert n2v.check_support(model).supported
    sets = n2v.reach(model, ImageStar.from_bounds(lb.transpose(1, 2, 0), ub.transpose(1, 2, 0)), "approx")
    lo, hi = (np.ravel(b) for b in sets[0].bounds())
    x = lb + (ub - lb) * rng.uniform(size=(300, 1, 4, 4))
    with torch.no_grad():
        y = net(torch.tensor(x)).numpy()
    assert (y >= lo - 1e-7).all() and (y <= hi + 1e-7).all()


class _Residual(nn.Module):
    """A residual branch as in EfficientNet and ConvNeXt: the module calls torchvision's function."""

    def __init__(self, depth):
        super().__init__()
        self.fc, self.depth = nn.Linear(3, 3), depth

    def forward(self, x):
        return self.depth(self.fc(x)) + x


def test_stochastic_depth_is_the_identity_in_evaluation_mode_only():
    ops = pytest.importorskip("torchvision.ops")
    torch.manual_seed(3)
    net = _Residual(ops.StochasticDepth(0.5, "row")).eval()
    assert n2v.check_support(net).supported
    lb, ub = -0.1 * np.ones(3), 0.2 * np.ones(3)
    lo, hi = (np.ravel(b) for b in n2v.reach(net, Star.from_bounds(lb, ub), "exact")[0].bounds())
    with torch.no_grad():
        y = net(torch.tensor(np.stack([lb, ub]), dtype=torch.float32)).numpy()
    assert (y >= lo - 1e-5).all() and (y <= hi + 1e-5).all()
    net.depth.train()
    report = n2v.check_support(net)
    assert not report.supported and "stochastic_depth" in report.gaps[0]


def test_operators_of_python_and_torch_give_the_same_layer():
    """The report shows the word that the rule belongs to."""
    for call in (operator.add, torch.add, lambda p, q: p.add(q)):
        net = Net(lambda s, p, q: call(p, q)).eval()
        words = [row[1] for row in n2v.check_support(net).layers]
        assert words == ["Linear", "Linear", "Add"]


def _write_sum(p, q):
    p += q


def _write_product(p, q):
    p *= q


def _write_scale(p, q):
    p /= 3


# The statements of the random forwards: a new value, another name or a view of a
# value, and a write into a value.
_STATEMENTS = (
    lambda p, q: p + q, lambda p, q: q - 0.5 * p, lambda p, q: p * q, lambda p, q: F.relu(p),
    lambda p, q: p.sigmoid(), lambda p, q: p.clamp(-0.4, 0.6), lambda p, q: torch.cat((p, q), 1).view(-1, 2, 4).sum(1),
    lambda p, q: p, lambda p, q: p.view(p.shape), lambda p, q: p.contiguous(), lambda p, q: p.detach(),
    _write_sum, _write_product, _write_scale, lambda p, q: p.relu_(), lambda p, q: F.relu(p, inplace=True),
)


class _Random(nn.Module):
    """A few random statements on the outputs of two layers. Statements that
    write return nothing or the value they wrote."""

    def __init__(self, rng):
        super().__init__()
        self.a, self.b = nn.Linear(3, 4), nn.Linear(3, 4)
        self.steps = [(_STATEMENTS[rng.integers(len(_STATEMENTS))], *rng.integers(0, 9, 2)) for _ in range(5)]
        self.last = int(rng.integers(0, 9))

    def forward(self, x):
        values = [self.a(x), self.b(x)]
        for statement, i, j in self.steps:
            new = statement(values[i % len(values)], values[j % len(values)])
            values += [] if new is None else [new]
        return values[self.last % len(values)]


@pytest.mark.parametrize("block", range(8))
def test_random_forwards_with_aliases_and_writes(block):
    """Every random network is refused, or its sets hold the outputs of torch.
    Some of each kind occur in every block."""
    answered = 0
    for seed in range(25 * block, 25 * (block + 1)):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = _Random(rng).double().eval()
        lb = rng.uniform(-0.5, 0.3, 3)
        ub = lb + 0.2
        y = _points(net, lb, ub, 50)
        report = n2v.check_support(net)
        try:
            sets = n2v.reach(net, Star.from_bounds(lb, ub), "approx")
        except NotImplementedError:
            continue
        assert report.supported, seed
        answered += 1
        lo, hi = (np.ravel(b) for b in sets[0].bounds())
        assert (y >= lo - 1e-7).all() and (y <= hi + 1e-7).all(), seed
    assert 3 <= answered <= 22


def _through_data(s, p, q):
    c = s.a.bias.clone()
    c.data *= 3.0
    return p * c


def _through_real(s, p, q):
    c = s.a.bias.clone()
    v = c.real
    v += 2.0
    return p * c


def _data_assigned(s, p, q):
    p.data = torch.relu(p) * 2.0
    return p + q


@pytest.mark.parametrize("call", [_through_data, _through_real, _data_assigned])
def test_a_write_through_an_attribute_of_a_value_is_not_lost(call):
    """``c.data``, ``c.real`` and ``c.T`` are names of the memory of ``c``.
    torch.fx records ``c.data *= 3`` as a product that nobody reads and
    ``p.data = ...`` not at all."""
    torch.manual_seed(6)
    net = Net(call).double().eval()
    lb, ub = -0.3 * np.ones(3), 0.4 * np.ones(3)
    y = _points(net, lb, ub)
    try:
        sets = n2v.reach(net, Star.from_bounds(lb, ub), "approx")
    except NotImplementedError:
        return
    lo, hi = (np.ravel(b) for b in sets[0].bounds())
    assert (y >= lo - 1e-7).all() and (y <= hi + 1e-7).all()


def test_a_weight_that_the_forward_masks_is_refused():
    """``weight.data *= mask`` writes into a stored tensor, and the layer
    reads the weight after it."""
    class Masked(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(3, 2)
            self.register_buffer("mask", torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))

        def forward(self, x):
            self.fc.weight.data *= self.mask
            return self.fc(x)

    with pytest.raises(NotImplementedError):
        n2v.reach(Masked().eval(), Star.from_bounds(-np.ones(3), np.ones(3)), "approx")


def test_a_forward_that_writes_into_a_buffer_is_refused_and_the_buffer_stays():
    """The trace runs the forward on the buffers themselves. Such a network
    is another function at its next call."""
    def count(s, p, q):
        s.w += 1.0
        return p + s.w

    net = Net(count).eval()
    before = net.w.clone()
    with pytest.raises(NotImplementedError):
        n2v.reach(net, Star.from_bounds(-np.ones(3), np.ones(3)), "approx")
    assert torch.equal(net.w, before)


@pytest.mark.parametrize("call", [lambda s, p, q: p * torch.randn_like(s.a.bias),
                                  lambda s, p, q: p * F.dropout(s.a.bias, 0.5),
                                  lambda s, p, q: p * torch.rand(4)])
def test_a_constant_that_is_drawn_at_random_is_refused(call):
    """One draw is no constant of the network. ``F.dropout`` without
    ``training=`` draws in evaluation mode too."""
    with pytest.raises(NotImplementedError):
        n2v.reach(Net(call).double().eval(), Star.from_bounds(-np.ones(3), np.ones(3)), "approx")


def test_a_write_in_place_without_a_run_of_the_network_is_refused():
    """No guess of the input shape runs this network, so no run watches its
    memory, and ``v`` shares the memory that the ReLU writes."""
    class Viewed(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.r = nn.Linear(3, 4), nn.ReLU(inplace=True)

        def forward(self, x):
            h = self.a(torch.flatten(x, 2))
            v = h.view(-1, 4)
            self.r(h)
            return v

    with pytest.raises(NotImplementedError):
        n2v.reach(Viewed().eval(), Star.from_bounds(-np.ones(3), np.ones(3)), "approx")


class _Shifted(nn.Module):
    """``shift`` of the input, which one layer passes on as it is."""

    def __init__(self, shift, first=torch.float32):
        super().__init__()
        self.mean, self.fc, self.shift = nn.Parameter(torch.zeros(1, dtype=first)), nn.Linear(1, 1), shift
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("wide", torch.tensor(101325.3, dtype=torch.float64))
        nn.init.ones_(self.fc.weight), nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.shift(self, self.fc(x))


@pytest.mark.parametrize("shift", [lambda s, h: h + s.scale.item() * 101325.3, lambda s, h: h + s.wide])
def test_a_computed_number_has_the_type_of_the_call(shift):
    """In a float32 network torch adds the float32 number next to 101325.3,
    also when the number is computed or is a stored constant of 64 bits
    without axes."""
    lo, hi = n2v.reach(_Shifted(shift).eval(), Star.from_bounds(np.zeros(1), np.zeros(1)), "approx")[0].bounds()
    assert np.ravel(lo)[0] <= float(np.float32(101325.3)) <= np.ravel(hi)[0]


def test_a_number_has_the_type_of_the_set_beside_it():
    """The first stored tensor is float32, the set beside the number float64.
    The nearest float32 number would give -0.296875."""
    net = _Shifted(lambda s, h: h.double() - s.mean.double() - 101325.3).eval()
    lo, hi = n2v.reach(net, Star.from_bounds(np.array([101325.0]), np.array([101325.0])), "approx")[0].bounds()
    assert np.ravel(lo)[0] <= 101325.0 - 101325.3 <= np.ravel(hi)[0]
    assert np.ravel(hi)[0] - np.ravel(lo)[0] < 1e-8


def test_a_graph_that_was_read_before_takes_another_call():
    """torch.fx copies the layers of the first pass into a plain module."""
    graph_module = trace_model(_Shifted(lambda s, h: h * 2.0 + 1.0).eval())
    output = next(node for node in graph_module.graph.nodes if node.op == "output")
    with graph_module.graph.inserting_before(output):
        output.args = (graph_module.graph.call_function(torch.add, (output.args[0], 1.5)),)
    graph_module.recompile()
    lo, hi = n2v.reach(graph_module, Star.from_bounds(np.ones(1), np.ones(1)), "approx")[0].bounds()
    assert np.ravel(lo)[0] <= 4.5 <= np.ravel(hi)[0] and np.ravel(hi)[0] - np.ravel(lo)[0] < 1e-6
