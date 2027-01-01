"""The graph that the walk follows has to compute what the network computes.

Each network here gave a set of another function without an error (issue #117):
a write through memory that two tensors share, an optional argument that torch.fx
traces as an input, a hook on the whole network, and a batch norm that has a bias
and no weight.
"""

import copy
import pickle
import random

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v
from n2v.errors import UnsupportedError
from n2v.nn import NeuralNetwork
from n2v.nn.reach import trace_model
from n2v.sets import Star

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


def _shifted(kind):
    """x -> x[0] + x[1] through two layers. The second one adds 5 that no weight shows."""
    net = nn.Sequential(nn.Linear(2, 2, bias=False), nn.ReLU(), nn.Linear(2, 1, bias=False)).double().eval()
    with torch.no_grad():
        net[0].weight.copy_(torch.eye(2))
        net[2].weight.copy_(torch.ones(1, 2))
    if kind == "hook":
        net[2].register_forward_hook(lambda module, inputs, output: output + 5)
    elif kind == "pre-hook":
        net[2].register_forward_pre_hook(lambda module, inputs: (inputs[0] + 2.5,))
    elif kind == "own forward":
        net[2].forward = lambda x: F.linear(x, net[2].weight) + 5
    return net


class _Residual(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.inner = _shifted(kind)

    def forward(self, x):
        return self.inner(x) + x[:, :1]


@pytest.mark.parametrize("methods", [("split",), ("backward",), ("approx",), None], ids=str)
@pytest.mark.parametrize("wrap", [lambda net: net, torch.fx.symbolic_trace], ids=["module", "graph"])
@pytest.mark.parametrize("residual", [False, True], ids=["chain", "residual"])
@pytest.mark.parametrize("kind", ["hook", "pre-hook", "own forward"])
def test_a_layer_inside_that_changes_its_own_call_proves_nothing(kind, residual, wrap, methods):
    net = wrap(_Residual(kind).eval() if residual else _shifted(kind))
    box = np.zeros(2), np.ones(2)
    assert net(torch.zeros(1, 2, dtype=torch.float64)).item() == 5.0
    unsafe = n2v.Spec([n2v.InputRegion(*box, n2v.HalfSpace(np.array([[-1.0]]), np.array([[-4.0]])))])  # y >= 4
    asked = {} if methods is None else {"methods": methods}
    assert n2v.verify(net, unsafe, timeout=20, **asked).verdict != "UNSAT"


def test_a_hook_on_every_layer_proves_nothing():
    net = _shifted("none")
    unsafe = n2v.Spec([n2v.InputRegion(np.zeros(2), np.ones(2),
                                       n2v.HalfSpace(np.array([[-1.0]]), np.array([[-4.0]])))])
    assert n2v.verify(net, unsafe, methods=("split",), timeout=20).verdict == "UNSAT"
    handle = nn.modules.module.register_module_forward_hook(lambda module, inputs, output: output + 5)
    try:
        assert n2v.verify(net, unsafe, methods=("split",), timeout=20).verdict != "UNSAT"
    finally:
        handle.remove()


class _Then(nn.Module):
    """x, and then a function of it that `forward` computes itself."""

    def __init__(self, then):
        super().__init__()
        self.layer, self.then, self.calls = nn.Linear(1, 1, bias=False), then, 0
        self.layer.weight.data.fill_(1.0)
        self.register_buffer("counted", torch.zeros(1))

    def forward(self, x):
        return self.then(self, self.layer(x))


def _count(net, y):
    net.calls += 1
    return y * net.calls


def _count_in_a_buffer(net, y):
    net.counted += 1
    return y * net.counted


def _count_in_a_new_buffer(net, y):
    net.counted = net.counted + 1
    return y * net.counted


def _asked(net, low, high, G, g, method):
    box = n2v.InputRegion(np.array([low]), np.array([high]), n2v.HalfSpace(np.array([[G]]), np.array([[g]])))
    return n2v.verify(net, n2v.Spec([box]), methods=(method,), timeout=20)


@pytest.mark.parametrize("method", ["split", "backward", "approx", "exact"])
@pytest.mark.parametrize("then", [lambda net, y: y + torch.randn(1, 1), lambda net, y: y * random.random(),
                                  lambda net, y: y + torch.rand_like(net.counted),
                                  _count, _count_in_a_buffer, _count_in_a_new_buffer],
                         ids=["randn", "random", "rand_like", "count", "count in a buffer", "count in a new buffer"])
def test_values_that_change_from_call_to_call_prove_nothing(then, method):
    result = _asked(_Then(then).eval(), 0.0, 1.0, -1.0, -900.0, method)     # y >= 900
    assert result.verdict == "UNKNOWN"
    assert any(reason in result.reason for reason in (
        "from call to call", "draws random numbers", "writes into its buffer 'counted'"))


class _DoublesItsWeight(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 1, bias=False)
        self.layer.weight.data.fill_(1.0)

    def forward(self, x):
        self.layer._parameters["weight"].data.mul_(2)         # no count of changes sees this
        return self.layer(x)


@pytest.mark.parametrize("method", ["split", "backward", "approx", "exact"])
def test_a_network_that_writes_into_its_weight_proves_nothing_and_keeps_it(method):
    net = _DoublesItsWeight().eval()
    result = _asked(net, 0.0, 1.0, -1.0, -900.0, method)
    assert result.verdict == "UNKNOWN" and "writes into its parameter 'layer.weight'" in result.reason
    assert net.layer.weight.item() == 1.0


@pytest.mark.parametrize("method", ["split", "backward", "approx", "exact"])
@pytest.mark.parametrize("then", [lambda net, y: y + torch.ones(1, 1), lambda net, y: y * torch.arange(1.0, 2.0)],
                         ids=["ones", "arange"])
def test_values_that_are_made_the_same_way_in_every_call_are_part_of_the_network(then, method):
    assert _asked(_Then(then).eval(), 0.0, 1.0, -1.0, -3.0, method).verdict == "UNSAT"


@pytest.mark.parametrize("method", ["split", "backward", "approx", "exact"])
@pytest.mark.parametrize("net, low, high, G, g", [
    (_Then(lambda net, y: y.double() * 0.1), 1.0, 1.0, 1.0, 0.1000000005),
    (_Then(lambda net, y: y.double() * 1e-46 * 1e23 * 1e23), 0.5, 1.0, -1.0, -0.75),
    (_Then(lambda net, y: y * 1e-8 * 1e4).half(), 5e4, 6e4, -1.0, -3.0),
    (_Then(lambda net, y: (y.to(torch.float64) + 0.1) - 0.1), 0.0, 0.0, -1.0, 0.0),
], ids=["double", "underflow", "half", "to"])
def test_a_number_in_a_call_has_the_type_of_its_operand(net, low, high, G, g, method):
    """The unsafe set holds an output of the network in each case."""
    net = net.eval()
    kind = net.layer.weight.dtype
    ends = [net(torch.full((1, 1), end, dtype=kind)).item() for end in (low, high)]
    assert min(G * end - g for end in ends) <= 0
    assert _asked(net, low, high, G, g, method).verdict != "UNSAT"


@pytest.mark.parametrize("method", ["backward", "approx", "exact"])      # 'split' takes no network with a cast
def test_a_number_behind_a_cast_keeps_all_its_digits(method):
    net = _Then(lambda net, y: y.double() * 0.1).eval()
    assert _asked(net, 1.0, 1.0, -1.0, -0.1000000005, method).verdict == "UNSAT"       # y >= 0.1000000005


class _Asks(nn.Module):
    """y = x, and y = x + 1 in a trace."""

    def forward(self, x):
        return x * 1.0 if isinstance(x, torch.Tensor) else x + 1.0


class _Two(nn.Module):
    """`then` of the input and of an affine layer without a bias."""

    def __init__(self, then):
        super().__init__()
        self.layer = nn.Linear(2, 2, bias=False, dtype=torch.float64)
        self.layer.weight.data = torch.eye(2, dtype=torch.float64)
        self.register_buffer("one", torch.ones(1, 2, dtype=torch.float64))
        self.register_buffer("three", 3 * torch.ones(1, 2, dtype=torch.float64))
        self.then = then

    def forward(self, x):
        return self.then(self, x, self.layer(x))


def _tried(net, x, y):
    try:
        return 3 * y if float(x.sum()) > -100 else y
    except Exception:  # noqa: BLE001 - what a trace raises here
        return y


@pytest.mark.parametrize("method", ["approx", "exact", "backward", "split"])
@pytest.mark.parametrize("then", [
    lambda net, x, y: 3 * y if isinstance(x, torch.Tensor) else y,
    lambda net, x, y: 3 * y if torch.is_tensor(x) else y,
    lambda net, x, y: 3 * y if type(x) is torch.Tensor else y,
    lambda net, x, y: y if hasattr(x, "tensors") else 3 * y,
    lambda net, x, y: y * net.three if torch.is_tensor(x) else y * net.one,
    lambda net, x, y: y - 4 * x if torch.is_tensor(x) else 4 * x - y,
    _tried,
], ids=["isinstance", "is_tensor", "type", "hasattr", "another buffer", "another order", "try"])
def test_a_branch_that_a_trace_takes_the_other_way_proves_nothing(then, method):
    net = _Two(then)
    with torch.no_grad():
        top = float(net(torch.tensor(HI)[None]).max())
    unsafe = n2v.HalfSpace(np.array([[0.0, -1.0]]), np.array([-top]))       # the network reaches `top`
    result = n2v.verify(net, n2v.Spec([n2v.InputRegion(LO, HI, unsafe)]), methods=(method,), timeout=20)
    assert result.verdict == "UNKNOWN" and "another function" in result.reason
    if method in ("approx", "exact"):
        for handle in (net, n2v.NeuralNetwork(net), n2v.NeuralNetwork(net, input_size=(2,))):
            with pytest.raises(UnsupportedError, match="another"):
                n2v.reach(handle, n2v.Star.from_bounds(LO, HI), method)


@pytest.mark.parametrize("read", [
    lambda x: x.item() > 0.999, lambda x: float(x) > 0.999, lambda x: int(x) == 1, lambda x: bool(x == 1.0),
    lambda x: x.tolist()[0][0] > 0.999, lambda x: x.numpy()[0, 0] > 0.999, lambda x: np.asarray(x)[0, 0] > 0.999,
    lambda x: torch.equal(x, torch.ones_like(x)), lambda x: x.allclose(torch.ones_like(x)), lambda x: 1.0 in x,
    lambda x: torch.equal(torch.ones(1, 1, dtype=x.dtype), x), lambda x: "1." in f"{x}", lambda x: "1." in repr(x),
], ids=["item", "float", "int", "bool", "tolist", "numpy", "asarray", "equal", "allclose", "in", "equal, second",
        "format", "repr"])
@pytest.mark.parametrize("wrap", [lambda net: net, nn.Sequential], ids=["alone", "inside"])
def test_a_branch_on_the_value_of_the_input_proves_nothing(read, wrap):
    """The network reads a number out of its input where no trace sees it, and is another one at x = 1 only.
    Catches a comparison that looks at the calls that return a tensor."""
    inner = _Then(lambda net, y: y + 5.0 if isinstance(y, torch.Tensor) and read(y) else y)
    inner.layer = nn.Identity()
    net = wrap(inner)
    assert net(torch.ones(1, 1)).item() == 6.0
    result = _asked(net.eval(), 0.0, 1.0, -1.0, -3.0, "backward")                  # y >= 3
    assert result.verdict == "UNKNOWN" and "another function" in result.reason


class _NoWeight(nn.Module):
    """y = 0.1 x, in the number type of the first stored tensor, which forward does not read."""

    def __init__(self, stored=None):
        super().__init__()
        if stored is not None:
            self.register_buffer("stored", stored)

    def forward(self, x):
        return x * 0.1


@pytest.mark.parametrize("method", ["split", "backward", "approx", "exact"])
@pytest.mark.parametrize("stored, kind", [(None, torch.float32), (torch.tensor(1.0), torch.float32),
                                          (torch.ones(2), torch.float32), (torch.ones(2).double(), torch.float64)],
                         ids=["nothing", "a number", "float32", "float64"])
def test_a_number_has_the_type_in_which_a_network_without_weights_runs(stored, kind, method):
    """0.1 in 32 bits is 1.5e-9 above 0.1. The unsafe set holds the output of the network."""
    net = _NoWeight(stored).eval()
    y = net(torch.ones(1, 1, dtype=kind)).item()
    side, limit = (-1.0, -0.1000000005) if kind == torch.float32 else (1.0, 0.1000000005)
    assert side * y <= limit
    assert _asked(net, 1.0, 1.0, side, limit, method).verdict != "UNSAT"
    assert _asked(net, 1.0, 1.0, -side, -limit, method).verdict in ("UNSAT", "UNKNOWN")


def test_a_network_that_runs_on_no_known_shape_is_refused():
    """Catches a comparison that passes a network it never ran."""
    with pytest.raises(UnsupportedError, match="does not run"):
        trace_model(_Two(lambda net, x, y: y), [(1, 3), (3,)])


@pytest.mark.parametrize("method", ["approx", "exact"])
@pytest.mark.parametrize("then", [
    lambda net, x, y: y * (net.three * net.one),
    lambda net, x, y: y.view(x.shape[0], -1),
    lambda net, x, y: y if isinstance(x, torch.Tensor) else y,
], ids=["product of buffers", "a size", "the same on both ways"])
def test_a_trace_that_calls_the_same_functions_is_followed(then, method):
    _assert_holds_outputs(_Two(then), method)


def _remembers(net, x, y):
    net.seen, net.one = y.detach(), net.one     # a value for the user, which forward does not read
    return y


def _remembers_in_a_buffer(net, x, y):
    net.three = y.detach()
    return y


@pytest.mark.parametrize("then", [_remembers, _remembers_in_a_buffer])
def test_a_network_that_stores_a_value_comes_back_as_it_was(then):
    net = _Two(then)
    before = net.three.clone()
    try:
        _assert_holds_outputs(copy.deepcopy(net), "approx")
        n2v.reach(net, n2v.Star.from_bounds(LO, HI), "approx")
    except (UnsupportedError, TypeError):
        pass
    assert type(net.three) is torch.Tensor and torch.equal(net.three, before)
    assert not isinstance(vars(net).get("seen"), torch.fx.Proxy)


@pytest.mark.parametrize("again", [lambda net: net, copy.deepcopy, lambda net: pickle.loads(pickle.dumps(net))],
                         ids=["kept", "copied", "pickled"])
def test_a_handle_that_was_traced_before_is_compared_too(again):
    """The first read of ``graph`` knows no input shape, so the comparison runs at the first reach.
    Catches a reach that takes the kept graph without it."""
    handle = NeuralNetwork(_Asks())
    assert handle.graph is not None
    handle = again(handle)
    with pytest.raises(UnsupportedError, match="another function than the network"):
        handle.reach(Star.from_bounds(np.zeros((1, 1)), np.ones((1, 1))), method="approx")


class _Trains(nn.Module):
    """Reads the mode itself: 3 y in training mode, y in evaluation mode."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 1, bias=False)
        self.layer.weight.data.fill_(1.0)

    def forward(self, x):
        return 3 * self.layer(x) if self.training else self.layer(x)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("methods", [None, ("falsify", "approx"), ("approx",), ("split",), ("exact",), ("falsify",)])
def test_a_network_is_asked_in_the_mode_it_is_given_in(methods, training):
    net = _Trains().train(training)
    unsafe = n2v.HalfSpace(np.array([[-1.0]]), np.array([-2.0]))
    spec = n2v.Spec([n2v.InputRegion(np.array([0.0]), np.array([1.0]), unsafe)])
    r = n2v.verify(net, spec, timeout=20, **({} if methods is None else dict(methods=methods)))
    assert net.training is training and net.layer.training is training
    assert r.verdict != ("UNSAT" if training else "SAT")
    found = n2v.falsify(net, spec, seed=0)
    assert net.training is training and net.layer.training is training
    assert (found.verdict == "SAT") is training
