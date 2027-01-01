"""n2v.verify with the method 'split' on networks that are no chain of Linear and ReLU layers: splits over the graph.

Every property here is one that a known output violates, or that a known bound excludes. The first relaxation of the
whole box decides none of them.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v import HalfSpace, InputRegion, Spec
from n2v._api import verify as api
from n2v.refine import decide


class _Wave(nn.Module):
    """y = x^2 - |x|, at least -1/4, which it has at -1/2 and 1/2."""

    def forward(self, x):
        return x * x - torch.relu(x) - torch.relu(-x)


class _Residual(nn.Module):
    """y = |x| + x through a residual connection: 0 for x <= 0, and 2 x above."""

    def __init__(self):
        super().__init__()
        self.first, self.second = nn.Linear(1, 2, bias=False), nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.first.weight[:], self.second.weight[:] = torch.tensor([[1.0], [-1.0]]), torch.ones(1, 2)

    def forward(self, x):
        return self.second(torch.relu(self.first(x))) + x


def _at_most(limit):
    return HalfSpace(np.array([[1.0]]), np.array([limit]))


def _at_least(limit):
    return HalfSpace(np.array([[-1.0]]), np.array([-limit]))


def _split(net, spec, **options):
    return n2v.verify(net.double().eval() if isinstance(net, nn.Module) else net, spec, methods="split", **options)


def _box(unsafe, low=-1.0, high=1.0):
    return Spec.from_box([low], [high], unsafe)


def _parts(*unsafe):
    """Region i is [i, i + 1] / n, with its own unsafe set."""
    n = len(unsafe)
    return Spec([InputRegion(np.array([i / n]), np.array([(i + 1) / n]), u) for i, u in enumerate(unsafe)])


def test_it_proves_what_one_relaxation_does_not():
    spec = _box(_at_most(-0.2501))
    assert n2v.verify(_Wave().double().eval(), spec, methods="approx").verdict == "UNKNOWN"
    result = _split(_Wave(), spec)
    assert result.verdict == "UNSAT" and "every region proved (1)" in result.stages[0].note


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_a_counterexample_is_an_input_of_the_box_that_the_model_confirms(dtype):
    net = _Wave().to(dtype)
    result = n2v.verify(net, _box(_at_most(-0.2499)), methods="split")
    x = result.counterexample.x
    assert result.verdict == "SAT" and -1.0 <= x[0] <= 1.0
    assert net(torch.tensor(x, dtype=dtype).reshape(1, 1)).item() <= -0.2499


@pytest.mark.parametrize("net, size, top", [
    (nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 1)), 2, None),
    (nn.Sequential(nn.Unflatten(1, (1, 2, 2)), nn.Conv2d(1, 2, 2), nn.ReLU(), nn.Flatten(), nn.Linear(2, 1)), 4, None),
    (nn.Sequential(nn.Unflatten(1, (1, 2, 2)), nn.Conv2d(1, 3, 1), nn.BatchNorm2d(3), nn.Sigmoid(), nn.Flatten(),
                   nn.Linear(12, 1)), 4, None),
    (_Residual(), 1, 2.0),
], ids=["tanh", "convolution", "normalization", "residual"])
def test_networks_of_other_layers(net, size, top):
    torch.manual_seed(1)
    for layer in net.modules():
        if hasattr(layer, "reset_parameters") and top is None:
            layer.reset_parameters()
    net = net.double().eval()
    if top is None:
        with torch.no_grad():
            corners = torch.cartesian_prod(*[torch.linspace(0, 1, 9, dtype=torch.float64)] * size)
            top = net(corners).max().item()
    box = np.zeros(size), np.ones(size)
    assert _split(net, Spec.from_box(*box, _at_least(top + 0.05)), timeout=60.0).verdict == "UNSAT"
    assert _split(net, Spec.from_box(*box, _at_least(top - 1e-6)), timeout=60.0).verdict == "SAT"


@pytest.mark.parametrize("reached", [None, 0, 11, 24])
def test_every_region_must_be_proved(reached):
    """25 regions in one search. On [i, i + 1] / 25 the least output is that of the point nearest to 1/2."""
    points = [np.clip(0.5, i / 25, (i + 1) / 25) for i in range(25)]
    unsafe = [_at_most(x * x - x + (1e-3 if i == reached else -1e-3)) for i, x in enumerate(points)]
    result = _split(_Wave(), _parts(*unsafe))
    if reached is None:
        assert result.verdict == "UNSAT" and "(25)" in result.stages[0].note
    else:
        assert result.verdict == "SAT" and result.counterexample.region == reached
        assert reached / 25 <= result.counterexample.x[0] <= (reached + 1) / 25


def test_a_region_with_too_many_choices_stays_open(monkeypatch):
    monkeypatch.setattr(decide, "GRAPH_CHOICES", 3)
    small, large = [{"Hg": [_at_most(-9.0)] * 3}], [{"Hg": [_at_most(-9.0)] * 2}, {"Hg": [_at_most(-9.0)] * 2}]
    assert _split(_Wave(), _parts(small, small)).verdict == "UNSAT"
    result = _split(_Wave(), _parts(small, large, small))
    assert result.verdict == "UNKNOWN" and "1 of 3 regions not proved" in result.stages[0].note


@pytest.mark.parametrize("groups, verdict", [
    ([[_at_most(-9.0), _at_most(-0.24)]], "SAT"),                               # one or the other
    ([[_at_most(-9.0), _at_most(-0.26)]], "UNSAT"),
    ([[_at_most(-9.0), _at_most(-0.24)], [_at_least(-0.24)]], "UNSAT"),         # and above it
    ([[_at_most(-9.0), _at_most(-0.24)], [_at_least(-9.0), _at_least(9.0)]], "SAT"),
])
def test_every_choice_of_the_unsafe_set_counts(groups, verdict):
    strict = [[HalfSpace(h.G, h.g - 1e-9) for h in group] for group in groups]
    result = _split(_Wave(), _box([{"Hg": group} for group in strict]))
    assert result.verdict == verdict


def test_a_region_that_is_neither_proved_nor_refuted_stays_open():
    """No output lies that low, but by less than the rounding of the bounds."""
    result = _split(_Wave(), _parts(_at_most(-9.0), _at_most(-0.25 - 1e-16), _at_most(-9.0)), timeout=3.0)
    assert result.verdict == "UNKNOWN" and result.counterexample is None


def _too_many(limit):
    """More choices than one region may have in the tests that set the limit to 3."""
    return [{"Hg": [_at_most(limit)] * 2}, {"Hg": [_at_most(limit)] * 2}]


def test_a_region_that_the_search_did_not_get_is_not_mixed_up_with_another(monkeypatch):
    monkeypatch.setattr(decide, "GRAPH_CHOICES", 3)
    safe, violated = _at_most(-9.0), _at_most(-0.2)
    result = _split(_Wave(), _parts(_too_many(-9.0), safe, violated))
    assert result.verdict == "SAT" and result.counterexample.region == 2
    # Region 0 has a counterexample. It must still be open for the next method, which proves only region 1.
    spec = _parts(_too_many(0.0), safe)
    assert n2v.verify(_Wave().double().eval(), spec, methods=("split", "approx")).verdict == "UNKNOWN"


def test_the_graph_is_compared_on_the_first_and_on_the_last_box(monkeypatch):
    seen = []
    monkeypatch.setattr(decide, "agrees", lambda net, model, shape, low, high: seen.append(float(low[0])) or True)
    assert _split(_Wave(), _parts(*[_at_most(-9.0)] * 4)).verdict == "UNSAT"
    assert np.allclose(seen, [0.0, 0.75])


@pytest.mark.parametrize("chain", [True, False])
def test_the_search_over_the_graph_ends_early_only_before_another_one(monkeypatch, chain):
    """A chain of layers with many regions goes over the graph, and then it still has its own searches."""
    calls, search = [], api.verify_regions

    def record(graph, regions, seconds, **options):
        calls.append((seconds, options["trial"]))
        return search(graph, regions, seconds, **options)
    monkeypatch.setattr(api, "verify_regions", record)
    net = nn.Sequential(nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 1)) if chain else _Wave()
    _split(net, _parts(*[_at_most(-1e3)] * 12), timeout=100.0)
    (seconds, trial), = calls
    assert trial == (decide.GRAPH_TRIAL if chain else None)
    assert 85.0 < seconds <= 90.0 if chain else 95.0 < seconds <= 100.0


def test_an_image_has_the_shape_that_the_network_takes():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 2, 2), nn.ReLU(), nn.Flatten(), nn.Linear(2, 1))
    spec = Spec.from_box(np.zeros(4), np.ones(4), _at_most(-1e3))
    assert _split(n2v.NeuralNetwork(net.double().eval(), input_size=(1, 2, 2)), spec).verdict == "UNSAT"


def test_a_candidate_that_the_model_does_not_confirm_decides_nothing(monkeypatch):
    monkeypatch.setattr(api._Linear, "_replayed", lambda self, x, region: None)
    result = _split(_Wave(), _box(_at_most(-0.2)))
    assert result.verdict == "UNKNOWN" and "1 of 1 regions not proved" in result.stages[0].note


def test_a_proof_reads_the_outward_numbers_of_a_region():
    """The box to prove reaches 0.5, where the output is -1/4. The box as it is written does not."""
    region = InputRegion(np.array([0.0]), np.array([0.25]), _at_most(-0.24),
                         outward=InputRegion(np.array([0.0]), np.array([0.5]), _at_most(-0.24)))
    assert _split(_Wave(), Spec([region])).verdict != "UNSAT"
    region = InputRegion(np.array([0.0]), np.array([0.25]), _at_most(-0.24))
    assert _split(_Wave(), Spec([region])).verdict == "UNSAT"


class _Power(nn.Module):
    def forward(self, x):
        return torch.softmax(x, -1)


@pytest.mark.parametrize("net, size, reason", [
    (_Power(), 2, "Softmax"),
    (nn.Sequential(nn.Unflatten(1, (1, 21, 21)), nn.Conv2d(1, 1, 2), nn.Sigmoid(), nn.Flatten()), 441,
     "441 inputs change"),
], ids=["softmax", "many inputs"])
def test_what_it_does_not_take_is_named_and_the_next_method_runs(net, size, reason):
    outputs = net(torch.zeros(1, size)).numel()
    spec = Spec.from_box(np.zeros(size), np.ones(size), HalfSpace(np.eye(outputs)[:1], np.array([-1e6])))
    result = n2v.verify(net.double().eval(), spec, methods=("split", "falsify"))
    assert (result.stages[0].method, result.stages[0].outcome) == ("split", "unsupported")
    assert reason in result.stages[0].note and len(result.stages) == 2


def test_a_graph_with_other_values_proves_nothing(monkeypatch):
    lower = decide.lower_graph

    def wrong(*args):
        graph = lower(*args)
        graph.ops[-1].b = graph.ops[-1].b + 0.01
        return graph
    monkeypatch.setattr(decide, "lower_graph", wrong)
    result = _split(_Wave(), _box(_at_most(-0.2499)))
    assert result.verdict == "UNKNOWN" and "differ" in result.stages[0].note


def test_a_network_in_training_mode_is_refused():
    """The normalization of a batch is another function, and its stored numbers prove nothing about it."""
    net = nn.Sequential(nn.Unflatten(1, (1, 1, 2)), nn.BatchNorm2d(1), nn.Flatten()).double().train()
    spec = Spec.from_box(np.zeros(2), np.ones(2), HalfSpace(np.eye(2)[:1], np.array([-0.5])))
    with pytest.raises(n2v.UnsupportedError, match="training mode"):
        n2v.verify(net, spec, methods="split")


def test_inputs_that_only_rounding_moves_do_not_count_as_changing():
    """0.1 is no number of 32 bits, so the box of a proof is wider than the point there. The search over the graph is
    still the right one: only two inputs change, and only it finds counterexamples."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(600, 40), nn.ReLU(), nn.Linear(40, 1), nn.Sigmoid()).eval()
    lb, ub = np.full(600, 0.1), np.full(600, 0.1)
    lb[[3, 7]], ub[[3, 7]] = -1.0, 1.0
    axis = torch.linspace(-1, 1, 81)
    x = torch.full((81 * 81, 600), 0.1)
    x[:, [3, 7]] = torch.cartesian_prod(axis, axis)
    with torch.no_grad():
        y = net(x).ravel().double().numpy()
    room = y.max() - y.min()
    for limit, verdict in ((y.min() + 1e-3 * room, "SAT"), (y.min() - 0.05 * room, "UNSAT")):
        spec = n2v.Spec.from_box(lb, ub, n2v.HalfSpace(np.ones((1, 1)), np.array([limit])))
        result = n2v.verify(net, spec, methods="split", timeout=60, counterexample_box="input_type")
        assert result.verdict == verdict


@pytest.mark.parametrize("stride, extra, dilation", [(1, 1, 2), (2, 1, 1), (2, 2, 3)])
def test_a_transposed_convolution_with_any_output_padding_has_an_answer(stride, extra, dilation):
    """torch takes an output padding below the stride or the dilation. Its adjoint exists for the first only."""
    torch.manual_seed(0)
    first = nn.ConvTranspose2d(1, 1, 2, stride=stride, dilation=dilation, output_padding=extra)
    entries = first(torch.zeros(1, 1, 2, 2)).numel()
    net = nn.Sequential(nn.Unflatten(1, (1, 2, 2)), first, nn.ReLU(), nn.Flatten(), nn.Linear(entries, 1)).eval()
    unsafe = n2v.HalfSpace(np.array([[-1.0]]), np.array([-200.0]))
    result = n2v.verify(net, n2v.Spec([n2v.InputRegion(np.zeros(4), np.ones(4), unsafe)]), timeout=30)
    assert result.verdict == "UNSAT"


def test_a_slope_that_16_bits_round_is_not_split():
    """Next to numbers of 16 bits PyTorch takes the slope 0.1 in 32 bits on the processor and may take it in 16 bits on
    a graphics card. With one of the two, a point that the network reaches could be proved away."""
    net = nn.Sequential(nn.Linear(1, 1, bias=False), nn.LeakyReLU(0.1)).half()
    nn.init.ones_(net[0].weight)
    y = net(torch.tensor([[-5.0]]).half()).item()
    spec = n2v.Spec.from_box([-5.0], [-5.0], n2v.HalfSpace(np.array([[1.0]]), np.array([[y + 1e-4 * abs(y)]])))
    found = n2v.verify(net, spec, methods="split")
    assert found.verdict == "UNKNOWN" and "slope 0.1" in found.reason
    assert n2v.verify(net, spec).verdict == "SAT"


def test_a_split_with_one_part_as_the_output(tmp_path):
    """The network returns a tuple with one tensor. That is no case for the splits, and no exception either."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    nodes = [helper.make_node("MatMul", ["x", "w"], ["a"]), helper.make_node("Split", ["a", "s"], ["y"], axis=1)]
    given = [numpy_helper.from_array(np.eye(2), "w"), numpy_helper.from_array(np.array([2]), "s")]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.DOUBLE, (1, 2))],
                              [helper.make_tensor_value_info("y", TensorProto.DOUBLE, (1, 2))], given)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), tmp_path / "m.onnx")
    spec = n2v.Spec.from_box(np.zeros(2), np.ones(2), n2v.HalfSpace(np.array([[1.0, 0.0]]), np.array([[-1.0]])))
    found = n2v.verify(n2v.NeuralNetwork.from_onnx(str(tmp_path / "m.onnx")), spec)
    assert found.verdict in ("UNKNOWN", "UNSAT")
