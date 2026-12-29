"""n2v.verify with the method 'split': proofs by splits of the inputs and of the ReLU phases.

Every network has a known range, so a property that a known output violates must never be UNSAT.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v
from n2v import HalfSpace, InputRegion, Spec
from n2v.refine import decide


def _hat(dtype=torch.float64):
    """y = relu(x + 1/2) - 2 relu(x) + relu(x - 1/2): 1/2 at 0, and 0 outside [-1/2, 1/2]. One triangle per ReLU
    gives at most 3/4."""
    net = nn.Sequential(nn.Linear(1, 3), nn.ReLU(), nn.Linear(3, 1)).to(dtype).eval()
    with torch.no_grad():
        net[0].weight[:] = torch.ones(3, 1)
        net[0].bias[:] = torch.tensor([0.5, 0.0, -0.5])
        net[2].weight[:] = torch.tensor([[1.0, -2.0, 1.0]])
        net[2].bias[:] = 0.0
    return net


def _at_least(limit):
    return HalfSpace(np.array([[-1.0]]), np.array([-limit]))


def _at_most(limit):
    return HalfSpace(np.array([[1.0]]), np.array([limit]))


def _box(unsafe, low=-1.0, high=1.0):
    return Spec.from_box([low], [high], unsafe)


def _all_of(*groups):
    """The unsafe set of the outputs that lie in a HalfSpace of every group."""
    return [{"Hg": group} for group in groups]


def _split(net, spec, **options):
    return n2v.verify(net, spec, methods="split", **options)


def test_it_proves_what_one_relaxation_does_not():
    spec = _box(_at_least(0.6))
    assert n2v.verify(_hat(), spec, methods="approx").verdict == "UNKNOWN"
    result = _split(_hat(), spec)
    assert result.verdict == "UNSAT"
    assert [(stage.method, stage.outcome) for stage in result.stages] == [("split", "UNSAT")]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_a_counterexample_is_an_input_of_the_box_that_the_model_confirms(dtype):
    net = _hat(dtype)
    result = _split(net, _box(_at_least(0.45)))
    assert result.verdict == "SAT"
    x, y = result.counterexample.x, result.counterexample.y
    assert -1.0 <= x[0] <= 1.0 and y[0] >= 0.45
    with torch.no_grad():
        assert net(torch.tensor(x, dtype=dtype).reshape(1, 1)).item() == y[0]


@pytest.mark.parametrize("unsafe, verdict", [
    ([_at_least(0.6), _at_most(-0.1)], "UNSAT"),                        # one or the other, both out of reach
    ([_at_least(0.6), _at_least(0.4)], "SAT"),                          # the second is reached
    (_all_of([_at_least(0.4)], [_at_most(0.1)]), "UNSAT"),            # each is reached, never both at once
    (_all_of([_at_least(0.4)], [_at_most(0.45)]), "SAT"),
    (_all_of([_at_least(0.4), _at_least(0.6)], [_at_most(0.1), _at_most(-0.1)]), "UNSAT"),
    (_all_of([_at_least(0.6), _at_least(0.4)], [_at_most(-0.1), _at_most(0.45)]), "SAT"),
])
def test_groups_are_met_together_and_half_spaces_one_by_one(unsafe, verdict):
    assert _split(_hat(), _box(unsafe)).verdict == verdict


@pytest.mark.parametrize("reached", [None, 0, 1, 2])
def test_every_region_must_be_proved(reached):
    regions = [InputRegion(np.array([low]), np.array([high]), _at_least(0.3 if k == reached else 0.6))
               for k, (low, high) in enumerate([(-1.0, 0.0), (-0.5, 0.5), (0.0, 1.0)])]
    result = _split(_hat(), Spec(regions))
    assert result.verdict == ("UNSAT" if reached is None else "SAT")
    if reached is not None:
        assert result.counterexample.region == reached


def test_the_proof_box_holds_the_inputs_of_a_float32_network():
    """float32(-0.3) lies below -0.3, and the hat is larger at 0.3 than there."""
    outside, inside = 0.5 - float(np.float32(0.3)), 0.5 - 0.3
    assert outside < inside
    spec = Spec.from_box([-0.3], [-0.2], _at_most((outside + inside) / 2))
    assert _split(_hat(torch.float32), spec).verdict == "UNKNOWN"
    assert _split(_hat(torch.float32), spec, proof_box="as_written").verdict == "UNSAT"
    assert _split(_hat(torch.float32), spec, counterexample_box="input_type").verdict == "SAT"


def test_a_proof_reads_the_outward_numbers_of_a_region():
    """`outward` holds the decimals of a text where the nearest float64 lies inside."""
    def region(limit, end, outward=None):
        return InputRegion(np.array([0.2]), np.array([end]), _at_most(limit), outward=outward)
    assert _split(_hat(), Spec([region(0.1, 0.3)])).verdict == "UNSAT"                   # 0.2 at 0.3
    assert _split(_hat(), Spec([region(0.1, 0.3, region(0.1, 0.45))])).verdict != "UNSAT"          # 0.05 at 0.45
    assert _split(_hat(), Spec([region(0.1, 0.3, region(0.25, 0.3))])).verdict != "UNSAT"


def test_a_candidate_that_the_model_does_not_confirm_decides_nothing(monkeypatch):
    monkeypatch.setattr(decide, "split_inputs", lambda *args, **kwargs: ("SAT", np.array([0.9])))
    monkeypatch.setattr(decide, "split_phases", lambda *args, **kwargs: ("SAT", np.array([2.0])))
    result = _split(_hat(), _box(_at_least(0.45)))
    assert result.verdict == "UNKNOWN" and result.counterexample is None


@pytest.mark.parametrize("sign, verdicts", [(">", ("UNSAT", "UNKNOWN")), (">=", ("SAT",))])
def test_a_strict_comparison_is_not_met_at_its_end(tmp_path, sign, verdicts):
    """The hat is exactly 1/2 at 0, so an output above 1/2 does not exist. The searches see the closed set."""
    (tmp_path / "p.vnnlib").write_text("(declare-const X_0 Real)(declare-const Y_0 Real)(assert (>= X_0 0.0))"
                                       f"(assert (<= X_0 1.0))(assert ({sign} Y_0 0.5))")
    assert _split(_hat(), str(tmp_path / "p.vnnlib"), timeout=2.0).verdict in verdicts


def test_a_strict_bound_of_an_input_is_not_met_at_its_end(tmp_path):
    """The hat reaches 1/2 at 0 only, and the text leaves 0 out."""
    (tmp_path / "p.vnnlib").write_text("(declare-const X_0 Real)(declare-const Y_0 Real)(assert (> X_0 0.0))"
                                       "(assert (<= X_0 1.0))(assert (>= Y_0 0.5))")
    assert _split(_hat(), str(tmp_path / "p.vnnlib"), timeout=2.0).verdict != "SAT"


def test_a_region_without_an_answer_keeps_the_property_open():
    """The first and the last region are proved. In the middle one the output is 1/2 at 0, and 1/2 is not unsafe."""
    above_half = HalfSpace(np.array([[-1.0]]), np.array([-0.5]), strict=[True])
    regions = [InputRegion(np.array([-1.0]), np.array([1.0]), unsafe)
               for unsafe in (_at_least(0.6), above_half, _at_least(0.7))]
    result = _split(_hat(), Spec(regions), timeout=5.0)
    assert result.verdict == "UNKNOWN" and result.stages[0].note == "1 of 3 regions not proved"


def _chain(*layers):
    torch.manual_seed(2)
    return nn.Sequential(*[layer if isinstance(layer, nn.Module) else nn.Linear(*layer) for layer in layers]).double()


@pytest.mark.parametrize("net", [
    _chain((2, 4), nn.ReLU(), (4, 3), nn.ReLU()), _chain((2, 4), nn.ReLU()), _chain((2, 3)), _chain((2, 4), (4, 3)),
    _chain(nn.ReLU(), (2, 4), nn.ReLU(), (4, 3)), _chain(nn.ReLU()), _chain((2, 4), nn.ReLU(), nn.ReLU(), (4, 3)),
], ids=["relu at the end", "one layer and relu", "one linear layer", "no relu", "relu at the start", "only relu",
        "two relus in a row"])
def test_chains_of_every_shape(net):
    """The largest entry of the output decides, taken over a grid that holds the corners of the box."""
    net = net.eval()
    grid = torch.cartesian_prod(*[torch.linspace(-1, 1, 41, dtype=torch.float64)] * 2)
    with torch.no_grad():
        y = net(grid)
    size = y.shape[1]
    for limit, verdict in ((y.max().item() + 0.5, "UNSAT"), (y.max().item() - 1e-3, "SAT")):
        unsafe = [HalfSpace(-np.eye(size)[k:k + 1], np.array([-limit])) for k in range(size)]
        assert _split(net, Spec.from_box(-np.ones(2), np.ones(2), unsafe), timeout=20.0).verdict == verdict


class _Functional(nn.Module):
    """The hat with calls in place of layers, on an input with four axes."""

    def __init__(self):
        super().__init__()
        self.net = _hat()

    def forward(self, x):
        return self.net[2](F.relu(self.net[0](torch.flatten(x, 1))))


@pytest.mark.parametrize("net", [_hat(), nn.Sequential(nn.Flatten(), nn.Sequential(*_hat())), _Functional(),
                                 n2v.NeuralNetwork(_Functional(), input_size=(1, 1, 1))],
                         ids=["layers", "nested", "calls", "four axes"])
def test_pytorch_models(net):
    assert _split(net, _box(_at_least(0.6))).verdict == "UNSAT"
    assert _split(net, _box(_at_least(0.45))).verdict == "SAT"


@pytest.mark.parametrize("shape", [(1, 1), (1, 1, 1, 1), (1,)], ids=str)
def test_onnx_files(tmp_path, shape):
    model = nn.Sequential(nn.Flatten(), *_hat(torch.float32)) if len(shape) > 2 else _hat(torch.float32)
    torch.onnx.export(model, (torch.zeros(shape),), str(tmp_path / "m.onnx"), opset_version=17, dynamo=False)
    assert _split(str(tmp_path / "m.onnx"), _box(_at_least(0.6))).verdict == "UNSAT"
    assert _split(str(tmp_path / "m.onnx"), _box(_at_least(0.45))).verdict == "SAT"


@pytest.mark.parametrize("net, size", [
    (nn.Sequential(nn.Linear(1, 2), nn.Tanh(), nn.Linear(2, 1)), 1),
    (nn.Sequential(nn.Unflatten(1, (1, 2, 2)), nn.Conv2d(1, 1, 2), nn.ReLU(), nn.Flatten()), 4),
], ids=["tanh", "convolution"])
def test_another_network_is_unsupported_and_the_next_method_runs(net, size):
    spec = Spec.from_box(np.zeros(size), np.ones(size), _at_least(1e6))
    result = n2v.verify(net.double().eval(), spec, methods=("split", "falsify"))
    assert [(stage.method, stage.outcome) for stage in result.stages][0] == ("split", "unsupported")
    assert "Linear and ReLU" in result.stages[0].note and len(result.stages) == 2


def test_a_property_with_another_number_of_inputs_is_a_mistake(tmp_path):
    path = str(tmp_path / "m.onnx")
    torch.onnx.export(_hat(torch.float32), (torch.zeros(1, 1),), path, opset_version=17, dynamo=False)
    with pytest.raises(ValueError, match="2 entries"):
        _split(path, Spec.from_box([0.0, 0.0], [1.0, 1.0], _at_least(0.6)))


def test_a_property_of_another_form_is_unsupported(tmp_path):
    (tmp_path / "p.vnnlib").write_text("""(declare-const X_0 Real)(declare-const Y_0 Real)
(assert (>= X_0 0.0))(assert (<= X_0 1.0))(assert (>= (* Y_0 Y_0) 4.0))""")
    result = _split(_hat(), str(tmp_path / "p.vnnlib"))
    assert result.verdict == "UNKNOWN" and result.stages[0].outcome == "unsupported"


def _record(monkeypatch, outcome):
    """Replace both searches, and return the list of (search, lower end of the box, seconds) of their calls."""
    calls = []

    def search(name):
        def run(chain, box, groups, seconds):
            calls.append((name, float(box.bounds()[0][0]), seconds))
            return outcome, None
        return run
    monkeypatch.setattr(decide, "split_inputs", search("inputs"))
    monkeypatch.setattr(decide, "split_phases", search("phases"))
    return calls


def _regions(*lows):
    return Spec([InputRegion(np.array([low]), np.array([low + 1.0]), _at_least(0.6)) for low in lows])


def test_the_limit_of_the_call_is_the_time_of_the_searches(monkeypatch):
    """Two regions, two searches: each open region gets an equal share, and the last search all that is left."""
    calls = _record(monkeypatch, "UNKNOWN")
    result = _split(_hat(), _regions(-1.0, 0.0), timeout=100.0)
    assert result.verdict == "UNKNOWN" and result.stages[0].note == "2 of 2 regions not proved"
    assert [name for name, _, _ in calls] == ["phases", "phases", "inputs", "inputs"]
    given = [seconds for _, _, seconds in calls]
    assert 38.0 < given[0] <= 40.0 < given[1] <= 80.0          # one hidden layer: 80 % for the phases
    assert 48.0 < given[2] <= 50.0 and 98.0 < given[3] <= 100.0


def test_without_a_limit_the_method_has_its_own(monkeypatch):
    calls = _record(monkeypatch, "UNKNOWN")
    result = _split(_hat(), _regions(-1.0))
    assert result.verdict == "UNKNOWN" and "in 60 s" in result.stages[0].note
    assert 47.0 < calls[0][2] <= 48.0 and 58.0 < calls[1][2] <= 60.0


def test_both_engines_stop_when_the_time_of_the_method_is_over(monkeypatch):
    """A network with 120 ReLUs whose largest output lies just below the limit. No time limit is given."""
    monkeypatch.setattr("n2v._api.verify._SPLIT_SECONDS", 1.0)
    torch.manual_seed(0)
    layers = [nn.Linear(8, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(), nn.Linear(40, 1)]
    net = nn.Sequential(*layers).double().eval()
    with torch.no_grad():
        top = net(2 * torch.rand(20000, 8, dtype=torch.float64) - 1).max().item()
    result = _split(net, Spec.from_box(-np.ones(8), np.ones(8), _at_least(top + 0.15)))
    assert result.verdict == "UNKNOWN" and "in 1 s" in result.stages[0].note
    assert 0.9 < result.stages[0].seconds < 5.0


def test_the_first_search_sees_every_region(monkeypatch):
    calls = _record(monkeypatch, "UNSAT")
    assert _split(_hat(), _regions(-1.0, -0.5, 0.0, 0.5)).verdict == "UNSAT"
    assert [(name, round(low, 6)) for name, low, _ in calls] == [("phases", low) for low in (-1.0, -0.5, 0.0, 0.5)]


def test_time_that_is_over_is_a_timeout(monkeypatch):
    import time
    monkeypatch.setattr(decide, "split_inputs", lambda *args: (time.sleep(0.06), ("UNKNOWN", None))[1])
    monkeypatch.setattr(decide, "split_phases", lambda *args: (time.sleep(0.06), ("UNKNOWN", None))[1])
    result = _split(_hat(), _box(_at_least(0.6)), timeout=0.1)
    assert result.verdict == "UNKNOWN" and result.stages[-1].outcome == "timeout"


def test_it_agrees_with_the_exact_method_on_random_networks():
    """Thresholds just inside and just outside the exact range of each output."""
    for seed in range(12):
        torch.manual_seed(seed)
        sizes = [2, 6, 5, 2] if seed % 2 else [2, 8, 2]
        layers = [layer for n, m in zip(sizes[:-1], sizes[1:]) for layer in (nn.Linear(n, m), nn.ReLU())][:-1]
        net = nn.Sequential(*layers).double().eval()
        sets = n2v.reach(net, n2v.Star.from_bounds(-np.ones((2, 1)), np.ones((2, 1))), "exact")
        top = max(star.bounds()[1].max() for star in sets)
        row = np.eye(2)
        for limit, verdict in ((top + 1e-3, "UNSAT"), (top - 1e-3, "SAT")):
            unsafe = [HalfSpace(-row[k:k + 1], np.array([-limit])) for k in range(2)]
            assert _split(net, Spec.from_box(-np.ones(2), np.ones(2), unsafe)).verdict == verdict, (seed, limit)
