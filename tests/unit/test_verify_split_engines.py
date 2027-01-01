"""n2v.verify with the method 'split' where halving the inputs is hopeless or slow: images, by splits of the ReLUs of a
network with convolutions and sums, and loops with a quadratic function, by the signs of all ReLUs.

Every property has a known answer, so one that a known output violates must never be UNSAT.
"""

import time

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v
from n2v import HalfSpace, InputRegion, Spec, _budget
from n2v._budget import TimeIsUp, time_limit
from n2v.nn import conv_bounds
from n2v.nn.split_search import improve
from n2v.refine import decide, sign_regions

SIDE = 21                       # 441 inputs, more than splits of the inputs take


class _MeanHat(nn.Module):
    """hat(mean of the image), with hat(m) = relu(m + 1/2) - 2 relu(m) + relu(m - 1/2). Its largest value is 1/2 at
    m = 0, and one triangle per ReLU gives 3/4 on [-1, 1]. With ``around`` two equal convolutions are added."""

    def __init__(self, around=False):
        super().__init__()
        self.conv, self.out, self.around = nn.Conv2d(1, 3, SIDE), nn.Linear(3, 1), around
        self.beside = nn.Conv2d(1, 3, SIDE)
        with torch.no_grad():
            for conv in (self.conv, self.beside):
                conv.weight[:] = 1 / SIDE ** 2
                conv.bias[:] = torch.tensor([0.5, 0.0, -0.5])
            self.out.weight[:] = torch.tensor([[1.0, -2.0, 1.0]])
            self.out.bias[:] = 0.0

    def forward(self, x):
        h = self.conv(x)
        if self.around:
            h = 0.5 * h + 0.5 * self.beside(x)
        return self.out(torch.flatten(F.relu(h), 1))


def _hat(around=False):
    return _MeanHat(around).double().eval()


def _above(limit):
    return HalfSpace(np.array([[-1.0]]), np.array([-limit]))


def _image(unsafe, low=-1.0, high=1.0):
    return InputRegion(np.full(SIDE ** 2, low), np.full(SIDE ** 2, high), unsafe)


def _split(net, *regions, **options):
    return n2v.verify(n2v.NeuralNetwork(net, input_size=(1, SIDE, SIDE)), Spec(list(regions)), methods="split",
                      **options)


@pytest.mark.parametrize("around", [False, True])
def test_an_image_network_is_proved_by_splits_of_its_relus(around):
    net = _hat(around)
    region = _image(_above(0.6))
    assert n2v.verify(n2v.NeuralNetwork(net, input_size=(1, SIDE, SIDE)), Spec([region]),
                      methods="approx").verdict == "UNKNOWN"
    result = _split(net, region, timeout=20.0)
    assert result.verdict == "UNSAT", result.stages
    assert [(stage.method, stage.outcome) for stage in result.stages] == [("split", "UNSAT")]


@pytest.mark.parametrize("around", [False, True])
def test_a_property_that_an_image_violates_is_not_proved(around):
    result = _split(_hat(around), _image(_above(0.499)), timeout=2.0)
    assert result.verdict == "UNKNOWN" and result.stages[0].note == "1 of 1 regions not proved"


def test_every_region_of_an_image_network_must_be_proved():
    result = _split(_hat(), _image(_above(0.6)), _image(_above(0.3), 0.0, 0.4), _image(_above(0.3), 0.3, 1.0),
                    timeout=60.0)
    assert result.verdict == "UNKNOWN" and result.stages[0].note == "1 of 3 regions not proved"


@pytest.mark.parametrize("groups, verdict", [
    ([[_above(0.6), _above(0.7)]], "UNSAT"), ([[_above(0.6), _above(0.4)]], "UNKNOWN"),
    ([[_above(0.4)], [_above(0.6)]], "UNSAT"), ([[_above(0.4)], [_above(0.3)]], "UNKNOWN")])
def test_groups_and_choices_of_an_image_property(groups, verdict):
    result = _split(_hat(), _image([{"Hg": group} for group in groups]), timeout=2.0 if verdict == "UNKNOWN" else 20.0)
    assert result.verdict == verdict


def test_a_file_with_convolutions(tmp_path):
    path = str(tmp_path / "m.onnx")
    torch.onnx.export(_MeanHat().eval(), (torch.zeros(1, 1, SIDE, SIDE),), path, opset_version=17, dynamo=False)
    for limit, verdict in ((0.6, "UNSAT"), (0.499, "UNKNOWN")):
        assert n2v.verify(path, Spec([_image(_above(limit))]), methods="split",
                          timeout=2.0 if verdict == "UNKNOWN" else 20.0).verdict == verdict


def test_the_image_engine_stops_when_the_time_is_over():
    """Its first bounds of all layers take longer than the limit, and they are no search with rounds."""
    torch.manual_seed(0)
    layers = []
    for size in (1, 24, 24, 24):
        layers += [nn.Conv2d(size, 24, 3, padding=1), nn.ReLU()]
    net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(24 * SIDE ** 2, 1)).eval()
    began = time.monotonic()
    result = _split(net, _image(_above(1e6), -0.5, 0.5), timeout=1.0)
    assert result.verdict == "UNKNOWN" and result.stages[0].outcome == "timeout", result.stages
    assert time.monotonic() - began < 4.0


def test_with_few_inputs_the_graph_keeps_all_its_time(monkeypatch):
    """Halving up to eight inputs always converges, so no other search may take time from it."""
    monkeypatch.setattr(conv_bounds.Search, "prove", lambda *a, **k: pytest.fail("not for so few inputs"))
    given = []
    whole = decide.verify_regions

    def regions(net, some, seconds, **options):
        given.append(options.get("trial"))
        return whole(net, some, seconds, **options)
    monkeypatch.setattr("n2v._api.verify.verify_regions", regions)
    torch.manual_seed(1)
    net = nn.Sequential(nn.Conv2d(1, 4, 2), nn.ReLU(), nn.Flatten(), nn.Linear(4, 1)).double().eval()
    spec = Spec.from_box(-np.ones(4), np.ones(4), _above(100.0))
    assert n2v.verify(n2v.NeuralNetwork(net, input_size=(1, 2, 2)), spec, methods="split").verdict == "UNSAT"
    assert given == [None]


def test_a_network_that_no_search_takes_is_unsupported():
    net = nn.Sequential(nn.Conv2d(1, 2, SIDE), nn.Sigmoid(), nn.Flatten(), nn.Linear(2, 1)).double().eval()
    result = _split(net, _image(_above(100.0)))
    assert result.verdict == "UNKNOWN" and result.stages[0].outcome == "unsupported"
    assert "441 inputs change" in result.stages[0].note and "sigmoid" in result.stages[0].note


class _Loop(nn.Module):
    """x -> (V(x), V(next) - V(x), next) with V(x) = |x|^2 and next = 0.6 x + 0.05 relu(x + 0.1)."""

    def __init__(self):
        super().__init__()
        self.keep, self.act = nn.Linear(3, 3, bias=False), nn.Linear(3, 3)
        with torch.no_grad():
            self.keep.weight[:], self.act.weight[:], self.act.bias[:] = 0.6 * torch.eye(3), torch.eye(3), 0.1

    def forward(self, x):
        after = self.keep(x) + 0.05 * F.relu(self.act(x))
        V, W = (x * x).sum(1, keepdim=True), (after * after).sum(1, keepdim=True)
        return torch.cat([V, W - V, after], 1)


def _inside(rho, output, limit):
    """Unsafe: V(x) <= rho, and the output is at least the limit."""
    first, second = np.zeros((1, 5)), np.zeros((1, 5))
    first[0, 0], second[0, output] = 1.0, -1.0
    return [{"Hg": [HalfSpace(first, np.array([rho]))]}, {"Hg": [HalfSpace(second, np.array([-limit]))]}]


def _loop(limit, output=2, rho=0.5, box=9.0, **options):
    """The first entry of the next state is at most 0.65 sqrt(rho) + 0.005 = 0.4646 in the ellipsoid."""
    return n2v.verify(_Loop().double().eval(), Spec.from_box(-np.full(3, box), np.full(3, box), _inside(
        rho, output, limit)), methods="split", **options)


@pytest.fixture
def signs_only(monkeypatch):
    """The splits over the graph prove nothing, so that the signs decide."""
    def nothing(net, regions, seconds, **options):
        return type("Found", (), dict(status=[decide.Status.UNKNOWN] * len(regions), points=[None] * len(regions)))
    monkeypatch.setattr("n2v._api.verify.verify_regions", nothing)


def test_the_signs_of_the_relus_prove_a_property_in_an_ellipsoid(signs_only):
    assert _loop(0.47, timeout=20.0).verdict == "UNSAT"


@pytest.mark.parametrize("limit", [0.464, 0.3])
def test_a_property_that_a_state_violates_is_not_proved(signs_only, limit):
    result = _loop(limit, timeout=5.0)
    assert result.verdict == "UNKNOWN" and result.stages[0].note == "1 of 1 regions not proved"


def test_a_property_without_an_ellipsoid_is_left_to_the_other_searches(monkeypatch, signs_only):
    """There the signs have nothing to say, and the note stays that of an open region."""
    asked = []
    whole = sign_regions.prove_by_signs
    monkeypatch.setattr(decide, "prove_by_signs", lambda *a: asked.append(whole(*a)) or asked[-1])
    spec = Spec.from_box(-np.ones(3), np.ones(3), HalfSpace(-np.eye(1, 5, 2), np.array([-100.0])))
    result = n2v.verify(_Loop().double().eval(), spec, methods="split", timeout=5.0)
    assert asked == [None] and result.verdict == "UNKNOWN"


def test_the_signs_are_asked_only_when_the_graph_left_something_open(monkeypatch):
    """Before that a call without time only asks whether the property has the right form."""
    given = []
    whole = sign_regions.prove_by_signs
    monkeypatch.setattr(decide, "prove_by_signs", lambda *a: given.append(a[-1]) or whole(*a))
    assert _loop(5.0, box=1.0, timeout=20.0).verdict == "UNSAT"
    assert given == [0.0]


@pytest.mark.parametrize("most, asked", [(1, True), (0, False)])
def test_the_signs_are_not_asked_about_too_many_choices(monkeypatch, most, asked):
    """Every choice of one row from each alternative is a question of its own."""
    calls = []
    monkeypatch.setattr(decide, "GRAPH_CHOICES", most)
    monkeypatch.setattr(decide, "prove_by_signs", lambda *a: calls.append(a))
    row = [[HalfSpace(np.ones((1, 2)), np.zeros(1))]]
    assert decide.prove_in_ellipsoid(type("Net", (), dict(plain=None)), np.zeros(2), np.ones(2), row, 1.0) is None
    assert bool(calls) is asked


def test_the_graph_gets_two_seconds_before_the_signs_and_the_rest_behind_them(monkeypatch):
    given, real = [], decide.prove_in_ellipsoid

    def signs(net, lb, ub, groups, seconds):
        if not seconds:                             # the question whether they take this property
            return real(net, lb, ub, groups, seconds)
        given.append(seconds)
        return "UNKNOWN", None

    def nothing(net, regions, seconds, **options):
        given.append(seconds)
        return type("Found", (), dict(status=[decide.Status.UNKNOWN] * len(regions), points=[None] * len(regions)))
    monkeypatch.setattr("n2v._api.verify.verify_regions", nothing)
    monkeypatch.setattr(decide, "prove_in_ellipsoid", signs)
    assert _loop(0.464, timeout=100.0).verdict == "UNKNOWN"
    first, second, third = given
    assert first <= decide.GRAPH_EASY == 2.0 and 30.0 < second <= decide.SIGNS_SHARE * 100.0 == 40.0
    assert 80.0 < third <= 100.0


def test_the_ascent_of_the_image_engine_looks_at_the_clock(monkeypatch):
    """Its steps work with a small system and never go through the layers. The clock counts how often it is read."""
    readings, steps = iter(range(10000)), []
    monkeypatch.setattr(_budget, "_clock", lambda: float(next(readings)))

    def value(s, a, b):
        steps.append(1)
        return (a - 2.0).sum(1)
    s = torch.zeros(1, 2, dtype=torch.float64)
    with pytest.raises(TimeIsUp), time_limit(5.0):
        improve(value, s, s, s, 100)
    assert len(steps) == 4


def test_a_pass_through_the_layers_looks_at_the_clock(monkeypatch):
    """A large network needs seconds for one pass, and the ascent looks only between them."""
    looks = []
    monkeypatch.setattr(conv_bounds, "check_time", lambda: looks.append(1))
    assert _split(_hat(), _image(_above(1e6))).verdict == "UNSAT"
    assert len(looks) > 4
