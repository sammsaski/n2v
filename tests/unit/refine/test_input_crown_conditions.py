"""``verify_refine_input_crown`` with a list of unsafe regions.

One tree of input boxes serves the whole list: a box is bounded once, and it
is dropped only when every region of the list is out of reach there. The
answers are checked against exact minima (rational oracle) and against the
answers for each region alone.
"""

import itertools
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v.refine.crown_bounds as crown_bounds
from n2v.refine import verify_refine_input_crown
from n2v.refine.reach_relaxed import extract_layers
from n2v.refine.types import LinearSpec, Status
from n2v.sets.star import Star
from tests._oracles import rational as Q

# y = (|x|, -|x|, x) on [-1, 1]
_ABS = [([[1.0], [-1.0]], [0.0, 0.0]), ([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]], [0.0, 0.0, 0.0])]


def _module(layers):
    mods = []
    for W, b in layers:
        linear = nn.Linear(len(W[0]), len(W)).double()
        with torch.no_grad():
            linear.weight.copy_(torch.tensor(W, dtype=torch.float64))
            linear.bias.copy_(torch.tensor(b, dtype=torch.float64))
        mods += [linear, nn.ReLU()]
    return nn.Sequential(*mods[:-1])


def _box(n=1, r=1.0):
    return Star.from_bounds(-r * np.ones(n), r * np.ones(n))


def _at_least(entry, value, size=3):
    row = np.zeros(size)
    row[entry] = -1.0
    return LinearSpec([row], [-value])


def _between(low, high):
    """low <= |x| <= high"""
    return LinearSpec([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [-low, high])


@pytest.fixture
def waves(monkeypatch):
    """The boxes of every batch the driver bounds, as (lb, ub) pairs."""
    seen, real = [], crown_bounds.CrownBatch

    class Recording(real):
        def __init__(self, prepared, lb, ub, device="cpu"):
            super().__init__(prepared, lb, ub, device=device)
            seen.append(list(zip(np.array(lb), np.array(ub))))
    monkeypatch.setattr(crown_bounds, "CrownBatch", Recording)
    return seen


@pytest.mark.parametrize("specs, expected", [
    ([_at_least(0, 1.01), _at_least(2, 1.01)], Status.UNSAT),
    ([_at_least(0, 1.01), _at_least(2, 0.99)], Status.SAT),
    ([_at_least(2, 0.99), _at_least(0, 1.01)], Status.SAT),
    ([_between(0.8, 0.2), _at_least(0, 1.01)], Status.UNSAT),         # each row of the first is reached, both are not
    ([_at_least(0, 1.01), _between(0.8, 0.2)], Status.UNSAT),
    ([_between(0.8, 0.2), _at_least(0, 0.99)], Status.SAT),
    ([_between(0.8, 0.2), _between(0.7, 0.1), _at_least(1, 0.01)], Status.UNSAT),
    ([_between(0.8, 0.2), _between(0.4, 0.6), _at_least(1, 0.01)], Status.SAT),
])
def test_unsafe_when_one_region_of_the_list_is_reached(specs, expected):
    res = verify_refine_input_crown(_box(), _module(_ABS), specs, node_budget=5000)
    assert res.status is expected
    if expected is Status.SAT:
        x = float(res.counterexample_x[0])
        y = np.array([abs(x), -abs(x), x])
        assert -1.0 <= x <= 1.0 and any(spec.is_unsafe(y) for spec in specs)


def test_one_pass_serves_the_whole_list(waves):
    """Nine regions that the bounds of the whole box refute."""
    specs = [_at_least(k % 3, 3.0 + k) for k in range(9)]
    res = verify_refine_input_crown(_box(), _module(_ABS), specs)
    assert (res.status, res.nodes, len(waves)) == (Status.UNSAT, 1, 1)


def test_a_list_of_one_is_the_region_alone(waves):
    net, spec = _module(_ABS), _at_least(0, 1.01)
    alone = verify_refine_input_crown(_box(), net, spec)
    first, waves[:] = [list(w) for w in waves], []
    listed = verify_refine_input_crown(_box(), net, [spec])
    assert (listed.status, listed.nodes, listed.max_depth) == (alone.status, alone.nodes, alone.max_depth)
    np.testing.assert_equal(waves, first)


def _random_layers(rng):
    """Weights and biases that are multiples of 1/4, so that every exact value is a small fraction."""
    sizes = [2, 5, 5, 3]
    return [((rng.integers(-6, 7, size=(m, n)) / 4).tolist(), (rng.integers(-4, 5, size=m) / 4).tolist())
            for n, m in itertools.pairwise(sizes)]


def _minimum(layers, row):
    """The exact minimum of row * y over [-1, 1]^2."""
    pieces = Q.box([-1.0, -1.0], [1.0, 1.0])
    for k, (W, b) in enumerate(layers):
        pieces = Q.affine(pieces, W, b)
        if k < len(layers) - 1:
            pieces = Q.relu(pieces)
    return min(Q.dot(Q.vector(row), v) for p in pieces for v in p.image())


@pytest.mark.parametrize("seed", range(12))
def test_against_the_exact_minimum_of_every_region(seed):
    """Four regions row * y <= g on a random network. All of them end 1/16
    below the exact minimum of their row, or one of them ends 1/16 above it.
    The answer follows, for every place of that one in the list."""
    rng = np.random.default_rng(seed)
    layers = _random_layers(rng)
    net = _module(layers)
    rows = (rng.integers(-3, 4, size=(4, 3)) / 2).tolist()
    low = [_minimum(layers, row) for row in rows]
    safe = [LinearSpec([row], [float(m - Fraction(1, 16))]) for row, m in zip(rows, low)]
    assert verify_refine_input_crown(_box(2), net, safe, node_budget=200_000).status is Status.UNSAT
    for k, (row, m) in enumerate(zip(rows, low)):
        specs = list(safe)
        specs[k] = LinearSpec([row], [float(m + Fraction(1, 16))])
        res = verify_refine_input_crown(_box(2), net, specs, node_budget=200_000)
        assert res.status is Status.SAT, k
        with torch.no_grad():
            y = net(torch.as_tensor(res.counterexample_x)[None]).numpy()[0]
        assert specs[k].is_unsafe(y) and np.all(np.abs(res.counterexample_x) <= 1.0)


@pytest.mark.parametrize("seed", range(6))
def test_no_answer_unsat_while_one_region_is_open(seed):
    """One region touches the exact minimum of its row, which no box
    refutes. The search may end SAT or UNKNOWN."""
    rng = np.random.default_rng(100 + seed)
    layers = _random_layers(rng)
    rows = (rng.integers(-3, 4, size=(3, 3)) / 2).tolist()
    low = [_minimum(layers, row) for row in rows]
    for k in range(3):
        specs = [LinearSpec([row], [float(m if i == k else m - 1)]) for i, (row, m) in enumerate(zip(rows, low))]
        assert verify_refine_input_crown(_box(2), _module(layers), specs, node_budget=2000).status is not Status.UNSAT


def test_a_region_refuted_on_a_box_stays_refuted_on_its_parts(waves, monkeypatch):
    """|x| >= 3 is refuted on the whole box, 0.8 <= |x| <= 0.2 on its parts
    only. If the bounds of the parts lose the first one, it is not asked for
    again."""
    real, calls = crown_bounds.CrownBatch.margin_report, []

    def forgets(self, G, g, **kwargs):
        margin, vertices, smear = real(self, G, g, **kwargs)
        calls.append(margin.copy())
        if len(calls) > 1:
            margin[:, 0] = -1.0
        return margin, vertices, smear
    monkeypatch.setattr(crown_bounds.CrownBatch, "margin_report", forgets)
    res = verify_refine_input_crown(_box(), _module(_ABS), [_at_least(0, 3.0), _between(0.8, 0.2)], node_budget=500)
    assert calls[0][0, 0] > 0.0 and len(calls) > 1 and res.status is Status.UNSAT


@pytest.mark.parametrize("row_rule", ["argmax", "argmin"])
@pytest.mark.parametrize("seed", range(5))
def test_the_open_region_furthest_from_refuted_drives_the_split(seed, row_rule):
    """Regions with 1, 3 and 2 rows. The candidate and the scores of a box
    are those that this region gets when it is alone."""
    rng = np.random.default_rng(seed)
    net = _module(_random_layers(rng))
    specs = [LinearSpec(rng.normal(size=(m, 3)), rng.normal(size=m)) for m in (1, 3, 2)]
    lb = rng.uniform(-1.0, 0.0, size=(40, 2))
    bounds = crown_bounds.CrownBatch(crown_bounds.prepare_layers(extract_layers(net)), lb, lb + rng.uniform(0.1, 1.0, size=(40, 2)))
    alone = [bounds.margin_report(s.G, s.g, row_rule=row_rule) for s in specs]
    is_open = rng.random((40, 3)) < 0.6
    is_open[~is_open.any(axis=1), 0] = True
    margin, vertices, smear = bounds.margin_report(
        np.vstack([s.G for s in specs]), np.concatenate([s.g for s in specs]), row_rule=row_rule,
        spec_of_row=np.array([0, 1, 1, 1, 2, 2]), open_specs=is_open)
    np.testing.assert_allclose(margin, np.hstack([a[0] for a in alone]), rtol=1e-12, atol=1e-12)
    chosen = np.argmin(np.where(is_open, np.column_stack([a[0].max(axis=1) for a in alone]), np.inf), axis=1)
    assert len(set(chosen)) == 3
    for box, s in enumerate(chosen):
        np.testing.assert_array_equal(vertices[box], alone[s][1][box])
        np.testing.assert_allclose(smear[box], alone[s][2][box], rtol=1e-12)


def test_a_region_without_rows_is_refused():
    """It holds every output. Its rows would be missing from the stack, and
    the answer for its neighbour would count for it."""
    everything = LinearSpec(np.zeros((0, 3)), [])
    for spec in (everything, [everything, _at_least(0, 3.0)], [_at_least(0, 3.0), everything]):
        with pytest.raises(ValueError, match="without a row"):
            verify_refine_input_crown(_box(), _module(_ABS), spec)


@pytest.mark.parametrize("specs", [[], [None], [_at_least(0, 1.0), "y >= 1"]])
def test_a_list_that_holds_no_regions_is_refused(specs):
    with pytest.raises(TypeError, match="non-empty list"):
        verify_refine_input_crown(_box(), _module(_ABS), specs)
