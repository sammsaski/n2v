"""
Soundness of the search by ReLU phases (``n2v.refine.verify_refine_phases``).

Promises checked:

* UNSAT only when no point of the input box has its output in the closed
  unsafe region. Reference: every activation pattern of a small network, one
  LP each, and the outputs of many points.
* SAT only with a point of the box whose output lies in the region.
* UNKNOWN when a budget runs out, or when a bound has no certificate.
* A region of several rows, and a list of regions.
"""

import itertools

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.optimize import linprog

from n2v.refine import LinearSpec, RefineResult, Status, phase_split, verify_refine_phases
from n2v.sets.star import Star


def _net(rng, sizes):
    layers = []
    for n, m in zip(sizes[:-1], sizes[1:]):
        layer = nn.Linear(n, m, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.copy_(torch.as_tensor(rng.normal(size=(m, n))))
            layer.bias.copy_(torch.as_tensor(0.5 * rng.normal(size=m)))
        layers += [layer, nn.ReLU()]
    return nn.Sequential(*layers[:-1]).eval()


def _run(net, x):
    with torch.no_grad():
        return net(torch.as_tensor(x)).numpy()


def _reaches(net, lb, ub, G, g):
    """Whether an output of the box satisfies G y <= g: one LP per pattern."""
    linear = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in net if isinstance(m, nn.Linear)]
    hidden = [b.size for _, b in linear[:-1]]
    for bits in itertools.product((0.0, 1.0), repeat=sum(hidden)):
        W, c, rows, rhs, at = np.eye(lb.size), np.zeros(lb.size), [], [], 0
        for weight, bias in linear[:-1]:
            W, c = weight @ W, weight @ c + bias
            on = np.array(bits[at:at + bias.size])
            at += bias.size
            rows.append((1 - 2 * on)[:, None] * W)          # W x + c <= 0 when off, >= 0 when on
            rhs.append((2 * on - 1) * c)
            W, c = on[:, None] * W, on * c
        W, c = linear[-1][0] @ W, linear[-1][0] @ c + linear[-1][1]
        if linprog(np.zeros(lb.size), np.vstack(rows + [G @ W]), np.concatenate(rhs + [g - G @ c]),
                   bounds=list(zip(lb, ub))).status == 0:
            return True
    return False


def _box(lb, ub):
    return Star.from_bounds(np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64))


def _check(net, lb, ub, spec, result):
    regions = spec if isinstance(spec, list) else [spec]
    if result.status is Status.SAT:
        x = result.counterexample_x
        assert (x >= lb).all() and (x <= ub).all()
        y = _run(net, x[None])[0]
        assert any((r.G @ y <= r.g).all() for r in regions)


@pytest.mark.parametrize("sizes", [(2, 6, 1), (3, 7, 2), (2, 4, 4, 2), (3, 3, 3, 3, 1)])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("small_tree", [0, 3, 10**9])
def test_decides_as_the_enumeration_of_all_patterns(monkeypatch, sizes, seed, small_tree):
    """With smaller triangles from the start, after three nodes, and never."""
    monkeypatch.setattr(phase_split, "_SMALL_TREE", small_tree)
    rng = np.random.default_rng(100 * seed + sum(sizes))
    net, n = _net(rng, sizes), sizes[0]
    lb, ub = -rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)
    G = rng.normal(size=(1 + seed % 2, sizes[-1]))
    out = _run(net, rng.uniform(lb, ub, (4000, n))) @ G.T
    spread = out.max(axis=0) - out.min(axis=0)
    seen = set()
    for shift in (-0.3, -0.02, -0.001, 0.001, 0.1):
        spec = LinearSpec(G, out.min(axis=0) + shift * spread)
        result = verify_refine_phases(_box(lb, ub), net, spec)
        _check(net, lb, ub, spec, result)
        assert result.status is (Status.SAT if _reaches(net, lb, ub, spec.G, spec.g) else Status.UNSAT)
        seen.add(result.status)
    assert len(seen) == 2 or G.shape[0] > 1


@pytest.mark.parametrize("sizes", [(3, 8, 2), (2, 5, 5, 1)])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_every_unsafe_input_lies_in_the_node_of_its_phases(sizes, seed, rounds):
    """Whatever neurons are split: the point of an unsafe input satisfies all
    rows of the node whose phases are those of the input."""
    rng = np.random.default_rng(seed)
    net, n = _net(rng, sizes), sizes[0]
    star, crossing = phase_split._relaxed(_box(-np.ones(n), np.ones(n)), phase_split.extract_layers(net), 100)
    inputs, G = rng.uniform(-1, 1, (3000, n)), rng.normal(size=(2, sizes[-1]))
    values = _run(net, inputs) @ G.T
    spec = LinearSpec(G, np.array([np.quantile(values[:, 0], 0.1), np.quantile(values[:, 1], 0.95)]))
    unsafe = inputs[(values <= spec.g).all(axis=1)]
    assert len(unsafe) > 20
    program = phase_split._Program(star, crossing, spec)
    m = crossing.column.size
    assert m > 3
    wide = (program.high - program.low).sum()
    for _ in range(rounds):
        assert not program.tighten(np.inf)
    assert ((program.high - program.low).sum() < 0.95 * wide) == (rounds > 0)
    for point in unsafe:
        x = np.concatenate([point, np.zeros(m)])
        for i in range(m):
            x[crossing.column[i]] = max(0.0, crossing.center[i] + crossing.generators[i] @ x)
        z = crossing.center + crossing.generators @ x
        assert (z >= program.low - 1e-12).all() and (z <= program.high + 1e-12).all()
        phases = np.where(z > 0, 1, -1) * rng.integers(0, 2, m)
        upper, b = program.limits(phases)
        assert (program.A @ x <= b + 1e-12).all() and (x <= upper).all() and (x >= program.lower).all()
        y = _run(net, x[None, :n])[0]
        assert np.allclose(star.V[:, 0] + star.V[:, 1:] @ x, y, atol=1e-10)


def test_an_unreachable_region_is_noticed_by_the_triangles():
    net, box, spec = _hard()
    star, crossing = phase_split._relaxed(box, phase_split.extract_layers(net), 100)
    low = star._stored_estimate()[0].ravel()
    assert phase_split._Program(star, crossing, LinearSpec(spec.G, low - 1.0)).tighten(np.inf)


@pytest.mark.parametrize("end, fixed", [(-0.03, [0, 0]), (0.0, None), (0.03, [1, -1])])
def test_a_phase_is_fixed_only_when_the_region_leaves_one(end, fixed):
    """The output is x = relu(x) - relu(-x), and x >= end is unsafe."""
    net = _abs_net()
    with torch.no_grad():
        net[2].weight.copy_(torch.tensor([[1.0, -1.0]]))
    star, crossing = phase_split._relaxed(_box([-1.0], [1.0]), phase_split.extract_layers(net), 10)
    program = phase_split._Program(star, crossing, LinearSpec(np.array([[-1.0]]), np.array([-end])))
    for _ in range(60):
        assert not program.tighten(np.inf)
    assert program.low[0] <= max(end, 0.0) and program.low[0] > end - 0.01 and program.high[0] >= 1.0
    assert fixed is None or program.fixed.tolist() == fixed


def test_no_time_leaves_the_triangles_as_they_are():
    net, box, spec = _hard()
    program = phase_split._Program(*phase_split._relaxed(box, phase_split.extract_layers(net), 100), spec)
    low, high = program.low.copy(), program.high.copy()
    assert not program.tighten(0.0)
    assert (program.low == low).all() and (program.high == high).all() and not program.fixed.any()


def test_the_search_goes_where_the_point_is():
    """The phase at the point of the solver comes first. The other order
    needs the whole tree of the wrong side before it finds the corner."""
    found = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        net, lb, ub = _net(rng, (6, 40, 1)), -np.ones(6), np.ones(6)
        low = _run(net, rng.uniform(lb, ub, (200000, 6))).min()
        result = verify_refine_phases(_box(lb, ub), net, LinearSpec(np.array([[1.0]]), np.array([low])))
        assert result.status is Status.SAT
        found += result.nodes <= 30
    assert found >= 10


def _abs_net():
    """x -> |x|, exactly."""
    net = nn.Sequential(nn.Linear(1, 2, dtype=torch.float64), nn.ReLU(), nn.Linear(2, 1, dtype=torch.float64))
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0], [-1.0]]))
        net[2].weight.fill_(1.0)
        net[0].bias.zero_()
        net[2].bias.zero_()
    return net.eval()


def test_the_unsafe_region_is_closed():
    box = _box([-1.0], [1.0])
    touching = verify_refine_phases(box, _abs_net(), LinearSpec(np.array([[1.0]]), np.array([0.0])))
    assert touching.status is not Status.UNSAT
    below = verify_refine_phases(box, _abs_net(), LinearSpec(np.array([[1.0]]), np.array([-1e-9])))
    assert below.status is Status.UNSAT


@pytest.mark.filterwarnings("ignore:overflow encountered in subtract")       # in the ReLU rule of the star
def test_a_range_wider_than_the_largest_number():
    """y = relu(1e308 x) on [-1, 1] has a neuron with the range [-1e308, 1e308], whose width is beyond the numbers
    of 64 bits. At x = 1 the output is 1e308, so y >= 5e307 has no proof."""
    first, last = nn.Linear(1, 1, dtype=torch.float64), nn.Linear(1, 1, dtype=torch.float64)
    with torch.no_grad():
        first.weight.fill_(1e308), first.bias.zero_(), last.weight.fill_(1.0), last.bias.zero_()
    net = nn.Sequential(first, nn.ReLU(), last).eval()
    result = verify_refine_phases(_box([-1.0], [1.0]), net, LinearSpec(np.array([[-1.0]]), np.array([-5e307])))
    assert result.status is not Status.UNSAT


def test_rows_of_one_region_hold_together(monkeypatch):
    net = nn.Sequential(_abs_net()[0], nn.ReLU(), nn.Linear(2, 2, dtype=torch.float64)).eval()
    with torch.no_grad():
        net[2].weight.copy_(torch.eye(2))                   # (relu(x), relu(-x))
        net[2].bias.zero_()
    box, both = _box([-1.0], [1.0]), -np.eye(2)
    assert verify_refine_phases(box, net, LinearSpec(both, np.array([-0.1, -0.1]))).status is Status.UNSAT
    with monkeypatch.context() as patch:                    # a node without a point needs a certificate as well
        patch.setattr(phase_split, "_farkas_certified_empty", lambda *a, **k: False)
        assert verify_refine_phases(box, net, LinearSpec(both, np.array([-0.1, -0.1]))).status is Status.UNKNOWN
    for row in range(2):
        assert verify_refine_phases(box, net, LinearSpec(both[[row]], np.array([-0.1]))).status is Status.SAT


def test_a_list_is_unsafe_when_one_region_is():
    box, G = _box([-1.0], [1.0]), np.array([[1.0]])
    safe, unsafe = LinearSpec(G, np.array([-0.5])), LinearSpec(-G, np.array([-0.5]))
    assert verify_refine_phases(box, _abs_net(), [safe, safe]).status is Status.UNSAT
    result = verify_refine_phases(box, _abs_net(), [safe, unsafe])
    assert result.status is Status.SAT and abs(result.counterexample_x[0]) >= 0.5


@pytest.mark.parametrize("open_one", [0, 1, 2])
def test_one_open_region_is_no_proof(monkeypatch, open_one):
    answers = [Status.UNKNOWN if k == open_one else Status.UNSAT for k in range(3)]
    monkeypatch.setattr(phase_split, "_search", lambda *a: RefineResult(answers.pop(0), 1, 0))
    spec = LinearSpec(np.array([[1.0]]), np.array([-0.5]))
    result = verify_refine_phases(_box([-1.0], [1.0]), _abs_net(), [spec] * 3)
    assert result.status is Status.UNKNOWN and result.nodes == 3


def test_no_crossing_neuron():
    box = _box([0.25], [1.0])
    assert verify_refine_phases(box, _abs_net(), LinearSpec(np.array([[1.0]]), np.array([0.2]))).status is Status.UNSAT
    assert verify_refine_phases(box, _abs_net(), LinearSpec(np.array([[1.0]]), np.array([0.3]))).status is Status.SAT


def _hard(seed=0):
    rng = np.random.default_rng(seed)
    net, lb, ub = _net(rng, (4, 24, 1)), -np.ones(4), np.ones(4)
    corners = np.array(list(itertools.product((-1.0, 1.0), repeat=4)))
    low = _run(net, np.vstack([corners, rng.uniform(lb, ub, (20000, 4))])).min()
    return net, _box(lb, ub), LinearSpec(np.array([[1.0]]), np.array([low - 0.2 * abs(low)]))


def test_a_budget_that_runs_out_gives_unknown():
    net, box, spec = _hard()
    full = verify_refine_phases(box, net, spec)
    assert full.status is Status.UNSAT and full.nodes > 3
    assert verify_refine_phases(box, net, spec, node_budget=full.nodes).status is Status.UNSAT
    short = verify_refine_phases(box, net, spec, node_budget=full.nodes - 1)
    assert short.status is Status.UNKNOWN and short.nodes == full.nodes - 1
    assert verify_refine_phases(box, net, spec, time_budget=0.0).status is Status.UNKNOWN


def test_no_proof_without_a_certificate(monkeypatch):
    net, box, spec = _hard()
    monkeypatch.setattr(phase_split, "ns_bound", lambda *a, **k: -np.inf)
    monkeypatch.setattr(phase_split, "_farkas_certified_empty", lambda *a, **k: False)
    assert verify_refine_phases(box, net, spec).status is Status.UNKNOWN


def test_too_many_crossing_neurons_are_left_to_others():
    net, box, spec = _hard()
    assert verify_refine_phases(box, net, spec, max_crossing=5).status is Status.UNKNOWN


def test_a_float32_model_is_refused():
    net, box, spec = _hard()
    with pytest.raises(TypeError):
        verify_refine_phases(box, net.float(), spec)


def test_an_edge_that_rounding_misses_is_searched_from_the_inside(monkeypatch):
    """The solver ends on the edge of the region. When its point misses the
    region by rounding, the point deepest inside decides."""
    box, spec = _box([-1.0], [1.0]), LinearSpec(np.array([[1.0]]), np.array([0.4]))
    basic, tried = phase_split.is_true_counterexample, []

    def strict(a, star, model, region):
        tried.append(float(a[0]))
        return basic(a, star, model, region) if abs(a[0]) < 0.2 else (False, None, None)
    monkeypatch.setattr(phase_split, "is_true_counterexample", strict)
    monkeypatch.setattr(phase_split._Program, "node", lambda self, phases, seconds: (False, np.array([0.4, 0.4, 0.0])))
    result = verify_refine_phases(box, _abs_net(), spec)
    assert result.status is Status.SAT and tried[0] == 0.4 and abs(tried[-1]) < 0.2
    monkeypatch.setattr(phase_split, "is_true_counterexample", lambda *a: (False, None, None))
    assert verify_refine_phases(box, _abs_net(), spec).status is Status.UNKNOWN
