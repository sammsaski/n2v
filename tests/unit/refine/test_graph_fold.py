"""The part of a network that the changing inputs reach (n2v.refine.graph_fold).

The smaller network must give the values of the whole one, its bounds must hold
the exact values, and what comes back from it must be about the whole one."""

from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.refine import graph_fold, graph_split
from n2v.refine.graph import Convolution, GraphNet, LastAxis, Op
from n2v.refine.graph_bounds import GraphBatch
from n2v.refine.graph_fold import fold
from n2v.refine.graph_split import Region, verify_regions
from n2v.refine.types import LinearSpec, Status
from tests.unit.refine.test_graph_bounds import N, curves, dense, exact, lowered, products, rational


def tokens(rng, masked=True):
    """Two sets of tokens, each with its own layers and a masked mean, as in a network that estimates sizes. The first
    set has 3 tokens of 2 numbers, the second 2 of 2, and each a mask."""
    def layer(q, r):
        return LastAxis(rng.normal(size=(q, r)), 3)
    n = 3 * 2 + 3
    ops = [Op("input", n)]

    def add(op):
        ops.append(op)
        return len(ops) - 1

    def affine(maps, of, width, bias=None):
        b = torch.as_tensor(rng.normal(size=width) if bias is None else bias)
        return add(Op("affine", width, tuple(of), tuple(maps), b, b.abs(), 1))
    first = affine([matrix(np.kron(np.eye(3), rng.normal(size=(4, 2))), n, 0)], [0], 12)
    relu = add(Op("relu", 12, (first,)))
    second = affine([layer(4, 4)], [relu], 12)
    relu = add(Op("relu", 12, (second,)))
    mask = affine([matrix(np.kron(np.eye(3), np.ones((4, 1))), n, 6)], [0], 12, np.zeros(12))
    masked_tokens = add(Op("product", 12, (relu, mask)))
    count = affine([matrix(np.ones((1, 3)), n, 6)], [0], 1, np.array([1.0]))
    inverse = add(Op("reciprocal", 1, (count,)))
    total = affine([matrix(np.kron(np.ones((1, 3)), np.eye(4)), 12, 0)], [masked_tokens], 4, np.zeros(4))
    spread = affine([matrix(np.ones((4, 1)), 1, 0)], [inverse], 4, np.zeros(4))
    mean = add(Op("product", 4, (total, spread)))
    squeezed = add(Op("sigmoid", 4, (mean,)))
    affine([matrix(rng.normal(size=(2, 4)), 4, 0)], [squeezed], 2)
    return GraphNet(ops)


def matrix(W, columns, start):
    import scipy.sparse as sp
    from n2v.refine.graph import Matrix
    full = np.zeros((len(W), columns))
    full[:, start:start + W.shape[1]] = W
    return Matrix(sp.csr_matrix(full), sp.csr_matrix(np.abs(full)))


def token_boxes(rng, count, changing=(2, 5)):
    lb = np.tile(np.concatenate([rng.normal(size=6), np.ones(3)]), (count, 1))
    ub = lb.copy()
    for i in changing:
        lb[:, i] = rng.normal(size=count)
        ub[:, i] = lb[:, i] + rng.random(count) * 0.2
    return lb, ub


def folded(net, lb, ub):
    """The smaller network for boxes that change the same inputs, and its boxes."""
    small = fold(net, np.flatnonzero((lb != ub).any(0)))
    return (None, None, None) if small is None else (small, *small.ends(net, lb, ub))


def bounds(small, low, high, **more):
    k = len(small.changing)
    return GraphBatch(small.net, low, high, np.tile(np.arange(k), (len(low), 1)), **more)


def both_signs(boxes, outputs):
    """The rows y_i and -y_i for each box, with the limit 0."""
    one = torch.eye(outputs, dtype=torch.float64)
    return torch.cat([one, -one]).expand(boxes, -1, -1), torch.zeros(boxes, 2 * outputs, dtype=torch.float64)


def inside(lb, ub, rng, count=40):
    t = rng.random((count, len(lb)))
    t[:2] = [[0.0], [1.0]]
    return np.clip(lb + t * (ub - lb), lb, ub)


@pytest.mark.parametrize("build", [dense, products, curves])
@pytest.mark.parametrize("seed", range(4))
def test_the_smaller_network_has_the_same_values(tmp_path, monkeypatch, build, seed):
    monkeypatch.setattr(graph_fold, "_WORTH", 1.0)
    rng = np.random.default_rng(seed)
    graph, _ = lowered(tmp_path, build, seed)
    lb, ub = boxes_with(rng, 5, 0.6)
    small, low, high = folded(graph, lb, ub)
    assert small.net.outputs == graph.outputs and np.array_equal(low[:, :len(small.changing)], lb[:, small.changing])
    for i in range(5):
        x = inside(lb[i], ub[i], rng)
        numbers = (low[i] + (high[i] - low[i]) / 2)[len(small.changing):]
        z = np.hstack([x[:, small.changing], np.tile(numbers, (len(x), 1))])
        assert torch.allclose(graph(torch.as_tensor(x)), small.net(torch.as_tensor(z)), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("seed", range(4))
def test_tokens_that_do_not_change_are_left_out(seed):
    rng = np.random.default_rng(seed)
    net = tokens(rng)
    lb, ub = token_boxes(rng, 6)
    small, low, high = folded(net, lb, ub)
    # The tokens 1 and 2 change. Mask and count are numbers, so the reciprocal is not needed any more.
    assert "reciprocal" not in small.net.kinds
    assert max(op.width for op in small.net.ops[1:]) == 8 and list(small.changing) == [2, 5]
    assert any(isinstance(m, LastAxis) for op in small.net.ops for m in op.maps)
    assert (high - low)[:, 2:].max() < 1e-9


@pytest.mark.parametrize("tighten", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_the_bounds_are_as_good_as_before(seed, tighten):
    rng = np.random.default_rng(seed)
    net = tokens(rng)
    lb, ub = token_boxes(rng, 6)
    small, low, high = folded(net, lb, ub)
    rows, g = torch.eye(2, dtype=torch.float64).expand(6, 2, 2), torch.zeros(6, 2, dtype=torch.float64)
    a, _ = GraphBatch(net, lb, ub, tighten=tighten).outputs(rows, g)
    b, _ = bounds(small, low, high, tighten=tighten).outputs(rows, g)
    assert (b >= a - 1e-9).all()
    for i in range(6):
        y = net(torch.as_tensor(inside(lb[i], ub[i], rng)))
        assert (y >= b[i] - 1e-12).all()


def boxes_with(rng, count, width, fixed=(0, 2, 5)):
    """Boxes that do not change some inputs, each with its own values of them."""
    centre, half = rng.normal(size=(count, N)), rng.random((count, N)) * width
    half[:, list(fixed)] = 0.0
    return centre - half, centre + half


@pytest.mark.parametrize("seed", range(6))
def test_exact_values_stay_inside(monkeypatch, seed):
    """The numbers are rounded. On a point the bounds of the smaller network are a few rounding errors wide, and the
    exact value of the whole network must lie between them."""
    monkeypatch.setattr(graph_fold, "_WORTH", 1.0)
    rng = np.random.default_rng(seed)
    net = rational(rng)
    lb = rng.normal(size=(3, net.inputs)) * 10.0 ** rng.integers(-3, 4)
    small = fold(net, np.array([seed % 3]))
    low, high = small.ends(net, lb, lb)
    batch = bounds(small, low, high)
    backward, _ = batch.outputs(*both_signs(3, 3))
    for i in range(3):
        values = []
        for op in net.ops:
            of = [values[j] for j in op.of]
            values.append([Fraction(float(v)) for v in lb[i]] if op.kind == "input" else exact(of, op))
        for value, a, b, c, d in zip(values[-1], batch.lo[-1][i].tolist(), batch.hi[-1][i].tolist(),
                                     backward[i, :3].tolist(), backward[i, 3:].tolist()):
            assert Fraction(a) <= value <= Fraction(b) and Fraction(c) <= value <= -Fraction(d)
            assert b - a < 1e-6 * (1 + abs(float(value)))


def exact_numbers(net, small, x):
    """The exact values of the new inputs that are numbers, for the point x of the whole network."""
    values, found = [], []
    for op in net.ops:
        of = [values[j] for j in op.of]
        values.append([Fraction(float(v)) for v in x] if op.kind == "input" else exact(of, op))
    for source, into, rows in small.numbers:
        if source is not None:
            column = values[source]
        else:
            op = net.ops[into]
            still = [[Fraction(0) if on else v for v, on in zip(values[s], small.live[s].tolist())] for s in op.of]
            column = [v - Fraction(float(b)) for v, b in zip(exact(still, op), op.b)]
        found += [column[i] for i in rows.tolist()]
    return found


def cancelling():
    """x0 (c + x0) + c for c = (x1 + x2) - 1e16. For x1 = 1e16 and x2 = 1 this is x0 (1 + x0) + 1, and float64 gets
    c = 0."""
    zero, one = torch.zeros(1, dtype=torch.float64), np.ones((1, 1))
    big = torch.tensor([1e16], dtype=torch.float64)
    return GraphNet([Op("input", 3), Op("affine", 1, (0,), (matrix(np.array([[1.0, 1.0]]), 3, 1),), zero, zero, 1),
                     Op("affine", 1, (1,), (matrix(one, 1, 0),), -big, big, 1), Op("relu", 1, (2,)),
                     Op("affine", 1, (0,), (matrix(one, 3, 0),), zero, zero, 1), Op("product", 1, (4, 3)),
                     Op("square", 1, (4,)),
                     Op("affine", 1, (5, 6, 3), tuple(matrix(one, 1, 0) for _ in range(3)), zero, zero, 1)])


@pytest.mark.parametrize("seed", range(6))
def test_the_exact_numbers_are_in_their_intervals(monkeypatch, seed):
    monkeypatch.setattr(graph_fold, "_WORTH", 1.0)
    rng = np.random.default_rng(seed)
    for net, x in ((cancelling(), np.array([[0.5, 1e16, 1.0]])), (rational(rng), rng.normal(size=(1, 3)))):
        small = fold(net, np.array([0]))
        low, high = small.ends(net, x, x)
        numbers = exact_numbers(net, small, x[0])
        assert len(numbers) == low.shape[1] - 1 > 0
        for value, a, b in zip(numbers, low[0, 1:].tolist(), high[0, 1:].tolist()):
            assert Fraction(a) <= value <= Fraction(b)


def test_the_error_of_a_number_is_counted(monkeypatch):
    monkeypatch.setattr(graph_fold, "_WORTH", 1.0)
    x = np.array([[0.5, 1e16, 1.0]])
    small = fold(cancelling(), np.array([0]))
    batch = bounds(small, *small.ends(cancelling(), x, x))
    assert batch.lo[-1].item() <= 1.75 <= batch.hi[-1].item()
    low, _ = batch.outputs(*both_signs(1, 1))
    assert low[0, 0] <= 1.75 and low[0, 1] <= -1.75


def test_the_width_of_an_input_without_a_column_is_an_error():
    """Only the first input has a column. The others change too, and the bounds hold all the same."""
    rng = np.random.default_rng(0)
    net = tokens(rng)
    lb, ub = token_boxes(rng, 6, changing=(0, 2, 5, 7))
    ub[:, 7] = lb[:, 7] + 0.1
    batch = GraphBatch(net, lb, ub, np.zeros((6, 1), dtype=int))
    low, _ = batch.outputs(*both_signs(6, 2))
    for i in range(6):
        values = net.values(torch.as_tensor(inside(lb[i], ub[i], rng, 200)))
        for j, v in enumerate(values):
            assert (v >= batch.lo[j][i] - 1e-12).all() and (v <= batch.hi[j][i] + 1e-12).all()
        assert (torch.cat([values[-1], -values[-1]], 1) >= low[i] - 1e-12).all()


@pytest.mark.parametrize("columns", [[0, 1, 2], [0, 2], [2]])
@pytest.mark.parametrize("blocks", [[0, 1, 2, 3], [1, 3]])
@pytest.mark.parametrize("odd", [False, True])
def test_a_part_of_a_layer_on_the_last_axis(columns, blocks, odd):
    rng = np.random.default_rng(0)
    layer = LastAxis(rng.normal(size=(3, 5)), 4)
    live = torch.zeros(4, 3, dtype=torch.bool)
    for b in blocks:
        live[b, columns] = True
    if odd:
        live[blocks[0]] = torch.tensor([True, True, False])
    rows = graph_fold._pattern(layer, live.flatten())
    part = graph_fold._part(layer, rows, live.flatten())
    assert isinstance(part, LastAxis) == bool((live[blocks] == live[blocks[0]]).all())
    x = torch.zeros(7, 12, dtype=torch.float64)
    x[:, live.flatten()] = torch.as_tensor(rng.normal(size=(7, int(live.sum()))))
    assert torch.allclose(part.forward(x[:, live.flatten()]), layer.forward(x)[:, rows], rtol=1e-13, atol=1e-13)
    assert torch.allclose(part.size(x[:, live.flatten()].abs()), layer.size(x.abs())[:, rows], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("most", [1, 5])
def test_a_full_card_halves_the_regions_that_are_taken_at_once(monkeypatch, most):
    rng = np.random.default_rng(0)
    net = tokens(rng)
    lb, ub = token_boxes(rng, 40)
    small = fold(net, np.array([2, 5]))
    whole, sizes = small.ends(net, lb, ub), []

    def batch(net, low, high, *args):
        sizes.append(len(low))
        if len(low) > most:
            raise torch.OutOfMemoryError
        return GraphBatch(net, low, high, *args)

    monkeypatch.setattr(graph_fold, "GraphBatch", batch)
    for a, b in zip(whole, small.ends(net, lb, ub)):
        np.testing.assert_array_equal(a, b)
    assert sum(x for x in sizes if x <= most) == 40
    most = 0
    with pytest.raises(torch.OutOfMemoryError):
        small.ends(net, lb, ub)


def test_regions_with_more_changing_inputs_come_later_and_get_more_time(monkeypatch):
    """Halves of more inputs need more parts. The easy regions come first, and what they leave goes to the others."""
    rng = np.random.default_rng(0)
    net = tokens(rng)
    lb, ub = token_boxes(rng, 7)
    ub[:] = lb
    for i, inputs in enumerate([(2, 5, 8), (2,), (2,), (2, 5), (2,), (2, 5, 8), (2,)]):
        ub[i, list(inputs)] += 0.1
    regions = [Region(a, b, [LinearSpec(np.array([[-1.0, 0.0]]), np.array([-100.0]))]) for a, b in zip(lb, ub)]
    monkeypatch.setattr(graph_split, "_FEW", 1)
    monkeypatch.setattr(graph_split, "_pieces", lambda net, lb, ub: [
        (None, np.array(numbers)) for numbers in ([0, 5], [1, 2, 4, 6], [3])])
    calls = []

    def verify(net, low, high, vary, regions, seconds, **options):
        calls.append(((high > low).sum(1).max(), len(regions), seconds))
        return graph_split.RegionsResult([Status.UNKNOWN] * len(regions), [None] * len(regions), 0)

    monkeypatch.setattr(graph_split, "_verify", verify)
    verify_regions(net, regions, 100.0)
    assert [(k, count) for k, count, _ in calls] == [(1, 4), (2, 1), (3, 2)] * 2
    each = [seconds / count for _, count, seconds in calls[:3]]
    assert 3 < each[1] / each[0] and 3 < each[2] / each[1]
    assert calls[2][2] == pytest.approx(100.0, rel=0.02)            # these calls took no time


def test_a_piece_that_does_not_fit_does_not_lose_the_others(monkeypatch):
    rng = np.random.default_rng(0)
    net = tokens(rng)
    lb, ub = token_boxes(rng, 6)
    regions = [Region(a, b, [LinearSpec(np.array([[-1.0, 0.0]]), np.array([-100.0]))]) for a, b in zip(lb, ub)]
    pieces = [(None, np.array([0, 1])), (None, np.array([2, 3])), (None, np.array([4, 5]))]
    monkeypatch.setattr(graph_split, "_pieces", lambda *_: pieces)
    verify, calls = graph_split._verify, []

    def full(net, low, *args, **kwargs):
        calls.append(len(low))
        if len(calls) in (1, 4):
            raise torch.OutOfMemoryError
        return verify(net, low, *args, **kwargs)

    monkeypatch.setattr(graph_split, "_verify", full)
    assert verify_regions(net, regions, 5.0).status == [Status.UNKNOWN] * 2 + [Status.UNSAT] * 4
    assert len(calls) == 4
    monkeypatch.setattr(graph_split, "_pieces", lambda *_: [(None, np.arange(6))])
    calls.clear()
    with pytest.raises(torch.OutOfMemoryError):         # nothing is proved then, and the caller can go on without a card
        verify_regions(net, regions, 5.0)


def test_the_numbers_are_computed_in_time(monkeypatch):
    rng = np.random.default_rng(0)
    net = tokens(rng)
    lb, ub = token_boxes(rng, 6)
    with pytest.raises(TimeoutError):
        fold(net, np.array([2, 5])).ends(net, lb, ub, until=0.0)
    regions = [Region(a, b, [LinearSpec(np.array([[-1.0, 0.0]]), np.array([-100.0]))]) for a, b in zip(lb, ub)]
    assert verify_regions(net, regions, 5.0).status == [Status.UNSAT] * 6
    assert verify_regions(net, regions, 0.0).status == [Status.UNKNOWN] * 6


def test_nothing_is_left_out_where_all_inputs_change():
    rng = np.random.default_rng(0)
    net = tokens(rng)
    lb = rng.normal(size=(4, net.inputs))
    assert folded(net, lb, lb + 0.1)[0] is None


def test_a_network_with_errors_of_a_run_stays_whole():
    from dataclasses import replace
    rng = np.random.default_rng(0)
    net = tokens(rng)
    net = GraphNet([op if i != 3 else replace(op, run=torch.full((op.width,), 1e-7, dtype=torch.float64))
                    for i, op in enumerate(net.ops)])
    assert folded(net, *token_boxes(rng, 3))[0] is None


def test_a_reciprocal_of_zero_is_not_a_number(monkeypatch):
    monkeypatch.setattr(graph_fold, "_WORTH", 1.0)
    zero, one = torch.zeros(1, dtype=torch.float64), matrix(np.array([[1.0]]), 2, 0)
    net = GraphNet([Op("input", 2), Op("affine", 1, (0,), (matrix(np.array([[1.0]]), 2, 1),), zero, zero, 1),
                    Op("reciprocal", 1, (1,)),
                    Op("affine", 1, (2, 0), (matrix(np.ones((1, 1)), 1, 0), one), zero, zero, 1)])
    lb = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert fold(net, np.array([0])).ends(net, lb, lb + [[1.0, 0.0]]) is None
    spec = [LinearSpec(np.array([[1.0]]), np.array([-5.0]))]
    assert verify_regions(net, [Region(lb[0], lb[0] + [1.0, 0.0], spec)], 2.0, max_boxes=50).status == [Status.UNKNOWN]


def test_a_convolution_is_kept_whole_or_left_out():
    rng = np.random.default_rng(0)
    layer = nn.Conv2d(1, 2, 2, bias=False).double()
    conv = Convolution(layer, (1, 1, 3, 3), (1, 2, 2, 2))
    spread = [matrix(rng.normal(size=(9, 2)), 4, start) for start in (0, 2)]
    zero = torch.zeros(9, dtype=torch.float64)

    def net(last):
        ops = [Op("input", 4)]
        for start in (0, 1):
            at = len(ops)
            ops += [Op("affine", 9, (0,), (spread[start],), zero, zero, 1), Op("relu", 9, (at,)),
                    Op("affine", 8, (at + 1,), (conv,), zero[:8], zero[:8], 1), Op("relu", 8, (at + 2,))]
        b = torch.as_tensor(rng.normal(size=2))
        return GraphNet(ops + [Op("affine", 2, (4, 8), last, b, b.abs(), 1)])
    whole = net((matrix(rng.normal(size=(2, 8)), 8, 0), matrix(rng.normal(size=(2, 8)), 8, 0)))
    lb = np.tile(rng.normal(size=4), (3, 1))
    ub = lb + [[0.0, 0.0, 0.3, 0.2]]
    small, low, high = folded(whole, lb, ub)
    assert sum(isinstance(m, Convolution) for op in small.net.ops for m in op.maps) == 1
    x = inside(lb[0], ub[0], rng)
    z = np.hstack([x[:, 2:], np.tile(low[0, 2:], (len(x), 1))])
    assert torch.allclose(whole(torch.as_tensor(x)), small.net(torch.as_tensor(z)), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("few, pieces", [(1, 3), (5, 1)])
@pytest.mark.parametrize("seed", range(6))
def test_regions_get_the_answers_of_the_whole_network(monkeypatch, seed, few, pieces):
    """Regions of three kinds, with different changing inputs, mixed. Each kind has its network, or all have one."""
    monkeypatch.setattr(graph_split, "_FEW", few)
    monkeypatch.setattr(graph_fold, "_WORTH", 1.0)
    rng = np.random.default_rng(seed)
    net = tokens(rng)
    lb, ub = (np.vstack(side) for side in zip(*(token_boxes(rng, 4, changing) for changing in ((2, 5), (0,), (4, 1)))))
    order = rng.permutation(12)
    lb, ub = lb[order], ub[order]
    y = np.stack([net(torch.as_tensor(inside(a, b, rng, 200))).numpy().max(0) for a, b in zip(lb, ub)])
    limit = y[:, 0] + rng.choice([-0.002, 0.02], size=12)
    regions = [Region(a, b, [LinearSpec(np.array([[-1.0, 0.0]]), np.array([-t]))]) for a, b, t in zip(lb, ub, limit)]
    whole, plain = [], graph_split._verify
    monkeypatch.setattr(graph_split, "_verify", lambda part, *a, **k: whole.append(part is net) or plain(part, *a, **k))
    found = verify_regions(net, regions, 30.0)
    assert not any(whole) and len(whole) >= pieces
    assert len(graph_split._pieces(net, lb, ub)) == pieces
    for region, status, x, t in zip(regions, found.status, found.points, limit):
        most = net(torch.as_tensor(inside(region.lb, region.ub, rng, 500)))[:, 0].max()
        assert status is (Status.UNSAT if t > most else Status.SAT)
        assert (x is None) == (status is Status.UNSAT)
        if x is not None:
            assert x.shape == region.lb.shape and (region.lb <= x).all() and (x <= region.ub).all()
            assert net(torch.as_tensor(x[None]))[0, 0] >= t - 1e-9
