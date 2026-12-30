"""Piecewise polynomials of one number (n2v.refine.scalar), alone and as operations of a graph."""

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from n2v.refine.graph import agrees, lower_graph
from n2v.refine.graph_bounds import GraphBatch
from n2v.refine.graph_split import Region, verify_regions
from n2v.refine.scalar import Piecewise, Table
from n2v.refine.types import LinearSpec, Status
from n2v.utils.model_loader import load_onnx
from tests.unit.refine.test_graph_bounds import Net

BEND = Piecewise.identity()


def random_function(rng, depth=3, jumps=False):
    """A function built from sums, |x|, ReLU, products and jumps, and the same as a formula for exact numbers."""
    def linear(f, g, a, b, c):
        return Piecewise.combine([(f, a, abs(a)), (g, b, abs(b))], c, abs(c)), lambda e, h: lambda x: Fraction(a) * e(x) + Fraction(b) * h(x) + Fraction(c)

    def line():
        a, c = (float(v) for v in np.round(rng.normal(size=2) * 2, 3))
        a = a or 1.0
        return Piecewise.combine([(BEND, a, abs(a))], c, abs(c)), lambda x: Fraction(a) * x + Fraction(c)
    f, exact = line()
    for _ in range(depth):
        g, other = line()
        kind = rng.integers(0, 3 if jumps else 2)
        if kind == 2 and f.degree <= 1:
            step = f.floor(range(-3, 3))
            if step is not None:
                f, exact = Piecewise.combine([(f, 1.0, 1.0), (step, -1.0, 1.0)], 0.0, 0.0), (lambda e: lambda x: e(x) - math.floor(e(x)))(exact)
                continue
        h, before = f.relu(), exact
        a, b, c = (float(v) for v in np.round(rng.normal(size=3), 3))
        f, build = linear(h, g, a, b, c)
        exact = build((lambda e: lambda x: max(e(x), Fraction(0)))(before), other)
    if rng.random() < 0.5:
        g, other = line()
        f, exact = f.times(g), (lambda e, o: lambda x: e(x) * o(x))(exact, other)
    return f, exact


@pytest.mark.parametrize("jumps", [False, True])
def test_a_composed_function_is_the_formula(jumps):
    rng = np.random.default_rng(0)
    for _ in range(150):
        f, exact = random_function(rng, jumps=jumps)
        for x in map(Fraction, rng.uniform(-4, 4, 25)):
            if f.start is None or f.start <= x < f.end:
                assert f(x) == exact(x)


@pytest.mark.parametrize("jumps", [False, True])
def test_lines_and_ranges_of_a_table_hold(jumps):
    rng, checked = np.random.default_rng(1), 0
    functions = [random_function(rng, jumps=jumps)[0] for _ in range(60)]
    table = Table(functions, np.arange(60))
    for width in (0.0, 1e-9, 1e-3, 0.3, 3.0):
        l = torch.as_tensor(rng.uniform(-3, 3, (8, 60)))
        # Some intervals begin or end at a point where the function bends or jumps.
        for i, f in enumerate(functions):
            for b, at in enumerate(f.breaks[:6]):
                if abs(at) < 5:
                    l[b, i] = float(at) - (width if b % 2 else 0.0)
        u = l + width * torch.as_tensor(rng.random((8, 60)))
        inside = table.inside(l, u)
        slope, low, high = table.lines(l, u)
        near, far = table.range(l, u)
        for b, i in zip(*inside.nonzero(as_tuple=True)):
            f, s = functions[i], Fraction(slope[b, i].item())
            a, z = (Fraction(v[b, i].item()) for v in (l, u))
            points = [a + (z - a) * Fraction(j, 9) for j in range(10)] + [t for t in f.breaks if a <= t <= z]
            for x in points:
                if f.start is not None and not f.start <= x < f.end:
                    continue
                y = f(x)
                assert near[b, i].item() <= y <= far[b, i].item()
                assert low[b, i].item() <= y - s * x <= high[b, i].item()
                checked += 1
        if not jumps and width == 1e-9:
            assert ((far - near)[inside] < 1e-6).all()
    assert checked > 5000


@pytest.mark.parametrize("jumps", [False, True])
def test_the_inverse_has_every_point_and_not_many_more(jumps):
    rng, lines, tight = np.random.default_rng(2), 0, 0
    functions = [f for f in (random_function(rng, jumps=jumps)[0] for _ in range(60)) if f.start is None]
    table = Table(functions, np.arange(len(functions)))
    for _ in range(40):
        l = torch.as_tensor(rng.uniform(-3, 2, (1, len(functions))))
        u = l + torch.as_tensor(rng.uniform(0, 2, l.shape))
        x = l + (u - l) * torch.linspace(0, 1, 2001, dtype=torch.float64)[:, None]
        y = table.values(x)
        a, b = torch.sort(y[torch.as_tensor(rng.integers(0, 2001, 2))], dim=0).values
        low, high = table.preimage(l, u, a[None], b[None])
        hit = (y >= a) & (y <= b)
        assert (low >= l).all() and (high <= u).all()
        assert (~hit | ((low <= x) & (x <= high))).all()
        first = torch.where(hit, x, np.inf).amin(0)
        last = torch.where(hit, x, -np.inf).amax(0)
        straight = torch.as_tensor([f.degree <= 1 for f in functions])
        lines += int(straight.sum())
        tight += int((((first - low[0]) + (high[0] - last) < 4e-3) & straight).sum())
        none = table.preimage(l, u, y.amax(0)[None] + 1, y.amax(0)[None] + 2)
        assert (none[0] > none[1])[0][straight].float().mean() > 0.9        # the greatest value can lie between points
    assert tight > 0.9 * lines > 100


def test_flat_pieces_below_zero_become_zero():
    """min(max(x, 0), 1) - 1/2, cut at 0 from below, is flat on both sides."""
    h = BEND.relu()
    ramp = Piecewise.combine([(h, 1.0, 1.0), (Piecewise.combine([(BEND, 1.0, 1.0)], -1.0, 1.0).relu(), -1.0, 1.0)], -0.5, 0.5)
    f = ramp.relu()
    for x, y in ((-3, 0), (0, 0), (Fraction(1, 2), 0), (Fraction(3, 4), Fraction(1, 4)), (1, Fraction(1, 2)), (9, Fraction(1, 2))):
        assert f(Fraction(x)) == y


def test_a_sum_or_product_is_known_where_both_parts_are():
    f, g = (Piecewise.combine([(BEND, a, a)], 0.0, 0.0).floor(range(-2, 2)) for a in (1.0, 0.5))
    assert [(h.start, h.end) for h in (f, g)] == [(-2, 2), (-4, 4)]
    for h in (Piecewise.combine([(f, 1.0, 1.0), (g, 1.0, 1.0)], 0.0, 0.0), Piecewise.combine([(g, 1.0, 1.0), (f, 1.0, 1.0)], 0.0, 0.0),
              f.times(g), g.times(f), f.times(BEND), BEND.times(f)):
        assert (h.start, h.end) == (-2, 2)


def test_an_interval_close_to_a_jump_has_both_sides():
    """The place of a jump is computed with rounding."""
    table = Table([Piecewise.combine([(BEND, 1.0, 1.0)], 0.0, 0.0).floor(range(-4, 4))], np.array([0]))
    one = torch.ones((1, 1), dtype=torch.float64)
    for l, u, low, high in ((0.5, 1 - 2.0 ** -40, 0, 1), (1 + 2.0 ** -40, 1.5, 0, 1), (0.5, 1 - 1e-6, 0, 0), (1 + 1e-6, 1.5, 1, 1)):
        near, far = table.range(l * one, u * one)
        assert abs(near.item() - low) < 1e-9 and abs(far.item() - high) < 1e-9


def test_a_table_gives_the_values():
    rng = np.random.default_rng(2)
    functions = [random_function(rng, jumps=True)[0] for _ in range(20)]
    index = rng.integers(0, 20, 50)
    x = rng.uniform(-2, 2, (30, 50))
    y = Table(functions, index).values(torch.as_tensor(x)).numpy()
    for (b, i), v in np.ndenumerate(y):
        f = functions[index[i]]
        if f.start is None or f.start <= Fraction(x[b, i]) < f.end:
            assert abs(float(f(Fraction(x[b, i]))) - v) < 1e-9


def test_outside_of_its_range_a_function_is_not_known():
    f = Piecewise.combine([(BEND, 0.5, 0.5)], 0.0, 0.0).floor(range(-2, 2))
    assert (f.start, f.end) == (-4, 4)
    table = Table([f, BEND], np.array([0, 1]))
    l = torch.tensor([[-3.99, -4.0], [-4.1, -1e9], [1.0, -np.inf]], dtype=torch.float64)
    u = torch.tensor([[3.9, 3.9], [0.0, 0.0], [4.1, 0.0]], dtype=torch.float64)
    assert table.inside(l, u).tolist() == [[True, True], [False, False], [False, False]]


def test_no_floor_of_a_square_and_no_root_of_one():
    square = BEND.times(BEND)
    assert square.relu() is None and square.floor(range(-1, 1)) is None and square.times(BEND) is None


# ---- in a graph ----


def curve(net, x, thresholds, slopes, start):
    """start + sum of slopes times ReLU(x - threshold), as networks write a curve in lines."""
    last = net("Unsqueeze", x, net.constant([-1], np.int64))
    return net("Add", net("MatMul", net("Relu", net("Sub", last, net.constant(thresholds))), net.constant(slopes)), net.constant(start))


def size(net, x):
    """|x| as 2 ReLU(x) - x."""
    return net("Add", net("Mul", x, net.constant(-1.0)), net("Mul", net("Relu", x), net.constant(2.0)))


def sigmoid(net, x):
    t = np.linspace(-6, 6, 25)
    y = 1 / (1 + np.exp(-t))
    y[0], y[-1] = 0.0, 1.0
    slope = np.diff(y) / np.diff(t)
    return curve(net, x, t, np.diff(np.concatenate([[0.0], slope, [0.0]])), 0.0)


def sine(net, x):
    """The angle modulo a turn, folded into a quarter, times a factor in lines."""
    turn, quarter = net.constant(6.2832), net.constant(1.5708)
    y = net("Sub", x, net("Mul", net("Floor", net("Div", x, turn)), turn))
    folded = net("Sub", net.constant(3.1416), size(net, net("Sub", y, quarter)))
    a = net("Sub", size(net, folded), quarter)
    t = np.linspace(0, 1.5, 16)
    y = np.append(np.sinc(t / np.pi), np.sinc(1.6 / np.pi))
    slope = np.diff(y) / 0.1
    return net("Mul", a, curve(net, size(net, a), t, np.diff(np.concatenate([[0.0], slope])), 1.0))


def read(tmp_path, build, inputs, outputs, seed=0):
    net, reasons = Net(np.random.default_rng(seed), inputs), []
    model = load_onnx(net.save(tmp_path / "n.onnx", build(net), outputs)).eval()
    graph = lower_graph(model, (1, inputs), reasons)
    assert graph is not None, reasons
    return graph, model


@pytest.mark.parametrize("name", ["sigmoid", "sine"])
def test_a_curve_in_lines_is_bounded_as_one_function(tmp_path, name):
    build = {"sigmoid": sigmoid, "sine": sine}[name]
    graph, model = read(tmp_path, lambda net: build(net, "x"), 6, 6)
    assert [op.kind for op in graph.ops] == ["input", "piecewise"] or [op.kind for op in graph.ops] == ["input", "piecewise", "affine"]
    centre = np.array([[-5.0, -1.2, 0.0, 0.01, 2.0, 6.1]])
    assert agrees(graph, model, (1, 6), centre[0] - 0.5, centre[0] + 0.5)
    for width in (1e-3, 0.1, 0.5):
        batch = GraphBatch(graph, centre - width, centre + width)
        lo, hi = batch.lo[-1][0], batch.hi[-1][0]
        y = graph(torch.as_tensor(centre - width + 2 * width * np.linspace(0, 1, 2001)[:, None]))
        assert (y >= lo).all() and (y <= hi).all()
        assert (hi - lo - (y.amax(0) - y.amin(0)) < 1e-3 * (1 + width)).all()


@pytest.mark.parametrize("width", [0.02, 0.3, 1.5])
@pytest.mark.parametrize("seed", range(3))
def test_a_network_with_curves_in_lines(tmp_path, width, seed):
    """Values of many points stay inside all bounds, and rows of the output above their margins."""
    def build(net):
        h = net.gemm(net("Relu", net.gemm("x", 6, 8)), 8, 6)
        v, w = sigmoid(net, h), sine(net, net.gemm("x", 6, 6))
        return net("Concat", net("Mul", v, w), net("Add", v, w), w, axis=1)
    graph, model = read(tmp_path, build, 6, 18, seed)
    assert "piecewise" in graph.kinds and "floor" not in graph.kinds
    rng = np.random.default_rng(seed)
    lb = rng.normal(size=(5, 6))
    ub = lb + width * rng.random((5, 6))
    assert agrees(graph, model, (1, 6), lb[0], ub[0])
    rows = torch.as_tensor(np.concatenate([rng.normal(size=(5, 4, 18)), np.broadcast_to(-np.eye(18), (5, 18, 18))], 1))
    g = torch.zeros((5, 22), dtype=torch.float64)
    g[:, 4:] = -torch.as_tensor(rng.random((5, 18)) * 4)      # intervals of the outputs decide some of these rows
    for tighten in (False, True):
        batch = GraphBatch(graph, lb, ub, tighten=tighten)
        margin, C = batch.outputs(rows, g)
        for i in range(5):
            x = torch.as_tensor(lb[i] + (ub[i] - lb[i]) * np.vstack([rng.random((3000, 6)), rng.integers(0, 2, (64, 6))]))
            values = graph.values(x)
            for j, v in enumerate(values):
                assert (v >= batch.lo[j][i]).all() and (v <= batch.hi[j][i]).all(), graph.ops[j].kind
            y = values[-1] @ rows[i].T - g[i]
            assert (y >= margin[i]).all()
            # The linear function, whose least value on the box is the margin: splits cut the box with it.
            line = x @ C[i].T
            ends = torch.minimum(C[i] * torch.as_tensor(lb[i]), C[i] * torch.as_tensor(ub[i])).sum(-1)
            assert (y >= margin[i] + line - ends - 1e-12 * (1 + line.abs() + ends.abs())).all()


def test_functions_of_different_entries_are_not_merged(tmp_path):
    """sigmoid(x_i) sigmoid(x_(i+1)) has two arguments, sigmoid(x_i) sigmoid(x_i) one."""
    def build(net):
        s = sigmoid(net, "x")
        turned = net("Gather", s, net.constant([1, 2, 3, 4, 5, 0], np.int64), axis=1)
        return net("Concat", net("Mul", s, turned), net("Mul", s, s), axis=1)
    graph, model = read(tmp_path, build, 6, 12)
    assert agrees(graph, model, (1, 6), -3 * np.ones(6), 3 * np.ones(6))
    assert graph.kinds == {"input", "piecewise", "product", "affine"}


def test_a_curve_keeps_its_range_at_the_output(tmp_path):
    """1 - sigmoid(h) >= 0 for every h, also far out, where lines with a slope would leave the range."""
    graph, _ = read(tmp_path, lambda net: sigmoid(net, net.gemm(net("Relu", net.gemm("x", 6, 8)), 8, 6)), 6, 6)
    lb = np.zeros((1, 6))
    rows = -torch.eye(6, dtype=torch.float64)[None]
    margin, C = GraphBatch(graph, lb, lb + 3.0).outputs(rows, torch.full((1, 6), -1.0 - 1e-6, dtype=torch.float64))
    assert (margin > 0).all() and (margin < 1.1).all()


def test_merged_operations_are_compared_with_the_plain_ones(tmp_path):
    graph, model = read(tmp_path, lambda net: sine(net, "x"), 6, 6)
    assert agrees(graph, model, (1, 6), -np.ones(6), np.ones(6))
    graph.ops[1].table.pieces[2] += 1e-6                # far below the rounding of a float32 network with large values
    assert not agrees(graph, model, (1, 6), -np.ones(6), np.ones(6))


def test_a_box_outside_of_the_known_range_is_not_bounded(tmp_path):
    """The floor of the angle is only known for 32 turns, so nothing may be proved beyond them."""
    graph, _ = read(tmp_path, lambda net: sine(net, "x"), 6, 6)
    lb = np.stack([np.zeros(6), np.r_[np.zeros(5), 150.0]])
    batch = GraphBatch(graph, lb, lb + 0.1)
    assert batch.valid.tolist() == [True, False]
    margin, _ = batch.outputs(torch.eye(6, dtype=torch.float64).expand(2, 6, 6), torch.full((2, 6), -9.0, dtype=torch.float64))
    assert (margin[0] > 0).all() and (margin[1] == -np.inf).all()


def test_ordinary_networks_are_read_as_before(tmp_path):
    graph, _ = read(tmp_path, lambda net: net.gemm(net("Relu", net.gemm("x", 6, 8)), 8, 2), 6, 2)
    assert [op.kind for op in graph.ops] == ["input", "affine", "relu", "affine"]


def turns(net, x, shift=0.0, parts=49.0):
    """floor((x + shift) / parts)"""
    return net("Floor", net("Div", net("Add", x, net.constant([shift])), net.constant([parts])))


def two_floors(net):
    """floor((x + 49) / 49) - (floor(x / 49 - 1e-17) + 1), which is 1 at x = 0 and 0 next to it."""
    late = net("Floor", net("Add", net("Div", "x", net.constant([49.0])), net.constant([-1e-17])))
    return net("Sub", turns(net, "x", 49.0), net("Add", late, net.constant([1.0])))


def the_same_numbers(net):
    """floor((x + 1e-20) + 1) - floor((x + 0) + 1), which is 1 at x = -1e-21. Both floors have the numbers of x + 1."""
    first, second = (net("Floor", plus) for plus in (
        net("Add", net("Add", "x", net.constant([shift])), net.constant([1.0])) for shift in (1e-20, 0.0)))
    return net("Sub", first, second)


def steep(net):
    """-(1e5 x - floor((x + 49) / 49)), which is 1 at x = 0."""
    return net("Sub", turns(net, "x", 49.0), net("Mul", "x", net.constant([1e5])))


@pytest.mark.parametrize("build,reach", [(two_floors, 1.0), (the_same_numbers, 0.5), (steep, 1e-6)])
def test_a_value_at_a_jump_is_not_left_out(tmp_path, build, reach):
    """Each function is 1 at a point of the box. The unsafe region is y >= 0.5, or y >= 1 for the steep one."""
    graph, _ = read(tmp_path, build, 1, 1)
    limit = 1.0 if build is steep else 0.5
    region = Region(np.array([-reach]), np.array([reach]), [LinearSpec(np.array([[-1.0]]), [-limit])])
    assert verify_regions(graph, [region], 5.0, max_boxes=3000).status != [Status.UNSAT]


def test_no_point_beyond_the_known_range_is_a_counterexample(tmp_path):
    """x - floor(x) is below 1 everywhere, and the floor is only known on a part of the line."""
    graph, _ = read(tmp_path, lambda net: net("Sub", "x", net("Floor", "x")), 1, 1)
    region = Region(np.array([100.25]), np.array([100.5]), [LinearSpec(np.array([[-1.0]]), [-1.5])])
    assert verify_regions(graph, [region], 5.0, max_boxes=3000).status != [Status.SAT]
