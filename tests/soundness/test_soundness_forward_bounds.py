"""Soundness of ``n2v.nn.forward_bounds``, the proofs by one forward pass for boxes in which few inputs change.

The single steps are compared with exact arithmetic (fractions), since their purpose is a rounding error far below
that of plain 64-bit sums. Whole networks are compared with outputs at random points, at corners, and at points that
gradient descent pushes toward the limit.
"""
from fractions import Fraction

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from n2v.nn import conv_bounds as cb
from n2v.nn import forward_bounds as fb

F64 = torch.float64


def _exact(x):
    return [Fraction(float(v)) for v in torch.as_tensor(x).flatten()]


def _net(tmp_path, seed, spread=1.0, pool=3, extra=None):
    """Convolutions with a maximum, a residual sum, a scale and two dense layers, for inputs (2, 9, 9)."""
    rng, nodes, weights = np.random.default_rng(seed), [], {}

    def put(name, x):
        weights[name] = np.asarray(x, dtype=np.float32)
        return name

    def conv(x, y, a, b, k, pad):
        nodes.append(helper.make_node("Conv", [x, put(y + "W", rng.standard_normal((b, a, k, k)) * spread / k),
                                               put(y + "b", rng.standard_normal(b) * 0.2)], [y], kernel_shape=[k, k],
                                      pads=[pad] * 4))
    conv("x", "c1", 2, 4, 3, 1)
    nodes.append(helper.make_node("Relu", ["c1"], ["r1"]))
    nodes.append(helper.make_node("MaxPool", ["r1"], ["m1"], kernel_shape=[pool, pool], strides=[2, 2]))
    conv("m1", "c2", 4, 4, 3, 1)
    nodes.append(helper.make_node("Relu", ["c2"], ["r2"]))
    conv("r2", "c3", 4, 4, 1, 0)
    nodes.append(helper.make_node("Add", ["c3", "m1"], ["s"]))
    nodes.append(helper.make_node("Div", ["s", put("three", np.full((4, 1, 1), 3.0))], ["t"]))
    nodes.append(helper.make_node("Relu", ["t"], ["r3"]))
    nodes.append(helper.make_node("Flatten", ["r3"], ["f"]))
    nodes.append(helper.make_node("Dropout", ["f"], ["p"]))
    nodes.append(helper.make_node("Gemm", ["p", put("g1", rng.standard_normal((64, 10)) * spread / 4),
                                           put("g1b", rng.standard_normal(10) * 0.2)], ["h"]))
    nodes.append(helper.make_node("Relu", ["h"], ["r4"]))
    nodes.append(helper.make_node("Gemm", ["r4", put("g2", rng.standard_normal((10, 3))),
                                           put("g2b", rng.standard_normal(3))], ["y"]))
    if extra:
        extra(nodes, weights)
    graph = helper.make_graph(nodes, "net", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 9, 9])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
                              [numpy_helper.from_array(x, name) for name, x in weights.items()])
    path = tmp_path / f"net{seed}.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), str(path))
    return path


def _box(seed, free, width):
    rng = np.random.default_rng(1000 + seed)
    lb = rng.random(162)
    lb[rng.random(162) < 0.4] = 0.0                                 # equal inputs, so that maxima tie
    ub = lb.copy()
    ub[rng.choice(162, free, replace=False)] += width
    return lb, ub


def _least(net, lb, ub, row, points=400, steps=60):
    """The least value of row y that a search in the box finds."""
    rng = np.random.default_rng(0)
    lo, up = (torch.tensor(z).reshape(1, 2, 9, 9) for z in (lb, ub))
    t = rng.random((points, 162))
    t[points // 2:] = np.round(t[points // 2:])
    x = lo + (up - lo) * torch.tensor(t).reshape(points, 2, 9, 9)
    last = len(net.shapes) - 1
    best = float((net.forward(x)[last] @ row).min())
    x = x[:32].clone().requires_grad_()
    for _ in range(steps):
        value = net.forward(x)[last] @ row
        best = min(best, float(value.detach().min()))
        slope, = torch.autograd.grad(value.sum(), x)
        x = torch.minimum(torch.maximum(x - 0.1 * (up - lo) * slope.sign(), lo), up).detach().requires_grad_()
    return min(best, float((net.forward(x)[last] @ row).detach().min()))


# ---- single steps, exactly ----


def test_cut_is_exact_and_has_few_bits():
    x = torch.tensor(np.random.default_rng(0).standard_normal((3, 50)) * np.logspace(-9, 9, 50), dtype=F64)
    p, rest = fb._cut(x, 12)
    assert [a + b for a, b in zip(_exact(p), _exact(rest))] == _exact(x)
    for row, part in zip(x, p):
        unit = Fraction(2) ** (int(np.frexp(float(row.abs().max()))[1]) - 12)
        assert all((v / unit).denominator == 1 and abs(v / unit) <= 2 ** 12 for v in _exact(part))


def test_two_sum_is_exact():
    a, b = (torch.tensor(np.random.default_rng(k).standard_normal(200) * 10.0 ** np.random.default_rng(k + 9).integers(
        -20, 20, 200), dtype=F64) for k in (0, 1))
    s, e = fb._two(a, b)
    assert [x + y for x, y in zip(_exact(s), _exact(e))] == [x + y for x, y in zip(_exact(a), _exact(b))]


@pytest.mark.parametrize("seed", range(4))
def test_linear_layer_against_exact_arithmetic(seed):
    """The new form holds W v + b for each v of the old one, and its error is far below plain 64-bit rounding."""
    rng = np.random.default_rng(seed)
    W, b = (torch.tensor(rng.standard_normal(s).astype(np.float32), dtype=F64) for s in ((5, 40), (5,)))
    net = cb.ConvNet([cb.Op("linear", 1, (0,), W=W, b=b, size=b.abs(), exact=True)], [(40,), (5,)])
    v = fb.Form(torch.tensor(rng.standard_normal((1, 40))), torch.tensor(rng.standard_normal((1, 40)) * 1e-17),
                [(0, torch.tensor(rng.standard_normal((3, 40)) * 1e-3)),
                 (3, torch.tensor(rng.standard_normal((2, 40))))],
                torch.tensor(np.abs(rng.standard_normal((1, 40))) * 1e-30))
    y = fb.ForwardSearch(net)._affine(net.ops[0], v)
    G, new = (torch.cat([g for _, g in f.G]) for f in (v, y))
    for t in range(20):
        e = [Fraction(int(s)) for s in rng.choice([-1, 1], 5)]
        x = [Fraction(float(h)) + Fraction(float(z)) + sum(f * Fraction(float(c)) for f, c in zip(e, column))
             + int(s) * Fraction(float(d)) for h, z, column, d, s in zip(
                 v.h[0], v.l[0], G.T.tolist(), v.r[0], rng.choice([-1, 1], 40))]
        for i in range(5):
            true = sum(Fraction(float(w)) * z for w, z in zip(W[i], x)) + Fraction(float(b[i]))
            form = (Fraction(float(y.h[0, i])) + Fraction(float(y.l[0, i]))
                    + sum(f * Fraction(float(c)) for f, c in zip(e, new[:, i])))
            assert abs(true - form) <= Fraction(float(y.r[0, i]))
    plain = 2.0 ** -53 * (W.abs() @ v.h[0].abs())
    assert bool((y.r[0] < 1e-2 * (plain + 1)).all()) and float(y.r.max()) < 1e-13


def _layer(W, b):
    net = cb.ConvNet([cb.Op("linear", 1, (0,), W=W, b=b, size=b.abs(), exact=True)], [(W.shape[1],), (len(W),)])
    return fb.ForwardSearch(net), net.ops[0]


def _dot(w, *parts):
    return sum(Fraction(float(a)) * sum(Fraction(float(x)) for x in xs) for a, *xs in zip(w, *parts))


def test_center_has_nearly_double_length():
    """Without symbols the error of a layer is that of the parts that are cut off, not that of a 64-bit sum."""
    rng = np.random.default_rng(5)
    W = rng.standard_normal((20, 40)) * 10.0 ** rng.uniform(-9, 0, (20, 40))
    W = torch.tensor(W.astype(np.float32), dtype=F64)
    b = torch.tensor(rng.standard_normal(20).astype(np.float32), dtype=F64)
    h, l = (torch.tensor(rng.standard_normal((1, 40)) * z) for z in (1, 1e-17))
    search, op = _layer(W, b)
    y = search._affine(op, fb.Form(h, l, [], torch.zeros(1, 40, dtype=F64)))
    for i in range(20):
        true = _dot(W[i], h[0], l[0]) + Fraction(float(b[i]))
        gap = abs(true - Fraction(float(y.h[0, i])) - Fraction(float(y.l[0, i])))
        assert gap <= Fraction(float(y.r[0, i])) and float(y.r[0, i]) < 1e-24


def _cancelling(rng, W):
    """Values whose first one is large and meets only weights 0, so that all others lie in the part that is cut off.
    The sum for the first row nearly cancels, although its terms do not."""
    x = rng.standard_normal(W.shape[1]) * 10.0 ** rng.uniform(-3, 0, W.shape[1])
    x[0] = 2.0 ** 60
    x[-1] = -float(_dot(W[0, 1:-1], x[1:-1]) / Fraction(float(W[0, -1])))
    return torch.tensor(x)


@pytest.mark.parametrize("seed", range(5))
def test_sums_that_cancel(seed):
    """The result is far smaller than the rounding of its terms, for the center and for the part of a symbol."""
    rng = np.random.default_rng(seed)
    W = torch.tensor(rng.standard_normal((1, 40)))
    W[0, 0] = 0
    search, op = _layer(W, torch.zeros(1, dtype=F64))
    for _ in range(40):
        zero, x = torch.zeros(1, 40, dtype=F64), _cancelling(rng, W)
        y = search._affine(op, fb.Form(zero, zero, [(0, x[None])], zero))
        assert abs(_dot(W[0], x) - Fraction(float(y.G[0][1]))) <= Fraction(float(y.r))
        y = search._affine(op, fb.Form(x[None], zero, [], zero))
        assert abs(_dot(W[0], x) - Fraction(float(y.h)) - Fraction(float(y.l))) <= Fraction(float(y.r))


def test_sum_against_exact_arithmetic():
    """The two values hold different symbols, as after two branches. Each symbol has to keep its number."""
    rng = np.random.default_rng(7)
    for exponent in (0, -17):
        def value(*blocks):
            G = [(start, torch.tensor(rng.standard_normal((n, 30)) * 10.0 ** exponent)) for start, n in blocks]
            return fb.Form(*(torch.tensor(rng.standard_normal((1, 30)) * z) for z in (1, 1e-17)), G,
                           torch.zeros(1, 30, dtype=F64))
        for blocks in (((0, 3), (3, 2)), ((0, 2), (5, 4))), (((0, 3),), ((0, 3),)), ((), ()):
            v, w = (value(*b) for b in blocks)
            y = fb.ForwardSearch(cb.ConvNet([], [(30,)]))._sum(v, w)
            for _ in range(5):
                e = [Fraction(int(s)) for s in rng.choice([-1, 1], 9)]
                a, b, c = ([Fraction(float(f.h[0, i])) + Fraction(float(f.l[0, i])) + sum(
                    e[start + k] * Fraction(float(g[i])) for start, block in f.G for k, g in enumerate(block))
                    for i in range(30)] for f in (v, w, y))
                assert all(abs(p + q - z) <= Fraction(float(d)) for p, q, z, d in zip(a, b, c, y.r[0]))


def _holds(form, e, value):
    """Whether the form with these symbols, some new ones free, can take the exact values."""
    old = len(e)
    for i, true in enumerate(value):
        h = Fraction(float(form.h.flatten()[i])) + Fraction(float(form.l.flatten()[i]))
        free = Fraction(float(form.r.flatten()[i]))
        for start, block in form.G:
            for k, g in enumerate(block.flatten(1)[:, i].tolist()):
                if start + k < old:
                    h += e[start + k] * Fraction(g)
                else:
                    free += abs(Fraction(g))
        if abs(true - h) > free:
            return False
    return True


@pytest.mark.parametrize("kind", ["relu", "maxpool"])
@pytest.mark.parametrize("room", [10 ** 9, 0])
def test_relu_and_maximum_against_exact_arithmetic(kind, room):
    """Many entries lie at or next to the kink, or tie. ``room`` 0 leaves no symbol, so all goes into the radius."""
    rng = np.random.default_rng(3)
    shape, out = (2, 4, 4), (2, 4, 4) if kind == "relu" else (2, 2, 2)
    net = cb.ConvNet([cb.Op(kind, 1, (0,), kernel=(2, 2), stride=(2, 2))], [shape, out])
    for t in range(30):
        h = torch.tensor(rng.integers(-2, 3, (1, *shape)) * 0.5 + rng.choice([0, 1e-16, 1e-3], (1, *shape)))
        G = torch.tensor(rng.standard_normal((3, *shape)) * rng.choice([0, 1e-16, 1e-3, 1], (3, 1, 1, 1)))
        small = torch.tensor(rng.standard_normal((1, *shape)) * 1e-17)
        v = fb.Form(h, small, [(0, G)], small.abs() * float(rng.choice([0, 1, 10])))
        search = fb.ForwardSearch(net)
        search.count, search.room = 3, lambda entries, used: room
        y = (search._relu if kind == "relu" else search._maximum)(net.ops[0], v)
        for _ in range(8):
            e = [Fraction(float(s)) for s in rng.choice([-1, -0.5, 0, 1], 3)]
            x = [Fraction(float(a)) + Fraction(float(b)) + sum(f * Fraction(float(c)) for f, c in zip(e, column))
                 + int(s) * Fraction(float(d)) for a, b, column, d, s in zip(
                     v.h.flatten(), v.l.flatten(), G.flatten(1).T.tolist(), v.r.flatten(), rng.choice([-1, 1], 32))]
            if kind == "relu":
                true = [max(z, Fraction(0)) for z in x]
            else:
                cube = np.array(x, dtype=object).reshape(shape)
                true = [max(cube[c, i:i + 2, j:j + 2].flatten()) for c in range(2) for i in (0, 2) for j in (0, 2)]
            assert _holds(y, e, true)


@pytest.mark.parametrize("low", [1e-3, 1e-9, 1e-14])
def test_relu_at_its_upper_end(low):
    """An input that hardly gets negative: the error of the line is far below the rounding of the center."""
    rng = np.random.default_rng(11)
    G = torch.tensor(rng.standard_normal((3, 400)))
    h = G.abs().sum(0, keepdim=True) * (1 - low)
    net = cb.ConvNet([cb.Op("relu", 1, (0,))], [(400,), (400,)])
    search = fb.ForwardSearch(net)
    search.count, search.room = 3, lambda entries, used: 0
    zero = torch.zeros(1, 400, dtype=F64)
    y = search._relu(net.ops[0], fb.Form(h, zero, [(0, G)], zero))
    for i in range(400):                                            # each input at the end of its own range
        e = [Fraction(int(s)) for s in G[:, i].sign()]
        parts = [Fraction(float(h[0, i]))] + [f * Fraction(float(g)) for f, g in zip(e, G[:, i])]
        form = [Fraction(float(z[0, i])) for z in (y.h, y.l)]
        form += [f * Fraction(float(g)) for f, g in zip(e, y.G[0][1][:, i])]
        assert abs(max(sum(parts), 0) - sum(form)) <= Fraction(float(y.r[0, i]))


@pytest.mark.parametrize("low,part", [(1e-9, 0.0), (0.0, 1e-36)])
def test_maximum_of_values_that_nearly_tie(low, part):
    """The values tie in h. Their low parts, or the parts of the symbol, differ by much less than the size of l."""
    rng = np.random.default_rng(13)
    net = cb.ConvNet([cb.Op("maxpool", 1, (0,), kernel=(2, 2), stride=(2, 2))], [(1, 40, 40), (1, 20, 20)])
    search = fb.ForwardSearch(net)
    search.room = lambda entries, used: 0
    h = torch.tensor(np.repeat(np.repeat(rng.standard_normal((1, 1, 20, 20)), 2, 2), 2, 3))
    l = torch.tensor(np.repeat(np.repeat(rng.standard_normal((1, 1, 20, 20)), 2, 2), 2, 3) * 1e-17
                     * (1 + low * rng.random((1, 1, 40, 40))))
    G = torch.tensor(rng.standard_normal((1, 1, 40, 40)) * part)
    search.count = 1
    y = search._maximum(net.ops[0], fb.Form(h, l, [(0, G)], torch.zeros_like(h)))
    new = y.G[0][1]
    assert search.count == 1
    for i in range(20):
        for j in range(20):
            for e in (-1, 1):
                true = max(sum(Fraction(float(z[0, 0, a, b])) for z in (h, l, e * G))
                           for a in (2 * i, 2 * i + 1) for b in (2 * j, 2 * j + 1))
                form = sum(Fraction(float(z[0, 0, i, j])) for z in (y.h, y.l, e * new))
                assert abs(true - form) <= Fraction(float(y.r[0, 0, i, j]))


@pytest.mark.parametrize("kind", ["relu", "maxpool"])
def test_inputs_below_the_normal_numbers_before_a_large_weight(kind):
    """The products of a ReLU and of a maximum lose up to half of 2^-1074 on such inputs, and the weight -1e300
    makes the loss as large as the output. A lower bound may not lie above the least output."""
    least, W = 2.0 ** -1074, -1e300
    def last(k):
        zero = torch.zeros(1, dtype=torch.float64)
        return cb.Op("linear", k + 1, (k,), W=torch.tensor([[W]], dtype=torch.float64), b=zero, size=zero, exact=True)
    if kind == "relu":
        net, lb, ub = cb.ConvNet([cb.Op("relu", 1, (0,)), last(1)], [(1,), (1,), (1,)]), [-1], [1]
    else:
        ops = [cb.Op("maxpool", 1, (0,), kernel=(2, 2), stride=(1, 1)), cb.Op("view", 2, (1,)), last(2)]
        net, lb, ub = cb.ConvNet(ops, [(1, 2, 2), (1, 1, 1), (1,), (1,)]), [4, 2, 3, 0], [4, 2, 4, 5]
    low = fb.ForwardSearch(net).bound(np.array(lb) * least, np.array(ub) * least, np.array([[1.0]]), np.array([0.0]))
    assert Fraction(float(low[0][0])) <= Fraction(W) * max(ub) * Fraction(least)


def test_blocks_keep_their_symbols(monkeypatch):
    """A layer may cut a block into several ones when its output is large."""
    rng = np.random.default_rng(17)
    W, b = (torch.tensor(rng.standard_normal(s)) for s in ((6, 8), (6,)))
    search, op = _layer(W, b)
    zero = torch.zeros(1, 8, dtype=F64)
    v = fb.Form(zero, zero, [(start, torch.tensor(rng.standard_normal((n, 8)))) for start, n in ((0, 7), (9, 4))], zero)
    monkeypatch.setattr(fb.ForwardSearch, "_length", staticmethod(lambda shape: 3))
    y = search._affine(op, v)
    assert [(start, len(g)) for start, g in y.G] == [(0, 3), (3, 3), (6, 1), (9, 3), (12, 1)]
    for start, g in y.G:
        old = torch.cat([v.G[0][1], torch.zeros(2, 8, dtype=F64), v.G[1][1]])[start:start + len(g)]
        assert torch.allclose(g, old @ W.T, atol=1e-12)


# ---- whole networks ----


@pytest.mark.parametrize("seed", range(6))
def test_bounds_hold_and_are_close(tmp_path, seed):
    net = cb.load_conv_onnx(_net(tmp_path, seed))
    lb, ub = _box(seed, 4, 0.05)
    for k in range(3):
        row = torch.eye(3, dtype=F64)[k] - torch.eye(3, dtype=F64)[(k + 1) % 3]
        best = _least(net, lb, ub, row)
        low = float(fb.ForwardSearch(net).bound(lb, ub, row[None], torch.zeros(1, dtype=F64))[0])
        assert best - 0.5 < low <= best


@pytest.mark.parametrize("seed", range(6))
def test_no_false_proof_next_to_the_best_point(tmp_path, seed):
    """The limit lies just above the least value found, so a proof would be wrong. Below it one is found by splits."""
    net = cb.load_conv_onnx(_net(tmp_path, seed))
    lb, ub = _box(seed, 5, 0.4)
    row = torch.tensor([1.0, -1.0, 0.3], dtype=F64)
    best = _least(net, lb, ub, row)
    search = fb.ForwardSearch(net)
    assert not search.prove(lb, ub, row[None], [best + 1e-9], parts=60)
    assert search.prove(lb, ub, row[None], [best - 0.3], parts=2000)


def test_cases_need_one_row_each(tmp_path):
    net = cb.load_conv_onnx(_net(tmp_path, 1))
    lb, ub = _box(1, 4, 0.05)
    row = torch.tensor([1.0, -1.0, 0.3], dtype=F64)
    best, search = _least(net, lb, ub, row), fb.ForwardSearch(net)
    G, g = torch.stack([row, row]), [best - 0.3, best + 0.1]
    assert search.prove(lb, ub, G, g, cases=[0, 0])                 # one row of the case holds
    assert not search.prove(lb, ub, G, g, cases=[0, 1], parts=30)


def test_a_center_that_is_a_counterexample_ends_the_search(tmp_path):
    net = cb.load_conv_onnx(_net(tmp_path, 2))
    lb, ub = _box(2, 4, 0.05)
    search = fb.ForwardSearch(net)
    assert not search.prove(lb, ub, [[0.0, 0.0, 1.0]], [1e6]) and search.parts == 1
    assert np.all(search.witness >= lb) and np.all(search.witness <= ub)


def test_the_search_finds_counterexamples(tmp_path):
    """The limit is a little above the least value: only a small part of the box is unsafe."""
    for seed in range(4):
        net = cb.load_conv_onnx(_net(tmp_path, seed))
        lb, ub = _box(seed, 4, 0.3)
        row = torch.tensor([1.0, -1.0, 0.3], dtype=F64)
        limit, search = _least(net, lb, ub, row) + 1e-3, fb.ForwardSearch(net)
        assert not search.prove(lb, ub, row[None], [limit], parts=200)
        y = net.forward(torch.tensor(search.witness).reshape(1, 2, 9, 9))[len(net.shapes) - 1][0]
        assert float(y @ row) <= limit and (search.witness >= lb).all() and (search.witness <= ub).all()


def test_few_symbols_are_coarser_but_sound(tmp_path):
    net = cb.load_conv_onnx(_net(tmp_path, 3))
    lb, ub = _box(3, 5, 0.2)
    row = torch.tensor([[1.0, -1.0, 0.0]], dtype=F64)
    free, tight = (fb.ForwardSearch(net, memory=m) for m in (2 ** 30, 8 * 64 * 6))
    zero = torch.zeros(1, dtype=F64)
    fine, coarse = (float(s.bound(lb, ub, row, zero)[0]) for s in (free, tight))
    assert coarse < fine <= _least(net, lb, ub, row[0]) and tight.count < free.count


def test_a_box_with_too_many_changes_is_left_alone(tmp_path):
    net = cb.load_conv_onnx(_net(tmp_path, 4))
    lb, ub = _box(4, 100, 0.01)
    search = fb.ForwardSearch(net, most=99)
    assert not search.prove(lb, ub, [[1.0, 0.0, 0.0]], [-1e6]) and search.parts == 0
    assert fb.ForwardSearch(net, most=100).prove(lb, ub, [[1.0, 0.0, 0.0]], [-1e6])


def test_the_limit_stops_the_search(tmp_path):
    net = cb.load_conv_onnx(_net(tmp_path, 4))
    lb, ub = _box(4, 5, 0.4)
    assert not fb.ForwardSearch(net).prove(lb, ub, [[1.0, 0.0, 0.0]], [-1e6], seconds=0.0)


def test_folded_normalization_is_not_exact(tmp_path):
    """The weights of a normalization that is multiplied into its layer are rounded. The error has to count that."""
    def add(nodes, weights):
        at = next(i for i, n in enumerate(nodes) if n.output[0] == "c1")
        nodes[at].output[0] = "c1raw"
        for name, x in (("bs", [0.7, 1.1, 1.3, 0.9]), ("bb", [0.1, 0.2, 0.3, 0.4]), ("bm", [0.3, -0.2, 0.1, 0.7]),
                        ("bv", [0.6, 1.7, 1.2, 0.8])):
            weights[name] = np.asarray(x, dtype=np.float32)
        nodes.insert(at + 1, helper.make_node("BatchNormalization", ["c1raw", "bs", "bb", "bm", "bv"], ["c1"]))
    net = cb.load_conv_onnx(_net(tmp_path, 5, extra=add))
    assert [op.exact for op in net.ops if op.kind == "conv"] == [False, True, True]
    lb, _ = _box(5, 0, 0.0)
    search = fb.ForwardSearch(net)
    v = search._start(torch.tensor(lb), torch.tensor(lb))
    assert float(search._affine(net.ops[0], v).r.max()) > 1e-17


@pytest.mark.parametrize("more", [dict(pads=[1, 1, 1, 1]), dict(ceil_mode=1), dict(dilations=[2, 2])])
def test_other_maxima_are_refused(tmp_path, more):
    def change(nodes, weights):
        node = next(n for n in nodes if n.op_type == "MaxPool")
        node.attribute.extend([helper.make_attribute(k, v) for k, v in more.items()])
    with pytest.raises(NotImplementedError):
        cb.load_conv_onnx(_net(tmp_path, 0, extra=change))


def test_the_backward_engine_refuses_a_maximum(tmp_path):
    with pytest.raises(NotImplementedError):
        cb.Search(cb.load_conv_onnx(_net(tmp_path, 0)))
