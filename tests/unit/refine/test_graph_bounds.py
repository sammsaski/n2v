"""Bounds and splits over operation graphs (n2v.refine.graph, graph_bounds, graph_split).

A bound that is too tight is the error that matters, so the tests compare
with values of the network: many points of each box, its corners, and exact
fractions where the rounding decides."""

import itertools
import math
from fractions import Fraction

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from n2v.refine.graph import Convolution, GraphNet, LastAxis, Matrix, Op, agrees, lower_graph
from n2v.refine.graph_bounds import _LOST, GraphBatch, _least_quadratic, _lines, _range
from n2v.refine.graph_split import Region, _cut, _sums, verify_regions
from n2v.refine.types import LinearSpec, Status
from n2v.utils.model_loader import load_onnx

N = 6           # inputs of the random networks


class Net:
    """Writes an ONNX file node by node."""

    def __init__(self, rng, inputs=N):
        self.rng, self.nodes, self.constants, self.inputs = rng, [], [], inputs

    def constant(self, value, kind=np.float32):
        name = f"c{len(self.constants)}"
        self.constants.append(numpy_helper.from_array(np.asarray(value, dtype=kind), name))
        return name

    def __call__(self, kind, *inputs, outputs=1, **options):
        names = [f"v{len(self.nodes)}_{i}" for i in range(outputs)]
        self.nodes.append(helper.make_node(kind, list(inputs), names, **options))
        return names[0] if outputs == 1 else names

    def normal(self, *shape, scale=1.0):
        return self.constant(self.rng.normal(size=shape) * scale)

    def gemm(self, x, a, b):
        return self("Gemm", x, self.normal(a, b, scale=1.5 / np.sqrt(a)), self.normal(b, scale=0.3), transB=0)

    def save(self, path, out, width):
        graph = helper.make_graph(self.nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, self.inputs])],
                                  [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, width])], self.constants)
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), str(path))
        return str(path)


def dense(net):
    """ReLU layers with a residual sum, a slice and a concatenation."""
    a = net("Relu", net.gemm("x", N, 8))
    b = net("Relu", net("Add", net.gemm(a, 8, 8), net.gemm("x", N, 8)))
    part = net("Slice", "x", *(net.constant([i], np.int64) for i in (1, 4, 1)))
    joined = net("Concat", b, net("Neg", part), axis=1)
    return net.gemm(joined, 11, 3), 3


def products(net):
    """Products, squares, a division and sums, as in a Lyapunov condition."""
    a = net("Sub", net("Relu", net.gemm("x", N, 4)), net("Relu", net("MatMul", net.normal(4), net.normal(4, 4))))
    P = net("Add", net("MatMul", net.normal(4, 4), net.normal(4, 4)), net.normal(4, 4))     # a computed matrix
    form = net("ReduceSum", net("Mul", a, net("MatMul", a, P)), net.constant([1], np.int64), keepdims=1)
    square = net("Pow", net.gemm("x", N, 4), net.constant(2.0))
    same = net("Mul", a, a)
    under = net("Add", net("ReduceSum", square, net.constant([1], np.int64), keepdims=1), net.constant([1.5]))
    ratio = net("Div", net("Sub", same, square), under)
    cube = net("Pow", net("Sub", square, same), net.constant(3.0))
    halves = net("Div", net("Gather", "x", net.constant([3, 0], np.int64), axis=1), net.constant(3.0))
    return net("Concat", form, ratio, halves, cube, axis=1), 11


def curves(net):
    """Sigmoid and tanh between linear layers, a split and a transposition."""
    a = net("Sigmoid", net.gemm("x", N, 6))
    first, second = net("Split", net("Reshape", a, net.constant([1, 2, 3], np.int64)), net.constant([1, 1], np.int64),
                        outputs=2, axis=1)
    b = net("Tanh", net("Add", first, net("Mul", second, net.constant(-1.7))))
    turned = net("Transpose", net("Reshape", net.gemm("x", N, 6), net.constant([1, 3, 2], np.int64)), perm=[0, 2, 1])
    c = net("Reshape", net("Sub", net("MatMul", turned, net.normal(3, 3)), b), net.constant([1, 6], np.int64))
    return net.gemm(net("Relu", c), 6, 2), 2


def images(net):
    """Convolutions, transposed ones, and normalizations."""
    x = net("Reshape", net.gemm("x", N, 18), net.constant([1, 2, 3, 3], np.int64))
    up = net("ConvTranspose", x, net.normal(2, 3, 3, 3, scale=0.4), net.normal(3), strides=[2, 2], pads=[1, 1, 1, 1],
             output_padding=[1, 1])
    scale = [net.constant(np.abs(net.rng.normal(size=3)) + 0.5) for _ in range(2)]
    up = net("BatchNormalization", up, scale[0], net.normal(3), net.normal(3), scale[1])
    down = net("Conv", net("Relu", up), net.normal(4, 3, 3, 3, scale=0.4), net.normal(4), strides=[2, 2], pads=[1, 1, 1, 1])
    return net.gemm(net("Relu", net("Flatten", down, axis=1)), 36, 2), 2


def flows(net):
    """Sines and cosines times products, as in the equations of a power grid, and products with constant vectors."""
    v, w = net("Sigmoid", net.gemm("x", N, 4)), net.gemm("x", N, 4)
    pairs = net("Mul", v, net("Relu", w))
    real, imaginary = net("Mul", pairs, net("Cos", w)), net("Mul", pairs, net("Sin", w))
    column = net("Transpose", net("Concat", real, imaginary, axis=1), perm=[1, 0])
    first = net("Transpose", net("MatMul", net.normal(3, 8), column), perm=[1, 0])
    row = net("Reshape", imaginary, net.constant([4], np.int64))
    second = net("Reshape", net("MatMul", net("Reshape", real, net.constant([1, 2, 2], np.int64)), net.normal(2)),
                 net.constant([1, 2], np.int64))
    third = net("Reshape", net("Concat", net("MatMul", net.normal(2, 4), row), net("MatMul", row, net.normal(4, 1)),
                               net("MatMul", net.normal(4), net("Reshape", real, net.constant([4, 1], np.int64))), axis=0),
                net.constant([1, 4], np.int64))
    return net("Concat", first, second, third, axis=1), 9


def bends(net):
    """Layers that are sums of ReLUs: the larger and the least of numbers, absolute values and limits."""
    a, b = net("LeakyRelu", net.gemm("x", N, 4), alpha=0.1), net("Abs", net.gemm("x", N, 4))
    inside = net("Clip", net.gemm("x", N, 4), net.constant(-0.3), net.constant(0.4))
    top = net("Max", a, b, net.constant(0.2))
    low = net("Min", net("Neg", b), inside)
    ends = net("Sub", net("ReduceMax", top, axes=[1], keepdims=1), net("ReduceMin", low, axes=[1], keepdims=1))
    mean = net("ReduceMean", net("Mul", a, inside), axes=[1], keepdims=1)
    return net("Concat", top, low, ends, mean, axis=1), 10


def pools(net):
    """The largest entries and the means of windows of an image, and an image of twice the size."""
    x = net("Reshape", net.gemm("x", N, 32), net.constant([1, 2, 4, 4], np.int64))
    most = net("MaxPool", x, kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
    mean = net("AveragePool", net("Relu", x), kernel_shape=[2, 2], strides=[2, 2])
    whole = net("GlobalAveragePool", net("Mul", most, mean))
    return net("Concat", *(net("Flatten", v, axis=1) for v in (most, net("Sub", mean, most), whole)), axis=1), 18


BUILDERS = [dense, products, curves, images, flows, bends, pools]


def lowered(tmp_path, build, seed):
    net = Net(np.random.default_rng(seed))
    path = net.save(tmp_path / "net.onnx", *build(net))
    model, reasons = load_onnx(path).eval(), []
    graph = lower_graph(model, (1, N), reasons)
    assert graph is not None, reasons
    return graph, model


def boxes(rng, count, width):
    centre, half = rng.normal(size=(count, N)), rng.random((count, N)) * width
    half[:, 2] = 0.0                            # one input does not change
    return centre - half, centre + half


def points(rng, lb, ub, count):
    corners = np.array(list(itertools.product([0.0, 1.0], repeat=len(lb))))
    t = np.vstack([corners, rng.random((count, len(lb)))])
    return np.clip(lb + t * (ub - lb), lb, ub)


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("seed", range(3))
def test_the_operations_are_the_network(tmp_path, build, seed):
    graph, model = lowered(tmp_path, build, seed)
    x = torch.as_tensor(np.random.default_rng(seed).normal(size=(20, N)))
    double = model.double()
    theirs = torch.cat([double(row[None]).reshape(1, -1) for row in x])
    assert torch.allclose(graph(x), theirs, rtol=1e-5, atol=1e-5)      # OnnxCast and constants are float32 there


@pytest.mark.parametrize("tighten", [False, True])
@pytest.mark.parametrize("width", [1.0, 0.1, 1e-3])
@pytest.mark.parametrize("build", BUILDERS)
def test_values_stay_inside_the_bounds(tmp_path, build, width, tighten):
    for seed in range(4):
        rng = np.random.default_rng(seed)
        graph, _ = lowered(tmp_path, build, seed)
        lb, ub = boxes(rng, 5, width)
        batch = GraphBatch(graph, lb, ub, tighten=tighten)
        m = graph.outputs
        rows = torch.as_tensor(np.vstack([np.eye(m), -np.eye(m), rng.normal(size=(4, m))])).expand(5, -1, -1)
        g = torch.as_tensor(rng.normal(size=(5, rows.shape[1])))
        margin, C = batch.outputs(rows, g)
        assert torch.isfinite(margin).all()
        for i in range(5):
            x = torch.as_tensor(points(rng, lb[i], ub[i], 10_000))
            values = graph.values(x)
            for j, v in enumerate(values):
                assert (v >= batch.lo[j][i]).all() and (v <= batch.hi[j][i]).all(), (j, graph.ops[j].kind)
            y = values[-1] @ rows[i].T - g[i]
            assert (y >= margin[i]).all()
            # The linear function, whose least value on the box is the margin.
            line = x @ C[i].T
            ends = torch.minimum(C[i] * torch.as_tensor(lb[i]), C[i] * torch.as_tensor(ub[i])).sum(-1)
            assert (y >= margin[i] + line - ends - 1e-13 * (1 + line.abs() + ends.abs())).all()
            if width == 1e-3:                       # and they are close to the values
                assert (y.amin(0) - margin[i] < 0.05 + 0.005 * y.abs().amax(0)).all()


@pytest.mark.parametrize("kind", ["relu", "square", "cube", "reciprocal", "sigmoid", "tanh", "sin", "cos", "floor"])
def test_lines_hold_on_their_interval(kind):
    rng = np.random.default_rng(0)
    l = rng.normal(size=400) * 10.0 ** rng.integers(-3, 2, 400)
    u = l + rng.random(400) * 10.0 ** rng.integers(-6, 2, 400)
    if kind == "reciprocal":
        l, u = np.abs(l) + 1e-3, np.abs(l) + 1e-3 + (u - l)
    lt, ut = torch.as_tensor(l), torch.as_tensor(u)
    slope, low, high = _lines(kind, lt, ut)
    near, far = _range(kind, lt, ut)
    f = {"relu": torch.relu, "square": torch.square, "cube": lambda x: x * x * x, "reciprocal": torch.reciprocal, "sigmoid": torch.sigmoid,
         "tanh": torch.tanh, "sin": torch.sin, "cos": torch.cos, "floor": torch.floor}[kind]
    for t in np.linspace(0, 1, 400):
        x = torch.clamp(lt + t * (ut - lt), lt, ut)
        y = f(x)
        assert (y >= near).all() and (y <= far).all()
        tiny = 1e-15 * (y.abs() + (slope * x).abs() + low.abs() + high.abs())        # the rounding of this check
        assert (y - slope * x >= low - tiny).all() and (y - slope * x <= high + tiny).all()


@pytest.mark.parametrize("kind", ["sin", "cos"])
def test_lines_of_a_wave_at_its_turns(kind):
    """Against exact numbers, for intervals that end at, or hold, a point where the curve or its slope turns."""
    import mpmath
    f = getattr(mpmath, kind)
    turns = [i * math.pi / 2 for i in range(-5, 6)]
    l = np.array([t + a for t in turns for a in (-3.0, -1.0, -1e-3, -1e-9, 0.0) for _ in range(4)])
    u = l + np.tile([1e-9, 1e-3, 1.0, 3.0], len(l) // 4)
    slope, low, high = _lines(kind, torch.as_tensor(l), torch.as_tensor(u))
    near, far = _range(kind, torch.as_tensor(l), torch.as_tensor(u))
    with mpmath.workprec(120):
        for i in range(len(l)):
            a, b, s = (mpmath.mpf(float(v)) for v in (l[i], u[i], slope[i]))
            points = [a + (b - a) * mpmath.mpf(j) / 37 for j in range(38)] + [
                mpmath.pi / 2 * j for j in range(-12, 13) if a <= mpmath.pi / 2 * j <= b]
            assert all(low[i].item() <= f(x) - s * x <= high[i].item() for x in points)
            assert all(near[i].item() <= f(x) <= far[i].item() for x in points)


@pytest.mark.parametrize("kind", ["sin", "cos"])
def test_lines_of_a_wave_are_tight(kind):
    """The distance of the two lines is at most that of a parabola with the largest curvature, plus 1 %."""
    l = torch.linspace(-7, 7, 301, dtype=torch.float64)
    for width in (1e-4, 1e-2, 0.3, 1.0):
        slope, low, high = _lines(kind, l, l + width)
        assert (high - low <= 1.01 * width ** 2 / 8 + 1e-12).all()
        near, far = _range(kind, l, l + width)
        assert (far - near <= width * (1 + width / 100) + 1e-12).all()


@pytest.mark.parametrize("kind", ["sin", "cos"])
def test_lines_of_a_wave_over_wide_and_open_intervals(kind):
    l = torch.tensor([-1e300, -np.inf, -np.inf, 5.0, -1e9, 1e15], dtype=torch.float64)
    u = torch.tensor([1e300, np.inf, 0.0, np.inf, 1e9, 1e15], dtype=torch.float64)
    slope, low, high = _lines(kind, l, u)
    near, far = _range(kind, l, u)
    assert (near >= -1 - 1e-9).all() and (far <= 1 + 1e-9).all() and (near[:5] <= -1).all() and (far[:5] >= 1).all()
    assert (slope[:5] == 0).all() and (low[:5] <= -1).all() and (high[:5] >= 1).all()
    x = torch.tensor(1e15, dtype=torch.float64)
    y = getattr(torch, kind)(x)
    assert near[5] <= y <= far[5] and torch.isfinite(slope).all() and torch.isfinite(low).all()


def test_least_quadratic_is_below_every_value():
    rng, better = np.random.default_rng(0), 0
    for k in (1, 2, 3, 6):
        e = np.vstack([np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=k))), rng.uniform(-1, 1, (3000, k))])
        for kind in range(60):
            Q = rng.normal(size=(k, k)) * 10.0 ** rng.integers(-3, 3)
            if kind % 3 == 0:
                Q = Q @ Q.T                                     # semidefinite, and turned into a matrix that is not symmetric
                Q = Q + np.triu(Q, 1) - np.tril(Q, -1)
            low = float(_least_quadratic(torch.as_tensor(Q)))
            values = np.einsum("ni,ij,nj->n", e, Q, e)
            assert low <= values.min() + 1e-13 * np.abs(Q).sum()
            better += low > -0.5 * np.abs(Q).sum()
            if kind % 3 == 0:
                assert low > -1e-6 * np.abs(Q).sum()
    assert better > 60


def test_least_quadratic_does_not_count_rows_of_zeros():
    rng = np.random.default_rng(1)
    for k in (2, 3, 6):
        Q = rng.normal(size=(20, k, k)) + np.eye(k)
        wide = np.zeros((20, k + 5, k + 5))
        wide[:, 2:2 + k, 2:2 + k] = Q
        low, same = _least_quadratic(torch.as_tensor(Q)), _least_quadratic(torch.as_tensor(wide))
        assert torch.allclose(low, same, rtol=1e-6, atol=1e-6) and (low < 0).any()


def test_a_definite_form_loses_nothing_below(tmp_path):
    """x' P x with products of two affine maps: the bound from below is the
    tangent plane at the centre, the bound from above is not."""
    net, rng = Net(np.random.default_rng(3)), np.random.default_rng(3)
    root = rng.normal(size=(N, N))
    form = net("ReduceSum", net("Mul", "x", net("MatMul", "x", net.constant(root @ root.T))), net.constant([1], np.int64), keepdims=1)
    graph = lower_graph(load_onnx(net.save(tmp_path / "n.onnx", form, 1)).eval(), (1, N))
    centre = rng.normal(size=(1, N))
    batch = GraphBatch(graph, centre - 0.5, centre + 0.5)
    rows = torch.tensor([[[1.0], [-1.0]]], dtype=torch.float64)
    margin, C = batch.outputs(rows, torch.zeros((1, 2), dtype=torch.float64))
    P = (root @ root.T).astype(np.float32).astype(np.float64)
    tangent = float((centre @ P @ centre.T).item() - 0.5 * np.abs((P + P.T) @ centre[0]).sum())
    assert abs(margin[0, 0].item() - tangent) < 1e-5 * (1 + abs(tangent))


def exact(op_values, op):
    """An operation in exact arithmetic, for lists of fractions."""
    if op.kind == "affine":
        out = [Fraction(float(b)) for b in op.b]
        for linear, x in zip(op.maps, op_values):
            W = linear.W if linear.dense else linear.W.to_dense()
            out = [o + sum(Fraction(float(w)) * v for w, v in zip(row, x) if w != 0) for o, row in zip(out, W)]
        return out
    if op.kind == "relu":
        return [max(v, Fraction(0)) for v in op_values[0]]
    if op.kind == "square":
        return [v * v for v in op_values[0]]
    if op.kind == "cube":
        return [v ** 3 for v in op_values[0]]
    if op.kind == "reciprocal":
        return [1 / v for v in op_values[0]]
    return [a * b for a, b in zip(*op_values)]


def rational(rng):
    """A network of affine maps, a product, a square, a reciprocal and a ReLU with exact entries."""
    import scipy.sparse as sp

    def affine(of, columns, rows):
        maps = tuple(Matrix(W, abs(W)) for W in (sp.csr_matrix(rng.normal(size=(rows, c)) * 1.1) for c in columns))
        b = torch.as_tensor(rng.normal(size=rows))
        return Op("affine", rows, of, maps, b, b.abs())
    ops = [Op("input", 3), affine((0,), [3], 4), Op("relu", 4, (1,)), affine((0, 2), [3, 4], 4), Op("product", 4, (2, 3)),
           Op("square", 4, (3,)), affine((4, 5), [4, 4], 4)]
    shifted = affine((5,), [4], 4)
    shifted.maps = tuple(Matrix(abs(sp.csr_matrix(m.W.numpy())), abs(sp.csr_matrix(m.W.numpy()))) for m in shifted.maps)
    shifted.b = shifted.b_size = shifted.b.abs() + 0.5
    ops += [shifted, Op("reciprocal", 4, (7,)), Op("cube", 4, (3,)), affine((6, 8, 9), [4, 4, 4], 3)]
    return GraphNet(ops)


@pytest.mark.parametrize("tighten", [False, True])
def test_exact_values_of_points_stay_inside(tighten):
    """On a box of one point the lines are exact, so only the rounding terms
    keep the exact values inside."""
    for seed in range(40):
        rng = np.random.default_rng(seed)
        net = rational(rng)
        x = rng.normal(size=(1, 3)) * 10.0 ** rng.integers(-2, 3)
        batch = GraphBatch(net, x, x, vary=np.arange(3)[None], tighten=tighten)
        values = [[Fraction(float(v)) for v in x[0]]]
        for op in net.ops[1:]:
            values.append(exact([values[j] for j in op.of], op))
        for j, v in enumerate(values):
            assert all(Fraction(float(a)) <= e <= Fraction(float(b)) for a, e, b in zip(batch.lo[j][0], v, batch.hi[j][0]))
        rows = torch.as_tensor(np.vstack([np.eye(3), -np.eye(3)]))[None]
        margin, _ = batch.outputs(rows, torch.zeros((1, 6), dtype=torch.float64))
        for low, e in zip(margin[0].tolist(), values[-1] + [-v for v in values[-1]]):
            assert Fraction(low) <= e and float(e - Fraction(low)) < 1e-6 * (1 + abs(float(e))) * 1e3


def structured_maps(rng):
    """One map of each kind that is not a dense matrix, all from 72 numbers."""
    import scipy.sparse as sp
    W = sp.random(90, 72, 0.05, format="csr", random_state=int(rng.integers(1 << 30)), data_rvs=lambda n: rng.normal(size=n) * 1.1)
    convolutions = []
    for kind, extra in ((torch.nn.Conv2d, {}), (torch.nn.ConvTranspose2d, {"output_padding": 1})):
        layer = kind(2, 4, 3, stride=2, padding=1, bias=False, dtype=torch.float64, **extra)
        layer.weight.data = torch.as_tensor(rng.normal(size=tuple(layer.weight.shape)) * 1.1)
        x = torch.zeros((1, 2, 6, 6), dtype=torch.float64)
        convolutions.append(Convolution(layer, tuple(x.shape), tuple(layer(x).shape)))
    maps = [Matrix(W, abs(W)), LastAxis(rng.normal(size=(8, 5)) * 1.1, 9), *convolutions]
    assert not maps[0].dense
    return maps


def test_sizes_and_transposes_of_every_map():
    """`size` covers |W x| for every choice of signs, and `adjoint` is the
    transpose of `forward`."""
    rng = np.random.default_rng(0)
    for linear in structured_maps(rng):
        x = torch.as_tensor(np.abs(rng.normal(size=(200, 72))) * 10.0 ** rng.integers(-3, 3, (200, 72)))
        signs = torch.as_tensor(rng.choice([-1.0, 1.0], (200, 72)))
        W = linear.forward(torch.eye(72, dtype=torch.float64)).T
        assert torch.allclose(linear.size(x), x @ W.abs().T, rtol=1e-12)
        assert (linear.forward(x * signs).abs() <= linear.size(x) * (1 + 1e-12)).all()
        rows = torch.as_tensor(rng.normal(size=(7, linear.rows)))
        assert torch.allclose(linear.adjoint(rows), rows @ W, rtol=1e-12, atol=1e-12)


def test_exact_values_through_sparse_maps_and_convolutions():
    """As above, for maps that are applied as functions, on boxes of a point."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        for linear in structured_maps(rng):
            b = torch.as_tensor(rng.normal(size=linear.rows))
            last = rng.normal(size=(2, linear.rows)) * 1.1
            zero = torch.zeros(2, dtype=torch.float64)
            import scipy.sparse as sp
            net = GraphNet([Op("input", 72), Op("affine", linear.rows, (0,), (linear,), b, b.abs()), Op("square", linear.rows, (1,)),
                            Op("affine", 2, (2,), (Matrix(sp.csr_matrix(last), sp.csr_matrix(np.abs(last))),), zero, zero)])
            x = rng.normal(size=(1, 72)) * 10.0 ** rng.integers(-1, 3)
            W = linear.forward(torch.eye(72, dtype=torch.float64)).T.numpy()
            y = [Fraction(float(c)) + sum(Fraction(float(w)) * Fraction(float(v)) for w, v in zip(row, x[0]) if w != 0)
                 for c, row in zip(b, W)]
            out = [sum(Fraction(float(w)) * v * v for w, v in zip(row, y)) for row in last]
            batch = GraphBatch(net, x, x, vary=np.arange(2)[None])
            assert all(Fraction(float(l)) <= e <= Fraction(float(u)) for l, e, u in zip(batch.lo[1][0], y, batch.hi[1][0]))
            margin, _ = batch.outputs(torch.as_tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]]).double(),
                                      torch.zeros((1, 4), dtype=torch.float64))
            assert all(Fraction(float(l)) <= e for l, e in zip(margin[0], out + [-e for e in out]))


def test_sums_that_cancel_keep_their_rounding_error():
    """W x + b is almost 0 here. Its rounding error has the size of the parts
    of the sum, not of the result."""
    import scipy.sparse as sp
    outside = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        W, x = rng.normal(size=(5, 7)), rng.normal(size=(1, 7)) * 10.0 ** rng.integers(-1, 4)
        b = torch.as_tensor(-(W @ x[0]))
        net = GraphNet([Op("input", 7), Op("affine", 5, (0,), (Matrix(sp.csr_matrix(W), sp.csr_matrix(np.abs(W))),), b, b.abs())])
        batch = GraphBatch(net, x, x, vary=np.arange(2)[None])
        y = [sum(Fraction(float(w)) * Fraction(float(v)) for w, v in zip(row, x[0])) + Fraction(float(c)) for row, c in zip(W, b)]
        assert all(Fraction(float(l)) <= e <= Fraction(float(u)) for l, e, u in zip(batch.lo[1][0], y, batch.hi[1][0]))
        rows = torch.as_tensor(np.vstack([np.eye(5), -np.eye(5)]))[None]
        margin, _ = batch.outputs(rows, torch.zeros((1, 10), dtype=torch.float64))
        assert all(Fraction(float(l)) <= e for l, e in zip(margin[0], y + [-e for e in y]))
        outside += sum(e != Fraction(float(c)) for e, c in zip(y, batch.c[1][0]))
    assert outside > 50             # the computed centres alone are wrong


def test_error_of_every_step_is_counted():
    """The slack is at least the error that each kind of step can make."""
    rng = np.random.default_rng(1)
    net = rational(rng)
    x = rng.normal(size=(1, 3))
    batch = GraphBatch(net, x, x, vary=np.arange(3)[None])
    for j in range(1, len(net.ops)):
        # A ReLU of a negative number is 0 without an error. Its size has only the reserve for tiny products.
        assert (batch.hi[j] - batch.lo[j] >= 2.0 ** -52 * (batch.size[j] - 2 * _LOST)).all(), net.ops[j].kind
    low, _ = batch.outputs(torch.eye(3, dtype=torch.float64)[None], torch.zeros((1, 3), dtype=torch.float64))
    assert (net(torch.as_tensor(x)) - low >= 2.0 ** -50 * batch.size[-1]).all()


def test_a_reciprocal_of_an_interval_with_zero_proves_nothing(tmp_path):
    net = Net(np.random.default_rng(0))
    out = net("Div", net.gemm("x", N, 2), net("Gather", "x", net.constant([0], np.int64), axis=1))
    graph = lower_graph(load_onnx(net.save(tmp_path / "n.onnx", out, 2)).eval(), (1, N))
    lb, ub = -np.ones((2, N)), np.ones((2, N))
    lb[1] = 0.5
    margin, _ = GraphBatch(graph, lb, ub).outputs(torch.zeros((2, 1, 2), dtype=torch.float64), -torch.ones((2, 1), dtype=torch.float64))
    assert not margin[0] > 0 and margin[1] > 0


def test_boxes_that_change_in_different_inputs_share_a_wave(tmp_path):
    """Each box has its own columns, also when it has fewer than others."""
    rng = np.random.default_rng(4)
    for build in BUILDERS:
        graph, _ = lowered(tmp_path, build, 4)
        lb, ub = boxes(rng, 8, 0.4)
        for i in range(8):
            still = rng.random(N) < i / 8
            ub[i, still] = lb[i, still]
        rows = torch.as_tensor(rng.normal(size=(8, 3, graph.outputs)))
        margin, C = GraphBatch(graph, lb, ub).outputs(rows, torch.zeros((8, 3), dtype=torch.float64))
        for i in range(8):
            y = graph(torch.as_tensor(points(rng, lb[i], ub[i], 3000))) @ rows[i].T
            assert (y >= margin[i]).all()
            alone, D = GraphBatch(graph, lb[i:i + 1], ub[i:i + 1]).outputs(rows[i:i + 1], torch.zeros((1, 3), dtype=torch.float64))
            assert torch.allclose(alone[0], margin[i], rtol=1e-6, atol=1e-6) and torch.allclose(D[0], C[i], rtol=1e-6, atol=1e-6)
        # In one search, with a false and a clear property on each box.
        values = [least(graph, rows[i, 0].numpy(), lb[i], ub[i], rng, 3000) for i in range(8)]
        regions = [Region(lb[i], ub[i], [LinearSpec(rows[i, :1].numpy(), np.array([values[i] + shift * (1 + abs(values[i]))]))])
                   for shift in (1e-9, -0.5) for i in range(8)]
        found = verify_regions(graph, regions, 20.0, max_boxes=4000).status
        assert Status.UNSAT not in found[:8] and Status.SAT not in found[8:] and found[8:].count(Status.UNSAT) >= 5


def test_unknown_parts_are_refused(tmp_path):
    for build in (lambda net: (net("Erf", net.gemm("x", N, 2)), 2), lambda net: (net("Softmax", net.gemm("x", N, 2)), 2),
                  lambda net: (net("MatMul", net("Reshape", net.gemm("x", N, 4), net.constant([1, 2, 2], np.int64)),
                                   net("Reshape", net.gemm("x", N, 4), net.constant([1, 2, 2], np.int64))), 4)):
        net, reasons = Net(np.random.default_rng(0)), []
        path = net.save(tmp_path / "n.onnx", *build(net))
        assert lower_graph(load_onnx(path).eval(), (1, N), reasons) is None and len(reasons) == 1


def test_a_mean_of_rows_is_not_taken_for_a_move(tmp_path, monkeypatch):
    """The mean of the entries 0 and 2 of a tensor has the number 1, but it is
    not entry 1."""
    import n2v.refine.graph as module
    net = Net(np.random.default_rng(0))
    out = net("Flatten", net("Transpose", net("Reshape", "x", net.constant([1, 3, 2], np.int64)), perm=[0, 1, 2]), axis=1)
    model = load_onnx(net.save(tmp_path / "n.onnx", out, 6)).eval()
    assert lower_graph(model, (1, N)) is not None
    kind = next(type(m) for m in model.modules() if "Transpose" in type(m).__name__)
    monkeypatch.setattr(kind, "forward", lambda self, x, *a: (x + x.flip(1)) / 2)      # rows 0 and 2 to row 1
    assert kind in module._MOVES
    assert lower_graph(model, (1, N)) is None


def test_an_angle_reduced_by_whole_turns(tmp_path):
    """x - 6.25 floor(x / 6.25) for angles on both sides of a jump, and away from it."""
    net = Net(np.random.default_rng(0))
    turn = net.constant(6.25)
    out = net("Sub", "x", net("Mul", net("Floor", net("Div", "x", turn)), turn))
    model = load_onnx(net.save(tmp_path / "n.onnx", out, N)).eval()
    reasons = []
    graph = lower_graph(model, (1, N), reasons)
    assert graph is not None, reasons
    middle = np.array([[0.0, 1.0, 6.25, -6.0, 20.0, 12.5]])
    assert agrees(graph, model, (1, N), middle[0] - 0.7, middle[0] + 0.7)
    batch = GraphBatch(graph, middle - 0.5, middle + 0.5)
    lo, hi = batch.lo[-1][0], batch.hi[-1][0]
    x = torch.as_tensor(middle - 0.5 + np.linspace(0, 1, 1001)[:, None])
    y = graph(x)
    assert (y >= lo).all() and (y <= hi).all()
    assert ((hi - lo)[[1, 4]] < 1.001).all() and ((hi - lo)[[0, 2, 5]] > 6).all()


def test_agrees_notices_another_network(tmp_path):
    graph, model = lowered(tmp_path, dense, 0)
    assert agrees(graph, model, (1, N), np.zeros(N), np.ones(N))
    other, _ = lowered(tmp_path, dense, 1)
    assert not agrees(other, model, (1, N), np.zeros(N), np.ones(N))


# ---- splits ----


def least(graph, row, lb, ub, rng, count=20_000):
    """The least sampled value of a row, with a few steps toward it."""
    x = points(rng, lb, ub, count)
    y = graph(torch.as_tensor(x)).numpy() @ row
    best, value = x[y.argmin()], y.min()
    for scale in (0.1, 0.03, 0.01, 0.003, 0.001):
        near = np.clip(best + scale * (ub - lb) * rng.uniform(-1, 1, (4000, len(lb))), lb, ub)
        y = graph(torch.as_tensor(near)).numpy() @ row
        if y.min() < value:
            best, value = near[y.argmin()], y.min()
    return value


@pytest.mark.parametrize("build", BUILDERS)
def test_false_properties_are_never_proved_and_clear_ones_are(tmp_path, build):
    """The unsafe set starts just above, or far below, the least sampled value."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        graph, _ = lowered(tmp_path, build, seed)
        lb, ub = boxes(rng, 6, 0.2)
        rows, regions = rng.normal(size=(6, graph.outputs)), []
        values = [least(graph, row, l, u, rng) for row, l, u in zip(rows, lb, ub)]
        for shift in (1e-9, -0.3):
            regions += [Region(l, u, [LinearSpec(row[None], np.array([v + shift * (1 + abs(v))]))])
                        for l, u, row, v in zip(lb, ub, rows, values)]
        found = verify_regions(graph, regions, 60.0, max_boxes=6000)
        assert all(status is not Status.UNSAT for status in found.status[:6])
        assert sum(status is Status.UNSAT for status in found.status[6:]) >= 4
        assert all(status is not Status.SAT for status in found.status[6:])
        for region, status, x in zip(regions, found.status, found.points):
            if status is Status.SAT:
                y = graph(torch.as_tensor(x)[None]).numpy()[0]
                assert (region.lb <= x).all() and (x <= region.ub).all()
                assert any((s.G @ y <= s.g).all() for s in region.specs)


def test_each_region_keeps_its_own_unsafe_sets(tmp_path):
    """Regions with different numbers of sets and rows in one search. A set
    needs all of its rows, a region all of its sets refuted."""
    rng = np.random.default_rng(5)
    graph, _ = lowered(tmp_path, dense, 5)
    lb, ub = boxes(rng, 1, 0.1)
    x = points(rng, lb[0], ub[0], 5000)
    y = graph(torch.as_tensor(x)).numpy()
    e, top, bottom = np.eye(3), y.max(0) + 0.5, y.min(0) - 0.5
    never, always = (e[0], bottom[0]), (e[1], top[1])           # y0 <= bottom, y1 <= top
    def spec(*rows):
        return LinearSpec(np.array([r for r, _ in rows]), np.array([b for _, b in rows]))
    cases = [([spec(never)], True), ([spec(always, never)], True), ([spec(always)], False),
             ([spec(never), spec(always)], False), ([spec(never), spec(always, never), spec(never, never)], True),
             ([spec(always, always)], False)]
    regions = [Region(lb[0], ub[0], specs) for specs, _ in cases]
    for tighten in ((False,), (True,), (False, True)):
        found = verify_regions(graph, regions, 30.0, tighten=tighten, max_boxes=5000)
        assert [s is Status.UNSAT for s in found.status] == [safe for _, safe in cases]
        assert [s is Status.SAT for s in found.status] == [not safe for _, safe in cases]


def rare(values, count):
    """Thresholds for all columns that exactly `count` of the rows satisfy together."""
    middle, spread = values.mean(0), values.std(0)
    return middle + spread * np.sort(((values - middle) / spread).max(1))[count - 1] + 1e-12


def test_cut_keeps_every_unsafe_point():
    """Sets of random linear functions on [0, 1]^k: no point where all rows of
    a set are at most 0 is lost, and a refuted set has none."""
    rng, lost_volume, refuted_sets = np.random.default_rng(0), 0, 0
    for _ in range(300):
        k, R, boxes = int(rng.integers(1, 5)), int(rng.integers(1, 5)), 3
        box = np.sort(rng.integers(0, boxes, 5))
        C = rng.normal(size=(5, R, k)) * 10.0 ** rng.integers(-3, 3, size=(5, R, 1))
        C[rng.random(C.shape) < 0.2] = 0.0
        # The least value on the box: mostly below 0, as for a set that no row refutes.
        margin = -np.abs(C).sum(-1) * rng.random((5, R)) ** 2
        weights = _sums(list(range(R)), R)
        refuted, best, lo, hi = _cut(torch.as_tensor(margin), torch.as_tensor(C), torch.as_tensor(weights).expand(5, -1, -1),
                                     torch.as_tensor(box), boxes)
        assert (best >= 0).all()
        z = np.vstack([np.array(list(itertools.product([0.0, 1.0], repeat=k))), rng.random((4000, k))])
        for i in range(5):
            at_zero = margin[i] - np.minimum(C[i], 0).sum(-1)
            unsafe = z[(z @ C[i].T + at_zero <= 0).all(1)]
            if refuted[i]:
                refuted_sets += 1
                assert not len(unsafe)
            else:
                assert (unsafe >= lo[box[i]].numpy()).all() and (unsafe <= hi[box[i]].numpy()).all()
                lost_volume += float((hi - lo)[box[i]].prod()) < 0.9
    assert refuted_sets > 50 and lost_volume > 200           # it does something


def test_cut_is_exact_at_its_edge():
    """x <= 1/3 as one row, and x >= 1/3 with x <= 1/3 as two: the point stays."""
    third = 1.0 / 3.0
    C, margin = torch.tensor([[[3.0], [-3.0]]]).double(), torch.tensor([[-1.0, -2.0]]).double()
    refuted, _, lo, hi = _cut(margin, C, torch.as_tensor(_sums([0, 1], 2))[None], torch.tensor([0]), 1)
    assert not refuted[0] and lo[0, 0] <= third <= hi[0, 0] and hi[0, 0] - lo[0, 0] < 1e-9
    margin[0, 1] += 1e-9                                        # x >= 1/3 + 1e-9 / 3
    assert _cut(margin, C, torch.as_tensor(_sums([0, 1], 2))[None], torch.tensor([0]), 1)[0][0]


def test_cut_ignores_rows_without_a_bound():
    C, margin = torch.ones((2, 1, 2), dtype=torch.float64), torch.tensor([[-np.inf], [np.nan]])
    C[1] = np.nan
    refuted, _, lo, hi = _cut(margin.double(), C, torch.ones((2, 1, 1), dtype=torch.float64), torch.tensor([0, 1]), 2)
    assert not refuted.any() and (lo == 0).all() and (hi == 1).all()


@pytest.mark.parametrize("build,seed", [(products, 2), (dense, 1), (curves, 3)])
def test_what_a_search_drops_is_safe(tmp_path, monkeypatch, build, seed):
    """The final parts, those refuted or cut away, hold no unsafe point: with
    several rows in a set and thresholds that some points nearly reach."""
    import n2v.refine.graph_split as module
    rng, seen = np.random.default_rng(seed), []
    graph, _ = lowered(tmp_path, build, seed)
    lb, ub = boxes(rng, 1, 0.8)
    x = points(rng, lb[0], ub[0], 40_000)
    y = graph(torch.as_tensor(x)).numpy()
    rows = rng.normal(size=(3, graph.outputs))
    values = y @ rows.T
    g = rare(values, 40)                        # a set with three rows that few of the points satisfy
    unsafe = x[(values <= g).all(1)]
    assert len(unsafe) >= 40
    region = Region(lb[0], ub[0], [LinearSpec(rows, g)])

    class Blind(torch.nn.Module):
        """The network, with a value for the candidates that is never unsafe."""
        def __init__(self):
            super().__init__()
            self.ops, self.inputs, self.outputs, self.terms = graph.ops, graph.inputs, graph.outputs, graph.terms
            self.device = graph.device

        def forward(self, x):
            return torch.full((len(x), graph.outputs), np.nan, dtype=torch.float64)

    class Seen(module._Search):
        def halve(self, low, high, *rest):
            seen.append((low, high))
            super().halve(low, high, *rest)
    monkeypatch.setattr(module, "_Search", Seen)
    for tighten in (False, True):
        seen.clear()
        found = verify_regions(Blind(), [region], 60.0, tighten=(tighten,), max_boxes=3000)
        assert found.status == [Status.UNKNOWN] and len(seen) > 5
        vary = ub[0] > lb[0]
        # In every wave each unsafe point is in a part that goes on, down to the deepest wave of its parts.
        for p in unsafe[:, vary]:
            inside = [((low <= p) & (p <= high)).all(1) for low, high in seen]
            smallest = min((high - low)[i].prod(1).min() for i, (low, high) in zip(inside, seen) if i.any())
            assert inside[0].any() and smallest < 0.2 * (ub - lb)[0][vary].prod()
    # The same search is a proof when no point can be unsafe.
    region = Region(lb[0], ub[0], [LinearSpec(rows, values.min(0) - 0.5 * values.std(0))])
    assert verify_regions(graph, [region], 60.0).status == [Status.UNSAT]


def test_the_open_parts_cover_every_unsafe_point(tmp_path, monkeypatch):
    """Stop a search at any time: an unsafe point lies in an open part."""
    import n2v.refine.graph_split as module
    made = []

    class Kept(module._Search):
        def __init__(self, *args):
            super().__init__(*args)
            made.append(self)
    monkeypatch.setattr(module, "_Search", Kept)
    for seed in range(6):
        rng = np.random.default_rng(seed)
        graph, _ = lowered(tmp_path, BUILDERS[seed % 3], seed)
        lb, ub = boxes(rng, 1, 0.6)
        x = points(rng, lb[0], ub[0], 30_000)
        values = graph(torch.as_tensor(x)).numpy() @ (rows := rng.normal(size=(2, graph.outputs))).T
        g = rare(values, 100)
        unsafe = x[(values <= g).all(1)][:, ub[0] > lb[0]]
        assert len(unsafe) >= 100
        real = module.GraphNet.forward
        monkeypatch.setattr(module.GraphNet, "forward", lambda self, x: torch.full((len(x), self.outputs), np.nan, dtype=torch.float64))
        for limit in (1, 20, 300, 2000):
            made.clear()
            found = verify_regions(graph, [Region(lb[0], ub[0], [LinearSpec(rows, g)])], 60.0, tighten=(False,), max_boxes=limit)
            assert found.status == [Status.UNKNOWN]
            low, high = (np.concatenate([chunk[side] for chunk in made[0]._chunks]) for side in (0, 1))
            assert all(((low <= p) & (p <= high)).all(1).any() for p in unsafe), (seed, limit)
        monkeypatch.setattr(module.GraphNet, "forward", real)


def test_a_box_that_cannot_be_halved_is_no_proof(tmp_path):
    """The threshold is not reached, but it lies within the rounding slack."""
    graph, _ = lowered(tmp_path, dense, 0)
    x = np.full(N, 0.3)
    for half in (0.0, 1e-13):
        lb, ub = x - half, x + half
        corners = np.array(list(itertools.product(*zip(lb, ub))))
        least = graph(torch.as_tensor(corners)).numpy()[:, 0].min()
        for shift, status in ((2e-15, Status.UNKNOWN), (1e-6, Status.UNSAT)):
            region = Region(lb, ub, [LinearSpec(np.eye(3)[:1], np.array([least - shift]))])
            assert verify_regions(graph, [region], 10.0).status == [status]


def test_a_time_limit_of_zero_and_open_ends_prove_nothing(tmp_path):
    graph, _ = lowered(tmp_path, dense, 0)
    spec = [LinearSpec(np.eye(3)[:1], np.array([-1e9]))]
    assert verify_regions(graph, [Region(np.zeros(N), np.ones(N), spec)], 0.0).status == [Status.UNKNOWN]
    assert verify_regions(graph, [Region(np.zeros(N), np.full(N, np.inf), spec)], 5.0).status == [Status.UNKNOWN]
    assert verify_regions(graph, [Region(np.zeros(N), np.ones(N), spec)], 5.0, sweep_only=True).status == [Status.UNSAT]


class Clock:
    """Seconds that pass only while a wave is bounded: a slow and a fast search."""

    def __init__(self, monkeypatch, cheap, tight, does_not_fit=False):
        import n2v.refine.graph_split as module
        self.now, self.waves, self.refused, old = 0.0, [], 0, module.GraphBatch

        def bounded(net, lb, ub, vary=None, tighten=False):
            if tighten and does_not_fit:
                self.refused += len(lb) == 1
                raise torch.OutOfMemoryError("no memory")
            self.now += len(lb) * (tight if tighten else cheap)
            self.waves.append((bool(tighten), len(lb)))
            return old(net, lb, ub, vary, tighten)
        monkeypatch.setattr(module, "GraphBatch", bounded)
        monkeypatch.setattr(module.time, "monotonic", lambda: self.now)


def hard_regions(tmp_path, count):
    """True regions, with the largest threshold of a few that is proved."""
    rng = np.random.default_rng(1)
    graph, _ = lowered(tmp_path, dense, 1)
    lb, ub = boxes(rng, count, 0.8)
    rows, regions = rng.normal(size=(count, graph.outputs)), []
    for l, u, row in zip(lb, ub, rows):
        v = least(graph, row, l, u, rng)
        tried = [Region(l, u, [LinearSpec(row[None], np.array([v - gap * (1 + abs(v))]))]) for gap in (0.3, 0.1, 0.03, 0.01)]
        proved = verify_regions(graph, tried, 60.0, tighten=(False,), max_boxes=4000).status
        regions.append([r for r, status in zip(tried, proved) if status is Status.UNSAT][-1])
    return graph, regions


def test_a_slow_second_search_takes_a_small_part_of_the_time(tmp_path, monkeypatch):
    """It must not go over all regions before the faster one goes on."""
    monkeypatch.setattr("n2v.refine.graph_split._SURE", 1.0)
    graph, regions = hard_regions(tmp_path, 40)
    clock = Clock(monkeypatch, 0.01, 0.5)
    found = verify_regions(graph, regions, 1e6)
    assert found.status == [Status.UNSAT] * 40
    slow = sum(count * 0.5 for tight, count in clock.waves if tight)
    assert 0 < slow < 0.4 * clock.now


def test_a_search_that_ends_in_time_gets_all_the_time(tmp_path, monkeypatch):
    """The second search gets turns only when the first one needs more than the limit."""
    graph, regions = hard_regions(tmp_path, 40)
    needed = 0.0
    for share, slow in ((3.0, False), (0.5, True)):
        clock = Clock(monkeypatch, 0.01, 0.5)
        found = verify_regions(graph, regions, share * needed or 1e6)
        if not needed:
            needed = clock.now
            clock = Clock(monkeypatch, 0.01, 0.5)
            found = verify_regions(graph, regions, share * needed)
        turns = [tight for tight, _ in clock.waves]
        assert any(turns) == slow and (slow or found.status == [Status.UNSAT] * 40)


def test_waves_that_do_not_fit_come_again_in_halves(tmp_path, monkeypatch):
    """The answers are the same when no more than three boxes fit into the memory."""
    import n2v.refine.graph_split as module
    graph, regions = hard_regions(tmp_path, 8)
    regions += [Region(r.lb, r.ub, [LinearSpec(r.specs[0].G, r.specs[0].g + 1.0)]) for r in regions]      # these are false
    expected, old, refused = verify_regions(graph, regions, 60.0, max_boxes=20_000).status, module.GraphBatch, []

    def small(net, lb, *rest, **options):
        if len(lb) > 3:
            refused.append(len(lb))
            raise torch.OutOfMemoryError("no memory")
        return old(net, lb, *rest, **options)
    monkeypatch.setattr(module, "GraphBatch", small)
    found = verify_regions(graph, regions, 60.0, max_boxes=20_000).status
    assert refused and found == expected and found[:8] == [Status.UNSAT] * 8 and Status.UNSAT not in found[8:]
    monkeypatch.setattr(module, "GraphBatch", lambda *a, **k: (_ for _ in ()).throw(torch.OutOfMemoryError("none")))
    with pytest.raises(torch.OutOfMemoryError):
        verify_regions(graph, regions, 60.0)


@pytest.mark.parametrize("order", [(False, True), (True, False)])
def test_a_search_that_does_not_fit_leaves_the_work_to_the_other(tmp_path, monkeypatch, order):
    """The backward passes for all arguments need far more memory. The plain search goes on without them."""
    graph, regions = hard_regions(tmp_path, 8)
    regions += [Region(r.lb, r.ub, [LinearSpec(r.specs[0].G, r.specs[0].g + 1.0)]) for r in regions]      # these are false
    clock = Clock(monkeypatch, 1.5, 1.5, does_not_fit=True)
    found = verify_regions(graph, regions, 1e6, tighten=order, max_boxes=20_000).status
    assert found[:8] == [Status.UNSAT] * 8 and Status.UNSAT not in found[8:]
    assert clock.refused == 1                           # and it does not come back
    assert max(count for _, count in clock.waves) > 8   # its small waves do not slow the other one down
    with pytest.raises(torch.OutOfMemoryError):         # there is no other
        verify_regions(graph, regions, 1e6, tighten=(True,))


def test_a_search_that_does_not_fit_proves_nothing(tmp_path, monkeypatch):
    """Its boxes are dropped, not closed. With few boxes only the regions are proved that the plain search proves alone."""
    graph, regions = hard_regions(tmp_path, 8)
    clock = Clock(monkeypatch, 1.5, 1.5, does_not_fit=True)
    early = 0
    for most in (10, 20, 40, 80, 160):
        plain = verify_regions(graph, regions, 1e6, tighten=(False,), max_boxes=most).status
        clock.refused = 0
        assert verify_regions(graph, regions, 1e6, tighten=(False, True), max_boxes=most).status == plain
        early += clock.refused == 1 and Status.UNKNOWN in plain
    assert early > 1


def test_a_search_that_would_not_end_in_time_stops_early(tmp_path, monkeypatch):
    graph, regions = hard_regions(tmp_path, 8)
    clock = Clock(monkeypatch, 0.01, 1e9)
    assert verify_regions(graph, regions, 1e6, tighten=(False,)).status == [Status.UNSAT] * 8
    needed = clock.now
    for limit, ends in ((10 * needed, True), (needed / 5, False)):
        clock.now = 0.0
        found = verify_regions(graph, regions, limit, tighten=(False,), trial=0.25)
        assert (found.status == [Status.UNSAT] * 8) == ends
        assert ends or 0.25 * limit <= clock.now < 0.9 * limit


def test_stopping_early_proves_nothing(tmp_path, monkeypatch):
    """The unsafe set begins just above the least sampled output."""
    rng = np.random.default_rng(3)
    graph, _ = lowered(tmp_path, products, 3)
    lb, ub = boxes(rng, 6, 0.3)
    rows = rng.normal(size=(6, graph.outputs))
    regions = [Region(l, u, [LinearSpec(row[None], np.array([least(graph, row, l, u, rng) + 1e-9]))])
               for l, u, row in zip(lb, ub, rows)]
    for limit in (3.0, 30.0, 300.0):
        Clock(monkeypatch, 0.1, 0.3)
        assert Status.UNSAT not in verify_regions(graph, regions, limit, trial=0.1).status
