"""Soundness of ``lower_graph`` and of the bounds on it where float64 loses a number of the file completely: by a
sum with a much larger number, or because a product is too small to be written down. The real functions are known."""
import numpy as np
import pytest
import torch
from onnx import TensorProto

from n2v.refine import Status
from n2v.refine.graph import lower_graph
from n2v.refine.graph_bounds import GraphBatch
from n2v.refine.graph_split import Region, verify_regions
from n2v.refine.types import LinearSpec
from n2v.utils.model_loader import load_onnx
from tests.unit.refine.test_graph_bounds import Net


def lowered(net, tmp_path, out, width):
    """The network as a GraphNet, None if it is refused."""
    return lower_graph(load_onnx(net.save(tmp_path / "net.onnx", out, width)).eval(), (1, net.inputs), [])


def proves(graph, width, limit, inputs=1):
    """Whether the splits prove that the last output stays below the limit on [-1, 1]."""
    if graph is None:
        return False
    G = np.zeros((1, width))
    G[0, -1] = -1.0
    region = Region(-np.ones(inputs), np.ones(inputs), [LinearSpec(G, [-limit])])
    return verify_regions(graph.eval(), [region], 3.0, max_boxes=20000).status == [Status.UNSAT]


def plus(net, x, *numbers):
    for number in numbers:
        x = net("Add", x, net.constant([number]))
    return x


def answer(graph, lb, ub, row, limit):
    """The answer of the splits for the unsafe region row y <= limit on the box."""
    region = Region(np.array(lb), np.array(ub), [LinearSpec(np.array([row]), [limit])])
    return verify_regions(graph.eval(), [region], 3.0, max_boxes=20000).status[0]


@pytest.mark.parametrize("first", [False, True])
def test_a_constant_that_a_large_one_swallows_is_not_taken_for_another_value(tmp_path, first):
    """relu(((x + 1) + B) - B) is relu(x + 1), at most 2. In float64 it has the numbers of relu(((x + 2) + 4) - 6)."""
    net = Net(np.random.default_rng(0), 1)
    B = 2.0 ** 56
    outs = [net("Relu", plus(net, "x", 2.0, 4.0, -6.0))] if first else []
    outs.append(net("Relu", plus(net, "x", 1.0, B, -B)))
    graph = lowered(net, tmp_path, net("Concat", *outs, axis=1), len(outs))
    assert not proves(graph, len(outs), 1.5)


@pytest.mark.parametrize("first", [False, True])
def test_a_weight_that_a_large_one_swallows_is_not_taken_for_another_value(tmp_path, first):
    """relu(x0 + ((x2 + B x2) - B x2)) is relu(x0 + x2). In float64 it is relu(x0), like the same with x1."""
    net = Net(np.random.default_rng(0), 3)
    B = 2.0 ** 56

    def entry(i, weight):
        return net("MatMul", "x", net.constant(np.eye(3)[:, i:i + 1] * weight))
    outs = []
    for i in (1, 2) if first else (2,):
        both = net("Add", entry(0, 1.0), entry(i, 1.0))
        outs.append(net("Relu", net("Sub", net("Add", both, entry(i, B)), entry(i, B))))
    graph = lowered(net, tmp_path, net("Concat", *outs, axis=1), len(outs))
    assert graph is not None
    batch = GraphBatch(graph.eval(), -np.ones((1, 3)), np.ones((1, 3)))
    assert float(batch.hi[-1][0, -1]) >= 2.0
    # Only with x1 near 0 the wrong magnitudes would be small.
    region = Region(np.array([-1.0, -1e-9, -1.0]), np.array([1.0, 1e-9, 1.0]),
                    [LinearSpec(np.eye(len(outs))[-1:] * -1.0, [-1.5])])
    assert verify_regions(graph, [region], 3.0, max_boxes=20000).status != [Status.UNSAT]


def down_and_up(net, x, between=None, steps=10, factor=2.0 ** 120):
    """x times 1, by ten small factors and ten large ones. The product of the small ones is 0 in float64."""
    for number in [1 / factor] * steps + [factor] * steps:
        x = net("Mul", x, net.constant([number]))
        x = x if between is None else net(between, x)
    return x


def test_a_factor_that_is_too_small_for_float64_is_no_zero(tmp_path):
    net = Net(np.random.default_rng(0), 1)
    assert not proves(lowered(net, tmp_path, net("Relu", down_and_up(net, "x")), 1), 1, 0.5)


@pytest.mark.parametrize("between", ["Relu", "Tanh"])
def test_a_value_that_is_too_small_for_float64_is_no_zero(tmp_path, between):
    """With an operation after each factor, the bounds of the values get too small, not the factors."""
    net = Net(np.random.default_rng(0), 1)
    graph = lowered(net, tmp_path, down_and_up(net, "x", between), 1)
    assert graph is not None
    assert not proves(graph, 1, 0.5)
    batch = GraphBatch(graph.eval(), -np.ones((1, 1)), np.ones((1, 1)))
    assert not float(batch.hi[-1][0, 0]) < 0.99


@pytest.mark.parametrize("kind", ["square", "product"])
def test_a_product_that_is_too_small_for_float64_is_no_zero(tmp_path, kind):
    """y = (x s)^2 / s^2 for s = 2^-600, the factors in steps that float32 has."""
    net = Net(np.random.default_rng(0), 1)
    small = "x"
    for _ in range(5):
        small = net("Relu", net("Mul", small, net.constant([2.0 ** -120])))
    other = small if kind == "square" else net("Relu", net("Mul", small, net.constant([1.0 + 2.0 ** -20])))
    y = net("Mul", small, other)
    for _ in range(10):
        y = net("Relu", net("Mul", y, net.constant([2.0 ** 120])))
    graph = lowered(net, tmp_path, y, 1)
    assert graph is not None and not proves(graph, 1, 0.5)


def test_small_weights_of_real_files_are_no_reason_to_refuse(tmp_path):
    """Training leaves weights near the end of float32. The proofs stay as they are."""
    rng = np.random.default_rng(1)
    net, x = Net(rng, 1), "x"
    for a, b in ((1, 8), (8, 8), (8, 1)):
        W = rng.normal(size=(a, b)) * 10.0 ** rng.uniform(-44, 0, (a, b))
        x = net("MatMul", net("Mul", x, net.constant([1e-3])), net.constant(W))
        x = net("Relu", net("Add", x, net.constant(rng.normal(size=b) * 1e-40)))
    graph = lowered(net, tmp_path, x, 1)
    assert proves(graph, 1, 1e-3)
    y = graph(torch.linspace(-1, 1, 1001, dtype=torch.float64)[:, None])
    batch = GraphBatch(graph, -np.ones((1, 1)), np.ones((1, 1)))
    assert float(y.max()) <= float(batch.hi[-1][0, 0]) <= float(y.max()) + 1e-6


def test_the_silu_that_the_loader_puts_together_is_read(tmp_path):
    """load_onnx makes one layer of x * sigmoid(x). The reader takes it apart again, with the same bounds as when
    the loader cannot see it: here one of the factors is multiplied by 1."""
    graphs = []
    for hidden in (False, True):
        net = Net(np.random.default_rng(3), 3)
        x = net("MatMul", "x", net.constant(np.random.default_rng(4).normal(size=(3, 5))))
        s = net("Sigmoid", net("Mul", x, net.constant([1.0])) if hidden else x)
        y = net("MatMul", net("Mul", x, s), net.constant(np.random.default_rng(5).normal(size=(5, 1))))
        graphs.append(lowered(net, tmp_path, y, 1))
    assert graphs[0] is not None, "the network is refused"
    points = torch.rand(50, 3, dtype=torch.float64) * 2 - 1
    silu, product = (g(points) for g in graphs)
    assert torch.allclose(silu, product, atol=1e-12)
    one, two = (GraphBatch(g.eval(), -np.ones((1, 3)), np.ones((1, 3))) for g in graphs)
    assert float(one.lo[-1]) <= float(silu.min()) and float(silu.max()) <= float(one.hi[-1])
    assert abs(float(one.hi[-1]) - float(two.hi[-1])) < 1e-9


@pytest.mark.parametrize("kind", ["Relu", "Sigmoid", "product"])
def test_two_values_with_the_same_numbers_are_not_one_operation(tmp_path, kind):
    """((x + a) + B) - B is x + a. In float64 it has the numbers of x for a = 2, 1 and -2."""
    net = Net(np.random.default_rng(0), 1)
    B = 2.0 ** 56
    if kind == "product":           # -(x + 2) (x - 2) is at least 3 on [-1, 1], and -x x is at most 0
        out, limit = net("Neg", net("Mul", plus(net, "x", 2.0, B, -B), plus(net, "x", -2.0, B, -B))), 1.0
    else:                           # f(x + 2) - f(x + 1) is above 0.07 on [-1, 1], and f(x) - f(x) is 0
        out, limit = net("Sub", net(kind, plus(net, "x", 2.0, B, -B)), net(kind, plus(net, "x", 1.0, B, -B))), 0.05
    assert not proves(lowered(net, tmp_path, out, 1), 1, limit)


def test_a_power_with_an_exponent_of_more_axes(tmp_path):
    """The squares get the axes of the exponent, (1, 1, 2), so the sum over axis 1 leaves each of them alone."""
    net = Net(np.random.default_rng(0), 2)
    squares = net("Pow", "x", net.constant(np.full((1, 1, 1), 2.0)))
    graph = lowered(net, tmp_path, net("ReduceSum", squares, net.constant([1], np.int64), keepdims=0), 2)
    assert graph is None or graph(torch.tensor([[3.0, 5.0]], dtype=torch.float64)).tolist() == [[9.0, 25.0]]


def test_a_cast_to_16_bits_is_not_the_identity(tmp_path):
    """In 16 bits 1.00049 is 1 + 2^-10, so the output reaches 1.0007 on [1, 1.00049]."""
    net = Net(np.random.default_rng(0), 1)
    out = net("Relu", net("Cast", net("Cast", "x", to=TensorProto.FLOAT16), to=TensorProto.FLOAT))
    graph = lowered(net, tmp_path, out, 1)
    assert graph is None or answer(graph, [1.0], [1.00049], [-1.0], -1.0007) is not Status.UNSAT
