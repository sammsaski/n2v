"""The bounds of `with_errors_of_a_run` contain every run of the network in 32 bits, and not much more."""
import itertools
from fractions import Fraction

import numpy as np
import onnxruntime
import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from n2v.refine.graph import GraphNet, Unsupported, lower_graph, with_errors_of_a_run
from n2v.refine.graph_bounds import GraphBatch
from n2v.utils.model_loader import load_onnx
from tests.unit.refine.test_graph_bounds import N, Net, bends, curves, dense, images, pools, products


def lowered(model, inputs):
    net = lower_graph(model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model).eval(), (1, inputs))
    return GraphNet(with_errors_of_a_run((net.plain[0] if net.plain else net).ops)).eval()


def in_another_order(model, x, rng):
    """A run in 32 bits of a chain of Linear and ReLU, with every sum taken one by one in a random order."""
    x = x.astype(np.float32)
    for layer in model:
        if isinstance(layer, nn.ReLU):
            x = np.maximum(x, np.float32(0))
            continue
        W, b, out = layer.weight.detach().numpy(), layer.bias.detach().numpy(), []
        for w, start in zip(W, b):
            terms = rng.permutation(np.append(w * x, start).astype(np.float32))
            total = np.float32(0)
            for term in terms:
                total = np.float32(total + term)
            out.append(total)
        x = np.array(out, dtype=np.float32)
    return x.astype(np.float64)


@pytest.mark.parametrize("build", [dense, products, images, bends, pools])
@pytest.mark.parametrize("seed", range(4))
def test_a_run_of_onnx_runtime_lies_in_the_bounds(tmp_path, build, seed):
    writer = Net(np.random.default_rng(seed))
    out, width = build(writer)
    path = writer.save(tmp_path / "net.onnx", out, width)
    run, net, outside = onnxruntime.InferenceSession(path), lowered(load_onnx(path).eval(), N), 0
    for x in np.random.default_rng(seed).uniform(-1, 1, (20, N)).astype(np.float32):
        y = run.run(None, {"x": x[None]})[0].reshape(-1).astype(np.float64)
        for tighten in (False, True):
            batch, one = GraphBatch(net, x[None], x[None], tighten=tighten), torch.eye(width, dtype=torch.float64)[None]
            low, high = (sign * batch.backward(len(net.ops) - 1, sign * one)[0][0].numpy() for sign in (1, -1))
            for lo, hi in ((low, high), (batch.lo[-1][0].numpy(), batch.hi[-1][0].numpy())):
                assert (lo <= y).all() and (y <= hi).all()
                assert (hi - lo < 1e-2 * (1 + abs(y))).all()
        outside += abs(net(torch.tensor(x)[None]).numpy()[0] - y).max() > 1e-9
    assert outside > 10


def test_an_approximation_is_refused(tmp_path):
    writer = Net(np.random.default_rng(0))
    path = writer.save(tmp_path / "net.onnx", *curves(writer))
    with pytest.raises(Unsupported, match="32 bits"):
        lowered(load_onnx(path).eval(), N)


@pytest.mark.parametrize("seed", range(6))
def test_the_order_of_the_sums_does_not_matter(seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(nn.Linear(2, 30), nn.ReLU(), nn.Linear(30, 30), nn.ReLU(), nn.Linear(30, 2))
    net = lowered(model, 2)
    for x in rng.uniform(-1, 1, (5, 2)).astype(np.float32):
        batch = GraphBatch(net, x[None], x[None])
        lo, hi = batch.lo[-1][0].numpy(), batch.hi[-1][0].numpy()
        for _ in range(5):
            y = in_another_order(model, x, rng)
            assert (lo <= y).all() and (y <= hi).all()


@pytest.mark.parametrize("count", [1, 2, 5])
def test_the_worst_sums_lie_in_the_bounds(count):
    """All sums of `count` products and a bias next to a power of two, where one rounding is largest."""
    near = [np.float32(v) for v in (1.0, 1 + 2 ** -23, 2 ** -24, 3 * 2 ** -25, -2 ** -24)]
    for weights in itertools.islice(itertools.product(near, repeat=count), 0, None, max(1, len(near) ** count // 60)):
        model = nn.Sequential(nn.Linear(count, 1))
        x = np.array([near[1]] * count, dtype=np.float32)
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor(np.array([weights])))
            model[0].bias.fill_(float(near[3]))
        net = lowered(model, count)
        batch = GraphBatch(net, x[None], x[None])
        exact = sum((Fraction(float(w)) * Fraction(float(v)) for w, v in zip(weights, x)), Fraction(float(near[3])))
        for order in itertools.islice(itertools.permutations(range(count + 1)), 12):
            terms, total = [np.float32(w * v) for w, v in zip(weights, x)] + [near[3]], np.float32(0)
            for i in order:
                total = np.float32(total + terms[i])
            assert batch.lo[-1].item() <= float(total) <= batch.hi[-1].item()
        assert Fraction(batch.lo[-1].item()) <= exact <= Fraction(batch.hi[-1].item())


def test_only_the_terms_of_a_row_count():
    """One input and 500 neurons: every sum has one product, not 500."""
    model = nn.Sequential(nn.Linear(1, 500), nn.ReLU())
    op = lowered(model, 1).ops[1]
    assert op.kind == "affine" and float(torch.as_tensor(op.run).max()) < 8 * 2.0 ** -24


def test_the_errors_survive_a_move():
    net = lowered(nn.Sequential(nn.Linear(2, 5), nn.ReLU(), nn.Linear(5, 1)), 2)
    moved = net.on("cpu")
    assert [op.run is None for op in moved.ops] == [op.run is None for op in net.ops]
    x = np.zeros((1, 2))
    assert torch.equal(GraphBatch(net, x, x).lo[-1], GraphBatch(moved, x, x).lo[-1])


@pytest.mark.parametrize("of_constants", [False, True])
@pytest.mark.parametrize("numbers,run", [([1e-20, 1e-30, 1e30, 1e20], 0.0), ([1e20, 1e20, 1e-20, 1e-20], np.inf)])
def test_a_product_that_leaves_the_numbers_of_32_bits(tmp_path, numbers, run, of_constants):
    """x times the numbers is about x. A run in 32 bits that takes them one after the other, or their product first,
    has 0 or infinity after the second."""
    writer = Net(np.random.default_rng(0), 1)
    out = writer.constant([1.0]) if of_constants else "x"
    for number in numbers:
        out = writer("Mul", out, writer.constant([number]))
    path = writer.save(tmp_path / "net.onnx", writer("Mul", "x", out) if of_constants else out, 1)
    x = np.ones((1, 1))
    assert onnxruntime.InferenceSession(path).run(None, {"x": x.astype(np.float32)})[0].item() == run
    batch = GraphBatch(lowered(load_onnx(path).eval(), 1), x, x)
    assert not batch.valid[0] or batch.lo[-1][0, 0] <= run <= batch.hi[-1][0, 0]
