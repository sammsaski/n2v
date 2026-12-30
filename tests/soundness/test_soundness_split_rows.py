"""Soundness and work of ``n2v.refine.graph_split`` for unsafe sets with a row that cannot be refuted near its edge,
such as a condition on the input that is an output of the network."""
import numpy as np
import pytest
import torch

from n2v.refine import Status
from n2v.refine.graph import lower_graph
from n2v.refine.graph_split import Region, verify_regions
from n2v.refine.types import LinearSpec
from n2v.utils.model_loader import load_onnx
from tests.unit.refine.test_graph_bounds import Net

N = 4


def lowered(net, tmp_path, out, width):
    reasons = []
    graph = lower_graph(load_onnx(net.save(tmp_path / "net.onnx", out, width)).eval(), (1, N), reasons)
    assert graph is not None, reasons
    return graph.eval()


def largest_of_two(net, a, b):
    """max(a, b) = a + relu(b - a)."""
    return net("Add", a, net("Relu", net("Sub", b, a)))


def condition(net, ends=(0.8, 0.2094)):
    """max(|x0| - 0.8, |x1| - 0.2094), written as the networks of closed loops do."""
    def side(i, end):
        x = net("Gather", "x", net.constant([i], np.int64), axis=1)
        return net("Sub", net("Add", net("Relu", x), net("Relu", net("Neg", x))), net.constant([end]))
    return largest_of_two(net, side(0, ends[0]), side(1, ends[1]))


def value(net):
    """A function of all inputs with 32 ReLUs."""
    a = net("Relu", net.gemm("x", N, 16))
    return net.gemm(net("Relu", net.gemm(a, 16, 16)), 16, 1)


def least_where(graph, limit=0.0):
    """The least second output that sampling and descent find where the first one is at least the limit."""
    x = torch.rand(100000, N, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 2 - 1
    y = graph(x)
    x = x[y[:, 0] >= limit]
    x = x[graph(x)[:, 1].argsort()[:500]]
    best = np.inf
    for step in range(300):
        x.requires_grad_(True)
        y = graph(x)
        best = min(best, float(y[y[:, 0] >= limit, 1].min().detach()))
        slope, = torch.autograd.grad((y[:, 1] + 20 * (limit - y[:, 0]).clamp_min(0)).sum(), x)
        x = (x.detach() - 0.03 * 0.98 ** step * slope / (slope.norm(dim=1, keepdim=True) + 1e-12)).clamp(-1, 1)
    return best


@pytest.mark.parametrize("seed", range(6))
def test_the_splits_decide_right_under_a_condition(tmp_path, seed):
    """A function of all inputs has to be positive where the condition holds, and its edges are no fraction of the
    box."""
    net = Net(np.random.default_rng(seed), N)
    graph = lowered(net, tmp_path, net("Concat", condition(net), value(net), axis=1), 2)
    least = least_where(graph)
    values = graph(torch.rand(1000, N, dtype=torch.float64) * 2 - 1)[:, 1]
    margin = 0.05 * float(values.max() - values.min())

    def ask(limit):
        G, g = np.array([[-1.0, 0.0], [0.0, 1.0]]), np.array([0.0, limit])
        return verify_regions(graph, [Region(-np.ones(N), np.ones(N), [LinearSpec(G, g)])], 20.0)
    found = ask(least - margin)
    assert found.status == [Status.UNSAT] and 0 < found.boxes < 20000
    found = ask(least + 1e-9)
    assert found.status != [Status.UNSAT]
    if found.status == [Status.SAT]:
        y = graph(torch.as_tensor(found.points[0])[None])[0]
        assert y[0] >= 0 and y[1] <= least + 1e-9


def test_each_region_keeps_its_own_answer(tmp_path):
    """Regions and unsafe sets with and without a condition, true and false ones, in one call."""
    net = Net(np.random.default_rng(3), N)
    graph = lowered(net, tmp_path, net("Concat", condition(net), value(net), axis=1), 2)
    least = least_where(graph)
    G = np.array([[-1.0, 0.0], [0.0, 1.0]])
    safe, unsafe = LinearSpec(G, [0.0, least - 0.02]), LinearSpec(G, [0.0, least + 0.05])
    plain, never = LinearSpec([[0.0, 1.0]], [-1e3]), LinearSpec([[-1.0, 0.0]], [-0.81])
    asked = [[safe], [unsafe], [plain], [never], [plain, unsafe], [safe, plain, never]]
    regions = [Region(-np.ones(N), np.ones(N), specs) for specs in asked]
    found = verify_regions(graph, regions, 40.0)
    assert found.status == [Status.UNSAT, Status.SAT, Status.UNSAT, Status.UNSAT, Status.SAT, Status.UNSAT]
    for i in (1, 4):
        y = graph(torch.as_tensor(found.points[i])[None])[0]
        assert y[0] >= 0 and y[1] <= least + 0.05


@pytest.mark.parametrize("seed", range(6))
def test_a_row_that_holds_on_one_side_of_an_edge_takes_no_halves_for_itself(tmp_path, seed):
    """The row x1 >= 0.2 cannot be refuted next to its edge. The splits have to follow the other row there."""
    net = Net(np.random.default_rng(seed), N)
    x1 = net("Gather", "x", net.constant([1], np.int64), axis=1)
    graph = lowered(net, tmp_path, net("Concat", x1, value(net), axis=1), 2)
    values = graph(torch.rand(20000, N, dtype=torch.float64) * 2 - 1)[:, 1]
    limit = float(values.min()) - 0.15 * float(values.max() - values.min())

    def parts(G, g):
        found = verify_regions(graph, [Region(-np.ones(N), np.ones(N), [LinearSpec(G, g)])], 10.0, tighten=(False,))
        assert found.status == [Status.UNSAT]
        return found.boxes
    assert parts([[-1.0, 0.0], [0.0, 1.0]], [-0.2, limit]) <= 2 * parts([[0.0, 1.0]], [limit])


def test_a_point_of_the_smaller_network_is_checked_on_the_whole_one(tmp_path):
    """y = relu(x0) + relu(relu(x1) - relu(x2) + relu(x3)) with x1 = x2 = 1e9 and x3 = 1 is at least 1. The network
    without the inputs that do not change has an interval of numbers in place of that 1."""
    net = Net(np.random.default_rng(0), 4)
    x = [net("Relu", net("Gather", "x", net.constant([i], np.int64), axis=1)) for i in range(4)]
    out = net("Add", x[0], net("Relu", net("Add", net("Sub", x[1], x[2]), x[3])))
    graph = lower_graph(load_onnx(net.save(tmp_path / "net.onnx", out, 1)).eval(), (1, 4), [])
    lb = np.array([0.0, 1e9, 1e9, 1.0])
    region = Region(lb, lb + [1.0, 0.0, 0.0, 0.0], [LinearSpec(np.array([[1.0]]), [0.9999])])
    assert verify_regions(graph.eval(), [region], 5.0, max_boxes=500).status != [Status.SAT]
