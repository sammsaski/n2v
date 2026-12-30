"""What an unsafe output says about the values inside the network and the inputs, by intervals backward."""
import itertools

import numpy as np
import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from n2v.refine.graph import GraphNet, lower_graph, with_errors_of_a_run
from n2v.refine.graph_bounds import GraphBatch
from n2v.refine.graph_inward import inward, supported
from n2v.refine.graph_split import Region, _inside, verify_regions
from n2v.refine.types import LinearSpec, Status
from n2v.utils.model_loader import load_onnx
from tests.unit.refine.test_graph_bounds import N, Net, curves, dense, flows, images, products


def lowered(model, inputs):
    traced = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model).eval()
    return lower_graph(traced, (1, inputs)).eval()


def tightened(net, lb, ub, G, g, member=None):
    """(refuted, lo, hi) for boxes, each with its own rows G y <= g, of which only the members count."""
    batch, above = GraphBatch(net, lb, ub), {}
    G, g = torch.as_tensor(G), torch.as_tensor(g)
    member = torch.ones(g.shape, dtype=torch.bool) if member is None else torch.as_tensor(member)
    margin, _ = batch.outputs(G, g, above=above)
    found = inward(batch, torch.arange(len(lb)), G, g, member, margin, above)
    return found.none.numpy(), found.lb.numpy(), found.ub.numpy()


@pytest.mark.parametrize("build", [dense, products, curves, flows])
@pytest.mark.parametrize("seed", range(6))
def test_no_unsafe_point_is_lost(tmp_path, build, seed):
    rng = np.random.default_rng(seed)
    writer = Net(rng)
    net = lowered(load_onnx(writer.save(tmp_path / "net.onnx", *build(writer))).eval(), N)
    centre, half = rng.normal(size=(30, N)), rng.random((30, N)) * rng.choice([0.05, 0.5, 2.0])
    lb, ub = centre - half, centre + half
    x = lb[:, None] + rng.random((30, 400, N)) * (ub - lb)[:, None]
    y = net(torch.as_tensor(x.reshape(-1, N))).numpy().reshape(30, 400, -1)
    G = rng.normal(size=(30, 2, y.shape[-1])) * (rng.random((30, 2, y.shape[-1])) < 0.7)
    values = np.einsum("brm,bpm->bpr", G, y)
    g = np.quantile(values, rng.choice([0.0, 0.02, 0.3]), axis=1)           # some of the points are unsafe
    refuted, lo, hi = tightened(net, lb, ub, G, g)
    unsafe = (values <= g[:, None]).all(-1)
    assert not (refuted & unsafe.any(1)).any()
    for b, p in zip(*np.nonzero(unsafe)):
        assert (lo[b] <= x[b, p]).all() and (x[b, p] <= hi[b]).all()
    assert (lo >= lb).all() and (hi <= ub).all()


@pytest.mark.parametrize("seed", range(12))
def test_no_unsafe_point_of_a_fine_grid_is_lost(seed):
    """Networks with one to three ReLUs, where the limits reach up to the unsafe points themselves."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = lowered(nn.Sequential(nn.Linear(2, 1 + seed % 3), nn.ReLU(), nn.Linear(1 + seed % 3, 2)), 2)
    centre, half = rng.normal(size=(60, 1, 2)), rng.choice([0.3, 1.0, 3.0], (60, 1, 1))
    x = centre + half * np.stack(np.meshgrid(*[np.linspace(-1, 1, 41)] * 2), -1).reshape(1, -1, 2)
    y = net(torch.as_tensor(x.reshape(-1, 2))).numpy().reshape(60, -1, 2)
    G = rng.normal(size=(60, 3, 2))
    values = np.einsum("brm,bpm->bpr", G, y)
    g = np.quantile(values, rng.choice([0.01, 0.1, 0.4]), axis=1)
    member = rng.random((60, 3)) < 0.5
    member[:, 0] = True
    refuted, lo, hi = tightened(net, (centre - half)[:, 0], (centre + half)[:, 0], G, g, member)
    unsafe = ((values <= g[:, None]) | ~member[:, None]).all(-1)
    assert not (refuted & unsafe.any(1)).any()
    inside = ((lo[:, None] <= x + 1e-15) & (x <= hi[:, None] + 1e-15)).all(-1)
    assert (inside | ~unsafe).all()
    assert (~inside).mean() > 0.05                      # and the limits do cut something away


def test_convolutions_are_left_out(tmp_path):
    writer = Net(np.random.default_rng(0))
    assert not supported(lowered(load_onnx(writer.save(tmp_path / "net.onnx", *images(writer))).eval(), N))


class Whole(nn.Module):
    """For each group of clauses the number that fail, and last an output that is 0 only where all inputs are 0 or 1."""

    def __init__(self, inputs, *groups):
        super().__init__()
        clauses = [clause for group in groups for clause in group]
        self.first, self.relu, self.last = nn.Linear(inputs, len(clauses) + 2 * inputs), nn.ReLU(), nn.Linear(
            len(clauses) + 2 * inputs, len(groups) + 1)
        W, b = torch.zeros(len(clauses) + 2 * inputs, inputs), torch.zeros(len(clauses) + 2 * inputs)
        for row, clause in enumerate(clauses):          # 1 - (the sum of its literals)
            b[row] = 1.0
            for literal in clause:
                W[row, abs(literal) - 1] -= float(np.sign(literal))
                b[row] -= float(literal < 0)
        eye = torch.eye(inputs)
        W[len(clauses):], b[-inputs:] = torch.cat([eye, 2 * eye]), -1.0             # min(x, 1 - x)
        out = torch.zeros(len(groups) + 1, len(W))
        for row, end in enumerate(np.cumsum([len(group) for group in groups])):
            out[row, end - len(groups[row]):end] = 1.0
        out[-1, len(clauses):-inputs], out[-1, -inputs:] = 1.0, -1.0
        with torch.no_grad():
            for layer, weight, bias in ((self.first, W, b), (self.last, out, torch.zeros(len(out)))):
                layer.weight.copy_(weight)
                layer.bias.copy_(bias)

    def forward(self, x):
        return self.last(self.relu(self.first(x)))


def decided(inputs, *groups, **more):
    """Whether the clauses of one of the groups can hold together."""
    rows = np.eye(len(groups) + 1)
    sets = [LinearSpec(rows[[i, -1]], np.zeros(2)) for i in range(len(groups))]
    region = Region(np.zeros(inputs), np.ones(inputs), sets)
    return verify_regions(lowered(Whole(inputs, *groups), inputs), [region], 30.0, **more)


def test_the_last_literal_of_a_clause_must_hold():
    net = lowered(Whole(2, [(1, 2)]), 2)
    refuted, lo, hi = tightened(net, np.array([[0.0, 0.0]]), np.array([[0.0, 1.0]]), np.eye(2)[None], np.zeros((1, 2)))
    assert not refuted.any()
    assert lo[0, 1] > 1 - 1e-9


def pigeons(holes):
    """One more pigeon than holes, every pigeon in a hole and no two in the same."""
    at = {(p, h): 1 + p * holes + h for p in range(holes + 1) for h in range(holes)}
    return len(at), [tuple(at[p, h] for h in range(holes)) for p in range(holes + 1)] + [
        (-at[p, h], -at[q, h]) for h in range(holes) for p, q in itertools.combinations(range(holes + 1), 2)]


def test_clauses_that_contradict_each_other_are_proved():
    found = decided(*pigeons(3))
    assert found.status == [Status.UNSAT] and found.boxes < 200


def satisfiable(clauses):
    return any(all(any((x[abs(v) - 1] == 1) == (v > 0) for v in clause) for clause in clauses)
               for x in itertools.product((0, 1), repeat=6))


@pytest.mark.parametrize("groups", [1, 2, 3])
@pytest.mark.parametrize("seed", range(25))
def test_random_clauses_are_decided_as_by_enumeration(groups, seed):
    rng = np.random.default_rng(seed)
    groups = [[tuple(int(v) for v in (rng.choice(6, 3, replace=False) + 1) * rng.choice([-1, 1], 3)) for _ in range(26)]
              for _ in range(groups)]
    some = any(satisfiable(clauses) for clauses in groups)
    assert decided(6, *groups).status == [Status.SAT if some else Status.UNSAT]


def test_sets_with_different_solutions_do_not_hide_each_other():
    """Each group has one solution, 1 0 1 0 ... and 0 1 0 1 ..., so no corner between the two solves one of them."""
    one = [(v if v % 2 else -v,) for v in range(1, 9)]
    other = [(-v,) for v, in one]
    never = one + [(-1, 2)]
    for groups in ((one, other), (never, other), (one, never)):
        assert decided(8, *groups).status == [Status.SAT]
    assert decided(8, never, other + [(1, -2)]).status == [Status.UNSAT]


@pytest.mark.parametrize("seed", range(8))
def test_the_box_left_has_the_unsafe_points_of_all_its_sets(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = lowered(nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)), 3)
    lb, width = rng.normal(size=(20, 3)), rng.choice([0.3, 1.0, 3.0], (20, 1)) * np.ones((20, 3))
    width[::4, 1] = 0.0                                              # an input that does not change
    part = np.stack(np.meshgrid(*[np.linspace(0, 1, 13)] * 3), -1).reshape(1, -1, 3)
    y = net(torch.as_tensor((lb[:, None] + width[:, None] * part).reshape(-1, 3))).numpy().reshape(20, -1, 2)
    box = np.repeat(np.arange(20), 3)                                # three sets of one row for each box
    G = rng.normal(size=(20, 1, 2))[box] + 0.2 * rng.normal(size=(60, 1, 2))
    values = np.einsum("nrm,npm->npr", G, y[box])
    g = np.quantile(values, 0.02, axis=1)
    batch = GraphBatch(net, lb, lb + width, np.tile(np.arange(3), (20, 1)))         # the columns in the order of lb
    above, on = {}, torch.as_tensor
    margin, _ = batch.outputs(on(G.reshape(20, 3, 2)), on(g.reshape(20, 3)), above=above)
    member = torch.eye(3, dtype=torch.bool).repeat(20, 1)
    sets = (on(G.reshape(20, 3, 2)[box]), on(g.reshape(20, 3)[box]), member, margin[box],
            {j: C[box] for j, C in above.items()})
    start, stop = torch.zeros(20, 3, dtype=torch.float64), torch.ones(20, 3, dtype=torch.float64)
    start, stop, none, _ = _inside(batch, on(lb), on(width), start, stop, on(box), sets)
    unsafe = (values <= g[:, None])[..., 0]
    assert not (none.numpy() & unsafe.any(1)).any()
    inside = (start.numpy()[box, None] <= part) & (part <= stop.numpy()[box, None])
    inside = (inside | (width[box, None] == 0)).all(-1)
    assert (inside | ~unsafe).all()
    assert (~inside).mean() > 0.02


@pytest.mark.parametrize("seed", range(4))
def test_no_unsafe_run_in_32_bits_is_lost(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 40), nn.ReLU(), nn.Linear(40, 1))
    plain = lowered(model, 2)
    net = GraphNet(with_errors_of_a_run((plain.plain[0] if plain.plain else plain).ops)).eval()
    x = np.random.default_rng(seed).uniform(-1, 1, (300, 2)).astype(np.float32)
    y = model(torch.tensor(x)).detach().numpy().astype(np.float64)              # one box around each point
    away = np.array([1e-3, 0.0])
    lb, ub = x - away, x + away
    for sign in (1.0, -1.0):
        refuted, lo, hi = tightened(net, lb, ub, np.full((300, 1, 1), sign), sign * y)
        assert not refuted.any() and (lo <= x).all() and (x <= hi).all()


@pytest.mark.parametrize("seed", range(4))
def test_the_error_of_a_run_counts_where_the_limits_are_exact(seed):
    """One value all the way through, so that an input at the limit is lost if an error is not counted."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(1, 1), nn.ReLU(), nn.Linear(1, 1))
    with torch.no_grad():
        model[0].weight.abs_().add_(0.5)
        model[2].weight.abs_().add_(0.5)
        model[0].bias.fill_(3.0)
    plain = lowered(model, 1)
    net = GraphNet(with_errors_of_a_run((plain.plain[0] if plain.plain else plain).ops)).eval()
    x = np.random.default_rng(seed).uniform(-1, 1, (500, 1)).astype(np.float32)
    y = model(torch.tensor(x)).detach().numpy().astype(np.float64)
    for sign in (1.0, -1.0):
        refuted, lo, hi = tightened(net, x - 1e-3, x + 1e-3, np.full((500, 1, 1), sign), sign * y)
        assert not refuted.any() and (lo <= x).all() and (x <= hi).all()
        assert np.minimum(hi - x, x - lo).max() < 1e-5


def test_the_square_of_a_number_that_float64_cannot_square(tmp_path):
    """y = x0 + (1e-180 x1)^2 is at most -0.5 where x0 is. In float64 the square is 0, and its root is not."""
    writer = Net(np.random.default_rng(0), 2)
    first, small = (writer("MatMul", "x", writer.constant(np.eye(2)[:, i:i + 1])) for i in (0, 1))
    for _ in range(6):
        small = writer("Mul", small, writer.constant([1e-30]))
    path = writer.save(tmp_path / "net.onnx", writer("Add", first, writer("Mul", small, small)), 1)
    refuted, lo, hi = tightened(lowered(load_onnx(path).eval(), 2), np.array([[-1.0, 0.5]]), np.array([[1.0, 1.0]]),
                                np.array([[[1.0]]]), np.array([[-0.5]]))
    assert not refuted[0] and lo[0, 0] == -1.0 and hi[0, 0] >= -0.5
