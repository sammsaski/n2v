"""GraphNeuralNetwork.from_pyg: parity and reach soundness against real PyG layers.

The reference forward pass is PyTorch Geometric itself (float64), so these
tests check n2v's GNN semantics independently of n2v's own evaluate functions.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
import torch.nn as tnn  # noqa: E402
from torch_geometric.data import Data  # noqa: E402
from torch_geometric.nn import GCNConv, SAGEConv, GINEConv  # noqa: E402

from n2v.errors import ModelError  # noqa: E402
from n2v.nn import GraphNeuralNetwork  # noqa: E402
from n2v.sets import GraphStar  # noqa: E402


N, F, H = 6, 3, 4
# directed edges (src -> dst); node 5 has no incoming edges (isolated for aggregation)
EDGES = np.array([[0, 1, 1, 2, 3, 2, 4, 0, 3],
                  [1, 0, 2, 1, 2, 3, 3, 4, 4]])
EDGE_DIM = 2


class PygNet(tnn.Module):
    """Conv stack with ReLU between layers (optionally after the last)."""

    def __init__(self, convs, relu_output=False, edge_arg=None):
        super().__init__()
        self.convs = tnn.ModuleList(convs)
        self.relu_output = relu_output
        self.edge_arg = edge_arg

    def forward(self, x, edge_index, edge=None):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge) if edge is not None else conv(x, edge_index)
            if i < len(self.convs) - 1 or self.relu_output:
                x = torch.relu(x)
        return x


def _mlp(fin, fout):
    return tnn.Sequential(tnn.Linear(fin, H), tnn.ReLU(), tnn.Linear(H, fout))


def _build(case):
    torch.manual_seed(0)
    edge = None
    if case == "gcn":
        convs = [GCNConv(F, F), GCNConv(F, 2)]
    elif case == "gcn_no_self_loops":
        convs = [GCNConv(F, F, add_self_loops=False), GCNConv(F, 2, add_self_loops=False)]
    elif case == "gcn_improved":
        convs = [GCNConv(F, F, improved=True), GCNConv(F, 2, improved=True)]
    elif case == "gcn_unnormalized":
        convs = [GCNConv(F, F, normalize=False), GCNConv(F, 2, normalize=False)]
    elif case == "gcn_edge_weight":
        convs = [GCNConv(F, F), GCNConv(F, 2)]
        edge = torch.rand(EDGES.shape[1], dtype=torch.float64) + 0.5
    elif case == "sage_mean":
        convs = [SAGEConv(F, F), SAGEConv(F, 2)]
    elif case == "sage_add":
        convs = [SAGEConv(F, F, aggr="add"), SAGEConv(F, 2, aggr="add")]
    elif case == "sage_no_root":
        convs = [SAGEConv(F, F, root_weight=False), SAGEConv(F, 2, root_weight=False, bias=False)]
    elif case == "gine_edge_dim":
        convs = [GINEConv(_mlp(F, F), edge_dim=EDGE_DIM, train_eps=True),
                 GINEConv(_mlp(F, 2), edge_dim=EDGE_DIM, train_eps=True)]
        with torch.no_grad():
            convs[0].eps.fill_(0.3)
        edge = torch.randn(EDGES.shape[1], EDGE_DIM, dtype=torch.float64)
    elif case == "gine_no_edge_dim":
        convs = [GINEConv(_mlp(F, F)), GINEConv(_mlp(F, F))]
        edge = torch.randn(EDGES.shape[1], F, dtype=torch.float64)
    else:
        raise ValueError(case)
    return PygNet(convs).double().eval(), edge


def _n2v_net(case, model, edge, relu_output=False):
    kwargs = {}
    if case.startswith("gine"):
        kwargs["edge_attr"] = edge
    elif edge is not None:
        kwargs["edge_weight"] = edge
    return GraphNeuralNetwork.from_pyg(model, torch.as_tensor(EDGES), N,
                                       relu_output=relu_output, **kwargs)


def _pyg_forward(model, X, edge):
    with torch.no_grad():
        return model(torch.as_tensor(X), torch.as_tensor(EDGES), edge).numpy()


CASES = ["gcn", "gcn_no_self_loops", "gcn_improved", "gcn_unnormalized", "gcn_edge_weight",
         "sage_mean", "sage_add", "sage_no_root", "gine_edge_dim", "gine_no_edge_dim"]


@pytest.mark.parametrize("case", CASES)
def test_forward_parity_with_pyg(case):
    model, edge = _build(case)
    net = _n2v_net(case, model, edge)
    rng = np.random.default_rng(1)
    for _ in range(5):
        X = rng.normal(size=(N, F))
        np.testing.assert_allclose(net.evaluate(X), _pyg_forward(model, X, edge), atol=1e-10)


def test_relu_output_flag_matches_model():
    model, edge = _build("sage_mean")
    model.relu_output = True
    net = _n2v_net("sage_mean", model, edge, relu_output=True)
    X = np.random.default_rng(2).normal(size=(N, F))
    np.testing.assert_allclose(net.evaluate(X), _pyg_forward(model, X, edge), atol=1e-10)


@pytest.mark.parametrize("case", CASES)
def test_reach_contains_pyg_outputs(case):
    model, edge = _build(case)
    net = _n2v_net(case, model, edge)
    rng = np.random.default_rng(3)
    base, eps = rng.normal(size=(N, F)), 0.1
    out = net.reach(GraphStar.from_bounds(base - eps, base + eps))
    lb, ub = out[0].bounds()
    samples = [base + rng.uniform(-eps, eps, size=base.shape) for _ in range(150)]
    samples += [base + eps * rng.choice([-1.0, 1.0], size=base.shape) for _ in range(150)]
    for X in samples:
        Y = _pyg_forward(model, X, edge)
        assert np.all(Y >= lb - 1e-7) and np.all(Y <= ub + 1e-7)


@pytest.mark.parametrize("case", ["gcn", "sage_mean"])
def test_exact_reach_contains_pyg_outputs(case):
    model, edge = _build(case)
    net = _n2v_net(case, model, edge)
    rng = np.random.default_rng(4)
    base, eps = rng.normal(size=(N, F)), 0.05
    boxes = [s.bounds() for s in net.reach(GraphStar.from_bounds(base - eps, base + eps),
                                               method="exact")]
    for _ in range(200):
        Y = _pyg_forward(model, base + eps * rng.choice([-1.0, 1.0], size=base.shape), edge)
        assert any(np.all(Y >= lb - 1e-7) and np.all(Y <= ub + 1e-7) for lb, ub in boxes)


def test_accepts_single_conv_and_list():
    torch.manual_seed(0)
    conv = GCNConv(F, 2).double()
    X = np.random.default_rng(5).normal(size=(N, F))
    ref = conv(torch.as_tensor(X), torch.as_tensor(EDGES)).detach().numpy()
    for model in (conv, [conv]):
        net = GraphNeuralNetwork.from_pyg(model, EDGES, N)
        np.testing.assert_allclose(net.evaluate(X), ref, atol=1e-10)


def test_rejects_unsupported_configurations():
    with pytest.raises(ValueError):
        GraphNeuralNetwork.from_pyg([SAGEConv(F, 2, project=True)], EDGES, N)
    with pytest.raises(ValueError):
        GraphNeuralNetwork.from_pyg([SAGEConv(F, 2, aggr="max")], EDGES, N)
    with pytest.raises(ValueError):
        GraphNeuralNetwork.from_pyg([GCNConv(F, F), SAGEConv(F, 2)], EDGES, N)
    with pytest.raises(ValueError):
        GraphNeuralNetwork.from_pyg([GCNConv(F, F), GCNConv(F, 2, improved=True)], EDGES, N)
    with pytest.raises(ValueError):
        GraphNeuralNetwork.from_pyg([GINEConv(_mlp(F, 2), edge_dim=EDGE_DIM)], EDGES, N)
    with pytest.raises(ValueError):
        GraphNeuralNetwork.from_pyg(
            [GINEConv(tnn.Sequential(tnn.Linear(F, 2)), edge_dim=EDGE_DIM)], EDGES, N,
            edge_attr=np.zeros((EDGES.shape[1], EDGE_DIM)))
    with pytest.raises(ValueError):
        GraphNeuralNetwork.from_pyg(tnn.Linear(F, 2), EDGES, N)
    weights = np.ones(EDGES.shape[1])
    with pytest.raises(ValueError, match="edge_weight=None"):
        GraphNeuralNetwork.from_pyg([SAGEConv(F, 2)], EDGES, N, edge_weight=weights)
    with pytest.raises(ValueError, match="edge_weight=None"):
        GraphNeuralNetwork.from_pyg(
            [GINEConv(_mlp(F, 2), edge_dim=EDGE_DIM)], EDGES, N,
            edge_attr=np.zeros((EDGES.shape[1], EDGE_DIM)), edge_weight=weights)
    for conv in (GCNConv(F, 2), SAGEConv(F, 2)):
        with pytest.raises(ValueError, match="edge_attr=None"):
            GraphNeuralNetwork.from_pyg([conv], EDGES, N,
                                        edge_attr=np.zeros((EDGES.shape[1], EDGE_DIM)))


class TanhSkipNet(tnn.Module):
    """Two GCNConv layers with a tanh between them and a skip connection around them."""

    def __init__(self):
        super().__init__()
        self.conv1, self.conv2 = GCNConv(F, H), GCNConv(H, F)

    def forward(self, x, edge_index):
        return self.conv2(torch.tanh(self.conv1(x, edge_index)), edge_index) + x


def test_refuses_a_model_whose_forward_is_not_its_conv_layers_and_relus():
    """Soundness test: the converted network of a model whose forward applies
    a tanh and a skip connection around its conv layers computes another
    function than the model, and from_pyg refuses the model."""
    torch.manual_seed(0)
    with pytest.raises(ModelError, match="differs from the model"):
        GraphNeuralNetwork.from_pyg(TanhSkipNet().eval(), torch.as_tensor(EDGES), N)


class DataNet(tnn.Module):
    """A GCN whose forward reads a Data object."""

    def __init__(self):
        super().__init__()
        self.conv1, self.conv2 = GCNConv(F, H), GCNConv(H, 2)

    def forward(self, data):
        return self.conv2(torch.relu(self.conv1(data.x, data.edge_index)), data.edge_index)


def test_forward_argument_runs_a_model_whose_forward_takes_other_arguments():
    """API unit test: from_pyg(..., forward=...) runs the given callable as
    the model. The default call of a model whose forward takes other
    arguments is refused with the argument named, the given forward is
    checked against the converted network, and a counterexample replays on
    it."""
    torch.manual_seed(0)
    model = DataNet().double().eval()
    ei = torch.as_tensor(EDGES)
    with pytest.raises(ModelError, match=r"pass forward=lambda x: model\(x, \.\.\.\) to from_pyg"):
        GraphNeuralNetwork.from_pyg(model, ei, N)
    with pytest.raises(ModelError, match="differs from the model"):
        GraphNeuralNetwork.from_pyg(model, ei, N, forward=lambda x: 2 * model(Data(x=x, edge_index=ei)))

    net = GraphNeuralNetwork.from_pyg(model, ei, N, forward=lambda x: model(Data(x=x, edge_index=ei)))
    base = np.random.default_rng(6).normal(size=(N, F))
    with torch.no_grad():
        Y = model(Data(x=torch.as_tensor(base), edge_index=ei)).numpy()
    np.testing.assert_allclose(net.evaluate(base), Y, atol=1e-10)
    result = net.verify(base - 0.05, base + 0.05, Y + 0.05, Y + 100.0)
    assert result.verdict == "SAT"
    x = torch.as_tensor(result.counterexample.x.reshape(N, F))
    with torch.no_grad():
        replay = model(Data(x=x, edge_index=ei)).numpy()
    np.testing.assert_array_equal(replay.ravel(), result.counterexample.y)


def test_counterexample_of_a_float32_model_replays_on_the_model():
    """API unit test: the counterexample of a SAT of a network built from a
    float32 model lies in the input box as written, is a float32 point, and
    gives the stored output when the model itself is fed it in float32."""
    torch.manual_seed(0)
    model = PygNet([GCNConv(F, F), GCNConv(F, 2)]).eval()
    ei = torch.as_tensor(EDGES)
    net = GraphNeuralNetwork.from_pyg(model, ei, N)
    base = np.random.default_rng(7).normal(size=(N, F))
    Y = net.evaluate(base)
    lb, ub = base - 0.05, base + 0.05
    result = net.verify(lb, ub, Y + 0.05, Y + 100.0)
    assert result.verdict == "SAT"
    x, y = result.counterexample.x, result.counterexample.y
    assert np.all(x >= lb.ravel()) and np.all(x <= ub.ravel())
    assert np.array_equal(x.astype(np.float32).astype(np.float64), x)
    with torch.no_grad():
        replay = model(torch.as_tensor(x.reshape(N, F), dtype=torch.float32), ei).numpy()
    np.testing.assert_array_equal(replay.astype(np.float64).ravel(), y)
