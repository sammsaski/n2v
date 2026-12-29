"""The layers of a graph for the proofs with splits of ReLUs (n2v.refine.layers).

The converted network must be the same function as the graph, and must say how large the numbers behind its weights
are. A graph with an operation that these proofs do not know is refused.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from n2v.errors import UnsupportedError
from n2v.nn.conv_bounds import Bounds, Search
from n2v.nn.reach import trace_model
from n2v.refine.graph import GraphNet, LastAxis, Matrix, Op, lower_graph
from n2v.refine.layers import conv_net


class _Function(nn.Module):
    def __init__(self, function, **parts):
        super().__init__()
        self.function, self.parts = function, nn.ModuleDict(parts)

    def forward(self, x):
        return self.function(x, self.parts)


def _residual(x, m):
    x = F.relu(m["bn"](m["first"](x)))
    x = F.relu(m["second"](x) + m["short"](x))
    return m["last"](torch.flatten(x, 1))


def _networks():
    torch.manual_seed(3)
    return {
        "chain": ((6,), nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 3))),
        "convolutions": ((2, 6, 5), nn.Sequential(
            nn.Conv2d(2, 3, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(3, 4, (2, 1), bias=False), nn.ReLU(),
            nn.Flatten(), nn.Linear(24, 2))),
        "normalized": ((2, 5, 5), nn.Sequential(
            nn.Conv2d(2, 3, 3), nn.BatchNorm2d(3), nn.ReLU(), nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(27, 2))),
        "turned": ((3, 2, 2), nn.Sequential(
            nn.ConvTranspose2d(3, 2, 3, stride=2, output_padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(72, 2))),
        "means": ((2, 4, 4), nn.Sequential(nn.Conv2d(2, 3, 1), nn.ReLU(), nn.AvgPool2d(2), nn.Flatten(),
                                           nn.Linear(12, 2))),
        "residual": ((2, 6, 6), _Function(
            _residual, first=nn.Conv2d(2, 3, 3, padding=1), bn=nn.BatchNorm2d(3),
            second=nn.Conv2d(3, 4, 3, stride=2, padding=1), short=nn.Conv2d(3, 4, 1, stride=2),
            last=nn.Linear(36, 3))),
        "moved": ((2, 3, 4), _Function(
            lambda x, m: m["last"](F.relu(torch.cat([x.transpose(2, 3).flatten(1)[:, 3:20], 2.0 - x.flatten(1)], 1))),
            last=nn.Linear(41, 2))),
        "last axis": ((3, 4), nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Flatten(), nn.Linear(15, 2))),
        "linear": ((4,), nn.Linear(4, 2)),
        "ends in a ReLU": ((2, 4, 4), nn.Sequential(nn.Conv2d(2, 1, 3), nn.ReLU())),
        "no layer": ((3,), nn.ReLU()),
    }


def _graph(shape, model):
    model = model.double().eval()
    for part in model.modules():
        if isinstance(part, nn.BatchNorm2d):
            part.running_mean.normal_()
            part.running_var.uniform_(0.5, 2.0)
    net = lower_graph(trace_model(model), (1, *shape))
    assert net is not None
    return net


@pytest.mark.parametrize("name", list(_networks()))
def test_the_layers_are_the_same_function(name):
    shape, model = _networks()[name]
    layers = conv_net(_graph(shape, model))
    x = torch.randn(20, *shape, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    y = layers.forward(x.reshape(20, *layers.shapes[0]))
    assert len(layers.shapes[-1]) == 1 and layers.ops[-1].out == len(layers.shapes) - 1
    torch.testing.assert_close(y[layers.ops[-1].out], model(x).flatten(1), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("rows", [1, 3])
def test_a_large_matrix_on_the_last_axis(monkeypatch, rows):
    """The graph keeps such a matrix as one map for all rows of the tensor."""
    monkeypatch.setattr("n2v.refine.graph._MAX_ENTRIES", 0)
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2), nn.Flatten())
    net = _graph((rows, 4), model)
    assert [type(part) for op in net.ops for part in op.maps].count(LastAxis) == 2
    x = torch.randn(20, rows, 4, dtype=torch.float64)
    layers = conv_net(net)
    torch.testing.assert_close(layers.forward(x.flatten(1))[layers.ops[-1].out], model(x), rtol=1e-12, atol=1e-12)


def test_a_convolution_stays_one():
    shape, model = _networks()["convolutions"]
    kinds = [op.kind for op in conv_net(_graph(shape, model)).ops]
    assert kinds.count("conv") == 2 and kinds.count("linear") == 1 and kinds.count("relu") == 2


@pytest.mark.parametrize("name", ["convolutions", "normalized", "residual", "moved", "means", "last axis"])
def test_a_proof_over_the_layers_ends_at_the_largest_output(name):
    """No proof for a limit that an output of the box reaches, and one for a limit far above."""
    shape, model = _networks()[name]
    search = Search(conv_net(_graph(shape, model)))
    x = torch.rand(4000, *shape, dtype=torch.float64, generator=torch.Generator().manual_seed(2)) * 0.2 - 0.1
    x[:2000] = x[:2000].sign() * 0.1
    with torch.no_grad():
        y = model(x)
    lb, ub, row = np.full(shape, -0.1).ravel(), np.full(shape, 0.1).ravel(), -np.eye(1, y.shape[1])
    largest = float(y[:, 0].max())
    assert not search.prove(lb, ub, row, [-largest], seconds=2)
    assert search.prove(lb, ub, row, [-(largest + 100.0)], seconds=20)


def _with(maps, b=None, b_size=None, k=0, width=2):
    b = torch.zeros(width, dtype=torch.float64) if b is None else torch.tensor(b, dtype=torch.float64)
    size = b.abs() if b_size is None else torch.tensor(b_size, dtype=torch.float64)
    return GraphNet([Op("input", 2), Op("affine", width, (0,) * len(maps), tuple(maps), b, size, k)])


def _matrix(W, M=None):
    W = np.array(W, dtype=float)
    return Matrix(sp.csr_matrix(W), sp.csr_matrix(np.abs(W) if M is None else np.array(M, dtype=float)))


def test_the_size_behind_a_constant_is_kept():
    """b = 1e6 - 1e6 + 1 is 1, and as wrong as numbers of the size 2e6 are."""
    layers = conv_net(_with([_matrix([[1.0, 2.0], [3.0, 4.0]])], b=[1.0, 0.0], b_size=[2e6, 0.0]))
    sizes = [op.size.reshape(-1) for op in layers.ops if op.size is not None]
    assert max(float(size.max()) for size in sizes) >= 2e6


def _affine_with_numbers(b, b_size, form):
    """A graph whose first operation has these numbers in all its entries, in the forms that maps come in."""
    if form == "convolution":
        net = _graph((2, 3, 3), nn.Sequential(nn.Conv2d(2, 2, 2), nn.ReLU(), nn.Flatten()))
    elif form == "sum":
        net = _with([_matrix([[1.0, 2.0], [3.0, 4.0]]), _matrix([[0.0, 1.0], [1.0, 0.0]])])
    elif form == "matrix":
        net = _with([_matrix([[1.0, 2.0], [3.0, 4.0]])])
    elif form == "factors":
        net = _with([_matrix([[2.0, 0.0], [0.0, 3.0]])])
    else:
        rows = {"one row": 1, "rows": 3}[form]
        matrix = LastAxis(np.array([[1.0, 2.0], [3.0, 4.0]]), rows)
        net = GraphNet([Op("input", 2 * rows), Op("affine", 2 * rows, (0,), (matrix,))])
    (op, *_) = [op for op in net.ops if op.kind == "affine"]
    op.b, op.b_size = (torch.full((op.width,), number, dtype=torch.float64) for number in (b, b_size))
    return net


@pytest.mark.parametrize("form", ["convolution", "sum", "matrix", "factors", "one row", "rows"])
def test_the_constant_and_the_size_behind_it_reach_the_layers(form):
    layers = conv_net(_affine_with_numbers(-0.5, 1e6, form))
    assert max(float(op.size.max()) for op in layers.ops if op.size is not None) >= 1e6
    zero = torch.zeros(1, *layers.shapes[0], dtype=torch.float64)
    y = layers.forward(zero)[layers.ops[-1].out]
    assert (y == (0.0 if form == "convolution" else -0.5)).all()                # there a ReLU follows


@pytest.mark.parametrize("net, reason", [
    (_with([_matrix([[1.0, 0.0], [0.0, 1.0]], [[1.0, 5.0], [0.0, 1.0]])]), "weight"),
    (_with([_matrix([[1.0, 2.0], [3.0, 1.0]], [[1e6, 2.0], [3.0, 1.0]])]), "weight"),
    (_with([_matrix([[1.0, 2.0], [3.0, 1.0]], [[2.1, 2.0], [3.0, 1.0]])]), "weight"),
    (_with([_matrix([[1.0, 2.0], [3.0, 4.0]])], k=1000), "weight"),
    (GraphNet([Op("input", 2), Op("sigmoid", 2, (0,))]), "sigmoid"),
    (GraphNet([Op("input", 2), Op("product", 2, (0, 0))]), "product"),
])
def test_what_the_proofs_do_not_know_is_refused(net, reason):
    with pytest.raises(UnsupportedError, match=reason):
        conv_net(net)


def test_the_roundings_behind_a_weight_stay_far_below_what_the_proofs_allow():
    """`Bounds.K` is what the proofs allow for a pass through a layer. Half of the part that grows with the largest
    layer may go to the weights: with M <= 2 |W| those need at most 2 k 2^-53 |W|."""
    for width in (2, 3000):
        W = np.zeros((2, width))
        W[0], W[1] = 1.0, 2.0
        def net(k):
            b = torch.zeros(2, dtype=torch.float64)
            return GraphNet([Op("input", width), Op("affine", 2, (0,), (_matrix(W),), b, b, k)])
        allowed = 2 * (width + 200)
        layers = conv_net(net(allowed))
        assert 2 * 2 * allowed * 2.0 ** -53 <= Bounds(layers, *torch.zeros(2, 1, width, dtype=torch.float64)).K
        with pytest.raises(UnsupportedError, match="roundings"):
            conv_net(net(allowed + 1))


def test_groups_and_dilations_are_refused():
    for layer in (nn.Conv2d(2, 2, 2, groups=2), nn.Conv2d(2, 2, 2, dilation=2)):
        with pytest.raises(UnsupportedError, match="convolution"):
            conv_net(_graph((2, 5, 5), nn.Sequential(layer, nn.ReLU(), nn.Flatten())))
