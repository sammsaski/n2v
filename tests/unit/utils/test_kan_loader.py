"""Loading KANs from the benchmark format, efficient-kan and pykan."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.nn import KAN, KANLinear
from n2v.utils import convert_kan, load_kan, save_kan
from tests.fixtures.kan.helpers import fixture_path, forward, random_kan


class EfficientKANLinear(nn.Module):
    """The attributes and forward of efficient-kan's KANLinear (MIT licence)."""

    def __init__(self, n_in, n_out, grid_size=5, spline_order=3):
        super().__init__()
        self.in_features, self.out_features = n_in, n_out
        self.grid_size, self.spline_order = grid_size, spline_order
        h = 2.0 / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1) * h - 1)
        self.register_buffer("grid", grid.expand(n_in, -1).contiguous())
        self.base_weight = nn.Parameter(torch.randn(n_out, n_in))
        self.spline_weight = nn.Parameter(torch.randn(n_out, n_in, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.randn(n_out, n_in))
        self.enable_standalone_scale_spline = True
        self.base_activation = nn.SiLU()

    def b_splines(self, x):
        g, x = self.grid, x.unsqueeze(-1)
        b = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            b = ((x - g[:, :-(k + 1)]) / (g[:, k:-1] - g[:, :-(k + 1)]) * b[:, :, :-1]
                 + (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * b[:, :, 1:])
        return b

    def forward(self, x):
        w = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        return (self.base_activation(x) @ self.base_weight.T
                + self.b_splines(x).flatten(1) @ w.flatten(1).T)


class EfficientKAN(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.layers = nn.ModuleList(
            EfficientKANLinear(a, b) for a, b in zip(widths, widths[1:]))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.parametrize("name", ["e1-annulus-pwl", "cs1-barrier-cubic",
                                  "lorenz-e23-d3-cubic"])
def test_load_benchmark_file(name):
    net = load_kan(fixture_path(name))
    assert isinstance(net, KAN)
    assert all(isinstance(m, KANLinear) for m in net)
    assert net[0].is_piecewise_affine == name.endswith("pwl")


def test_save_load_round_trip(tmp_path):
    net = random_kan([2, 3, 1], seed=4)
    save_kan(net, tmp_path / "net.npz")
    back = load_kan(tmp_path / "net.npz")
    x = np.random.default_rng(0).uniform(-2, 2, size=(50, 2))
    np.testing.assert_allclose(forward(back, x), forward(net, x), atol=1e-12)


def test_save_load_keeps_a_non_uniform_grid(tmp_path):
    net = random_kan([2, 1], seed=4)
    with torch.no_grad():
        net[0].grid += 0.05 * torch.sin(37.0 * net[0].grid)
    save_kan(net, tmp_path / "net.npz")
    x = np.random.default_rng(0).uniform(-2, 2, size=(50, 2))
    np.testing.assert_allclose(forward(load_kan(tmp_path / "net.npz"), x),
                               forward(net, x), atol=1e-12)


def test_convert_efficient_kan():
    torch.manual_seed(0)
    src = EfficientKAN([2, 4, 2]).double()
    x = np.random.default_rng(1).uniform(-2.5, 2.5, size=(300, 2))
    np.testing.assert_allclose(forward(convert_kan(src), x), forward(src, x), atol=1e-10)


def test_convert_rejects_another_base_activation():
    src = EfficientKAN([2, 2]).double()
    src.layers[0].base_activation = nn.GELU()
    with pytest.raises(NotImplementedError, match="SiLU"):
        convert_kan(src)


def test_convert_rejects_unrelated_models():
    with pytest.raises(TypeError):
        convert_kan(nn.Linear(2, 2))


class TestPykan:
    @pytest.fixture
    def source(self, tmp_path):
        kan = pytest.importorskip("kan")
        torch.manual_seed(0)
        return kan.KAN(width=[2, 4, 1], grid=4, k=3, seed=0, auto_save=False,
                       ckpt_path=str(tmp_path))

    def test_parity(self, source):
        with torch.no_grad():
            source.node_bias[0] += 0.3
            source.node_scale[0] *= 1.7
            source.subnode_bias[0] -= 0.2
        net = convert_kan(source)
        x = np.random.default_rng(1).uniform(-2.5, 2.5, size=(200, 2))
        want = source.double()(torch.as_tensor(x)).detach().numpy()
        np.testing.assert_allclose(forward(net.double(), x), want, atol=1e-6)

    def test_symbolic_edges_are_refused(self, source):
        source.fix_symbolic(0, 0, 0, "sin", fit_params_bool=False, verbose=False)
        with pytest.raises(NotImplementedError, match="symbolic"):
            convert_kan(source)


class TestMatFiles:
    """The ``.mat`` layout shared with NNV's ``load_KAN_from_mat``."""

    @pytest.mark.parametrize("order,base", [(1, False), (3, True)])
    def test_round_trip(self, tmp_path, order, base):
        net = KAN([1, 3, 2], grid_size=4, spline_order=order, use_base=base).double()
        save_kan(net, tmp_path / "net.mat")
        back = load_kan(tmp_path / "net.mat")
        x = 3 * torch.rand(50, 1, dtype=torch.float64) - 1.5
        assert torch.equal(net(x), back(x))

    def test_layout(self, tmp_path):
        from scipy.io import loadmat
        save_kan(KAN([2, 3, 1], grid_size=4, spline_order=1, use_base=False),
                 tmp_path / "net.mat")
        m = loadmat(tmp_path / "net.mat")
        assert m["coef"].shape == (1, 2) and m["coef"][0, 0].shape == (3, 2, 5)
        assert m["grid"][0, 0].shape == (2, 7) and m["base"][0, 0].size == 0
        assert m["order"].ravel().tolist() == [1, 1]

    def test_other_mat_file_is_refused(self, tmp_path):
        from scipy.io import savemat
        savemat(tmp_path / "x.mat", {"W": np.eye(2)})
        with pytest.raises(ValueError, match="not a KAN file"):
            load_kan(tmp_path / "x.mat")
