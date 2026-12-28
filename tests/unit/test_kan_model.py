"""KANLinear / KAN: forward semantics, structure and tracing."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v import NeuralNetwork
from n2v.nn import KAN, KANLinear
from tests.fixtures.kan.helpers import random_kan, scipy_forward


class TestForward:
    @pytest.mark.parametrize("order", [1, 2, 3])
    @pytest.mark.parametrize("use_base", [True, False])
    def test_matches_scipy(self, order, use_base):
        layer = random_kan([3, 4], spline_order=order, use_base=use_base)[0]
        x = np.random.default_rng(1).uniform(-3, 3, size=(200, 3))
        got = layer(torch.as_tensor(x)).detach().numpy()
        np.testing.assert_allclose(got, scipy_forward(layer, x), atol=1e-10)

    def test_spline_vanishes_outside_the_extended_grid(self):
        layer = random_kan([1, 2], use_base=False)[0]
        first, last = float(layer.grid[0, 0]), float(layer.grid[0, -1])
        far = torch.tensor([[first - 1e-6], [last + 1e-6], [1e3], [-1e3]],
                           dtype=torch.float64)
        assert torch.all(layer(far) == 0)

    def test_non_uniform_grid(self):
        layer = random_kan([2, 3], spline_order=2)[0]
        with torch.no_grad():
            layer.grid += 0.05 * torch.sin(37.0 * layer.grid)
        assert torch.all(torch.diff(layer.grid, dim=1) > 0)
        x = np.random.default_rng(2).uniform(-2, 2, size=(100, 2))
        np.testing.assert_allclose(layer(torch.as_tensor(x)).detach().numpy(),
                                   scipy_forward(layer, x), atol=1e-10)

    def test_gradient_flows(self):
        net = KAN([2, 3, 1])
        net(torch.rand(5, 2)).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in net.parameters())


class TestStructure:
    def test_shapes(self):
        layer = KANLinear(3, 4, grid_size=5, spline_order=3)
        assert layer.grid.shape == (3, 5 + 2 * 3 + 1)
        assert layer.spline_weight.shape == (4, 3, 5 + 3)
        assert layer.base_weight.shape == (4, 3)

    def test_piecewise_affine_flag(self):
        assert KANLinear(2, 2, spline_order=1, use_base=False).is_piecewise_affine
        assert not KANLinear(2, 2, spline_order=1, use_base=True).is_piecewise_affine
        assert not KANLinear(2, 2, spline_order=3, use_base=False).is_piecewise_affine

    @pytest.mark.parametrize("kwargs", [dict(spline_order=0), dict(grid_size=0),
                                        dict(grid_range=(1.0, 1.0))])
    def test_rejects_bad_arguments(self, kwargs):
        with pytest.raises(ValueError):
            KANLinear(2, 2, **kwargs)

    def test_state_dict_round_trip(self):
        a = random_kan([2, 3, 1], seed=1)
        b = random_kan([2, 3, 1], seed=2)
        b.load_state_dict(a.state_dict())
        x = torch.rand(7, 2, dtype=torch.float64)
        assert torch.equal(a(x), b(x))


class TestTracing:
    """A KAN layer must reach the dispatcher whole, not as traced B-spline ops."""

    def test_layers_are_leaves(self):
        net = NeuralNetwork(random_kan([2, 3, 1]))
        assert [type(m) for m in net.layers] == [KANLinear, KANLinear]

    def test_bare_layer_as_model(self):
        net = NeuralNetwork(random_kan([2, 3])[0])
        assert [type(m) for m in net.layers] == [KANLinear]

    def test_mixed_with_other_layers(self):
        model = nn.Sequential(nn.Linear(2, 3), KANLinear(3, 3), nn.ReLU())
        assert [type(m) for m in NeuralNetwork(model).layers] == \
            [nn.Linear, KANLinear, nn.ReLU]

    def test_inside_a_custom_module(self):
        class Residual(nn.Module):
            def __init__(self):
                super().__init__()
                self.kan = KANLinear(2, 2)
                self.fc = nn.Linear(2, 2)

            def forward(self, x):
                return self.fc(self.kan(x)) + x

        assert str(NeuralNetwork(Residual())).count("KANLinear_1") >= 1
        graph = NeuralNetwork(Residual()).graph
        layers = [n.target for n in graph.graph.nodes if n.op == "call_module"]
        assert layers[:2] == ["kan", "fc"] and len(layers) == 3      # the sum is a layer too
