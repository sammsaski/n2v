"""Tests for Zonotope pre-pass bounds precomputation."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from n2v.sets import Star, Zono, Box
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono


class TestComputeIntermediateBounds:
    """Tests for compute_intermediate_bounds on Sequential models."""

    def _make_fc_model(self):
        """Create a small FC model: Linear(3,5) -> ReLU -> Linear(5,3) -> ReLU -> Linear(3,2)."""
        model = nn.Sequential(
            nn.Linear(3, 5),
            nn.ReLU(),
            nn.Linear(5, 3),
            nn.ReLU(),
            nn.Linear(3, 2),
        )
        model.eval()
        return model

    def test_returns_bounds_at_each_relu(self):
        """Pre-pass should return bounds keyed by layer reference for each ReLU."""
        from n2v.utils.bounds_precomputation import compute_intermediate_bounds

        model = self._make_fc_model()
        lb = np.array([[-1.0], [-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        input_set = Star.from_bounds(lb, ub)

        layer_bounds = compute_intermediate_bounds(model, input_set)

        # model layers: Linear_1, ReLU_2, Linear_3, ReLU_4, Linear_5
        # Should have bounds at the two ReLUs
        assert 'ReLU_2' in layer_bounds, "Should have bounds for the first ReLU"
        assert 'ReLU_4' in layer_bounds, "Should have bounds for the second ReLU"
        assert len(layer_bounds) == 2

    def test_bounds_shapes_match_layer_dims(self):
        """Bounds should have shape matching the layer input dimension."""
        from n2v.utils.bounds_precomputation import compute_intermediate_bounds

        model = self._make_fc_model()
        lb = np.array([[-1.0], [-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        input_set = Star.from_bounds(lb, ub)

        layer_bounds = compute_intermediate_bounds(model, input_set)

        # First ReLU input has dim 5 (output of Linear(3,5))
        pre_lb, pre_ub = layer_bounds['ReLU_2']
        assert pre_lb.shape == (5, 1)
        assert pre_ub.shape == (5, 1)

        # Second ReLU input has dim 3 (output of Linear(5,3))
        pre_lb, pre_ub = layer_bounds['ReLU_4']
        assert pre_lb.shape == (3, 1)
        assert pre_ub.shape == (3, 1)

    def test_bounds_contain_sampled_points(self):
        """Pre-pass bounds must contain all concrete activations (soundness)."""
        from n2v.utils.bounds_precomputation import compute_intermediate_bounds

        model = self._make_fc_model()
        lb = np.array([[-1.0], [-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        input_set = Star.from_bounds(lb, ub)

        layer_bounds = compute_intermediate_bounds(model, input_set)

        # Sample 500 points from input range
        np.random.seed(42)
        n_samples = 500
        samples = lb + (ub - lb) * np.random.rand(3, n_samples)

        # Forward through model layer by layer, check each ReLU input
        layers = list(model.children())
        for s in range(n_samples):
            x = torch.tensor(samples[:, s:s+1].T, dtype=torch.float32)
            for i, layer in enumerate(layers):
                key = f"{type(layer).__name__}_{i + 1}"
                if key in layer_bounds:
                    # Check: activation at this point is within bounds
                    activation = x.detach().numpy().flatten()
                    pre_lb, pre_ub = layer_bounds[key]
                    assert np.all(activation >= pre_lb.flatten() - 1e-6), \
                        f"Sample {s} below lower bound at layer {i}"
                    assert np.all(activation <= pre_ub.flatten() + 1e-6), \
                        f"Sample {s} above upper bound at layer {i}"
                x = layer(x)

    def test_lb_leq_ub(self):
        """Lower bounds must be <= upper bounds everywhere."""
        from n2v.utils.bounds_precomputation import compute_intermediate_bounds

        model = self._make_fc_model()
        lb = np.array([[-0.5], [-0.5], [-0.5]])
        ub = np.array([[0.5], [0.5], [0.5]])
        input_set = Star.from_bounds(lb, ub)

        layer_bounds = compute_intermediate_bounds(model, input_set)

        for layer_id, (pre_lb, pre_ub) in layer_bounds.items():
            assert np.all(pre_lb <= pre_ub + 1e-10), \
                f"lb > ub at layer {layer_id}"

    def test_accepts_box_input(self):
        """Should accept Box as input set."""
        from n2v.utils.bounds_precomputation import compute_intermediate_bounds

        model = self._make_fc_model()
        lb = np.array([[-1.0], [-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        input_set = Box(lb, ub)

        layer_bounds = compute_intermediate_bounds(model, input_set)
        assert len(layer_bounds) == 2

    def test_accepts_zono_input(self):
        """Should accept Zono as input set."""
        from n2v.utils.bounds_precomputation import compute_intermediate_bounds

        model = self._make_fc_model()
        lb = np.array([[-1.0], [-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        input_set = Zono.from_bounds(lb, ub)

        layer_bounds = compute_intermediate_bounds(model, input_set)
        assert len(layer_bounds) == 2

    def test_leakyrelu_detected(self):
        """Should also store bounds before LeakyReLU layers."""
        from n2v.utils.bounds_precomputation import compute_intermediate_bounds

        model = nn.Sequential(
            nn.Linear(3, 4),
            nn.LeakyReLU(0.1),
            nn.Linear(4, 2),
        )
        model.eval()
        lb = np.array([[-1.0], [-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        input_set = Star.from_bounds(lb, ub)

        layer_bounds = compute_intermediate_bounds(model, input_set)
        assert 'LeakyReLU_2' in layer_bounds
        pre_lb, pre_ub = layer_bounds['LeakyReLU_2']
        assert pre_lb.shape == (4, 1)

    def test_stable_neurons_identified(self):
        """With biased weights, some neurons should be provably stable."""
        from n2v.utils.bounds_precomputation import compute_intermediate_bounds

        # Create model where first Linear has large positive bias
        model = nn.Sequential(
            nn.Linear(2, 3),
            nn.ReLU(),
            nn.Linear(3, 1),
        )
        model.eval()
        # Set bias so that output of Linear is always positive for small inputs
        with torch.no_grad():
            model[0].weight.copy_(torch.eye(3, 2) * 0.1)
            model[0].bias.copy_(torch.tensor([10.0, -10.0, 0.0]))

        lb = np.array([[-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0]])
        input_set = Star.from_bounds(lb, ub)

        layer_bounds = compute_intermediate_bounds(model, input_set)
        pre_lb, pre_ub = layer_bounds['ReLU_2']

        # Neuron 0: bias=10, weight*input in [-0.1, 0.1] -> always active (lb >= 0)
        assert pre_lb[0, 0] >= 0, "Neuron 0 should be provably active"
        # Neuron 1: bias=-10, weight*input in [-0.1, 0.1] -> always inactive (ub <= 0)
        assert pre_ub[1, 0] <= 0, "Neuron 1 should be provably inactive"


# --------------------------------------------------------------------------- #
# Helpers of the pass, with values written down by hand                         #
# --------------------------------------------------------------------------- #
from fractions import Fraction  # noqa: E402

import torch.fx as fx  # noqa: E402

from n2v.utils import bounds_precomputation as bp  # noqa: E402

_ETA = 2.0 ** -1074


class TestPrePassHelpers:

    def test_recorded_bounds_of_an_image_layer_are_reordered_to_its_rows(self):
        """A (C, H, W) = (2, 2, 3) layer's channel-major bounds come back in
        (height, width, channel) order; a flat layer (shape None) and a
        (C, L) layer of a Conv1d come back as they are; both as columns,
        lower first. Catches a wrong permutation, a reorder applied to a
        rank-2 shape, and the ends swapped or duplicated."""
        lb = np.arange(12, dtype=np.float64)          # value = c*6 + h*3 + w
        ub = lb + 100.0
        lo, hi = bp._record_spatial_bounds(lb, ub, (2, 2, 3))
        expected = [c * 6 + h * 3 + w for h in range(2) for w in range(3)
                    for c in range(2)]
        assert lo.shape == hi.shape == (12, 1)
        assert lo.ravel().tolist() == expected
        assert hi.ravel().tolist() == [v + 100.0 for v in expected]
        for shape in (None, (2, 6)):
            lo, hi = bp._record_spatial_bounds(lb, ub, shape)
            assert lo.ravel().tolist() == lb.tolist()
            assert hi.ravel().tolist() == ub.tolist()

    def test_layer_bounds_hull_every_set_with_its_rounding_radius(self):
        """Two zonotopes entering one layer: the recorded interval holds
        both sets' bounds, and the rounding radius of a set moves it outward
        by at least that much on each side. Catches a hull of the wrong ends
        or of the first set only, and a radius left out or applied from one
        side only."""
        z1 = Zono.from_bounds(np.array([-1.0, 0.5, 2.0]), np.array([1.0, 0.75, 3.0]))
        z2 = Zono.from_bounds(np.array([-0.5, -4.0, 2.5]), np.array([2.0, 0.25, 2.75]))
        radius = np.array([2.0 ** -40, 0.0, 0.5])
        z1.rounding_radius = radius
        z2.rounding_radius = radius
        hull_lo = np.array([-1.0, -4.0, 2.0])
        hull_hi = np.array([2.0, 0.75, 3.0])
        lo, hi = bp._zono_layer_bounds([z1, z2])
        assert lo.shape == hi.shape == (3, 1)
        for i in range(3):
            assert Fraction(lo[i, 0]) <= Fraction(hull_lo[i]) - Fraction(radius[i])
            assert Fraction(hi[i, 0]) >= Fraction(hull_hi[i]) + Fraction(radius[i])

    def test_zono_method_runs_the_zonotope_pass(self):
        """On ``y = x - x`` (Linear(1, 2) of (1, 1), Linear(2, 1) of
        (1, -1), ReLU) over x in [-1, 1] the zonotope pass keeps the
        correlation and records an interval within 1e-12 of [0, 0], where
        intervals give [-2, 2]: the observable of the option. Catches
        ``method='zonotope'`` running the interval pass (an ignored option)."""
        l1 = nn.Linear(1, 2, bias=False).double()
        l2 = nn.Linear(2, 1, bias=False).double()
        with torch.no_grad():
            l1.weight.copy_(torch.tensor([[1.0], [1.0]], dtype=torch.float64))
            l2.weight.copy_(torch.tensor([[1.0, -1.0]], dtype=torch.float64))
        model = nn.Sequential(l1, l2, nn.ReLU())
        S = Star.from_bounds(np.array([[-1.0]]), np.array([[1.0]]))
        for target in (model, fx.symbolic_trace(model)):
            zono = list(bp.compute_intermediate_bounds(target, S, 'zonotope')
                        .values())[0]
            ibp = list(bp.compute_intermediate_bounds(target, S, 'interval')
                       .values())[0]
            assert zono[0][0, 0] <= 0.0 <= zono[1][0, 0]
            assert zono[1][0, 0] - zono[0][0, 0] <= 1e-12
            assert ibp[0][0, 0] <= -2.0 and ibp[1][0, 0] >= 2.0

    def test_zonotope_pass_keeps_the_bounds_before_a_node_it_cannot_reach(
            self):
        """A traced model with ``torch.cumsum`` (no reach rule) after the
        first ReLU: the zonotope pass records the first ReLU, whose bounds
        hold its input, and nothing behind the cumsum. Catches a pass that
        drops everything when it stops, and one that records layers behind
        a node it could not reach."""
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1, self.fc2 = nn.Linear(2, 2), nn.Linear(2, 2)
                self.act1, self.act2 = nn.ReLU(), nn.ReLU()

            def forward(self, x):
                return self.act2(self.fc2(torch.cumsum(self.act1(
                    self.fc1(x)), 1)))
        net = Net().double()
        with torch.no_grad():
            net.fc1.weight.copy_(torch.tensor([[1.0, -1.0], [0.5, 2.0]]))
            net.fc1.bias.copy_(torch.tensor([0.25, -0.5]))
        S = Star.from_bounds(np.array([[-1.0], [-2.0]]),
                             np.array([[3.0], [1.0]]))
        bounds = bp.compute_intermediate_bounds(fx.symbolic_trace(net), S,
                                                method='zonotope')
        assert list(bounds) == ['ReLU_2']
        lo, hi = bounds['ReLU_2']
        # fc1 over the box: row 0 in [-1.75, 5.25], row 1 in [-5, 3]
        assert lo[0, 0] <= -1.75 and hi[0, 0] >= 5.25
        assert lo[1, 0] <= -5.0 and hi[1, 0] >= 3.0
