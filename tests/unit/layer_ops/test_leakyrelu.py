"""Tests for LeakyReLU layer reachability operations."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from n2v.errors import ModelError
from n2v.sets import Star, Zono, Box
from n2v.nn.layer_ops import leakyrelu_reach
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.rule import NodeInputs, RuleOptions


class TestLeakyReLUStarExact:
    """Tests for LeakyReLU exact with Star sets."""

    def test_always_active(self):
        """All-positive bounds: identity."""
        lb = np.array([[1.0], [2.0]])
        ub = np.array([[2.0], [3.0]])
        star = Star.from_bounds(lb, ub)

        result = leakyrelu_reach.leakyrelu_star_exact(nn.LeakyReLU(0.1), [star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        pytest.assert_star_valid(result[0])
        out_lb, out_ub = result[0].estimate_bounds()
        np.testing.assert_allclose(out_lb, lb.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(out_ub, ub.reshape(-1), atol=1e-6)

    def test_always_inactive(self):
        """All-negative bounds: scale by gamma."""
        lb = np.array([[-2.0], [-3.0]])
        ub = np.array([[-1.0], [-2.0]])
        star = Star.from_bounds(lb, ub)
        gamma = 0.1

        result = leakyrelu_reach.leakyrelu_star_exact(nn.LeakyReLU(gamma), [star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        out_lb, out_ub = result[0].estimate_bounds()
        np.testing.assert_allclose(out_lb, (gamma * lb).reshape(-1), atol=1e-6)
        np.testing.assert_allclose(out_ub, (gamma * ub).reshape(-1), atol=1e-6)

    def test_crossing_splits(self):
        """Crossing neuron: should split into 2."""
        lb = np.array([[-1.0], [1.0]])
        ub = np.array([[1.0], [2.0]])
        star = Star.from_bounds(lb, ub)

        result = leakyrelu_reach.leakyrelu_star_exact(nn.LeakyReLU(0.1), [star], NodeInputs(), RuleOptions())

        assert len(result) == 2
        for s in result:
            pytest.assert_star_valid(s)

    def test_dispatch(self):
        """LeakyReLU routed through dispatcher."""
        lb = np.array([[-1.0], [1.0]])
        ub = np.array([[1.0], [2.0]])
        star = Star.from_bounds(lb, ub)
        layer = nn.LeakyReLU(negative_slope=0.2)

        result = reach_layer(layer, [star], method='exact')
        assert len(result) == 2

    def test_gamma_zero_equals_relu(self):
        """gamma=0 should match ReLU behavior."""
        from n2v.nn.layer_ops import relu_reach
        lb = np.array([[-1.0], [-0.5]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        relu_result = relu_reach.relu_star_exact(None, [star], NodeInputs(), RuleOptions())
        leaky_result = leakyrelu_reach.leakyrelu_star_exact(nn.LeakyReLU(0.0), [star], NodeInputs(), RuleOptions())

        assert len(relu_result) == len(leaky_result)


class TestLeakyReLUStarApprox:
    """Tests for LeakyReLU approx with Star sets."""

    def test_no_splitting(self):
        """Approx should not split."""
        lb = np.array([[-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        result = leakyrelu_reach.leakyrelu_star_approx(nn.LeakyReLU(0.1), [star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        pytest.assert_star_valid(result[0])

    def test_dispatch_approx(self):
        """Approx routed through dispatcher."""
        lb = np.array([[-1.0]])
        ub = np.array([[1.0]])
        star = Star.from_bounds(lb, ub)
        layer = nn.LeakyReLU(negative_slope=0.1)

        result = reach_layer(layer, [star], method='approx')
        assert len(result) == 1


class TestLeakyReLUZono:
    """Tests for LeakyReLU with Zonotope."""

    def test_always_active(self):
        """All-positive Zono: identity."""
        zono = Zono.from_bounds(np.array([[1.0], [2.0]]), np.array([[2.0], [3.0]]))
        result = leakyrelu_reach.leakyrelu_zono_approx(nn.LeakyReLU(0.1), [zono], NodeInputs(), RuleOptions())
        assert len(result) == 1
        np.testing.assert_allclose(result[0].center.reshape(-1, 1), zono.center.reshape(-1, 1), atol=1e-6)

    def test_dispatch_zono(self):
        """Zono routed through dispatcher."""
        zono = Zono.from_bounds(np.array([[-1.0]]), np.array([[1.0]]))
        layer = nn.LeakyReLU(negative_slope=0.1)
        result = reach_layer(layer, [zono], method='approx')
        assert len(result) == 1
        pytest.assert_zono_valid(result[0])


@pytest.mark.parametrize("slope", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("kind,method", [("Star", "exact"), ("Star", "approx"),
                                         ("Zono", "approx"), ("Box", "approx")])
def test_a_slope_that_is_not_finite_is_refused(kind, method, slope):
    """Unit test of an API: a LeakyReLU whose slope is NaN or infinite is a
    model n2v cannot analyze; every rule refuses it with `ModelError`
    naming the slope, before any work, instead of answering with
    infinite bounds or failing later on the arrays it built."""
    lb, ub = np.array([[-1.0], [0.5]]), np.array([[1.0], [2.0]])
    input_set = {"Star": Star.from_bounds, "Zono": Zono.from_bounds, "Box": Box}[kind](lb, ub)
    with pytest.raises(ModelError, match="slope"):
        reach_layer(nn.LeakyReLU(negative_slope=slope), [input_set], method)


@pytest.mark.parametrize("box", ["infinite", "none", "none, a row bounds it above only"])
def test_approx_star_refuses_a_neuron_without_finite_bounds(box):
    """Unit test of an API: the approx Star rule, called directly on a star
    whose entry 0 has no finite bounds (one predicate variable with no row
    and an infinite box, or no box; or no box and the one row `a <= 1`, so
    that only the lower bound is infinite), refuses with `ValueError`,
    naming the entry and the remedy `with_finite_predicate_box`, since its
    relaxation needs a finite range. Through `reach_layer` such a star is
    refused or given a finite box before the rule runs."""
    bound = np.array([[np.inf]]) if box == "infinite" else None
    if "row" in box:
        C, d = np.array([[1.0]]), np.array([[1.0]])
    else:
        C, d = np.zeros((0, 1)), np.zeros((0, 1))
    star = Star(np.array([[0.0, 1.0], [1.0, 0.0]]), C, d,
                None if bound is None else -bound, bound)
    with pytest.raises(ValueError, match=r"entry 0.*with_finite_predicate_box"):
        leakyrelu_reach.leakyrelu_star_approx(nn.LeakyReLU(0.1), [star], NodeInputs(), RuleOptions())


class TestLeakyReLUBox:
    """Tests for LeakyReLU with Box."""

    def test_crossing_zero(self):
        """Box crossing zero: lb scaled, ub kept."""
        lb = np.array([[-1.0], [-2.0], [1.0]])
        ub = np.array([[1.0], [0.5], [2.0]])
        box = Box(lb, ub)
        gamma = 0.2

        result = leakyrelu_reach.leakyrelu_box_exact(nn.LeakyReLU(gamma), [box], NodeInputs(), RuleOptions())

        assert len(result) == 1
        np.testing.assert_allclose(result[0].lb, np.array([[-0.2], [-0.4], [1.0]]), atol=1e-6)
        np.testing.assert_allclose(result[0].ub, np.array([[1.0], [0.5], [2.0]]), atol=1e-6)

    def test_dispatch_box(self):
        """Box routed through dispatcher."""
        box = Box(np.array([[-1.0]]), np.array([[1.0]]))
        layer = nn.LeakyReLU(negative_slope=0.1)
        result = reach_layer(layer, [box], method='approx')
        assert len(result) == 1
