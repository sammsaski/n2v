"""Tests for Sigmoid layer reachability operations."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from n2v.sets import Star, Zono, Box
from n2v.nn.layer_ops import sigmoid_reach
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.rule import NodeInputs, RuleOptions


class TestSigmoidStarApprox:
    """Tests for Sigmoid approx with Star sets."""

    def test_positive_bounds(self):
        """All-positive input: output in (0.5, 1)."""
        lb = np.array([[1.0], [2.0]])
        ub = np.array([[2.0], [3.0]])
        star = Star.from_bounds(lb, ub)

        result = sigmoid_reach.sigmoid_star_approx(None, [star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        pytest.assert_star_valid(result[0])
        out_lb, out_ub = result[0].estimate_bounds()
        # sigmoid(1) ~ 0.731, sigmoid(3) ~ 0.953
        assert np.all(out_lb > 0.5)
        assert np.all(out_ub < 1.0)

    def test_negative_bounds(self):
        """All-negative input: output in (0, 0.5)."""
        lb = np.array([[-3.0], [-2.0]])
        ub = np.array([[-1.0], [-0.5]])
        star = Star.from_bounds(lb, ub)

        result = sigmoid_reach.sigmoid_star_approx(None, [star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        out_lb, out_ub = result[0].estimate_bounds()
        assert np.all(out_lb > 0.0)
        assert np.all(out_ub < 0.5 + 1e-6)

    def test_mixed_bounds(self):
        """Mixed bounds spanning inflection point."""
        lb = np.array([[-2.0]])
        ub = np.array([[2.0]])
        star = Star.from_bounds(lb, ub)

        result = sigmoid_reach.sigmoid_star_approx(None, [star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        out_lb, out_ub = result[0].estimate_bounds()
        # sigmoid(-2) ~ 0.119, sigmoid(2) ~ 0.881
        assert out_lb[0] < 0.12 + 0.05
        assert out_ub[0] > 0.88 - 0.05

    def test_constant_input(self):
        """Constant input (lb == ub): output is sigmoid(value)."""
        val = 1.0
        lb = np.array([[val]])
        ub = np.array([[val]])
        star = Star.from_bounds(lb, ub)

        result = sigmoid_reach.sigmoid_star_approx(None, [star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        out_lb, out_ub = result[0].estimate_bounds()
        expected = 1.0 / (1.0 + np.exp(-val))
        np.testing.assert_allclose(out_lb[0], expected, atol=1e-5)
        np.testing.assert_allclose(out_ub[0], expected, atol=1e-5)

    def test_dispatch(self):
        """Sigmoid routed through dispatcher."""
        star = Star.from_bounds(np.array([[-1.0]]), np.array([[1.0]]))
        layer = nn.Sigmoid()
        result = reach_layer(layer, [star], method='approx')
        assert len(result) == 1

    @pytest.mark.parametrize("given", ["empty list", "Star of dimension 0"])
    def test_unknown_lp_solver_is_refused(self, given):
        """Unit test of an API. A direct call with an LP solver name that is
        no solver raises ValueError before any set is read, also where no LP
        would run: on an empty list and on a Star of dimension 0. Catches a
        rule that hands the name on unchecked."""
        sets = [] if given == "empty list" else [
            Star(np.zeros((0, 2)), np.array([[1.0], [-1.0]]), np.ones((2, 1)),
                 -np.ones((1, 1)), np.ones((1, 1)))]
        with pytest.raises(ValueError, match="no-such-solver"):
            sigmoid_reach.sigmoid_star_approx(
                None, sets, NodeInputs(), RuleOptions(lp_solver="no-such-solver"))

    # What method="exact" does on Sigmoid is stated by
    # tests/contracts/test_reach_coverage.py::test_exact_refuses_a_layer_with_no_exact_rule.
    # The test that stood here asserted the silent downgrade to approx.


class TestSigmoidZono:
    """Tests for Sigmoid with Zonotope."""

    def test_zono_bounds(self):
        """Sigmoid Zono output should be bounded by [sigma(lb), sigma(ub)]."""
        lb = np.array([[-2.0], [0.0]])
        ub = np.array([[1.0], [3.0]])
        zono = Zono.from_bounds(lb, ub)

        result = sigmoid_reach.sigmoid_zono_approx(None, [zono], NodeInputs(), RuleOptions())

        assert len(result) == 1
        pytest.assert_zono_valid(result[0])
        out_lb, out_ub = result[0].bounds()
        from n2v.nn.layer_ops.sigmoid_reach import sigmoid
        expected_lb = sigmoid(lb)
        expected_ub = sigmoid(ub)
        assert np.all(out_lb <= expected_lb.reshape(-1) + 1e-5)
        assert np.all(out_ub >= expected_ub.reshape(-1) - 1e-5)

    def test_dispatch_zono(self):
        """Zono routed through dispatcher."""
        zono = Zono.from_bounds(np.array([[-1.0]]), np.array([[1.0]]))
        layer = nn.Sigmoid()
        result = reach_layer(layer, [zono], method='approx')
        assert len(result) == 1


class TestSigmoidBox:
    """Tests for Sigmoid with Box."""

    def test_box_bounds(self):
        """Sigmoid Box: output = [sigma(lb), sigma(ub)]."""
        lb = np.array([[-2.0], [0.0], [1.0]])
        ub = np.array([[1.0], [3.0], [5.0]])
        box = Box(lb, ub)

        result = sigmoid_reach.sigmoid_box_exact(None, [box], NodeInputs(), RuleOptions())

        from n2v.nn.layer_ops.sigmoid_reach import sigmoid
        np.testing.assert_allclose(result[0].lb, sigmoid(lb), atol=1e-10)
        np.testing.assert_allclose(result[0].ub, sigmoid(ub), atol=1e-10)

    def test_dispatch_box(self):
        """Box routed through dispatcher."""
        box = Box(np.array([[-1.0]]), np.array([[1.0]]))
        layer = nn.Sigmoid()
        result = reach_layer(layer, [box], method='approx')
        assert len(result) == 1
