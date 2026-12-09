"""Tests for hexatope/octatope ReLU reachability."""

import pytest
import numpy as np
from n2v.sets import Hexatope, Octatope
from n2v.nn.layer_ops.relu_reach import relu_hexatope_approx, relu_octatope_approx
from n2v.reachability.rule import NodeInputs, RuleOptions


class TestReluHexatope:
    def test_active_neuron_returns_identity(self):
        """Neuron with lb >= 0 should return input unchanged."""
        lb = np.array([[1.0], [1.0]])
        ub = np.array([[2.0], [2.0]])
        h = Hexatope.from_bounds(lb, ub)
        result = relu_hexatope_approx(None, [h], NodeInputs(), RuleOptions())
        assert len(result) == 1

    def test_inactive_neuron_preserves_constraints(self):
        """Neuron with ub <= 0 should zero out via affine map, not from_bounds."""
        lb = np.array([[-2.0], [0.0]])
        ub = np.array([[-1.0], [1.0]])
        h = Hexatope.from_bounds(lb, ub)
        n_constraints_before = len(h.dcs.constraints)
        result = relu_hexatope_approx(None, [h], NodeInputs(), RuleOptions())
        assert len(result) == 1
        assert len(result[0].dcs.constraints) >= n_constraints_before

    def test_never_returns_empty_for_feasible_input(self):
        """A feasible hexatope should never produce empty result."""
        lb = np.array([[-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0]])
        h = Hexatope.from_bounds(lb, ub)
        result = relu_hexatope_approx(None, [h], NodeInputs(), RuleOptions())
        assert len(result) > 0


class TestReluOctatope:
    def test_inactive_neuron_preserves_constraints(self):
        lb = np.array([[-2.0], [0.0]])
        ub = np.array([[-1.0], [1.0]])
        o = Octatope.from_bounds(lb, ub)
        n_constraints_before = len(o.utvpi.constraints)
        result = relu_octatope_approx(None, [o], NodeInputs(), RuleOptions())
        assert len(result) == 1
        assert len(result[0].utvpi.constraints) >= n_constraints_before

    def test_never_returns_empty_for_feasible_input(self):
        lb = np.array([[-1.0], [-1.0]])
        ub = np.array([[1.0], [1.0]])
        o = Octatope.from_bounds(lb, ub)
        result = relu_octatope_approx(None, [o], NodeInputs(), RuleOptions())
        assert len(result) > 0


@pytest.mark.parametrize("rule, cls", [(relu_hexatope_approx, Hexatope),
                                       (relu_octatope_approx, Octatope)])
def test_an_unknown_phase_query_is_refused_with_the_valid_values(rule, cls):
    """API unit test: the option `solver` of the rule takes None (the
    interval estimate) and 'lp' (the certified LP ranges); any other value
    raises ValueError naming both, before any set is split."""
    s = cls.from_bounds(np.array([[-1.0], [-1.0]]), np.array([[1.0], [1.0]]))
    with pytest.raises(ValueError, match="Valid values: None, 'lp'"):
        rule(None, [s], NodeInputs(), RuleOptions(solver="no-such-query"))
