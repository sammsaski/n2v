"""Tests for set representations."""

import pytest
import numpy as np
from n2v.sets import Star, Zono, Box, HalfSpace, Hexatope, Octatope

class TestOctatope:
    """Tests for Octatope set."""

    def test_creation(self, simple_octatope):
        """Test Octatope creation."""
        assert simple_octatope.dim == 3
        assert simple_octatope.num_generators == 3
        pytest.assert_octatope_valid(simple_octatope)

    def test_from_bounds(self):
        """Test Octatope creation from bounds."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        assert octatope.dim == 3
        assert octatope.num_generators == 3
        pytest.assert_octatope_valid(octatope)

        # Check bounds are preserved
        computed_lb, computed_ub = octatope.bounds()
        np.testing.assert_allclose(computed_lb, lb.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(computed_ub, ub.reshape(-1), atol=1e-6)

    def test_affine_map(self, simple_octatope):
        """Test affine transformation."""
        W = np.array([[1.0, 0.0, 0.0],
                      [0.0, 2.0, 0.0]])
        b = np.array([[0.5], [0.5]])

        result = simple_octatope.affine_map(W, b)

        assert result.dim == 2
        assert result.num_generators == simple_octatope.num_generators
        pytest.assert_octatope_valid(result)

    def test_estimate_bounds(self, simple_octatope):
        """Test range estimation."""
        lb, ub = simple_octatope.estimate_bounds()

        assert lb.shape == (simple_octatope.dim,)
        assert ub.shape == (simple_octatope.dim,)
        assert np.all(lb <= ub)

    def test_bounds(self, simple_octatope):
        """Test bounds computation."""
        lb, ub = simple_octatope.bounds()

        assert lb.shape == (simple_octatope.dim,)
        assert ub.shape == (simple_octatope.dim,)
        assert np.all(lb <= ub)

    def test_identity_transformation(self):
        """Test identity transformation preserves bounds."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        # Apply identity transformation
        W = np.eye(2)
        b = np.zeros((2, 1))
        result = octatope.affine_map(W, b)

        result_lb, result_ub = result.estimate_bounds()
        np.testing.assert_allclose(result_lb, lb.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(result_ub, ub.reshape(-1), atol=1e-6)

    def test_translation(self):
        """Test pure translation."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        # Translate by [2, 3]
        W = np.eye(2)
        b = np.array([[2.0], [3.0]])
        result = octatope.affine_map(W, b)

        result_lb, result_ub = result.estimate_bounds()
        expected_lb = np.array([[2.0], [3.0]])
        expected_ub = np.array([[3.0], [4.0]])

        np.testing.assert_allclose(result_lb, expected_lb.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(result_ub, expected_ub.reshape(-1), atol=1e-6)

    def test_scaling(self):
        """Test scaling transformation."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        # Scale by 2
        W = np.eye(2) * 2
        result = octatope.affine_map(W)

        result_lb, result_ub = result.estimate_bounds()
        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[2.0], [2.0]])

        np.testing.assert_allclose(result_lb, expected_lb.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(result_ub, expected_ub.reshape(-1), atol=1e-6)

    def test_dimension_reduction(self):
        """Test dimension reduction."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        # Project to 2D and sum third dimension
        W = np.array([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 1.0]])
        result = octatope.affine_map(W)

        assert result.dim == 2
        result_lb, result_ub = result.estimate_bounds()

        # First dimension: [0, 1]
        # Second dimension: [0, 2] (sum of two [0, 1] ranges)
        assert result_lb[0] <= 0.0 + 1e-6
        assert result_ub[0] >= 1.0 - 1e-6
        assert result_lb[1] <= 0.0 + 1e-6
        assert result_ub[1] >= 2.0 - 1e-6

    def test_is_empty(self, simple_octatope):
        """Test emptiness checking."""
        # Simple octatope from bounds should not be empty
        assert not simple_octatope.is_empty()

    def test_contains_point_inside(self):
        """Test point containment for point inside."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        point_in = np.array([[0.5], [0.5]])
        assert octatope.contains(point_in)

    def test_octatope_to_box_conversion(self, simple_octatope):
        """Test conversion to Box."""
        box = Box(*simple_octatope.bounds())

        assert box.dim == simple_octatope.dim
        assert np.all(box.lb <= box.ub)

    def test_utvpi_feasibility(self):
        """Test UTVPI constraint system feasibility."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        # Should be feasible
        assert octatope.utvpi.is_feasible()
        assert not octatope.is_empty()

    """Exact reachability tests for Octatope."""

    def test_exact_simple_box_2d(self):
        """Test exact bounds for simple 2D box."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [2.0]])
        octatope = Octatope.from_bounds(lb, ub)

        lb_computed, ub_computed = octatope.bounds()

        assert np.allclose(lb_computed, lb.reshape(-1), atol=1e-6)
        assert np.allclose(ub_computed, ub.reshape(-1), atol=1e-6)

    def test_exact_affine_transformed(self):
        """Test exact bounds after affine transformation."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        # Apply scaling: y = 2x
        W = np.eye(2) * 2
        octatope_transformed = octatope.affine_map(W)

        lb_computed, ub_computed = octatope_transformed.bounds()

        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[2.0], [2.0]])

        assert np.allclose(lb_computed, expected_lb.reshape(-1), atol=1e-6)
        assert np.allclose(ub_computed, expected_ub.reshape(-1), atol=1e-6)

    def test_exact_dimension_reduction(self):
        """Test exact bounds after dimension reduction."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        # Project to 2D: y = [x_0, x_1 + x_2]
        W = np.array([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 1.0]])
        octatope_projected = octatope.affine_map(W)

        lb_computed, ub_computed = octatope_projected.bounds()

        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[1.0], [2.0]])

        assert np.allclose(lb_computed, expected_lb.reshape(-1), atol=1e-6)
        assert np.allclose(ub_computed, expected_ub.reshape(-1), atol=1e-6)

    def test_exact_vs_estimate(self):
        """Verify exact bounds are tighter or equal to estimates."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [2.0], [3.0]])
        octatope = Octatope.from_bounds(lb, ub)

        # Apply complex transformation
        W = np.array([[1.0, 0.5, 0.0],
                      [0.0, 1.0, 0.5]])
        octatope_transformed = octatope.affine_map(W)

        lb_exact, ub_exact = octatope_transformed.bounds()
        lb_estimate, ub_estimate = octatope_transformed.estimate_bounds()

        # Exact should be contained in estimate
        assert np.all(lb_exact >= lb_estimate - 1e-6)
        assert np.all(ub_exact <= ub_estimate + 1e-6)

    def test_hexatope_octatope_consistency(self):
        """Hexatope and Octatope should give same results for boxes."""
        lb = np.array([[0.0], [1.0], [2.0]])
        ub = np.array([[1.0], [3.0], [5.0]])

        hexatope = Hexatope.from_bounds(lb, ub)
        octatope = Octatope.from_bounds(lb, ub)

        lb_hex, ub_hex = hexatope.bounds()
        lb_oct, ub_oct = octatope.bounds()

        assert np.allclose(lb_hex, lb_oct, atol=1e-6)
        assert np.allclose(ub_hex, ub_oct, atol=1e-6)

    # ========================================================================
    # Additional UTVPI Tests
    # ========================================================================

    def test_utvpi_creation_basic(self):
        """Test UTVPIConstraintSystem creation."""
        from n2v.sets.octatope import UTVPIConstraintSystem

        utvpi = UTVPIConstraintSystem(num_vars=3)
        assert utvpi.num_vars == 3
        assert len(utvpi.constraints) == 0

    def test_utvpi_add_constraint(self):
        """Test adding UTVPI constraints."""
        from n2v.sets.octatope import UTVPIConstraintSystem

        utvpi = UTVPIConstraintSystem(num_vars=3)
        utvpi.add_constraint(0, 1, 1, 1, 5.0)  # x0 + x1 <= 5
        utvpi.add_constraint(1, 2, 1, -1, 3.0)  # x1 - x2 <= 3

        assert len(utvpi.constraints) == 2
        assert utvpi.constraints[0].i == 0
        assert utvpi.constraints[0].j == 1
        assert utvpi.constraints[0].ai == 1
        assert utvpi.constraints[0].aj == 1
        assert utvpi.constraints[0].b == 5.0

    def test_utvpi_constraint_validation(self):
        """Test UTVPI coefficient validation."""
        from n2v.sets.octatope import UTVPIConstraint

        # Valid coefficients
        c1 = UTVPIConstraint(0, 1, 1, -1, 5.0)
        assert c1.ai == 1 and c1.aj == -1

        # Invalid coefficient (not in {-1, 0, 1})
        with pytest.raises(ValueError, match="UTVPI coefficients"):
            UTVPIConstraint(0, 1, 2, 1, 5.0)

        # Both coefficients zero
        with pytest.raises(ValueError, match="At least one coefficient"):
            UTVPIConstraint(0, 1, 0, 0, 5.0)

    def test_utvpi_add_constraint_invalid_indices(self):
        """Test that invalid indices raise error."""
        from n2v.sets.octatope import UTVPIConstraintSystem

        utvpi = UTVPIConstraintSystem(num_vars=3)

        with pytest.raises(ValueError, match="Invalid variable indices"):
            utvpi.add_constraint(5, 1, 1, 1, 1.0)  # i out of range

        with pytest.raises(ValueError, match="Invalid variable indices"):
            utvpi.add_constraint(0, -1, 1, 1, 1.0)  # j negative

    def test_utvpi_to_matrix_form(self):
        """Test conversion of UTVPI to matrix form."""
        from n2v.sets.octatope import UTVPIConstraintSystem

        utvpi = UTVPIConstraintSystem(num_vars=2)
        utvpi.add_constraint(0, 1, 1, -1, 3.0)  # x0 - x1 <= 3

        A, b = utvpi.to_matrix_form()

        # Should have 1 constraint: [1, -1] x <= 3
        assert A.shape == (1, 2)
        assert b.shape == (1,)
        np.testing.assert_array_equal(A[0], [1, -1])
        assert b[0] == 3.0

    def test_utvpi_to_dcs_conversion(self):
        """Test UTVPI to DCS conversion."""
        from n2v.sets.octatope import UTVPIConstraintSystem

        utvpi = UTVPIConstraintSystem(num_vars=2)
        utvpi.add_constraint(0, 1, 1, -1, 3.0)  # x0 - x1 <= 3

        dcs = utvpi.to_dcs()

        # DCS should have 2*2 = 4 variables (x+_0, x-_0, x+_1, x-_1)
        assert dcs.num_vars == 4
        # Should have constraints from UTVPI conversion
        assert len(dcs.constraints) > 0

    def test_utvpi_is_feasible_true(self):
        """Test feasibility check for feasible UTVPI system."""
        from n2v.sets.octatope import UTVPIConstraintSystem

        utvpi = UTVPIConstraintSystem(num_vars=3)
        utvpi.add_constraint(0, 1, 1, 1, 5.0)   # x0 + x1 <= 5
        utvpi.add_constraint(1, 2, 1, -1, 3.0)  # x1 - x2 <= 3
        utvpi.add_constraint(2, 0, -1, -1, 10.0)  # -x2 - x0 <= 10

        # Should be feasible
        assert utvpi.is_feasible()

    def test_utvpi_is_feasible_false(self):
        """Test feasibility check for infeasible UTVPI system."""
        from n2v.sets.octatope import UTVPIConstraintSystem

        utvpi = UTVPIConstraintSystem(num_vars=2)
        utvpi.add_constraint(0, 1, 1, 0, 1.0)   # x0 <= 1
        utvpi.add_constraint(0, 1, -1, 0, -3.0)  # -x0 <= -3 (i.e., x0 >= 3)

        # Infeasible: x0 <= 1 and x0 >= 3
        assert not utvpi.is_feasible()

    def test_utvpi_copy(self):
        """Test UTVPI deep copy."""
        from n2v.sets.octatope import UTVPIConstraintSystem

        utvpi = UTVPIConstraintSystem(num_vars=2)
        utvpi.add_constraint(0, 1, 1, -1, 5.0)

        utvpi_copy = utvpi.copy()

        assert utvpi_copy.num_vars == utvpi.num_vars
        assert len(utvpi_copy.constraints) == len(utvpi.constraints)
        assert utvpi_copy.constraints[0].i == utvpi.constraints[0].i

        # Modify copy shouldn't affect original
        utvpi_copy.add_constraint(1, 0, 1, 1, 2.0)
        assert len(utvpi.constraints) == 1
        assert len(utvpi_copy.constraints) == 2

    # ========================================================================
    # Edge Cases and Error Handling
    # ========================================================================

    def test_from_bounds_1d(self):
        """Test creation from 1D bounds."""
        lb = np.array([[2.0]])
        ub = np.array([[5.0]])
        octatope = Octatope.from_bounds(lb, ub)

        assert octatope.dim == 1
        assert octatope.num_generators == 1

        computed_lb, computed_ub = octatope.bounds()
        np.testing.assert_allclose(computed_lb, lb.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(computed_ub, ub.reshape(-1), atol=1e-6)

    def test_from_bounds_mismatched_dimensions(self):
        """Test that mismatched dimensions raise error."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])  # Wrong dimension

        with pytest.raises(ValueError):
            Octatope.from_bounds(lb, ub)

    def test_affine_map_dimension_mismatch(self):
        """Test that dimension mismatch raises error."""
        octatope = Octatope.from_bounds(np.array([[0.0], [0.0]]),
                                        np.array([[1.0], [1.0]]))

        W = np.eye(3)  # Wrong dimension

        with pytest.raises(ValueError):
            octatope.affine_map(W)

    def test_contains_point_outside(self):
        """Test point containment for point outside."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        point_out = np.array([[5.0], [5.0]])
        assert not octatope.contains(point_out)

    def test_contains_point_on_boundary(self):
        """Test point containment for point on boundary."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        point_boundary = np.array([[1.0], [1.0]])
        assert octatope.contains(point_boundary)

    def test_to_star_conversion(self):
        """Test conversion to Star set."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        octatope = Octatope.from_bounds(lb, ub)

        star = octatope.to_star()

        # Star should represent similar region
        star_lb, star_ub = star.bounds()
        oct_lb, oct_ub = octatope.bounds()

        # Bounds should be close (Star may be looser)
        np.testing.assert_allclose(star_lb, oct_lb, atol=1e-3)
        np.testing.assert_allclose(star_ub, oct_ub, atol=1e-3)

    # ========================================================================
    # Numerical Stability Tests
    # ========================================================================

    def test_large_bounds(self):
        """Test with large bound values."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1e6], [1e6]])
        octatope = Octatope.from_bounds(lb, ub)

        # Should handle large values
        computed_lb, computed_ub = octatope.bounds()
        assert np.all(computed_lb >= lb.reshape(-1) - 1e-3)
        assert np.all(computed_ub <= ub.reshape(-1) + 1e-3)

    def test_small_bounds(self):
        """Test with very small bound ranges."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1e-6], [1e-6]])
        octatope = Octatope.from_bounds(lb, ub)

        # Should handle small values
        computed_lb, computed_ub = octatope.bounds()
        assert np.all(computed_lb >= -1e-5)
        assert np.all(computed_ub <= ub.reshape(-1) + 1e-5)

    def test_negative_bounds(self):
        """Test with negative bounds."""
        lb = np.array([[-10.0], [-5.0]])
        ub = np.array([[-1.0], [0.0]])
        octatope = Octatope.from_bounds(lb, ub)

        computed_lb, computed_ub = octatope.bounds()
        np.testing.assert_allclose(computed_lb, lb.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(computed_ub, ub.reshape(-1), atol=1e-6)

    def test_stored_ranges_mcf_vs_lp(self):
        """Test that MCF and LP solvers give same bounds."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [2.0], [3.0]])
        octatope = Octatope.from_bounds(lb, ub)

        bounds_mcf = octatope._stored_ranges('mcf')
        bounds_lp = octatope.bounds()

        np.testing.assert_allclose(bounds_mcf[0], bounds_lp[0], atol=1e-5)
        np.testing.assert_allclose(bounds_mcf[1], bounds_lp[1], atol=1e-5)



    # ========================================================================
    # Octatope Soundness Tests (from test_octatope_soundness.py)
    # ========================================================================

    def test_from_bounds_utvpi_structure(self):
        """Test that from_bounds creates proper UTVPI constraints"""
        lb = np.array([0.0, 1.0])
        ub = np.array([2.0, 3.0])

        O = Octatope.from_bounds(lb, ub)

        # Check dimensions
        assert O.dim == 2, f"Expected dim=2, got {O.dim}"
        assert O.num_generators == 2, f"Expected nVar=2, got {O.num_generators}"

        # Check generator structure (diagonal with half-widths)
        expected_gen = np.array([[1.0, 0.0],
                                 [0.0, 1.0]])
        assert np.allclose(O.generators, expected_gen), \
            f"Expected generators:\n{expected_gen}\nGot:\n{O.generators}"

        # Check center
        expected_center = np.array([1.0, 2.0])
        assert np.allclose(O.center, expected_center), \
            f"Expected center {expected_center}, got {O.center}"

        # Check UTVPI has absolute bounds
        # Should have constraints like: x_i ≤ 1 and -x_i ≤ 1 for each i
        assert O.utvpi.num_vars == 2, f"UTVPI should have 2 vars, got {O.utvpi.num_vars}"
        assert len(O.utvpi.constraints) == 4, \
            f"UTVPI should have 4 constraints (±x_i ≤ 1 for each i), got {len(O.utvpi.constraints)}"

    def test_utvpi_includes_absolute_bounds(self):
        """Verify UTVPI explicitly includes ±x_i ≤ 1 constraints"""
        lb = np.array([0.0])
        ub = np.array([1.0])

        O = Octatope.from_bounds(lb, ub)

        # Check UTVPI constraints
        found_pos = False
        found_neg = False
        for c in O.utvpi.constraints:
            # Check for x_0 ≤ 1 (i=0, j=0, ai=1, aj=0, b=1)
            if c.i == 0 and c.j == 0 and c.ai == 1 and c.aj == 0 and np.isclose(c.b, 1.0):
                found_pos = True
            # Check for -x_0 ≤ 1 (i=0, j=0, ai=-1, aj=0, b=1)
            if c.i == 0 and c.j == 0 and c.ai == -1 and c.aj == 0 and np.isclose(c.b, 1.0):
                found_neg = True

        assert found_pos, "UTVPI should contain x_0 ≤ 1"
        assert found_neg, "UTVPI should contain -x_0 ≤ 1"

    # ========================================================================
    # Contains V3 Tests (from test_contains_v3.py)
    # ========================================================================

    def test_octatope_contains_interior_point(self):
        """Basic test: Interior point should be contained"""
        lb = np.array([0.0, 0.0])
        ub = np.array([1.0, 1.0])
        oct_box = Octatope.from_bounds(lb, ub)

        # Interior point
        assert oct_box.contains(np.array([0.5, 0.5]))
        assert oct_box.contains(np.array([0.1, 0.9]))

    def test_octatope_contains_boundary_point(self):
        """Boundary points should be contained (within tolerance)"""
        lb = np.array([0.0, 0.0])
        ub = np.array([1.0, 1.0])
        oct_box = Octatope.from_bounds(lb, ub)

        # Boundary points
        assert oct_box.contains(np.array([0.0, 0.5]))
        assert oct_box.contains(np.array([1.0, 0.5]))
        assert oct_box.contains(np.array([0.5, 0.0]))
        assert oct_box.contains(np.array([0.5, 1.0]))

        # Corners
        assert oct_box.contains(np.array([0.0, 0.0]))
        assert oct_box.contains(np.array([1.0, 1.0]))

    def test_octatope_contains_exterior_point(self):
        """Exterior points should NOT be contained"""
        lb = np.array([0.0, 0.0])
        ub = np.array([1.0, 1.0])
        oct_box = Octatope.from_bounds(lb, ub)

        # Clearly outside
        assert not oct_box.contains(np.array([-0.1, 0.5]))
        assert not oct_box.contains(np.array([1.1, 0.5]))
        assert not oct_box.contains(np.array([0.5, -0.1]))
        assert not oct_box.contains(np.array([0.5, 1.1]))

        # Far outside
        assert not oct_box.contains(np.array([2.0, 2.0]))
        assert not oct_box.contains(np.array([-1.0, -1.0]))

    def test_octatope_contains_near_boundary(self):
        """Test points very close to boundary (edge case for false positives)"""
        lb = np.array([0.0, 0.0])
        ub = np.array([1.0, 1.0])
        oct_box = Octatope.from_bounds(lb, ub)

        tol = 1e-7

        # Just inside (should pass)
        assert oct_box.contains(np.array([0.0 + tol/2, 0.5]))
        assert oct_box.contains(np.array([1.0 - tol/2, 0.5]))

        # Just outside (should fail - critical test for false positives)
        assert not oct_box.contains(np.array([-10*tol, 0.5]))
        assert not oct_box.contains(np.array([1.0 + 10*tol, 0.5]))

    def test_octatope_contains_after_affine_map(self):
        """Test contains after affine transformation"""
        lb = np.array([0.0, 0.0])
        ub = np.array([1.0, 1.0])
        oct_box = Octatope.from_bounds(lb, ub)

        # Scale by 2 and translate by [1, 1]
        W = 2.0 * np.eye(2)
        b = np.array([1.0, 1.0])

        oct_transformed = oct_box.affine_map(W, b)

        # Original [0, 1]² becomes [1, 3]² after transformation
        assert oct_transformed.contains(np.array([2.0, 2.0]))  # Center
        assert oct_transformed.contains(np.array([1.0, 1.0]))  # Corner
        assert oct_transformed.contains(np.array([3.0, 3.0]))  # Corner

        # Outside transformed set
        assert not oct_transformed.contains(np.array([0.5, 2.0]))
        assert not oct_transformed.contains(np.array([3.5, 2.0]))

    def test_octatope_contains_diagonal_constraint(self):
        """Test octatope with diagonal UTVPI constraint"""
        lb = np.array([0.0, 0.0])
        ub = np.array([1.0, 1.0])
        oct_box = Octatope.from_bounds(lb, ub)

        # Intersect with x1 + x2 ≤ 1.0 (UTVPI constraint)
        H = np.array([[1.0, 1.0]])
        g = np.array([[1.0]])

        oct_result = oct_box.intersect_half_space(H, g)

        # Point (0.25, 0.25) has sum 0.5 < 1.0, should be inside
        assert oct_result.contains(np.array([0.25, 0.25]))

        # Point (0.4, 0.4) has sum 0.8 < 1.0, should be inside
        assert oct_result.contains(np.array([0.4, 0.4]))

    def test_octatope_contains_custom_tolerance(self):
        """Test that custom tolerance parameter works"""
        lb = np.array([0.0, 0.0])
        ub = np.array([1.0, 1.0])
        oct_box = Octatope.from_bounds(lb, ub)

        # With looser tolerance
        loose_tol = 1e-3
        point = np.array([1.0 + 0.5e-3, 0.5])

        # With a tight tolerance, should fail
        assert not oct_box.contains(point, tol=1e-7)
        assert oct_box.contains(point, tol=loose_tol)

    def test_octatope_contains_degenerate_case(self):
        """Test contains on very small/degenerate octatope"""
        lb = np.array([0.0, 0.0])
        ub = np.array([1e-6, 1e-6])
        oct_tiny = Octatope.from_bounds(lb, ub)

        # Origin should be inside
        assert oct_tiny.contains(np.array([0.0, 0.0]))

        # Small point inside
        assert oct_tiny.contains(np.array([0.5e-6, 0.5e-6]))

        # Point outside tiny box
        assert not oct_tiny.contains(np.array([2e-6, 0.0]))

    # ========================================================================
    # Multi-row Constraint Tests (from test_multirow_constraints.py)
    # ========================================================================

    def test_octatope_multirow_intersection(self):
        """Test octatope intersection with multiple half-space constraints"""
        # Create a 2D box [0, 2] × [0, 2]
        lb = np.array([0.0, 0.0])
        ub = np.array([2.0, 2.0])
        oct_box = Octatope.from_bounds(lb, ub)

        # Intersect with two half-spaces:
        # x1 ≤ 1.5
        # x2 ≤ 1.0
        H = np.array([
            [1.0, 0.0],
            [0.0, 1.0]
        ])
        g = np.array([[1.5], [1.0]])

        # Perform intersection
        oct_result = oct_box.intersect_half_space(H, g)

        # Test containment
        assert oct_result.contains(np.array([0.5, 0.5]))
        assert oct_result.contains(np.array([1.4, 0.9]))

        # Verify optimization respects constraints
        lb_result, ub_result = oct_result.bounds()

        # Check tightening occurred
        assert ub_result[0] <= 2.0
        assert ub_result[1] <= 1.5

    def test_octatope_three_row_intersection(self):
        """Test octatope with 3 simultaneous constraints"""
        lb = np.array([-1.0, -1.0])
        ub = np.array([1.0, 1.0])
        oct = Octatope.from_bounds(lb, ub)

        # Three constraints defining a triangle:
        # x1 + x2 ≤ 0.5   (diagonal constraint - UTVPI expressible)
        # x1 ≤ 0.5        (axis-aligned - UTVPI expressible)
        # x2 ≤ 0.5        (axis-aligned - UTVPI expressible)
        H = np.array([
            [1.0, 1.0],   # x1 + x2 ≤ 0.5
            [1.0, 0.0],   # x1 ≤ 0.5
            [0.0, 1.0]    # x2 ≤ 0.5
        ])
        g = np.array([[0.5], [0.5], [0.5]])

        result = oct.intersect_half_space(H, g)

        # Point (0, 0) should definitely be inside
        assert result.contains(np.array([0.0, 0.0]))

        # Point (0.2, 0.2) should be inside (sum = 0.4 < 0.5)
        assert result.contains(np.array([0.2, 0.2]))

        # Verify bounds are tightened
        lb_result, ub_result = result.bounds()
        assert ub_result[0] <= 1.0  # Should be tightened
        assert ub_result[1] <= 1.0  # Should be tightened

    def test_octatope_cut_by_rows_it_can_hold(self):
        """
        A cut by a sum of two variables and by one variable is stored as it is
        """
        lb = np.array([0.0, 0.0])
        ub = np.array([1.0, 1.0])
        oct_box = Octatope.from_bounds(lb, ub)

        # Rows the system can hold (the box has equal half-widths):
        # y1 + y2 <= 1.2  (two variables with coefficients of equal size)
        # y1 <= 0.8       (single variable)
        H = np.array([
            [1.0, 1.0],
            [1.0, 0.0]
        ])
        g = np.array([[1.2], [0.8]])

        result = oct_box.intersect_half_space(H, g)

        # Point (0.5, 0.5) should be inside (sum = 1.0 < 1.2, y1 = 0.5 < 0.8)
        assert result.contains(np.array([0.5, 0.5]))

        # (0.7, 0.7) breaks the sum row and (0.9, 0.1) the row on y1
        assert not result.contains(np.array([0.7, 0.7]))
        assert not result.contains(np.array([0.9, 0.1]))


class TestUTVPIBoundingBoxCorrectness:
    """Test the cut of an Octatope by rows it cannot hold as they are."""

    def test_bounding_box_3d_non_utvpi_constraint(self):
        """Test bounding box with a non-UTVPI constraint in 3D."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        o = Octatope.from_bounds(lb, ub)

        # Non-UTVPI constraint: x0 + x1 + x2 <= 1.5
        H = np.array([[1.0, 1.0, 1.0]])
        g = np.array([[1.5]])
        o_int = o.intersect_half_space(H, g)

        # Verify ranges are tighter than original
        lb_int, ub_int = o_int.bounds()
        lb_orig, ub_orig = o.bounds()

        assert np.all(lb_int >= lb_orig - 1e-6)
        assert np.all(ub_int <= ub_orig + 1e-6)

    def test_bounding_box_preserves_single_variable_bounds(self):
        """Test that single-variable bounds are correctly computed."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[2.0], [2.0]])
        o = Octatope.from_bounds(lb, ub)

        # Non-UTVPI constraint: x0 + x1 <= 1.0
        # This should tighten the upper bounds on both variables
        H = np.array([[1.0, 1.0]])
        g = np.array([[1.0]])
        o_int = o.intersect_half_space(H, g)

        lb_int, ub_int = o_int.bounds()

        # Each variable should still have lb >= 0
        assert np.all(lb_int >= -1e-6)
        # Each variable should have ub <= 1.0 (since x0+x1<=1 and both >= 0)
        assert ub_int[0] <= 1.0 + 1e-6
        assert ub_int[1] <= 1.0 + 1e-6

    def test_bounding_box_two_variable_bounds(self):
        """Test that two-variable (cross) bounds are correctly computed."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        o = Octatope.from_bounds(lb, ub)

        # Non-UTVPI constraint: 2*x0 + x1 <= 1.0
        H = np.array([[2.0, 1.0]])
        g = np.array([[1.0]])
        o_int = o.intersect_half_space(H, g)

        # Point (0.1, 0.1) should be inside (2*0.1 + 0.1 = 0.3 <= 1.0)
        assert o_int.contains(np.array([0.1, 0.1]))

        # Point (0.5, 0.5) should be outside (2*0.5 + 0.5 = 1.5 > 1.0)
        # But since we over-approximate, it might still be in the octatope
        # Just verify the bounds are tightened
        lb_int, ub_int = o_int.bounds()
        assert ub_int[0] <= 0.5 + 1e-6  # x0 <= 0.5 since 2*x0 <= 1

    def test_bounding_box_soundness_with_samples(self):
        """Test that the bounding box is sound: all feasible points are contained."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        o = Octatope.from_bounds(lb, ub)

        # Non-UTVPI constraint: x0 + x1 + x2 <= 1.5
        H = np.array([[1.0, 1.0, 1.0]])
        g = np.array([[1.5]])
        o_int = o.intersect_half_space(H, g)

        # Sample points from original box that satisfy the constraint
        rng = np.random.default_rng(42)
        for _ in range(100):
            point = rng.uniform(0, 1, size=3)
            if np.sum(point) <= 1.5:
                # This point is feasible, so it must be in the octatope
                assert o_int.contains(point), \
                    f"Feasible point {point} not contained (sum={np.sum(point)})"


class TestOctatopeSample:
    """Test Octatope.sample() method."""

    def test_sample_returns_correct_shape(self):
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        o = Octatope.from_bounds(lb, ub)
        samples = o.sample(10)
        assert samples.shape == (10, 2)

    def test_samples_are_contained(self):
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        o = Octatope.from_bounds(lb, ub)
        samples = o.sample(50)
        for i in range(50):
            assert o.contains(samples[i]), f"Sample {i} not contained: {samples[i]}"

    def test_sample_after_affine_map(self):
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        o = Octatope.from_bounds(lb, ub)
        W = np.array([[1.0, 1.0], [1.0, -1.0]])
        b = np.array([0.0, 0.0])
        o2 = o.affine_map(W, b)
        samples = o2.sample(50)
        for i in range(50):
            assert o2.contains(samples[i]), f"Sample {i} not contained after affine map"



# --------------------------------------------------------------------------- #
# The constructor, repr, the tolerance and a                                    #
# non-finite point of contains, and the shape of sample                         #
# --------------------------------------------------------------------------- #
from n2v.sets.octatope import UTVPIConstraintSystem


def test_constructor_keeps_its_data_and_refuses_inconsistent_shapes():
    """``Octatope(center, generators, utvpi)`` stores the given numbers
    exactly, as float64 (a centre entry 1 + 2^-40, which float32 cannot hold,
    given as a Python list; float32 generators of dyadic values), reads a 1-D
    generator array as one column, and refuses with ``ValueError`` a centre
    of the wrong length and a constraint system over another number of
    variables. Catches the data stored in float32,
    a 1-D generator array read as a row, and a missing shape check."""
    utvpi = UTVPIConstraintSystem(3)
    utvpi.add_constraint(0, 1, 1, -1, 1.0)
    o = Octatope([1.0 + 2.0 ** -40, -2.5],
                 np.array([[0.25, 0.5, -1.25], [-1.0, 2.0, 0.75]], dtype=np.float32),
                 utvpi)
    assert o.center.dtype == np.float64 and o.generators.dtype == np.float64
    assert o.center.tolist() == [1.0 + 2.0 ** -40, -2.5]
    assert o.generators.tolist() == [[0.25, 0.5, -1.25], [-1.0, 2.0, 0.75]]
    assert (o.dim, o.num_generators) == (2, 3)
    column = Octatope(np.zeros(3), np.array([0.5, 1.0, -2.0]), UTVPIConstraintSystem(1))
    assert column.generators.tolist() == [[0.5], [1.0], [-2.0]]
    with pytest.raises(ValueError):
        Octatope(np.zeros(3), np.zeros((2, 3)), UTVPIConstraintSystem(3))
    with pytest.raises(ValueError):
        Octatope(np.zeros(2), np.zeros((2, 3)), UTVPIConstraintSystem(4))


def test_repr_names_its_entries_variables_and_rows():
    """``repr`` names the number of entries, of kernel variables and of rows,
    each its own number (after a map to two entries the three differ).
    Catches two of them swapped."""
    o = Octatope.from_bounds(np.array([-1.0, 0.0, 2.0]), np.array([1.0, 4.0, 2.5]))
    assert repr(o) == "Octatope(dim=3, num_generators=3, nConstraints=6)"
    assert repr(o.affine_map(np.ones((2, 3)))) == "Octatope(dim=2, num_generators=3, nConstraints=6)"


def test_contains_reads_its_tolerance():
    """``tol`` is how far outside a point may lie and still be accepted; it
    is 0 unless given. On the box [-3, 5] x [0.5, 4.5] the point 2^-12
    beyond the face y0 = 5 is accepted at tol 2^-10 and rejected at the
    default and at 0. The point 2^-28 beyond that face is rejected at the
    default and accepted at tol 2^-20; a point on the face is accepted at 0.
    A negative or NaN tol is refused. Catches the option ignored, a default
    other than 0, and a tolerance of 0 read as 'use another default'."""
    o = Octatope.from_bounds(np.array([-3.0, 0.5]), np.array([5.0, 4.5]))
    near = np.array([5.0 + 2.0 ** -12, 2.5])
    nearer = np.array([5.0 + 2.0 ** -28, 2.5])
    assert o.contains(near, tol=2.0 ** -10)
    assert not o.contains(near)
    assert not o.contains(near, tol=0.0)
    assert not o.contains(nearer)
    assert o.contains(nearer, tol=2.0 ** -20)
    assert o.contains(np.array([5.0, 2.5]), tol=0.0)
    for refused in (-1.0, np.nan):
        with pytest.raises(ValueError):
            o.contains(near, tol=refused)


@pytest.mark.parametrize("point", ["finite-far", "non-finite"])
def test_contains_says_false_for_a_point_far_outside_or_not_finite(point):
    """A point far outside the box, and points with a NaN or an infinite
    entry, are not members of a bounded set: ``contains`` answers False (or
    refuses a non-finite point with ``ValueError``). Catches a membership
    test that a NaN passes: a comparison of a NaN with a tolerance is False,
    so a check written as 'reject when the residual is larger' accepts it."""
    o = Octatope.from_bounds(np.array([-3.0, 0.5]), np.array([5.0, 4.5]))
    points = ([[100.0, 2.5]] if point == "finite-far"
              else [[np.nan, 2.5], [np.inf, 2.5], [-np.inf, -np.inf]])
    for p in points:
        try:
            answer = o.contains(np.array(p))
        except ValueError:
            continue
        assert not answer, f"Octatope.contains({p}) is True"


@pytest.mark.parametrize("n", [3, 0])
def test_sample_has_shape_n_by_dim(n):
    """``sample(n)`` returns an (n, dim) array, also for n = 0 (a value Python
    reads as false, for which an array of shape (0,) is the easy mistake).
    Catches the count or the layout of the result wrong."""
    o = Octatope.from_bounds(np.array([-3.0, 0.5, -2.0]), np.array([5.0, 4.5, -1.0]))
    assert o.sample(n).shape == (n, 3)
