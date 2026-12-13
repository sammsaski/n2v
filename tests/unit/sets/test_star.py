"""Tests for set representations."""

import pytest
import numpy as np
from n2v.sets import Star, Zono, Box, HalfSpace, Hexatope, Octatope


def _assert_exact_range(lb, ub, exact_lb, exact_ub, tight=1e-6):
    """``[lb, ub]`` holds the exact range ``[exact_lb, exact_ub]`` with no
    slack: a bound inside the range is unsound by any amount (the data here
    is dyadic or the expected value is the float the true value rounds to,
    so a sound bound is never inside it). The operations and range queries
    these tests exercise are documented as exact, so the bounds must also
    lie within ``tight`` of the range: a sound result that is too wide is a
    defect of an exact operation. Replaces a two-sided ``assert_allclose``
    that forgave a bound up to ``tight`` inside the range."""
    lb = np.asarray(lb, dtype=np.float64).reshape(-1)
    ub = np.asarray(ub, dtype=np.float64).reshape(-1)
    exact_lb = np.asarray(exact_lb, dtype=np.float64).reshape(-1)
    exact_ub = np.asarray(exact_ub, dtype=np.float64).reshape(-1)
    assert np.all(lb <= exact_lb) and np.all(ub >= exact_ub), (
        f"a bound lies inside the exact range: [{lb}, {ub}] vs "
        f"[{exact_lb}, {exact_ub}]")
    assert np.all(lb >= exact_lb - tight) and np.all(ub <= exact_ub + tight), (
        f"the range of an exact operation is wider than the exact one: "
        f"[{lb}, {ub}] vs [{exact_lb}, {exact_ub}]")


class TestStar:
    """Tests for Star set."""

    def test_creation(self, simple_star):
        """Test Star creation with all properties."""
        # Test basic dimensions
        assert simple_star.dim == 3
        assert simple_star.num_generators == 2

        # Test structural validity
        pytest.assert_star_valid(simple_star)

        # Test matrix shapes are correct
        assert simple_star.V.shape == (3, 3)  # (dim, nVar+1)
        assert simple_star.C.shape == (2, 2)  # (nConstraints, nVar)
        assert simple_star.d.shape == (2, 1)  # (nConstraints, 1)

        # Test constraint matrix and vector have matching row counts
        assert simple_star.C.shape[0] == simple_star.d.shape[0]

        # Test predicate bounds are set and have correct shape
        assert simple_star.predicate_lb is not None
        assert simple_star.predicate_ub is not None
        assert simple_star.predicate_lb.shape == (simple_star.num_generators, 1)
        assert simple_star.predicate_ub.shape == (simple_star.num_generators, 1)

        # Test predicate bounds have expected values
        np.testing.assert_array_equal(simple_star.predicate_lb, np.array([[0.0], [0.0]]))
        np.testing.assert_array_equal(simple_star.predicate_ub, np.array([[1.0], [1.0]]))

        # Test data types are float64
        assert simple_star.V.dtype == np.float64
        assert simple_star.C.dtype == np.float64
        assert simple_star.d.dtype == np.float64
        assert simple_star.predicate_lb.dtype == np.float64
        assert simple_star.predicate_ub.dtype == np.float64

    def test_creation_needs_V(self):
        """API unit test: V is a required argument, so `Star()` raises
        TypeError. Catches a constructor that builds a star from nothing."""
        with pytest.raises(TypeError):
            Star()

    def test_creation_no_constraints(self):
        """Test Star creation with no constraints (empty C and d)."""
        V = np.array([[1.0, 0.1, 0.0],
                      [0.0, 0.0, 0.2],
                      [0.0, 0.1, 0.0]])
        C = np.array([]).reshape(0, 2)
        d = np.array([]).reshape(0, 1)
        pred_lb = np.array([[0.0], [0.0]])
        pred_ub = np.array([[1.0], [1.0]])

        star = Star(V, C, d, pred_lb, pred_ub)

        assert star.dim == 3
        assert star.num_generators == 2
        assert star.C.shape == (0, 2)
        assert star.d.shape == (0, 1)
        pytest.assert_star_valid(star)

    def test_creation_with_state_bounds(self):
        """Test Star creation with state bounds."""
        V = np.array([[1.0, 0.1], [0.0, 0.2]])
        C = np.array([[1.0]])
        d = np.array([[1.0]])
        pred_lb = np.array([[0.0]])
        pred_ub = np.array([[1.0]])
        state_lb = np.array([[-1.0], [-2.0]])
        state_ub = np.array([[2.0], [3.0]])

        star = Star(V, C, d, pred_lb, pred_ub, state_lb, state_ub)

        assert star.state_lb is not None
        assert star.state_ub is not None
        assert star.state_lb.shape == (star.dim, 1)
        assert star.state_ub.shape == (star.dim, 1)
        np.testing.assert_array_equal(star.state_lb, state_lb)
        np.testing.assert_array_equal(star.state_ub, state_ub)

    def test_creation_1d_constraint_vector(self):
        """Test that 1D constraint vector d is reshaped to column vector."""
        V = np.array([[1.0, 0.1], [0.0, 0.2]])
        C = np.array([[1.0]])
        d = np.array([1.0])  # 1D array

        star = Star(V, C, d)

        assert star.d.shape == (1, 1)  # Should be reshaped to column vector
        assert star.d[0, 0] == 1.0

    def test_creation_invalid_V_C_mismatch(self):
        """Test that mismatched V and C dimensions raise error."""
        V = np.array([[1.0, 0.1, 0.0], [0.0, 0.0, 0.2]])  # 3 columns
        C = np.array([[1.0]])  # 1 column - mismatch! (should be 2 for V with 3 cols)
        d = np.array([[1.0]])

        with pytest.raises(ValueError, match="Inconsistency between basic matrix"):
            Star(V, C, d)

    def test_creation_invalid_C_d_mismatch(self):
        """Test that mismatched C and d rows raise error."""
        V = np.array([[1.0, 0.1], [0.0, 0.2]])
        C = np.array([[1.0], [0.5]])  # 2 rows
        d = np.array([[1.0]])  # 1 row - mismatch!

        with pytest.raises(ValueError, match="Inconsistency between constraint matrix"):
            Star(V, C, d)

    def test_creation_invalid_d_rows_without_C_entries(self):
        """A right-hand side with no constraint row is an input that cannot
        be read: ``ValueError``, as for a C and d whose rows differ
        (``test_creation_invalid_C_d_mismatch`` is the passing neighbour).
        Today the star is built and every consumer ignores the extra rows."""
        V = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with pytest.raises(ValueError):
            Star(V, None, np.array([[1.0]]))
        with pytest.raises(ValueError):
            Star(np.array([[0.0], [1.0]]), np.zeros((2, 0)), np.array([[1.0]]))

    def test_creation_invalid_d_multiple_columns(self):
        """Test that d with multiple columns raises error."""
        V = np.array([[1.0, 0.1], [0.0, 0.2]])
        C = np.array([[1.0]])
        d = np.array([[1.0, 2.0]])  # 2 columns - invalid!

        with pytest.raises(ValueError, match="should have one column"):
            Star(V, C, d)

    def test_creation_invalid_predicate_lb_size(self):
        """Test that wrong-sized predicate_lb raises error."""
        V = np.array([[1.0, 0.1, 0.0], [0.0, 0.0, 0.2]])
        C = np.array([[1.0, 0.0]])
        d = np.array([[1.0]])
        pred_lb = np.array([[0.0], [0.0], [0.0]])  # 3 elements, should be 2

        with pytest.raises(ValueError, match="predicate_lb has 3 entries"):
            Star(V, C, d, predicate_lb=pred_lb)

    def test_creation_invalid_state_lb_size(self):
        """Test that wrong-sized state_lb raises error."""
        V = np.array([[1.0, 0.1], [0.0, 0.2]])
        C = np.array([[1.0]])
        d = np.array([[1.0]])
        state_lb = np.array([[0.0], [0.0], [0.0]])  # 3 elements, should be 2 (dim)

        with pytest.raises(ValueError, match="State lb size doesn't match dimension"):
            Star(V, C, d, state_lb=state_lb)

    def test_creation_invalid_predicate_ub_size(self):
        """An upper predicate bound with fewer (or more) entries than
        predicate variables is refused with ``ValueError``, like the lower
        one: a star built with it would read bounds that belong to no
        variable."""
        V = np.array([[1.0, 0.1, 0.0], [0.0, 0.0, 0.2]])
        C = np.array([[1.0, 0.0]])
        d = np.array([[1.0]])
        with pytest.raises(ValueError, match="predicate_ub has"):
            Star(V, C, d, predicate_lb=np.zeros(2), predicate_ub=np.ones(1))
        with pytest.raises(ValueError, match="predicate_ub has"):
            Star(V, C, d, predicate_lb=np.zeros(2), predicate_ub=np.ones(3))

    def test_creation_invalid_state_ub_size(self):
        """A state upper bound with fewer or more entries than the dimension
        is refused with ``ValueError``."""
        V = np.array([[1.0, 0.1], [0.0, 0.2]])
        for size in (1, 3):
            with pytest.raises(ValueError, match="State ub size"):
                Star(V, np.array([[1.0]]), np.array([[1.0]]),
                     state_ub=np.zeros(size))

    def test_repr_names_dimension_variables_and_rows(self):
        """``repr`` states the dimension, the number of predicate variables
        and the number of constraint rows, each under its own name (a star
        of 4 entries, 3 variables and 2 rows, so a swap shows)."""
        V = np.zeros((4, 4))
        V[:3, 1:] = np.eye(3)
        star = Star(V, np.ones((2, 3)), np.ones((2, 1)))
        assert repr(star) == "Star(dim=4, num_generators=3, nConstraints=2)"

    def test_from_bounds(self):
        """Test Star creation from bounds."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Test basic dimensions
        assert star.dim == 3
        assert star.num_generators == 3  # One per dimension
        pytest.assert_star_valid(star)

        # Test matrix shapes - Star from box should have nVar == dim
        assert star.V.shape == (3, 4)  # (dim, nVar+1)
        assert star.C.shape[1] == 3  # nVar columns
        assert star.d.shape[0] == star.C.shape[0]  # Matching constraint rows

        # CRITICAL: Check bounds are preserved
        computed_lb, computed_ub = star._stored_ranges()
        _assert_exact_range(computed_lb, computed_ub, lb, ub)

        # Check predicate bounds are set correctly (Box.to_star uses [-1, 1])
        assert star.predicate_lb is not None
        assert star.predicate_ub is not None
        np.testing.assert_allclose(star.predicate_lb, -np.ones((3, 1)), atol=1e-6)
        np.testing.assert_allclose(star.predicate_ub, np.ones((3, 1)), atol=1e-6)

    def test_from_bounds_1d(self):
        """Test Star creation from 1D bounds."""
        lb = np.array([[0.0]])
        ub = np.array([[5.0]])
        star = Star.from_bounds(lb, ub)

        assert star.dim == 1
        assert star.num_generators == 1

        # Verify bounds
        computed_lb, computed_ub = star._stored_ranges()
        _assert_exact_range(computed_lb, computed_ub, lb, ub)

    def test_from_bounds_2d(self):
        """Test Star creation from 2D bounds."""
        lb = np.array([[-1.0], [2.0]])
        ub = np.array([[3.0], [5.0]])
        star = Star.from_bounds(lb, ub)

        assert star.dim == 2
        assert star.num_generators == 2

        # Verify bounds
        computed_lb, computed_ub = star._stored_ranges()
        _assert_exact_range(computed_lb, computed_ub, lb, ub)

    def test_from_bounds_negative(self):
        """Test Star creation from bounds with negative values."""
        lb = np.array([[-5.0], [-3.0]])
        ub = np.array([[-1.0], [0.0]])
        star = Star.from_bounds(lb, ub)

        assert star.dim == 2

        # Verify bounds
        computed_lb, computed_ub = star._stored_ranges()
        _assert_exact_range(computed_lb, computed_ub, lb, ub)

    def test_from_bounds_different_ranges(self):
        """Test Star from bounds with different range sizes."""
        lb = np.array([[0.0], [10.0], [-100.0]])
        ub = np.array([[1.0], [20.0], [50.0]])
        star = Star.from_bounds(lb, ub)

        assert star.dim == 3

        # Verify bounds
        computed_lb, computed_ub = star._stored_ranges()
        _assert_exact_range(computed_lb, computed_ub, lb, ub)

    def test_from_bounds_point_containment(self):
        """Test that Star from bounds correctly contains points."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Points inside should be contained
        assert star.contains(np.array([[0.5], [0.5]]))
        assert star.contains(np.array([[0.0], [0.0]]))  # Lower corner
        assert star.contains(np.array([[1.0], [1.0]]))  # Upper corner
        assert star.contains(np.array([[0.25], [0.75]]))

        # Points outside should not be contained
        assert not star.contains(np.array([[1.5], [0.5]]))
        assert not star.contains(np.array([[0.5], [1.5]]))
        assert not star.contains(np.array([[-0.1], [0.5]]))
        assert not star.contains(np.array([[0.5], [-0.1]]))

    def test_affine_map(self, simple_star):
        """Test affine transformation - basic functionality."""
        W = np.array([[1.0, 0.0, 0.0],
                      [0.0, 2.0, 0.0]])
        b = np.array([[0.5], [0.5]])

        result = simple_star.affine_map(W, b)

        # Test dimensions
        assert result.dim == 2
        assert result.num_generators == simple_star.num_generators
        pytest.assert_star_valid(result)

        # Test that constraints are preserved (C and d should be unchanged)
        np.testing.assert_array_equal(result.C, simple_star.C)
        np.testing.assert_array_equal(result.d, simple_star.d)

        # Test that predicate bounds are preserved
        if simple_star.predicate_lb is not None:
            np.testing.assert_array_equal(result.predicate_lb, simple_star.predicate_lb)
        if simple_star.predicate_ub is not None:
            np.testing.assert_array_equal(result.predicate_ub, simple_star.predicate_ub)

    def test_affine_map_identity(self):
        """Test identity transformation preserves Star."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Apply identity transformation
        W = np.eye(2)
        b = np.zeros((2, 1))
        result = star.affine_map(W, b)

        # Bounds should be preserved
        result_lb, result_ub = result._stored_ranges()
        _assert_exact_range(result_lb, result_ub, lb, ub)

    def test_affine_map_translation(self):
        """Test pure translation (W=I, b≠0)."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Translate by [2, 3]
        W = np.eye(2)
        b = np.array([[2.0], [3.0]])
        result = star.affine_map(W, b)

        # Bounds should be shifted
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[2.0], [3.0]])
        expected_ub = np.array([[3.0], [4.0]])

        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_affine_map_scaling(self):
        """Test scaling transformation."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Scale by 2
        W = np.eye(2) * 2
        result = star.affine_map(W)

        # Bounds should be scaled
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[2.0], [2.0]])

        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_affine_map_negative_scaling(self):
        """Test negative scaling (reflection)."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Reflect across origin
        W = np.eye(2) * -1
        result = star.affine_map(W)

        # Bounds should be reflected (and swapped)
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[-1.0], [-1.0]])
        expected_ub = np.array([[0.0], [0.0]])

        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_affine_map_dimension_reduction(self):
        """Test dimension reduction via projection."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Project to 2D: [x0, x1+x2]
        W = np.array([[1.0, 0.0, 0.0],
                      [0.0, 1.0, 1.0]])
        result = star.affine_map(W)

        assert result.dim == 2
        result_lb, result_ub = result._stored_ranges()

        # First dimension: [0, 1]
        # Second dimension: [0, 2] (sum of two [0,1] ranges)
        _assert_exact_range(result_lb, result_ub, [0.0, 0.0], [1.0, 2.0])

    def test_affine_map_no_bias(self):
        """Test affine map without bias (b=None)."""
        lb = np.array([[1.0], [2.0]])
        ub = np.array([[3.0], [4.0]])
        star = Star.from_bounds(lb, ub)

        # Scale without translation
        W = np.eye(2) * 2
        result = star.affine_map(W)  # No b parameter

        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[2.0], [4.0]])
        expected_ub = np.array([[6.0], [8.0]])

        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_affine_map_combined(self):
        """Test combined scaling and translation."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Scale by 2 and translate by [1, -1]
        W = np.eye(2) * 2
        b = np.array([[1.0], [-1.0]])
        result = star.affine_map(W, b)

        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[1.0], [-1.0]])
        expected_ub = np.array([[3.0], [1.0]])

        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_affine_map_invalid_dimension(self):
        """Test that mismatched W dimensions raise error."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # W has wrong number of columns
        W = np.array([[1.0, 0.0, 0.0]])  # 3 columns, but star.dim = 2

        with pytest.raises(ValueError, match="a matrix with 2 columns"):
            star.affine_map(W)

    @pytest.mark.parametrize("W", [
        pytest.param(np.array([[0.5, -1.0]]), id="row-matrix"),
        pytest.param(np.array([0.5, -1.0]), id="one-dimensional")])
    def test_affine_map_by_a_single_row_is_the_exact_image(self, W):
        """``affine_map`` by a weight of one row, given as a (1, 2) matrix or as a one-dimensional array (which every set type reads as that row): the result is the exact image, the interval [0.5 * 1 - 1 * 4, 0.5 * 3 - 1 * 2] = [-3.5, -0.5] of the box [1, 3] x [2, 4], which the range must hold and exceed by no more than the slack of an exact operation."""
        star = Star.from_bounds(np.array([[1.0], [2.0]]), np.array([[3.0], [4.0]]))
        result = star.affine_map(W)
        assert result.dim == 1
        lb, ub = result._stored_ranges()
        _assert_exact_range(lb, ub, [-3.5], [-0.5])

    def test_minkowski_sum(self):
        """Test Minkowski sum of two Stars."""
        # Create two simple box Stars
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        lb2 = np.array([[0.0], [0.0]])
        ub2 = np.array([[0.5], [0.5]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.minkowski_sum(star2)

        # Test dimensions
        assert result.dim == 2
        assert result.num_generators == star1.num_generators + star2.num_generators  # Combined variables
        pytest.assert_star_valid(result)

        # Test bounds: Minkowski sum of [0,1]×[0,1] and [0,0.5]×[0,0.5] is [0,1.5]×[0,1.5]
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[1.5], [1.5]])
        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_minkowski_sum_with_translation(self):
        """Test Minkowski sum with translated Stars."""
        # Star1: [0,1] × [0,1]
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # Star2: [2,3] × [2,3] (translated)
        lb2 = np.array([[2.0], [2.0]])
        ub2 = np.array([[3.0], [3.0]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.minkowski_sum(star2)

        # Minkowski sum should be [2,4] × [2,4]
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[2.0], [2.0]])
        expected_ub = np.array([[4.0], [4.0]])
        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_minkowski_sum_different_sizes(self):
        """Test Minkowski sum of Stars with different sizes."""
        # Star1: [0,2] × [0,2] (larger)
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[2.0], [2.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # Star2: [0,0.1] × [0,0.1] (smaller)
        lb2 = np.array([[0.0], [0.0]])
        ub2 = np.array([[0.1], [0.1]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.minkowski_sum(star2)

        # Minkowski sum should be [0,2.1] × [0,2.1]
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[2.1], [2.1]])
        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_minkowski_sum_negative_ranges(self):
        """Test Minkowski sum with negative ranges."""
        # Star1: [-1,0] × [-1,0]
        lb1 = np.array([[-1.0], [-1.0]])
        ub1 = np.array([[0.0], [0.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # Star2: [0,1] × [0,1]
        lb2 = np.array([[0.0], [0.0]])
        ub2 = np.array([[1.0], [1.0]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.minkowski_sum(star2)

        # Minkowski sum should be [-1,1] × [-1,1]
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[-1.0], [-1.0]])
        expected_ub = np.array([[1.0], [1.0]])
        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_minkowski_sum_1d(self):
        """Test Minkowski sum in 1D."""
        # Star1: [0,1]
        lb1 = np.array([[0.0]])
        ub1 = np.array([[1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # Star2: [2,3]
        lb2 = np.array([[2.0]])
        ub2 = np.array([[3.0]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.minkowski_sum(star2)

        # Minkowski sum should be [2,4]
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[2.0]])
        expected_ub = np.array([[4.0]])
        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_minkowski_sum_3d(self):
        """Test Minkowski sum in 3D."""
        # Star1: [0,1]³
        lb1 = np.array([[0.0], [0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # Star2: [0,0.5]³
        lb2 = np.array([[0.0], [0.0], [0.0]])
        ub2 = np.array([[0.5], [0.5], [0.5]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.minkowski_sum(star2)

        # Minkowski sum should be [0,1.5]³
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[0.0], [0.0], [0.0]])
        expected_ub = np.array([[1.5], [1.5], [1.5]])
        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_minkowski_sum_structure(self):
        """Test that Minkowski sum has correct internal structure."""
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        lb2 = np.array([[0.0], [0.0]])
        ub2 = np.array([[0.5], [0.5]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.minkowski_sum(star2)

        # V matrix should have nVar+1 columns
        assert result.V.shape[0] == 2  # dim
        assert result.V.shape[1] == result.num_generators + 1

        # C and d should be block-diagonal combination
        assert result.C.shape[0] == star1.C.shape[0] + star2.C.shape[0]
        assert result.C.shape[1] == star1.num_generators + star2.num_generators
        assert result.d.shape[0] == star1.d.shape[0] + star2.d.shape[0]

        # Predicate bounds should be combined
        if star1.predicate_lb is not None and star2.predicate_lb is not None:
            assert result.predicate_lb.shape[0] == star1.num_generators + star2.num_generators
            assert result.predicate_ub.shape[0] == star1.num_generators + star2.num_generators

    def test_minkowski_sum_invalid_type(self):
        """Test that Minkowski sum with non-Star raises TypeError."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        with pytest.raises(TypeError, match="Can only compute Minkowski sum with another Star"):
            star.minkowski_sum("not a star")

    def test_minkowski_sum_dimension_mismatch(self):
        """Test that Minkowski sum with mismatched dimensions raises error."""
        # 2D Star
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # 3D Star
        lb2 = np.array([[0.0], [0.0], [0.0]])
        ub2 = np.array([[1.0], [1.0], [1.0]])
        star2 = Star.from_bounds(lb2, ub2)

        with pytest.raises(ValueError, match="Dimension mismatch: 2 vs 3"):
            star1.minkowski_sum(star2)

    @pytest.mark.parametrize("H,g,message", [
        (np.ones((2, 3)), np.array([[0.5]]), "H has 2 rows but g has 1 entries"),
        (np.ones((1, 3)), np.array([[0.5], [0.25]]), "H has 1 rows but g has 2 entries"),
        (np.ones((1, 2)), np.array([[0.5]]), "a matrix with 3 columns"),
    ])
    def test_intersect_half_space_refuses_operands_that_do_not_fit(self, simple_star, H, g, message):
        """A matrix without one column per entry of the star, or a vector without one entry per row of the matrix, is a ValueError. One right-hand side is never spread over several rows."""
        with pytest.raises(ValueError, match=message):
            simple_star.intersect_half_space(H, g)

    def test_intersect_half_space(self, simple_star):
        """Test intersection with half-space - basic functionality."""
        G = np.array([[1.0, 0.0, 0.0]])
        g = np.array([[0.5]])

        result = simple_star.intersect_half_space(G, g)

        # Test dimensions preserved
        assert result.dim == simple_star.dim
        assert result.num_generators == simple_star.num_generators

        # Test constraint added
        assert result.C.shape[0] == simple_star.C.shape[0] + 1
        assert result.d.shape[0] == simple_star.d.shape[0] + 1

        # Test V unchanged (only constraints change)
        np.testing.assert_array_equal(result.V, simple_star.V)

        # Test predicate bounds unchanged
        if simple_star.predicate_lb is not None:
            np.testing.assert_array_equal(result.predicate_lb, simple_star.predicate_lb)
        if simple_star.predicate_ub is not None:
            np.testing.assert_array_equal(result.predicate_ub, simple_star.predicate_ub)

        pytest.assert_star_valid(result)

    def test_intersect_half_space_bounds(self):
        """Test that half-space intersection correctly restricts bounds."""
        # Start with [0,1] × [0,1]
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Intersect with x0 <= 0.5
        H = np.array([[1.0, 0.0]])
        g = np.array([[0.5]])
        result = star.intersect_half_space(H, g)

        # Should get [0, 0.5] × [0, 1]
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[0.5], [1.0]])

        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_intersect_half_space_multiple(self):
        """Test multiple half-space intersections."""
        # Start with [0,1] × [0,1]
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Intersect with x0 <= 0.7
        H1 = np.array([[1.0, 0.0]])
        g1 = np.array([[0.7]])
        star = star.intersect_half_space(H1, g1)

        # Then intersect with x1 <= 0.6
        H2 = np.array([[0.0, 1.0]])
        g2 = np.array([[0.6]])
        result = star.intersect_half_space(H2, g2)

        # Should get [0, 0.7] × [0, 0.6]
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[0.7], [0.6]])

        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_intersect_half_space_diagonal(self):
        """Test intersection with diagonal half-space."""
        # Start with [0,1] × [0,1]
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Intersect with x0 + x1 <= 1 (diagonal constraint)
        H = np.array([[1.0, 1.0]])
        g = np.array([[1.0]])
        result = star.intersect_half_space(H, g)

        # Corner (0,0) should be in
        assert result.contains(np.array([[0.0], [0.0]]))

        # Corner (1,1) should be on boundary or just outside
        # (depends on tolerance, but (0.9, 0.9) should definitely be out)
        assert result.contains(np.array([[0.4], [0.4]]))

        # Point (0.6, 0.6) violates x0+x1<=1
        assert not result.contains(np.array([[0.6], [0.6]]))

    def test_intersect_half_space_lower_bound(self):
        """Test intersection with lower bound constraint (>=)."""
        # Start with [0,1] × [0,1]
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Intersect with -x0 <= -0.3, i.e., x0 >= 0.3
        H = np.array([[-1.0, 0.0]])
        g = np.array([[-0.3]])
        result = star.intersect_half_space(H, g)

        # Should get [0.3, 1] × [0, 1]
        result_lb, result_ub = result._stored_ranges()
        expected_lb = np.array([[0.3], [0.0]])
        expected_ub = np.array([[1.0], [1.0]])

        _assert_exact_range(result_lb, result_ub, expected_lb, expected_ub)

    def test_intersect_half_space_point_containment(self):
        """Test that intersection correctly includes/excludes points."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Intersect with x0 <= 0.5
        H = np.array([[1.0, 0.0]])
        g = np.array([[0.5]])
        result = star.intersect_half_space(H, g)

        # Points with x0 <= 0.5 should be in
        assert result.contains(np.array([[0.0], [0.5]]))
        assert result.contains(np.array([[0.3], [0.5]]))
        assert result.contains(np.array([[0.5], [0.5]]))  # Boundary

        # Points with x0 > 0.5 should be out
        assert not result.contains(np.array([[0.6], [0.5]]))
        assert not result.contains(np.array([[0.9], [0.5]]))
        assert not result.contains(np.array([[1.0], [0.5]]))

    def test_intersect_half_space_no_intersection(self):
        """Test intersection with half-space that excludes entire Star."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Intersect with x0 <= -1 (entire Star has x0 >= 0)
        H = np.array([[1.0, 0.0]])
        g = np.array([[-1.0]])
        result = star.intersect_half_space(H, g)

        # Result should be empty (or at least have no valid points)
        # The Star structure exists but represents empty set
        # We can check this by verifying bounds are inconsistent
        result_lb, result_ub = result._stored_ranges()

        # When empty, typically lb > ub or bounds are at limits
        # Just verify the structure is created (actual emptiness checking
        # would be done by is_empty() method if it exists)
        assert result.dim == 2
        pytest.assert_star_valid(result)
        # The intersection is empty (x0 >= 0 on the star, x0 <= -1 cut):
        # it must be reported so, and a member of the old star is not in it.
        assert result.is_empty() is True
        assert not result.contains(np.array([0.5, 0.5]))

    def test_intersect_half_space_3d(self):
        """Test half-space intersection in 3D."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Intersect with x0 + x1 + x2 <= 1.5
        H = np.array([[1.0, 1.0, 1.0]])
        g = np.array([[1.5]])
        result = star.intersect_half_space(H, g)

        assert result.dim == 3

        # Origin should be in
        assert result.contains(np.array([[0.0], [0.0], [0.0]]))

        # Center should be in (0.5+0.5+0.5 = 1.5)
        assert result.contains(np.array([[0.5], [0.5], [0.5]]))

        # Corner (1,1,1) should be out (1+1+1 = 3 > 1.5)
        assert not result.contains(np.array([[1.0], [1.0], [1.0]]))

    def test_intersect_half_space_structure(self):
        """Test that constraint is correctly added to Star structure."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        original_C_rows = star.C.shape[0]

        # Add constraint
        H = np.array([[1.0, 0.0]])
        g = np.array([[0.5]])
        result = star.intersect_half_space(H, g)

        # V should be unchanged
        np.testing.assert_array_equal(result.V, star.V)

        # C should have one more row
        assert result.C.shape[0] == original_C_rows + 1
        assert result.C.shape[1] == star.C.shape[1]  # Same columns (nVar)

        # d should have one more row
        assert result.d.shape[0] == original_C_rows + 1

        # Old constraints should be preserved (first rows of C and d)
        np.testing.assert_array_equal(result.C[:original_C_rows, :], star.C)
        np.testing.assert_array_equal(result.d[:original_C_rows, :], star.d)

    def test_convex_hull(self):
        """Test convex hull over-approximation of two Stars."""
        # Create two box Stars
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        lb2 = np.array([[2.0], [2.0]])
        ub2 = np.array([[3.0], [3.0]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.convex_hull(star2)

        # Test dimensions
        assert result.dim == 2
        assert result.num_generators == star1.num_generators + star2.num_generators + 1  # Combined + convex parameter
        pytest.assert_star_valid(result)

        # Convex hull should contain both original Stars
        result_lb, result_ub = result._stored_ranges()

        # Should contain the entire range from min of both to max of both
        # (This is an over-approximation)
        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[3.0], [3.0]])

        # Result should at least contain the bounding box of both Stars
        assert np.all(result_lb <= expected_lb.reshape(-1))
        assert np.all(result_ub >= expected_ub.reshape(-1))

    def test_convex_hull_overlapping(self):
        """Test convex hull of overlapping Stars."""
        # Star1: [0,1] × [0,1]
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # Star2: [0.5,1.5] × [0.5,1.5] (overlapping)
        lb2 = np.array([[0.5], [0.5]])
        ub2 = np.array([[1.5], [1.5]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.convex_hull(star2)

        # Should contain both Stars
        result_lb, result_ub = result._stored_ranges()

        # The union would be at least [0, 1.5] × [0, 1.5]
        assert result_lb[0] <= 0.0
        assert result_lb[1] <= 0.0
        assert result_ub[0] >= 1.5
        assert result_ub[1] >= 1.5

    def test_convex_hull_identical(self):
        """Test convex hull of identical Stars."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb, ub)
        star2 = Star.from_bounds(lb, ub)

        result = star1.convex_hull(star2)

        # Convex hull of identical sets should contain the original
        result_lb, result_ub = result._stored_ranges()

        # Should at least cover the original bounds
        assert result_lb[0] <= 0.0
        assert result_lb[1] <= 0.0
        assert result_ub[0] >= 1.0
        assert result_ub[1] >= 1.0

    def test_convex_hull_1d(self):
        """Test convex hull in 1D."""
        # Star1: [0,1]
        lb1 = np.array([[0.0]])
        ub1 = np.array([[1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # Star2: [3,4]
        lb2 = np.array([[3.0]])
        ub2 = np.array([[4.0]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.convex_hull(star2)

        assert result.dim == 1

        # Convex hull of [0,1] and [3,4] should contain [0,4]
        result_lb, result_ub = result._stored_ranges()
        assert result_lb[0] <= 0.0
        assert result_ub[0] >= 4.0

    def test_convex_hull_3d(self):
        """Test convex hull in 3D."""
        # Star1: [0,1]³
        lb1 = np.array([[0.0], [0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # Star2: [2,3]³
        lb2 = np.array([[2.0], [2.0], [2.0]])
        ub2 = np.array([[3.0], [3.0], [3.0]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.convex_hull(star2)

        assert result.dim == 3

        # Should contain the range [0,3]³
        result_lb, result_ub = result._stored_ranges()
        assert np.all(result_lb <= np.array([0.0, 0.0, 0.0]))
        assert np.all(result_ub >= np.array([3.0, 3.0, 3.0]))

    def test_convex_hull_point_containment(self):
        """Test that convex hull contains points from both original Stars."""
        # Star1: [0,1] × [0,1]
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # Star2: [3,4] × [3,4]
        lb2 = np.array([[3.0], [3.0]])
        ub2 = np.array([[4.0], [4.0]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.convex_hull(star2)

        # Points from star1 should be in convex hull
        assert result.contains(np.array([[0.5], [0.5]]))

        # Points from star2 should be in convex hull
        assert result.contains(np.array([[3.5], [3.5]]))

        # Points on the line segment between centers should be in convex hull
        # Center of star1: [0.5, 0.5], Center of star2: [3.5, 3.5]
        # Midpoint: [2.0, 2.0]
        assert result.contains(np.array([[2.0], [2.0]]))

    def test_convex_hull_structure(self):
        """Test that convex hull has correct internal structure."""
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        lb2 = np.array([[2.0], [2.0]])
        ub2 = np.array([[3.0], [3.0]])
        star2 = Star.from_bounds(lb2, ub2)

        result = star1.convex_hull(star2)

        # V matrix should have nVar+1 columns
        assert result.V.shape[0] == 2  # dim
        assert result.V.shape[1] == result.num_generators + 1

        # nVar should be sum of both Stars' nVars plus 1 (for convex parameter)
        expected_nVar = star1.num_generators + star2.num_generators + 1
        assert result.num_generators == expected_nVar

        # C should include constraints from both Stars plus extra constraints
        # At minimum: star1 constraints + star2 constraints + 2 (for convex parameter bounds)
        min_constraints = star1.C.shape[0] + star2.C.shape[0] + 2
        assert result.C.shape[0] >= min_constraints

    def test_convex_hull_invalid_type(self):
        """Test that convex hull with non-Star raises TypeError."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        with pytest.raises(TypeError, match="Can only compute convex hull with another Star"):
            star.convex_hull("not a star")

    def test_convex_hull_dimension_mismatch(self):
        """Test that convex hull with mismatched dimensions raises error."""
        # 2D Star
        lb1 = np.array([[0.0], [0.0]])
        ub1 = np.array([[1.0], [1.0]])
        star1 = Star.from_bounds(lb1, ub1)

        # 3D Star
        lb2 = np.array([[0.0], [0.0], [0.0]])
        ub2 = np.array([[1.0], [1.0], [1.0]])
        star2 = Star.from_bounds(lb2, ub2)

        with pytest.raises(ValueError, match="Dimension mismatch: 2 vs 3"):
            star1.convex_hull(star2)

    def test_stored_ranges(self, simple_star):
        """Test _stored_ranges() - basic functionality."""
        lb, ub = simple_star._stored_ranges()

        assert lb.shape == (simple_star.dim,)
        assert ub.shape == (simple_star.dim,)
        assert np.all(lb <= ub)

    def test_stored_ranges_from_bounds(self):
        """Test that _stored_ranges() preserves bounds for box Stars."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [2.0]])
        star = Star.from_bounds(lb, ub)

        computed_lb, computed_ub = star._stored_ranges()

        # Should recover original bounds exactly
        _assert_exact_range(computed_lb, computed_ub, lb, ub)

    def test_stored_ranges_after_translation(self):
        """Test _stored_ranges() after translation."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Translate by [2, 3]
        W = np.eye(2)
        b = np.array([[2.0], [3.0]])
        star_translated = star.affine_map(W, b)

        computed_lb, computed_ub = star_translated._stored_ranges()

        # Bounds should be shifted
        expected_lb = np.array([[2.0], [3.0]])
        expected_ub = np.array([[3.0], [4.0]])
        _assert_exact_range(computed_lb, computed_ub, expected_lb, expected_ub)

    def test_stored_ranges_after_scaling(self):
        """Test _stored_ranges() after scaling."""
        lb = np.array([[0.0], [1.0]])
        ub = np.array([[1.0], [2.0]])
        star = Star.from_bounds(lb, ub)

        # Scale by 2
        W = np.eye(2) * 2
        star_scaled = star.affine_map(W)

        computed_lb, computed_ub = star_scaled._stored_ranges()

        # Bounds should be scaled
        expected_lb = np.array([[0.0], [2.0]])
        expected_ub = np.array([[2.0], [4.0]])
        _assert_exact_range(computed_lb, computed_ub, expected_lb, expected_ub)

    def test_stored_ranges_after_half_space_intersection(self):
        """Test _stored_ranges() after half-space intersection."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Intersect with x0 <= 0.5
        H = np.array([[1.0, 0.0]])
        g = np.array([[0.5]])
        star_intersected = star.intersect_half_space(H, g)

        computed_lb, computed_ub = star_intersected._stored_ranges()

        # Should get [0, 0.5] × [0, 1]
        expected_lb = np.array([[0.0], [0.0]])
        expected_ub = np.array([[0.5], [1.0]])
        _assert_exact_range(computed_lb, computed_ub, expected_lb, expected_ub)

    def test_stored_ranges_1d(self):
        """Test _stored_ranges() for 1D Star."""
        lb = np.array([[2.0]])
        ub = np.array([[5.0]])
        star = Star.from_bounds(lb, ub)

        computed_lb, computed_ub = star._stored_ranges()

        _assert_exact_range(computed_lb, computed_ub, lb, ub)

    def test_stored_ranges_3d(self):
        """Test _stored_ranges() for 3D Star."""
        lb = np.array([[0.0], [1.0], [2.0]])
        ub = np.array([[1.0], [3.0], [5.0]])
        star = Star.from_bounds(lb, ub)

        computed_lb, computed_ub = star._stored_ranges()

        _assert_exact_range(computed_lb, computed_ub, lb, ub)

    def test_stored_ranges_negative(self):
        """Test _stored_ranges() with negative bounds."""
        lb = np.array([[-5.0], [-3.0]])
        ub = np.array([[-1.0], [0.0]])
        star = Star.from_bounds(lb, ub)

        computed_lb, computed_ub = star._stored_ranges()

        _assert_exact_range(computed_lb, computed_ub, lb, ub)

    def test_stored_range_single_dimension(self):
        """Test _stored_range() for a single dimension."""
        lb = np.array([[0.0], [1.0], [2.0]])
        ub = np.array([[1.0], [3.0], [5.0]])
        star = Star.from_bounds(lb, ub)

        # Test each dimension
        for i in range(3):
            min_val, max_val = star._stored_range(i)
            _assert_exact_range(min_val, max_val, lb[i, 0], ub[i, 0])

    def test_stored_range_invalid_index(self):
        """Test that _stored_range() raises error for invalid index."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Negative index
        with pytest.raises(ValueError, match="Invalid index -1"):
            star._stored_range(-1)

        # Index >= dim
        with pytest.raises(ValueError, match="Invalid index 2"):
            star._stored_range(2)

    def test_stored_ranges_parallel(self):
        """Test that parallel _stored_ranges() gives same results as sequential."""
        lb = np.array([[0.0], [1.0], [2.0]])
        ub = np.array([[1.0], [3.0], [5.0]])
        star = Star.from_bounds(lb, ub)

        # Transform to make it more interesting
        W = np.array([[1.0, 0.5, 0.0],
                      [0.0, 1.0, 0.5],
                      [0.0, 0.0, 1.0]])
        b = np.array([[1.0], [2.0], [3.0]])
        star_transformed = star.affine_map(W, b)

        # Get ranges sequentially
        lb_seq, ub_seq = star_transformed._stored_ranges(parallel=False)

        # Get ranges in parallel
        lb_par, ub_par = star_transformed._stored_ranges(parallel=True, n_workers=2)

        # Results should be identical
        np.testing.assert_allclose(lb_par, lb_seq, atol=1e-6)
        np.testing.assert_allclose(ub_par, ub_seq, atol=1e-6)
        # Independent reference: each row of W @ box + b by interval
        # arithmetic on the dyadic data (W >= 0 here, so the row's range is
        # W @ lb + b to W @ ub + b).
        _assert_exact_range(lb_par, ub_par, W @ lb + b, W @ ub + b)

    def test_stored_ranges_batch_matches_sequential(self):
        """Batch _stored_ranges matches per-dimension _stored_range."""
        lb = np.array([[0.0], [1.0], [2.0]])
        ub = np.array([[1.0], [3.0], [5.0]])
        star = Star.from_bounds(lb, ub)

        W = np.array([[1.0, 0.5, 0.0],
                      [0.0, 1.0, 0.5],
                      [0.0, 0.0, 1.0]])
        b = np.array([[1.0], [2.0], [3.0]])
        star_t = star.affine_map(W, b)

        # Per-dimension sequential via _stored_range
        lb_seq = np.zeros((star_t.dim, 1))
        ub_seq = np.zeros((star_t.dim, 1))
        for i in range(star_t.dim):
            lb_seq[i], ub_seq[i] = star_t._stored_range(i)

        # Batch via _stored_ranges (uses _stored_ranges_batch)
        lb_batch, ub_batch = star_t._stored_ranges(parallel=False)

        np.testing.assert_allclose(lb_batch, lb_seq.reshape(-1), atol=1e-6)
        np.testing.assert_allclose(ub_batch, ub_seq.reshape(-1), atol=1e-6)
        # Independent reference (W >= 0): W @ lb + b to W @ ub + b.
        _assert_exact_range(lb_batch, ub_batch, W @ lb + b, W @ ub + b)
        _assert_exact_range(lb_seq, ub_seq, W @ lb + b, W @ ub + b)

    def test_stored_ranges_consistency_with_bounds(self):
        """Test that _stored_ranges() and bounds() give consistent results."""
        lb = np.array([[0.0], [1.0]])
        ub = np.array([[2.0], [3.0]])
        star = Star.from_bounds(lb, ub)

        ranges_lb, ranges_ub = star._stored_ranges()
        bounds_lb, bounds_ub = star.bounds()

        # Should match
        np.testing.assert_allclose(ranges_lb, bounds_lb, atol=1e-6)
        np.testing.assert_allclose(ranges_ub, bounds_ub, atol=1e-6)
        # Independent reference: the box the star was built from.
        _assert_exact_range(ranges_lb, ranges_ub, lb, ub)
        _assert_exact_range(bounds_lb, bounds_ub, lb, ub)

    def test_stored_estimate(self, simple_star):
        """Test _stored_estimate() - basic functionality."""
        lb, ub = simple_star._stored_estimate()

        # Check returned values
        assert lb.shape == (simple_star.dim,)
        assert ub.shape == (simple_star.dim,)
        assert np.all(lb <= ub)

    def test_stored_estimate_from_bounds(self):
        """Test that _stored_estimate() gives reasonable bounds for box Stars."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [2.0]])
        star = Star.from_bounds(lb, ub)

        est_lb, est_ub = star._stored_estimate()

        # Estimates should contain the true bounds (over-approximation)
        assert np.all(est_lb <= lb.reshape(-1))
        assert np.all(est_ub >= ub.reshape(-1))

    def test_stored_estimate_over_approximation(self):
        """Test that _stored_estimate() over-approximates _stored_ranges()."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Add diagonal constraint to make it non-trivial
        H = np.array([[1.0, 1.0]])
        g = np.array([[1.0]])
        star_constrained = star.intersect_half_space(H, g)

        # Get exact bounds (LP)
        exact_lb, exact_ub = star_constrained._stored_ranges()

        # Get estimated bounds (interval arithmetic)
        est_lb, est_ub = star_constrained._stored_estimate()

        # Estimates should over-approximate (contain) exact bounds
        assert np.all(est_lb <= exact_lb + 1e-6)
        assert np.all(est_ub >= exact_ub - 1e-6)
        # Independent reference: the cut x0 + x1 <= 1 leaves both
        # coordinates the range [0, 1]. The estimate encloses it with no
        # slack; the LP range is that range.
        assert np.all(est_lb <= 0.0) and np.all(est_ub >= 1.0)
        _assert_exact_range(exact_lb, exact_ub, [0.0, 0.0], [1.0, 1.0])

    def test_stored_estimate_after_translation(self):
        """Test _stored_estimate() after translation."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Translate by [2, 3]
        W = np.eye(2)
        b = np.array([[2.0], [3.0]])
        star_translated = star.affine_map(W, b)

        est_lb, est_ub = star_translated._stored_estimate()

        # Estimates should be close to expected shifted bounds
        expected_lb = np.array([[2.0], [3.0]])
        expected_ub = np.array([[3.0], [4.0]])

        # Should over-approximate
        assert np.all(est_lb <= expected_lb.reshape(-1))
        assert np.all(est_ub >= expected_ub.reshape(-1))

    def test_stored_estimate_after_scaling(self):
        """Test _stored_estimate() after scaling."""
        lb = np.array([[0.0], [1.0]])
        ub = np.array([[1.0], [2.0]])
        star = Star.from_bounds(lb, ub)

        # Scale by 2
        W = np.eye(2) * 2
        star_scaled = star.affine_map(W)

        est_lb, est_ub = star_scaled._stored_estimate()

        # Estimates should be close to scaled bounds
        expected_lb = np.array([[0.0], [2.0]])
        expected_ub = np.array([[2.0], [4.0]])

        assert np.all(est_lb <= expected_lb.reshape(-1))
        assert np.all(est_ub >= expected_ub.reshape(-1))

    def test_stored_estimate_1d(self):
        """Test _stored_estimate() for 1D Star."""
        lb = np.array([[2.0]])
        ub = np.array([[5.0]])
        star = Star.from_bounds(lb, ub)

        est_lb, est_ub = star._stored_estimate()

        assert est_lb.shape == (1,)
        assert est_ub.shape == (1,)
        assert est_lb[0] <= 2.0
        assert est_ub[0] >= 5.0

    def test_stored_estimate_3d(self):
        """Test _stored_estimate() for 3D Star."""
        lb = np.array([[0.0], [1.0], [2.0]])
        ub = np.array([[1.0], [3.0], [5.0]])
        star = Star.from_bounds(lb, ub)

        est_lb, est_ub = star._stored_estimate()

        assert est_lb.shape == (3,)
        assert est_ub.shape == (3,)

        # Should over-approximate
        for i in range(3):
            assert est_lb[i] <= lb[i, 0]
            assert est_ub[i] >= ub[i, 0]

    def test_stored_estimate_negative(self):
        """Test _stored_estimate() with negative bounds."""
        lb = np.array([[-5.0], [-3.0]])
        ub = np.array([[-1.0], [0.0]])
        star = Star.from_bounds(lb, ub)

        est_lb, est_ub = star._stored_estimate()

        assert np.all(est_lb <= lb.reshape(-1))
        assert np.all(est_ub >= ub.reshape(-1))

    def test_stored_estimate_single_dimension(self):
        """Test _stored_estimate() for a single dimension."""
        lb = np.array([[0.0], [1.0], [2.0]])
        ub = np.array([[1.0], [3.0], [5.0]])
        star = Star.from_bounds(lb, ub)

        # Test each dimension
        for i in range(3):
            min_est, max_est = tuple(float(b[0]) for b in star._stored_estimate([i]))

            # Should over-approximate the true bounds
            assert min_est <= lb[i, 0]
            assert max_est >= ub[i, 0]

    def test_stored_estimate_fallback_no_predicate_bounds(self):
        """Test that _stored_estimate falls back to LP when no predicate bounds."""
        # Create a Star without predicate bounds but with valid constraints
        V = np.array([[1.0, 0.1, 0.0],
                      [0.0, 0.0, 0.2],
                      [0.0, 0.1, 0.0]])
        C = np.array([[1.0, 0.0],
                      [0.0, 1.0],
                      [-1.0, 0.0],
                      [0.0, -1.0]])
        d = np.array([[1.0], [1.0], [0.0], [0.0]])  # Box constraints: 0 <= alpha <= 1
        star = Star(V, C, d)  # No predicate bounds

        # Independent reference: alpha in [0, 1]^2, so entry i ranges over
        # V[i, 0] + [sum of the negative, sum of the positive generators].
        true_lb = V[:, 0] + np.minimum(V[:, 1:], 0).sum(axis=1)
        true_ub = V[:, 0] + np.maximum(V[:, 1:], 0).sum(axis=1)

        # Should fall back to LP (exact computation)
        for i in range(star.dim):
            est_min, est_max = tuple(float(b[0]) for b in star._stored_estimate([i]))
            exact_min, exact_max = star._stored_range(i)

            # Since it falls back to LP, should be exact (both non-None)
            assert est_min is not None
            assert exact_min is not None
            np.testing.assert_allclose(est_min, exact_min, atol=1e-6)
            np.testing.assert_allclose(est_max, exact_max, atol=1e-6)
            # The estimate is an enclosure (no slack inward); the LP range
            # is the exact range.
            assert est_min <= true_lb[i] and est_max >= true_ub[i]
            _assert_exact_range(exact_min, exact_max, true_lb[i], true_ub[i])

    def test_stored_estimate_faster_than_exact(self):
        """Test that _stored_estimate() is faster than _stored_ranges() for complex Stars."""
        import time

        # Create a more complex Star with many variables
        lb = np.array([[0.0], [0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Add multiple constraints
        for i in range(3):
            H = np.zeros((1, 4))
            H[0, i] = 1.0
            H[0, i+1] = 1.0
            star = star.intersect_half_space(H, np.array([[1.5]]))

        # Time _stored_estimate (should be fast - interval arithmetic)
        start = time.time()
        est_lb, est_ub = star._stored_estimate()
        estimate_time = time.time() - start

        # Time _stored_ranges (slower - LP solving)
        start = time.time()
        exact_lb, exact_ub = star._stored_ranges()
        exact_time = time.time() - start

        # Estimate should be faster (though this is not guaranteed on all systems)
        # At minimum, both should complete successfully
        assert est_lb is not None
        assert exact_lb is not None

        # Estimates should over-approximate
        assert np.all(est_lb <= exact_lb + 1e-6)
        assert np.all(est_ub >= exact_ub - 1e-6)
        # Independent reference: the cuts x_i + x_{i+1} <= 1.5 leave every
        # coordinate the range [0, 1] (x_i = 1 with its neighbours at 1/2).
        assert np.all(est_lb <= 0.0) and np.all(est_ub >= 1.0)
        _assert_exact_range(exact_lb, exact_ub, np.zeros(4), np.ones(4))

    # ========================================================================
    # _solve_lp Tests
    # ========================================================================

    def test_solve_lp_minimization_basic(self):
        """Test basic minimization with bounded LP."""
        # Create Star: 0 ≤ α₀, α₁ ≤ 1
        V = np.array([[1.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
        C = np.array([[1.0, 0.0],
                      [0.0, 1.0],
                      [-1.0, 0.0],
                      [0.0, -1.0]])
        d = np.array([[1.0], [1.0], [0.0], [0.0]])
        pred_lb = np.array([[0.0], [0.0]])
        pred_ub = np.array([[1.0], [1.0]])
        star = Star(V, C, d, pred_lb, pred_ub)

        # Minimize α₀ + α₁: optimal at (0, 0) → value = 0
        f = np.array([[1.0], [1.0]])
        result = star._solve_lp(f, minimize=True)
        assert result is not None
        np.testing.assert_allclose(result, 0.0, atol=1e-6)

    def test_solve_lp_maximization_basic(self):
        """Test basic maximization with bounded LP."""
        # Create Star: 0 ≤ α₀, α₁ ≤ 1
        V = np.array([[1.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
        C = np.array([[1.0, 0.0],
                      [0.0, 1.0],
                      [-1.0, 0.0],
                      [0.0, -1.0]])
        d = np.array([[1.0], [1.0], [0.0], [0.0]])
        pred_lb = np.array([[0.0], [0.0]])
        pred_ub = np.array([[1.0], [1.0]])
        star = Star(V, C, d, pred_lb, pred_ub)

        # Maximize α₀ + α₁: optimal at (1, 1) → value = 2
        f = np.array([[1.0], [1.0]])
        result = star._solve_lp(f, minimize=False)
        assert result is not None
        np.testing.assert_allclose(result, 2.0, atol=1e-6)

    def test_solve_lp_single_variable(self):
        """Test LP with single variable."""
        # Create 1D Star: 0 ≤ α ≤ 5
        V = np.array([[0.0, 1.0]])
        C = np.array([[1.0], [-1.0]])
        d = np.array([[5.0], [0.0]])
        pred_lb = np.array([[0.0]])
        pred_ub = np.array([[5.0]])
        star = Star(V, C, d, pred_lb, pred_ub)

        # Minimize α: optimal at 0
        f = np.array([[1.0]])
        result = star._solve_lp(f, minimize=True)
        assert result is not None
        np.testing.assert_allclose(result, 0.0, atol=1e-6)

        # Maximize α: optimal at 5
        result = star._solve_lp(f, minimize=False)
        assert result is not None
        np.testing.assert_allclose(result, 5.0, atol=1e-6)

    def test_solve_lp_zero_variables(self):
        """Test LP with zero variables (edge case)."""
        # Create Star with nVar = 0 (single point)
        V = np.array([[1.0]])
        C = np.empty((0, 0))
        d = np.empty((0, 1))
        star = Star(V, C, d)

        # Should return 0.0 for nVar = 0
        f = np.empty((0, 1))
        result = star._solve_lp(f, minimize=True)
        assert result == 0.0

    def test_solve_lp_infeasible(self):
        """Test LP with infeasible constraints."""
        # Create Star with contradictory constraints: α ≤ 0 and α ≥ 1
        V = np.array([[0.0, 1.0]])
        C = np.array([[1.0], [-1.0]])
        d = np.array([[0.0], [-1.0]])  # α ≤ 0 and -α ≤ -1 (i.e., α ≥ 1)
        star = Star(V, C, d)

        # LP should be infeasible
        f = np.array([[1.0]])
        result = star._solve_lp(f, minimize=True)
        assert result is None

    def test_solve_lp_with_predicate_bounds_only(self):
        """Test LP using only predicate bounds (no C matrix constraints)."""
        # Create Star with empty C but predicate bounds
        V = np.array([[0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
        C = np.empty((0, 2))
        d = np.empty((0, 1))
        pred_lb = np.array([[-1.0], [-1.0]])
        pred_ub = np.array([[2.0], [3.0]])
        star = Star(V, C, d, pred_lb, pred_ub)

        # Minimize α₀: optimal at -1
        f = np.array([[1.0], [0.0]])
        result = star._solve_lp(f, minimize=True)
        assert result is not None
        np.testing.assert_allclose(result, -1.0, atol=1e-6)

        # Maximize α₁: optimal at 3
        f = np.array([[0.0], [1.0]])
        result = star._solve_lp(f, minimize=False)
        assert result is not None
        np.testing.assert_allclose(result, 3.0, atol=1e-6)

    def test_solve_lp_no_bounds_feasible(self):
        """Test LP with no predicate bounds but feasible C constraints."""
        # Create Star with only C matrix constraints: α₀ + α₁ ≤ 10
        V = np.array([[0.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
        C = np.array([[1.0, 1.0]])
        d = np.array([[10.0]])
        star = Star(V, C, d)

        # Minimize α₀ - α₁: unbounded below → should return None
        f = np.array([[1.0], [-1.0]])
        result = star._solve_lp(f, minimize=True)
        # LP is unbounded, should return None
        assert result is None

    def test_solve_lp_tight_constraints(self):
        """Test LP with tight constraints forming a single point."""
        # Create Star representing single point: α₀ = α₁ = 0.5
        V = np.array([[1.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
        C = np.array([[1.0, 0.0],
                      [-1.0, 0.0],
                      [0.0, 1.0],
                      [0.0, -1.0]])
        d = np.array([[0.5], [-0.5], [0.5], [-0.5]])
        star = Star(V, C, d)

        # Any objective should give same value since feasible region is a point
        f = np.array([[1.0], [0.0]])
        result_min = star._solve_lp(f, minimize=True)
        result_max = star._solve_lp(f, minimize=False)
        assert result_min is not None
        assert result_max is not None
        np.testing.assert_allclose(result_min, 0.5, atol=1e-6)
        np.testing.assert_allclose(result_max, 0.5, atol=1e-6)

    def test_solve_lp_negative_objective_coefficients(self):
        """Test LP with negative objective coefficients."""
        # Create Star: 0 ≤ α₀, α₁ ≤ 1
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Minimize -α₀ - α₁ (equivalent to maximizing α₀ + α₁)
        # Optimal at (1, 1) → value = -2
        f = np.array([[-1.0], [-1.0]])
        result = star._solve_lp(f, minimize=True)
        assert result is not None
        np.testing.assert_allclose(result, -2.0, atol=1e-6)

    def test_solve_lp_zero_objective(self):
        """Test LP with zero objective (all coefficients zero)."""
        # Create Star: 0 ≤ α₀, α₁ ≤ 1
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Minimize 0*α₀ + 0*α₁: optimal value = 0
        f = np.array([[0.0], [0.0]])
        result = star._solve_lp(f, minimize=True)
        assert result is not None
        np.testing.assert_allclose(result, 0.0, atol=1e-6)

    def test_solve_lp_mixed_objective(self):
        """Test LP with mixed positive/negative objective coefficients.

        Star.from_bounds creates predicate space with -1 ≤ α ≤ 1.
        This test verifies _solve_lp correctly handles mixed sign coefficients.
        """
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Star.from_bounds creates: -1 ≤ α₀, α₁ ≤ 1 (NOT 0 ≤ α ≤ 1)
        assert np.allclose(star.predicate_lb, [[-1.0], [-1.0]])
        assert np.allclose(star.predicate_ub, [[1.0], [1.0]])

        # Minimize α₀ - α₁
        # Optimal: α₀ = -1, α₁ = 1 → value = -2
        f = np.array([[1.0], [-1.0]])
        result = star._solve_lp(f, minimize=True)
        assert result is not None
        np.testing.assert_allclose(result, -2.0, atol=1e-6)

        # Maximize α₀ - α₁
        # Optimal: α₀ = 1, α₁ = -1 → value = 2
        result = star._solve_lp(f, minimize=False)
        assert result is not None
        np.testing.assert_allclose(result, 2.0, atol=1e-6)

    def test_solve_lp_consistency_with_stored_range(self):
        """Test that _solve_lp is consistent with _stored_range.

        _stored_range(i) computes: [V[i,0] + min(V[i,1:]@α), V[i,0] + max(V[i,1:]@α)]
        _solve_lp(V[i,1:]) computes: min/max(V[i,1:]@α)

        So: _stored_range(i) should equal [V[i,0] + _solve_lp(V[i,1:], min),
                                        V[i,0] + _solve_lp(V[i,1:], max)]
        """
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [2.0], [3.0]])
        star = Star.from_bounds(lb, ub)

        # Test for each dimension
        for dim in range(3):
            # Get range using _stored_range method
            exact_lb, exact_ub = star._stored_range(dim)

            # Get the same range using _solve_lp directly
            # The objective for dimension i is V[i, 1:] (generators for that dimension)
            f = star.V[dim, 1:].reshape(-1, 1)

            result_min = star._solve_lp(f, minimize=True)
            result_max = star._solve_lp(f, minimize=False)

            # Add the constant term V[dim, 0]
            computed_lb = star.V[dim, 0] + result_min
            computed_ub = star.V[dim, 0] + result_max

            # Should match _stored_range results
            np.testing.assert_allclose(computed_lb, exact_lb, atol=1e-6)
            np.testing.assert_allclose(computed_ub, exact_ub, atol=1e-6)
            # Independent reference: the box the star was built from.
            _assert_exact_range(exact_lb, exact_ub, lb[dim, 0], ub[dim, 0])
            _assert_exact_range(computed_lb, computed_ub, lb[dim, 0],
                                ub[dim, 0])

    def test_contains_point(self):
        """Test point containment."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0]])
        star = Star.from_bounds(lb, ub)

        # Point inside
        point_in = np.array([[0.5], [0.5]])
        assert star.contains(point_in)

        # Point outside
        point_out = np.array([[1.5], [0.5]])
        assert not star.contains(point_out)


class TestStarIsEmptySet:
    """Tests for Star.is_empty on zero-generator point Stars."""

    def _point_star(self, point):
        """Build a zero-generator point Star centered at ``point``."""
        V = np.array(point, dtype=float).reshape(-1, 1)
        return Star(V, np.empty((0, 0)), np.empty((0, 1)),
                    np.empty((0, 1)), np.empty((0, 1)))

    def test_point_no_constraints_not_empty(self):
        """An unconstrained point Star is a single point, hence non-empty."""
        pt = self._point_star([2.0, 5.0])
        assert pt.num_generators == 0
        assert not pt.is_empty()

    def test_point_excluded_by_halfspace_is_empty(self):
        """Intersecting a point with a half-space it violates gives the empty
        set (the constraint row reduces to ``0 <= -1``)."""
        pt = self._point_star([2.0, 5.0])
        # x0 <= 1, but the point has x0 = 2  ->  empty
        s = pt.intersect_half_space(np.array([[1.0, 0.0]]), np.array([[1.0]]))
        assert s.C.shape == (1, 0)
        assert s.is_empty()

    def test_point_inside_halfspace_not_empty(self):
        """Intersecting a point with a half-space it satisfies keeps the point.

        Regression for the is_empty point-Star bug: previously the
        constraint vector ``d`` was dropped for a zero-column ``C``, so this
        (correctly non-empty) set was wrongly reported as empty.
        """
        pt = self._point_star([2.0, 5.0])
        # x0 <= 3, and the point has x0 = 2  ->  non-empty
        s = pt.intersect_half_space(np.array([[1.0, 0.0]]), np.array([[3.0]]))
        assert not s.is_empty()

    def test_point_on_halfspace_boundary_not_empty(self):
        """A point exactly on the boundary (``0 <= 0``) is feasible."""
        pt = self._point_star([2.0, 5.0])
        # x0 <= 2, and the point has x0 = 2  ->  non-empty
        s = pt.intersect_half_space(np.array([[1.0, 0.0]]), np.array([[2.0]]))
        assert not s.is_empty()

    def test_point_multiple_rows_one_violated_is_empty(self):
        """With several half-space rows, a single violated row empties the set."""
        pt = self._point_star([2.0, 5.0])
        # x0 <= 3 (ok), x1 <= 1 (violated, x1 = 5)  ->  empty
        H = np.array([[1.0, 0.0], [0.0, 1.0]])
        g = np.array([[3.0], [1.0]])
        s = pt.intersect_half_space(H, g)
        assert s.is_empty()

    def test_point_constructed_directly(self):
        """Point Star built directly with a zero-column C: empty iff some
        ``d_i < -1e-9``."""
        V = np.array([[2.0], [5.0]])
        empty = Star(V, np.empty((1, 0)), np.array([[-1.0]]),
                     np.empty((0, 1)), np.empty((0, 1)))
        assert empty.is_empty()

        nonempty = Star(V, np.empty((1, 0)), np.array([[1.0]]),
                        np.empty((0, 1)), np.empty((0, 1)))
        assert not nonempty.is_empty()

    def test_point_tiny_negative_d_within_tolerance_not_empty(self):
        """A constraint violated only within the -1e-9 tolerance band counts as
        feasible, not empty. Locks the tolerance contract: ``d_i = -1e-12`` is
        treated as ``0 <= 0`` numerical slack, so the point Star is non-empty."""
        V = np.array([[2.0], [5.0]])
        s = Star(V, np.empty((1, 0)), np.array([[-1e-12]]),
                 np.empty((0, 1)), np.empty((0, 1)))
        assert not s.is_empty()

    def test_point_negative_d_outside_tolerance_is_empty(self):
        """Just past the tolerance band (``d_i = -1e-6 < -1e-9``) the row
        ``0 <= d_i`` is infeasible, so the point Star is empty."""
        V = np.array([[2.0], [5.0]])
        s = Star(V, np.empty((1, 0)), np.array([[-1e-6]]),
                 np.empty((0, 1)), np.empty((0, 1)))
        assert s.is_empty()


class TestStarBounds:
    """API unit tests: the range queries every set type has, on a star."""

    @staticmethod
    def _star():
        # x0 = 1 + a0 and x1 = a0 + 2 a1 over the box [-1, 1]^2 cut by
        # a0 + a1 <= 1: the ranges are [0, 2] and [-3, 2].
        return Star(np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 2.0]]),
                    np.array([[1.0, 1.0]]), np.array([1.0]),
                    -np.ones(2), np.ones(2))

    def test_bounds_are_two_vectors_and_nothing_is_written_on_the_star(self):
        s = self._star()
        lb, ub = s.bounds()
        assert s.shape == lb.shape == ub.shape == (2,)
        np.testing.assert_allclose(lb, [0.0, -3.0], atol=1e-6)
        np.testing.assert_allclose(ub, [2.0, 2.0], atol=1e-6)
        assert np.all(lb <= [0.0, -3.0]) and np.all(ub >= [2.0, 2.0])
        assert s.state_lb is None and s.state_ub is None
        np.testing.assert_array_equal(s.bounds(lp_solver="highs")[1], ub)

    def test_estimate_bounds_ignore_the_rows(self):
        s = self._star()
        lb, ub = s.estimate_bounds()
        assert lb.shape == ub.shape == (2,)
        np.testing.assert_allclose(lb, [0.0, -3.0], atol=1e-12)
        np.testing.assert_allclose(ub, [2.0, 3.0], atol=1e-12)
        assert np.all(lb <= [0.0, -3.0]) and np.all(ub >= [2.0, 3.0])
        assert s.state_lb is None and s.state_ub is None

    def test_bounds_of_a_star_with_no_variable_are_its_center(self):
        s = Star(np.array([[1.0], [-2.0]]))
        for query in (s.bounds, s.estimate_bounds):
            lb, ub = query()
            np.testing.assert_array_equal(lb, [1.0, -2.0])
            np.testing.assert_array_equal(ub, [1.0, -2.0])


class TestStarSample:
    """`Star.sample(n, seed=)`: up to n points of the star, as rows."""

    def test_points_are_rows_inside_the_star(self):
        lb, ub = np.array([-1.0, 2.0, 0.0]), np.array([3.0, 5.0, 0.5])
        s = Star.from_bounds(lb, ub)
        points = s.sample(7, seed=1)
        assert points.shape == (7, 3)
        assert np.all(points >= lb) and np.all(points <= ub)
        assert np.all(s.contains(points))

    def test_seed_selects_the_points(self):
        s = Star.from_bounds(-np.ones(2), np.ones(2))
        np.testing.assert_array_equal(s.sample(5, seed=3), s.sample(5, seed=3))
        assert not np.array_equal(s.sample(5, seed=3), s.sample(5, seed=4))

    def test_no_point_asked_gives_none_and_a_negative_count_is_refused(self):
        s = Star.from_bounds(-np.ones(2), np.ones(2))
        assert s.sample(0).shape == (0, 2)
        with pytest.raises(ValueError, match="negative"):
            s.sample(-1)
