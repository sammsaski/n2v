"""Tests for set representations."""

import pytest
import numpy as np
from n2v.sets import Star, Zono, Box, HalfSpace, Hexatope, Octatope

class TestZono:
    """Tests for Zonotope."""

    def test_creation(self, simple_zono):
        """Test Zono creation."""
        assert simple_zono.dim == 3
        pytest.assert_zono_valid(simple_zono)

    def test_from_bounds(self):
        """Test Zono creation from bounds."""
        lb = np.array([[0.0], [0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])
        zono = Zono.from_bounds(lb, ub)

        assert zono.dim == 3
        pytest.assert_zono_valid(zono)

        # Check bounds are preserved
        computed_lb, computed_ub = zono.get_bounds()
        np.testing.assert_allclose(computed_lb, lb, atol=1e-6)
        np.testing.assert_allclose(computed_ub, ub, atol=1e-6)

    def test_affine_map(self, simple_zono):
        """Test affine transformation."""
        W = np.array([[1.0, 0.0, 0.0],
                      [0.0, 2.0, 0.0]])
        b = np.array([[0.5], [0.5]])

        result = simple_zono.affine_map(W, b)

        assert result.dim == 2
        pytest.assert_zono_valid(result)

    def test_minkowski_sum(self, simple_zono):
        """Test Minkowski sum."""
        zono2 = Zono(
            np.array([[0.1], [0.1], [0.1]]),
            np.array([[0.05, 0.0], [0.0, 0.05], [0.0, 0.0]])
        )

        result = simple_zono.minkowski_sum(zono2)

        assert result.dim == simple_zono.dim
        pytest.assert_zono_valid(result)

    def test_get_bounds(self, simple_zono):
        """Test bounds computation."""
        lb, ub = simple_zono.get_bounds()

        assert lb.shape == (simple_zono.dim, 1)
        assert ub.shape == (simple_zono.dim, 1)
        assert np.all(lb <= ub)

    def test_order_reduction(self):
        """Test order reduction."""
        # Create high-order zonotope
        c = np.zeros((3, 1))
        V = np.random.rand(3, 20)  # 20 generators
        zono = Zono(c, V)

        # Reduce to order 3
        reduced = zono.reduce_order(target_order=3)

        assert reduced.dim == zono.dim
        assert reduced.V.shape[1] <= 3 * zono.dim
        pytest.assert_zono_valid(reduced)

    # ========================================================================
    # Additional Creation & Validation Tests
    # ========================================================================

    def test_creation_empty(self):
        """Test empty zonotope creation."""
        zono = Zono()

        assert zono.dim == 0
        assert zono.c.shape == (0, 1)
        assert zono.V.shape == (0, 0)

    def test_creation_1d(self):
        """Test 1D zonotope creation."""
        c = np.array([[2.0]])
        V = np.array([[0.5]])
        zono = Zono(c, V)

        assert zono.dim == 1
        assert zono.c.shape == (1, 1)
        assert zono.V.shape == (1, 1)

    def test_creation_from_1d_arrays(self):
        """Test that 1D arrays are converted to column vectors."""
        c = np.array([1.0, 2.0, 3.0])  # 1D array
        V = np.array([[0.1, 0.2],
                      [0.2, 0.1],
                      [0.0, 0.3]])
        zono = Zono(c, V)

        assert zono.dim == 3
        assert zono.c.shape == (3, 1)
        np.testing.assert_array_equal(zono.c, [[1.0], [2.0], [3.0]])

    def test_creation_single_generator(self):
        """Test zonotope with single generator."""
        c = np.array([[0.0], [0.0]])
        V = np.array([[1.0], [0.5]])  # Single column
        zono = Zono(c, V)

        assert zono.dim == 2
        assert zono.V.shape == (2, 1)

    def test_creation_many_generators(self):
        """Test zonotope with many generators."""
        c = np.array([[0.0], [0.0]])
        V = np.random.rand(2, 50)  # 50 generators
        zono = Zono(c, V)

        assert zono.dim == 2
        assert zono.V.shape[1] == 50

    def test_creation_invalid_dimension_mismatch(self):
        """Test that dimension mismatch raises error."""
        c = np.array([[1.0], [2.0]])
        V = np.array([[0.1], [0.2], [0.3]])  # 3D generators, 2D center

        with pytest.raises(ValueError, match="Dimension mismatch"):
            Zono(c, V)

    def test_creation_invalid_center_not_column(self):
        """Test that non-column center raises error."""
        c = np.array([[1.0, 2.0]])  # Row vector (1, 2) instead of (2, 1)
        V = np.array([[0.1, 0.2], [0.2, 0.1]])

        with pytest.raises(ValueError, match="column vector"):
            Zono(c, V)

    def test_creation_invalid_partial_args(self):
        """Test that providing only c or only V raises error."""
        with pytest.raises(ValueError, match="Must provide both"):
            Zono(c=np.array([[1.0]]), V=None)

        with pytest.raises(ValueError, match="Must provide both"):
            Zono(c=None, V=np.array([[0.1]]))

    def test_from_bounds_2d(self):
        """Test from_bounds with 2D box."""
        lb = np.array([[0.0], [2.0]])
        ub = np.array([[4.0], [6.0]])
        zono = Zono.from_bounds(lb, ub)

        # Center should be midpoint
        expected_center = np.array([[2.0], [4.0]])
        np.testing.assert_array_equal(zono.c, expected_center)

        # Generators should be diagonal with half-widths
        expected_V = np.array([[2.0, 0.0],
                              [0.0, 2.0]])
        np.testing.assert_array_equal(zono.V, expected_V)

    def test_from_bounds_1d_arrays(self):
        """Test from_bounds with 1D arrays."""
        lb = np.array([0.0, 0.0])  # 1D array
        ub = np.array([1.0, 1.0])
        zono = Zono.from_bounds(lb, ub)

        assert zono.dim == 2
        computed_lb, computed_ub = zono.get_bounds()
        np.testing.assert_allclose(computed_lb, [[0.0], [0.0]], atol=1e-6)
        np.testing.assert_allclose(computed_ub, [[1.0], [1.0]], atol=1e-6)

    def test_from_bounds_invalid_shape_mismatch(self):
        """Test that shape mismatch raises error."""
        lb = np.array([[0.0], [0.0]])
        ub = np.array([[1.0], [1.0], [1.0]])  # Different dimension

        with pytest.raises(ValueError, match="same shape"):
            Zono.from_bounds(lb, ub)

    # ========================================================================
    # Geometric Operations Tests
    # ========================================================================

    def test_affine_map_identity(self):
        """Test identity transformation."""
        c = np.array([[1.0], [2.0]])
        V = np.array([[0.5, 0.0], [0.0, 0.5]])
        zono = Zono(c, V)

        W = np.eye(2)
        result = zono.affine_map(W)

        # Should be unchanged
        np.testing.assert_array_equal(result.c, c)
        np.testing.assert_array_equal(result.V, V)

    def test_affine_map_translation(self):
        """Test pure translation."""
        c = np.array([[0.0], [0.0]])
        V = np.array([[1.0, 0.0], [0.0, 1.0]])
        zono = Zono(c, V)

        W = np.eye(2)
        b = np.array([[5.0], [10.0]])
        result = zono.affine_map(W, b)

        # Center should be translated
        np.testing.assert_array_equal(result.c, b)
        # Generators unchanged
        np.testing.assert_array_equal(result.V, V)

    def test_affine_map_scaling(self):
        """Test scaling transformation."""
        c = np.array([[1.0], [2.0]])
        V = np.array([[0.5, 0.0], [0.0, 0.5]])
        zono = Zono(c, V)

        W = np.eye(2) * 3  # Scale by 3
        result = zono.affine_map(W)

        expected_c = np.array([[3.0], [6.0]])
        expected_V = np.array([[1.5, 0.0], [0.0, 1.5]])
        np.testing.assert_array_equal(result.c, expected_c)
        np.testing.assert_array_equal(result.V, expected_V)

    def test_affine_map_dimension_reduction(self):
        """Test projection to lower dimension."""
        c = np.array([[1.0], [2.0], [3.0]])
        V = np.eye(3)
        zono = Zono(c, V)

        # Project to 2D: [x0+x1, x2]
        W = np.array([[1.0, 1.0, 0.0],
                     [0.0, 0.0, 1.0]])
        result = zono.affine_map(W)

        assert result.dim == 2
        np.testing.assert_array_equal(result.c, [[3.0], [3.0]])

    def test_affine_map_invalid_dimensions(self):
        """Test that invalid matrix dimensions raise error."""
        zono = Zono(np.array([[1.0], [2.0]]), np.eye(2))

        W = np.eye(3)  # Wrong dimensions
        with pytest.raises(ValueError, match="a matrix with 2 columns"):
            zono.affine_map(W)

    def test_minkowski_sum_basic(self):
        """Test Minkowski sum with basic example."""
        z1 = Zono(np.array([[0.0], [0.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]))
        z2 = Zono(np.array([[1.0], [1.0]]), np.array([[0.5, 0.0], [0.0, 0.5]]))

        result = z1.minkowski_sum(z2)

        # Center is sum of centers
        np.testing.assert_array_equal(result.c, [[1.0], [1.0]])
        # Generators are concatenated
        assert result.V.shape == (2, 4)

    def test_minkowski_sum_dimension_mismatch(self):
        """Test that dimension mismatch raises error."""
        z1 = Zono(np.array([[0.0], [0.0]]), np.eye(2))
        z2 = Zono(np.array([[0.0]]), np.array([[1.0]]))

        with pytest.raises(ValueError, match="Dimension mismatch"):
            z1.minkowski_sum(z2)

    def test_minkowski_sum_type_error(self):
        """Test that non-Zono argument raises error."""
        zono = Zono(np.array([[0.0]]), np.array([[1.0]]))

        with pytest.raises(TypeError, match="another Zono"):
            zono.minkowski_sum("not a zono")

    def test_convex_hull_basic(self):
        """Test convex hull of two zonotopes."""
        z1 = Zono(np.array([[0.0], [0.0]]), np.array([[0.5, 0.0], [0.0, 0.5]]))
        z2 = Zono(np.array([[2.0], [2.0]]), np.array([[0.5, 0.0], [0.0, 0.5]]))

        result = z1.convex_hull(z2)

        # Center is midpoint
        np.testing.assert_array_equal(result.c, [[1.0], [1.0]])
        # Should have more generators than either input
        assert result.V.shape[1] > z1.V.shape[1]

    def test_convex_hull_dimension_mismatch(self):
        """Test that dimension mismatch raises error."""
        z1 = Zono(np.array([[0.0], [0.0]]), np.eye(2))
        z2 = Zono(np.array([[0.0]]), np.array([[1.0]]))

        with pytest.raises(ValueError, match="Dimension mismatch"):
            z1.convex_hull(z2)

    # ========================================================================
    # Order Reduction Tests
    # ========================================================================

    def test_order_reduction_box_no_reduction_needed(self):
        """Test order reduction when n_gens <= n_max."""
        c = np.array([[0.0], [0.0]])
        V = np.array([[1.0, 0.5], [0.5, 1.0]])  # 2 generators
        zono = Zono(c, V)

        result = zono.order_reduction_box(n_max=5)

        # Should be unchanged
        assert result.V.shape[1] == 2
        np.testing.assert_array_equal(result.c, c)

    def test_order_reduction_box_reduces_generators(self):
        """Test order reduction actually reduces generators."""
        np.random.seed(42)
        c = np.zeros((3, 1))
        V = np.random.rand(3, 20)  # 20 generators
        zono = Zono(c, V)

        result = zono.order_reduction_box(n_max=10)

        # At most 10 generators, the hull counted
        assert result.V.shape[1] <= 10
        # Bounds should contain original
        orig_lb, orig_ub = zono.get_bounds()
        red_lb, red_ub = result.get_bounds()
        assert np.all(red_lb <= orig_lb + 1e-6)
        assert np.all(red_ub >= orig_ub - 1e-6)

    def test_order_reduction_box_invalid_n_max_too_small(self):
        """Test that n_max < dim raises error."""
        zono = Zono(np.zeros((3, 1)), np.eye(3))

        with pytest.raises(ValueError, match="must be >= dimension"):
            zono.order_reduction_box(n_max=2)

    # ========================================================================
    # Conversion Tests
    # ========================================================================

    def test_to_star(self):
        """Test conversion to Star."""
        c = np.array([[1.0], [2.0]])
        V = np.array([[0.5, 0.0], [0.0, 0.5]])
        zono = Zono(c, V)

        star = zono.to_star()

        # Star should represent same region (within tolerance)
        star_lb, star_ub = star.get_ranges()
        zono_lb, zono_ub = zono.get_bounds()
        np.testing.assert_allclose(star_lb, zono_lb, atol=1e-5)
        np.testing.assert_allclose(star_ub, zono_ub, atol=1e-5)

    def test_to_image_zono(self):
        """Test conversion to ImageZono."""
        # Create zonotope with 12 dimensions (3x2x2 image)
        c = np.zeros((12, 1))
        V = np.eye(12)
        zono = Zono(c, V)

        img_zono = zono.to_image_zono(height=3, width=2, num_channels=2)

        assert img_zono.height == 3
        assert img_zono.width == 2
        assert img_zono.num_channels == 2
        assert img_zono.dim == 12

    def test_to_image_zono_invalid_dimensions(self):
        """Test that mismatched dimensions raise error."""
        zono = Zono(np.zeros((10, 1)), np.eye(10))

        with pytest.raises(ValueError, match="don't match"):
            zono.to_image_zono(height=2, width=2, num_channels=2)  # 2*2*2=8 != 10

    def test_to_image_star(self):
        """Test conversion to ImageStar."""
        c = np.zeros((4, 1))
        V = np.eye(4)
        zono = Zono(c, V)

        img_star = zono.to_image_star(height=2, width=2, num_channels=1)

        assert img_star.height == 2
        assert img_star.width == 2
        assert img_star.num_channels == 1

    # ========================================================================
    # Bounds and Range Tests
    # ========================================================================

    def test_get_box(self):
        """Test bounding box computation."""
        c = np.array([[1.0], [2.0]])
        V = np.array([[0.5, 0.0], [0.0, 1.0]])
        zono = Zono(c, V)

        box = zono.get_box()

        # Box bounds should match zonotope bounds
        zono_lb, zono_ub = zono.get_bounds()
        np.testing.assert_allclose(box.lb, zono_lb, atol=1e-12)
        np.testing.assert_allclose(box.ub, zono_ub, atol=1e-12)

    def test_get_bounds_basic(self):
        """Test bounds computation with known result."""
        c = np.array([[0.0], [0.0]])
        V = np.array([[1.0, 0.5], [0.5, 1.0]])
        zono = Zono(c, V)

        lb, ub = zono.get_bounds()

        # lb[0] = 0 - |1.0| - |0.5| = -1.5
        # ub[0] = 0 + |1.0| + |0.5| = 1.5
        # lb[1] = 0 - |0.5| - |1.0| = -1.5
        # ub[1] = 0 + |0.5| + |1.0| = 1.5
        # outward-rounded enclosure: equal up to a few ulps
        np.testing.assert_allclose(lb, [[-1.5], [-1.5]], atol=1e-12)
        np.testing.assert_allclose(ub, [[1.5], [1.5]], atol=1e-12)

    def test_get_ranges(self):
        """Test get_ranges (should match get_box bounds)."""
        zono = Zono(np.array([[1.0], [2.0]]), np.eye(2))

        lb1, ub1 = zono.get_ranges()
        box = zono.get_box()
        lb2, ub2 = box.lb, box.ub

        np.testing.assert_array_equal(lb1, lb2)
        np.testing.assert_array_equal(ub1, ub2)

    def test_get_range_single_dimension(self):
        """Test getting range for single dimension."""
        c = np.array([[1.0], [2.0], [3.0]])
        V = np.array([[0.5, 0.0, 0.0],
                      [0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.2]])
        zono = Zono(c, V)

        lb, ub = zono.get_range(1)  # Second dimension

        # Dimension 1: center=2.0, radius=1.0
        assert lb == 1.0
        assert ub == 3.0

    def test_get_range_invalid_index(self):
        """Test that invalid index raises error."""
        zono = Zono(np.array([[0.0], [0.0]]), np.eye(2))

        with pytest.raises(ValueError, match="Invalid index"):
            zono.get_range(5)

        with pytest.raises(ValueError, match="Invalid index"):
            zono.get_range(-1)

    def test_contains_point_inside(self):
        """Test point containment for point inside."""
        c = np.array([[0.0], [0.0]])
        V = np.array([[1.0, 0.0], [0.0, 1.0]])
        zono = Zono(c, V)

        # Center is always inside
        assert zono.contains(np.array([[0.0], [0.0]]))
        # Corner should be inside
        assert zono.contains(np.array([[0.5], [0.5]]))

    def test_contains_point_outside(self):
        """Test point containment for point outside."""
        c = np.array([[0.0], [0.0]])
        V = np.array([[1.0, 0.0], [0.0, 1.0]])
        zono = Zono(c, V)

        # Point far outside
        assert not zono.contains(np.array([[5.0], [5.0]]))

    def test_contains_dimension_mismatch(self):
        """Test that dimension mismatch raises error."""
        zono = Zono(np.array([[0.0], [0.0]]), np.eye(2))

        with pytest.raises(ValueError, match="2 entries"):
            zono.contains(np.array([[0.0], [0.0], [0.0]]))

    def test_contains_answers_for_the_zonotope_and_takes_a_tolerance(self):
        """The diamond with the corners (2, 0) and (0, 2): (1.25, 1) lies in
        its bounding box and outside the set, and (0, 2.1) lies 0.1 beyond a
        corner."""
        zono = Zono(np.zeros((2, 1)), np.array([[1.0, 1.0], [1.0, -1.0]]))
        np.testing.assert_array_equal(
            zono.contains(np.array([[2.0, 0.0], [0.5, 0.5], [1.25, 1.0], [0.0, 2.1]])),
            [True, True, False, False])
        assert zono.contains(np.array([0.0, 2.1]), tol=0.2) is True
        assert zono.contains(np.array([0.0, 2.1]), tol=0.05) is False

    def test_get_interval_hull(self):
        """Test interval hull (axis-aligned zonotope)."""
        c = np.array([[1.0], [2.0]])
        V = np.array([[0.5, 0.2], [0.3, 0.8]])
        zono = Zono(c, V)

        result = zono.get_interval_hull()

        # Result should be axis-aligned (dim generators)
        assert result.V.shape[1] == zono.dim
        # Should be over-approximation
        orig_lb, orig_ub = zono.get_bounds()
        hull_lb, hull_ub = result.get_bounds()
        np.testing.assert_allclose(hull_lb, orig_lb, atol=1e-6)
        np.testing.assert_allclose(hull_ub, orig_ub, atol=1e-6)

    def test_get_vertices_small(self):
        """Test vertex enumeration for small zonotope."""
        c = np.array([[0.0], [0.0]])
        V = np.array([[1.0, 0.0], [0.0, 1.0]])
        zono = Zono(c, V)

        vertices = zono.get_vertices()

        # 2 generators -> 4 vertices
        assert vertices.shape == (2, 4)
        # Vertices should be at corners: (±1, ±1)
        expected = np.array([[-1, 1, -1, 1],
                            [-1, -1, 1, 1]])
        vertices_sorted = vertices[:, np.lexsort(vertices)]
        expected_sorted = expected[:, np.lexsort(expected)]
        np.testing.assert_allclose(vertices_sorted, expected_sorted, atol=1e-6)

    def test_get_vertices_too_many_generators(self):
        """Test that too many generators raises error."""
        c = np.zeros((2, 1))
        V = np.random.rand(2, 25)  # 25 generators -> 2^25 vertices
        zono = Zono(c, V)

        with pytest.raises(ValueError, match="Too many generators"):
            zono.get_vertices()

    # ========================================================================
    # Utility Tests
    # ========================================================================

    def test_repr_reports_dimension_and_generator_count(self):
        """``repr`` of a Zono with more generators than entries, of one with
        no generator, and of a non-square ImageZono with two channels and
        fewer generators than entries names the number of entries, the
        number of generators and the image's height, width and channels.
        Catches the generator count read from the wrong axis and height and
        width exchanged."""
        from n2v.sets.image_zono import ImageZono
        text = repr(Zono(np.zeros((2, 1)), np.ones((2, 5))))
        assert "dim=2" in text and "n_generators=5" in text, text
        text = repr(Zono(np.zeros((3, 1)), np.zeros((3, 0))))
        assert "dim=3" in text and "n_generators=0" in text, text
        text = repr(ImageZono(np.zeros((30, 1)), np.eye(30)[:, :7], 3, 5, 2))
        for part in ("height=3", "width=5", "channels=2", "n_generators=7"):
            assert part in text, text


class TestZonoSharedMethods:
    """API unit tests: the methods every set type has, on a zonotope."""

    @staticmethod
    def _zono():
        return Zono(np.array([1.0, -2.0]), np.array([[1.0, 0.5], [0.0, 2.0]]))

    def test_bounds_are_two_vectors_and_the_older_names_give_columns(self):
        z = self._zono()
        lb, ub = z.bounds()
        assert z.shape == lb.shape == ub.shape == (2,)
        np.testing.assert_allclose(lb, [-0.5, -4.0], rtol=1e-12)
        np.testing.assert_allclose(ub, [2.5, 0.0], atol=1e-12)
        assert np.all(lb <= [-0.5, -4.0]) and np.all(ub >= [2.5, 0.0])
        for older in (z.get_bounds, z.get_ranges, z.estimate_ranges):
            lb_col, ub_col = older()
            np.testing.assert_array_equal(lb_col, lb.reshape(2, 1))
            np.testing.assert_array_equal(ub_col, ub.reshape(2, 1))
        np.testing.assert_array_equal(z.estimate_bounds()[0], lb)
        np.testing.assert_array_equal(z.bounds(lp_solver="highs")[1], ub)

    def test_a_zonotope_is_never_empty(self):
        assert self._zono().is_empty() is False
        assert Zono(np.zeros(3), np.zeros((3, 0))).is_empty() is False

    def test_sample_gives_rows_inside_the_bounds_and_repeats_with_a_seed(self):
        z = self._zono()
        points = z.sample(50, seed=3)
        assert points.shape == (50, 2)
        lb, ub = z.bounds()
        assert np.all(points >= lb) and np.all(points <= ub)
        np.testing.assert_array_equal(points, z.sample(50, seed=3))
        assert not np.array_equal(points, z.sample(50, seed=4))
        assert z.sample(0).shape == (0, 2)
        with pytest.raises(ValueError):
            z.sample(-1)

    @pytest.mark.parametrize("budget", [2.0, True, "3"])
    def test_order_reduction_refuses_a_budget_that_is_no_integer(self, budget):
        z = Zono(np.zeros(2), np.ones((2, 9)))
        with pytest.raises(ValueError):
            z.reduce_order(budget)
        with pytest.raises(ValueError):
            z.order_reduction_box(budget)

    def test_reduce_order_leaves_a_zonotope_within_the_order_as_it_is(self):
        z = Zono(np.zeros(2), np.arange(8.0).reshape(2, 4))
        out = z.reduce_order(2)
        np.testing.assert_array_equal(out.V, z.V)
