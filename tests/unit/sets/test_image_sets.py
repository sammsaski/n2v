"""
Tests for image set representations: ImageStar, ImageZono.
"""

import pytest
import numpy as np
from n2v.sets import ImageStar, ImageZono, Star, Zono


class TestImageStar:
    """Tests for ImageStar set."""

    def test_creation(self, simple_image_star):
        """Test ImageStar creation."""
        assert simple_image_star.height == 4
        assert simple_image_star.width == 4
        assert simple_image_star.num_channels == 1
        assert simple_image_star.dim == 16  # 4*4*1
        pytest.assert_image_star_valid(simple_image_star)

    def test_from_bounds(self):
        """Test ImageStar creation from bounds."""
        lb = np.zeros((28, 28, 3))
        ub = np.ones((28, 28, 3))
        img_star = ImageStar.from_bounds(lb, ub, height=28, width=28, num_channels=3)

        assert img_star.height == 28
        assert img_star.width == 28
        assert img_star.num_channels == 3
        assert img_star.dim == 28 * 28 * 3
        pytest.assert_image_star_valid(img_star)

    def test_flatten_to_star(self, simple_image_star):
        """Test flattening to regular Star."""
        star = simple_image_star.flatten_to_star()

        assert isinstance(star, Star)
        assert star.dim == simple_image_star.dim
        assert star.nVar == simple_image_star.nVar
        pytest.assert_star_valid(star)

    def test_get_image_shape(self, simple_image_star):
        """Test getting image shape."""
        shape = simple_image_star.get_image_shape()

        assert shape == (4, 4, 1)

    def test_to_star(self, simple_image_star):
        """Test conversion to regular Star."""
        star = simple_image_star.to_star()

        assert isinstance(star, Star)
        assert star.dim == simple_image_star.dim

    def test_dimension_validation(self):
        """Test that dimension mismatch raises error."""
        V = np.random.rand(10, 3)  # Wrong size for 4x4x1
        C = np.array([[1.0, 0.0], [0.0, 1.0]])
        d = np.array([[1.0], [1.0]])

        with pytest.raises(ValueError):
            ImageStar(V, C, d, height=4, width=4, num_channels=1)

    def test_estimate_ranges(self, simple_image_star):
        """Test range estimation for ImageStar."""
        simple_image_star.estimate_ranges()

        assert simple_image_star.state_lb is not None
        assert simple_image_star.state_ub is not None
        assert simple_image_star.state_lb.shape[0] == simple_image_star.dim

    def test_sample(self):
        """Test sampling images from ImageStar."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        samples = img_star.sample(5)

        assert len(samples) == 5
        for sample in samples:
            assert sample.shape == (4, 4, 1)
            # All samples should be within bounds
            assert np.all(sample >= lb - 1e-6)
            assert np.all(sample <= ub + 1e-6)

    def test_sample_single_point(self):
        """Test sampling from ImageStar with no uncertainty."""
        # Create ImageStar with lb == ub (single point)
        image = np.random.rand(4, 4, 1)
        lb = image.copy()
        ub = image.copy()
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        samples = img_star.sample(3)

        assert len(samples) == 3
        for sample in samples:
            np.testing.assert_allclose(sample, image, atol=1e-6)

    def test_evaluate(self):
        """Test evaluating ImageStar at specific predicate values."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        # Evaluate at predicate bounds (all -1 gives lower bound)
        pred_val_low = -np.ones(img_star.nVar)
        image_low = img_star.evaluate(pred_val_low)
        np.testing.assert_allclose(image_low, lb, atol=1e-6)

        # Evaluate at upper bound predicates (all +1 gives upper bound)
        pred_val_high = np.ones(img_star.nVar)
        image_high = img_star.evaluate(pred_val_high)
        np.testing.assert_allclose(image_high, ub, atol=1e-6)

    def test_evaluate_wrong_dimension(self):
        """Test that evaluate raises error for wrong predicate dimension."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        wrong_pred = np.ones(img_star.nVar + 5)

        with pytest.raises(ValueError):
            img_star.evaluate(wrong_pred)

    def test_contains_center(self):
        """Test that center image is contained in ImageStar."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        # Center image (at predicate = 0)
        center = img_star.evaluate(np.zeros(img_star.nVar))

        assert img_star.contains(center)

    def test_contains_bounds(self):
        """Test that bound images are contained in ImageStar."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        assert img_star.contains(lb)
        assert img_star.contains(ub)

    def test_contains_outside(self):
        """Test that images outside bounds are not contained."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        outside_image = np.ones((4, 4, 1)) * 2  # Above upper bound
        assert not img_star.contains(outside_image)

    def test_contains_refuses_a_flat_vector(self):
        """An image star takes images of its own shape: a flat vector of the
        same size is refused."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        with pytest.raises(ValueError, match="shape"):
            img_star.contains(np.full(16, 0.5))

    def test_contains_and_sample_take_and_give_batches_of_images(self):
        """`contains` answers one bool per image of a batch (N, H, W, C), with
        the tolerance it is given, and `sample` returns such a batch, selected
        by its seed."""
        lb = np.zeros((4, 2, 3))
        ub = np.ones((4, 2, 3))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=2, num_channels=3)
        batch = np.stack([np.full((4, 2, 3), 0.5), np.full((4, 2, 3), 1.5), ub])
        np.testing.assert_array_equal(img_star.contains(batch), [True, False, True])
        np.testing.assert_array_equal(img_star.contains(batch, tol=0.75), [True, True, True])
        points = img_star.sample(6, seed=2)
        assert points.shape == (6, 4, 2, 3)
        assert np.all(img_star.contains(points))
        np.testing.assert_array_equal(points, img_star.sample(6, seed=2))

    def test_contains_wrong_shape(self):
        """Test that contains raises error for wrong image shape."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        wrong_shape = np.zeros((8, 8, 1))

        with pytest.raises(ValueError):
            img_star.contains(wrong_shape)

    def test_image_star_get_ranges_batch_matches_sequential(self):
        """ImageStar batch get_ranges matches sequential computation."""
        from n2v.sets import ImageStar
        H, W, C = 2, 2, 1
        nVar = 3

        np.random.seed(42)
        V = np.random.randn(H, W, C, nVar + 1)
        C_mat = np.eye(nVar)
        d = np.ones((nVar, 1))
        pred_lb = -np.ones((nVar, 1))
        pred_ub = np.ones((nVar, 1))

        istar = ImageStar(V, C_mat, d, pred_lb, pred_ub, H, W, C)

        # Sequential: compute each range individually
        lb_seq = np.zeros((istar.dim, 1))
        ub_seq = np.zeros((istar.dim, 1))
        for i in range(istar.dim):
            lb_seq[i, 0], ub_seq[i, 0] = istar.get_range_flat(i)

        # Batch via get_ranges
        lb_batch, ub_batch = istar.get_ranges(parallel=False)

        np.testing.assert_allclose(lb_batch, lb_seq, atol=1e-6)
        np.testing.assert_allclose(ub_batch, ub_seq, atol=1e-6)


class TestImageZono:
    """Tests for ImageZono set."""

    def test_creation(self, simple_image_zono):
        """Test ImageZono creation."""
        assert simple_image_zono.height == 4
        assert simple_image_zono.width == 4
        assert simple_image_zono.num_channels == 1
        assert simple_image_zono.dim == 16

    def test_from_bounds(self):
        """Test ImageZono creation from bounds."""
        lb = np.zeros((8, 8, 3))
        ub = np.ones((8, 8, 3))
        img_zono = ImageZono.from_bounds(lb, ub, height=8, width=8, num_channels=3)

        assert img_zono.height == 8
        assert img_zono.width == 8
        assert img_zono.num_channels == 3
        assert img_zono.dim == 8 * 8 * 3

    def test_get_image_shape(self, simple_image_zono):
        """Test getting image shape."""
        shape = simple_image_zono.get_image_shape()

        assert shape == (4, 4, 1)

    def test_to_zono(self, simple_image_zono):
        """Test conversion to regular Zono."""
        zono = simple_image_zono.to_zono()

        assert isinstance(zono, Zono)
        assert zono.dim == simple_image_zono.dim

    def test_get_bounds(self, simple_image_zono):
        """Test bounds computation."""
        lb, ub = simple_image_zono.get_bounds()

        assert lb.shape[0] == simple_image_zono.dim
        assert ub.shape[0] == simple_image_zono.dim
        assert np.all(lb <= ub)

    def test_dimension_validation(self):
        """Test that dimension mismatch raises error."""
        c = np.random.rand(10, 1)  # Wrong size
        V = np.random.rand(10, 2)

        with pytest.raises(ValueError):
            ImageZono(c, V, height=4, width=4, num_channels=1)

    # API unit tests: an image zonotope is a type of its own, read through its flat view.

    @staticmethod
    def _image_zono():
        rng = np.random.default_rng(5)
        return ImageZono(rng.normal(size=24), rng.normal(size=(24, 3)), height=2, width=3, num_channels=4)

    def test_an_image_zono_is_no_zono_and_its_flat_view_shares_the_arrays(self):
        iz = self._image_zono()
        assert not isinstance(iz, Zono)
        flat = iz.to_zono()
        assert type(flat) is Zono
        assert flat.c is iz.c and flat.V is iz.V
        back = flat.to_image_zono(2, 3, 4)
        assert type(back) is ImageZono and back.c is iz.c and back.V is iz.V
        with pytest.raises(ValueError):
            flat.to_image_zono(3, 2, 5)

    def test_bounds_have_the_image_shape(self):
        iz = self._image_zono()
        lb, ub = iz.bounds()
        assert iz.shape == lb.shape == ub.shape == (2, 3, 4)
        flat_lb, flat_ub = iz.to_zono().bounds()
        np.testing.assert_array_equal(lb.reshape(-1), flat_lb)
        np.testing.assert_array_equal(ub.reshape(-1), flat_ub)
        np.testing.assert_array_equal(iz.estimate_bounds()[0], lb)
        np.testing.assert_array_equal(iz.get_bounds()[1], flat_ub.reshape(-1, 1))
        assert iz.is_empty() is False

    def test_sample_gives_images_inside_the_bounds(self):
        iz = self._image_zono()
        points = iz.sample(7, seed=1)
        assert points.shape == (7, 2, 3, 4)
        lb, ub = iz.bounds()
        assert np.all(points >= lb) and np.all(points <= ub)
        np.testing.assert_array_equal(points, iz.sample(7, seed=1))

    def test_contains_answers_per_image_and_refuses_a_flat_vector(self):
        """The center is a member, and so is the center moved by half of the
        first generator; the center moved by twice the sum of all generators
        is not, and is accepted with a tolerance as large as its distance. A
        batch gives one bool per image; a flat vector is refused."""
        iz = self._image_zono()
        center, generators = iz.center, iz.generators
        inner = center + 0.5 * generators[..., 0]
        outer = center + 2.0 * generators.sum(axis=-1)
        assert iz.contains(center) is True
        np.testing.assert_array_equal(iz.contains(np.stack([inner, outer, center])), [True, False, True])
        reach = float(np.abs(generators.sum(axis=-1)).max())
        assert iz.contains(outer, tol=reach) is True
        with pytest.raises(ValueError, match="shape"):
            iz.contains(center.reshape(-1))

    def test_flatten_to_zono_puts_the_channels_first(self):
        iz = self._image_zono()
        flat = iz.flatten_to_zono()
        assert type(flat) is Zono
        np.testing.assert_array_equal(flat.c[:, 0], iz.center.transpose(2, 0, 1).reshape(-1))
        np.testing.assert_array_equal(flat.V, iz.generators.transpose(2, 0, 1, 3).reshape(24, 3))
        # entry (row 1, column 2, channel 3) of the image is entry 3 * 6 + 1 * 3 + 2 of the flat set
        assert flat.c[3 * 6 + 1 * 3 + 2, 0] == iz.center[1, 2, 3]

    def test_an_affine_map_of_an_image_zono_is_a_flat_zono(self):
        iz = self._image_zono()
        out = iz.affine_map(np.ones((2, 24)))
        assert type(out) is Zono and out.dim == 2


class TestImageSetOperations:
    """Test operations specific to image sets."""

    def test_image_star_perturbation(self):
        """Test creating ImageStar from perturbed image."""
        image = np.random.rand(28, 28, 1) * 0.5 + 0.25  # [0.25, 0.75]
        epsilon = 0.1

        lb = np.maximum(image - epsilon, 0)
        ub = np.minimum(image + epsilon, 1)

        img_star = ImageStar.from_bounds(lb, ub, height=28, width=28, num_channels=1)

        # Check bounds are within valid range
        img_star.estimate_ranges()
        assert np.all(img_star.state_lb >= -0.01)  # Allow small numerical error
        assert np.all(img_star.state_ub <= 1.01)

    def test_multichannel_image_star(self):
        """Test ImageStar with multiple channels."""
        lb = np.zeros((16, 16, 3))
        ub = np.ones((16, 16, 3))

        img_star = ImageStar.from_bounds(lb, ub, height=16, width=16, num_channels=3)

        assert img_star.num_channels == 3
        assert img_star.dim == 16 * 16 * 3

    def test_image_zono_perturbation(self):
        """Test creating ImageZono from perturbed image."""
        image = np.random.rand(8, 8, 1) * 0.5 + 0.25
        epsilon = 0.05

        lb = np.maximum(image - epsilon, 0)
        ub = np.minimum(image + epsilon, 1)

        img_zono = ImageZono.from_bounds(lb, ub, height=8, width=8, num_channels=1)

        # Check bounds match
        computed_lb, computed_ub = img_zono.get_bounds()
        computed_lb = computed_lb.reshape(8, 8, 1)
        computed_ub = computed_ub.reshape(8, 8, 1)

        np.testing.assert_allclose(computed_lb, lb, atol=1e-6)
        np.testing.assert_allclose(computed_ub, ub, atol=1e-6)


class TestImageStarSharedMethods:
    """API unit tests: the range queries and the emptiness test of an image
    star, which its flat star answers."""

    @staticmethod
    def _image():
        lb = np.arange(12.0).reshape(2, 2, 3) / 8
        return lb, ImageStar.from_bounds(lb, lb + 0.5, 2, 2, 3)

    def test_bounds_come_in_image_shape_and_nothing_is_written_on_the_set(self):
        lb, image = self._image()
        for query in (image.bounds, image.estimate_bounds):
            low, high = query()
            assert image.shape == low.shape == high.shape == (2, 2, 3)
            np.testing.assert_allclose(low, lb, atol=1e-12)
            np.testing.assert_allclose(high, lb + 0.5, atol=1e-12)
            assert np.all(low <= lb) and np.all(high >= lb + 0.5)
        assert image.state_lb is None and image.state_ub is None

    def test_the_flat_star_shares_the_arrays_and_keeps_the_token(self):
        _, image = self._image()
        flat = image.to_star()
        assert isinstance(flat, Star) and flat.V.shape == (12, 13)
        assert np.shares_memory(flat.V, image.V)
        assert flat.C is image.C and flat.d is image.d
        assert flat.token == image.token
        np.testing.assert_array_equal(flat.V[:, 0], image.V[..., 0].reshape(-1))

    def test_is_empty_answers_as_the_flat_star(self):
        _, image = self._image()
        assert image.is_empty() is False and image.is_empty_set() is False
        point = ImageStar.from_bounds(np.ones(12), np.ones(12), 2, 2, 3)
        assert point.is_empty() is False
        # every pixel is at least 0, so their sum cannot be -100
        cut = image.intersect_half_space(np.ones((1, 12)), np.array([-100.0]))
        assert cut.is_empty() is True and cut.to_star().is_empty() is True


def test_an_image_zono_of_dimension_zero_gives_its_generators_as_images():
    """Unit test of `ImageZono.generators` and `flatten_to_zono` on an image
    with no entry (height 0): the generators keep their count, and the flat
    zonotope has dimension 0. Catches a reshape that reads the number of
    generators from the entries."""
    image = ImageZono(np.zeros((0, 1)), np.zeros((0, 2)), 0, 3, 2)
    assert image.generators.shape == (0, 3, 2, 2)
    flat = image.flatten_to_zono()
    assert flat.dim == 0 and flat.V.shape == (0, 2)
