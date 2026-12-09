"""Tests for OnnxNeg dispatch — negation should multiply all set values by -1."""

import numpy as np
import pytest
import torch

from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.sets import Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono

# Import OnnxNeg (skip tests if onnx2torch not installed)
try:
    from onnx2torch.node_converters.neg import OnnxNeg
except ImportError:
    OnnxNeg = None

pytestmark = pytest.mark.skipif(OnnxNeg is None, reason="onnx2torch not installed")


class TestOnnxNegStar:
    """OnnxNeg should negate Star sets (multiply V by -1)."""

    def test_neg_star_center_is_negated(self, simple_star):
        layer = OnnxNeg()
        result = reach_layer(layer, [simple_star], method='exact')
        assert len(result) == 1
        neg_star = result[0]
        # Center (V[:, 0]) should be negated
        np.testing.assert_allclose(neg_star.V[:, 0], -simple_star.V[:, 0])

    def test_neg_star_generators_are_negated(self, simple_star):
        layer = OnnxNeg()
        result = reach_layer(layer, [simple_star], method='exact')
        neg_star = result[0]
        # All generators should be negated
        np.testing.assert_allclose(neg_star.V[:, 1:], -simple_star.V[:, 1:])

    def test_neg_star_constraints_preserved(self, simple_star):
        layer = OnnxNeg()
        result = reach_layer(layer, [simple_star], method='exact')
        neg_star = result[0]
        np.testing.assert_array_equal(neg_star.C, simple_star.C)
        np.testing.assert_array_equal(neg_star.d, simple_star.d)

    def test_neg_star_double_negation_is_identity(self, simple_star):
        layer = OnnxNeg()
        result = reach_layer(layer, [simple_star], method='exact')
        result2 = reach_layer(layer, result, method='exact')
        np.testing.assert_allclose(result2[0].V, simple_star.V)


class TestOnnxNegZono:
    """OnnxNeg should negate Zonotope sets."""

    def test_neg_zono_center_is_negated(self, simple_zono):
        layer = OnnxNeg()
        result = reach_layer(layer, [simple_zono], method='approx')
        assert len(result) == 1
        np.testing.assert_allclose(result[0].c, -simple_zono.c)

    def test_neg_zono_generators_are_negated(self, simple_zono):
        layer = OnnxNeg()
        result = reach_layer(layer, [simple_zono], method='approx')
        np.testing.assert_allclose(result[0].V, -simple_zono.V)


class TestOnnxNegBox:
    """OnnxNeg should negate Box sets (swap and negate bounds)."""

    def test_neg_box_bounds_swapped(self, simple_box):
        layer = OnnxNeg()
        result = reach_layer(layer, [simple_box], method='approx')
        assert len(result) == 1
        neg_box = result[0]
        # neg([0,1]) = [-1, 0]
        np.testing.assert_allclose(neg_box.lb, -simple_box.ub)
        np.testing.assert_allclose(neg_box.ub, -simple_box.lb)


class TestOnnxNegOtherTypes:
    """OnnxNeg should work for Hexatope and Octatope."""

    def test_neg_hexatope(self, simple_hexatope):
        layer = OnnxNeg()
        result = reach_layer(layer, [simple_hexatope], method='approx')
        assert len(result) == 1

    def test_neg_octatope(self, simple_octatope):
        layer = OnnxNeg()
        result = reach_layer(layer, [simple_octatope], method='approx')
        assert len(result) == 1


def _with_radius(kind):
    """A set of four entries, (2, 2, 1) for an image set, whose rounding
    radius has four different entries."""
    lo = np.array([0.5, -1.0, 2.0, 0.25])
    hi = lo + np.array([0.5, 1.0, 0.0, 0.75])
    radius = 1e-9 * (1 + np.arange(4.0))
    if kind == "Star":
        s = Star.from_bounds(lo, hi)
        return Star._trusted(s.V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                             rounding_radius=radius, token=s.token)
    if kind == "ImageStar":
        s = ImageStar.from_bounds(lo, hi, 2, 2, 1)
        return ImageStar._trusted(s.V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                                  rounding_radius=radius.reshape(2, 2, 1),
                                  token=s.token)
    if kind == "Zono":
        s = Zono.from_bounds(lo, hi)
        return Zono._trusted(s.c, s.V, rounding_radius=radius)
    s = ImageZono.from_bounds(lo, hi, 2, 2, 1)
    return ImageZono._trusted(s.c, s.V, 2, 2, 1,
                              rounding_radius=radius.reshape(2, 2, 1))


@pytest.mark.parametrize("kind", ["Star", "ImageStar", "Zono", "ImageZono"])
def test_negation_keeps_the_rounding_radius_and_the_token(kind):
    """Unit test of the API (the rounding radius and the provenance token):
    multiplying by -1 is exact in floating point, so the result carries the
    input's radius entry for entry, and a star keeps its token (the
    predicate system is the same)."""
    s = _with_radius(kind)
    result = reach_layer(OnnxNeg(), [s], method='approx')[0]
    assert np.array_equal(result.rounding_radius, s.rounding_radius), (
        f"{kind}: radius {result.rounding_radius.reshape(-1)} after negation, "
        f"{s.rounding_radius.reshape(-1)} before")
    if hasattr(s, "token"):
        assert result.token == s.token, f"{kind}: negation gave a new token"


@pytest.mark.parametrize("fixture", ["simple_hexatope", "simple_octatope"])
def test_negation_draws_nothing_from_torchs_random_generator(request, fixture):
    """Unit test of the API (no side effect): the negation of a Hexatope or
    an Octatope leaves torch's global random generator as it was, so the
    draw after it is the draw with no call in between."""
    s = request.getfixturevalue(fixture)
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    reach_layer(OnnxNeg(), [s], method='approx')
    assert torch.equal(torch.rand(3), expected)
