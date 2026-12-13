"""Tests for layer operations."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from n2v.sets import Star, Zono, Box, ImageStar, ImageZono, Hexatope, Octatope
from n2v.nn.layer_ops import (
    linear_reach, relu_reach, conv2d_reach,
    maxpool2d_reach, avgpool2d_reach, flatten_reach
)
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.errors import ModelError, UnsupportedError

class TestAvgPool2DReach:
    """Tests for AvgPool2D layer reachability."""

    def test_avgpool2d_star(self, simple_image_star):
        """Test AvgPool2D with ImageStar."""
        layer = nn.AvgPool2d(2, 2)

        result = avgpool2d_reach.avgpool2d_star_exact(layer, [simple_image_star], NodeInputs(), RuleOptions())

        # AvgPool never splits (linear operation)
        assert len(result) == 1
        assert result[0].height == 2
        assert result[0].width == 2
        pytest.assert_image_star_valid(result[0])

    def test_avgpool2d_no_splitting(self):
        """Test that AvgPool2D never splits stars (key property)."""
        lb = np.zeros((8, 8, 1))
        ub = np.ones((8, 8, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=8, width=8, num_channels=1)

        layer = nn.AvgPool2d(2, 2)

        result = avgpool2d_reach.avgpool2d_star_exact(layer, [img_star], NodeInputs(), RuleOptions())

        # Should NEVER split (this is the key advantage!)
        assert len(result) == 1

    def test_avgpool2d_exact(self):
        """Test that AvgPool2D is exact."""
        # Create known image
        image = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(image, image, height=4, width=4, num_channels=1)

        layer = nn.AvgPool2d(2, 2)

        result = avgpool2d_reach.avgpool2d_star_exact(layer, [img_star], NodeInputs(), RuleOptions())[0]

        # Average of 1s should be 1
        result_lb, result_ub = result.estimate_bounds()
        np.testing.assert_allclose(result_lb.reshape(-1), np.ones(4), atol=1e-6)
        np.testing.assert_allclose(result_ub.reshape(-1), np.ones(4), atol=1e-6)

    def test_avgpool2d_zono(self, simple_image_zono):
        """Test AvgPool2D with ImageZono."""
        layer = nn.AvgPool2d(2, 2)

        result = avgpool2d_reach.avgpool2d_zono_exact(layer, [simple_image_zono], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].height == 2
        assert result[0].width == 2


# The image of the direct calls below: (C, H, W) = (2, 3, 4).
_CHW = (2, 3, 4)


def _set_of(kind, chw=_CHW):
    """A box over an image of shape chw as a set of the given kind; the flat
    kinds hold the same entries without an image shape."""
    C, H, W = chw
    lb, ub = np.zeros((H, W, C)), np.ones((H, W, C))
    if kind == "ImageStar":
        return ImageStar.from_bounds(lb, ub, height=H, width=W, num_channels=C)
    if kind == "ImageZono":
        return ImageZono.from_bounds(lb, ub, H, W, C)
    lb, ub = lb.reshape(-1), ub.reshape(-1)
    if kind == "Box":
        return Box(lb, ub)
    if kind in ("Star", "Zono"):
        cls = Star if kind == "Star" else Zono
        return cls.from_bounds(lb.reshape(-1, 1), ub.reshape(-1, 1))
    return (Hexatope if kind == "Hexatope" else Octatope).from_bounds(lb, ub)


@pytest.mark.parametrize("rule,kind", [
    ("avgpool2d_star_exact", "Star"), ("avgpool2d_star_exact", "ImageZono"),
    ("avgpool2d_zono_exact", "Zono"), ("avgpool2d_zono_exact", "ImageStar"),
    ("avgpool2d_zono_exact", "Box"), ("avgpool2d_box_approx", "Box"),
    ("avgpool2d_hexatope_exact", "Hexatope"),
    ("avgpool2d_octatope_exact", "Octatope")])
def test_a_rule_refuses_a_set_it_has_no_rule_for(rule, kind):
    """API unit test: a rule called directly with a set it has no rule for
    raises UnsupportedError naming the layer and the set type, before it reads
    an image attribute. A flat set carries no image shape on which to place
    the windows; the Box, Hexatope and Octatope rules are not written."""
    with pytest.raises(UnsupportedError) as excinfo:
        getattr(avgpool2d_reach, rule)(nn.AvgPool2d(2), [_set_of(kind)],
                                       NodeInputs(), RuleOptions())
    assert "AvgPool2d" in str(excinfo.value)
    assert kind in str(excinfo.value)


# Layers that torch cannot apply to a (2, 3, 4) image: a kernel larger than
# the padded image, padding above half the kernel, a stride, a padding or a
# kernel out of range, a divisor of 0.
_REFUSED_GEOMETRIES = {
    "kernel 4x2": dict(kernel_size=(4, 2)),
    "padding 2, kernel 3": dict(kernel_size=3, padding=2),
    "stride 0": dict(kernel_size=2, stride=0),
    "padding -1": dict(kernel_size=2, padding=-1),
    "divisor 0": dict(kernel_size=2, divisor_override=0),
    "kernel 0x2, stride 1": dict(kernel_size=(0, 2), stride=1),
}
# Geometries at the edge that torch answers: padding of half the kernel, a
# kernel as large as the padded image, a ceil_mode window that starts inside
# an image smaller than the kernel.
_ANSWERED_GEOMETRIES = {
    "padding 1, kernel 2": (_CHW, dict(kernel_size=2, padding=1)),
    "kernel 4, padding 1 on 2x2": ((2, 2, 2), dict(kernel_size=4, padding=1)),
    "ceil_mode, kernel 4, stride 2 on 3x3": (
        (2, 3, 3), dict(kernel_size=4, stride=2, ceil_mode=True,
                        count_include_pad=False)),
}


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("name", list(_REFUSED_GEOMETRIES))
def test_a_pool_that_does_not_fit_the_image_is_refused(name, kind):
    """API unit test: a pool that torch cannot apply to the image raises
    ModelError naming the layer and the image as (C, H, W), not torch's
    RuntimeError."""
    layer = nn.AvgPool2d(**_REFUSED_GEOMETRIES[name])
    rule = (avgpool2d_reach.avgpool2d_star_exact if kind == "ImageStar"
            else avgpool2d_reach.avgpool2d_zono_exact)
    with pytest.raises(ModelError) as excinfo:
        rule(layer, [_set_of(kind)], NodeInputs(), RuleOptions())
    assert "AvgPool2d" in str(excinfo.value)
    assert str(_CHW) in str(excinfo.value)


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("name", list(_ANSWERED_GEOMETRIES))
def test_a_pool_at_the_edge_of_the_image_is_answered(name, kind):
    """API unit test: a pool that torch applies to the image is answered,
    with the image shape torch gives."""
    chw, kw = _ANSWERED_GEOMETRIES[name]
    layer = nn.AvgPool2d(**kw)
    rule = (avgpool2d_reach.avgpool2d_star_exact if kind == "ImageStar"
            else avgpool2d_reach.avgpool2d_zono_exact)
    out = rule(layer, [_set_of(kind, chw)], NodeInputs(), RuleOptions())
    with torch.no_grad():
        C, H, W = layer(torch.zeros((1,) + chw, dtype=torch.float64)).shape[1:]
    assert (out[0].height, out[0].width, out[0].num_channels) == (H, W, C)


def _empty_image_set(kind, chw):
    """A set over an image of shape chw with no entry, on two predicate
    variables or two generators."""
    C, H, W = chw
    if kind == "ImageStar":
        return ImageStar(np.zeros((H, W, C, 3)), np.zeros((0, 2)), np.zeros((0, 1)),
                         -np.ones((2, 1)), np.ones((2, 1)))
    return ImageZono(np.zeros((0, 1)), np.zeros((0, 2)), H, W, C)


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_an_image_without_channels_gives_an_image_without_channels(kind):
    """API unit test: an image of dimension 0 because it has no channel is
    answered with the pooled image shape and no channel, not refused."""
    rule = (avgpool2d_reach.avgpool2d_star_exact if kind == "ImageStar"
            else avgpool2d_reach.avgpool2d_zono_exact)
    out = rule(nn.AvgPool2d(2), [_empty_image_set(kind, (0, 3, 4))],
               NodeInputs(), RuleOptions())
    assert len(out) == 1
    assert (out[0].height, out[0].width, out[0].num_channels, out[0].dim) == (1, 2, 0, 0)


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("chw", [(2, 0, 4), (2, 3, 0)])
def test_an_image_without_rows_or_columns_is_refused(chw, kind):
    """API unit test: torch refuses an image with no row or no column for
    every pool, so the pool has no output there; the rule raises ModelError
    naming the layer and the image as (C, H, W)."""
    rule = (avgpool2d_reach.avgpool2d_star_exact if kind == "ImageStar"
            else avgpool2d_reach.avgpool2d_zono_exact)
    with pytest.raises(ModelError) as excinfo:
        rule(nn.AvgPool2d(2, padding=1), [_empty_image_set(kind, chw)],
             NodeInputs(), RuleOptions())
    assert "AvgPool2d" in str(excinfo.value)
    assert str(chw) in str(excinfo.value)


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_a_pool_whose_sum_overflows_is_refused(kind):
    """API unit test: a window sum that overflows float64 (entries near 1e308
    under divisor_override=1) raises ValueError instead of returning a set
    with an infinite entry."""
    lb = np.full((2, 2, 1), 1e308)
    s = (ImageStar.from_bounds(lb, lb * 1.0000001, height=2, width=2, num_channels=1)
         if kind == "ImageStar" else ImageZono.from_bounds(lb, lb * 1.0000001, 2, 2, 1))
    rule = (avgpool2d_reach.avgpool2d_star_exact if kind == "ImageStar"
            else avgpool2d_reach.avgpool2d_zono_exact)
    with pytest.raises(ValueError, match="overflows"):
        rule(nn.AvgPool2d(2, divisor_override=1), [s], NodeInputs(), RuleOptions())
