"""Tests for GlobalAvgPool layer reachability."""

import pytest
import numpy as np
import torch.nn as nn
from n2v.errors import UnsupportedError
from n2v.sets import ImageStar, ImageZono, Star, Zono
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.nn.layer_ops.global_avgpool_reach import (global_avgpool_star_exact,
                                                   global_avgpool_zono_exact)
from n2v.reachability.rule import NodeInputs, RuleOptions


class TestGlobalAvgPoolReach:
    """Tests for GlobalAvgPool layer reachability."""

    def test_global_avgpool_star_identity_bounds(self):
        """GlobalAvgPool on uniform [0,1] ImageStar should give [0,1] per channel."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        layer = nn.AdaptiveAvgPool2d(1)

        result = reach_layer(layer, [img_star], method='exact')

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, ImageStar)
        assert out.height == 1
        assert out.width == 1
        assert out.num_channels == 1

    def test_global_avgpool_star_known_bounds(self):
        """GlobalAvgPool on [2,4] should give bounds containing [2,4]."""
        lb = np.ones((3, 3, 2)) * 2
        ub = np.ones((3, 3, 2)) * 4
        img_star = ImageStar.from_bounds(lb, ub, height=3, width=3, num_channels=2)

        layer = nn.AdaptiveAvgPool2d(1)

        result = reach_layer(layer, [img_star], method='exact')

        assert len(result) == 1
        out = result[0]
        assert out.height == 1
        assert out.width == 1
        assert out.num_channels == 2

        lb_out, ub_out = out.estimate_ranges()
        lb_out = lb_out.flatten()
        ub_out = ub_out.flatten()
        assert np.all(lb_out >= 2.0 - 1e-6)
        assert np.all(ub_out <= 4.0 + 1e-6)

    def test_global_avgpool_zono(self):
        """GlobalAvgPool on ImageZono."""
        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_zono = ImageZono.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        layer = nn.AdaptiveAvgPool2d(1)

        result = reach_layer(layer, [img_zono], method='approx')

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, ImageZono)
        assert out.height == 1
        assert out.width == 1
        assert out.num_channels == 1

    def test_global_avgpool_multichannel(self):
        """GlobalAvgPool preserves channel count."""
        lb = np.zeros((3, 3, 4))
        ub = np.ones((3, 3, 4))
        img_star = ImageStar.from_bounds(lb, ub, height=3, width=3, num_channels=4)

        layer = nn.AdaptiveAvgPool2d(1)

        result = reach_layer(layer, [img_star], method='exact')

        assert len(result) == 1
        assert result[0].num_channels == 4
        assert result[0].height == 1
        assert result[0].width == 1


def _box_sets():
    """The same 2 x 2 image of 3 channels as each kind of set."""
    lb = np.arange(12, dtype=float).reshape(2, 2, 3) / 4.0
    ub = lb + 0.5
    return {
        "Star": Star.from_bounds(lb.reshape(-1, 1), ub.reshape(-1, 1)),
        "Zono": Zono.from_bounds(lb.reshape(-1, 1), ub.reshape(-1, 1)),
        "ImageStar": ImageStar.from_bounds(lb, ub, height=2, width=2, num_channels=3),
        "ImageZono": ImageZono.from_bounds(lb, ub, height=2, width=2, num_channels=3),
    }


@pytest.mark.parametrize("rule,kind", [
    (global_avgpool_star_exact, "Star"),
    (global_avgpool_star_exact, "ImageZono"),
    (global_avgpool_zono_exact, "Zono"),
    (global_avgpool_zono_exact, "ImageStar"),
], ids=["star-rule-Star", "star-rule-ImageZono", "zono-rule-Zono", "zono-rule-ImageStar"])
def test_global_avgpool_rule_refuses_a_set_that_is_not_its_image_set(rule, kind):
    """API unit test (a refusal): a direct call of a global average pool rule
    with a flat set, which has no image shape, or with the image set of the
    other family raises UnsupportedError, and the message names the layer
    and the set type."""
    layer = nn.AdaptiveAvgPool2d(1)
    with pytest.raises(UnsupportedError, match=rf"AdaptiveAvgPool2d.*\b{kind}\b"):
        rule(layer, [_box_sets()[kind]], NodeInputs(), RuleOptions())


def _image_set(kind, V):
    """An ImageStar over the box [-1, 1] of its variables, or an ImageZono,
    from an (H, W, C, 1 + n) array of center and generators."""
    H, W, C, k = V.shape
    if kind == "ImageStar":
        return ImageStar(V, np.zeros((0, k - 1)), np.zeros((0, 1)),
                         -np.ones((k - 1, 1)), np.ones((k - 1, 1)), H, W, C)
    return ImageZono(V[..., 0].reshape(-1, 1), V[..., 1:].reshape(H * W * C, k - 1), H, W, C)


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("height,width", [(0, 3), (2, 0)])
def test_global_avgpool_refuses_an_image_without_pixels(kind, height, width):
    """API unit test (a refusal): the mean of an image of height or width 0
    has no value (torch gives NaN), so reach_layer raises ValueError."""
    s = _image_set(kind, np.zeros((height, width, 2, 2)))
    with pytest.raises(ValueError, match="no pixel"):
        reach_layer(nn.AdaptiveAvgPool2d(1), [s], method='exact')


def test_global_avgpool_refuses_an_output_size_of_zero():
    """API unit test (a refusal): torch applies nn.AdaptiveAvgPool2d(0) and
    returns an output without entries, and n2v has no rule for that output
    size, so reach_layer raises UnsupportedError, not the ModelError of an
    output size that torch cannot apply."""
    s = _image_set("ImageStar", np.zeros((2, 3, 2, 2)))
    with pytest.raises(UnsupportedError, match="output of 0 x 0"):
        reach_layer(nn.AdaptiveAvgPool2d(0), [s], method='exact')


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_global_avgpool_refuses_a_mean_that_overflows(kind):
    """API unit test (a refusal): four pixels of 1.5e308 have a finite mean,
    but its float64 sum overflows; reach_layer raises ValueError instead of
    returning a set with an infinite entry."""
    V = np.zeros((2, 2, 1, 2))
    V[..., 0] = 1.5e308
    with pytest.raises(ValueError, match="overflow"):
        reach_layer(nn.AdaptiveAvgPool2d(1), [_image_set(kind, V)], method='exact')
