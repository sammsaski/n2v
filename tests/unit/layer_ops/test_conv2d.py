"""Tests for layer operations."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from n2v.errors import ModelError, UnsupportedError
from n2v.sets import Star, Zono, Box, ImageStar, ImageZono, Hexatope, Octatope
from n2v.nn.layer_ops import (
    linear_reach, relu_reach, conv2d_reach,
    maxpool2d_reach, avgpool2d_reach, flatten_reach
)
from n2v.reachability.rule import NodeInputs, RuleOptions

class TestConv2DReach:
    """Tests for Conv2D layer reachability."""

    def test_conv2d_star(self, simple_image_star):
        """Test Conv2D with ImageStar."""
        layer = nn.Conv2d(1, 2, kernel_size=3, padding=1)
        layer.eval()

        result = conv2d_reach.conv2d_star_exact(layer, [simple_image_star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].num_channels == 2
        assert result[0].height == 4  # Same with padding
        assert result[0].width == 4
        pytest.assert_image_star_valid(result[0])

    def test_conv2d_star_exact(self):
        """Test that Conv2D is exact (linear operation)."""
        layer = nn.Conv2d(1, 1, kernel_size=1)
        # Set to identity
        with torch.no_grad():
            layer.weight.data = torch.ones(1, 1, 1, 1)
            layer.bias.data = torch.zeros(1)

        lb = np.zeros((4, 4, 1))
        ub = np.ones((4, 4, 1))
        img_star = ImageStar.from_bounds(lb, ub, height=4, width=4, num_channels=1)

        result = conv2d_reach.conv2d_star_exact(layer, [img_star], NodeInputs(), RuleOptions())[0]

        # Should preserve bounds (identity conv)
        result_lb, result_ub = result.estimate_bounds()
        assert np.all(result_lb >= -0.01)
        assert np.all(result_ub <= 1.01)

    def test_conv2d_strided(self, simple_image_star):
        """Test Conv2D with stride."""
        layer = nn.Conv2d(1, 2, kernel_size=3, stride=2, padding=1)
        layer.eval()

        result = conv2d_reach.conv2d_star_exact(layer, [simple_image_star], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].height == 2  # 4 -> 2 with stride 2
        assert result[0].width == 2

    def test_conv2d_zono(self, simple_image_zono):
        """Test Conv2D with ImageZono."""
        layer = nn.Conv2d(1, 2, kernel_size=3, padding=1)
        layer.eval()

        result = conv2d_reach.conv2d_zono_exact(layer, [simple_image_zono], NodeInputs(), RuleOptions())

        assert len(result) == 1
        assert result[0].num_channels == 2

    def test_conv2d_zono_dispatch(self, simple_image_zono):
        """Test Conv2D with ImageZono via dispatcher."""
        from n2v.nn.layer_ops.dispatcher import reach_layer
        layer = nn.Conv2d(1, 2, kernel_size=3, padding=1)
        layer.eval()

        result = reach_layer(layer, [simple_image_zono], method='approx')

        assert len(result) == 1
        assert isinstance(result[0], ImageZono)
        assert result[0].num_channels == 2
        assert result[0].height == 4
        assert result[0].width == 4


def _flat(cls):
    return lambda lo, hi: cls.from_bounds(lo.reshape(-1, 1), hi.reshape(-1, 1))


# id: (the rule, the set it is called with). A flat set carries no image
# shape; each image set has its own rule; the rules for a Hexatope and an
# Octatope are not written.
_NO_RULE = {
    "star-rule-Star": ("conv2d_star_exact", _flat(Star)),
    "star-rule-ImageZono": ("conv2d_star_exact",
                            lambda lo, hi: ImageZono.from_bounds(lo, hi, 2, 2, 2)),
    "zono-rule-Zono": ("conv2d_zono_exact", _flat(Zono)),
    "zono-rule-ImageStar": ("conv2d_zono_exact",
                            lambda lo, hi: ImageStar.from_bounds(lo, hi, 2, 2, 2)),
    "hexatope-rule-Hexatope": ("conv2d_hexatope_exact", _flat(Hexatope)),
    "octatope-rule-Octatope": ("conv2d_octatope_exact", _flat(Octatope)),
}


@pytest.mark.parametrize("case", sorted(_NO_RULE))
def test_a_conv2d_rule_refuses_a_set_it_has_no_rule_for(case):
    """API unit test of a refusal. A direct call of a Conv2d rule with a set
    it has no rule for must raise UnsupportedError: never answer, and never
    crash with another error."""
    rule, make = _NO_RULE[case]
    layer = nn.Conv2d(2, 2, 1).double()
    lo, hi = np.zeros((2, 2, 2)), np.ones((2, 2, 2))
    with pytest.raises(UnsupportedError):
        getattr(conv2d_reach, rule)(layer, [make(lo, hi)], NodeInputs(), RuleOptions())


def _zero_image(kind, h, w, c):
    """An image set at 0 with one predicate variable or generator, and the
    Conv2d rule for it."""
    if kind == "ImageStar":
        s = ImageStar(np.zeros((h, w, c, 2)), np.zeros((0, 1)), np.zeros((0, 1)),
                      -np.ones((1, 1)), np.ones((1, 1)))
        return s, conv2d_reach.conv2d_star_exact
    s = ImageZono(np.zeros((h * w * c, 1)), np.ones((h * w * c, 1)), h, w, c)
    return s, conv2d_reach.conv2d_zono_exact


# id: (the layer, the image (height, width, channels)); torch cannot apply
# any of these layers to the image.
_DOES_NOT_FIT = {
    "three-channels-on-two": (lambda: nn.Conv2d(3, 2, 1), (2, 3, 2)),
    "kernel-larger-than-image": (lambda: nn.Conv2d(2, 2, 3), (2, 3, 2)),
    "dilated-kernel-taller-than-image": (
        lambda: nn.Conv2d(2, 2, (2, 1), dilation=(3, 1)), (3, 3, 2)),
    "reflect-pad-of-the-height": (
        lambda: nn.Conv2d(2, 2, 1, padding=(2, 0), padding_mode="reflect"), (2, 3, 2)),
    "circular-pad-beyond-the-width": (
        lambda: nn.Conv2d(2, 2, 1, padding=(0, 4), padding_mode="circular"), (2, 3, 2)),
    "negative-zero-padding": (lambda: nn.Conv2d(2, 2, 1, padding=-1), (2, 3, 2)),
    "height-0": (lambda: nn.Conv2d(2, 2, 1, padding=1), (0, 3, 2)),
    "no-channel-reflect": (lambda: nn.Conv2d(0, 2, 1, padding_mode="reflect"), (2, 3, 0)),
}


# torch warns when it builds a layer without input channels.
_EMPTY_WEIGHT = "ignore:Initializing zero-element tensors is a no-op:UserWarning"


@pytest.mark.filterwarnings(_EMPTY_WEIGHT)
@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("case", sorted(_DOES_NOT_FIT))
def test_a_conv2d_that_torch_cannot_apply_to_the_image_is_refused(case, kind):
    """API unit test of a refusal. A direct call of a Conv2d rule on an image
    that torch cannot convolve with the layer must raise ModelError before
    any torch call, never let torch's RuntimeError out."""
    make, (h, w, c) = _DOES_NOT_FIT[case]
    layer = make().double()
    s, rule = _zero_image(kind, h, w, c)
    with pytest.raises(ModelError):
        rule(layer, [s], NodeInputs(), RuleOptions())


# id: (the layer, the image (height, width, channels)). A layer without input
# channels: torch maps an image without channels to an output without
# channels, also from an empty height when the padding fills it.
_NO_CHANNEL = {
    "3x3-pad-1": (lambda: nn.Conv2d(0, 2, 3, padding=1), (2, 3, 0)),
    "stride-2": (lambda: nn.Conv2d(0, 2, 3, stride=2), (4, 5, 0)),
    "height-0-padded": (lambda: nn.Conv2d(0, 2, 1, padding=1), (0, 3, 0)),
    "circular": (lambda: nn.Conv2d(0, 2, 3, padding=1, padding_mode="circular"), (2, 3, 0)),
}


@pytest.mark.filterwarnings(_EMPTY_WEIGHT)
@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("case", sorted(_NO_CHANNEL))
def test_a_conv2d_answers_an_image_without_channels_in_torch_shape(case, kind):
    """API unit test of a shape. A set of dimension 0 is answered with a set
    of the output's dimension: the rule returns one image set of the height,
    width and channel count of torch's output, which holds no entry."""
    make, (h, w, c) = _NO_CHANNEL[case]
    layer = make().double()
    s, rule = _zero_image(kind, h, w, c)
    with torch.no_grad():
        _, c_out, h_out, w_out = layer(torch.zeros((1, c, h, w), dtype=torch.float64)).shape
    out = rule(layer, [s], NodeInputs(), RuleOptions())
    assert len(out) == 1 and type(out[0]) is type(s)
    assert (out[0].height, out[0].width, out[0].num_channels) == (h_out, w_out, c_out)
    assert out[0].rounding_radius.size == 0


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_a_conv2d_whose_output_overflows_is_refused(kind):
    """API unit test of a refusal. A (2, 2, 2) image between 1.0e308 and
    1.5e308 through a 1x1 Conv2d that adds its two channels: every output
    entry overflows, so the rule must raise ValueError and never return a
    set with an infinite entry."""
    layer = nn.Conv2d(2, 1, 1).double()
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.bias.zero_()
    lo, hi = np.full((2, 2, 2), 1.0e308), np.full((2, 2, 2), 1.5e308)
    if kind == "ImageStar":
        s, rule = ImageStar.from_bounds(lo, hi, 2, 2, 2), conv2d_reach.conv2d_star_exact
    else:
        s, rule = ImageZono.from_bounds(lo, hi, 2, 2, 2), conv2d_reach.conv2d_zono_exact
    with pytest.raises(ValueError):
        rule(layer, [s], NodeInputs(), RuleOptions())


class _SameConvolution(nn.Conv2d):
    """A Conv2d subclass that replaces `_conv_forward` by a method that
    computes the same convolution."""

    def _conv_forward(self, x, weight, bias):
        return super()._conv_forward(x, weight, bias)


def _replaced_on_the_instance():
    """A Conv2d whose instance holds its own `_conv_forward`, which calls
    the stock one."""
    layer = nn.Conv2d(2, 2, 1).double()
    stock = layer._conv_forward
    layer._conv_forward = lambda x, weight, bias: stock(x, weight, bias)
    return layer


# id: a Conv2d whose convolution is not that of nn.Conv2d.
class _BelowSameConvolution(_SameConvolution):
    """A subclass that adds nothing to a class that replaces
    `_conv_forward`: the replacement is inherited, not its own."""


_REPLACED_CONVOLUTION = {
    "by-the-class": lambda: _SameConvolution(2, 2, 1).double(),
    "by-a-parent-class": lambda: _BelowSameConvolution(2, 2, 1).double(),
    "on-the-instance": _replaced_on_the_instance,
}


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("case", sorted(_REPLACED_CONVOLUTION))
def test_a_conv2d_that_replaces_its_convolution_is_refused(case, kind):
    """API unit test of a refusal. A direct call of a Conv2d rule with a
    layer whose class or instance replaces `_conv_forward` must raise
    UnsupportedError, even when the replacement computes the same
    convolution: the rounding radius of the rules describes the convolution
    of nn.Conv2d alone."""
    layer = _REPLACED_CONVOLUTION[case]()
    s, rule = _zero_image(kind, 2, 3, 2)
    with pytest.raises(UnsupportedError):
        rule(layer, [s], NodeInputs(), RuleOptions())


