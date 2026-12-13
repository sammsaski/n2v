"""Tests for Pad layer reachability."""

import numpy as np
import pytest
import torch
import torch.nn as nn
from onnx2torch.node_converters.pad import OnnxPadDynamic, OnnxPadStatic
from n2v.errors import ModelError, UnsupportedError
from n2v.sets import ImageStar, ImageZono, Star, Zono
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.nn.layer_ops.pad_reach import pad_star_exact, pad_zono_exact
from n2v.reachability.rule import NodeInputs, RuleOptions


def _one_set(kind):
    """A set of 12 entries, (H, W, C) = (2, 3, 2) for an image set."""
    lb, ub = np.zeros((2, 3, 2)), np.ones((2, 3, 2))
    if kind == "ImageStar":
        return ImageStar.from_bounds(lb, ub, shape=(2, 3, 2))
    if kind == "ImageZono":
        return ImageZono.from_bounds(lb, ub, shape=(2, 3, 2))
    flat = Star if kind == "Star" else Zono
    return flat.from_bounds(lb.reshape(-1, 1), ub.reshape(-1, 1))


@pytest.mark.parametrize("rule,kind", [
    (pad_star_exact, "Star"), (pad_star_exact, "ImageZono"),
    (pad_zono_exact, "Zono"), (pad_zono_exact, "ImageStar")])
def test_a_pad_rule_refuses_a_set_it_does_not_pad(rule, kind):
    """API unit test: the rule of the image star, called directly with a
    flat star or an image zonotope, and the rule of the image zonotope,
    called with a flat zonotope or an image star, raise UnsupportedError: a
    flat set carries no image shape, and a rule never pads a set of the
    other type."""
    with pytest.raises(UnsupportedError, match=type(_one_set(kind)).__name__):
        rule(nn.ZeroPad2d((1, 0, 2, 1)), [_one_set(kind)], NodeInputs(),
             RuleOptions())


def _onnx_dynamic(pads=None, mode="constant"):
    """An OnnxPadDynamic whose pads, in ONNX order, the test keeps on the
    module for `_node` to hand over; None leaves them out."""
    layer = OnnxPadDynamic(mode=mode)
    if pads is not None:
        layer.pads = list(pads)
    return layer


def _node(layer, **constants):
    """The node of a direct call of a pad rule. The pads of an
    OnnxPadDynamic are an input of its node, so they travel in
    node.constants['pads'], as the graph walk hands them over."""
    if isinstance(layer, OnnxPadDynamic) and hasattr(layer, "pads"):
        constants["pads"] = layer.pads
    return NodeInputs(constants=constants)


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("make", [
    pytest.param(lambda: nn.ConstantPad2d((0, 1, 0, 1), float("-inf")),
                 id="constant-minus-inf"),
    pytest.param(lambda: nn.ConstantPad2d(1, float("nan")), id="constant-nan"),
    pytest.param(lambda: nn.ZeroPad2d((-1, 0, 1, 2)), id="negative-amount"),
    pytest.param(lambda: OnnxPadStatic([0, 0, 0, 0, 1, 0, 0, 0]),
                 id="channel-pad"),
    pytest.param(lambda: _onnx_dynamic([1, 0, 0, 0, 0, 0, 1, 1]),
                 id="batch-pad"),
    pytest.param(lambda: _onnx_dynamic(), id="pads-not-resolved"),
    pytest.param(lambda: OnnxPadStatic([1, 1, 1, 1], mode="wrap"),
                 id="unknown-mode"),
])
def test_a_pad_without_a_rule_is_refused_with_unsupported_error(make, kind):
    """API unit test: a pad that no rule answers (a constant that is not
    finite, a negative amount, a pad of the channel or batch axis, pads that
    the node does not give, a mode that torch does not have) raises
    UnsupportedError on a direct call of either rule."""
    rule = pad_star_exact if kind == "ImageStar" else pad_zono_exact
    layer = make()
    with pytest.raises(UnsupportedError):
        rule(layer, [_one_set(kind)], _node(layer), RuleOptions())


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("make", [
    pytest.param(lambda: nn.ReflectionPad2d((0, 0, 2, 0)),
                 id="reflect-amount-equal-to-the-height"),
    pytest.param(lambda: nn.CircularPad2d((0, 4, 0, 0)),
                 id="circular-amount-above-the-width"),
    pytest.param(lambda: OnnxPadStatic([1, 1], mode="reflect"),
                 id="reflect-of-the-last-axis-only"),
    pytest.param(lambda: OnnxPadStatic([1, 1, 1, 1], mode="reflect",
                                       constant_value=0.5),
                 id="reflect-with-a-constant"),
])
def test_a_pad_that_torch_refuses_on_the_set_is_refused_with_model_error(
        make, kind):
    """API unit test: on a (2, 3, 2) image (height 2, width 3) torch itself
    refuses these pads (a reflect amount not below the size of its axis, a
    circular amount above it, reflect of the last axis alone of a
    four-dimensional tensor, a constant given to the mode reflect), so the
    network computes nothing there: a direct call of either rule raises
    ModelError, never an answer."""
    rule = pad_star_exact if kind == "ImageStar" else pad_zono_exact
    with pytest.raises(ModelError):
        rule(make(), [_one_set(kind)], NodeInputs(), RuleOptions())


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_a_node_constant_of_several_entries_is_refused_with_model_error(kind):
    """API unit test: the constant of an OnnxPadDynamic in the mode
    'constant' is an input of its node, handed over in
    node.constants['constant_value']. An array of two entries is not one number, so
    a direct call of either rule raises ModelError and never pads with one
    of the entries. The pad itself (top 1, right 1) is one that torch
    accepts on the (2, 3, 2) image."""
    rule = pad_star_exact if kind == "ImageStar" else pad_zono_exact
    layer = _onnx_dynamic([0, 0, 1, 0, 0, 0, 0, 1])
    node = _node(layer, constant_value=np.array([0.5, 1.0]))
    with pytest.raises(ModelError):
        rule(layer, [_one_set(kind)], node, RuleOptions())


class TestZeroPad2dStar:
    """Test ZeroPad2d reachability with ImageStar."""

    def test_zeropad_imagestar_dimensions(self):
        """ZeroPad2d should expand spatial dimensions."""
        lb = np.zeros((3, 3, 2))
        ub = np.ones((3, 3, 2))
        img_star = ImageStar.from_bounds(lb, ub, shape=(3, 3, 2))

        pad = nn.ZeroPad2d((1, 1, 1, 1))  # left, right, top, bottom

        result = reach_layer(pad, [img_star], method='exact')

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, ImageStar)
        assert out.height == 5  # 3 + 1 + 1
        assert out.width == 5
        assert out.num_channels == 2

    def test_zeropad_bounds_preserved(self):
        """Original content region should have unchanged bounds; padded region should be zero."""
        lb = np.ones((2, 2, 1)) * 2.0
        ub = np.ones((2, 2, 1)) * 4.0
        img_star = ImageStar.from_bounds(lb, ub, shape=(2, 2, 1))

        pad = nn.ZeroPad2d((1, 1, 1, 1))

        result = reach_layer(pad, [img_star], method='exact')
        out = result[0]
        lb_out, ub_out = out.estimate_bounds()

        # Reshape to (H, W, C) for checking
        lb_img = lb_out.reshape(4, 4, 1)
        ub_img = ub_out.reshape(4, 4, 1)

        # Padded border should be [0, 0]
        assert np.allclose(lb_img[0, :, :], 0.0)
        assert np.allclose(ub_img[0, :, :], 0.0)
        assert np.allclose(lb_img[-1, :, :], 0.0)
        assert np.allclose(ub_img[-1, :, :], 0.0)

        # Interior should be [2, 4]
        assert np.all(lb_img[1:3, 1:3, :] >= 2.0 - 1e-6)
        assert np.all(ub_img[1:3, 1:3, :] <= 4.0 + 1e-6)

    def test_asymmetric_padding(self):
        """Asymmetric padding (different left/right/top/bottom)."""
        lb = np.zeros((2, 3, 1))
        ub = np.ones((2, 3, 1))
        img_star = ImageStar.from_bounds(lb, ub, shape=(2, 3, 1))

        pad = nn.ZeroPad2d((0, 2, 1, 0))  # left=0, right=2, top=1, bottom=0

        result = reach_layer(pad, [img_star], method='exact')
        out = result[0]
        assert out.height == 3   # 2 + 1 + 0
        assert out.width == 5    # 3 + 0 + 2


class TestZeroPad2dZono:
    """Test ZeroPad2d reachability with ImageZono."""

    def test_zeropad_imagezono(self):
        """ZeroPad2d should work with ImageZono."""
        lb = np.zeros((3, 3, 1))
        ub = np.ones((3, 3, 1))
        img_zono = ImageZono.from_bounds(lb, ub, shape=(3, 3, 1))

        pad = nn.ZeroPad2d((1, 1, 1, 1))

        result = reach_layer(pad, [img_zono], method='approx')

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, ImageZono)
        assert out.height == 5
        assert out.width == 5

    def test_zeropad_imagezono_bounds(self):
        """Padded region should have zero bounds in ImageZono."""
        lb = np.ones((2, 2, 1))
        ub = np.ones((2, 2, 1)) * 3.0
        img_zono = ImageZono.from_bounds(lb, ub, shape=(2, 2, 1))

        pad = nn.ZeroPad2d(1)  # pad=1 on all sides

        result = reach_layer(pad, [img_zono], method='approx')
        out = result[0]
        lb_out, ub_out = out.bounds()

        # First row (padding) should be zero
        lb_img = lb_out.reshape(4, 4, 1)
        ub_img = ub_out.reshape(4, 4, 1)
        assert np.allclose(lb_img[0, :, :], 0.0)
        assert np.allclose(ub_img[0, :, :], 0.0)
