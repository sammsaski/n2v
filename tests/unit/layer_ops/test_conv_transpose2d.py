"""ConvTranspose2D reachability: exact affine map on ImageStar/ImageZono.

Pins: degenerate (point) ImageStar through conv_transpose2d reproduces
torch's output exactly (in HWC order); sampled containment over a box;
stride/padding/output_padding variants; loud raise on flat Star input; the
refusals of the two rules on a direct call (a set of another class, a layer
torch cannot apply to the image, an output size torch refuses, a result
that overflows).
"""

import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.errors import ModelError, UnsupportedError
from n2v.sets import Star, ImageStar, Zono
from n2v.sets.image_zono import ImageZono
from n2v.nn.layer_ops.conv_transpose2d_reach import (
    conv_transpose2d_star_exact, conv_transpose2d_zono_exact)
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.rule import NodeInputs, RuleOptions


def _point_imagestar(vec_chw, C, H, W):
    img = vec_chw.reshape(C, H, W).transpose(1, 2, 0)
    flat = img.reshape(-1, 1)
    return ImageStar.from_bounds(flat, flat, height=H, width=W,
                                 num_channels=C)


def _torch_hwc(layer, vec_chw, C, H, W):
    with torch.no_grad():
        y = layer(torch.tensor(vec_chw, dtype=torch.float32)
                  .reshape(1, C, H, W)).numpy()[0]
    return y.transpose(1, 2, 0).flatten()


class TestConvTranspose2dStar:
    @pytest.mark.parametrize("kwargs", [
        dict(kernel_size=3),
        dict(kernel_size=4, stride=2, padding=1),
        dict(kernel_size=3, stride=2, output_padding=1),
        dict(kernel_size=3, stride=1, padding=1, dilation=2),
    ])
    def test_degenerate_matches_torch(self, kwargs):
        torch.manual_seed(0)
        C, H, W = 3, 5, 5
        layer = nn.ConvTranspose2d(C, 2, **kwargs)
        vec = np.arange(C * H * W, dtype=np.float64) / 10.0

        out = reach_layer(layer, [_point_imagestar(vec, C, H, W)],
                          'approx')[0]
        lo, hi = out.get_ranges()
        lo = np.asarray(lo).flatten()
        hi = np.asarray(hi).flatten()
        expected = _torch_hwc(layer, vec, C, H, W)
        np.testing.assert_allclose(lo, expected, atol=1e-5)
        np.testing.assert_allclose(hi, expected, atol=1e-5)

    def test_containment_over_box(self):
        torch.manual_seed(1)
        C, H, W = 2, 4, 4
        layer = nn.ConvTranspose2d(C, 3, 4, stride=2, padding=1)
        center = np.arange(C * H * W, dtype=np.float64) / 8.0
        lb, ub = center - 0.1, center + 0.1

        img_lb = lb.reshape(C, H, W).transpose(1, 2, 0).reshape(-1, 1)
        img_ub = ub.reshape(C, H, W).transpose(1, 2, 0).reshape(-1, 1)
        s = ImageStar.from_bounds(img_lb, img_ub, height=H, width=W,
                                  num_channels=C)
        out = reach_layer(layer, [s], 'approx')[0]
        lo, hi = out.get_ranges()
        lo = np.asarray(lo).flatten()
        hi = np.asarray(hi).flatten()

        rng = np.random.default_rng(5)
        for _ in range(100):
            x = rng.uniform(lb, ub)
            y = _torch_hwc(layer, x, C, H, W)
            assert np.all(y >= lo - 1e-5) and np.all(y <= hi + 1e-5)

    def test_flat_star_raises(self):
        layer = nn.ConvTranspose2d(1, 1, 3)
        s = Star.from_bounds(np.zeros(9), np.ones(9))
        with pytest.raises(NotImplementedError, match="reachability not implemented"):
            reach_layer(layer, [s], 'approx')


class TestConvTranspose2dZono:
    def test_degenerate_matches_torch(self):
        torch.manual_seed(2)
        C, H, W = 2, 3, 3
        layer = nn.ConvTranspose2d(C, 2, 3, stride=2)
        vec = np.arange(C * H * W, dtype=np.float64) / 5.0
        img = vec.reshape(C, H, W).transpose(1, 2, 0).reshape(-1, 1)
        z = ImageZono(img, np.zeros((C * H * W, 0)), H, W, C)
        out = reach_layer(layer, [z], 'approx')[0]
        lo, hi = out.get_ranges()
        expected = _torch_hwc(layer, vec, C, H, W)
        np.testing.assert_allclose(np.asarray(lo).flatten(), expected,
                                   atol=1e-5)
        np.testing.assert_allclose(np.asarray(hi).flatten(), expected,
                                   atol=1e-5)


# --------------------------------------------------------------------------- #
# Refusals of the two rules on a direct call                                    #
# --------------------------------------------------------------------------- #
_CHW = (2, 3, 5)


def _image(kind):
    """A box image set over the (2, 3, 5) input, stored (3, 5, 2)."""
    C, H, W = _CHW
    lo = np.arange(C * H * W, dtype=np.float64).reshape(H, W, C) / 8.0
    if kind == "ImageStar":
        return ImageStar.from_bounds(lo, lo + 0.25, height=H, width=W,
                                     num_channels=C)
    return ImageZono.from_bounds(lo, lo + 0.25, height=H, width=W,
                                 num_channels=C)


def _rule(kind):
    return (conv_transpose2d_star_exact if kind == "ImageStar"
            else conv_transpose2d_zono_exact)


@pytest.mark.parametrize("rule,flat", [
    pytest.param(conv_transpose2d_star_exact, Star, id="star-rule-on-Star"),
    pytest.param(conv_transpose2d_zono_exact, Zono, id="zono-rule-on-Zono")])
def test_rule_on_a_set_of_another_class_raises_unsupported_error(rule, flat):
    """API unit test. A flat set handed straight to a rule, past the
    entry: it carries no image shape, so no rule of this layer reads it, and
    the refusal is the one of a combination without a rule."""
    layer = nn.ConvTranspose2d(2, 3, 2)
    s = flat.from_bounds(np.zeros(30), np.ones(30))
    with pytest.raises(UnsupportedError, match="ConvTranspose2d"):
        rule(layer, [s], NodeInputs(), RuleOptions())


def _layer(kwargs, padding_mode=None):
    weight_channels = kwargs.pop("weight_channels", None)
    with warnings.catch_warnings():
        # torch warns that a kernel of size 0 has no weights to initialize.
        warnings.simplefilter("ignore")
        layer = nn.ConvTranspose2d(kwargs.pop("in_channels", 2), 3, **kwargs)
    if padding_mode is not None:
        layer.padding_mode = padding_mode
    if weight_channels is not None:
        layer.weight = nn.Parameter(torch.zeros(
            (weight_channels,) + tuple(layer.weight.shape[1:])))
    return layer


# id: (keyword arguments of nn.ConvTranspose2d, a padding mode set after
# construction); weight_channels replaces the weight by one for another
# number of input channels. torch refuses each layer on a (1, 2, 3, 5)
# tensor.
_REFUSED_LAYERS = {
    "output-padding-not-below-stride": (
        dict(kernel_size=2, stride=2, output_padding=2), None),
    "output-padding-not-below-dilation": (
        dict(kernel_size=2, stride=1, dilation=2, output_padding=2), None),
    "reflect-padding-mode": (dict(kernel_size=2), "reflect"),
    "padding-leaves-no-output-height": (dict(kernel_size=2, padding=(2, 0)),
                                        None),
    "negative-padding": (dict(kernel_size=2, padding=-1), None),
    "zero-stride": (dict(kernel_size=2, stride=0), None),
    "zero-dilation": (dict(kernel_size=2, dilation=0), None),
    "zero-kernel": (dict(kernel_size=0), None),
    "negative-output-padding": (dict(kernel_size=2, stride=2,
                                     output_padding=(-1, 0)), None),
    "wrong-channel-count": (dict(in_channels=3, kernel_size=2), None),
    "weight-of-another-channel-count": (
        dict(kernel_size=2, weight_channels=3), None),
}


@pytest.mark.parametrize("case,kind", [
    pytest.param(case, kind, id=f"{case}-{kind}")
    for case in _REFUSED_LAYERS
    for kind in (["ImageStar", "ImageZono"]
                 if case.startswith(("output-padding", "reflect"))
                 else ["ImageStar"])])
def test_layer_torch_cannot_apply_raises_model_error(case, kind):
    """API unit test. A layer that torch refuses on the image the set
    stands for raises ModelError before any torch call, with a message that
    names the layer and the image's channels, height and width; one case per
    check of the rule."""
    kwargs, padding_mode = _REFUSED_LAYERS[case]
    layer = _layer(dict(kwargs), padding_mode)
    try:
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            layer(torch.zeros((1,) + _CHW))
    except (RuntimeError, ValueError, IndexError):
        pass
    else:
        pytest.fail(f"test setup: torch answers for {layer}")
    with pytest.raises(ModelError,
                       match=r"ConvTranspose2d.*2 channels, height 3 and width 5"):
        _rule(kind)(layer, [_image(kind)], NodeInputs(), RuleOptions())


@pytest.mark.parametrize("size", [
    pytest.param([8, 12], id="above-the-largest-height"),
    pytest.param([6, 10], id="below-the-smallest-width"),
    pytest.param([7, 12, 3], id="three-entries")])
@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_output_size_torch_refuses_raises_model_error(kind, size):
    """API unit test. A ConvTranspose2d with a (2, 3) kernel and stride 2
    on a (2, 3, 5) image reaches the sizes 6 to 7 by 11 to 12; an
    output_size outside that range, or with neither two nor four entries,
    raises ModelError, where torch raises ValueError."""
    layer = nn.ConvTranspose2d(2, 3, (2, 3), stride=2)
    with pytest.raises(ValueError):
        with torch.no_grad():
            layer(torch.zeros((1,) + _CHW), output_size=size)
    with pytest.raises(ModelError, match="output_size"):
        _rule(kind)(layer, [_image(kind)],
                    NodeInputs(arguments={"output_size": size}), RuleOptions())


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_rule_whose_result_overflows_raises_value_error(kind):
    """API unit test. A 2 x 2 image of one channel whose center is 1e308,
    with one generator of ones, through a ConvTranspose2d(1, 1, 2) without
    bias whose weights are 2: every output entry holds a product 2e308,
    which overflows in float64. The rule raises ValueError itself (not its
    subclass ModelError: the set, not the layer, is the cause) and returns
    no set with an entry that is not finite."""
    layer = nn.ConvTranspose2d(1, 1, 2, bias=False)
    with torch.no_grad():
        layer.weight.fill_(2.0)
    center = np.full((2, 2, 1), 1e308)
    if kind == "ImageStar":
        V = np.concatenate([center[..., None], np.ones((2, 2, 1, 1))], axis=3)
        s = ImageStar(V, np.zeros((0, 1)), np.zeros((0, 1)), -np.ones((1, 1)),
                      np.ones((1, 1)), height=2, width=2, num_channels=1)
    else:
        s = ImageZono(center.reshape(-1, 1), np.ones((4, 1)), 2, 2, 1)
    with pytest.raises(ValueError, match="overflows") as raised:
        _rule(kind)(layer, [s], NodeInputs(), RuleOptions())
    assert raised.type is ValueError
