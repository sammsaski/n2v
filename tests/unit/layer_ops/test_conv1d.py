"""Unit tests of the API of the Conv1d rules: what they refuse and with
which error, and how they read the tracked shape of their input.

A Conv1d takes a tensor of (batch, channel, length). A flat set stands for
one such signal in its row-major (channel, length) order. An image set
stands for a (1, C, H, W) tensor, which torch refuses to hand to a Conv1d.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.errors import ModelError, UnsupportedError
from n2v.nn.layer_ops.conv1d_reach import (conv1d_box_approx, conv1d_star_exact,
                                           conv1d_zono_exact)
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Hexatope, ImageStar, ImageZono, Octatope, Star, Zono

_RULES = (conv1d_star_exact, conv1d_zono_exact, conv1d_box_approx)

# An image of (height, width, channels) = (3, 4, 2): 24 entries.
_IMAGE = (3, 4, 2)


def _image_set(kind):
    lo = np.linspace(-1.0, 0.5, 24).reshape(_IMAGE)
    hi = lo + np.linspace(0.25, 1.0, 24).reshape(_IMAGE)
    cls = ImageStar if kind == "ImageStar" else ImageZono
    return cls.from_bounds(lo, hi, shape=_IMAGE)


_LAYERS = {
    "Conv1d(2,2,k=3,pad=1)": lambda: nn.Conv1d(2, 2, 3, padding=1),
    "Conv1d(2,3,k=2,pad=1)": lambda: nn.Conv1d(2, 3, 2, padding=1),
}


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("name", sorted(_LAYERS))
def test_conv1d_on_an_image_set_is_refused_by_reach_layer(name, kind):
    """Unit test of an API (a refusal). An image set reaches no Conv1d rule:
    reach_layer refuses with a NotImplementedError (an UnsupportedError is
    one), never with a ValueError from the arithmetic and never with a set.
    Catches a rule that answers an image set (an ImageStar labeled with the
    input's shape, a flat Zono of the stored order) and a refusal by
    accident."""
    with pytest.raises(NotImplementedError):
        reach_layer(_LAYERS[name](), [_image_set(kind)], "approx")


@pytest.mark.parametrize("rule", _RULES, ids=lambda rule: rule.__name__)
@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("name", sorted(_LAYERS))
def test_conv1d_rule_called_on_an_image_set_raises_unsupported_error(name, kind, rule):
    """Unit test of an API (a refusal). Each Conv1d rule, called directly
    with an image set, raises UnsupportedError. Catches a rule that answers
    an image set, and a refusal of another error type."""
    with pytest.raises(UnsupportedError):
        rule(_LAYERS[name](), [_image_set(kind)], NodeInputs(), RuleOptions())


class _StockConvolutionConv1d(nn.Conv1d):
    """A Conv1d whose class replaces _conv_forward by a call of the stock
    one."""

    def _conv_forward(self, x, weight, bias):
        return super()._conv_forward(x, weight, bias)


class _InheritedConvolutionConv1d(_StockConvolutionConv1d):
    """A Conv1d whose class inherits the replaced _conv_forward of its
    parent and defines none of its own."""


def _layer_replacing_the_convolution(where):
    """Conv1d(2, 3, 3, padding=1) whose class, parent class or instance
    (`where`) replaces _conv_forward by a call of the stock one."""
    if where == "class":
        return _StockConvolutionConv1d(2, 3, 3, padding=1)
    if where == "inherited":
        return _InheritedConvolutionConv1d(2, 3, 3, padding=1)
    layer = nn.Conv1d(2, 3, 3, padding=1)
    stock = layer._conv_forward
    layer._conv_forward = lambda x, weight, bias: stock(x, weight, bias)
    return layer


@pytest.mark.parametrize("rule", _RULES, ids=lambda rule: rule.__name__)
@pytest.mark.parametrize("where", ["class", "inherited", "instance"])
def test_conv1d_rule_refuses_a_layer_that_replaces_its_convolution(where, rule):
    """Unit test of an API (a refusal). A Conv1d whose class or instance
    replaces _conv_forward, or whose class inherits a replaced one from its
    parent, is refused by each rule, called directly, with UnsupportedError,
    even when the replacement calls the stock convolution: the rounding
    bound of the rules describes the convolution of nn.Conv1d only. Catches
    a rule that maps such a layer by another path, a check that looks at the
    class alone, and a check that reads only the class's own attributes, not
    the inherited ones."""
    layer = _layer_replacing_the_convolution(where)
    with pytest.raises(UnsupportedError):
        rule(layer, [_flat_set(rule)], NodeInputs(), RuleOptions())


@pytest.mark.parametrize("rule", _RULES, ids=lambda rule: rule.__name__)
@pytest.mark.parametrize("kind", ["Hexatope", "Octatope"])
def test_conv1d_rule_called_on_a_set_type_without_a_rule_raises_unsupported_error(kind, rule):
    """Unit test of an API (a refusal). No Conv1d rule takes a Hexatope or an
    Octatope; each rule, called directly with one, raises UnsupportedError.
    Catches a rule that maps such a set by the matrix of the layer, whose
    entries are rounded weight sums where the padding copies an entry."""
    lo = np.linspace(-1.0, 0.5, 24)
    cls = Hexatope if kind == "Hexatope" else Octatope
    with pytest.raises(UnsupportedError):
        rule(nn.Conv1d(2, 3, 3, padding=1), [cls.from_bounds(lo, lo + 0.5)], NodeInputs(),
             RuleOptions())


def _flat_set(rule, n=24):
    """A flat set of n entries of the type that `rule` takes."""
    lo = np.linspace(-1.0, 0.5, n)
    hi = lo + np.linspace(0.25, 1.0, n)
    if rule is conv1d_box_approx:
        return Box(lo, hi)
    cls = Star if rule is conv1d_star_exact else Zono
    return cls.from_bounds(lo.reshape(-1, 1), hi.reshape(-1, 1))


def _arrays(s):
    if isinstance(s, Box):
        return [s.lb, s.ub]
    if isinstance(s, Zono):
        return [s.center.reshape(-1, 1), s.generators, s.rounding_radius]
    return [s.V, s.C, s.d, s.predicate_lb, s.predicate_ub, s.rounding_radius]


@pytest.mark.parametrize("rule", _RULES, ids=lambda rule: rule.__name__)
@pytest.mark.parametrize("shape,error", [
    ((1, 2, 3, 4), ModelError),        # rank 4: torch refuses
    ((1, 1, 2, 12), ModelError),       # rank 4 whose last two axes fit the layer
    ((24,), ModelError),               # rank 1
    ((1, 3, 8), ModelError),           # 3 channels for a layer of 2: torch refuses
    ((1, 2, 10), ModelError),          # 20 entries for a set of 24
    ((2, 2, 6), UnsupportedError),     # a batch of two: a set is one sample
], ids=["rank-four", "rank-four-fitting", "rank-one", "channels", "size", "batch-of-two"])
def test_conv1d_rule_refuses_a_tracked_shape_it_cannot_take(shape, error, rule):
    """Unit test of an API (a refusal). The tracked shape of the input
    (node.shapes[0]) says which tensor the flat set stands for; a rule takes
    (1, in_channels, L) and the unbatched (in_channels, L), each with
    in_channels * L entries, and refuses every other shape. Catches a rule
    that ignores the shape, that checks only the rank, only the rank and the
    batch, or not the entry count."""
    layer = nn.Conv1d(2, 3, 3, padding=1)
    with pytest.raises(error):
        rule(layer, [_flat_set(rule)], NodeInputs(shapes=(shape,)), RuleOptions())


@pytest.mark.parametrize("rule", _RULES, ids=lambda rule: rule.__name__)
def test_conv1d_rule_on_the_shape_of_one_signal_answers_as_without_a_shape(rule):
    """Unit test of an API (a shape). With the tracked shape (1, 2, 12) the
    rule returns, to the bit, what it returns without a shape. Catches a
    rule that refuses every shape, or reads the length from the shape
    wrongly."""
    layer = nn.Conv1d(2, 3, 3, padding=1)
    s = _flat_set(rule)
    (with_shape,) = rule(layer, [s], NodeInputs(shapes=((1, 2, 12),)), RuleOptions())
    (without,) = rule(layer, [s], NodeInputs(), RuleOptions())
    for a, b in zip(_arrays(with_shape), _arrays(without)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("rule", _RULES, ids=lambda rule: rule.__name__)
def test_conv1d_rule_refuses_a_weight_that_is_not_finite(rule):
    """Unit test of an API (a refusal). A Conv1d with an infinite weight is
    refused by each rule with a ValueError that names the weight, on a Star,
    a Zono and a Box alike. Catches a rule that lets such a weight through:
    the Box rule then answers with infinite ends, and the Star and Zono
    rules fail later on the overflow of their image."""
    layer = nn.Conv1d(2, 3, 3, padding=1)
    with torch.no_grad():
        layer.weight[1, 0, 2] = float("inf")
    with pytest.raises(ValueError, match="weight"):
        rule(layer, [_flat_set(rule)], NodeInputs(), RuleOptions())


@pytest.mark.parametrize("rule", _RULES, ids=lambda rule: rule.__name__)
@pytest.mark.parametrize("layer,n", [
    (lambda: nn.Conv1d(2, 3, 5), 6),                                   # length 3, window 5
    (lambda: nn.Conv1d(2, 3, 3, padding=1), 0),                        # length 0
    (lambda: nn.Conv1d(2, 3, 3, padding=2, padding_mode="reflect"), 4),  # reflect pad 2 on length 2
], ids=["shorter-than-the-window", "empty", "reflect-wider-than-the-signal"])
def test_conv1d_rule_refuses_a_signal_torch_does_not_convolve(layer, n, rule):
    """Unit test of an API (a refusal). A signal that torch does not
    convolve (shorter than the window, of length 0, or narrower than the
    reflect padding) is refused with ModelError, as the layer does not apply
    to it. Catches a rule that lets torch's RuntimeError escape, and one
    that answers such a signal."""
    with pytest.raises(ModelError):
        rule(layer(), [_flat_set(rule, n)], NodeInputs(), RuleOptions())
