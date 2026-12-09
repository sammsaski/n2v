"""Tests for ReduceMean / ReduceSum layer reachability."""

import numpy as np
import pytest

try:
    from onnx2torch.node_converters.reduce import (
        OnnxReduceStaticAxes,
        OnnxReduceSumStaticAxes,
    )
    HAS_ONNX2TORCH = True
except ImportError:
    HAS_ONNX2TORCH = False

from n2v.errors import ModelError, UnsupportedError
from n2v.sets import Star, Zono, Box
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.layers.reduce_max import (
    reduce_max_box_exact, reduce_max_star_exact, reduce_max_zono_exact)
from n2v.reachability.layers.reduce_mean import reduce_mean_star_exact
from n2v.reachability.layers.reduce_sum import reduce_sum_star_exact, reduce_sum_zono_exact
from n2v.reachability.rule import NodeInputs, RuleOptions


pytestmark = pytest.mark.skipif(
    not HAS_ONNX2TORCH, reason="onnx2torch not installed"
)


class TestReduceMeanStarAllDims:
    """Test ReduceMean over all feature dims for a flat Star."""

    def test_reducemean_star_all_dims(self):
        """ReduceMean over axis [1] (ONNX, with batch dim) -> scalar Star.
        Center of output should be mean of input centers."""
        lb = np.array([0.0, 2.0, 4.0, 6.0])
        ub = np.array([1.0, 3.0, 5.0, 7.0])
        star = Star.from_bounds(lb, ub)

        # ONNX axis [1] = feature dim after batch dim of the (1, 4) tensor
        layer = OnnxReduceStaticAxes('ReduceMean', axes=[1], keepdims=0)
        result = reach_layer(layer, [star], 'approx', node=NodeInputs(shapes=((1, 4),)))

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, Star)
        assert out.dim == 1

        # Center should be mean of input centers
        input_center = (lb + ub) / 2.0
        expected_center = np.mean(input_center)
        assert np.allclose(out.V[0, 0], expected_center, atol=1e-10)


class TestReduceMeanStarKeepdims:
    """Test ReduceMean with keepdims=1."""

    def test_reducemean_star_keepdims(self):
        """ReduceMean with keepdims=1 -> output dim=1."""
        lb = np.array([0.0, 2.0, 4.0])
        ub = np.array([1.0, 3.0, 5.0])
        star = Star.from_bounds(lb, ub)

        layer = OnnxReduceStaticAxes('ReduceMean', axes=[1], keepdims=1)
        result = reach_layer(layer, [star], 'approx', node=NodeInputs(shapes=((1, 3),)))

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, Star)
        assert out.dim == 1


class TestReduceSumStar:
    """Test ReduceSum for a flat Star."""

    def test_reducesum_star(self):
        """ReduceSum over axis [1] -> scalar Star.
        Center should be sum of input centers."""
        lb = np.array([1.0, 2.0, 3.0])
        ub = np.array([2.0, 3.0, 4.0])
        star = Star.from_bounds(lb, ub)

        layer = OnnxReduceSumStaticAxes(axes=[1], keepdims=0)
        result = reach_layer(layer, [star], 'approx', node=NodeInputs(shapes=((1, 3),)))

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, Star)
        assert out.dim == 1

        # Center should be sum of input centers
        input_center = (lb + ub) / 2.0
        expected_center = np.sum(input_center)
        assert np.allclose(out.V[0, 0], expected_center, atol=1e-10)


class TestReduceMeanImageStarSpatial:
    """Test ReduceMean over spatial dims for an ImageStar."""

    def test_reducemean_imagestar_spatial(self):
        """ReduceMean over axes [2,3] (ONNX NCHW: H and W) -> like GlobalAvgPool.
        Output should be a flat Star with dim=channels."""
        h, w, c = 4, 4, 3
        lb = np.zeros((h, w, c))
        ub = np.ones((h, w, c))
        istar = ImageStar.from_bounds(lb, ub, height=h, width=w, num_channels=c)

        # ONNX axes [2, 3] = H, W in NCHW (after removing batch dim 0,
        # these become axes [1, 2] in CHW)
        layer = OnnxReduceStaticAxes('ReduceMean', axes=[2, 3], keepdims=0)
        result = reach_layer(layer, [istar], 'approx')

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, Star)
        assert out.dim == c  # channels remain


class TestReduceMeanZono:
    """Test ReduceMean for a flat Zono."""

    def test_reducemean_zono(self):
        """ReduceMean -> Zono dim=1, center = mean."""
        lb = np.array([0.0, 2.0, 4.0, 6.0])
        ub = np.array([1.0, 3.0, 5.0, 7.0])
        zono = Zono.from_bounds(lb, ub)

        layer = OnnxReduceStaticAxes('ReduceMean', axes=[1], keepdims=0)
        result = reach_layer(layer, [zono], 'approx', node=NodeInputs(shapes=((1, 4),)))

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, Zono)
        assert out.dim == 1

        # Center should be mean of input centers
        input_center = (lb + ub) / 2.0
        expected_center = np.mean(input_center)
        assert np.allclose(out.c[0, 0], expected_center, atol=1e-10)


class TestReduceMeanBox:
    """Test ReduceMean for a Box."""

    def test_reducemean_box(self):
        """ReduceMean -> Box dim=1, bounds = mean of bounds."""
        lb = np.array([[0.0], [2.0], [4.0], [6.0]])
        ub = np.array([[1.0], [3.0], [5.0], [7.0]])
        box = Box(lb, ub)

        layer = OnnxReduceStaticAxes('ReduceMean', axes=[1], keepdims=0)
        result = reach_layer(layer, [box], 'approx', node=NodeInputs(shapes=((1, 4),)))

        assert len(result) == 1
        out = result[0]
        assert isinstance(out, Box)
        assert out.dim == 1

        # Bounds should be mean of original bounds
        assert np.allclose(out.lb[0, 0], np.mean(lb), atol=1e-10)
        assert np.allclose(out.ub[0, 0], np.mean(ub), atol=1e-10)


# --------------------------------------------------------------------------- #
# API unit tests: the refusals of the rules, called directly                  #
# --------------------------------------------------------------------------- #


def _image_pair(h=3, w=4, c=3):
    lb = np.arange(h * w * c, dtype=np.float64).reshape(h, w, c) / 8.0
    return (ImageStar.from_bounds(lb, lb + 0.5, height=h, width=w, num_channels=c),
            ImageZono.from_bounds(lb, lb + 0.5, height=h, width=w, num_channels=c))


@pytest.mark.parametrize("axes", [[4], [-5], [1, 4]])
def test_an_axis_outside_the_image_tensor_raises_model_error(axes):
    """API unit test: an axis outside the rank-4 tensor of an image set is a
    model that contradicts itself (ONNX rejects it), so the rule raises
    ModelError, for an ImageStar and an ImageZono."""
    for s in _image_pair():
        with pytest.raises(ModelError):
            reach_layer(OnnxReduceStaticAxes('ReduceMean', axes=axes, keepdims=1), [s], 'approx')


def test_a_flat_set_without_its_shape_gets_one_refusal_in_every_rule():
    """API unit test: ReduceMax over axis -1 of a flat Star, a flat Zono and a
    Box, each rule called directly with no tensor shape: the three rules
    refuse with UnsupportedError and the same message."""
    lb, ub = np.zeros(4), np.ones(4)
    layer = OnnxReduceStaticAxes('ReduceMax', axes=[-1], keepdims=0)
    messages = []
    for rule, s in ((reduce_max_star_exact, Star.from_bounds(lb, ub)),
                    (reduce_max_zono_exact, Zono.from_bounds(lb, ub)),
                    (reduce_max_box_exact, Box(lb, ub))):
        with pytest.raises(UnsupportedError) as caught:
            rule(layer, [s], NodeInputs(), RuleOptions())
        messages.append(str(caught.value).replace(type(s).__name__, 'SET'))
    assert len(set(messages)) == 1, messages


def test_a_rule_refuses_a_layer_of_another_reduction():
    """API unit test: the ReduceMean rule called with a ReduceSum layer
    refuses with UnsupportedError instead of averaging."""
    star = Star.from_bounds(np.zeros(4), np.ones(4))
    with pytest.raises(UnsupportedError):
        reduce_mean_star_exact(OnnxReduceSumStaticAxes(axes=[1], keepdims=0), [star],
                               NodeInputs(shapes=((1, 4),)), RuleOptions())


def test_a_flat_set_with_a_size_one_axis_for_reduce_max():
    """API unit test: with the tensor shape given, ReduceMax over an axis of
    size 1 of a flat set returns the input set itself, and over an axis of
    size 3 it is refused with UnsupportedError."""
    star = Star.from_bounds(np.zeros(12), np.ones(12))
    node = NodeInputs(shapes=((1, 3, 4),))
    out = reduce_max_star_exact(OnnxReduceStaticAxes('ReduceMax', axes=[0], keepdims=0), [star],
                                node, RuleOptions())
    assert len(out) == 1 and out[0] is star
    with pytest.raises(UnsupportedError):
        reduce_max_star_exact(OnnxReduceStaticAxes('ReduceMax', axes=[1], keepdims=0), [star],
                              node, RuleOptions())


@pytest.mark.parametrize("shape", [(3, 3, 4), (2, 3, 3, 4), (1, 3, 3, 4, 1)])
def test_an_image_set_whose_tensor_is_not_batch_one_is_refused(shape):
    """API unit test: an image set stands for a (1, C, H, W) tensor. A
    tracked shape without the batch axis, with a batch of 2 or of another
    rank is refused with UnsupportedError; the shape (1, C, H, W) of the set
    is answered."""
    star, zono = _image_pair()
    layer = OnnxReduceSumStaticAxes(axes=[1], keepdims=0)
    for rule, s in ((reduce_sum_star_exact, star), (reduce_sum_zono_exact, zono)):
        with pytest.raises(UnsupportedError):
            rule(layer, [s], NodeInputs(shapes=(shape,)), RuleOptions())
        out = rule(layer, [s], NodeInputs(shapes=((1, 3, 3, 4),)), RuleOptions())
        assert out[0].dim == 12


def test_an_image_set_whose_tracked_shape_contradicts_it_raises_model_error():
    """API unit test: a tracked shape (1, C, H, W) whose sizes are not those
    of the image set contradicts the set: ModelError."""
    star, zono = _image_pair()
    layer = OnnxReduceSumStaticAxes(axes=[1], keepdims=0)
    for rule, s in ((reduce_sum_star_exact, star), (reduce_sum_zono_exact, zono)):
        with pytest.raises(ModelError):
            rule(layer, [s], NodeInputs(shapes=((1, 3, 4, 3),)), RuleOptions())


@pytest.mark.filterwarnings("ignore:overflow encountered in reduce:RuntimeWarning")
def test_a_reduction_of_an_image_set_that_overflows_is_refused():
    """API unit test: ReduceSum over the two channels of a pixel whose
    channels are both 1.5e308 overflows float64; the rules of an ImageStar
    and of an ImageZono refuse it with ValueError instead of returning a set
    with an infinite entry. numpy warns of the overflow in its sum before
    the rule refuses; the test ignores that warning and pins the refusal."""
    lb = np.full((1, 1, 2), 1.5e308)
    layer = OnnxReduceSumStaticAxes(axes=[1], keepdims=0)
    for rule, image_set in ((reduce_sum_star_exact, ImageStar), (reduce_sum_zono_exact, ImageZono)):
        s = image_set.from_bounds(lb, lb, height=1, width=1, num_channels=2)
        with pytest.raises(ValueError):
            rule(layer, [s], NodeInputs(), RuleOptions())


def test_a_flat_set_whose_tracked_shape_does_not_fit_raises_model_error():
    """API unit test: a tracked shape with another number of entries than
    the flat set contradicts the set: ModelError."""
    star = Star.from_bounds(np.zeros(10), np.ones(10))
    with pytest.raises(ModelError):
        reduce_sum_star_exact(OnnxReduceSumStaticAxes(axes=[1], keepdims=0), [star],
                              NodeInputs(shapes=((1, 3, 4),)), RuleOptions())
