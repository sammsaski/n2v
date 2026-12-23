"""Tests for OnnxTranspose dispatch on FLAT sets.

A flat set carries no tensor shape of its own. Without the tracked shape of
its node, neither the rank of the tensor nor the length of its first axis is
known, so every perm is refused; with the shape, a perm that is not a
permutation of its axes is refused. Full axis-permutation semantics (with
layout pins against torch.permute) are covered for ImageStar/ImageZono in
test_transpose_imagestar.py, and for flat sets with a tracked shape in
tests/soundness/test_soundness_transpose.py.
"""

import numpy as np
import pytest

from n2v.errors import UnsupportedError
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.rule import NodeInputs
from n2v.sets import Box, Star, Zono

try:
    from onnx2torch.node_converters.transpose import OnnxTranspose
except ImportError:
    OnnxTranspose = None

pytestmark = pytest.mark.skipif(OnnxTranspose is None, reason="onnx2torch not installed")


class TestOnnxTransposeStar:
    def test_identity_permutation_without_a_shape_is_refused(self, simple_star):
        layer = OnnxTranspose(perm=[0, 1, 2])
        with pytest.raises(UnsupportedError):
            reach_layer(layer, [simple_star], method='exact')

    def test_batch_axis_move_without_a_shape_is_refused(self, simple_star):
        """(1, N) -> (N, 1) leaves the entries in place only if the first
        axis has length 1, which a flat set does not say."""
        layer = OnnxTranspose(perm=[1, 0])
        with pytest.raises(UnsupportedError):
            reach_layer(layer, [simple_star], method='exact')

    def test_data_reordering_perm_raises(self, simple_star):
        layer = OnnxTranspose(perm=[0, 2, 1])
        with pytest.raises(NotImplementedError):
            reach_layer(layer, [simple_star], method='exact')


class TestOnnxTransposeZono:
    def test_identity_permutation_without_a_shape_is_refused(self, simple_zono):
        layer = OnnxTranspose(perm=[0, 1, 2])
        with pytest.raises(UnsupportedError):
            reach_layer(layer, [simple_zono], method='approx')

    def test_data_reordering_perm_raises(self, simple_zono):
        layer = OnnxTranspose(perm=[2, 1, 0])
        with pytest.raises(NotImplementedError):
            reach_layer(layer, [simple_zono], method='approx')


class TestOnnxTransposeBox:
    def test_identity_permutation_without_a_shape_is_refused(self):
        box = Box(
            np.array([[1.0], [2.0], [3.0]]),
            np.array([[4.0], [5.0], [6.0]])
        )
        layer = OnnxTranspose(perm=[0, 1, 2])
        with pytest.raises(UnsupportedError):
            reach_layer(layer, [box], method='approx')

    def test_data_reordering_perm_raises(self):
        box = Box(
            np.array([[1.0], [2.0], [3.0]]),
            np.array([[4.0], [5.0], [6.0]])
        )
        layer = OnnxTranspose(perm=[2, 0, 1])
        with pytest.raises(NotImplementedError):
            reach_layer(layer, [box], method='approx')


@pytest.mark.parametrize("perm", [[0], [], [0, 1, 2], [1, 1], [-1, 0]],
                         ids=["rank1", "empty", "rank3", "repeated", "negative"])
@pytest.mark.parametrize("fixture", ["simple_star", "simple_zono", "simple_box"])
def test_a_perm_that_is_not_a_permutation_of_the_tracked_axes_is_refused(
        request, fixture, perm):
    """Unit test of the API (a refusal): with the shape (1, 3) of the input
    tracked, a perm whose length is not the rank 2, that names an axis
    twice, or that names an axis by a negative number, is rejected by
    onnxruntime, so the rule refuses it with UnsupportedError naming the
    perm."""
    with pytest.raises(UnsupportedError, match=r"perm"):
        reach_layer(OnnxTranspose(perm=perm), [request.getfixturevalue(fixture)],
                    method='approx', node=NodeInputs(shapes=((1, 3),)))


@pytest.mark.parametrize("shape", [(1, 2), (2, 2)], ids=["fewer", "more"])
def test_a_tracked_shape_of_another_size_is_refused(simple_star, shape):
    """Unit test of the API (a refusal): a tracked shape whose number of
    entries is not the set's (3 here) cannot say where an entry goes, so the
    rule raises ValueError instead of returning a set of another size."""
    with pytest.raises(ValueError, match="entries"):
        reach_layer(OnnxTranspose(perm=[1, 0]), [simple_star], method='approx',
                    node=NodeInputs(shapes=(shape,)))


@pytest.mark.parametrize("make", [
    lambda: Star.from_bounds(np.zeros(0), np.zeros(0)),
    lambda: Zono.from_bounds(np.zeros(0), np.zeros(0)),
    lambda: Box(np.zeros((0, 1)), np.zeros((0, 1)))], ids=["Star", "Zono", "Box"])
def test_a_flat_set_of_dimension_zero_is_answered_without_a_shape(make):
    """Unit test of the API (a shape): a set of dimension 0 has no entries to
    reorder, so it is answered with a set of dimension 0 of its own type,
    not refused, whatever the perm."""
    s = make()
    result = reach_layer(OnnxTranspose(perm=[0, 2, 1]), [s], method='approx')
    assert [(type(r), r.dim) for r in result] == [(type(s), 0)]
