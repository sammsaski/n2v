"""Tests for OnnxCast dispatch: a cast to float32 or float64 is the identity,
and a cast to any other type is refused."""

import pytest

from n2v.errors import UnsupportedError
from n2v.nn.layer_ops.dispatcher import reach_layer

# Import OnnxCast (skip tests if onnx2torch not installed)
try:
    from onnx2torch.node_converters.cast import OnnxCast
    from onnx import TensorProto
except ImportError:
    OnnxCast = None
    TensorProto = None

pytestmark = pytest.mark.skipif(OnnxCast is None, reason="onnx2torch not installed")


class TestOnnxCastPassthrough:
    """OnnxCast to float32 or float64 is the identity for all set types."""

    def test_cast_star(self, simple_star):
        layer = OnnxCast(int(TensorProto.FLOAT))
        result = reach_layer(layer, [simple_star], method='exact')
        assert len(result) == 1
        assert result[0] is simple_star

    def test_cast_zono(self, simple_zono):
        layer = OnnxCast(int(TensorProto.FLOAT))
        result = reach_layer(layer, [simple_zono], method='approx')
        assert len(result) == 1
        assert result[0] is simple_zono

    def test_cast_box(self, simple_box):
        layer = OnnxCast(int(TensorProto.FLOAT))
        result = reach_layer(layer, [simple_box], method='approx')
        assert len(result) == 1
        assert result[0] is simple_box

    def test_cast_hexatope(self, simple_hexatope):
        layer = OnnxCast(int(TensorProto.FLOAT))
        result = reach_layer(layer, [simple_hexatope], method='approx')
        assert len(result) == 1
        assert result[0] is simple_hexatope

    def test_cast_octatope(self, simple_octatope):
        layer = OnnxCast(int(TensorProto.DOUBLE))
        result = reach_layer(layer, [simple_octatope], method='approx')
        assert len(result) == 1
        assert result[0] is simple_octatope

    def test_cast_image_star(self, simple_image_star):
        layer = OnnxCast(int(TensorProto.FLOAT))
        result = reach_layer(layer, [simple_image_star], method='exact')
        assert len(result) == 1
        assert result[0] is simple_image_star

    def test_cast_image_zono(self, simple_image_zono):
        layer = OnnxCast(int(TensorProto.FLOAT))
        result = reach_layer(layer, [simple_image_zono], method='approx')
        assert len(result) == 1
        assert result[0] is simple_image_zono


@pytest.mark.parametrize("fixture,target", [
    ("simple_star", "INT64"), ("simple_image_star", "FLOAT16"),
    ("simple_zono", "COMPLEX64"), ("simple_image_zono", "UINT8"),
    ("simple_box", "INT32"), ("simple_hexatope", "INT8"),
    ("simple_octatope", "INT16")])
def test_a_cast_that_changes_the_values_is_refused(request, fixture, target):
    """Unit test of the API (a refusal): a cast to a type other than float32
    and float64 rounds, truncates or saturates the values, so every Cast rule
    refuses it with UnsupportedError naming the target type. (A cast to bool
    is a comparison: tests/soundness/test_soundness_comparisons.py.) One set type per
    rule, with a different target each."""
    layer = OnnxCast(int(getattr(TensorProto, target)))
    with pytest.raises(UnsupportedError, match=str(layer.torch_dtype)):
        reach_layer(layer, [request.getfixturevalue(fixture)], method='approx')
