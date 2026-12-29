"""Nodes of an ONNX file that load_onnx writes in another form.

Each file holds a node whose own form has no converter or no rule, or a
loose one. `n2v/utils/onnx_rewrites.py` writes it as other nodes of the same
function. The oracle is onnxruntime on the file as it was saved: for the
loaded module at points, and for the bounds of the reach set at points of the
box.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

import n2v
from n2v.errors import UnsupportedError
from n2v.sets import ImageStar, Star
from n2v.utils.model_loader import load_onnx
from n2v.utils.onnx_rewrites import spell_out
from tests.cell_support import replay_onnx, save_onnx


def _node(op, *inputs, **attributes):
    return helper.make_node(op, list(inputs), ["Y"], **attributes)


def _ints(*values):
    return np.array(values, dtype=np.int64)


def _kernel(*shape):
    return np.random.default_rng(3).normal(size=shape).astype(np.float32)


def _conv(size, out, kernel, auto="SAME_UPPER", strides=(1, 1)):
    return (_node("Conv", "X", "w", auto_pad=auto, strides=strides),
            (1, 2, *size), (1, 3, *out), {"w": _kernel(3, 2, *kernel)})


def _pool(size, out, kernel, auto="SAME_UPPER", strides=(1, 1), **more):
    return _node("MaxPool", "X", auto_pad=auto, kernel_shape=kernel, strides=strides, **more), \
        (1, 2, *size), (1, 2, *out), {}


# (node, input shape, output shape, initializers), opset 13
_CASES = {
    "conv upper": _conv((4, 5), (4, 5), (3, 3)),
    "conv upper, even kernel": _conv((4, 5), (4, 5), (2, 4)),
    "conv lower, even kernel": _conv((4, 5), (4, 5), (2, 4), "SAME_LOWER"),
    "conv upper, stride": _conv((5, 6), (3, 2), (3, 2), strides=(2, 3)),
    "conv upper, stride above the kernel": _conv((5, 7), (2, 3), (1, 2), strides=(4, 3)),
    "conv valid": _conv((5, 6), (3, 5), (3, 2), "VALID"),
    "max pool upper": _pool((4, 5), (4, 5), (3, 3)),
    "max pool upper, stride": _pool((5, 5), (3, 3), (3, 3), strides=(2, 2)),
    "sum over every axis": (_node("ReduceSum", "X"), (1, 2, 3), (1, 1, 1), {}),
    "sum over every axis, the first of length 2": (_node("ReduceSum", "X"), (2, 3), (1, 1), {}),
    "sum over no axis": (_node("ReduceSum", "X", noop_with_empty_axes=1), (1, 2, 3), (1, 2, 3), {}),
    "sum with empty axes": (_node("ReduceSum", "X", "a"), (1, 4), (1, 1), {"a": _ints()}),
    "expand an axis": (_node("Expand", "X", "s"), (2, 1), (2, 3), {"s": _ints(2, 3)}),
    "expand by a one": (_node("Expand", "X", "s"), (1, 3), (1, 3), {"s": _ints(1, 1)}),
    "expand to more axes": (_node("Expand", "X", "s"), (1, 3), (2, 2, 3), {"s": _ints(2, 1, 3)}),
    "a square": (_node("Mul", "X", "X"), (1, 5), (1, 5), {}),
}


def _outputs(path, points, shape):
    return np.stack([np.asarray(y).ravel() for y in replay_onnx(path, points, shape)])


@pytest.mark.parametrize("name", list(_CASES))
@pytest.mark.parametrize("method", ["approx", "exact"])
def test_the_rewritten_node_is_the_function_of_the_file(tmp_path, name, method):
    node, in_shape, out_shape, inits = _CASES[name]
    path = save_onnx(tmp_path, [node], in_shape, out_shape, inits)
    size, rng = int(np.prod(in_shape)), np.random.default_rng(0)
    low = rng.uniform(-1.0, 0.5, size)
    # The exact rule of a pool splits at every window two entries can win.
    high = low + rng.uniform(0.0, 0.02 if "pool" in name and method == "exact" else 0.2, size)
    points = low + (high - low) * rng.uniform(size=(200, size))
    points[:100] = np.where(points[:100] > (low + high) / 2, high, low)
    want = _outputs(path, points, in_shape)

    model = load_onnx(path)
    if len(in_shape) == 4:
        box = ImageStar.from_bounds(*(e.reshape(in_shape[1:]).transpose(1, 2, 0) for e in (low, high)))
    else:
        box = Star.from_bounds(low.reshape(-1, 1), high.reshape(-1, 1))
    if name == "a square" and method == "exact":
        with pytest.raises(NotImplementedError):
            n2v.reach(model, box, method)
        return
    ends = []
    for s in n2v.reach(model, box, method):
        lo, hi = (np.asarray(e) for e in s.estimate_bounds())
        if isinstance(s, ImageStar):
            lo, hi = (e.reshape(s.height, s.width, s.num_channels).transpose(2, 0, 1) for e in (lo, hi))
        ends.append((lo.ravel(), hi.ravel()))
    lo, hi = np.min([e[0] for e in ends], axis=0), np.max([e[1] for e in ends], axis=0)
    assert lo.size == want.shape[1]
    assert np.all(lo - 1e-5 <= want.min(0)) and np.all(want.max(0) <= hi + 1e-5)
    if name == "a square":
        assert np.all(lo >= 0.0)
    elif "pool" not in name:                  # one linear map: the box of its values is exact
        width = high - low
        tight = np.stack([_outputs(path, [low + width * (np.arange(size) == i)], in_shape)[0]
                          for i in range(size)]) - _outputs(path, [low], in_shape)
        assert np.allclose(hi - lo, np.abs(tight).sum(0), atol=1e-5)


@pytest.mark.parametrize("node, inits", [
    (_node("Conv", "X", "w", auto_pad="SAME_UPPER", dilations=[2, 2]), {"w": _kernel(2, 2, 3, 3)}),
    (_node("Mul", "X", "c"), {"c": np.ones((1, 2, 4, 4), np.float32)}),
    (_node("ReduceSum", "X", "a"), {"a": _ints(1)}),
], ids=["a dilated kernel", "a product of two values", "a sum over one axis"])
def test_another_node_stays_as_it_is(node, inits):
    """onnxruntime does not run auto_pad with a dilation, so there is no
    oracle for its padding."""
    kinds = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2, 4, 4]) for name in "XY"]
    before = helper.make_model(helper.make_graph(
        [node], "g", kinds[:1], kinds[1:], [numpy_helper.from_array(a, name) for name, a in inits.items()]))
    after = helper.make_model(helper.make_graph([], "g", [], []))
    after.CopyFrom(before)
    assert spell_out(after) == before


@pytest.mark.parametrize("in_shape, attributes, value", [
    ((3,), {}, [3]), ((2, 3), {}, [2, 3]), ((1, 4, 2), {"start": 1}, [4, 2]), ((1, 4, 2), {"end": -1}, [1, 4])])
def test_a_shape_is_a_constant_output(tmp_path, in_shape, attributes, value):
    """The set of the output is the one point, for every input box."""
    path = save_onnx(tmp_path, [_node("Shape", "X", **attributes)], in_shape, (len(value),),
                     opset=15, out_type=TensorProto.INT64)
    model, size = load_onnx(path), int(np.prod(in_shape))
    box = Star.from_bounds(np.full((size, 1), -1e3), np.full((size, 1), 1e3))
    (out,) = n2v.reach(model, box, "exact")
    assert [np.asarray(end).ravel().tolist() for end in out.estimate_bounds()] == [value, value]


@pytest.mark.parametrize("opset", [9, 11, 12, 13, 18])
@pytest.mark.parametrize("keepdims", [0, 1])
def test_a_sum_over_every_axis_in_each_opset(tmp_path, opset, keepdims):
    """The axes are an attribute before opset 13 and an input since: the
    network loads, and its set is the range of the sum. The converter has no
    rule for a sum to a scalar since opset 13."""
    path = save_onnx(tmp_path, [_node("ReduceSum", "X", keepdims=keepdims)], (1, 2, 3),
                     (1, 1, 1) if keepdims else (), opset=opset)
    if opset >= 13 and not keepdims:
        with pytest.raises(UnsupportedError, match="keepdims=0"):
            load_onnx(path)
        return
    lo, hi = np.arange(6.0) - 3, np.arange(6.0)
    (out,) = n2v.reach(load_onnx(path), Star.from_bounds(lo, hi), "exact")
    assert np.allclose(np.ravel(out.estimate_bounds()), [lo.sum(), hi.sum()], atol=1e-9)


def test_a_constant_that_the_input_type_cannot_hold_is_refused():
    graph = helper.make_graph(
        [], "g", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("Y", TensorProto.INT64, [1])],
        [numpy_helper.from_array(_ints(2 ** 24 + 1), "Y")])
    with pytest.raises(NotImplementedError, match="float32"):
        spell_out(helper.make_model(graph))


def test_an_open_axis_keeps_the_node(tmp_path):
    """The padding of auto_pad depends on the size of the image."""
    node, _, _, inits = _CASES["conv upper"]
    path = save_onnx(tmp_path, [node], (1, 2, "h", 5), (1, 3, "h", 5), inits)
    with pytest.raises(NotImplementedError):
        load_onnx(path)
