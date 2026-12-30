"""The operators that n2v converts itself for files of opset 18.

Newer PyTorch exporters write opset 18 or later. There the axes of a
reduction are an input of the node, a Reshape carries allowzero=1, and a
Split has a version of its own. The converters are in
``n2v/utils/onnx_modules.py``.

Oracle: onnxruntime on the same file. The entries are multiples of 1/8 in
[1/8, 2], so a product or a sum of them is exact in float32 and the bases of
the logarithms are above 0.
"""

import numpy as np
import pytest
import torch
from onnx import helper

from n2v.errors import UnsupportedError
from n2v.utils.model_loader import load_onnx
from n2v.utils.onnx_modules import OnnxSplit18
from tests.cell_support import (
    assert_covered,
    flat_set,
    image_set,
    reach_model,
    replay_onnx,
    samples,
    save_onnx,
)

_SHAPE = [1, 2, 3, 4]
_REDUCTIONS = ("ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceMax", "ReduceMean",
               "ReduceMin", "ReduceProd", "ReduceSumSquare")
_NOOP = ("ReduceMax", "ReduceMean", "ReduceMin", "ReduceProd")


def _file(tmp_path, op, axes, as_node=False, opset=18, **attributes):
    """X -> op -> Y, with the axes as an initializer or as a Constant node."""
    nodes, inits, inputs = [], {}, ["X"]
    if axes is not None:
        inputs.append("A")
        value = np.asarray(axes, dtype=np.int64)
        if as_node:
            nodes.append(helper.make_node("Constant", [], ["A"], value=helper.make_tensor(
                "a", 7, value.shape, value)))
        else:
            inits["A"] = value
    nodes.append(helper.make_node(op, inputs, ["Y"], **attributes))
    out_shape = _SHAPE if attributes.get("noop_with_empty_axes") else np.empty(_SHAPE).sum(
        axis=None if axes is None else tuple(axes), keepdims=bool(attributes.get("keepdims", 1))).shape
    return save_onnx(tmp_path, nodes, _SHAPE, out_shape, inits=inits, opset=opset)


def _inputs(count=5):
    return np.random.default_rng(3).integers(1, 17, size=(count, *_SHAPE)).astype(np.float32) / 8


def _agrees(path):
    """The loaded module and onnxruntime give the same shape and values."""
    import onnxruntime as ort
    session, model = ort.InferenceSession(path, providers=["CPUExecutionProvider"]), load_onnx(path)
    for x in _inputs():
        want = session.run(None, {"X": x})[0]
        got = model(torch.from_numpy(x)).numpy()
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=1e-5)


@pytest.mark.parametrize("op", _REDUCTIONS)
@pytest.mark.parametrize("axes,keepdims", [([-1], 1), ([2, 1], 1), ([1, 3], 0), (None, 1)],
                         ids=["last", "two-unsorted", "dropped", "all"])
def test_a_reduction_of_opset_18_computes_the_operator(tmp_path, op, axes, keepdims):
    """Catches axes that are not read, so that every axis is reduced, and a
    keepdims that is lost."""
    _agrees(_file(tmp_path, op, axes, keepdims=keepdims))


@pytest.mark.parametrize("op", ["ReduceMax", "ReduceMin"])
def test_a_maximum_of_opset_20_computes_the_operator(tmp_path, op):
    """ReduceMax and ReduceMin have a version of their own in opset 20."""
    _agrees(_file(tmp_path, op, [2], opset=20))


def test_axes_from_a_constant_node_are_read(tmp_path):
    """Catches a converter that knows initializers only."""
    _agrees(_file(tmp_path, "ReduceMean", [-1], as_node=True))


@pytest.mark.parametrize("op", _NOOP)
def test_no_axes_with_noop_returns_the_input(tmp_path, op):
    """Catches a reduction over every axis where the attribute asks for none."""
    _agrees(_file(tmp_path, op, None, noop_with_empty_axes=1))


@pytest.mark.parametrize("op", sorted(set(_REDUCTIONS) - set(_NOOP)))
def test_noop_is_refused_where_it_is_not_the_identity(tmp_path, op):
    """|x|, x^2 and log(x) are still computed there; the module has no such
    form."""
    with pytest.raises(NotImplementedError, match="noop_with_empty_axes"):
        load_onnx(_file(tmp_path, op, None, noop_with_empty_axes=1))


@pytest.mark.parametrize("op", ["ReduceMax", "ReduceMin", "ReduceProd"])
@pytest.mark.parametrize("axes", [[1, -1], [3, 1]], ids=["negative", "unsorted"])
def test_dropped_axes_out_of_order_are_refused(tmp_path, op, axes):
    """The module removes the axes one after the other and counts on their
    order. Catches the check of the attribute form left out here."""
    with pytest.raises(UnsupportedError, match="wrong order"):
        load_onnx(_file(tmp_path, op, axes, keepdims=0))


def test_axes_computed_by_the_graph_are_refused(tmp_path):
    """The axes are the integer part of an entry of the input."""
    nodes = [helper.make_node("ReduceMin", ["X"], ["L"], keepdims=0),
             helper.make_node("Cast", ["L"], ["I"], to=7),
             helper.make_node("Reshape", ["I", "S"], ["A"]),
             helper.make_node("ReduceMean", ["X", "A"], ["Y"], keepdims=1)]
    path = save_onnx(tmp_path, nodes, _SHAPE, [None] * 4, inits={"S": np.array([1])}, opset=18)
    with pytest.raises(UnsupportedError, match="computed by the graph"):
        load_onnx(path)


@pytest.mark.parametrize("target", [[1, 24], [1, 4, -1], [2, 12]])
def test_allowzero_without_a_0_is_a_plain_reshape(tmp_path, target):
    """Catches a refusal of every file of the new PyTorch exporter."""
    nodes = [helper.make_node("Reshape", ["X", "S"], ["Y"], allowzero=1)]
    _agrees(save_onnx(tmp_path, nodes, _SHAPE, np.empty(_SHAPE).reshape(target).shape,
                      inits={"S": np.array(target)}, opset=18))


def test_allowzero_with_a_0_is_refused(tmp_path):
    """The 0 means an axis without entries there, and a copied axis in the
    module. The input has an axis without entries, so the file is valid."""
    nodes = [helper.make_node("Reshape", ["X", "S"], ["Y"], allowzero=1)]
    path = save_onnx(tmp_path, nodes, [1, 0, 4], [4, 0], inits={"S": np.array([4, 0])}, opset=18)
    with pytest.raises(NotImplementedError, match="allowzero"):
        load_onnx(path)


def test_an_attention_block_is_not_merged(tmp_path):
    """softmax(Q K^T) V with Q, K, V from one input, brought back to the
    shape of the input with a Shape node, so that the file goes through
    onnx-simplifier. Catches the merge into one com.microsoft node, which has
    no converter."""
    rng = np.random.default_rng(7)
    weights = {k: rng.integers(-8, 9, size=(4, 4)).astype(np.float32) / 8 for k in ("WQ", "WK", "WV")}
    nodes = [helper.make_node("Shape", ["X"], ["back"])]
    for k in "QKV":
        nodes += [helper.make_node("MatMul", ["X", f"W{k}"], [f"{k}0"]),
                  helper.make_node("Reshape", [f"{k}0", "heads"], [f"{k}1"]),
                  helper.make_node("Transpose", [f"{k}1"], [k], perm=[0, 2, 3, 1] if k == "K" else [0, 2, 1, 3])]
    nodes += [helper.make_node("MatMul", ["Q", "K"], ["S"]), helper.make_node("Div", ["S", "r"], ["D"]),
              helper.make_node("Softmax", ["D"], ["P"], axis=-1), helper.make_node("MatMul", ["P", "V"], ["O"]),
              helper.make_node("Transpose", ["O"], ["T"], perm=[0, 2, 1, 3]),
              helper.make_node("Reshape", ["T", "back"], ["Y"])]
    path = save_onnx(tmp_path, nodes, [1, 3, 4], [1, 3, 4], opset=16, inits={
        **weights, "heads": np.array([1, 3, 2, 2]), "r": np.float32(2 ** 0.5)})
    model = load_onnx(path)
    x = rng.integers(-8, 9, size=(1, 3, 4)).astype(np.float32) / 8
    want = replay_onnx(path, [x], [1, 3, 4])[0]
    np.testing.assert_allclose(model(torch.from_numpy(x)).numpy().ravel(), np.ravel(want), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", ["Star", "Zono", "Box"])
def test_a_file_of_opset_18_is_reached(tmp_path, kind):
    """x - mean(x) over the last axis, then a Reshape and a Gemm: the outputs
    of onnxruntime are in the set. Catches a mean over other axes in the rule
    than in the module."""
    rng = np.random.default_rng(5)
    nodes = [helper.make_node("ReduceMean", ["X", "A"], ["M"], keepdims=1),
             helper.make_node("Sub", ["X", "M"], ["C"]),
             helper.make_node("Reshape", ["C", "S"], ["R"], allowzero=1),
             helper.make_node("Gemm", ["R", "W"], ["Y"], transB=1)]
    weights = rng.integers(-8, 9, size=(3, 24)).astype(np.float32) / 8
    path = save_onnx(tmp_path, nodes, _SHAPE, [1, 3], opset=18,
                     inits={"A": np.array([-1]), "S": np.array([1, -1]), "W": weights})
    lo = rng.integers(-8, 8, size=24) / 8.0
    hi = lo + rng.integers(1, 5, size=24) / 8.0
    sets = reach_model(load_onnx(path), flat_set(kind, lo, hi), "approx", f"opset 18 on a {kind}",
                       input_shape=tuple(_SHAPE[1:]))
    assert_covered(sets, replay_onnx(path, samples(lo, hi, 64), _SHAPE), f"opset 18 on a {kind}")


def _split_file(tmp_path, shape, axis, sizes=None, num_outputs=None, computed=False):
    """X -> Split -> the chunks in reverse order, joined -> Y. An entry of Y
    is at another place than in X, so a wrong cut shows."""
    count = num_outputs or len(sizes)
    chunks, inits = [f"C{i}" for i in range(count)], {}
    nodes, inputs, attributes = [], ["X"], {"axis": axis}
    if num_outputs is None:
        inputs.append("S")
        if computed:
            nodes = [helper.make_node("ReduceMin", ["X"], ["L"], keepdims=0),
                     helper.make_node("Cast", ["L"], ["I"], to=7),
                     helper.make_node("Expand", ["I", "N"], ["S"])]
            inits["N"] = np.array([count])
        else:
            inits["S"] = np.array(sizes)
    else:
        attributes["num_outputs"] = num_outputs
    nodes += [helper.make_node("Split", inputs, chunks, **attributes),
              helper.make_node("Concat", chunks[::-1], ["Y"], axis=axis)]
    return save_onnx(tmp_path, nodes, shape, shape, inits=inits, opset=18)


_SPLITS = {
    "sizes": dict(axis=3, sizes=[1, 3]),
    "sizes-three": dict(axis=-1, sizes=[1, 2, 1]),
    "sizes-channels": dict(axis=1, sizes=[1, 1]),
    "equal": dict(axis=3, num_outputs=2),
    "last-smaller": dict(axis=2, num_outputs=2),       # 3 entries: 2 and 1
}


@pytest.mark.parametrize("name", _SPLITS)
def test_a_split_of_opset_18_computes_the_operator(tmp_path, name):
    """Catches chunks of floor(length / count) entries, and sizes that are
    not read."""
    _agrees(_split_file(tmp_path, _SHAPE, **_SPLITS[name]))


@pytest.mark.parametrize("name", _SPLITS)
@pytest.mark.parametrize("kind", ["Star", "Zono", "Box", "ImageStar", "ImageZono"])
def test_a_split_of_opset_18_is_reached(tmp_path, name, kind):
    """The outputs of onnxruntime are in the set. Catches a rule that cuts
    the axis at other places than the module."""
    path = _split_file(tmp_path, _SHAPE, **_SPLITS[name])
    rng = np.random.default_rng(7)
    lo = rng.integers(-64, 64, size=24) / 8.0
    hi = lo + rng.integers(1, 5, size=24) / 8.0
    make = image_set if kind.startswith("Image") else flat_set
    box = make(kind, lo.reshape(_SHAPE[1:]), hi.reshape(_SHAPE[1:]))
    sets = reach_model(load_onnx(path), box, "approx", f"Split 18 on a {kind}",
                       input_shape=tuple(_SHAPE[1:]))
    assert_covered(sets, replay_onnx(path, samples(lo, hi, 64), _SHAPE), f"Split 18 on a {kind}",
                   out_chw=tuple(_SHAPE[1:]) if kind.startswith("Image") else None)


@pytest.mark.parametrize("length,count", [(4, 3), (5, 4)])
def test_a_split_with_an_empty_chunk_is_refused(length, count):
    """Chunks of ceil(length / count) entries leave nothing for the last one.
    onnxruntime refuses the node, so there is no value to compare with."""
    with pytest.raises(ValueError, match="cannot be split into"):
        OnnxSplit18(num_splits=count, axis=0)(torch.arange(length))


def test_split_sizes_computed_by_the_graph_are_refused(tmp_path):
    """Catches a rule that cuts equal chunks where it does not know the
    sizes. The sizes are the integer part of the smallest entry, twice."""
    path = _split_file(tmp_path, [1, 4], 1, sizes=[2, 2], computed=True)
    with pytest.raises((UnsupportedError, NotImplementedError)):
        model = load_onnx(path, check_onnxruntime=False)
        reach_model(model, flat_set("Star", np.full(4, 2.0), np.full(4, 2.5)), "approx", "computed sizes",
                    input_shape=(4,))
