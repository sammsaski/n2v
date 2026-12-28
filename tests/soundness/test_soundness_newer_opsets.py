"""Operators of opset 19 and later, which the current PyTorch exporter writes.

These versions allow more number types than an older version that onnx2torch
converts, and are read by its converter. ``n2v/utils/onnx_modules.py`` lists
them, and the first test compares the list with the definitions in the onnx
package. AveragePool, Pad and Resize have new options as well, which are
refused.

Oracle: onnxruntime on the same file.
"""

import numpy as np
import onnx
import pytest
import torch
from onnx import helper

from n2v.errors import UnsupportedError
from n2v.utils.model_loader import load_onnx
from n2v.utils.onnx_modules import _LATER_VERSIONS
from tests.cell_support import assert_covered, image_set, reach_model, replay_onnx, samples, save_onnx

_SCHEMAS = {(s.name, s.since_version): s for s in onnx.defs.get_all_schemas_with_history()
            if s.domain == ""}
_IMAGE = (1, 2, 6, 6)
_RNG = np.random.default_rng(5)
_KERNEL = _RNG.integers(-4, 5, size=(3, 2, 3, 3)).astype(np.float32) / 4
_BACK = _RNG.integers(-4, 5, size=(2, 3, 2, 2)).astype(np.float32) / 4


# Options that a later version added; the tests below check that they are refused.
_REFUSED = {"AveragePool": {"dilations"}, "Pad": {"axes"},
            "Resize": {"antialias", "axes", "keep_aspect_ratio_policy"}}


def _signature(schema, without=()):
    return ({k: (str(a.type), a.required, str(a.default_value)) for k, a in schema.attributes.items()
             if k not in without},
            [(p.name, str(p.option)) for p in schema.inputs if p.name not in without],
            [(p.name, str(p.option)) for p in schema.outputs])


@pytest.mark.parametrize("op", sorted(_LATER_VERSIONS))
def test_a_later_version_adds_only_options_that_are_refused(op):
    """Catches a version in the list that has an attribute or an input which
    the converter of the older version ignores."""
    known, later = _LATER_VERSIONS[op]
    for version in later:
        if (op, version) in _SCHEMAS:                # an older onnx package knows fewer versions
            assert _signature(_SCHEMAS[op, version], _REFUSED.get(op, ())) == _signature(_SCHEMAS[op, known])


def _node(op, *inputs, out="Y", **attributes):
    return helper.make_node(op, list(inputs), [out], **attributes)


def _ints(*values):
    return np.asarray(values, dtype=np.int64)


# name: nodes from X to Y, constants
_GRAPHS = {
    "conv": ([_node("Conv", "X", "K", pads=[1, 1, 1, 1])], {"K": _KERNEL}),
    "conv-transpose": ([_node("ConvTranspose", "X", "B", strides=[2, 2])], {"B": _BACK}),
    "max-pool": ([_node("MaxPool", "X", kernel_shape=[2, 2], strides=[2, 2])], {}),
    "max-pool-ceil": ([_node("MaxPool", "X", kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1)], {}),
    "average-pool": ([_node("AveragePool", "X", kernel_shape=[2, 2], strides=[2, 2])], {}),
    "average-pool-pads": ([_node("AveragePool", "X", kernel_shape=[3, 3], strides=[2, 2],
                                 pads=[1, 1, 1, 1], count_include_pad=1)], {}),
    "average-pool-ceil": ([_node("AveragePool", "X", kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1)], {}),
    "average-pool-dilation-1": ([_node("AveragePool", "X", kernel_shape=[2, 2], dilations=[1, 1])], {}),
    "global-average-pool": ([_node("GlobalAveragePool", "X")], {}),
    "reshape": ([_node("Reshape", "X", "S")], {"S": _ints(1, -1)}),
    "reshape-allowzero": ([_node("Reshape", "X", "S", allowzero=1)], {"S": _ints(1, -1)}),
    "flatten": ([_node("Flatten", "X", axis=1)], {}),
    "transpose": ([_node("Transpose", "X", perm=[0, 2, 3, 1])], {}),
    "unsqueeze-squeeze": ([_node("Unsqueeze", "X", "A", out="U"), _node("Squeeze", "U", "A")],
                          {"A": _ints(2)}),
    "identity": ([_node("Identity", "X", out="I"), _node("Relu", "I")], {}),
    "pad": ([_node("Pad", "X", "P")], {"P": _ints(0, 0, 1, 2, 0, 0, 2, 1)}),
    "pad-value": ([_node("Pad", "X", "P", "V")],
                  {"P": _ints(0, 0, 1, 1, 0, 0, 1, 1), "V": np.float32(0.5)}),
    "resize": ([_node("Resize", "X", "", "F", mode="nearest", coordinate_transformation_mode="asymmetric",
                      nearest_mode="floor")], {"F": np.array([1, 1, 2, 2], dtype=np.float32)}),
}


def _path(tmp_path, name, opset, nodes=None, constants=None):
    if nodes is None:
        nodes, constants = _GRAPHS[name]
    rank = 2 if nodes[-1].op_type in ("Reshape", "Flatten") else 4
    return save_onnx(tmp_path, nodes, _IMAGE, [None] * rank, inits=constants, opset=opset)


@pytest.mark.parametrize("opset", [19, 20, 21, 22, 23])
@pytest.mark.parametrize("name", sorted(_GRAPHS))
def test_the_module_computes_what_onnxruntime_computes(tmp_path, name, opset):
    import onnxruntime as ort
    path = _path(tmp_path, name, opset)
    session, model = ort.InferenceSession(path, providers=["CPUExecutionProvider"]), load_onnx(path)
    for x in _RNG.integers(-16, 17, size=(5, *_IMAGE)).astype(np.float32) / 8:
        want = session.run(None, {"X": x})[0]
        with torch.no_grad():
            got = model(torch.from_numpy(x)).numpy()
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name,nodes,constants", [
    ("pad-axes", [_node("Pad", "X", "P", "", "A")], {"P": _ints(1, 2), "A": _ints(3)}),
    ("resize-antialias", [_node("Resize", "X", "", "F", mode="linear", antialias=1)],
     {"F": np.array([1, 1, 0.5, 0.5], dtype=np.float32)}),
    ("resize-axes", [_node("Resize", "X", "", "F", mode="nearest", axes=[2, 3], nearest_mode="floor",
                           coordinate_transformation_mode="asymmetric")],
     {"F": np.array([2, 2], dtype=np.float32)}),
    ("resize-policy", [_node("Resize", "X", "", "", "Z", mode="nearest", nearest_mode="floor",
                             coordinate_transformation_mode="asymmetric",
                             keep_aspect_ratio_policy="not_larger")], {"Z": _ints(1, 2, 12, 18)}),
    ("resize-symmetric", [_node("Resize", "X", "", "F", mode="linear",
                                coordinate_transformation_mode="half_pixel_symmetric")],
     {"F": np.array([1, 1, 1.4, 1.4], dtype=np.float32)}),
    ("pad-wrap", [_node("Pad", "X", "P", mode="wrap")], {"P": _ints(0, 0, 1, 1, 0, 0, 1, 1)}),
    ("average-pool-dilations", [_node("AveragePool", "X", kernel_shape=[2, 2], dilations=[2, 2])], {}),
])
@pytest.mark.parametrize("opset", [19, 22])
def test_a_new_option_is_refused(tmp_path, name, nodes, constants, opset):
    path = _path(tmp_path, name, opset, nodes, constants)
    with pytest.raises((UnsupportedError, NotImplementedError)):
        load_onnx(path)


@pytest.mark.parametrize("opset", [20, 22])
def test_the_set_of_an_image_network_holds_its_outputs(tmp_path, opset):
    weights = _RNG.integers(-4, 5, size=(27, 2)).astype(np.float32) / 8
    path = save_onnx(tmp_path, [
        _node("Conv", "X", "K", out="c", pads=[1, 1, 1, 1]), _node("Relu", "c", out="r"),
        _node("MaxPool", "r", out="m", kernel_shape=[2, 2], strides=[2, 2]),
        _node("Reshape", "m", "S", out="f", allowzero=1), _node("MatMul", "f", "W")],
        _IMAGE, [1, 2], inits={"K": _KERNEL, "S": _ints(1, 27), "W": weights}, opset=opset)
    lo = _RNG.integers(-8, 8, size=_IMAGE[1:]) / 8.0
    hi = lo + 0.125
    sets = reach_model(load_onnx(path), image_set("ImageStar", lo, hi), "approx", f"opset {opset}")
    points = samples(lo.ravel(), hi.ravel(), 64)
    assert_covered(sets, replay_onnx(path, points, _IMAGE), f"opset {opset}")
