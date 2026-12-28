"""SiLU, written x * sigmoid(x) in an ONNX file, as one layer.

ONNX has no SiLU before opset 24, so exporters write a product of two nodes.
load_onnx puts one nn.SiLU in its place (`n2v/utils/silu.py`). The oracles are
onnxruntime on the file, for the function of the loaded module, and outputs at
points of the box, for its bounds.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
from onnx import helper
from onnx2torch.node_converters.pow import OnnxPow

import n2v
from n2v.sets import Box, ImageStar, ImageZono, ImplicitStar, Star, Zono
from n2v.utils.model_loader import load_onnx
from tests.cell_support import replay_onnx, save_onnx

_SHAPE = (1, 2, 3, 3)


def _product(first, second, out="Y"):
    return helper.make_node("Mul", [first, second], [out])


def _sigmoid(x, out="s"):
    return helper.make_node("Sigmoid", [x], [out])


def _double(x, out):
    return helper.make_node("Add", [x, x], [out])


# The nodes of a file and how many SiLU, Sigmoid and products the loaded module has. The product of a value with
# itself is a power.
_FILES = {
    "x s": ([_sigmoid("X"), _product("X", "s")], (1, 0, 0)),
    "s x": ([_sigmoid("X"), _product("s", "X")], (1, 0, 0)),
    "two in a row": ([_sigmoid("X"), _product("X", "s", "a"), _sigmoid("a", "t"), _product("a", "t")], (2, 0, 0)),
    "of a sum": ([_double("X", "a"), _sigmoid("a"), _product("a", "s")], (1, 0, 0)),
    "the sigmoid is read twice": (
        [_sigmoid("X"), _product("X", "s", "a"), helper.make_node("Add", ["a", "s"], ["Y"])], (1, 1, 0)),
    "sigmoid of another entry": ([_double("X", "a"), _sigmoid("a"), _product("X", "s")], (0, 1, 1)),
    "a product of sigmoids": ([_sigmoid("X"), _product("s", "s")], (0, 1, 1)),
    "sigmoid of the sigmoid": ([_sigmoid("X"), _sigmoid("s", "t"), _product("X", "t")], (0, 2, 1)),
}


@pytest.mark.parametrize("name", list(_FILES))
def test_the_product_becomes_one_layer_of_the_same_function(tmp_path, name):
    nodes, counts = _FILES[name]
    path = save_onnx(tmp_path, nodes, _SHAPE, _SHAPE)
    model = load_onnx(path)
    modules = list(model.modules())
    products = [m for m in modules if getattr(m, "math_op_function", None) is torch.mul or isinstance(m, OnnxPow)]
    assert (sum(isinstance(m, nn.SiLU) for m in modules), sum(isinstance(m, nn.Sigmoid) for m in modules),
            len(products)) == counts
    points = np.random.default_rng(0).normal(size=(20, 18)) * np.logspace(-3, 2, 20)[:, None]
    for x, want in zip(points, replay_onnx(path, points, _SHAPE)):
        got = model(torch.from_numpy(x.reshape(_SHAPE)).float()).detach().numpy().ravel()
        # The float32 sigmoid of onnxruntime is off by about 1e-7 where it is near 0, and x is up to a few hundred.
        assert np.allclose(got, want, rtol=1e-5, atol=1e-6 * (1.0 + np.abs(x).max()))


@pytest.mark.parametrize("set_class", [Star, ImageStar, Zono, ImageZono, Box, ImplicitStar])
def test_a_set_of_every_kind_goes_through_the_product(tmp_path, set_class):
    """The bounds hold the outputs, and are those of SiLU: its least value is
    -0.2785 at -1.278, while the product of the two ranges alone has -4."""
    path = save_onnx(tmp_path, _FILES["x s"][0], _SHAPE, _SHAPE)
    low, high = np.linspace(-4.0, 1.0, 18), np.linspace(-3.0, 3.0, 18)
    if set_class in (ImageStar, ImageZono):
        lo, hi = (end.reshape(2, 3, 3).transpose(1, 2, 0) for end in (low, high))
        s = set_class.from_bounds(lo, hi, shape=(3, 3, 2))
    elif set_class is ImplicitStar:
        s = ImplicitStar.from_box(low, high)
    else:
        s = Box(low, high) if set_class is Box else set_class.from_bounds(low.reshape(-1, 1), high.reshape(-1, 1))
    (out,) = n2v.reach(load_onnx(path), s, "approx")
    lo, hi = (np.asarray(end) for end in (out.estimate_bounds() if hasattr(out, "estimate_bounds") else out.ranges()))
    if set_class in (ImageStar, ImageZono):
        lo, hi = (end.reshape(3, 3, 2).transpose(2, 0, 1) for end in (lo, hi))
    x = low + (high - low) * np.linspace(0.0, 1.0, 101)[:, None]
    y = x / (1.0 + np.exp(-x))
    assert np.all(lo.ravel() <= y.min(0) + 1e-12) and np.all(y.max(0) - 1e-12 <= hi.ravel())
    assert np.all(lo > -1.0)
