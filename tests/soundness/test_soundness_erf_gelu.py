"""GELU spelled out in an ONNX file, 0.5 x (1 + erf(x / c)), is one layer after
`load_onnx` (n2v/utils/erf_gelu.py).

The reference is onnxruntime on the file. That the rule of the layer holds
the function of the file, with its rounded constant, is proved in
test_soundness_curves.py ("GELU-erf").
"""

import numpy as np
import pytest
import torch
from onnx import helper

from n2v.nn.reach import reach_pytorch_model
from n2v.sets import Star
from n2v.utils.erf_gelu import ErfGELU
from n2v.utils.model_loader import load_onnx
from tests.cell_support import assert_covered, flat_set, replay_onnx, samples, save_onnx

ROOT = np.float32(2.0 ** 0.5)
FORMS = ["torch", "half of the bracket", "half of x", "product with 1 / c", "operands swapped"]


def _node(op, *names):
    return helper.make_node(op, list(names[:-1]), [names[-1]])


def _chain(form):
    """The nodes of a GELU of X in one of the orders files have."""
    inits = {"c": ROOT, "one": np.float32(1), "half": np.float32(0.5)}
    nodes = [_node("Div", "X", "c", "t"), _node("Erf", "t", "e"), _node("Add", "e", "one", "b"),
             _node("Mul", "X", "b", "p"), _node("Mul", "p", "half", "Y")]
    if form == "half of the bracket":
        nodes[3:] = [_node("Mul", "b", "half", "p"), _node("Mul", "X", "p", "Y")]
    elif form == "half of x":
        nodes[3:] = [_node("Mul", "X", "half", "p"), _node("Mul", "p", "b", "Y")]
    elif form == "product with 1 / c":
        nodes[0], inits["c"] = _node("Mul", "X", "c", "t"), np.float32(0.5 ** 0.5)
    elif form == "operands swapped":
        nodes = [_node("Mul", "c", "X", "t"), nodes[1], _node("Add", "one", "e", "b"),
                 _node("Mul", "b", "X", "p"), _node("Mul", "half", "p", "Y")]
        inits["c"] = np.float32(0.5 ** 0.5)
    return nodes, inits


@pytest.mark.parametrize("width", [2.0 ** -7, 0.05, 3.0])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("kind", ["Star", "Zono", "Box"])
def test_a_gelu_that_is_spelled_out_is_one_layer(tmp_path, kind, form, width):
    """Every order becomes one module, and its reach set holds the outputs of
    onnxruntime. Catches a constant read as its reciprocal, and entries out
    of order."""
    nodes, inits = _chain(form)
    path = save_onnx(tmp_path, nodes, [1, 6], [1, 6], inits=inits, opset=16)
    model = load_onnx(path)
    assert [type(m) for m in model.children()] == [ErfGELU], [type(m).__name__ for m in model.children()]
    middle = np.array([-3.0, -0.75, -0.1, 0.0, 1.4, 4.0])
    lo, hi = middle - width, middle + width
    sets = reach_pytorch_model(model, flat_set(kind, lo, hi), method="approx", input_shape=(1, 6))
    points = np.array(samples(lo, hi))
    assert_covered(sets, replay_onnx(path, points.astype(np.float32), [1, 6]), f"{form}, {width}, {kind}", tol=2e-6)
    if width < 0.01:
        low, high = sets[0].bounds()
        assert np.max(high - low) <= 1.2 * 2 * width


def _changed(change):
    """The chain of torch with one thing changed."""
    nodes, inits = _chain("torch")
    if change == "another constant":
        inits["c"] = np.float32(1.4143)
    elif change == "the reciprocal constant":
        inits["c"] = np.float32(0.5 ** 0.5)
    elif change == "a third":
        inits["half"] = np.float32(1.0 / 3.0)
    elif change == "plus two":
        inits["one"] = np.float32(2)
    elif change == "minus":
        nodes[2] = _node("Sub", "e", "one", "b")
    elif change == "another factor":
        nodes[3:4] = [_node("Neg", "X", "n"), _node("Mul", "n", "b", "p")]
    elif change == "a constant per entry":
        inits["c"] = np.array([[ROOT] * 5 + [np.float32(1)]])
    elif change == "the constant over x":
        nodes[0] = _node("Div", "c", "X", "t")
    return nodes, inits


@pytest.mark.parametrize("change", ["another constant", "the reciprocal constant", "a third", "plus two", "minus",
                                    "another factor", "a constant per entry", "the constant over x"])
def test_what_is_not_a_gelu_is_left_alone(tmp_path, change):
    """Near misses keep their nodes."""
    nodes, inits = _changed(change)
    path = save_onnx(tmp_path, nodes, [1, 6], [1, 6], inits=inits, opset=16)
    model = load_onnx(path)                       # compares with onnxruntime
    assert not any(isinstance(m, ErfGELU) for m in model.modules())


def test_a_part_of_a_gelu_that_is_read_elsewhere_stays(tmp_path):
    """Y + erf(x / c): the erf is still computed for its second reader."""
    nodes, inits = _chain("torch")
    nodes[-1] = _node("Mul", "p", "half", "g")
    nodes.append(_node("Add", "g", "e", "Y"))
    path = save_onnx(tmp_path, nodes, [1, 6], [1, 6], inits=inits, opset=16)
    model = load_onnx(path)                       # compares with onnxruntime
    assert sum(isinstance(m, ErfGELU) for m in model.modules()) == 1


def test_a_node_of_the_file_may_have_the_name_of_a_new_module(tmp_path):
    """The converter names a module after its node. A Neg called erf_gelu_0
    stays in front of the GELU."""
    nodes, inits = _chain("torch")
    for node in nodes:
        node.input[:] = ["n" if name == "X" else name for name in node.input]
    nodes = [helper.make_node("Neg", ["X"], ["n"], name="erf_gelu_0"), *nodes]
    path = save_onnx(tmp_path, nodes, [1, 6], [1, 6], inits=inits, opset=16)
    model = load_onnx(path)                       # compares with onnxruntime
    assert len(list(model.children())) == 2
    x = np.linspace(-2.0, 2.0, 6).reshape(1, 6)
    assert np.allclose(model(torch.tensor(x, dtype=torch.float32)).detach().numpy().ravel(),
                       replay_onnx(path, x.astype(np.float32), [1, 6])[0].ravel(), atol=1e-6)


@pytest.mark.parametrize("number, divides", [(1.4143, True), (float(ROOT), False), (0.7071, False), (-float(ROOT), True)])
def test_a_constant_that_is_not_one_of_a_gelu_is_refused(number, divides):
    """The rule takes the scale to be within 1e-6 of 1."""
    with pytest.raises(ValueError, match="constant of a GELU"):
        ErfGELU(number, divides)


def test_one_layer_adds_one_variable_per_entry(tmp_path):
    """Not a soundness test: under 'band' the result has one new variable per
    entry. The parts, Erf and a product, would add two."""
    nodes, inits = _chain("torch")
    model = load_onnx(save_onnx(tmp_path, nodes, [1, 6], [1, 6], inits=inits, opset=16))
    lo = np.linspace(-1.0, 1.0, 6).reshape(-1, 1)
    out, = reach_pytorch_model(model, Star.from_bounds(lo, lo + 0.1), method="approx", input_shape=(1, 6),
                               smooth_method="band")
    assert out.num_generators == 12
