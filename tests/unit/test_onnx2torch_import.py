"""
The two converters of onnx2torch that need torchvision load with the first
model that contains their operator (n2v/_onnx2torch.py).

Each case runs in a fresh Python process, because the converters load once.
"""

import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _run(code):
    done = subprocess.run([sys.executable, "-c", code], cwd=_REPO, capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


@pytest.mark.parametrize("operator, version", [
    ("NonMaxSuppression", 11), ("NonMaxSuppression", 10), ("RoiAlign", 16), ("RoiAlign", 10)])
def test_the_converter_loads_when_a_model_needs_it(operator, version):
    out = _run(f"""
import sys, n2v
from onnx2torch.node_converters.registry import get_converter
print('torchvision' in sys.modules)
print(get_converter({operator!r}, {version}).__module__)
print('torchvision' in sys.modules)
""")
    assert out[0] == "False" and out[2] == "True"
    assert out[1].startswith("onnx2torch.node_converters.")


def test_a_model_with_non_maximum_suppression_still_converts():
    out = _run("""
import numpy as np, onnx, torch, n2v
from onnx import TensorProto, helper, numpy_helper
from onnx2torch import convert
consts = [numpy_helper.from_array(np.array([v], dtype=t), n) for n, v, t in (
    ('most', 3, np.int64), ('overlap', .5, np.float32), ('score', .1, np.float32))]
graph = helper.make_graph(
    [helper.make_node('NonMaxSuppression', ['boxes', 'scores', 'most', 'overlap', 'score'], ['y'])], 'g',
    [helper.make_tensor_value_info('boxes', TensorProto.FLOAT, [1, 3, 4]),
     helper.make_tensor_value_info('scores', TensorProto.FLOAT, [1, 1, 3])],
    [helper.make_tensor_value_info('y', TensorProto.INT64, [None, 3])], consts)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 11)])
boxes = torch.tensor([[[0., 0, 1, 1], [0, 0, 1, 1.1], [0, 2, 1, 3]]])
print(convert(model)(boxes, torch.tensor([[[.9, .8, .7]]])).tolist())
""")
    assert out == ["[[0, 0, 0], [0, 0, 2]]"]


def test_the_real_module_can_be_imported_directly():
    """By a program that uses onnx2torch next to n2v, before or after a
    model has asked for the operator."""
    assert _run("""
import n2v
from onnx2torch.node_converters.nms import OnnxNonMaxSuppression
from onnx2torch.node_converters.registry import get_converter
print(get_converter('NonMaxSuppression', 11).__module__ == OnnxNonMaxSuppression.__module__)
""") == ["True"]


def test_an_unknown_operator_is_still_refused():
    assert _run("""
import sys, n2v
from onnx2torch.node_converters.registry import get_converter
try:
    get_converter('NoSuchOperator', 12)
except NotImplementedError as exc:
    print(type(exc).__name__, 'torchvision' in sys.modules)
""") == ["NotImplementedError False"]


def test_nothing_changes_when_onnx2torch_is_loaded_already():
    assert _run("""
import sys, onnx2torch
from onnx2torch.node_converters import registry
before = registry._CONVERTER_REGISTRY
import n2v
print(registry._CONVERTER_REGISTRY is before, 'onnx2torch.node_converters.nms' in sys.modules)
""") == ["True True"]


def test_every_operator_of_the_two_modules_is_known():
    """A new operator in one of the two files would be missing otherwise."""
    assert _run("""
from onnx2torch.node_converters import registry
from n2v._onnx2torch import LATER
for name in LATER:
    registry._CONVERTER_REGISTRY.get(registry.OperationDescription('', name, 10))
found = {(d.operation_type, c.__module__) for d, c in registry._CONVERTER_REGISTRY.items()}
print({pair for pair in found if pair[1] in LATER.values()} == set(LATER.items()))
""") == ["True"]
