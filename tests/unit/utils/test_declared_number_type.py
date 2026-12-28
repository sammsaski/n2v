"""A file without weights still declares the number type it runs in."""

import numpy as np
from onnx import TensorProto, helper

import n2v
from n2v.sets import HalfSpace
from tests.cell_support import save_onnx


def test_a_file_without_weights_is_searched_in_its_declared_type(tmp_path):
    """1 + 2^-12 is no float16 number, so no input of the file lies in the
    box. Run in float32 the network returned it as a counterexample."""
    path = save_onnx(tmp_path, [helper.make_node("Relu", ["X"], ["Y"])], [1, 1], [1, 1],
                     in_type=TensorProto.FLOAT16, out_type=TensorProto.FLOAT16)
    x = 1 + 2.0**-12
    unsafe = HalfSpace([[-1.0]], [-1.0], strict=[True])                          # y > 1
    assert n2v.verify(path, n2v.Spec.from_box([x], [x], unsafe), methods="falsify").verdict == "UNKNOWN"
    wide = n2v.verify(path, n2v.Spec.from_box([1.0], [1.5], unsafe), methods="falsify")
    assert wide.verdict == "SAT"
    assert float(np.float16(wide.counterexample.x[0])) == wide.counterexample.x[0]
