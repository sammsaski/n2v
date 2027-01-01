"""Small ONNX files and query texts for the tests of the command line."""

import os

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

# `n2v verify` and `n2v batch` need fork, which Windows does not have.
collect_ignore_glob = ["test_*.py"] if os.name == "nt" else []


@pytest.fixture
def make_onnx(tmp_path):
    """A writer of ONNX files with one input and one output: make_onnx(nodes, constants, x_shape, y_shape, ...)."""
    def write(nodes, constants, x_shape, y_shape, name="net", elem=TensorProto.FLOAT, ir=8, opset=13):
        # An int64 array stays one (the axes of a Slice); every other constant has the type of the network.
        weights = [numpy_helper.from_array(
            v if isinstance(v, np.ndarray) and v.dtype == np.int64
            else np.asarray(v, helper.tensor_dtype_to_np_dtype(elem)), k) for k, v in constants.items()]
        graph = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", elem, x_shape)],
                                  [helper.make_tensor_value_info("y", elem, y_shape)], weights)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
        model.ir_version = ir
        path = tmp_path / f"{name}.onnx"
        onnx.save(model, path)
        return str(path)
    return write


@pytest.fixture
def relu_net(make_onnx):
    """y = (relu(x0 - x1), relu(x0 + x1))."""
    return make_onnx([helper.make_node("Gemm", ["x", "W"], ["h"], transB=1), helper.make_node("Relu", ["h"], ["y"])],
                     {"W": [[1, -1], [1, 1]]}, [1, 2], [1, 2], "relu_net")


@pytest.fixture
def make_query(tmp_path):
    """A writer of query files over one network N with an input X and an output Y."""
    def write(asserts, x="[1,2]", y="[1,2]", header="(vnnlib-version <2.1>)", dtype="real", name="query"):
        path = tmp_path / f"{name}.vnnlib"
        path.write_bytes(f"{header}\n(declare-network N\n  (declare-input X {dtype} {x})\n"
                         f"  (declare-output Y {dtype} {y})\n)\n{asserts}\n".encode())
        return str(path)
    return write
