"""linear_relu_chain: a loaded ONNX graph as an nn.Sequential of Linear and
ReLU layers (n2v/refine/chain.py).

The reference is onnxruntime on the file. A network of another form must give
None, because the branch and bound would else decide another function.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
from onnx import helper

from onnx2torch.node_converters.binary_math_operations import OnnxBinaryMathOperation

from n2v.refine.chain import linear_relu_chain
from n2v.utils.model_loader import load_onnx
from tests.cell_support import replay_onnx, save_onnx

_RNG = np.random.default_rng(0)
W1 = _RNG.normal(size=(3, 4)).astype(np.float32)       # a row of 3 times W1
W2 = _RNG.normal(size=(4, 2)).astype(np.float32)
B1 = np.array([0.3, -0.7, 0.1, 0.2], dtype=np.float32)
B2 = np.array([-0.4, 0.6], dtype=np.float32)
C3 = np.array([0.1, 0.2, -0.3], dtype=np.float32)
INITS = {"W1": W1, "W2": W2, "B1": B1, "B2": B2, "C3": C3, "W1t": W1.T, "W2t": W2.T, "B1c": B1[:, None],
         "one": np.float32(1), "column": np.array([3, 1], dtype=np.int64)}


def _nodes(text):
    """"MatMul X W1 -> a; Relu a -> b" as ONNX nodes."""
    nodes = []
    for line in text.split(";"):
        left, out = line.split("->")
        op, *names = left.split()
        nodes.append(helper.make_node(op, names, [out.strip()]))
    return nodes


def _load(tmp_path, text, in_shape=(1, 3)):
    nodes = _nodes(text)
    used = {name for node in nodes for name in node.input}
    path = save_onnx(tmp_path, nodes, in_shape, ("rows", "columns"), inits={k: v for k, v in INITS.items() if k in used})
    return path, load_onnx(path)


CHAINS = {
    "MatMul and Add": "MatMul X W1 -> a; Add a B1 -> b; Relu b -> c; MatMul c W2 -> d; Add d B2 -> Y",
    "constant first": "MatMul X W1 -> a; Add B1 a -> b; Relu b -> c; MatMul c W2 -> d; Add B2 d -> Y",
    "Sub of a mean": "Sub X C3 -> x; MatMul x W1 -> a; Add a B1 -> b; Relu b -> c; MatMul c W2 -> Y",
    "a constant minus": "Sub C3 X -> x; MatMul x W1 -> a; Sub B1 a -> b; Relu b -> c; MatMul c W2 -> Y",
    "Mul": "Mul X C3 -> x; MatMul x W1 -> a; Relu a -> c; Mul B1 c -> e; MatMul e W2 -> Y",
    "two Adds": "MatMul X W1 -> a; Add a B1 -> b; Add b B1 -> e; Relu e -> c; MatMul c W2 -> Y",
    "Add behind a Relu": "MatMul X W1 -> a; Relu a -> b; Add b B1 -> c; MatMul c W2 -> Y",
    "Relu first and twice": "Relu X -> x; Relu x -> y; MatMul y W1 -> a; Relu a -> Y",
    "two matrices": "MatMul X W1 -> a; MatMul a W2 -> Y",
    "Gemm": "Gemm X W1 B1 -> a; Relu a -> b; Gemm b W2 B2 -> Y",
    "matrix times column": "Reshape X column -> x; MatMul W1t x -> a; Add a B1c -> b; Relu b -> c; MatMul W2t c -> Y",
    "Flatten": "Flatten X -> x; MatMul x W1 -> a; Relu a -> b; Identity b -> c; MatMul c W2 -> Y",
}


@pytest.mark.parametrize("form", list(CHAINS))
def test_a_chain_computes_the_function_of_the_file(tmp_path, form):
    path, model = _load(tmp_path, CHAINS[form])
    chain = linear_relu_chain(model, (1, 3))
    assert {type(layer) for layer in chain} <= {nn.Linear, nn.ReLU}
    # what the linear bounds of n2v.refine ask of a chain
    assert all(k and isinstance(chain[k - 1], nn.Linear) for k, layer in enumerate(chain) if isinstance(layer, nn.ReLU))
    points = _RNG.normal(scale=2.0, size=(50, 3)).astype(np.float32)
    expected = np.array(replay_onnx(path, points, (1, 3)))
    with torch.no_grad():
        got = chain(torch.tensor(points.astype(np.float64))).numpy()
    assert np.allclose(got, expected, rtol=0.0, atol=2e-5)


@pytest.mark.parametrize("form", list(CHAINS))
def test_every_weight_is_a_number_of_the_file(tmp_path, form):
    """No product of weights: it would be rounded, and an UNSAT would hold for
    a neighbour of the network."""
    _, model = _load(tmp_path, CHAINS[form])
    known = {0.0, 1.0}.union(*(np.ravel(np.abs(v)).astype(float).tolist() for v in INITS.values()))
    for layer in linear_relu_chain(model, (1, 3)):
        if isinstance(layer, nn.Linear):
            assert set(torch.abs(layer.weight).ravel().tolist()) <= known
            assert set(torch.abs(layer.bias).ravel().tolist()) <= known


OTHERS = {
    "a branch": "MatMul X W1 -> a; Relu a -> b; Add a b -> Y",
    "a dead end": "MatMul X W1 -> a; Relu a -> b; Gemm a W2 B2 -> Y",
    "a value read twice": "Relu X -> a; Add X a -> Y",
    "x + x": "MatMul X W1 -> a; Add a a -> Y",
    "a Sigmoid": "MatMul X W1 -> a; Sigmoid a -> b; MatMul b W2 -> Y",
    "a Div": "Div X C3 -> a; MatMul a W1 -> Y",
    "a constant over x": "Div C3 X -> a; MatMul a W1 -> Y",
    "no layer": "Identity X -> Y",
}


@pytest.mark.parametrize("form", list(OTHERS))
def test_another_network_gives_none(tmp_path, form):
    _, model = _load(tmp_path, OTHERS[form])
    assert linear_relu_chain(model, (1, 3)) is None


def test_a_constant_the_graph_computes_gives_none(tmp_path):
    """B1 + B1 is computed in float32, so the sum is not the one of the file."""
    model = _load(tmp_path, "MatMul X W1 -> a; Add a B1 -> b; Relu b -> Y")[1]
    graph = model.graph
    add = next(n for n in graph.nodes if "add" in n.name)
    constant = next(n for n in add.args if n.op == "get_attr")
    model.add_module("twice", OnnxBinaryMathOperation("Add"))
    with graph.inserting_before(add):
        twice = graph.call_module("twice", (constant, constant))
    add.args = tuple(twice if a is constant else a for a in add.args)
    model.recompile()
    assert linear_relu_chain(model, (1, 3)) is None


def test_several_rows_give_none(tmp_path):
    """A matrix applied to each of two rows is no Linear layer over all entries."""
    _, model = _load(tmp_path, "MatMul X W1 -> a; Relu a -> Y", in_shape=(2, 3))
    assert linear_relu_chain(model, (2, 3)) is None


def test_a_constant_that_adds_entries_gives_none(tmp_path):
    _, model = _load(tmp_path, "Reshape X column -> x; Add x B1 -> Y")        # (3, 1) + (4,)
    assert linear_relu_chain(model, (1, 3)) is None


def test_a_plain_module_gives_none():
    assert linear_relu_chain(nn.Sequential(nn.Linear(2, 2)), (1, 2)) is None


def test_the_model_is_not_changed(tmp_path):
    """The bias of the last layer is set in place: in the chain, not in the model."""
    _, model = _load(tmp_path, "Gemm X W1 -> a; Add a B1 -> Y")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    linear_relu_chain(model, (1, 3))
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
