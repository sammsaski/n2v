"""The operators of `n2v supports --onnx-operators`, each run in the forms that ONNX files use.

`FORMS` holds one small network per form. A claimed operator has to load, and its reach set has to be sound and tight
enough to prove a wide margin, at both ends of the claimed opsets and at every opset that changed the operator.
"""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, defs, helper, numpy_helper

import n2v
from n2v.cli.capabilities import CAPABILITIES
from n2v.reachability.registry import RULES
from n2v.sets import HalfSpace
from n2v.specs import Spec

pytestmark = [pytest.mark.filterwarnings("ignore::UserWarning:onnx2torch"),
              pytest.mark.filterwarnings("ignore::DeprecationWarning:onnx2torch")]

FIRST_OPSET, LAST_OPSET = map(int, CAPABILITIES["onnx-opset-versions"])

# The layers with a rule that stand for no claimed operator.
PYTORCH_ONLY = {"GCNConv", "SAGEConv", "GINEConv", "GlobalAddPool", "GlobalMeanPool",      # not from an ONNX file
                "NeuralODE", "LinearNeuralODE", "KANLinear", "PiecewiseLinearKAN"}
ONE_ENTRY_ONLY = {"ReduceMax", "ReduceMin", "ReduceProd", "ReduceLogSumExp"}               # over axes of size 1

FLAT, SEQUENCE, IMAGE = [1, 6], [1, 2, 3], [1, 2, 3, 4]       # several channels, and height is not width

node = helper.make_node
_rng = np.random.default_rng(0)


def floats(name, values):
    return numpy_helper.from_array(np.asarray(values, np.float32), name)


def ints(name, values):
    return numpy_helper.from_array(np.asarray(values, np.int64), name)


def weight(*shape):
    """Multiples of 1/4, moved off zero."""
    return _rng.integers(-6, 7, shape) / 4 + 0.125


FORMS = []      # (operator, name of the form, input shape, graph(opset) -> (nodes, constants), first and last opset)


def form(operator, name, shape, graph, first=1, last=99):
    FORMS.append((operator, name, shape, graph, first, last))


def plain(operator, name, shape, constants=(), first=1, last=99, **attributes):
    """One node over X and the constants."""
    inputs = ["X", *(c.name for c in constants)]
    form(operator, name, shape, lambda opset: ([node(operator, inputs, ["Y"], **attributes)], list(constants)),
         first, last)


def moved(operator, name, shape, since, constants, attributes, first=1, last=99, **both):
    """One node whose arguments are attributes before the opset `since`, and inputs from there on."""
    def graph(opset):
        if opset >= since:
            return [node(operator, ["X", *(c.name for c in constants)], ["Y"], **both)], constants
        return [node(operator, ["X"], ["Y"], **attributes, **both)], []
    form(operator, name, shape, graph, first, last)


# Element by element
for _name, _first in (("Relu", 1), ("LeakyRelu", 1), ("Sigmoid", 1), ("Tanh", 1), ("Sign", 9), ("Sin", 7), ("Cos", 7),
                      ("Neg", 1), ("Round", 11), ("Floor", 1), ("Ceil", 1), ("Identity", 1), ("Dropout", 1)):
    plain(_name, "flat", FLAT, first=_first)
    plain(_name, "image", IMAGE, first=_first)
plain("Erf", "flat", FLAT, first=9)
for _name in ("Sqrt", "Reciprocal"):                          # of values above 0
    form(_name, "of a sigmoid", IMAGE, lambda opset, name=_name: (
        [node("Sigmoid", ["X"], ["s"]), node(name, ["s"], ["Y"])], []))
moved("Clip", "two ends", FLAT, 11, [floats("low", -0.25), floats("high", 0.5)], {"min": -0.25, "max": 0.5})
plain("Pow", "square", FLAT, [floats("K", 2.0)])
plain("Softmax", "flat", FLAT, axis=1)
plain("Softmax", "channels of an image", IMAGE, axis=1)
form("Cast", "to float64 and back", FLAT, lambda opset: (
    [node("Cast", ["X"], ["d"], to=TensorProto.DOUBLE), node("Cast", ["d"], ["Y"], to=TensorProto.FLOAT)], []))

# Two operands
for _name in ("Add", "Sub", "Mul", "Div"):
    plain(_name, "constant per channel", IMAGE, [floats("K", np.abs(weight(1, 2, 1, 1)) + 1)])
    form(_name, "two computed operands", FLAT, lambda opset, name=_name: (
        [node("Sigmoid", ["X"], ["s"]), node(name, ["X", "s"], ["Y"])], []))

form("Expand", "a channel of one", [1, 1, 3], lambda opset: (
    [node("Expand", ["X", "S"], ["Y"])], [ints("S", [1, 2, 3])]), 8)

# Comparisons, and what reads them
for _name, _first in (("Less", 7), ("Greater", 7), ("LessOrEqual", 12), ("GreaterOrEqual", 12)):
    form(_name, "with a constant", FLAT, lambda opset, name=_name: (
        [node(name, ["X", "K"], ["c"]), node("Cast", ["c"], ["Y"], to=TensorProto.FLOAT)],
        [floats("K", weight(1, 6))]), _first)
form("Equal", "of a rounded value", FLAT, lambda opset: (
    [node("Round", ["X"], ["r"]), node("Equal", ["r", "K"], ["c"]), node("Cast", ["c"], ["Y"], to=TensorProto.FLOAT)],
    [floats("K", [[0, 1, 0, -1, 0, 1]])]), 11)
form("Where", "between two computed values", FLAT, lambda opset: (
    [node("Less", ["X", "K"], ["c"]), node("Neg", ["X"], ["m"]), node("Where", ["c", "m", "X"], ["Y"])],
    [floats("K", 0.25)]), 9)

# The sums of a normalization and of a GELU, as exporters write them out
form("Erf", "of a GELU", FLAT, lambda opset: (
    [node("Div", ["X", "root"], ["d"]), node("Erf", ["d"], ["e"]), node("Add", ["e", "one"], ["a"]),
     node("Mul", ["X", "a"], ["m"]), node("Mul", ["m", "half"], ["Y"])],
    [floats("root", 2 ** 0.5), floats("one", 1.0), floats("half", 0.5)]), 9)
form("Sqrt", "of an RMSNorm", SEQUENCE, lambda opset: (
    [node("Pow", ["X", "two"], ["p"]), node("ReduceMean", ["p"], ["m"], axes=[-1], keepdims=1),
     node("Add", ["m", "eps"], ["a"]), node("Sqrt", ["a"], ["r"]), node("Div", ["X", "r"], ["Y"])],
    [floats("two", 2.0), floats("eps", 1e-2)]), 7, 17)
plain("LayerNormalization", "sequence", SEQUENCE, [floats("scale", [1.5, 2, -1]), floats("bias", [0.5, -1, 0])],
      first=17, axis=-1, epsilon=1e-2)

# Linear layers
plain("Gemm", "weight and bias", FLAT, [floats("W", weight(6, 3)), floats("B", [0.5, 1, -1])])
plain("MatMul", "flat", FLAT, [floats("W", weight(6, 3))])
plain("MatMul", "sequence", SEQUENCE, [floats("W", weight(3, 4))])
plain("Conv", "image", IMAGE, [floats("W", weight(3, 2, 2, 2))])
plain("Conv", "pads, strides and groups", IMAGE, [floats("W", weight(4, 1, 2, 2))],
      pads=[1, 0, 0, 1], strides=[2, 1], group=2)
plain("Conv", "sequence", SEQUENCE, [floats("W", weight(3, 2, 2))])
plain("ConvTranspose", "strides", IMAGE, [floats("W", weight(2, 3, 2, 2))], strides=[2, 1])
plain("BatchNormalization", "image", IMAGE, [floats("scale", [1.5, 2]), floats("bias", [0.5, -1]),
                                             floats("mean", [1, 2]), floats("var", [2, 3])])

# Pooling and reductions
for _name in ("AveragePool", "MaxPool"):
    plain(_name, "2 by 2", IMAGE, kernel_shape=[2, 2])
    plain(_name, "pads and strides", IMAGE, kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[2, 1])
plain("GlobalAveragePool", "image", IMAGE)
moved("ReduceSum", "height and width", IMAGE, 13, [ints("A", [2, 3])], {"axes": [2, 3]})
moved("ReduceMean", "height and width", IMAGE, 18, [ints("A", [2, 3])], {"axes": [2, 3]}, keepdims=0)

# Shapes and places
plain("Flatten", "image", IMAGE)
plain("Reshape", "image to flat", IMAGE, [ints("S", [1, -1])])
plain("Transpose", "image", IMAGE, perm=[0, 2, 3, 1])
moved("Squeeze", "a channel of one", [1, 1, 5], 13, [ints("A", [1])], {"axes": [1]})
moved("Unsqueeze", "flat", FLAT, 13, [ints("A", [1])], {"axes": [1]})
moved("Slice", "image", IMAGE, 10, [ints("s", [1]), ints("e", [4]), ints("a", [3])],
      {"starts": [1], "ends": [4], "axes": [3]})
plain("Gather", "channels of an image", IMAGE, [ints("i", [1, 0])], axis=1)
moved("Pad", "image", IMAGE, 11, [ints("P", [0, 0, 1, 0, 0, 0, 2, 1])], {"pads": [0, 0, 1, 0, 0, 0, 2, 1]})
form("Concat", "channels of an image", IMAGE, lambda opset: (
    [node("Relu", ["X"], ["r"]), node("Concat", ["r", "X"], ["Y"], axis=1)], []))
form("Split", "parts of two sizes", FLAT, lambda opset: (
    ([node("Split", ["X", "n"], ["a", "b"], axis=1), node("Neg", ["b"], ["Y"])], [ints("n", [2, 4])]) if opset >= 13
    else ([node("Split", ["X"], ["a", "b"], axis=1, split=[2, 4]), node("Neg", ["b"], ["Y"])], [])))
plain("Resize", "nearest", IMAGE, [floats("roi", []), floats("scales", [1, 1, 2, 3])], first=11,
      coordinate_transformation_mode="asymmetric", nearest_mode="floor")
moved("Upsample", "nearest", IMAGE, 9, [floats("scales", [1, 1, 2, 3])], {"scales": [1.0, 1.0, 2.0, 3.0]}, 7, 9)

# Constants and shape arithmetic
form("Constant", "tensor", FLAT, lambda opset, value=weight(1, 6): (
    [node("Constant", [], ["K"], value=floats("", value)), node("Add", ["X", "K"], ["Y"])], []))
form("ConstantOfShape", "shape of a tensor", FLAT, lambda opset: (
    [node("Shape", ["X"], ["s"]), node("ConstantOfShape", ["s"], ["K"], value=floats("", [1.5])),
     node("Add", ["X", "K"], ["Y"])], []), 9)
form("Shape", "target of a Reshape", IMAGE, lambda opset: (
    [node("Relu", ["X"], ["r"]), node("Shape", ["r"], ["s"]), node("Gather", ["s", "zero"], ["b"], axis=0),
     node("Concat", ["b", "rest"], ["t"], axis=0), node("Reshape", ["r", "t"], ["Y"])],
    [ints("zero", [0]), ints("rest", [-1])]))


def write(folder, graph, shape, opset):
    """The file of a form, and a function that runs it in onnxruntime."""
    nodes, constants = graph(opset)

    def model(output_shape):
        x, y = (helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in (("X", shape), ("Y", output_shape)))
        made = helper.make_model(helper.make_graph(nodes, "form", [x], [y], constants),
                                 opset_imports=[helper.make_opsetid("", opset)])
        made.ir_version = 8
        return made

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(model(None).SerializeToString(), options, providers=["CPUExecutionProvider"])

    def run(x):
        return session.run(None, {"X": x.reshape(shape).astype(np.float32)})[0]

    path = folder / "form.onnx"
    onnx.save(model(run(np.zeros(shape)).shape), path)
    return path, run


def cases():
    changes = {}
    for schema in defs.get_all_schemas_with_history():
        if schema.domain == "":
            changes.setdefault(schema.name, set()).add(schema.since_version)
    for operator, name, shape, graph, first, last in FORMS:
        low, high = max(FIRST_OPSET, first), min(LAST_OPSET, last)
        for opset in sorted({low, high} | {v for v in changes[operator] if low <= v <= high}):
            yield pytest.param(graph, shape, opset, id=f"{operator}-{name}-{opset}")


@pytest.mark.parametrize("graph, shape, opset", list(cases()))
def test_a_claimed_operator_is_verified_and_sound(tmp_path, graph, shape, opset):
    """A claimed operator that n2v refuses, or a set that leaves out an output that onnxruntime computes. A threshold
    just inside the sampled outputs must not be proved, one far outside has to be, and one in their middle has to give
    a counterexample."""
    path, run = write(tmp_path, graph, shape, opset)
    net, rng = n2v.NeuralNetwork.from_onnx(path), np.random.default_rng(1)
    size = int(np.prod(shape))
    lb = rng.integers(-4, 4, size) / 4 + 0.1                 # Sign, Round and Floor do not jump at an end
    ub = lb + rng.integers(1, 6, size) / 4
    inside = lb + (ub - lb) * rng.random((200, size))
    corners = np.where(rng.random((200, size)) < 0.5, lb, ub)
    outputs = np.stack([run(x).astype(np.float64).ravel() for x in (*inside, *corners)])
    count = outputs.shape[1]
    for entry in {0, count // 2, count - 1}:
        for sign in (1, -1):
            lowest, width = (sign * outputs[:, entry]).min(), np.ptp(outputs[:, entry])
            for threshold, method, verdict in ((lowest + 1e-3 * width + 2e-5, "approx", "UNKNOWN"),
                                               (lowest - 4 * width - 3, "approx", "UNSAT"),
                                               (lowest + width / 2 + 1e-3, "falsify", "SAT")):
                unsafe = HalfSpace(sign * np.eye(count)[[entry]], np.array([[threshold]]))
                result = n2v.verify(net, Spec.from_box(lb, ub, unsafe), methods=(method,))
                assert result.verdict == verdict, (entry, sign, result.stages)


def test_every_claimed_operator_has_a_form():
    """An operator that is added to the list without a run."""
    operators = CAPABILITIES["onnx-operators"]
    assert operators == sorted(set(operators))
    assert set(operators) == {operator for operator, *_ in FORMS}


def test_every_layer_type_with_a_rule_is_claimed_or_excluded(tmp_path):
    """A new rule in n2v that `supports` does not tell, or an exclusion that no longer holds."""
    rules = {word for word, _, _ in RULES}
    seen = set()
    for _, _, shape, graph, first, last in FORMS:
        path, _ = write(tmp_path, graph, shape, min(max(13, first), last))
        seen |= {word for _, word, _, _ in n2v.check_support(n2v.NeuralNetwork.from_onnx(path)).layers}
    excluded = PYTORCH_ONLY | ONE_ENTRY_ONLY
    new, stale = sorted(rules - seen - excluded), sorted(excluded - (rules - seen))
    assert not new, (f"{new} have a rule and no operator that `n2v supports` names. For a layer that an ONNX file can "
                     f"hold, add the operator to CAPABILITIES and a form to FORMS, else add it to PYTORCH_ONLY")
    assert not stale, f"{stale} are excluded and have no rule any more, or a form in FORMS"
