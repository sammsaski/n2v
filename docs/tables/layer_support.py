"""Write the tables of the layer support reference into a folder.

    python docs/tables/layer_support.py OUT_DIR

Every table comes from the tool. A network of one layer is built for each PyTorch module and each ONNX
operator listed below; an ONNX operator becomes a file of one node in a temporary folder, which is removed at
the end. `n2v.check_support` names the rule of that layer for each set type and method, and a run of
`n2v.reach` on a small input set confirms each answer: the script stops where the two differ. The column
"form" (flat sets, image sets or both) is read from the table of rules that check_support itself reads.

Files written (Markdown, included by the pages under docs/reference):
    layer_support_<group>.md  layer types against set types and methods, one file per group of GROUPS
    layer_rules.md        the rules of each layer type, linked to their API entries
    pytorch_modules.md    PyTorch modules and the layer type n2v reads
    pytorch_calls.md      function and method calls in a forward: those a run answers, and examples it refuses
    onnx_operators.md     ONNX operators that have a rule
    onnx_without_rule.md  ONNX operators that load but have no rule
    two_operands.md       Add, Sub, Mul, Div, MatMul and Concat of two computed operands, by runs
    pow_exponents.md      Pow by its exponent, by runs
    named_but_refused.md  the cells of the last two tables where check_support names a rule and the run refuses
"""

import os
import sys
import tempfile
import warnings

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

import n2v
from n2v.nn import KANLinear, NeuralODE
from n2v.reachability.registry import RULES

warnings.filterwarnings("ignore")
torch.manual_seed(0)

# The set types of check_support, each with the image form that its column covers.
SET_TYPES = (n2v.Star, n2v.Zono, n2v.Box, n2v.Hexatope, n2v.Octatope)
IMAGE_FORM = {n2v.Star: n2v.ImageStar, n2v.Zono: n2v.ImageZono}
HEADERS = {n2v.Star: "Star, ImageStar", n2v.Zono: "Zono, ImageZono", n2v.Box: "Box",
           n2v.Hexatope: "Hexatope", n2v.Octatope: "Octatope"}

# The layer types in the order of the tables, by group: the name of the group's file, then its layer types.
GROUPS = (
    ("affine", ("Linear", "Conv1d", "Conv2d", "ConvTranspose2d", "BatchNorm", "AvgPool2d",
                       "GlobalAvgPool")),
    ("activations", ("ReLU", "LeakyReLU", "Sigmoid", "Tanh", "GELU", "SiLU", "Erf", "Clip", "Sign", "Sin", "Cos",
                     "Sqrt", "Reciprocal", "Softmax", "LinearNeuralODE", "NeuralODE", "PiecewiseLinearKAN",
                     "KANLinear")),
    ("normalization", ("LayerNorm", "RMSNorm")),
    ("pooling_and_image_layout", ("MaxPool2d", "Pad", "Upsample")),
    ("shape_and_selection", ("Flatten", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Slice", "Gather",
                             "Split", "Concat", "Identity", "Dropout", "Cast")),
    ("arithmetic", ("Neg", "Add", "Sub", "Mul", "Div", "MatMul", "Pow")),
    ("comparison", ("Compare", "Where")),
    ("reductions", ("ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceLogSumExp")),
    ("rounding", ("Round", "Floor", "Ceil")),
)

# The layer types of a graph neural network. Their rules take a GraphStar, and check_support reads the graph of an
# n2v.NeuralNetwork, so their cells are read from the table of rules. ReLU is listed with them for its rules on a
# GraphStar.
GRAPH_LAYERS = ("GCNConv", "SAGEConv", "GINEConv", "GlobalAddPool", "GlobalMeanPool")


# ---------------------------------------------------------------------------
# Probes: networks of one layer
# ---------------------------------------------------------------------------

class Call(nn.Module):
    """A model whose forward is one function or method call."""

    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, x):
        return self.function(x)


def torch_probe(module, input_size):
    """A NeuralNetwork of one PyTorch module, in evaluation mode."""
    return n2v.NeuralNetwork(nn.Sequential(module).eval(), input_size=input_size)


def onnx_probe(folder, name, nodes, in_shape, out_shape, constants=(), opset=13):
    """A NeuralNetwork loaded from an ONNX file of the given nodes, input X and output Y."""
    graph = helper.make_graph(nodes, name, [helper.make_tensor_value_info("X", TensorProto.FLOAT, in_shape)],
                              [helper.make_tensor_value_info("Y", TensorProto.FLOAT, out_shape)],
                              initializer=list(constants))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    path = os.path.join(folder, name.replace(" ", "_") + ".onnx")
    onnx.save(model, path)
    return n2v.NeuralNetwork.from_onnx(path)


def floats(name, values):
    return numpy_helper.from_array(np.asarray(values, dtype=np.float32), name)


def ints(name, values):
    return numpy_helper.from_array(np.asarray(values, dtype=np.int64), name)


node = helper.make_node
FLAT = (4,)
IMAGE = (1, 4, 4)       # channels, height, width, as torch reads it
rng = np.random.default_rng(0)


def pytorch_modules():
    """(label, network, input form) for each PyTorch module that has a layer type."""
    return [
        ("nn.Linear", torch_probe(nn.Linear(4, 3), FLAT), "flat"),
        ("nn.Conv1d", torch_probe(nn.Conv1d(1, 2, 3), (1, 6)), "flat"),
        ("nn.Conv2d", torch_probe(nn.Conv2d(1, 2, 3), IMAGE), "image"),
        ("nn.ConvTranspose2d", torch_probe(nn.ConvTranspose2d(1, 2, 3), IMAGE), "image"),
        ("nn.BatchNorm1d", torch_probe(nn.BatchNorm1d(4), FLAT), "flat"),
        ("nn.BatchNorm2d", torch_probe(nn.BatchNorm2d(1), IMAGE), "image"),
        ("nn.AvgPool2d", torch_probe(nn.AvgPool2d(2), IMAGE), "image"),
        ("nn.AdaptiveAvgPool2d", torch_probe(nn.AdaptiveAvgPool2d(1), IMAGE), "image"),
        ("nn.ReLU", torch_probe(nn.ReLU(), FLAT), "flat"),
        ("nn.LeakyReLU", torch_probe(nn.LeakyReLU(0.1), FLAT), "flat"),
        ("nn.Sigmoid", torch_probe(nn.Sigmoid(), FLAT), "flat"),
        ("nn.Tanh", torch_probe(nn.Tanh(), FLAT), "flat"),
        ("n2v.nn.NeuralODE, nonlinear", torch_probe(NeuralODE(nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 4)), time=0.1), FLAT), "flat"),
        ("n2v.nn.NeuralODE, linear", torch_probe(NeuralODE(nn.Linear(4, 4)), FLAT), "flat"),
        ("nn.GELU", torch_probe(nn.GELU(), FLAT), "flat"),
        ("nn.SiLU", torch_probe(nn.SiLU(), FLAT), "flat"),
        ("nn.ReLU6", torch_probe(nn.ReLU6(), FLAT), "flat"),
        ("nn.Hardtanh", torch_probe(nn.Hardtanh(), FLAT), "flat"),
        ("nn.LayerNorm", torch_probe(nn.LayerNorm(4), FLAT), "flat"),
        ("nn.Softmax", torch_probe(nn.Softmax(dim=1), FLAT), "flat"),
        ("n2v.nn.KANLinear, order 1 without base branch",
         torch_probe(KANLinear(4, 3, grid_size=2, spline_order=1, use_base=False), FLAT), "flat"),
        ("n2v.nn.KANLinear, any other", torch_probe(KANLinear(4, 3), FLAT), "flat"),
        ("nn.MaxPool2d", torch_probe(nn.MaxPool2d(2), IMAGE), "image"),
        ("nn.ZeroPad2d", torch_probe(nn.ZeroPad2d(1), IMAGE), "image"),
        ("nn.ConstantPad2d", torch_probe(nn.ConstantPad2d(1, 0.5), IMAGE), "image"),
        ("nn.ReflectionPad2d", torch_probe(nn.ReflectionPad2d(1), IMAGE), "image"),
        ("nn.ReplicationPad2d", torch_probe(nn.ReplicationPad2d(1), IMAGE), "image"),
        ("nn.CircularPad2d", torch_probe(nn.CircularPad2d(1), IMAGE), "image"),
        ("nn.Upsample", torch_probe(nn.Upsample(scale_factor=2), IMAGE), "image"),
        ("nn.Flatten", torch_probe(nn.Flatten(), FLAT), "flat"),
        ("nn.Identity", torch_probe(nn.Identity(), FLAT), "flat"),
        ("nn.Dropout", torch_probe(nn.Dropout(0.5), FLAT), "flat"),
        ("nn.Dropout2d", torch_probe(nn.Dropout2d(0.5), IMAGE), "image"),
    ]


def onnx_operators(folder):
    """(label, network, input form) for each ONNX operator that has a rule, one operand computed."""
    def flat(name, nodes, out_shape, constants=(), in_shape=(1, 4), opset=13):
        return name, onnx_probe(folder, name, nodes, list(in_shape), list(out_shape), constants, opset), "flat"

    def image(name, nodes, out_shape, constants=(), opset=13):
        return name, onnx_probe(folder, name, nodes, [1, 1, 4, 4], list(out_shape), constants, opset), "image"

    unary = [(op, node(op, ["X"], ["Y"])) for op in
             ("Relu", "Sigmoid", "Tanh", "Sign", "Sin", "Cos", "Neg", "Round", "Floor", "Ceil", "Identity",
              "Dropout", "Erf", "Sqrt", "Reciprocal")]
    probes = [
        flat("Gemm", [node("Gemm", ["X", "W", "B"], ["Y"], transB=1)], (1, 3),
             [floats("W", rng.normal(size=(3, 4))), floats("B", rng.normal(size=3))]),
        flat("Conv", [node("Conv", ["X", "W"], ["Y"])], (1, 2, 4), [floats("W", rng.normal(size=(2, 1, 3)))],
             in_shape=(1, 1, 6)),
        image("Conv", [node("Conv", ["X", "W"], ["Y"])], (1, 2, 2, 2), [floats("W", rng.normal(size=(2, 1, 3, 3)))]),
        image("ConvTranspose", [node("ConvTranspose", ["X", "W"], ["Y"])], (1, 2, 6, 6),
              [floats("W", rng.normal(size=(1, 2, 3, 3)))]),
        image("BatchNormalization", [node("BatchNormalization", ["X", "s", "b", "m", "v"], ["Y"])], (1, 1, 4, 4),
              [floats("s", [2.0]), floats("b", [0.5]), floats("m", [0.1]), floats("v", [1.5])]),
        image("AveragePool", [node("AveragePool", ["X"], ["Y"], kernel_shape=[2, 2], strides=[2, 2])],
              (1, 1, 2, 2)),
        image("GlobalAveragePool", [node("GlobalAveragePool", ["X"], ["Y"])], (1, 1, 1, 1)),
        flat("LeakyRelu", [node("LeakyRelu", ["X"], ["Y"], alpha=0.1)], (1, 4)),
        flat("Softmax", [node("Softmax", ["X"], ["Y"], axis=1)], (1, 4)),
        image("MaxPool", [node("MaxPool", ["X"], ["Y"], kernel_shape=[2, 2], strides=[2, 2])], (1, 1, 2, 2)),
        image("Pad", [node("Pad", ["X", "P"], ["Y"])], (1, 1, 6, 6), [ints("P", [0, 0, 1, 1, 0, 0, 1, 1])]),
        image("Resize", [node("Resize", ["X", "", "S"], ["Y"], mode="nearest")], (1, 1, 8, 8),
              [floats("S", [1, 1, 2, 2])]),
        image("Upsample", [node("Upsample", ["X", "S"], ["Y"], mode="nearest")], (1, 1, 8, 8),
              [floats("S", [1, 1, 2, 2])], opset=9),
        flat("Flatten", [node("Flatten", ["X"], ["Y"], axis=1)], (1, 4), in_shape=(1, 2, 2)),
        flat("Reshape", [node("Reshape", ["X", "S"], ["Y"])], (1, 2, 2), [ints("S", [1, 2, 2])]),
        flat("Expand", [node("Expand", ["X", "S"], ["Y"])], (1, 2, 4), [ints("S", [1, 2, 4])], in_shape=(1, 1, 4)),
        flat("Transpose", [node("Transpose", ["X"], ["Y"], perm=[0, 2, 1])], (1, 3, 2), in_shape=(1, 2, 3)),
        flat("Squeeze", [node("Squeeze", ["X", "A"], ["Y"])], (1, 4), [ints("A", [1])], in_shape=(1, 1, 4)),
        flat("Unsqueeze", [node("Unsqueeze", ["X", "A"], ["Y"])], (1, 1, 4), [ints("A", [1])]),
        flat("Slice", [node("Slice", ["X", "S", "E", "A"], ["Y"])], (1, 2),
             [ints("S", [1]), ints("E", [3]), ints("A", [1])]),
        flat("Gather", [node("Gather", ["X", "I"], ["Y"], axis=1)], (1, 2), [ints("I", [0, 2])]),
        flat("Split", [node("Split", ["X"], ["A", "B"], axis=1), node("Neg", ["A"], ["Y"])], (1, 2)),
        flat("Concat", [node("Concat", ["X", "K"], ["Y"], axis=1)], (1, 6), [floats("K", [[1.0, 2.0]])]),
        flat("Cast", [node("Cast", ["X"], ["Y"], to=TensorProto.FLOAT)], (1, 4)),
        flat("Add", [node("Add", ["X", "K"], ["Y"])], (1, 4), [floats("K", [1, 2, 3, 4])]),
        flat("Sub", [node("Sub", ["X", "K"], ["Y"])], (1, 4), [floats("K", [1, 2, 3, 4])]),
        flat("Mul", [node("Mul", ["X", "K"], ["Y"])], (1, 4), [floats("K", [1, 2, 3, 4])]),
        flat("Div", [node("Div", ["X", "K"], ["Y"])], (1, 4), [floats("K", [1, 2, 3, 4])]),
        flat("MatMul", [node("MatMul", ["X", "W"], ["Y"])], (1, 3), [floats("W", rng.normal(size=(4, 3)))]),
        flat("Pow", [node("Pow", ["X", "K"], ["Y"])], (1, 4), [floats("K", 2.0)]),
        flat("Cast to bool", [node("Cast", ["X"], ["B"], to=TensorProto.BOOL),
                              node("Cast", ["B"], ["Y"], to=TensorProto.FLOAT)], (1, 4)),
        flat("Where", [node("Where", ["M", "X", "K"], ["Y"])], (1, 4),
             [numpy_helper.from_array(np.array([[True, False, True, False]]), "M"), floats("K", [1, 2, 3, 4])]),
        flat("ReduceSum", [node("ReduceSum", ["X", "A"], ["Y"], keepdims=1)], (1, 1), [ints("A", [1])]),
        flat("ReduceMean", [node("ReduceMean", ["X"], ["Y"], axes=[1], keepdims=1)], (1, 1)),
    ]
    for op in ("ReduceMax", "ReduceMin", "ReduceProd", "ReduceLogSumExp"):
        probes.append(flat(op, [node(op, ["X"], ["Y"], axes=[1], keepdims=1)], (1, 1, 4), in_shape=(1, 1, 4)))
    for op in ("Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual"):
        probes.append(flat(op, [node(op, ["X", "K"], ["B"]), node("Cast", ["B"], ["Y"], to=TensorProto.FLOAT)],
                           (1, 4), [floats("K", [1, 2, 3, 4])]))
    probes += [flat(op, [unary_node], (1, 4)) for op, unary_node in unary]
    probes += [
        flat("Clip", [node("Clip", ["X", "lo", "hi"], ["Y"])], (1, 4), [floats("lo", 0.0), floats("hi", 1.0)]),
        flat("LayerNormalization", [node("LayerNormalization", ["X", "s", "b"], ["Y"], axis=-1)], (1, 4),
             [floats("s", np.ones(4)), floats("b", np.zeros(4))], opset=17),
        flat("Pow, ReduceMean, Add, Sqrt, Div of an RMSNorm",
             [node("Pow", ["X", "two"], ["s"]), node("ReduceMean", ["s"], ["m"], axes=[-1], keepdims=1),
              node("Add", ["m", "eps"], ["a"]), node("Sqrt", ["a"], ["r"]), node("Div", ["X", "r"], ["Y"])],
             (1, 4), [floats("two", 2.0), floats("eps", 1e-5)]),
        flat("Div, Erf, Add, Mul, Mul of a GELU",
             [node("Div", ["X", "root"], ["t"]), node("Erf", ["t"], ["e"]), node("Add", ["e", "one"], ["b"]),
              node("Mul", ["X", "b"], ["p"]), node("Mul", ["p", "half"], ["Y"])],
             (1, 4), [floats("root", 2.0 ** 0.5), floats("one", 1.0), floats("half", 0.5)]),
    ]
    return probes


def onnx_operators_without_rule(folder):
    """(label, network) for ONNX operators that load but have no rule."""
    def flat(name, nodes, out_shape=(1, 4), constants=(), opset=13):
        return name, onnx_probe(folder, name, nodes, [1, 4], list(out_shape), constants, opset)

    probes = [flat(op, [node(op, ["X"], ["Y"])]) for op in
              ("Abs", "Exp", "Log", "Elu", "Softplus", "HardSigmoid")]
    probes += [
        flat("LogSoftmax", [node("LogSoftmax", ["X"], ["Y"], axis=1)]),
        flat("Max", [node("Max", ["X", "K"], ["Y"])], constants=[floats("K", np.zeros(4))]),
        flat("Min", [node("Min", ["X", "K"], ["Y"])], constants=[floats("K", np.zeros(4))]),
        flat("Tile", [node("Tile", ["X", "S"], ["Y"])], (1, 8), [ints("S", [1, 2])]),
        flat("QuantizeLinear, DequantizeLinear",
             [node("QuantizeLinear", ["X", "sc", "zp"], ["Q"]), node("DequantizeLinear", ["Q", "sc", "zp"], ["Y"])],
             constants=[floats("sc", 0.1), numpy_helper.from_array(np.asarray(0, dtype=np.uint8), "zp")]),
    ]
    return probes


def two_operand_probes(folder):
    """(operation, operands, network, shape of X) for operations of two computed operands."""
    def make(op, operands, in_shape, out_shape, axis=None):
        attributes = {} if axis is None else {"axis": axis}
        if operands == "two branches":
            nodes = [node("Relu", ["X"], ["R"]), node(op, ["R", "X"], ["Y"], **attributes)]
        else:
            nodes = [node(op, ["X", "X"], ["Y"], **attributes)]
        net = onnx_probe(folder, f"{op} {operands}", nodes, list(in_shape), list(out_shape))
        return op, operands, net, in_shape

    probes = []
    for op in ("Add", "Sub", "Mul", "Div"):
        for operands in ("one branch", "two branches"):
            probes.append(make(op, operands, (1, 4), (1, 4)))
    for operands in ("one branch", "two branches"):
        probes.append(make("Concat", operands, (1, 4), (1, 8), axis=1))
    for operands in ("one branch", "two branches"):
        probes.append(make("MatMul", operands, (1, 2, 2), (1, 2, 2)))
    return probes


POW_EXPONENTS = (0.0, 1.0, 2.0, 3.0, 0.5)
POW_SET_TYPES = (n2v.Star, n2v.Zono, n2v.Box)


def pow_probes(folder):
    """(operation, network) for a Pow layer with a constant exponent, and with a constant base."""
    probes = [(f"x ** {exponent:g}", onnx_probe(folder, f"Pow {exponent}", [node("Pow", ["X", "K"], ["Y"])],
                                                [1, 4], [1, 4], [floats("K", exponent)]))
              for exponent in POW_EXPONENTS]
    return probes + [("2 ** x", onnx_probe(folder, "Pow base 2", [node("Pow", ["K", "X"], ["Y"])], [1, 4], [1, 4],
                                           [floats("K", 2.0)]))]


# The calls in a forward that the table of calls shows: each answered by a run.
ANSWERED_CALLS = (
    ("F.relu(x)", lambda x: F.relu(x)),
    ("torch.relu(x)", lambda x: torch.relu(x)),
    ("torch.sigmoid(x)", lambda x: torch.sigmoid(x)),
    ("torch.tanh(x)", lambda x: torch.tanh(x)),
    ("F.leaky_relu(x, 0.1)", lambda x: F.leaky_relu(x, 0.1)),
    ("F.gelu(x)", lambda x: F.gelu(x)),
    ("F.silu(x)", lambda x: F.silu(x)),
    ("F.sigmoid(x)", lambda x: F.sigmoid(x)),
    ("F.softmax(x, dim=1)", lambda x: F.softmax(x, dim=1)),
    ("torch.clamp(x, 0, 1)", lambda x: torch.clamp(x, 0, 1)),
    ("F.relu6(x)", lambda x: F.relu6(x)),
    ("x + 1", lambda x: x + 1),
    ("0.1 * x", lambda x: 0.1 * x),
    ("x / 2", lambda x: x / 2),
    ("-x", lambda x: -x),
    ("x ** 2", lambda x: x ** 2),
    ("x + F.relu(x)", lambda x: x + F.relu(x)),
    ("x * torch.sigmoid(x)", lambda x: x * torch.sigmoid(x)),
    ("torch.cat((x, -x), dim=1)", lambda x: torch.cat((x, -x), dim=1)),
    ("x.mean(dim=1, keepdim=True)", lambda x: x.mean(dim=1, keepdim=True)),
    ("x.unsqueeze(1)", lambda x: x.unsqueeze(1)),
    ("torch.flatten(x, 1)", lambda x: torch.flatten(x, 1)),
    ("x.flatten(1)", lambda x: x.flatten(1)),
    ("x.view(x.size(0), -1)", lambda x: x.view(x.size(0), -1)),
    ("x.reshape(1, 4)", lambda x: x.reshape(1, 4)),
    ("F.dropout(x, 0.5, training=False)", lambda x: F.dropout(x, 0.5, training=False)),
    ("x.clone()", lambda x: x.clone()),
    ("x.detach()", lambda x: x.detach()),
    ("x.contiguous()", lambda x: x.contiguous()),
    ("x.float()", lambda x: x.float()),
    ("x.double()", lambda x: x.double()),
    ("x.to(torch.float64)", lambda x: x.to(torch.float64)),
)

# Calls that a run refuses, as examples.
REFUSED_CALLS = (
    ("x[:, :2]", lambda x: x[:, :2]),
    ("torch.exp(x)", lambda x: torch.exp(x)),
    ("torch.maximum(x, -x)", lambda x: torch.maximum(x, -x)),
    ("torch.add(x, x, alpha=2)", lambda x: torch.add(x, x, alpha=2)),
    ("F.softplus(x)", lambda x: F.softplus(x)),
    ("x.add_(1)", lambda x: x.add_(1)),
    ("F.linear(x, w)", lambda x: F.linear(x, torch.ones(2, 4))),
)


# ---------------------------------------------------------------------------
# What check_support says and what a run does
# ---------------------------------------------------------------------------

def layer(net, position=0):
    """The reference and the type of the layer that a probe is about: its first layer, or the layer at
    `position` in the order of the graph."""
    reference, word, _, _ = n2v.check_support(net).layers[position]
    return reference, word


def support(net, set_type, method, position=0):
    """The rule that check_support names for the layer at `position`, or None."""
    return n2v.check_support(net, method=method, set_type=set_type).layers[position][3]


def input_shape(net):
    """The shape of one input without the batch axis: the input size of a PyTorch probe, or what the ONNX
    file declares."""
    if net.input_size is not None:
        return tuple(net.input_size)
    return tuple(net.model.meta["onnx_input_shape"][1:])


def input_set(set_type, form, net, low=-1.0, high=1.0):
    """A small input set of the type, in the probe's form. An image set is stored as (height, width,
    channels); a set type without an image form gets the flat set of the same entries."""
    shape = input_shape(net)
    if form == "image" and set_type in IMAGE_FORM:
        channels, height, width = shape
        image = (height, width, channels)
        return IMAGE_FORM[set_type].from_bounds(np.full(image, low), np.full(image, high))
    size = int(np.prod(shape))
    return set_type.from_bounds(np.full(size, low), np.full(size, high))


def ran(net, set_type, method, form, low=-1.0, high=1.0, position=0):
    """The rule that a run ran at the layer at `position` when that layer's method is `method`, or None where
    the run refuses. The method exact is asked for the whole run on a Star; on the other set types the run is
    'approx' with the method of that layer set by layer_methods."""
    reference, _ = layer(net, position)
    if set_type is n2v.Star:
        config = n2v.ReachConfig(method=method)
    else:
        config = n2v.ReachConfig(method="approx", layer_methods={reference: method})
    try:
        result = n2v.reach(net, input_set(set_type, form, net, low, high), config.method, config=config)
    except NotImplementedError:
        return None
    return next(row.rule for row in result.record.layers if row.reference == reference)


def cell_text(exact_rule, approx_rule):
    if exact_rule and approx_rule and exact_rule != approx_rule:
        return "exact, approx"
    if exact_rule:
        return "exact"
    if approx_rule:
        return "approx"
    return "–"


def form_of(word):
    """'flat', 'image' or 'flat or image': the forms of the Star and Zono families that have a rule."""
    classes = {set_class for (rule_word, set_class, _) in RULES if rule_word == word}
    image = bool(classes & {n2v.ImageStar, n2v.ImageZono})
    flat = bool(classes & {n2v.Star, n2v.Zono, n2v.Box, n2v.Hexatope, n2v.Octatope})
    return "flat or image" if image and flat else ("image" if image else "flat")


def rule_link(name):
    """The rule name as a link to its entry on the API page of the layer rules."""
    modules = {function.__name__: function.__module__ for function in RULES.values()}
    return f"[`{name}`](#{modules[name]}.{name})"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def first_line(error):
    return str(error).splitlines()[0]


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------

# The range of the input where it is not [-1, 1]: these functions have no value at some of its points.
RANGE = {"Sqrt": (1.0, 2.0), "Reciprocal": (1.0, 2.0)}


def layer_cells(probes):
    """For each layer type, its cells by set type: (exact rule, approx rule), from check_support and confirmed by
    a run. Probes of one layer type must agree."""
    cells, sources = {}, {}
    for label, net, form in probes:
        _, word = layer(net)
        row = {}
        for set_type in SET_TYPES:
            pair = []
            for method in ("exact", "approx"):
                named = support(net, set_type, method)
                done = ran(net, set_type, method, form, *RANGE.get(word, (-1.0, 1.0)))
                if named != done:
                    raise SystemExit(f"{label} on a {set_type.__name__}, method {method}: check_support names "
                                     f"{named}, the run ran {done}")
                pair.append(named)
            row[set_type] = tuple(pair)
        if word in cells and cells[word] != row:
            raise SystemExit(f"{label} and {sources[word]} are both {word} and differ")
        cells[word], sources[word] = row, label
    return cells


def write_layer_support(out, cells):
    ordered = [word for _, words in GROUPS for word in words]
    known = {word for word, _, _ in RULES} - set(GRAPH_LAYERS)
    if set(ordered) != set(cells) or set(ordered) != known:
        raise SystemExit(f"the groups list {sorted(set(ordered) ^ set(cells))} and the rules "
                         f"{sorted(set(ordered) ^ known)} differently")
    for group, words in GROUPS:
        rows = [[word, form_of(word)] + [cell_text(*cells[word][set_type]) for set_type in SET_TYPES]
                for word in words]
        write(out, f"layer_support_{group}.md", table(["Layer type", "Form"] + [HEADERS[s] for s in SET_TYPES], rows))

    rows = []
    for _, words in GROUPS:
        for word in words:
            names = []
            for set_type in SET_TYPES:
                for set_class in (set_type, IMAGE_FORM.get(set_type)):
                    for method in ("exact", "approx"):
                        rule = RULES.get((word, set_class, method))
                        if rule is not None and rule.__name__ not in names:
                            names.append(rule.__name__)
            rows.append([word, ", ".join(rule_link(name) for name in names)])
    graph_rows = []
    for word in GRAPH_LAYERS + ("ReLU",):
        exact, approx = (RULES.get((word, n2v.GraphStar, method)) for method in ("exact", "approx"))
        if exact is None and approx is None:
            raise SystemExit(f"{word} has no rule on a GraphStar")
        graph_rows.append([word, cell_text(exact, approx)])
        if word in GRAPH_LAYERS:
            rows.append([word, ", ".join(rule_link(rule.__name__) for rule in (exact, approx) if rule is not None)])
    write(out, "layer_support_graph.md", table(["Layer type", "GraphStar"], graph_rows))
    write(out, "layer_rules.md", table(["Layer type", "Rules"], rows))


def write_sources(out, modules, operators):
    rows = [[f"`{label}`", layer(net)[1]] for label, net, _ in modules]
    write(out, "pytorch_modules.md", table(["PyTorch module", "Layer type"], rows))
    rows = []
    for label, net, _ in operators:
        rows.append((layer(net)[1], label))
    order = {word: i for i, word in enumerate(w for _, words in GROUPS for w in words)}
    rows.sort(key=lambda row: (order[row[0]], row[1]))
    write(out, "onnx_operators.md", table(["ONNX operator", "Layer type"], [[f"`{op}`", word] for word, op in rows]))


def write_without_rule(out, probes):
    rows = []
    for label, net in probes:
        report = n2v.check_support(net)
        missing = [reference for reference, _, _, rule in report.layers if rule is None]
        if report.supported or not missing:
            raise SystemExit(f"{label} has a rule; move it to the operators with a rule")
        try:
            n2v.reach(net, input_set(n2v.Star, "flat", net), "approx")
        except NotImplementedError:
            pass
        else:
            raise SystemExit(f"a run of {label} is not refused")
        words = ", ".join(dict.fromkeys(word for _, word, _, rule in report.layers if rule is None))
        rows.append([", ".join(f"`{op}`" for op in label.split(", ")), words])
    write(out, "onnx_without_rule.md", table(["ONNX operator", "Layer type that n2v prints"], rows))


def write_calls(out):
    rows = []
    for label, function in ANSWERED_CALLS:
        net = n2v.NeuralNetwork(Call(function).eval(), input_size=FLAT)
        result = n2v.reach(net, n2v.Star.from_bounds(-np.ones(4), np.ones(4)), "approx")
        reference = n2v.check_support(net).layers[-1][0]
        rule = next(row.rule for row in result.record.layers if row.reference == reference)
        word = n2v.check_support(net).layers[-1][1]
        rows.append([f"`{label}`", word, f"`{rule}`"])
    answered = table(["Call", "Layer type that n2v prints", "What ran on a Star, method 'approx'"], rows)
    rows = []
    for label, function in REFUSED_CALLS:
        net = n2v.NeuralNetwork(Call(function).eval(), input_size=FLAT)
        if n2v.check_support(net).supported:
            raise SystemExit(f"check_support finds no gap in {label}")
        try:
            n2v.reach(net, n2v.Star.from_bounds(-np.ones(4), np.ones(4)), "approx")
        except NotImplementedError as error:
            rows.append([f"`{label}`", f"{type(error).__name__}: {first_line(error)}"])
        else:
            raise SystemExit(f"a run of {label} is not refused")
    refused = table(["Call", "The refusal of the run"], rows)
    write(out, "pytorch_calls.md", answered)
    write(out, "pytorch_calls_refused.md", refused)


def run_cells(label, net, set_types, position, refused):
    """The cell text of each set type from runs on an input set within [1, 2]. A rule that check_support
    names and the run refuses is added to `refused`; a rule that a run ran and check_support does not name
    stops the script."""
    cells = []
    for set_type in set_types:
        rules = []
        for method in ("exact", "approx"):
            named = support(net, set_type, method, position)
            done = ran(net, set_type, method, "flat", 1.0, 2.0, position)
            if done is not None and named != done:
                raise SystemExit(f"{label} on a {set_type.__name__}, method {method}: a run ran {done}, "
                                 f"check_support names {named}")
            if named is not None and done is None:
                refused.append([label, HEADERS[set_type], method, f"`{named}`"])
            rules.append(done)
        cells.append(cell_text(*rules))
    return cells


def write_two_operands(out, probes, refused):
    rows = []
    for op, operands, net, shape in probes:
        rows.append([op, operands] + run_cells(f"{op}, {operands}", net, SET_TYPES, -1, refused))
    write(out, "two_operands.md", table(["Operation", "Operands"] + [HEADERS[s] for s in SET_TYPES], rows))


def write_pow(out, probes, refused):
    rows = [[operation] + run_cells(f"Pow, {operation}", net, POW_SET_TYPES, 0, refused)
            for operation, net in probes]
    write(out, "pow_exponents.md", table(["Operation"] + [HEADERS[s] for s in POW_SET_TYPES], rows))


def write(out, name, text):
    with open(os.path.join(out, name), "w") as handle:
        handle.write(text)
    print("wrote", name)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python docs/tables/layer_support.py OUT_DIR")
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        modules = pytorch_modules()
        operators = onnx_operators(folder)
        cells = layer_cells(modules + operators)
        write_layer_support(out, cells)
        write_sources(out, modules, operators)
        write_without_rule(out, onnx_operators_without_rule(folder))
        refused = []
        write_two_operands(out, two_operand_probes(folder), refused)
        write_pow(out, pow_probes(folder), refused)
        merged = {}
        for label, set_name, method, rule in refused:
            merged.setdefault((label, set_name, rule), []).append(method)
        rows = [[label, set_name, ", ".join(methods), rule] for (label, set_name, rule), methods in merged.items()]
        write(out, "named_but_refused.md", table(["Layer", "Set type", "Method", "check_support names"], rows))
    write_calls(out)


if __name__ == "__main__":
    main()
