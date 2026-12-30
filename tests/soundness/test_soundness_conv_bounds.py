"""Soundness of the bounds and proofs of ``n2v.nn.conv_bounds``, the engine for ReLU networks with convolutions.

Every bound is compared with values that the network really takes: at random points of the box, at its corners, and
at points that gradient descent pushes toward the bound. The networks are small random residual networks, written as
ONNX files with the layers of ``cifar100_2024``: normalization, a first convolution without padding, convolutions
with stride 2 that leave a row unread, and sums with and without a convolution in the second branch.
"""
import weakref
from fractions import Fraction

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from n2v.nn import conv_bounds as cb
from n2v.nn import split_search as sp
from n2v.sets import HalfSpace

F64 = torch.float64
SHAPE, OUT = (2, 10, 10), 4


def _file(tmp_path, seed, spread=1.0, change=None):
    """A residual network with random weights. ``change(nodes, weights)`` may edit it before it is written."""
    rng, nodes, weights = np.random.default_rng(seed), [], {}

    def put(name, x):
        weights[name] = np.asarray(x, dtype=np.float32)
        return name

    def conv(x, y, a, b, k, stride, pad):
        W = put(y + "_W", rng.standard_normal((b, a, k, k)) * spread / np.sqrt(a * k * k))
        nodes.append(helper.make_node("Conv", [x, W, put(y + "_b", rng.standard_normal(b) * 0.2)][:3 if pad else 2],
                                      [y + "_raw"], strides=[stride] * 2, pads=[pad] * 4, kernel_shape=[k, k]))
        stats = [put(f"{y}_{n}", f) for n, f in (
            ("scale", rng.uniform(0.5, 1.5, b)), ("shift", rng.standard_normal(b) * 0.3),
            ("mean", rng.standard_normal(b) * 0.3), ("var", rng.uniform(0.5, 1.5, b)))]
        nodes.append(helper.make_node("BatchNormalization", [y + "_raw", *stats], [y], epsilon=1e-3))

    def node(kind, inputs, y, **more):
        nodes.append(helper.make_node(kind, inputs, [y], **more))

    conv("x", "c0", 2, 3, 3, 2, 0), node("Relu", ["c0"], "r0")                               # 10 -> 4, one row unread
    conv("r0", "c1", 3, 4, 3, 1, 1), node("Relu", ["c1"], "r1"), conv("r1", "d1", 4, 4, 3, 1, 1)
    conv("r0", "e1", 3, 4, 1, 1, 0), node("Add", ["d1", "e1"], "s1")
    conv("s1", "c2", 4, 4, 3, 1, 1), node("Relu", ["c2"], "r2"), conv("r2", "d2", 4, 4, 3, 1, 1)
    node("Add", ["d2", "s1"], "s2")
    conv("s2", "c3", 4, 4, 3, 2, 1), node("Relu", ["c3"], "r3"), conv("r3", "d3", 4, 4, 3, 1, 1)     # 4 -> 2
    conv("s2", "e3", 4, 4, 1, 2, 0), node("Add", ["d3", "e3"], "s3")
    node("Flatten", ["s3"], "f", axis=1)
    node("Gemm", ["f", put("g1", rng.standard_normal((6, 16)) * spread / 4), put("g1b", rng.standard_normal(6) * 0.2)],
         "h", transB=1)
    node("Relu", ["h"], "r4")
    node("Gemm", ["r4", put("g2", rng.standard_normal((6, OUT)) * spread / 2.5), put("g2b", rng.standard_normal(OUT))],
         "y")
    if change:
        change(nodes, weights)
    graph = helper.make_graph(nodes, "net", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", *SHAPE])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", OUT])],
                              [numpy_helper.from_array(w, k) for k, w in weights.items()])
    path = tmp_path / f"net{seed}.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=7), path)
    return path


def _net(tmp_path, seed, **more):
    return cb.load_conv_onnx(_file(tmp_path, seed, **more))


def _box(seed, radius):
    center = torch.randn(1, *SHAPE, dtype=F64, generator=torch.Generator().manual_seed(seed))
    return center - radius, center + radius


def _points(lb, ub, n, seed=0):
    """Random points and random corners of the box."""
    t = torch.rand(n, *lb.shape[1:], dtype=F64, generator=torch.Generator().manual_seed(seed))
    t[n // 2:] = t[n // 2:].round()
    return torch.minimum(torch.maximum(lb + (ub - lb) * t, lb), ub)


def _attacked(net, value, row, lb, ub, steps=60):
    """The smallest row * value that signed gradient steps find, with its input."""
    x, best, arg = _points(lb, ub, 24, seed=3), np.inf, None
    for step in range(steps):
        x.requires_grad_(True)
        v = net.forward(x)[value].flatten(1) @ row
        found, i = v.detach().min(0)
        if float(found) < best:
            best, arg = float(found), x[int(i)].detach().clone()
        grad, = torch.autograd.grad(v.sum(), x)
        x = torch.minimum(torch.maximum(x.detach() - (ub - lb) * 0.2 * 0.95 ** step * grad.sign(), lb), ub)
    return best, arg


def _inputs(net):
    """The inputs of all ReLUs as numbers of values."""
    return [op.inputs[0] for op in net.ops if op.kind == "relu"]


# ---- the network ----

@pytest.mark.parametrize("seed", range(3))
def test_the_loaded_network_is_the_file(tmp_path, seed):
    """More points than the check of the loader, and all layer types are in the file."""
    from n2v.utils.onnx_validate import make_onnx_forward
    path = _file(tmp_path, seed)
    net = cb.load_conv_onnx(path)
    x = torch.randn(50, *SHAPE, dtype=F64) * 2
    want = make_onnx_forward(str(path))(x.flatten(1).numpy())
    got = net.forward(x)[len(net.shapes) - 1].numpy()
    assert np.abs(want - got).max() < 1e-4 * (1 + np.abs(want).max())
    assert {op.kind for op in net.ops} == {"conv", "linear", "relu", "add", "view"}


def _shapes(tmp_path, seed=0, change=None):
    """A network with the layers that only move entries, and with sums and products with constants."""
    rng, nodes, weights = np.random.default_rng(seed), [], {}

    def put(name, x, dtype=np.float32):
        weights[name] = np.asarray(x, dtype=dtype)
        return name

    def ints(name, *x):
        return put(name, x, np.int64)

    def node(kind, inputs, y, **more):
        nodes.append(helper.make_node(kind, inputs, [y] if isinstance(y, str) else y, **more))

    node("Sub", ["x", put("mean", rng.standard_normal((1, 2, 1, 1)))], "a0")
    node("Mul", [put("scale", rng.uniform(-2, 2, (2, 1, 1))), "a0"], "a1")                    # the constant first
    node("Reshape", ["a1", ints("s1", 0, -1)], "a2")
    node("MatMul", ["a2", put("W1", rng.standard_normal((24, 7)) / 5)], "a3")
    node("Add", ["a3", put("b1", rng.standard_normal(7) / 5)], "a4"), node("Relu", ["a4"], "r1")
    node("Slice", ["r1", ints("from", 1), ints("to", 6), ints("axis", 1), ints("step", 2)], "p1")                  # 3
    node("Gather", ["a4", ints("twice", 0, 2, 2, 5)], "p2", axis=1)                             # one entry twice: 4
    node("Neg", ["p2"], "p3")
    node("Concat", ["p1", put("fixed", rng.standard_normal((1, 2))), "p3"], "c1", axis=1)                    # 9
    node("Shape", ["c1"], "shape"), node("Gather", ["shape", put("zero", 0, np.int64)], "batch", axis=0)
    node("Unsqueeze", ["batch"], "batch1", axes=[0])
    node("Concat", ["batch1", ints("s3", 1, 3, 3)], "s2", axis=0), node("Reshape", ["c1", "s2"], "c2")   # [1, 1, 3, 3]
    node("Conv", ["c2", put("W2", rng.standard_normal((2, 1, 2, 2))), put("b2", rng.standard_normal(2))], "d1",
         kernel_shape=[2, 2])                                                                                # 2 x 2 x 2
    node("Relu", ["d1"], "r2")
    node("ConvTranspose", ["r2", put("W3", rng.standard_normal((2, 3, 3, 3)) / 2), put("b3", rng.standard_normal(3))],
         "u1", kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], output_padding=[1, 1])                # 3 x 4 x 4
    node("Div", ["u1", put("by", [[[2.0]], [[-0.5]], [[3.0]]])], "u2"), node("Relu", ["u2"], "r3")
    node("Transpose", ["r3"], "t1", perm=[0, 2, 3, 1])                                                       # 4 x 4 x 3
    node("Split", ["t1"], ["t2", "t3"], axis=1), node("Sub", ["t2", "t3"], "t4")                             # 2 x 4 x 3
    node("Pad", ["t4", ints("pads", 0, 1, 0, 0, 0, 0, 0, 0)], "t5")                                          # 3 x 4 x 3
    node("Squeeze", ["t5"], "t6", axes=[0])
    node("Unsqueeze", ["t6"], "t7", axes=[0]), node("Flatten", ["t7"], "t8", axis=1)
    node("Gemm", ["t8", put("W4", rng.standard_normal((36, OUT)) / 4), put("b4", rng.standard_normal(OUT))], "y")
    if change:
        change(nodes, weights)
    graph = helper.make_graph(nodes, "net", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 3, 4])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, OUT])],
                              [numpy_helper.from_array(w, k) for k, w in weights.items()])
    path = tmp_path / f"shapes{seed}.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7), path)
    return path


@pytest.mark.parametrize("seed", range(3))
def test_layers_that_move_entries(tmp_path, seed):
    """The network is the one of the file, and its bounds, rows and transposed maps are right."""
    from n2v.utils.onnx_validate import make_onnx_forward
    path = _shapes(tmp_path, seed)
    net = cb.load_conv_onnx(path)
    out = len(net.shapes) - 1
    x = torch.randn(50, *net.shapes[0], dtype=F64) * 2
    want = make_onnx_forward(str(path))(x.flatten(1).numpy())
    assert np.abs(want - net.forward(x)[out].numpy()).max() < 1e-4 * (1 + np.abs(want).max())
    assert {op.kind for op in net.ops} == {"conv", "deconv", "linear", "relu", "add", "view", "pick", "scale"}
    for op in net.ops:                                          # <map(x) - map(0), g> = <x, back(g)>
        if op.kind in ("relu", "add"):
            continue
        a = torch.randn(1, *net.shapes[op.inputs[0]], dtype=F64)
        g = torch.randn(3, *net.shapes[op.out], dtype=F64)
        assert torch.allclose((net.map(op, a, op.W) * g).flatten(1).sum(1), (a * net.back(op, g)).flatten(1).sum(1),
                              rtol=1e-12, atol=1e-12), op.kind
    for radius in (0.02, 0.3, 1.0):
        center = torch.randn(1, *net.shapes[0], dtype=F64, generator=torch.Generator().manual_seed(seed))
        lb, ub = center - radius, center + radius
        st, x = cb.Search(net).layers(lb, ub, 5), _points(lb, ub, 400)
        for k, v in net.forward(x).items():
            assert (v >= st.lo[k] - 1e-13).all() and (v <= st.up[k] + 1e-13).all(), k
            assert (v.abs() <= st.size[k] + 1e-13).all()
        r, G = _signs_at(net, st, x)[1], torch.randn(5, OUT, dtype=F64)
        goal = st.functions(out, G)
        found = x.flatten(1) @ goal.X.T + r[:, :goal.R.shape[1]] @ goal.R.T + goal.c
        assert (found - net.forward(x)[out] @ G.T).abs().max() < 1e-12 and (goal.e < 1e-7).all()
    row = torch.randn(1, OUT, dtype=F64)
    best = _attacked(net, out, row[0], lb, ub)[0]
    assert not cb.Search(net).prove(lb, ub, row.numpy(), np.array([best + 1e-6]), seconds=3)
    assert cb.Search(net).prove(lb, ub, row.numpy(), np.array([best - 1000.0]), seconds=20)


def _wider(nodes, weights):
    """A sum with a constant that makes the value larger."""
    weights["mean"] = np.zeros((1, 2, 1, 4), dtype=np.float32)
    weights["scale"] = np.zeros((5, 2, 1, 1), dtype=np.float32)


def _filled(nodes, weights):
    weights["fill"] = np.float32(1.5)
    next(n for n in nodes if n.op_type == "Pad").input.append("fill")


def _product(nodes, weights):
    next(n for n in nodes if n.op_type == "Add").input[1] = "a3"
    next(n for n in nodes if n.op_type == "Add").op_type = "Mul"


def _divided(nodes, weights):
    n = next(n for n in nodes if n.op_type == "Div")
    n.input[0], n.input[1] = n.input[1], n.input[0]


@pytest.mark.parametrize("change", [_wider, _filled, _product, _divided])
def test_moves_that_are_not_covered_are_refused(tmp_path, change):
    with pytest.raises(NotImplementedError, match="Mul|Pad|Div"):
        cb.load_conv_onnx(_shapes(tmp_path, change=change))


def _group(nodes, weights):
    nodes[4].attribute.append(helper.make_attribute("group", 1))
    nodes[0].attribute.append(helper.make_attribute("dilations", [2, 2]))


def _uneven(nodes, weights):
    del nodes[3].attribute[:]
    nodes[3].attribute.extend([helper.make_attribute("pads", [0, 0, 2, 2]), helper.make_attribute("strides", [1, 1])])


def _sigmoid(nodes, weights):
    nodes[2].op_type = "Sigmoid"


def _shared_input(nodes, weights):
    """The normalization of the first layer may not be multiplied into it when its input is read twice."""
    nodes[2].input[0] = "c0_raw"
    nodes.insert(3, helper.make_node("Add", ["c0", "r0"], ["both"]))
    nodes[4].input[0] = "both"


def test_a_normalization_whose_input_is_read_twice(tmp_path):
    """Multiplied into the layer before it, the other reader would get wrong numbers. The loader compares these."""
    net = _net(tmp_path, 0, change=_shared_input)
    assert [op.kind for op in net.ops[:4]] == ["conv", "scale", "relu", "add"]


def _renamed_input(nodes, weights):
    """The same, but the second reader and the normalization use different names of the value."""
    nodes[2].input[0] = "c0_raw"
    nodes.insert(1, helper.make_node("Identity", ["c0_raw"], ["c0_too"]))
    nodes[2].input[0] = "c0_too"
    nodes.insert(4, helper.make_node("Add", ["c0", "r0"], ["both"]))
    nodes[5].input[0] = "both"


def test_a_normalization_whose_input_has_two_names(tmp_path):
    net = _net(tmp_path, 0, change=_renamed_input)
    assert [op.kind for op in net.ops[:4]] == ["conv", "scale", "relu", "add"]


@pytest.mark.parametrize("change", [_group, _uneven, _sigmoid])
def test_what_is_not_covered_is_refused(tmp_path, change):
    with pytest.raises(NotImplementedError):
        _net(tmp_path, 0, change=change)


def _other_domain(nodes, weights):
    """A Relu of another domain may be any function."""
    nodes[2].domain = "other"


def _computed_weight(nodes, weights):
    """Another evaluator may round the product differently."""
    weights["half"] = np.float32(0.5)
    nodes.insert(0, helper.make_node("Mul", ["c0_W", "half"], ["c0_half"]))
    nodes[1].input[1] = "c0_half"


@pytest.mark.parametrize("change, why", [(_other_domain, "domain"), (_computed_weight, "between constants")])
def test_a_file_that_may_be_another_function_is_refused(tmp_path, change, why):
    with pytest.raises(NotImplementedError, match=why):
        _net(tmp_path, 0, change=change)


def _one_number(tmp_path, nodes, weights, kind=np.float32):
    """A file with one input number and one output number."""
    number = helper.np_dtype_to_tensor_dtype(np.dtype(kind))
    graph = helper.make_graph(nodes, "net", [helper.make_tensor_value_info("x", number, [1, 1])],
                              [helper.make_tensor_value_info("y", number, [1, 1])],
                              [numpy_helper.from_array(np.asarray(w, dtype=kind), k) for k, w in weights.items()])
    path = tmp_path / "one.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=7), path)
    return path


_NORMALIZED = [helper.make_node("Gemm", ["x", "W", "b"], ["h"]),
               helper.make_node("BatchNormalization", ["h", "scale", "shift", "mean", "var"], ["y"])]


def test_a_normalization_without_epsilon_has_the_default_of_the_standard(tmp_path):
    """The default is a float32, the number next to 1e-5. With the variance 0 the output at 1 is 1 / sqrt(epsilon)."""
    weights = dict(W=[[1.0]], b=[0.0], scale=[1.0], shift=[0.0], mean=[0.0], var=[0.0])
    net = cb.load_conv_onnx(_one_number(tmp_path, _NORMALIZED, weights))
    y = Fraction(float(net.forward(torch.ones(1, 1, dtype=F64))[len(net.shapes) - 1]))
    assert abs(y * y * Fraction(float(np.float32(1e-5))) - 1) < Fraction(1, 10 ** 12)


@pytest.mark.parametrize("nodes, weights", [
    (_NORMALIZED, dict(W=[[1e300]], b=[0.0], scale=[1e-200], shift=[0.0], mean=[0.0], var=[1e300])),
    ([helper.make_node("Gemm", ["x", "W", "b"], ["y"], alpha=1e-38)], dict(W=[[1e-300]], b=[0.0])),
], ids=["a slope", "a weight"])
def test_a_product_that_64_bits_lose_is_refused(tmp_path, nodes, weights):
    """1e-200 / sqrt(1e300) and 1e-38 * 1e-300 are 0 in 64 bits, and the file means a number above 0."""
    with pytest.raises(NotImplementedError, match="too small"):
        cb.load_conv_onnx(_one_number(tmp_path, nodes, weights, np.float64))


def test_an_input_box_below_the_normal_numbers():
    """The midpoint and the radius of [2^-1074, 2^-1073] each lose half of 2^-1074, and the weight 1e300 makes the
    loss as large as the value."""
    least, W = 2.0 ** -1074, 1e300
    b = -1.5 * (least * W)
    op = cb.Op("linear", 1, (0,), W=torch.tensor([[W]], dtype=F64), b=torch.tensor([b], dtype=F64),
               size=torch.tensor([abs(b)], dtype=F64), exact=True)
    bounds = cb.Bounds(cb.ConvNet([op], [(1,), (1,)]), torch.tensor([[least]], dtype=F64),
                       torch.tensor([[2 * least]], dtype=F64))
    bounds.push(op)
    low, high = (Fraction(W) * Fraction(x) + Fraction(b) for x in (least, 2 * least))
    assert Fraction(float(bounds.lo[1])) <= low and high <= Fraction(float(bounds.up[1]))


def test_a_network_with_other_outputs_is_refused(tmp_path, monkeypatch):
    path = _file(tmp_path, 0)
    forward = cb.ConvNet.forward
    monkeypatch.setattr(cb.ConvNet, "forward", lambda self, x: {k: v + 1e-2 for k, v in forward(self, x).items()})
    with pytest.raises(NotImplementedError, match="other outputs"):
        cb.load_conv_onnx(path)


def _pooled(nodes, weights):
    """The second half becomes: no padding, average pooling 4 -> 2, then the linear layers."""
    k = [n.op_type for n in nodes].index("Flatten")
    weights["none"] = np.zeros(8, dtype=np.int64)
    del nodes[k - 8:k]
    nodes[k - 8].input[0] = "p"
    nodes.insert(k - 8, helper.make_node("AveragePool", ["q"], ["p"], kernel_shape=[2, 2], strides=[2, 2]))
    nodes.insert(k - 8, helper.make_node("Pad", ["s2", "none"], ["q"]))


def _padded(nodes, weights):
    _pooled(nodes, weights)
    weights["none"][2] = 1


def _in_pairs(kind, change=None):
    """Put a linear layer in front of a layer, written with ReLUs as r(t) - r(-t) = t for each entry t. ``change`` may
    edit the vectors of the two entries of the first pair: weights, constant and the coefficients behind the ReLU."""
    def edit(nodes, weights):
        rng, conv = np.random.default_rng(5), kind == "Conv"
        n, at = (4, "c3") if conv else (16, "h")
        k = next(i for i, x in enumerate(nodes) if x.op_type == kind and x.output[0].startswith(at))
        source, window = nodes[k].input[0], (3, 3) if conv else ()
        A, b, V = (rng.standard_normal(z).astype(np.float32) for z in ((5, n, *window), 5, (n, 5, *window)))
        A, b, V = np.concatenate([A, -A]), np.concatenate([b, -b]), np.concatenate([V, -V], 1)
        if change:
            change(A, b, V)
        mix = rng.permutation(10)
        weights.update(pair_A=A[mix], pair_b=b[mix], pair_V=V[:, mix], pair_c=rng.standard_normal(n).astype(np.float32))
        more = dict(kernel_shape=[3, 3], pads=[1] * 4) if conv else dict(transB=1)
        nodes[k].input[0] = "pair_out"
        nodes[k:k] = [helper.make_node(kind, [source, "pair_A", "pair_b"], ["pair_in"], **more),
                      helper.make_node("Relu", ["pair_in"], ["pair_relu"]),
                      helper.make_node(kind, ["pair_relu", "pair_V", "pair_c"], ["pair_out"], **more)]
    return edit


def _relus(net):
    return sum(op.kind == "relu" for op in net.ops)


@pytest.mark.parametrize("kind", ["Conv", "Gemm"])
def test_relus_that_cancel_in_pairs_are_gone(tmp_path, kind):
    path = _file(tmp_path, 1, change=_in_pairs(kind))
    net, (lb, ub) = cb.load_conv_onnx(path), _box(1, 0.1)
    assert _relus(net) == 5                                     # as many as without the layer
    x = _points(lb, ub, 20)
    import onnxruntime as ort
    out = ort.InferenceSession(str(path)).run(None, {"x": x.numpy().astype(np.float32)})[0]
    np.testing.assert_allclose(net.forward(x.float().double())[len(net.shapes) - 1].numpy(), out, atol=1e-4)
    st = cb.Search(net).layers(lb, ub, 5)
    for value, z in net.forward(x).items():
        assert (z >= st.lo[value]).all() and (z <= st.up[value]).all()


def _next(x):
    return np.nextafter(x, np.float32(np.inf))


def _other_weight(A, b, V):
    A.reshape(10, -1)[0, 1] = _next(A.reshape(10, -1)[0, 1])


def _other_constant(A, b, V):
    b[0] = _next(b[0])


def _other_coefficient(A, b, V):
    V[1, 5] = _next(V[1, 5])


def _same_sign(A, b, V):
    V[:, 5] *= -1                                               # r(t) + r(-t) = |t|


@pytest.mark.parametrize("change", [_other_weight, _other_constant, _other_coefficient, _same_sign])
@pytest.mark.parametrize("kind", ["Conv", "Gemm"])
def test_relus_that_do_not_cancel_exactly_stay(tmp_path, kind, change):
    assert _relus(_net(tmp_path, 1, change=_in_pairs(kind, change))) == 6


def _read_twice(value):
    """The values of a pair also go to the output."""
    def edit(nodes, weights):
        _in_pairs("Gemm")(nodes, weights)
        weights["more"] = np.random.default_rng(6).standard_normal((OUT, 10)).astype(np.float32)
        nodes[-1].output[0] = "y_less"
        nodes += [helper.make_node("Gemm", [value, "more"], ["y_more"], transB=1),
                  helper.make_node("Add", ["y_less", "y_more"], ["y"])]
    return edit


@pytest.mark.parametrize("value", ["pair_in", "pair_relu"])
def test_pairs_that_another_layer_reads_stay(tmp_path, value):
    assert _relus(_net(tmp_path, 1, change=_read_twice(value))) == 6


def test_average_pooling(tmp_path):
    """Pooling is a convolution, and padding by nothing is no layer. The loader compares both with the file."""
    net = _net(tmp_path, 1, change=_pooled)
    assert [op.kind for op in net.ops].count("conv") == 7
    lb, ub = _box(1, 0.1)
    st, x = cb.Search(net).layers(lb, ub, 3), _points(lb, ub, 300)
    for k, v in net.forward(x).items():
        assert (v >= st.lo[k] - 1e-13).all() and (v <= st.up[k] + 1e-13).all(), k
    assert "pick" in [op.kind for op in _net(tmp_path, 2, change=_padded).ops]                  # padding by zeros


def test_the_transposed_maps(tmp_path):
    """<map(x), g> = <x, back(g)> for every layer, and the map is the convolution of torch."""
    net = _net(tmp_path, 1)
    for op in net.ops:
        if op.W is None:
            continue
        x = torch.randn(1, *net.shapes[op.inputs[0]], dtype=F64)
        g = torch.randn(3, *net.shapes[op.out], dtype=F64)
        y, back = net.map(op, x, op.W), net.back(op, g)
        assert back.shape[1:] == x.shape[1:]
        assert torch.allclose((y * g).flatten(1).sum(1), (x * back).flatten(1).sum(1), rtol=1e-12)
        if op.kind == "conv":
            assert torch.allclose(y, torch.nn.functional.conv2d(x, op.W, stride=op.stride, padding=op.pad))


# ---- bounds ----

@pytest.mark.parametrize("seed,radius", [(1, 0.01), (1, 0.2), (2, 0.05), (3, 1.0), (4, 0.02)])
@pytest.mark.parametrize("steps", [0, 5])
def test_all_layer_bounds_contain_the_values(tmp_path, seed, radius, steps):
    net = _net(tmp_path, seed)
    lb, ub = _box(seed, radius)
    st, x = cb.Search(net).layers(lb, ub, steps), _points(lb, ub, 400)
    for k, v in net.forward(x).items():
        assert torch.isfinite(st.lo[k]).all() and torch.isfinite(st.up[k]).all()
        assert (v >= st.lo[k] - 1e-13).all() and (v <= st.up[k] + 1e-13).all(), k
        assert (v.abs() <= st.size[k] + 1e-13).all()
    assert st.small.lo.shape[1] > 0
    for y in _inputs(net)[1:]:                                  # and attacked, for the entries with an open sign
        lo, up = st.lo[y].flatten(), st.up[y].flatten()
        for entry in ((lo < 0) & (up > 0)).nonzero().flatten()[:2].tolist():
            row = torch.zeros(len(lo), dtype=F64)
            row[entry] = 1
            assert _attacked(net, y, row, lb, ub, 20)[0] >= lo[entry] - 1e-13
            assert -_attacked(net, y, -row, lb, ub, 20)[0] <= up[entry] + 1e-13


def test_the_backward_pass_is_better_than_intervals(tmp_path):
    """The test above is not empty: the passes decide signs that the intervals leave open."""
    net, (lb, ub) = _net(tmp_path, 1), _box(1, 0.05)
    st, plain = cb.Search(net).layers(lb, ub, 5), cb.Bounds(net, lb, ub)
    for op in net.ops:
        plain.push(op)
    y = _inputs(net)[-1]
    assert (st.up[y] - st.lo[y]).max() < 0.8 * (plain.up[y] - plain.lo[y]).max()


def test_the_copies_of_one_piece_are_gone_before_the_next(tmp_path, monkeypatch):
    """On a graphics card with little memory the copies for two pieces at once were too many."""
    made, around = [], cb.Small.around

    def count(small, rows):
        assert not any(ref() is not None for ref in made), "the copies of the piece before are still there"
        near = around(small, rows)
        made.append(weakref.ref(near[0]))
        return near
    monkeypatch.setattr(cb.Small, "around", count)
    monkeypatch.setattr(cb.Search, "sure_rows", 4)
    cb.Search(_net(tmp_path, 1)).layers(*_box(1, 0.2), 3)
    assert len(made) > 10


def test_the_rows_of_the_property_come_in_pieces_too(tmp_path, monkeypatch):
    """200 classes need as much memory at once as 200 ReLUs."""
    passes, functions, start = [], cb.Bounds.functions, cb.Bounds.__init__

    def count(bounds, value, L):
        passes.append(len(L))
        return functions(bounds, value, L)
    net, (lb, ub) = _net(tmp_path, 1), _box(1, 0.05)
    G = np.random.default_rng(0).standard_normal((23, OUT))
    g = (net.forward(lb)[len(net.shapes) - 1] @ torch.as_tensor(G).T).numpy().reshape(-1) - 40
    whole = cb.Search(net)
    assert whole.prove(lb, ub, G, g)
    monkeypatch.setattr(cb.Bounds, "functions", count)
    monkeypatch.setattr(cb.Bounds, "__init__", lambda bounds, *a: start(bounds, *a, memory=2 ** 16))
    pieces = cb.Search(net)
    assert pieces.prove(lb, ub, G, g)
    assert max(passes) == pieces.bounds.chunk < 23 and whole.bounds.chunk > 23
    for name in ("X", "R", "c"):
        assert torch.allclose(getattr(pieces.goal, name), getattr(whole.goal, name), rtol=1e-12, atol=1e-12)


def _signs_at(net, st, x):
    """The inputs [n, U] and the outputs of the open ReLUs at the points x."""
    v = net.forward(x)
    h = torch.cat([v[op.inputs[0]].flatten(1)[:, st.read[op.out]] for op in net.ops if op.kind == "relu"], 1)
    return h, h.clamp_min(0)


@pytest.mark.parametrize("seed,radius", [(1, 0.05), (2, 0.3), (3, 1.0)])
def test_the_rows_are_the_network(tmp_path, seed, radius):
    """On the box, the inputs of the open ReLUs and the outputs are the linear functions of the rows, up to e."""
    net, (lb, ub) = _net(tmp_path, seed), _box(seed, radius)
    st, x, out = cb.Search(net).layers(lb, ub, 3), _points(lb, ub, 300), len(net.shapes) - 1
    G = torch.randn(5, OUT, dtype=F64)
    (h, r), small, goal = _signs_at(net, st, x), st.small, st.functions(out, G)
    assert h.shape[1] == small.lo.shape[1] > 3
    assert [len(rows.c) for rows in small.open] == [j - i for i, j in small.spans]
    layers = [(rows, h[:, i:j]) for rows, (i, j) in zip(small.open, small.spans)]
    for rows, want in layers + [(goal, net.forward(x)[out] @ G.T)]:
        X, R = x.flatten(1) @ rows.X.T, r[:, :rows.R.shape[1]] @ rows.R.T
        assert (X + R + rows.c - want).abs().max() < 1e-12
        assert ((X.abs() + R.abs() + rows.c.abs()) <= rows.size * 1.01 + 1e-12).all()
        assert (rows.e > 0).all() and (rows.e < 1e-7).all()


def _local(nodes, weights):
    """The last layers become one convolution, so that an output reads a window only."""
    k = [n.op_type for n in nodes].index("Flatten")
    del nodes[k:]
    nodes.append(helper.make_node("Flatten", ["s2"], ["y"], axis=1))


def test_only_what_the_property_reads(tmp_path):
    """The outputs of a window read some ReLUs only. The others get no number, and reading them proves nothing."""
    net, (lb, ub) = _net(tmp_path, 1, change=_local), _box(1, 0.2)
    out = len(net.shapes) - 1
    G = torch.zeros(2, *net.shapes[out], dtype=F64)
    G[0, 0], G[1, 0] = 1, -1
    need, x = net.reach(G), _points(lb, ub, 300)
    v = net.forward(x[:1].requires_grad_(True))
    for z in v.values():
        z.requires_grad and z.retain_grad()
    v[out][0, 0].backward()
    x = x.detach()
    for k, z in v.items():
        assert z.grad is None or (k in need and not (z.grad.ne(0) & ~need[k]).any()), k
    relus = [op.out for op in net.ops if op.kind == "relu"]
    assert relus[-1] not in need                                    # nothing reads the last ones
    assert 0 < need[relus[-2]].sum() < need[relus[-2]].numel()
    st, full = cb.Search(net).layers(lb, ub, 3, G), cb.Search(net).layers(lb, ub, 3)
    assert st.small.lo.shape[1] < full.small.lo.shape[1]
    for k, z in net.forward(x).items():
        assert (z >= st.lo[k] - 1e-13).all() and (z <= st.up[k] + 1e-13).all(), k
    low = st.small.low(st.functions(out, G), sure=True)
    assert torch.allclose(low, full.small.low(full.functions(out, G), sure=True), atol=1e-9)
    assert (net.forward(x)[out] @ G.T >= low).all() and low.isfinite().all()
    other = torch.eye(net.shapes[out][0], dtype=F64)
    low = st.small.low(st.functions(out, other), sure=True)
    assert (net.forward(x)[out] >= low).all() and (low == -float("inf")).any() and low.isfinite().any()


@pytest.mark.parametrize("sure", [True, False])
def test_the_part_that_some_rows_read(tmp_path, sure):
    """Without the columns that no row reads the bounds stay the same, for any slopes."""
    net, (lb, ub) = _net(tmp_path, 1), _box(1, 0.3)
    st = cb.Search(net).layers(lb, ub, 3)
    op = [op for op in net.ops if op.kind == "relu"][1]
    before = cb.Bounds(net, lb, ub)
    for o in net.ops[:net.ops.index(op)]:
        before.push(o) if o.kind != "relu" else (
            cb.Search(net)._tighten(before, o, 3), before.push(o))
    small, x = before.small, op.inputs[0]
    rows = before.rows(x, torch.tensor([0, 1, 4]))                  # entries at the upper edge of the image
    near, less = small.around(rows)
    assert 0 < near.lo.shape[1] < small.lo.shape[1] and len(near.lb) < len(small.lb)
    assert (near.low(less, sure=sure) - small.low(rows, sure=sure)).abs().max() < 1e-9
    values = net.forward(_points(lb, ub, 400))[x].flatten(1)[:, [0, 1, 4]]
    for seed in range(3):
        a = torch.rand(3, near.lo.shape[1], dtype=F64, generator=torch.Generator().manual_seed(seed))
        assert (values >= near.low(less, a, sure=True)).all()
    G = torch.randn(4, OUT, dtype=F64)
    goal = st.functions(len(net.shapes) - 1, G)
    near, less = st.small.around(goal)
    assert (near.low(less, sure=sure) - st.small.low(goal, sure=sure)).abs().max() < 1e-9


def test_neighbors_come_together():
    """Every place once, and the first ones from one corner of the image."""
    at = torch.randperm(4 * 20 * 30)[:1500].sort().values
    order = cb._near(at, (4, 20, 30), 100)
    assert order.sort().values.equal(at)
    y, x = order[:80] // 30 % 20, order[:80] % 30
    assert y.max() < 8 and x.max() < 12
    assert cb._near(at[:50], (4, 20, 30), 100).equal(at[:50])


@pytest.mark.parametrize("numbers", ["plain", "random", "zero", "one"])
@pytest.mark.parametrize("seed,radius", [(1, 0.05), (2, 0.3)])
def test_output_bounds_hold_for_all_slopes(tmp_path, seed, radius, numbers):
    net, (lb, ub) = _net(tmp_path, seed), _box(seed, radius)
    st, x, rng = cb.Search(net).layers(lb, ub, 3), _points(lb, ub, 400), torch.Generator().manual_seed(5)
    G = torch.randn(6, OUT, dtype=F64, generator=rng)
    U, out = st.small.lo.shape[1], len(net.shapes) - 1
    a = dict(plain=None, random=torch.rand(6, U, dtype=F64, generator=rng), zero=torch.zeros(6, U, dtype=F64),
             one=torch.ones(6, U, dtype=F64))[numbers]
    low = st.small.low(st.functions(out, G), a, sure=True)
    assert (net.forward(x)[out] @ G.T >= low).all()
    for row, bound in zip(G, low):
        assert _attacked(net, out, row, lb, ub, 20)[0] >= float(bound)


def test_bounds_of_parts_hold_in_their_parts(tmp_path):
    """Random splits and multipliers: the bound of a part holds at the sampled points that lie in it."""
    net, (lb, ub) = _net(tmp_path, 2), _box(2, 0.1)
    st, x, S = cb.Search(net).layers(lb, ub, 3), _points(lb, ub, 400), 40
    rng, (h, _) = torch.Generator().manual_seed(2), _signs_at(net, st, x)
    U, split = h.shape[1], torch.zeros(S, h.shape[1], dtype=torch.int8)
    for s in range(S):                                          # the signs of a sampled point: each part has points
        some = torch.randperm(U, generator=rng)[:3]
        split[s, some] = torch.where(h[s, some] >= 0, 1, -1).to(torch.int8)
    row = torch.randn(1, OUT, dtype=F64, generator=rng)
    a, b = torch.rand(S, U, dtype=F64, generator=rng), torch.rand(S, U, dtype=F64, generator=rng) * 0.3
    goal = st.functions(len(net.shapes) - 1, row.expand(S, -1))
    part = st.small.parts(split, torch.zeros(S, dtype=torch.long))
    low = part.low(goal, a, b, sure=True)
    inside = ((h[:, None] * split[None]) >= 0).all(-1)
    assert inside.any(0).all() and not inside.all()
    values = (net.forward(x)[len(net.shapes) - 1] @ row[0])[:, None].expand_as(inside)
    assert (values >= low)[inside].all()
    assert (part.low(goal, a, sure=True) != low).any()


def test_sure_bounds_need_64_bits_and_stay_below(tmp_path):
    net, (lb, ub) = _net(tmp_path, 1), _box(1, 0.05)
    st = cb.Search(net).layers(lb, ub, 0)
    goal = st.functions(len(net.shapes) - 1, torch.eye(OUT, dtype=F64))
    gap = st.small.low(goal) - st.small.low(goal, sure=True)
    assert (gap > 0).all() and (gap < 1e-6).all()
    with pytest.raises(ValueError, match="64-bit"):
        st.small.to(torch.float32).low(goal.each(lambda z: z.float()), sure=True)


def test_sure_bounds_are_below_the_exact_values(tmp_path):
    """Without an open ReLU the bound of a box of one point is a rounded output. It stays below the rational one."""
    net = _net(tmp_path, 1)
    x = _box(3, 0.0)[0]
    st = cb.Search(net).layers(x, x, 0)
    G = torch.randn(3, OUT, dtype=F64)
    low = st.small.low(st.functions(len(net.shapes) - 1, G), sure=True)

    def exact(a):
        return np.vectorize(Fraction)(a.numpy()).astype(object)
    v = {0: exact(x[0])}
    for op in net.ops:
        a = v[op.inputs[0]]
        if op.kind == "conv":
            (C, H, W), k = net.shapes[op.out], op.W.shape[2:]
            a = np.pad(a, ((0, 0), *[(p, p) for p in op.pad]), constant_values=Fraction(0))
            w, b, y = exact(op.W), exact(op.b), np.empty((C, H, W), dtype=object)
            for i in range(H):
                for j in range(W):
                    s, t = i * op.stride[0], j * op.stride[1]
                    y[:, i, j] = (w * a[None, :, s:s + k[0], t:t + k[1]]).reshape(C, -1).sum(1) + b
            v[op.out] = y
        elif op.kind == "linear":
            v[op.out] = (exact(op.W) * a[None]).sum(1) + exact(op.b)
        elif op.kind == "relu":
            v[op.out] = np.maximum(a, Fraction(0))
        elif op.kind == "add":
            v[op.out] = a + v[op.inputs[1]]
        else:
            v[op.out] = a.reshape(-1)
    want = (exact(G) * v[len(net.shapes) - 1][None]).sum(1)
    for bound, value in zip(low.tolist(), want):
        assert 0 < value - Fraction(bound) < 1e-6
    for y in range(1, len(net.shapes)):
        for lo, up, value in zip(st.lo[y].flatten().tolist(), st.up[y].flatten().tolist(), v[y].reshape(-1)):
            assert Fraction(lo) <= value <= Fraction(up)


# ---- proofs ----

HOW = dict(fit=5, steps=4, wave=16, tries=8)
AGAIN = [None, (6, 5, 5)]                                           # without and with new bounds after each split


def _question(tmp_path, seed=2, radius=0.1):
    """A network, a box, a row, and the smallest value found."""
    net, (lb, ub) = _net(tmp_path, seed), _box(seed, radius)
    row = torch.zeros(OUT, dtype=F64)
    row[1], row[3] = 1, -1
    value, x = _attacked(net, len(net.shapes) - 1, row, lb, ub)
    return net, lb, ub, row, value, x


def _root(net, lb, ub, row, value):
    """The bound of the root, from the log of a search without time for splits."""
    seen = []
    cb.Search(net, log=lambda *a: seen.append(a)).prove(lb, ub, row[None], [value], seconds=0, fit=5)
    return value + [a for a in seen if a[0] == "open rows"][0][3]


@pytest.mark.parametrize("again", AGAIN)
@pytest.mark.parametrize("seed,radius", [(1, 0.05), (2, 0.1), (3, 0.05), (4, 0.03)])
def test_a_false_property_is_never_proved(tmp_path, seed, radius, again):
    """The threshold is a value that the network takes, plus a hair. All stages run, splits too."""
    net, lb, ub, row, value, x = _question(tmp_path, seed, radius)
    search, dropped = cb.Search(net), []
    search.spare, between = 0, search.between

    def watched(turn, parts):
        before = search.root.lo[parts[0]], search.root.up[parts[0]], search.quick.lo[parts[0]], len(search.case)
        between(turn, parts)
        after = search.root.lo[parts[0]], search.root.up[parts[0]], search.quick.lo[parts[0]]
        assert all(x.equal(y) for x, y in zip(before, after))       # each part still has its own bounds
        dropped.append(before[3] - len(search.case))
    search.between = watched
    assert not search.prove(lb, ub, row[None], [value + 1e-9], seconds=5, again=again, **HOW)
    assert search.parts > 0 and (again is None or max(dropped) > 0)


def _unsafe(net, lb, ub, row, x, share=0.1):
    """A threshold between the attacked value and the usual ones, and many points where the row is at most that."""
    z, out = _points(lb, ub, 400), len(net.shapes) - 1
    low, usual = net.forward(x[None])[out][0] @ row, (net.forward(z)[out] @ row).median()
    z = torch.cat([x[None], *(x + k * (z - x) for k in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5))])
    t = float(low + share * (usual - low))
    return t, z[net.forward(z)[out] @ row <= t]


@pytest.mark.parametrize("seed,radius,tight", [(1, 0.05, True), (2, 0.02, True), (3, 0.3, False)])
def test_bounds_for_the_unsafe_outputs(tmp_path, seed, radius, tight):
    """They hold where the property is violated, and are better than those of the box. In a small box they do not hold
    everywhere, which shows that the points of this test can find a wrong bound."""
    net, lb, ub, row, _, x = _question(tmp_path, seed, radius)
    t, z = _unsafe(net, lb, ub, row, x)
    assert len(z) > 50
    search = cb.Search(net)
    assert not search.prove(lb, ub, row[None], [t], seconds=0.0, fit=5)
    first = search.root
    part = [search.case, torch.zeros_like(first.lo, dtype=torch.int8), cb._slopes(search.quick),
            torch.zeros_like(search.quick.lo), torch.tensor([-0.1])]
    for _ in range(3):
        part = search.assume(part, float("inf"))
    lo, up = search.root.lo[-1], search.root.up[-1]
    h, _ = _signs_at(net, search.bounds, z)
    assert (h >= lo).all() and (h <= up).all()
    assert (lo >= first.lo).all() and (up <= first.up).all() and (up - lo).sum() < 0.995 * (first.up - first.lo).sum()
    h, _ = _signs_at(net, search.bounds, torch.cat([_points(lb, ub, 4000), *(
        _attacked(net, op.inputs[0], sign * unit, lb, ub, 20)[1][None]
        for op in net.ops if op.kind == "relu" for sign in (1, -1)
        for unit in torch.eye(int(np.prod(net.shapes[op.out])), dtype=F64)[::5])]))
    assert not tight or (h < lo).any() or (h > up).any()


@pytest.mark.parametrize("seed,radius", [(1, 0.05), (2, 0.1), (3, 0.05)])
def test_bounds_for_the_unsafe_outputs_of_each_part(tmp_path, seed, radius):
    """The same after splits, for each part that the search makes, and with all rows of a case."""
    net, lb, ub, row, _, x = _question(tmp_path, seed, radius)
    t, z = _unsafe(net, lb, ub, row, x)
    search, tried = cb.Search(net), []
    assume = search.assume

    def watched(part, *more):
        start, left = len(search.case), assume(part, *more)
        tried.append((search.root.lo[start:], search.root.up[start:], part[1]))
        return left
    search.assume = watched
    other = -torch.ones(1, OUT, dtype=F64)
    G, g = torch.cat([row[None], other]), [t, float((net.forward(z)[len(net.shapes) - 1] @ other.T).max()) + 1]
    assert not search.prove(lb, ub, G, g, cases=[0, 0], seconds=5, again=(6, 5, 5), **HOW)
    h, _ = _signs_at(net, search.bounds, z)
    inside = 0
    for lo, up, s in tried:
        for k in range(len(s)):
            mine = h[(h * s[k] >= 0).all(1)]
            inside += len(mine)
            assert (mine >= lo[k]).all() and (mine <= up[k]).all()
    assert len(tried) > 5 and any((s != 0).any() for _, _, s in tried) and inside > 100


def _is_a_partition(closed):
    """Any two parts have opposite signs at a ReLU and the shares 2^-splits add up to one: nothing is left out."""
    closed = closed.double()
    opposite = closed.clamp_min(0) @ (-closed).clamp_min(0).T
    assert (((opposite + opposite.T) > 0) | torch.eye(len(closed), dtype=torch.bool)).all()
    assert (0.5 ** closed.abs().sum(1)).sum() == 1


@pytest.mark.parametrize("again", AGAIN)
def test_splits_prove_what_the_root_does_not(tmp_path, again):
    """A threshold between the bound of the root and the values: proved by splits whose parts cover the box."""
    net, lb, ub, row, value, worst = _question(tmp_path)
    root = _root(net, lb, ub, row, value)
    assert root < value
    g, search = root + 0.6 * (value - root), cb.Search(net)
    search.closed = []
    G = torch.stack([row, row])
    assert search.prove(lb, ub, G, [g, g - 0.01], seconds=60, rounds=0, again=again, **HOW)
    assert search.parts > 2
    x = torch.cat([_points(lb, ub, 300), worst[None]])
    h, _ = _signs_at(net, search.bounds, x)
    rows, signs = (torch.cat(z) for z in zip(*search.closed))
    for k in range(2):
        closed = signs[rows == k]
        _is_a_partition(closed)
        assert ((h[:, None] * closed[None]) >= 0).all(-1).any(1).all()


def test_every_row_counts(tmp_path):
    net, lb, ub, row, value, _ = _question(tmp_path, 1, 0.02)
    G, easy, false = torch.stack([row, row]), value - 100, value + 1e-9
    assert cb.Search(net).prove(lb, ub, G, [easy, easy])
    for g in ([easy, false], [false, easy]):
        assert not cb.Search(net).prove(lb, ub, G, g, seconds=2, **HOW)


def test_rows_of_one_case_count_together(tmp_path):
    """The outputs reach y0 <= t and also y0 >= t + 0.1, but not both at once. As two cases both have to be empty."""
    net, lb, ub, row, value, _ = _question(tmp_path, 1, 0.05)
    top = -_attacked(net, len(net.shapes) - 1, -row, lb, ub)[0]
    t = (value + top) / 2
    G, g = torch.stack([row, -row]), [t, -t - 0.1]
    assert top - value > 0.3
    assert cb.Search(net).prove(lb, ub, G, g, cases=[7, 7], seconds=20, **HOW)
    assert not cb.Search(net).prove(lb, ub, G, g, seconds=1, **HOW)
    assert not cb.Search(net).prove(lb, ub, torch.cat([G, G[:1]]), [*g, t], cases=[0, 0, 1], seconds=1, **HOW)
    for wrong in ([0], [0, 0, 0]):
        with pytest.raises(ValueError):
            cb.Search(net).prove(lb, ub, G, g, cases=wrong)


@pytest.mark.parametrize("again", AGAIN)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_case_that_is_reached_is_never_proved(tmp_path, seed, again):
    """All rows of the case hold at one sampled point by a hair."""
    net, (lb, ub) = _net(tmp_path, seed), _box(seed, 0.05)
    y = net.forward(_points(lb, ub, 3))[len(net.shapes) - 1][1]
    G = torch.randn(5, OUT, dtype=F64, generator=torch.Generator().manual_seed(seed))
    g = G @ y + 1e-9
    assert not cb.Search(net).prove(lb, ub, G, g, cases=[0] * 5, seconds=3, again=again, **HOW)
    more = torch.cat([G, G[:1]]), [*g, -100]
    assert not cb.Search(net).prove(lb, ub, *more, cases=[0] * 5 + [1], seconds=3, again=again, **HOW)


def _formula(clauses, n):
    """A network for a formula: y0 >= 1 and y1 <= 0 on the unit box exactly for the 0-1 inputs that fulfill it."""
    signs = torch.zeros(len(clauses), n, dtype=F64)
    for k, clause in enumerate(clauses):
        for x in clause:
            signs[k, abs(x) - 1] = 1 if x > 0 else -1
    eye, none = torch.eye(n, dtype=F64), torch.zeros(n, dtype=F64)
    A = torch.cat([-signs, eye, 2 * eye])
    b = torch.cat([1.0 - (signs < 0).sum(1), none, none - 1])       # 1 - (true literals) > 0 for a clause that fails
    C = torch.zeros(2, len(b), dtype=F64)
    C[0, :len(clauses)], C[1, len(clauses):-n], C[1, -n:] = -1, 1, -1
    d = torch.tensor([1.0, 0.0], dtype=F64)
    return cb.ConvNet([cb.Op("linear", 1, (0,), A, b, b.abs()), cb.Op("relu", 2, (1,)),
                       cb.Op("linear", 3, (2,), C, d, d.abs())], [(n,), (len(b),), (len(b),), (2,)])


@pytest.mark.parametrize("drop", [None, *range(8)])
def test_formulas(drop):
    """All eight clauses over three variables exclude all inputs. Without one of them, one input is left."""
    clauses = [(i, 2 * j, 3 * k) for i in (1, -1) for j in (1, -1) for k in (1, -1)]
    left = [c for k, c in enumerate(clauses) if k != drop]
    net = _formula(left, 3)
    x = torch.cartesian_prod(*[torch.tensor([0.0, 1.0], dtype=F64)] * 3)
    y = net.forward(x)[3]
    assert int(((y[:, 0] >= 1) & (y[:, 1] <= 0)).sum()) == (0 if drop is None else 1)
    G, g = torch.tensor([[-1.0, 0.0], [0.0, 1.0]], dtype=F64), [-1.0, 0.0]
    search = cb.Search(net)
    assert search.prove(torch.zeros(3), torch.ones(3), G, g, cases=[0, 0], seconds=20) == (drop is None)


def test_the_rows_of_a_property():
    """A case per choice of one half-space from each group. Too many choices leave whole groups out."""
    def half(*rows):
        return HalfSpace(np.array(rows, dtype=float), np.arange(len(rows), dtype=float).reshape(-1, 1))
    a, b, c = half([1, 0], [2, 0]), half([0, 1]), half([0, 3])
    G, g, cases = cb.property_rows([a, b])                       # one group: an OR
    assert cases.tolist() == [0, 0, 1] and G.tolist() == [[1, 0], [2, 0], [0, 1]] and g.tolist() == [0, 1, 0]
    prop = [{"Hg": [b, c]}, {"Hg": [a]}]                         # an AND of two groups
    G, g, cases = cb.property_rows(prop)
    assert cases.tolist() == [0, 0, 0, 1, 1, 1]
    assert G.tolist() == [[1, 0], [2, 0], [0, 1], [1, 0], [2, 0], [0, 3]]
    G, g, cases = cb.property_rows([{"Hg": [b, c]}, {"Hg": [b, c, b]}], most=5)
    assert G.tolist() == [[0, 1], [0, 3]] and cases.tolist() == [0, 1]


def test_only_the_sure_bound_decides(tmp_path, monkeypatch):
    """A search that believes everything proved proves nothing: the 64-bit bounds close rows and parts."""
    net, lb, ub, row, value, _ = _question(tmp_path)
    true_low = cb.Small.low

    def boast(self, *args, sure=False, **more):
        return true_low(self, *args, sure=sure, **more) + (0.0 if sure else 1e3)
    monkeypatch.setattr(cb.Small, "low", boast)
    assert not cb.Search(net).prove(lb, ub, row[None], [value + 1e-9], seconds=4, **HOW)


@pytest.mark.parametrize("where", ["bounds", "weights"])
def test_nan_is_no_proof(tmp_path, monkeypatch, where):
    net, lb, ub, row, value, _ = _question(tmp_path)
    if where == "bounds":
        true_low = cb.Small.low
        monkeypatch.setattr(cb.Small, "low", lambda self, *a, sure=False, **more: true_low(
            self, *a, sure=sure, **more) * (float("nan") if sure else 1))
        assert not cb.Search(net).prove(lb, ub, row[None], [-1e6], seconds=3, **HOW)
        return
    for op in [op for op in net.ops if op.W is not None]:
        old, op.b = op.b, op.b * float("nan")
        assert not cb.Search(net).prove(lb, ub, row[None], [-1e6], seconds=0.3, **HOW)
        op.b = old


@pytest.mark.parametrize("stuck", [False, True])
def test_open_parts_are_never_dropped(stuck):
    """The search says proved only after it closed a partition for each row, whatever the bounds refuse first."""
    class Problem(sp.Parts):
        fast_rows, sure_rows = 7, 5

        def __init__(self):
            self.calls, self.closed = 0, []

        def value(self, r, s, a, b):
            return (a * 0).sum(1) + (b * 0).sum(1) + 1.0

        def sure(self, r, s, a, b):
            self.calls += 1
            refuse = torch.arange(len(r)) % 2 == 0 if self.calls <= 6 else torch.zeros(len(r), dtype=torch.bool)
            return torch.where(refuse, -1.0, 1.0)

        def gains(self, r, s, a, b):
            done = stuck and self.calls >= 6
            return torch.full((len(r),), -1.0), torch.where(s == 0, 0.0 if done else 1.0, 0.0)
    problem = Problem()
    zero = torch.zeros(3, 12)
    assert sp.split_search(problem, torch.arange(3), zero, zero, float("inf"), wave=4, steps=1, tries=3)
    rows, signs = (torch.cat(z) for z in zip(*problem.closed))
    assert problem.calls > 6 and len(rows) > 6
    for k in range(3):
        _is_a_partition(signs[rows == k])


@pytest.mark.parametrize("kind", ["linear", "stable"])
def test_a_network_without_open_relus(tmp_path, kind):
    """The bounds are exact there. A false property stays open without an error, and a true one is proved."""
    W = np.array([[1.0, -2.0], [0.5, 1.0]], dtype=np.float32)
    nodes = [helper.make_node("Gemm", ["x", "W"], ["h"], transB=1)]
    nodes += [helper.make_node("Relu", ["h"], ["r"])] if kind == "stable" else []
    nodes.append(helper.make_node("Gemm", ["r" if kind == "stable" else "h", "W"], ["y"], transB=1))
    graph = helper.make_graph(nodes, "net", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
                              [numpy_helper.from_array(W, "W")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=7), tmp_path / "n.onnx")
    lb, ub, G = np.array([3.0, 1.0]), np.array([3.5, 1.2]), np.eye(2)[:1]    # both inputs of the ReLUs are positive
    least = min(float((W @ (W @ x))[0]) for x in np.stack(np.meshgrid(*zip(lb, ub)), -1).reshape(-1, 2))
    net = cb.load_conv_onnx(str(tmp_path / "n.onnx"))
    assert cb.Search(net).prove(lb, ub, G, [least - 1e-6], seconds=20)
    assert not cb.Search(net).prove(lb, ub, G, [least + 1e-6], seconds=20)


def test_a_stuck_part_that_stays_open_is_no_proof():
    class Problem(sp.Parts):
        fast_rows, sure_rows = 7, 5

        def value(self, r, s, a, b):
            return (a * 0).sum(1) + (b * 0).sum(1) + 1.0

        def sure(self, r, s, a, b):
            return torch.where(r == 1, float("nan"), 1.0)

        def gains(self, r, s, a, b):
            return torch.full((len(r),), -1.0), torch.zeros(s.shape)
    assert not sp.split_search(Problem(), torch.arange(3), torch.zeros(3, 4), torch.zeros(3, 4), float("inf"))


def _chain(tmp_path, weights, relu):
    """A chain of Gemm layers with 64-bit weights, with or without ReLUs in between."""
    nodes, last = [], "x"
    for k, _ in enumerate(weights):
        nodes.append(helper.make_node("Gemm", [last, f"W{k}"], [f"h{k}"], transB=1))
        last = f"h{k}"
        if relu and k < len(weights) - 1:
            nodes.append(helper.make_node("Relu", [last], [f"r{k}"]))
            last = f"r{k}"
    ends = [[helper.make_tensor_value_info(name, TensorProto.DOUBLE, [1, n])]
            for name, n in (("x", weights[0].shape[1]), (last, weights[-1].shape[0]))]
    graph = helper.make_graph(nodes, "net", *ends, [numpy_helper.from_array(W, f"W{k}") for k, W in enumerate(weights)])
    path = tmp_path / f"chain{relu}.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), path)
    return cb.load_conv_onnx(path)


@pytest.mark.parametrize("relu", [False, True])
def test_coefficients_that_get_too_small_on_their_way_back(tmp_path, relu):
    """The coefficients of the last two layers are rounded to whole multiples of 2^-1074, which changes the sign of
    their sum, and the first layers make them large again. The exact output is -2^-97."""
    weights = [np.eye(3) * 2.0 ** 500, np.eye(3) * 2.0 ** 500, np.diag([1.625, 1.625, 3.375]) * 2.0 ** -474,
               np.array([[1.0, 1.0, -1.0]]) * 2.0 ** -600]
    net, x = _chain(tmp_path, weights, relu), np.full((1, 3), 2.0 ** -20)
    exact = -Fraction(1, 8) * Fraction(2) ** (1000 - 474 - 600 - 20)
    for limit in (float(exact), float(exact) / 2, 0.0):
        assert not cb.Search(net).prove(x, x, np.ones((1, 1)), np.array([limit]), seconds=5)
    assert cb.Search(net).prove(x, x, np.ones((1, 1)), np.array([-1e-20]), seconds=5)


@pytest.mark.parametrize("least", [1e-160, 1e-310])
def test_a_normalization_with_products_that_are_too_small_is_refused(tmp_path, least):
    def change(nodes, weights):
        for name in weights:
            weights[name] = weights[name].astype(np.float64)
        weights["c0_scale"][1] = least
        weights["c0_W"][1, 0, 0, 0] = 1e-160 if least > 1e-200 else 1.0
    model = onnx.load(_file(tmp_path, 0, change=change))
    with pytest.raises(NotImplementedError, match="too small"):
        cb._Loader(model)
