"""The model of the 8-bit kernels (`n2v.utils.eight_bit`) against ONNX Runtime itself."""

import os

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from n2v.utils import eight_bit
from n2v.utils.eight_bit import EightBitNetwork, _ClippedPairs, _Rounded


def _processor_clips():
    if not os.path.exists("/proc/cpuinfo"):
        return False              # unknown: the tests of a processor that clips do not run
    with open("/proc/cpuinfo") as f:
        flags = next(line for line in f if line.startswith("flags")).split()
    return "avx2" in flags and not {"avx512_vnni", "avx_vnni"} & set(flags)


clipping = pytest.mark.skipif(not _processor_clips(), reason="this processor adds 8-bit products without clipping")


class _File:
    """Writes a file with rounded tensors, node by node."""

    def __init__(self):
        self.nodes, self.stored, self.n = [], [], 0

    def store(self, value):
        self.n += 1
        self.stored.append(numpy_helper.from_array(np.asarray(value), f"c{self.n}"))
        return f"c{self.n}"

    def add(self, kind, *inputs, **attributes):
        self.n += 1
        self.nodes.append(helper.make_node(kind, list(inputs), [f"t{self.n}"], name=f"{kind}{self.n}", **attributes))
        return f"t{self.n}"

    def round(self, x, scale, zero=0, dtype=np.uint8):
        ends = [self.store(np.float32(scale)), self.store(dtype(zero))]
        return self.add("DequantizeLinear", self.add("QuantizeLinear", x, *ends), *ends)

    def weights(self, w, scale):
        return self.add("DequantizeLinear", self.store(w.astype(np.int8)), self.store(np.float32(scale)),
                        self.store(np.int8(0)))

    def bias(self, b, scale):
        return self.add("DequantizeLinear", self.store(np.asarray(b, np.int32)), self.store(np.float32(scale)),
                        self.store(np.int32(0)))

    def save(self, path, shape, out, out_shape=None):
        graph = helper.make_graph(self.nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                                  [helper.make_tensor_value_info(out, TensorProto.FLOAT, out_shape)], self.stored)
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(path))
        return str(path)


def _runtime(path, x, optimized=True):
    options = ort.SessionOptions()
    if not optimized:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]


def _large(rng, shape):
    """Weights near the ends, so that pairs of products leave the 16-bit range."""
    return np.where(rng.random(shape) < 0.5, rng.integers(90, 128, shape), rng.integers(-128, -60, shape))


def _dense(path, kind="MatMul", inputs=6, seed=0):
    rng, f = np.random.default_rng(seed), _File()
    x = f.round("x", 1 / 255)
    w = _large(rng, (inputs, 9))
    if kind == "Gemm":
        y = f.add("Gemm", x, f.weights(w.T, 0.01), f.bias(rng.integers(-9000, 9000, 9), 0.01 / 255), transB=1)
    else:
        y = f.add("MatMul", x, f.weights(w, 0.01))
    y = f.add("Relu", f.round(y, 0.05, 128))
    return f.save(path, [4, inputs], f.add("MatMul", f.round(y, 0.03), f.weights(_large(rng, (9, 2)), 0.01)))


def _convolutions(path, channels=6, seed=0):
    rng, f = np.random.default_rng(seed), _File()
    x = f.round("x", 1 / 255)
    bias = f.bias(rng.integers(-5000, 5000, 8), 0.01 / 255)
    y = f.add("Conv", x, f.weights(_large(rng, (8, channels, 3)), 0.01), bias, kernel_shape=[3], pads=[1, 1],
              strides=[1])
    y = f.add("Conv", f.round(y, 0.05, 128), f.weights(_large(rng, (4, 8, 3)), 0.01), kernel_shape=[3], pads=[1, 1],
              strides=[2])
    return f.save(path, [1, channels, 10], f.round(y, 0.2, 128))


def _rounded_agrees(path, x, tolerance, ends=(-np.inf, np.inf)):
    """How far the runtime is from the outputs node by node, if the model agrees with the runtime."""
    net = EightBitNetwork(path)
    assert not net.given
    y = net([torch.as_tensor(x)], {}).numpy().clip(*ends)
    want, plain = _runtime(path, x), _runtime(path, x, optimized=False)
    assert np.abs(y - want).max() <= tolerance, "not what the kernels calculate"
    return np.abs(plain - want).max()


@clipping
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("kind,inputs", [("MatMul", 6), ("Gemm", 6), ("MatMul", 7), ("Gemm", 40)])
def test_matrix_products_as_in_the_runtime(tmp_path, kind, inputs, seed):
    x = np.random.default_rng(seed).uniform(0.5, 1, (4, inputs)).astype(np.float32)
    # The clipping moves the outputs by much more than one step of the rounding.
    assert _rounded_agrees(_dense(tmp_path / "n.onnx", kind, inputs, seed), x, 1e-3) > 0.1


@clipping
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("channels", [5, 6, 16])
def test_convolutions_as_in_the_runtime(tmp_path, channels, seed):
    x = np.random.default_rng(seed).uniform(0.5, 1, (1, channels, 10)).astype(np.float32)
    # The model leaves out the last rounding, with steps of 0.2 from -25.6 to 25.4.
    assert _rounded_agrees(_convolutions(tmp_path / "n.onnx", channels, seed), x, 0.1001, (-25.6, 25.4)) > 0.4


def test_the_same_as_node_by_node_when_nothing_is_clipped(tmp_path):
    """Small weights, on every processor."""
    rng, f = np.random.default_rng(3), _File()
    y = f.add("MatMul", f.round("x", 1 / 255), f.weights(rng.integers(-60, 60, (6, 9)), 0.01))
    y = f.add("Tanh", f.round(y, 0.03, 128))
    path = f.save(tmp_path / "n.onnx", [4, 6], f.add("MatMul", f.round(y, 0.01, 100),
                                                     f.weights(rng.integers(-60, 60, (9, 2)), 0.02)))
    x = rng.uniform(0, 1, (4, 6)).astype(np.float32)
    y = EightBitNetwork(path)([torch.as_tensor(x)], {}).numpy()
    assert np.abs(y - _runtime(path, x, optimized=False)).max() <= 1e-4


def test_slope_of_clipped_pairs():
    """Against differences, at points where no pair is within a step of the ends of the 16-bit range."""
    rng = np.random.default_rng(0)
    A, W = (torch.tensor(v, dtype=torch.float64) for v in (rng.uniform(100, 255, (3, 5)), _large(rng, (5, 4))))
    pairs = torch.nn.functional.pad(A, (0, 1))[:, :, None] * torch.nn.functional.pad(W, (0, 0, 0, 1))
    pairs = pairs[:, 0::2] + pairs[:, 1::2]
    assert (pairs.abs() > 32768).any() and (pairs.abs() < 32767).any() and (pairs.abs() - 32767.5).abs().min() > 5
    assert torch.autograd.gradcheck(lambda a: _ClippedPairs.apply(a, W), A.requires_grad_(True), eps=1e-3)


def test_the_same_in_portions(monkeypatch):
    rng = np.random.default_rng(1)
    A, W = (torch.tensor(v, dtype=torch.float64) for v in (rng.integers(0, 256, (7, 6)), _large(rng, (6, 4))))
    whole, weights = A.clone().requires_grad_(True), torch.tensor(rng.normal(size=(7, 4)))
    want = _ClippedPairs.apply(whole, W)
    want.backward(weights)
    monkeypatch.setattr(eight_bit, "_PRODUCTS", 30)
    part = A.clone().requires_grad_(True)
    got = _ClippedPairs.apply(part, W)
    got.backward(weights)
    assert torch.equal(got, want) and torch.allclose(part.grad, whole.grad)


def test_slope_of_the_rounding():
    x = torch.tensor([-9.0, -1.0, 0.26, 1.0, 9.0], requires_grad=True)
    q = _Rounded.apply(x, torch.tensor(0.5), 3.0, 0, 7)
    q.sum().backward()
    assert q.tolist() == [0, 1, 4, 5, 7] and x.grad.tolist() == [0, 2, 2, 2, 0]


def test_a_clipped_output_still_has_a_slope(tmp_path):
    """The file rounds its last tensor to 0 for all these inputs. The model leaves that rounding out."""
    f = _File()
    y = f.add("MatMul", f.round("x", 1 / 255), f.weights(np.full((2, 1), 50), 0.01))
    path = f.save(tmp_path / "n.onnx", [1, 2], f.add("Sigmoid", f.round(f.add("Sub", y, f.store(np.float32(9))), 0.1)))
    x = torch.tensor([[0.2, 0.7]], requires_grad=True)
    EightBitNetwork(path)([x], {}).sum().backward()
    assert (_runtime(path, x.detach().numpy()) == 0.5).all() and (x.grad > 0).all()


def _image(path, rounded=True):
    """A convolution over two axes, which has no model, and a dense part after it."""
    rng, f = np.random.default_rng(0), _File()
    y = f.add("Conv", f.round("x", 1 / 255), f.weights(rng.integers(-60, 60, (4, 2, 3, 3)), 0.01), kernel_shape=[3, 3])
    y = f.add("Relu", f.round(y, 0.05, 128) if rounded else y)
    y = f.add("Mul", y, f.add("GlobalAveragePool", y))
    y = f.add("Flatten", f.round(y, 0.023), axis=1)
    return f.save(path, [1, 2, 5, 5], f.add("MatMul", y, f.weights(rng.integers(-60, 60, (36, 3)), 0.01)))


def test_takes_a_tensor_without_a_model_from_the_runtime(tmp_path):
    path, x = _image(tmp_path / "n.onnx"), np.random.default_rng(1).uniform(0, 1, (1, 2, 5, 5)).astype(np.float32)
    net = EightBitNetwork(path)
    assert len(net.given) == 1
    given, want = net.measure([x]), _runtime(path, x)
    # A few numbers may be rounded to the other side, which moves an output by 0.014 at most.
    assert np.abs(net([torch.as_tensor(x)], given).numpy() - want).max() <= 0.03
    assert np.abs(net([torch.as_tensor(x)], {k: 0 * v for k, v in given.items()}).numpy() - want).max() > 0.1


def test_refuses_what_it_cannot_take_from_the_runtime(tmp_path):
    with pytest.raises(ValueError, match="no model of Conv"):
        EightBitNetwork(_image(tmp_path / "n.onnx", rounded=False))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no graphics card"))])
def test_a_number_from_a_shape(tmp_path, device):
    rng, f = np.random.default_rng(3), _File()
    y = f.round(f.add("MatMul", f.round("x", 1 / 255), f.weights(rng.integers(-60, 60, (6, 9)), 0.01)), 0.03, 128)
    width = f.add("Cast", f.add("Gather", f.add("Shape", y), f.store(np.int64(1))), to=TensorProto.FLOAT)
    path = f.save(tmp_path / "n.onnx", [4, 6], f.add("Div", y, f.add("Sqrt", width)))
    x = rng.uniform(0, 1, (4, 6)).astype(np.float32)
    y = EightBitNetwork(path, device)([torch.as_tensor(x, device=device)], {}).cpu().numpy()
    assert np.abs(y - _runtime(path, x, optimized=False)).max() <= 0.0051   # half a step of the last rounding
