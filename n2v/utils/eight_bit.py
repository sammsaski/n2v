"""The arithmetic of a quantized network in ONNX Runtime on x86 processors
without the VNNI instructions, with gradients.

Its kernels multiply unsigned 8-bit inputs with signed 8-bit weights and add
the products of neighbours in pairs, in 16 bits (`vpmaddubsw`). A sum outside
of the 16-bit range is clipped to it. So the outputs of the same file differ
between processors, and also from the outputs node by node.

The outputs here follow the kernels closely, but not in every last bit. They
steer a search. The file itself, in ONNX Runtime, decides on what is found.
"""

from typing import Dict, List, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper, numpy_helper

from n2v.utils.dequantized import _dequantized

_PRODUCTS = 2 ** 27                     # the most pairs of products in memory at once
_LEAST, _MOST = -2 ** 15, 2 ** 15 - 1


class _ClippedPairs(torch.autograd.Function):
    """The matrix product of A (T, K) and W (K, N) with each pair of the products 2 k and 2 k + 1 clipped to 16 bits."""

    @staticmethod
    def _pairs(A, W):
        step = max(1, _PRODUCTS // max(1, W.shape[0] // 2 * W.shape[1]))
        for at in range(0, len(A), step):
            part = A[at:at + step]
            yield slice(at, at + step), part[:, 0::2, None] * W[0::2] + part[:, 1::2, None] * W[1::2]

    @staticmethod
    def forward(ctx, A, W):
        ctx.width = A.shape[1]
        if ctx.width % 2:
            A, W = torch.nn.functional.pad(A, (0, 1)), torch.nn.functional.pad(W, (0, 0, 0, 1))
        ctx.save_for_backward(A, W)
        out = A.new_empty(len(A), W.shape[1])
        for rows, pairs in _ClippedPairs._pairs(A, W):
            out[rows] = pairs.clamp_(_LEAST, _MOST).sum(1)
        return out

    @staticmethod
    def backward(ctx, grad):
        A, W = ctx.saved_tensors
        out = torch.empty_like(A)
        for rows, pairs in _ClippedPairs._pairs(A, W):
            passed = ((pairs > _LEAST) & (pairs < _MOST)).to(A.dtype).mul_(grad[rows][:, None])
            out[rows, 0::2] = (passed * W[0::2]).sum(-1)
            out[rows, 1::2] = (passed * W[1::2]).sum(-1)
        return out[:, :ctx.width], None


class _Rounded(torch.autograd.Function):
    """x / scale + zero as a whole number of the range, with the slope 1 / scale inside of it."""

    @staticmethod
    def forward(ctx, x, scale, zero, least, most):
        q = torch.round(x / scale) + zero
        ctx.save_for_backward((q >= least) & (q <= most), scale)
        return q.clamp(least, most)

    @staticmethod
    def backward(ctx, grad):
        inside, scale = ctx.saved_tensors
        return grad * inside / scale, None, None, None, None


def _slice(x, starts, ends, axes=None, steps=None):
    axes = range(len(starts)) if axes is None else axes.tolist()
    steps = [1] * len(starts) if steps is None else steps.tolist()
    for start, end, axis, step in zip(starts.tolist(), ends.tolist(), axes, steps):
        if step < 1:
            raise ValueError("a Slice with a negative step")
        x = x[(slice(None),) * (axis % x.ndim) + (slice(start, end, step),)]
    return x


def _unsqueeze(x, axes):
    rank = x.ndim + len(axes)
    for axis in sorted(axis % rank for axis in axes):
        x = x.unsqueeze(axis)
    return x


def _over_axes(function):
    """ReduceMean and ReduceSum, with the axes as an attribute or as an input."""
    def run(a, x, axes=None):
        axes = a.get("axes") if axes is None else axes.tolist()
        return function(x, tuple(axes or range(x.ndim)), keepdim=bool(a.get("keepdims", 1)))
    return run


def _gather(a, x, index):
    axis = a.get("axis", 0) % x.ndim
    taken = torch.index_select(x, axis, index.reshape(-1).to(x.device) % x.shape[axis])
    return taken.reshape((*x.shape[:axis], *index.shape, *x.shape[axis + 1:]))


# The operations without 8-bit kernels here: (attributes, inputs) -> output. Shapes and indices stay on the processor.
_PLAIN = {
    "Add": lambda a, x, y: x + y,
    "Sub": lambda a, x, y: x - y,
    "Mul": lambda a, x, y: x * y,
    "Div": lambda a, x, y: x / y if x.is_floating_point() else torch.div(x, y, rounding_mode="trunc"),
    "Pow": lambda a, x, y: x ** y,
    "Sqrt": lambda a, x: torch.sqrt(x),
    "Erf": lambda a, x: torch.erf(x),
    "Tanh": lambda a, x: torch.tanh(x),
    "Sigmoid": lambda a, x: torch.sigmoid(x),
    "Relu": lambda a, x: torch.relu(x),
    "Identity": lambda a, x: x,
    "Softmax": lambda a, x: torch.softmax(x, a.get("axis", -1)),
    "Transpose": lambda a, x: x.permute(*a.get("perm", range(x.ndim)[::-1])),
    "Shape": lambda a, x: torch.tensor(x.shape),
    "Cast": lambda a, x: x.float() if a["to"] == onnx.TensorProto.FLOAT else x.long().cpu(),
    "Unsqueeze": lambda a, x, axes=None: _unsqueeze(x, a["axes"] if axes is None else axes.tolist()),
    "Concat": lambda a, *x: torch.cat(x, a["axis"]),
    "Flatten": lambda a, x: x.reshape(int(np.prod(x.shape[:a.get("axis", 1)])), -1),
    "Reshape": lambda a, x, shape: x.reshape([x.shape[i] if n == 0 else n for i, n in enumerate(shape.tolist())]),
    "Slice": lambda a, x, *bounds: _slice(x, *bounds),
    "Gather": _gather,
    "GlobalAveragePool": lambda a, x: x.mean(tuple(range(2, x.ndim)), keepdim=True),
    "ReduceMean": _over_axes(torch.mean),
    "ReduceSum": _over_axes(torch.sum),
}
_WEIGHTED = ("Conv", "MatMul", "Gemm")


class EightBitNetwork:
    """The network of a file with QuantizeLinear and DequantizeLinear nodes, calculated as the 8-bit kernels do it.

    An operation that is not modelled here (a convolution over more than one
    axis) has its rounded output in `given`: `measure` reads it from ONNX
    Runtime, and it has no slope. The roundings after the last matrix product
    are left out, so that a clipped output still has a slope.

    Attributes:
        inputs: The names of the inputs.
        given: The names of the tensors that a call needs besides the inputs.

    Raises:
        ValueError: The file has an operation that is neither modelled nor
            followed by a rounding.
    """

    def __init__(self, path: str, device="cpu"):
        model = onnx.load(path)
        self._device, self._kept = device, {}
        self._stored = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
        self._attributes, self._maker, readers = {}, {}, {}
        for node in model.graph.node:
            attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == "Constant" and "value" in attributes:
                self._stored[node.output[0]] = numpy_helper.to_array(attributes["value"])
                continue
            self._attributes[node.output[0]] = attributes
            self._maker.update((name, node) for name in node.output)
            for name in node.input:
                readers.setdefault(name, []).append(node)
        self.inputs = [i.name for i in model.graph.input if i.name not in self._stored]
        self._output, = (out.name for out in model.graph.output)
        given = set()
        for node in self._nodes([self._output]):
            if not self._modelled(node):
                after = readers.get(node.output[0], [])
                if not after or any(reader.op_type != "QuantizeLinear" for reader in after):
                    raise ValueError(f"no model of {node.op_type} ({node.name})")
                given.update(reader.output[0] for reader in after)
        self._order = self._nodes([self._output], given)
        self.given = sorted(given & {name for node in self._order for name in node.input})
        before = {id(node) for node in self._nodes([name for node in self._order if node.op_type in _WEIGHTED
                                                    for name in node.input], given)}
        self._free = {node.output[0] for node in self._order
                      if node.op_type == "QuantizeLinear" and id(node) not in before}
        for name in self.given:
            model.graph.output.append(helper.make_tensor_value_info(name, self._type_of_rounded(name), None))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = self.given and ort.InferenceSession(model.SerializeToString(), options,
                                                            providers=["CPUExecutionProvider"])

    def _nodes(self, wanted: Sequence[str], given=()) -> List[onnx.NodeProto]:
        """The nodes that `wanted` depends on, in an order to calculate them."""
        seen, order, stack = set(given), [], [(name, False) for name in wanted]
        while stack:
            name, ready = stack.pop()
            if ready:
                order.append(self._maker[name])
            elif name not in seen and name in self._maker:
                node = self._maker[name]
                seen.update(node.output)
                stack.append((name, True))
                stack += [(before, False) for before in node.input]
        return order

    def _type_of_rounded(self, name):
        zero = self._maker[name].input[2:]
        return helper.np_dtype_to_tensor_dtype(self._stored[zero[0]].dtype if zero else np.dtype(np.uint8))

    def _eight_bits(self, node):
        """(the rounded input, its scale and zero point, the stored weights and their scale) of a matrix product with
        unsigned 8-bit inputs and signed 8-bit weights, else None."""
        found = [self._maker.get(name) for name in node.input[:2]]
        if any(n is None or n.op_type != "DequantizeLinear" or len(n.input) < 3 for n in found):
            return None
        (x, x_scale, x_zero), (w, w_scale, w_zero) = (n.input for n in found)
        stored = [self._stored.get(name) for name in (x_scale, x_zero, w, w_scale, w_zero)]
        if x in self._stored or any(v is None for v in stored) or stored[0].size != 1:
            return None
        scale, zero, weights, weight_scale, weight_zero = stored
        if zero.dtype != np.uint8 or weights.dtype != np.int8 or np.any(weight_zero):
            return None
        return x, float(scale), float(zero), weights, weight_scale

    def _modelled(self, node):
        a = self._attributes[node.output[0]]
        if node.op_type in ("Conv", "Gemm"):
            product = self._eight_bits(node)
            if product is None:
                return False
            if node.op_type == "Gemm":
                return a.get("alpha", 1.0) == a.get("beta", 1.0) == 1.0 and not a.get("transA", 0)
            return (product[3].ndim == 3 and a.get("group", 1) == 1 and set(a.get("dilations", [1])) == {1}
                    and a.get("auto_pad", b"NOTSET") == b"NOTSET")
        return node.op_type in _PLAIN or node.op_type in ("MatMul", "QuantizeLinear", "DequantizeLinear")

    def _constant(self, name):
        if name not in self._kept:
            value = np.array(self._stored[name])
            whole = value.dtype.kind in "iub"
            self._kept[name] = (torch.as_tensor(value.astype(np.int64)) if whole else
                                torch.as_tensor(value.astype(np.float32), device=self._device))
        return self._kept[name]

    def _product(self, node, values):
        """The matrix product of rounded inputs and stored weights, in clipped pairs."""
        name, scale, zero, weights, weight_scale = self._eight_bits(node)
        a, q = self._attributes[node.output[0]], values[name]
        if node.output[0] not in self._kept:
            matrix = weights.astype(np.float32)
            if node.op_type == "Conv":
                matrix = matrix.transpose(2, 1, 0).reshape(-1, len(weights))
            elif node.op_type == "Gemm" and a.get("transB", 0):
                matrix = matrix.T
            scales = scale * np.broadcast_to(np.ravel(weight_scale), matrix.shape[1:])
            self._kept[node.output[0]] = [torch.as_tensor(np.array(v, dtype=np.float32), device=self._device)
                                          for v in (matrix, zero * matrix.sum(0), scales)]
        matrix, of_zero, scales = self._kept[node.output[0]]
        if node.op_type == "Conv":
            before, after = a.get("pads", [0, 0])
            windows = torch.nn.functional.pad(q - zero, (before, after)) + zero
            windows = windows.unfold(2, weights.shape[2], a.get("strides", [1])[0])
            rows = windows.permute(0, 2, 3, 1)
            shape, rows = rows.shape[:2], rows.reshape(-1, len(matrix))
        else:
            shape, rows = q.shape[:-1], q.reshape(-1, q.shape[-1])
        y = (_ClippedPairs.apply(rows, matrix) - of_zero) * scales
        if len(node.input) > 2 and node.input[2]:
            y = y + self._value(node.input[2], values)
        y = y.reshape(*shape, -1)
        return y.transpose(1, 2) if node.op_type == "Conv" else y

    def _value(self, name, values):
        return values[name] if name in values else self._constant(name)

    def _calculate(self, node, values):
        a, inputs = self._attributes[node.output[0]], [name for name in node.input if name]
        if node.op_type == "QuantizeLinear":
            x = self._value(inputs[0], values)
            if node.output[0] in self._free:
                return x
            zero = self._stored[inputs[2]] if len(inputs) > 2 else np.zeros((), np.uint8)
            ends = np.iinfo(zero.dtype)
            return _Rounded.apply(x, self._constant(inputs[1]), float(zero), ends.min, ends.max)
        if node.op_type == "DequantizeLinear":
            if inputs[0] in self._stored:
                if node.output[0] not in self._kept:
                    q, scale, *zero = (self._stored[name] for name in inputs)
                    numbers = _dequantized(q, scale, zero[0] if zero else np.zeros_like(scale, dtype=np.int64),
                                           a.get("axis", 1))
                    self._kept[node.output[0]] = torch.as_tensor(numbers, device=self._device)
                return self._kept[node.output[0]]
            if inputs[0] in self._free:
                return values[inputs[0]]
            zero = float(self._stored[inputs[2]]) if len(inputs) > 2 else 0.0
            return (values[inputs[0]] - zero) * self._constant(inputs[1])
        if node.op_type in _WEIGHTED and self._eight_bits(node) is not None:
            return self._product(node, values)
        x = [self._value(name, values) for name in inputs]
        # A number that comes from a shape is on the processor.
        x = [v.to(self._device) if v.is_floating_point() else v for v in x]
        return x[0] @ x[1] if node.op_type == "MatMul" else _PLAIN[node.op_type](a, *x)

    def measure(self, inputs: Sequence[np.ndarray]) -> Dict[str, torch.Tensor]:
        """The tensors of `given` in ONNX Runtime."""
        if not self.given:
            return {}
        found = self._session.run(self.given, dict(zip(self.inputs, inputs)))
        return {name: torch.as_tensor(q.astype(np.float32), device=self._device) for name, q in zip(self.given, found)}

    def __call__(self, inputs: Sequence[torch.Tensor], given: Dict[str, torch.Tensor]) -> torch.Tensor:
        """The output for tensors of the shapes of the inputs, with the `given` tensors from `measure`."""
        values = dict(zip(self.inputs, inputs))
        values.update(given)
        for node in self._order:
            values[node.output[0]] = self._calculate(node, values)
        return values[self._output]
