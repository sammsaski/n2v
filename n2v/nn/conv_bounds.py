"""Proofs for ReLU networks with convolutions and residual sums on the CPU or the graphics card.

Over a small box most ReLUs have a known sign. The others, the open ones, are numbered layer by layer, and the
network becomes small: the input of each open ReLU, and each row of the property, is a linear function of the
input x of the network and of the outputs r of the open ReLUs before it. One backward pass through the layers
gives its coefficients. All bounds, the search for good slopes and the splits then work with these few rows.

The bounds of the layers hold on the whole box first. Then each part gets its own ones, which only hold where the
outputs are unsafe (``Search.assume``). A part is proved when no point is left there.

Precision
    The rows are computed with 64-bit numbers. Each has a bound e of its error on the box: a pass takes the
    coefficients that it computed as given, so for a map x W + b with coefficients g and |x| <= m the rounding
    costs at most K |g| (m |W| + |b|), where K covers the longest sum in any order several times. The search
    works with the rows in 32 bits and only proposes slopes, multipliers and splits. Every bound that counts is
    computed again in 64 bits, with the errors of the rows and its own rounding subtracted.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from n2v._budget import check_time
from n2v.nn.split_search import Parts, improve, split_search
from n2v.nn.vit_bounds import relu_lines
from n2v.nn.vit_crown import _require_same_outputs
from n2v.utils.ns_certificate import require_gradual_underflow


@dataclass
class Op:
    """One layer: value ``out`` from the values ``inputs``. ``size`` holds the absolute values behind b."""
    kind: str                                   # conv, deconv, linear, scale, pick, view, relu, add, maxpool
    out: int
    inputs: Tuple[int, ...]
    W: Optional[torch.Tensor] = None            # conv [out, in, k, k], deconv [in, out, k, k], linear [out, in],
    #                                             scale: the factor of each entry
    b: Optional[torch.Tensor] = None
    size: Optional[torch.Tensor] = None
    stride: Tuple[int, int] = (1, 1)
    pad: Tuple[int, int] = (0, 0)
    at: Optional[torch.Tensor] = None           # pick: entry i of the output is 0 or entry at[i] - 1 of the input
    kernel: Tuple[int, int] = (1, 1)            # maxpool: the size of its windows
    exact: bool = False                         # W and b are numbers of the file, not rounded results


class ConvNet:
    """The layers of a network in order. Value 0 is the input and the last value the output."""

    def __init__(self, ops, shapes):
        self.ops, self.shapes = ops, shapes     # shapes without the batch dimension
        self.device, self.dtype = torch.device("cpu"), torch.float64

    def to(self, device, dtype) -> ConvNet:
        def put(x):
            return None if x is None else x.to(device, dtype)
        net = ConvNet([replace(o, W=put(o.W), b=put(o.b), size=put(o.size),
                               at=None if o.at is None else o.at.to(device)) for o in self.ops], self.shapes)
        net.device, net.dtype = torch.device(device), dtype
        return net

    def map(self, op, x, W):
        """The linear part of a layer with the weights ``W``. Written as a matrix product over the windows of the
        input, because the libraries may choose a faster convolution whose rounding has no simple bound."""
        out = self.shapes[op.out]
        if op.kind == "linear":
            return x @ W.T
        if op.kind == "scale":
            return x.reshape(len(x), *out) * W
        if op.kind == "view":
            return x.reshape(len(x), *out)
        if op.kind == "pick":
            return F.pad(x.flatten(1), (1, 0))[:, op.at].reshape(len(x), *out)
        if op.kind == "deconv":
            return F.fold(W.flatten(1).T @ x.flatten(2), out[1:], W.shape[2:], padding=op.pad, stride=op.stride)
        windows = F.unfold(x, W.shape[2:], padding=op.pad, stride=op.stride)
        return (W.flatten(1) @ windows).reshape(len(x), *out)

    def back(self, op, g):
        """The transposed linear part: coefficients of the inputs from those of the outputs."""
        shape = self.shapes[op.inputs[0]]
        if op.kind == "linear":
            return g @ op.W
        if op.kind in ("scale", "view"):
            return (g if op.W is None else g * op.W).reshape(len(g), *shape)
        if op.kind == "pick":
            back = g.new_zeros(len(g), int(np.prod(shape)) + 1).index_add_(1, op.at, g.flatten(1))
            return back[:, 1:].reshape(len(g), *shape)
        if op.kind == "deconv":
            windows = F.unfold(g, op.W.shape[2:], padding=op.pad, stride=op.stride)
            return (op.W.flatten(1) @ windows).reshape(len(g), *shape)
        return F.fold(op.W.flatten(1).T @ g.flatten(2), shape[1:], op.W.shape[2:], padding=op.pad, stride=op.stride)

    def shift(self, op, b):
        """The numbers ``b`` of a layer, one for each channel or for each entry, in the shape of its output."""
        return b if op.kind == "scale" else b.reshape(-1, *[1] * (len(self.shapes[op.out]) - 1))

    def forward(self, x) -> Dict[int, torch.Tensor]:
        """All values for inputs [B, *shape]."""
        v = {0: x}
        for op in self.ops:
            a = v[op.inputs[0]]
            if op.b is not None:
                v[op.out] = self.map(op, a, op.W) + self.shift(op, op.b)
            elif op.kind == "relu":
                v[op.out] = a.clamp_min(0)
            elif op.kind == "add":
                v[op.out] = a + v[op.inputs[1]]
            elif op.kind == "maxpool":
                v[op.out] = F.max_pool2d(a, op.kernel, op.stride)
            else:
                v[op.out] = self.map(op, a, None)
        return v

    def reach(self, G) -> Dict[int, torch.Tensor]:
        """Which entries of each value G y can depend on. ``G`` [S, *output]."""
        need = {len(self.shapes) - 1: (G != 0).any(0, keepdim=True)}
        for op in reversed(self.ops):
            z = need.get(op.out)
            if z is None:
                continue
            if op.kind not in ("relu", "add"):                      # counts, so nothing cancels or gets too small
                W = None if op.W is None else (op.W != 0).to(self.dtype)
                z = self.back(replace(op, W=W), z.to(self.dtype)) > 0
            for x in op.inputs:
                back = z.reshape(1, *self.shapes[x])
                need[x] = need[x] | back if x in need else back
        return need


_MOVES = {"Concat", "DepthToSpace", "Expand", "Flatten", "Gather", "Identity", "Pad", "Reshape", "Slice", "Split",
          "Squeeze", "Tile", "Transpose", "Unsqueeze"}                              # layers that only move entries
_COPIES = _MOVES | {"Constant", "ConstantOfShape", "Shape", "Size"}     # among constants, these give exact numbers
_EPSILON = float(np.float32(1e-5))      # the default of a BatchNormalization in the standard, which is a float32


class _Loader:
    """Reads an ONNX graph for one input, that is, with 1 for a batch dimension without a size.

    ``const`` holds the arrays that do not depend on the input. ``value`` holds, for each other name, the number of
    its value in the network and its shape in the file. The network leaves out a leading dimension of 1.
    """

    def __init__(self, model):
        from onnx import numpy_helper
        graph = model.graph
        self.opsets = list(model.opset_import)
        self.const = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
        source = [i for i in graph.input if i.name not in self.const]
        if len(source) != 1 or len(graph.output) != 1:
            raise NotImplementedError("only networks with one input and one output are covered")
        dims = [d.dim_value for d in source[0].type.tensor_type.shape.dim]
        full = (dims[0] or 1, *dims[1:]) if dims else ()
        if not full or 0 in full:
            raise NotImplementedError("the shape of the input is not fixed")
        self.shapes, self.ops, self.value = [self.inner(full)], [], {source[0].name: (0, full)}
        self.readers = [name for node in graph.node for name in node.input] + [graph.output[0].name]
        for node in graph.node:
            self.node = node
            self.read(node, self.attributes(node))
        last, full = self.value.get(graph.output[0].name, (None, ()))
        if last != len(self.shapes) - 1:
            raise NotImplementedError("the output of the network is not its last layer")
        if len(self.shapes[last]) != 1:
            self.add("view", [last], (1, int(np.prod(full))))
        self.cancel()

    @staticmethod
    def inner(full):
        return tuple(int(n) for n in (full[1:] if len(full) > 1 and full[0] == 1 else full or (1,)))

    @staticmethod
    def attributes(node):
        import onnx
        return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}

    def refuse(self, why):
        raise NotImplementedError(f"{self.node.op_type} {self.node.name or self.node.output[0]}: {why}")

    def real(self, name):
        if name not in self.const:
            self.refuse("a weight is no constant")
        return torch.from_numpy(np.array(self.const[name], dtype=np.float64))

    def add(self, kind, inputs, full, **more):
        """A new layer with the output shape ``full`` in the file. Returns the value."""
        self.shapes.append(self.inner(full))
        self.ops.append(Op(kind, len(self.shapes) - 1, tuple(inputs), **more))
        return len(self.shapes) - 1, tuple(int(n) for n in full)

    def set(self, value):
        self.value[self.node.output[0]] = value

    def evaluate(self, arrays):
        """The outputs of the node for the given inputs."""
        from onnx import helper
        from onnx.reference import ReferenceEvaluator
        names = [n for n in dict.fromkeys(self.node.input) if n]
        inputs = [helper.make_tensor_value_info(n, helper.np_dtype_to_tensor_dtype(np.asarray(arrays[n]).dtype), None)
                  for n in names]
        outputs = [helper.make_empty_tensor_value_info(n) for n in self.node.output]
        model = helper.make_model(helper.make_graph([self.node], "node", inputs, outputs), opset_imports=self.opsets)
        try:
            return [np.asarray(y) for y in ReferenceEvaluator(model).run(None, {n: arrays[n] for n in names})]
        except Exception as e:  # noqa: BLE001 - whatever does not run is not covered
            raise NotImplementedError(f"{self.node.op_type} {self.node.name}: cannot be evaluated") from e

    def pick(self, value, at):
        """The value with the entries ``at``: 0 for a zero, i + 1 for entry i."""
        k, full = value
        if at.shape == full and np.array_equal(at.reshape(-1), np.arange(1, at.size + 1)):
            return value
        if np.array_equal(at.reshape(-1), np.arange(1, int(np.prod(full)) + 1)):
            return self.add("view", [k], at.shape)
        return self.add("pick", [k], at.shape, at=torch.from_numpy(at.reshape(-1).astype(np.int64)))

    def move(self, at):
        """A layer that only moves entries: it runs once on the numbers of the entries."""
        names = [n for n in dict.fromkeys(self.node.input) if n]
        if self.node.op_type == "Pad":
            fill = self.const.get(self.node.input[2], 1) if len(self.node.input) > 2 and self.node.input[2] else 0
            if np.any(np.asarray(at.get("value", 0.0)) != 0) or np.any(np.asarray(fill) != 0):
                self.refuse("only zeros are filled in")
        moved = [n for n in names if n in self.value]
        if self.node.op_type != "Concat" and any(n in self.value for n in self.node.input[1:]):
            self.refuse("only its first input may depend on the input of the network")
        parts = [[] for _ in self.node.output]
        for n in moved:                                             # a concatenation is a sum of padded parts
            full = self.value[n][1]
            numbers = np.arange(1, int(np.prod(full)) + 1, dtype=np.float64).reshape(full)
            arrays = {m: numbers if m == n else np.zeros(self.value[m][1]) if m in self.value
                      else self.const[m] if self.node.op_type != "Concat" else np.zeros(self.const[m].shape)
                      for m in names}
            for part, y in zip(parts, self.evaluate(arrays)):
                part.append((n, y))
        for name, part in zip(self.node.output, parts):
            total = None
            for n, y in part:
                one = self.pick(self.value[n], y)
                total = one if total is None else self.add("add", [total[0], one[0]], y.shape)
            if self.node.op_type == "Concat" and any(m not in self.value for m in names):
                fixed = self.evaluate({m: np.zeros(self.value[m][1]) if m in self.value
                                       else self.const[m].astype(np.float64) for m in names})[0]
                total = self.scale(total, 1.0, fixed)
            self.value[name] = total

    def scale(self, value, factor, shift, size=None):
        """factor * value + shift, with arrays that broadcast to the shape of the value."""
        k, full = value
        try:
            shape = np.broadcast_shapes(full, np.shape(factor), np.shape(shift))
        except ValueError:
            shape = ()
        if int(np.prod(shape)) != int(np.prod(full)) or not shape:
            self.refuse("the constant makes the value larger")
        W, b, size = (torch.from_numpy(np.broadcast_to(np.asarray(z, dtype=np.float64), shape).reshape(
            self.inner(shape)).copy()) for z in (factor, shift, np.abs(shift) if size is None else size))
        if not (torch.isfinite(W).all() and torch.isfinite(b).all()):
            self.refuse("a constant is not finite")
        return self.add("scale", [k], shape, W=W, b=b, size=size)

    def arithmetic(self, kind):
        a, b = self.node.input
        if a in self.value and b in self.value:
            if kind not in ("Add", "Sub"):
                self.refuse("a product of two values")
            x, y = self.value[a], self.value[b]
            if x[1] != y[1]:
                self.refuse("sums of values with different shapes are not covered")
            return self.add("add", [x[0], (y if kind == "Add" else self.scale(y, -1.0, 0.0))[0]], x[1])
        x, c = (self.value[a], self.real(b).numpy()) if a in self.value else (self.value[b], self.real(a).numpy())
        if kind == "Add":
            return self.scale(x, 1.0, c)
        if kind == "Sub":
            return self.scale(x, 1.0, -c) if a in self.value else self.scale(x, -1.0, c)
        if kind == "Div":
            if a not in self.value or np.any(c == 0):
                self.refuse("only divisions by constants are covered")
            c = 1.0 / c
        return self.scale(x, c, 0.0)

    def windows(self, at, shape):
        """Strides and padding of a layer with windows."""
        pads = list(at.get("pads", [0, 0, 0, 0]))
        if (len(shape) != 4 or shape[0] != 1 or at.get("group", 1) != 1 or any(d != 1 for d in at.get("dilations", [1]))
                or pads[:2] != pads[2:] or at.get("auto_pad", b"NOTSET") != b"NOTSET"):
            self.refuse("groups, dilations, uneven padding and other than two dimensions are not covered")
        return tuple(at.get("strides", [1, 1])), tuple(pads[:2])

    def read(self, node, at):
        kind, inputs = node.op_type, list(node.input)
        if node.domain not in ("", "ai.onnx"):
            self.refuse("operators of another domain are not covered")
        if kind == "Shape" and inputs[0] in self.value and not at:
            self.const[node.output[0]] = np.array(self.value[inputs[0]][1], dtype=np.int64)
            return
        if not any(n in self.value for n in inputs):
            if any(n and n not in self.const for n in inputs):
                self.refuse("an input is not known")
            outputs = self.evaluate(self.const)
            # Another evaluator may round a result differently, so only exact results are numbers of the file.
            if kind not in _COPIES and any(np.asarray(a).dtype.kind not in "iub"
                                           for a in (*outputs, *(self.const[n] for n in inputs if n))):
                self.refuse("arithmetic between constants is not covered")
            self.const.update(zip(node.output, outputs))
            return
        if kind in _MOVES:
            return self.move(at)
        if kind in ("Add", "Sub", "Mul", "Div"):
            return self.set(self.arithmetic(kind))
        if inputs[0] not in self.value:
            self.refuse("its first input is no value of the network")
        k, full = self.value[inputs[0]]
        if kind == "Relu":
            self.set(self.add("relu", [k], full))
        elif kind == "Neg":
            self.set(self.scale((k, full), -1.0, 0.0))
        elif kind in ("Conv", "ConvTranspose"):
            (stride, pad), W = self.windows(at, full), self.real(inputs[1])
            channels = W.shape[0 if kind == "Conv" else 1]
            b = self.real(inputs[2]) if len(inputs) > 2 and inputs[2] else torch.zeros(channels, dtype=torch.float64)
            if kind == "Conv":
                size = [(n + 2 * p - k) // s + 1 for n, p, k, s in zip(full[2:], pad, W.shape[2:], stride)]
            else:
                more = at.get("output_padding", [0, 0])
                size = [(n - 1) * s - 2 * p + k + m for n, p, k, s, m in zip(full[2:], pad, W.shape[2:], stride, more)]
                if "output_shape" in at or any(m >= s for m, s in zip(more, stride)):
                    self.refuse("a given output shape is not covered")
            self.set(self.add("conv" if kind == "Conv" else "deconv", [k], (1, channels, *size), W=W, b=b, size=b.abs(),
                              stride=stride, pad=pad, exact=True))
        elif kind == "MaxPool":
            (stride, pad), size = self.windows(at, full), tuple(at["kernel_shape"])
            if any(pad) or at.get("ceil_mode", 0) or at.get("storage_order", 0) or len(node.output) != 1:
                self.refuse("padding, rounding up and positions are not covered")
            out = ((n - m) // s + 1 for n, m, s in zip(full[2:], size, stride))
            self.set(self.add("maxpool", [k], (1, full[1], *out), kernel=size, stride=stride))
        elif kind == "Dropout":
            if len(node.output) != 1 or (len(inputs) > 2 and inputs[2] and np.any(self.const.get(inputs[2], True))):
                self.refuse("only covered without training")
            self.set((k, full))
        elif kind == "AveragePool":
            (stride, pad), size = self.windows(at, full), at["kernel_shape"]
            if any(pad) or at.get("ceil_mode", 0):
                self.refuse("padding and rounding up are not covered")
            W = torch.eye(full[1], dtype=torch.float64)[:, :, None, None].expand(-1, -1, *size) / float(np.prod(size))
            zero = torch.zeros(full[1], dtype=torch.float64)
            self.set(self.add("conv", [k], (1, full[1], *((n - m) // s + 1 for n, m, s in zip(full[2:], size, stride))),
                              W=W.contiguous(), b=zero, size=zero, stride=stride))
        elif kind == "BatchNormalization":
            self.normalize(k, full, at, *map(self.real, inputs[1:5]))
        elif kind in ("Gemm", "MatMul"):
            W = self.real(inputs[1])
            if len(self.shapes[k]) != 1 or W.dim() != 2 or at.get("transA", 0) or (kind == "Gemm" and len(full) != 2):
                self.refuse("the input is no vector")
            W = self.times(W, at.get("alpha", 1.0))
            W = W if at.get("transB", 0) else W.T
            b = torch.zeros(len(W), dtype=torch.float64)
            if len(inputs) > 2 and inputs[2]:
                b = b + self.times(self.real(inputs[2]).reshape(-1), at.get("beta", 1.0))
            self.set(self.add("linear", [k], (*full[:-1], len(W)), W=W, b=b, size=b.abs(),
                              exact=at.get("alpha", 1.0) == 1.0 and at.get("beta", 1.0) == 1.0))
        else:
            self.refuse("not covered")

    def times(self, W, factor):
        """factor * W, refused where a product is 0 or below the normal numbers and its factors are not 0."""
        product = W * factor
        if factor != 0 and bool(((product.abs() < _NORMAL) & (W != 0)).any()):
            self.refuse("numbers whose product is too small for 64 bits")
        return product

    def cancel(self):
        """Take out the ReLUs whose outputs only occur as v r(t) - v r(-t), which is v t.

        Such pairs come from tools that write a linear layer with ReLUs. The numbers of the file have to be exactly
        opposite, and all entries of the layer have to be in pairs. Then one entry t of each pair stays."""
        reads = [x for op in self.ops for x in op.inputs]
        for k, op in enumerate(self.ops):
            before = next((a for a in self.ops[:k] if a.out == op.inputs[0]), None)
            after = next((a for a in self.ops[k + 1:] if op.out in a.inputs), None)
            if (op.kind != "relu" or before is None or after is None or not (before.exact and after.exact)
                    or before.kind not in ("conv", "linear") or after.kind != before.kind
                    or reads.count(before.out) != 1 or reads.count(op.out) != 1):
                continue
            n = len(before.W)
            entries = torch.cat([before.W.reshape(n, -1), before.b.reshape(n, 1),
                                 after.W.transpose(0, 1).reshape(n, -1)], 1) + 0.0          # no -0
            alone, keep = {}, []
            for i, (one, other) in enumerate(zip(entries.numpy(), (0.0 - entries).numpy())):
                same = alone.get(other.tobytes())
                if same:
                    keep.append(same.pop())
                else:
                    alone.setdefault(one.tobytes(), []).append(i)
            if 2 * len(keep) != n:
                continue
            before.W, before.b, before.size = before.W[keep], before.b[keep], before.size[keep]
            after.W, op.kind = after.W[:, keep], "view"
            for value in (before.out, op.out):
                self.shapes[value] = (len(keep), *self.shapes[value][1:])

    def normalize(self, k, full, at, scale, shift, mean, var):
        """Multiply the normalization into the linear layer before it, if nothing else reads that layer.

        A layer that moves nothing gives its input a second name. Then the readers of both would have to be known,
        so the normalization stays a layer of its own."""
        if at.get("training_mode", 0) or len(full) < 2:
            self.refuse("only fixed normalizations of channels are covered")
        given = scale
        scale = scale / torch.sqrt(var + at.get("epsilon", _EPSILON))
        op = self.ops[-1] if self.ops else None
        if (min(_least(scale), _least(scale) * (_least(op.W) if op is not None and op.W is not None else 1.0)) < _NORMAL
                or bool(((scale == 0) & (given != 0)).any())):
            self.refuse("numbers whose product is too small for 64 bits")
        # A layer takes one normalization: the rounding that is counted is that of one product with exact numbers.
        if (op is None or op.out != k or op.kind not in ("conv", "deconv", "linear") or not op.exact
                or self.readers.count(self.node.input[0]) != 1 or [v[0] for v in self.value.values()].count(k) != 1):
            one = [1, -1] + [1] * (len(full) - 2)
            self.set(self.scale((k, full), *(z.reshape(one).numpy() for z in (
                scale, shift - mean * scale, mean.abs() * scale.abs() + shift.abs()))))
            return
        channels = [1, -1, 1, 1] if op.kind == "deconv" else [-1] + [1] * (op.W.dim() - 1)
        op.W = op.W * scale.reshape(channels)
        op.b, op.size = (op.b - mean) * scale + shift, (op.size + mean.abs()) * scale.abs() + shift.abs()
        op.exact = False
        self.set((k, full))


def _least(x) -> float:
    """The least magnitude that is not 0."""
    x = x.abs()
    return float(x[x > 0].min()) if bool((x > 0).any()) else float("inf")


def load_conv_onnx(path) -> ConvNet:
    """The network of an ONNX file, with each BatchNormalization multiplied into the layer before it if possible.

    Raises:
        NotImplementedError: A layer is not covered, or the file computes something else than the result.
    """
    import onnx
    graph = _Loader(onnx.load(str(path)))
    net = ConvNet(graph.ops, graph.shapes)
    _require_same_outputs(lambda x: net.forward(x)[len(net.shapes) - 1], net.shapes[0], path)
    return net


_HALF = torch.finfo(torch.float64).eps / 2
_NORMAL = torch.finfo(torch.float64).tiny            # below this number the rounding is not relative any more
_LEAST = 2.0 ** -1074          # the smallest number above 0. A product that is too small is wrong by up to this much


@dataclass
class Rows:
    """Linear functions X x + R r + c of the input and of the outputs of open ReLUs, true up to e on the box.
    ``size`` bounds the sum of the absolute values in each."""
    X: torch.Tensor                             # [S, N]
    R: torch.Tensor                             # [S, U]
    c: torch.Tensor                             # [S], like e and size
    e: torch.Tensor
    size: torch.Tensor

    def each(self, f) -> Rows:
        return Rows(*(f(z) for z in (self.X, self.R, self.c, self.e, self.size)))

    def both(self) -> Rows:
        """The functions, then their negatives."""
        return Rows(*(torch.cat([z, -z]) for z in (self.X, self.R, self.c)),
                    *(torch.cat([z, z]) for z in (self.e, self.size)))

    def plus(self, other, f) -> Rows:
        """These functions plus f [S] >= 0 times the ``other`` ones. The error covers 64-bit rounding."""
        X, R, c = (a + f.reshape(-1, *[1] * (a.dim() - 1)) * b
                   for a, b in ((self.X, other.X), (self.R, other.R), (self.c, other.c)))
        size = 1.01 * (self.size + f * other.size)
        return Rows(X, R, c, self.e + f * other.e + 16 * _HALF * size, size)

    @staticmethod
    def join(parts) -> Rows:
        """The rows of all ``parts``."""
        return Rows(*map(torch.cat, zip(*((p.X, p.R, p.c, p.e, p.size) for p in parts))))


@dataclass
class Small:
    """The network as far as the box leaves it open: the inputs of the open ReLUs as rows, and their bounds."""
    lb: torch.Tensor                            # [N]
    ub: torch.Tensor
    open: List[Rows]                            # for each layer, with a column for each open ReLU before it
    spans: List[Tuple[int, int]]                # the numbers of the open ReLUs of each layer
    lo: torch.Tensor                            # [1, U], or [S, U] for rows that have their own bounds each
    up: torch.Tensor
    split: Optional[torch.Tensor] = None        # [S, U]: 1 for h >= 0, -1 for h <= 0, 0 without a split

    def to(self, dtype) -> Small:
        lb, ub, lo, up = (z.to(dtype) for z in (self.lb, self.ub, self.lo, self.up))
        return Small(lb, ub, [rows.each(lambda z: z.to(dtype)) for rows in self.open], self.spans, lo, up)

    def parts(self, split, at) -> Small:
        """The same box for rows that have a part each, with the bounds ``at``. An empty part may get any bound."""
        lo, up = self.lo[at], self.up[at]
        lo, up = torch.where(split > 0, lo.clamp_min(0), lo), torch.where(split < 0, up.clamp_max(0), up)
        return Small(self.lb, self.ub, self.open, self.spans, lo, torch.maximum(lo, up), split.sign().to(lo.dtype))

    def around(self, rows: Rows):
        """What ``rows`` depend on: the same bounds, and the rows, without the columns that are zero for all of
        them. In the first layers of a network these are most columns."""
        use = [rows.R[:, i:j].ne(0).any(0) for i, j in self.spans]
        X = rows.X.ne(0).any(0)
        for k in reversed(range(len(use))):
            layer = self.open[k]
            for m in range(k):
                i, j = self.spans[m]
                use[m] |= layer.R[:, i:j][use[k]].ne(0).any(0)
            X |= layer.X[use[k]].ne(0).any(0)
        use, X = [u.nonzero().flatten() for u in use], X.nonzero().flatten()
        R = torch.cat([u + i for u, (i, _) in zip(use, self.spans)]) if use else X[:0]
        ends = np.cumsum([0] + [len(u) for u in use]).tolist()
        layers = [Rows(z.X[u][:, X], z.R[u][:, R[:n]], z.c[u], z.e[u], z.size[u])
                  for z, u, n in zip(self.open, use, ends)]
        small = Small(self.lb[X], self.ub[X], layers, list(zip(ends, ends[1:])), self.lo[:, R], self.up[:, R])
        return small, Rows(rows.X[:, X], rows.R[:, R], rows.c, rows.e, rows.size)

    def pick(self, at) -> Rows:
        """The inputs of the open ReLUs with the numbers ``at``, in ascending order and with all columns."""
        some = []
        for (i, j), layer in zip(self.spans, self.open):
            rows = layer.each(lambda z: z[at[(at >= i) & (at < j)] - i])
            some.append(replace(rows, R=F.pad(rows.R, (0, self.lo.shape[1] - rows.R.shape[1]))))
        return Rows.join(some)

    def low(self, rows: Rows, slopes=None, beta=None, sure=False, watch=None):
        """Lower bounds [S] of ``rows`` over the box. With ``sure`` they hold in spite of the rounding.

        ``slopes`` [S, U] in [0, 1] are those of the lines under the ReLUs, ``beta`` [S, U] >= 0 the multipliers of
        the splits. ``watch`` receives the coefficients of the ReLU outputs, for the choice of splits.
        """
        if sure and rows.X.dtype != torch.float64:
            raise ValueError("a sure bound needs 64-bit numbers")
        X, c, width = rows.X, rows.c, rows.R.shape[1]
        K = 8 * (len(self.lb) + width + 200) * _HALF
        m = torch.maximum(self.lo.abs(), self.up.abs())
        if sure:                                # each coefficient may also have lost numbers that were too small
            top = torch.maximum(self.lb.abs(), self.ub.abs())
            err = rows.e + K * rows.size + K / _HALF * _LEAST * (top.sum() + m[:, :width].sum(1))
        done = []                               # the layers so far, from the last on, and their coefficients
        for (i, j), layer in zip(reversed(self.spans), reversed(self.open)):
            if i >= width or i == j:
                continue
            r = rows.R[:, i:j]
            for later, g in done:
                r = r + g @ later.R[:, i:j]
            low, s, t = relu_lines(self.lo[:, i:j], self.up[:, i:j], None if slopes is None else slopes[:, i:j])
            pos, neg = r.clamp_min(0), r.clamp_max(0)
            g, c = pos * low + neg * s, c + (neg * t).sum(1)
            if beta is not None:                # split * h >= 0 in the part, so this only lowers the function
                g = g - beta[:, i:j] * self.split[:, i:j]
            if sure:
                err = err + K * ((r.abs() * m[:, i:j]).sum(1) + (neg.abs() * t).sum(1))
                err = err + g.abs() @ (layer.e + K * layer.size)
                if beta is not None:
                    err = err + K * (beta[:, i:j] * m[:, i:j]).sum(1)
            if watch is not None:
                watch.append(r)
            done.append((layer, g))
        for layer, g in done:
            X, c = X + g @ layer.X, c + g @ layer.c
        total = c + X.clamp_min(0) @ self.lb + X.clamp_max(0) @ self.ub
        if not sure:
            return total
        err = err + K * (X.abs() @ top + total.abs())
        return total - 1.01 * err - 1e-100                    # the last number covers underflow in the sums


class Bounds:
    """The 64-bit passes through the layers over one input box [1, *shape].

    ``lo``, ``up`` and ``size`` hold interval bounds per value, and what bounds the absolute values that it is
    computed from. ``on`` is 1 for the ReLUs with an input >= 0, and ``read`` holds the places of the open ones.
    ``unread`` is 1 for open ReLUs without a number. A function that needs one of them gets an infinite error.
    """

    def __init__(self, net: ConvNet, lb, ub, memory=2 ** 30):
        self.net = net
        self.lo, self.up, self.size = {0: lb}, {0: ub}, {0: torch.maximum(lb.abs(), ub.abs())}
        self.on, self.read, self.unread, self.span = {}, {}, {}, {}
        self.small = Small(lb.flatten(), ub.flatten(), [], [], lb.new_zeros(1, 0), lb.new_zeros(1, 0))
        entries = max(int(np.prod(s)) for s in net.shapes)
        heavy = [op for op in net.ops if op.kind in ("conv", "deconv", "linear")]
        fans = max((max(op.W[0].numel(), op.W[:, 0].numel()) for op in heavy), default=1)
        self.K = 8 * (entries + fans + len(net.ops) + 200) * _HALF
        self.lost = self.K / _HALF * _LEAST     # what a number loses in a pass to products that are too small
        windows = max([entries] + [op.W[0].numel() * int(np.prod(net.shapes[op.inputs[0] if op.kind == "deconv"
                                                                            else op.out][1:])) for op in heavy])
        self.chunk = max(1, memory // (16 * windows))

    def push(self, op):
        """Interval bounds of the value of ``op`` from those of its inputs."""
        x, K = op.inputs[0], self.K
        lo, up, size = self.lo[x], self.up[x], self.size[x]
        if op.b is not None:
            mid, rad, W = (lo + up) / 2, (up - lo) / 2 + _LEAST, op.W.abs()         # each half can lose half of _LEAST
            b, behind = (self.net.shift(op, z) for z in (op.b, op.size))
            size = 1.01 * (self.net.map(op, torch.maximum(lo.abs(), up.abs()), W) + behind)
            mid, rad = self.net.map(op, mid, op.W) + b, self.net.map(op, rad, W) + 2 * K * size + self.lost
            lo, up = mid - rad, mid + rad
        elif op.kind == "relu":
            lo, up, size = lo.clamp_min(0), up.clamp_min(0), up.clamp_min(0)
        elif op.kind == "add":
            y = op.inputs[1]
            size = 1.01 * (torch.maximum(lo.abs(), up.abs()) + torch.maximum(self.lo[y].abs(), self.up[y].abs()))
            lo, up = lo + self.lo[y] - K * size, up + self.up[y] + K * size
        else:
            lo, up, size = (self.net.map(op, z, None) for z in (lo, up, size))
        self.lo[op.out], self.up[op.out], self.size[op.out] = lo, up, size

    def rows(self, value, at) -> Rows:
        """The entries ``at`` of a value as functions of the input and the open ReLUs."""
        shape, pieces = self.net.shapes[value], []
        for z in at.split(self.chunk):
            L = torch.zeros(len(z), int(np.prod(shape)), dtype=torch.float64, device=at.device)
            L[torch.arange(len(z), device=at.device), z] = 1
            pieces.append(self.functions(value, L.reshape(-1, *shape)))
        return Rows.join(pieces)

    def no_rows(self) -> Rows:
        lo = self.small.lo
        return Rows(lo.new_zeros(0, len(self.small.lb)), lo.new_zeros(0, lo.shape[1]), *lo.new_zeros(3, 0))

    def functions(self, value, L) -> Rows:
        """L y for the value y as functions of the input and the open ReLUs. ``L`` [S, *shape]."""
        net, held = self.net, {value: L}
        R, c, err = L.new_zeros(len(L), self.small.lo.shape[1]), L.new_zeros(len(L)), L.new_zeros(len(L))

        def cost(g, size):
            """What an error of K size in y costs in g y."""
            return (g.abs() * (self.K * size + self.lost)).flatten(1).sum(1)

        def hold(y, g):
            nonlocal err
            most = torch.maximum(self.lo[y].abs(), self.up[y].abs())
            err = err + self.lost * most.sum()                      # the products behind g may have been too small
            if y in held:
                g = held[y] + g
                err = err + cost(g, most)
            held[y] = g

        for op in reversed(net.ops):
            g = held.pop(op.out, None)
            if g is None:
                continue
            check_time()
            x = op.inputs[0]
            if op.b is not None:
                c = c + (g * net.shift(op, op.b)).flatten(1).sum(1)
                err = err + cost(g, self.size[op.out])
                hold(x, net.back(op, g))
            elif op.kind == "relu":
                g = g.flatten(1)
                R[:, slice(*self.span[op.out])] = g[:, self.read[op.out]]
                err = torch.where(((g != 0) & self.unread[op.out]).any(1), float("inf"), err)
                hold(x, (g * self.on[op.out]).reshape(-1, *net.shapes[x]))
            elif op.kind == "add":
                hold(x, g), hold(op.inputs[1], g)
            else:
                err = err + cost(g, self.size[op.out])              # an entry that is picked twice
                hold(x, net.back(op, g))
        X, small = held[0].flatten(1), self.small
        size = X.abs() @ self.size[0].flatten() + R.abs() @ small.up[0].clamp_min(0) + c.abs()
        return Rows(X, R, c, 1.01 * err + 1e-100, 1.01 * size)

    def settle(self, op, rows, at):
        """Number the ReLUs ``at`` of the layer ``op``. ``rows`` are their inputs, and the sign of these is open."""
        x, old = op.inputs[0], self.small
        lo, up = self.lo[x].flatten(), self.up[x].flatten()
        self.on[op.out], self.read[op.out] = (lo >= 0).to(lo.dtype), at
        self.unread[op.out] = _open(lo, up)
        self.unread[op.out][at] = False
        U = old.lo.shape[1]
        self.span[op.out] = U, U + len(at)
        lo, up = (torch.cat([z, new[None, at]], 1) for z, new in ((old.lo, lo), (old.up, up)))
        self.small = Small(old.lb, old.ub, old.open + [rows], old.spans + [self.span[op.out]], lo, up)


def _near(at, shape, n):
    """The places ``at`` of a value in an order in which ``n`` neighbors share a small window of the image."""
    if len(shape) != 3 or len(at) <= n:
        return at
    C, H, W = shape
    side = max(1, round((n * H * W / len(at)) ** 0.5))
    y, x = at // W % H // side, at % W // side
    return at[(y * W + x).argsort(stable=True)]


def _open(lo, up):
    """Where the sign is not known. A NaN stays open."""
    return ~(lo >= 0) & ~(up <= 0)


class Search(Parts):
    """Proofs for the outputs y of a network over a box. ``net`` comes from ``load_conv_onnx``."""

    spare = 1000                                # how many bounds may stay that no open part has

    def __init__(self, net, device="cpu", log=None):
        if any(op.kind == "maxpool" for op in net.ops):
            raise NotImplementedError("a maximum is only covered by forward_bounds")
        self.net, self.log = net.to(device, torch.float64), log or (lambda *_: None)

    def prove(self, lb, ub, G, g, cases=None, seconds=float("inf"), fit=20, rounds=1, again=(256, 10, 8), wave=32,
              **how) -> bool:
        """True only when 64-bit bounds with their rounding terms prove G y > g for the rows of G. False means nothing.

        Every row has to hold. With ``cases``, a number for each row, one row of each case has to hold: the rows of
        a case with G y <= g are then an unsafe set that the outputs do not reach. ``seconds`` limits the search,
        ``fit`` is the number of ascent steps for the bounds of the layers, ``rounds`` the most calls of ``assume``
        before the splits, ``again`` holds its numbers after each split, or None, and ``wave`` and ``how`` go to
        ``split_search``.
        """
        require_gradual_underflow()
        end, net, self.parts, self.again = time.monotonic() + seconds, self.net, 0, again
        real = dict(dtype=torch.float64, device=net.device)
        G, g = (torch.tensor(np.asarray(a, dtype=np.float64), **real) for a in (G, g))
        G, g = G.reshape(-1, *net.shapes[-1]), g.reshape(-1)
        cases = np.arange(len(g)) if cases is None else np.asarray(cases)
        members = [np.flatnonzero(cases == k) for k in np.unique(cases)]
        if len(G) != len(g) or len(cases) != len(g) or not len(g):
            raise ValueError("the rows, their thresholds and their cases do not match")
        self.member = torch.zeros(len(members), len(g), **real)     # which rows count together
        for k, rows in enumerate(members):
            self.member[k, torch.as_tensor(rows, device=net.device)] = 1
        with torch.no_grad():
            self.bounds = self.layers(lb, ub, fit, G)
            goal = Rows.join([self.bounds.functions(len(net.shapes) - 1, z) for z in G.split(self.bounds.chunk)])
            self.goal = Rows(goal.X, goal.R, goal.c - g, goal.e, goal.size + g.abs())
        self.case = torch.arange(len(members), device=net.device)   # the bounds with number k are for case[k]
        self.root = self.bounds.small
        self.root = replace(self.root, lo=self.root.lo.repeat(len(members), 1), up=self.root.up.repeat(len(members), 1))
        self.quick, self.goal32 = self.root.to(torch.float32), self.goal.each(lambda z: z.float())
        self.log("open ReLUs", [j - i for i, j in self.root.spans])
        rows, first = self.case, _slopes(self.quick)
        zero, none = torch.zeros_like(first), torch.zeros_like(first, dtype=torch.int8)
        with torch.no_grad():
            if len(members) < len(g):                               # the shares of the rows: first the best one alone
                first = torch.cat([first, self._best_row().float()], 1)
            self.log("plain slopes", "worst", float(self.value(rows, none, first, zero).min()))
        a, b, v = improve(lambda *z: self.value(rows, *z), none, first, zero, 40)
        done = self.proved(rows, none, a, b, v)
        self.keep(rows[done], none[done])
        self.log("open rows", int((~done).sum()), "worst", float(v.min()))
        part = [z[~done] for z in (rows, none, a, b, v)]
        most = time.monotonic() + 0.3 * (end - time.monotonic())
        for _ in range(rounds):
            before = part[-1]
            if not len(before) or time.monotonic() > most:
                break
            part = self.assume(part, most)
            self.log("unsafe outputs only", len(part[-1]), "worst", float(part[-1].min()) if len(part[-1]) else None)
            if len(part[-1]) == len(before) and bool((part[-1] < 0.95 * before).all()):
                break                                               # little is gained
        return split_search(self, part[0], part[2], part[3], end, wave, log=self.log, **how)

    def assume(self, part, end, most=None, steps=10, last=40):
        """Better bounds for the open ReLUs of each part. They hold for the unsafe outputs of the part, where the goal
        is <= 0: there h >= h + f * goal for all f >= 0, and the right side has the larger bounds. When these prove
        a part, it has no unsafe outputs. Returns the open parts with their new bounds. Each part gets ``steps``
        ascent steps for its ``most`` important ReLUs and ``last`` steps for its goal.
        """
        rows, s, a, b, v = part
        if not s.shape[1]:                                          # no open ReLUs, no bounds to improve
            return part
        with torch.no_grad():
            gain = self.gains(rows, s, a, b)[1]
        U, N = gain.shape[1], len(self.root.lb)
        goal = self._goal(self.goal, rows, a.double().clamp(0, 1))
        goal32 = goal.each(lambda z: z.float())
        root = self.root.parts(s, rows)
        if most is not None and most < U:
            gain = torch.where(gain >= gain.topk(most, 1).values[:, -1:], gain, 0.0)
        k, h = (gain > 0).nonzero(as_tuple=True)
        order = gain[k, h].argsort(descending=True)                 # the most important ReLUs first
        for z in order.split(max(1, min(self.fast_rows, 2 ** 24 // (N + U)))):
            if time.monotonic() > end:
                break
            z = z[h[z].argsort()]
            i, j = k[z].repeat(2), h[z]
            both, unsafe = self.root.pick(j).both(), goal.each(lambda y: y[i])
            here = replace(root, lo=root.lo[i], up=root.up[i], split=root.split[i])
            quick = replace(self.quick, lo=here.lo.float(), up=here.up.float(), split=here.split.float())
            both32, unsafe32 = both.each(lambda y: y.float()), goal32.each(lambda y: y[i])
            f = (here.up - here.lo).gather(1, j.repeat(2)[:, None])[:, 0].clamp_min(0)
            f = f / (-v[i].double()).clamp_min(1e-3)                # a scale for the ascent
            on = torch.cat([torch.ones_like(s[i, :1]), s[i]], 1)

            def low(_, p, q):
                return quick.low(both32.plus(unsafe32, q[:, 0] * f.float()), p, q[:, 1:])
            first = 0.3 * torch.cat([torch.ones_like(f[:, None]), f[:, None] * b[i]], 1).float()
            p, q, _ = improve(low, on, a[i, :U], first, steps, stop=0.0)            # from the numbers of the goal
            p, q = p.double().clamp(0, 1), q.double().clamp_min(0)
            with torch.no_grad():
                new = []
                for w in torch.arange(len(i), device=i.device).split(self.sure_rows):
                    part, more = replace(here, lo=here.lo[w], up=here.up[w], split=here.split[w]), q[w, 0] * f[w]
                    sums = both.each(lambda y: y[w]).plus(unsafe.each(lambda y: y[w]), more)
                    new.append(part.low(sums, p[w], q[w, 1:], sure=True))
                new = torch.cat(new).chunk(2)
                root.lo[k[z], j] = torch.fmax(root.lo[k[z], j], new[0])                     # a NaN changes nothing
                root.up[k[z], j] = torch.fmin(root.up[k[z], j], -new[1])
        at = torch.arange(len(rows), device=rows.device) + len(self.case)
        self.case = torch.cat([self.case, self.case[rows]])
        self.root = replace(self.root, lo=torch.cat([self.root.lo, root.lo]), up=torch.cat([self.root.up, root.up]))
        self.quick = replace(self.quick, lo=self.root.lo.float(), up=self.root.up.float())
        known = 2 * ((root.lo >= 0).to(s.dtype) - (root.up <= 0).to(s.dtype))
        s = torch.where(s == 0, known, s)                           # 2 and -2: signs that follow for the unsafe outputs
        a, b, v = improve(lambda *z: self.value(at, *z), s, a, b, last)
        done = self.proved(at, s, a, b, v) | (root.lo > root.up).any(1)             # no input has h >= lo > up >= h
        self.keep(at[done], s[done])
        return [z[~done] for z in (at, s, a, b, v)]

    def between(self, turn, parts):
        """Drop the bounds that no open part has."""
        rows = parts[0]
        if len(self.case) > 2 * len(rows) + self.spare:
            used, new = rows.unique(return_inverse=True)
            rows.copy_(new)
            self.case = self.case[used]
            for small in (self.root, self.quick):
                small.lo, small.up = small.lo[used], small.up[used]

    def sharpen(self, parts, end):
        return self.assume(parts, end, *self.again) if self.again else parts

    def keep(self, rows, s):
        super().keep(self.case[rows], torch.where(s.abs() == 1, s, 0))

    def _best_row(self):
        """[cases, rows] 1 for the row of each case with the largest margin."""
        case, low = self.member.argmax(0), []
        for z in torch.arange(len(case), device=case.device).split(self.sure_rows):
            low.append(replace(self.quick, lo=self.quick.lo[case[z]], up=self.quick.up[case[z]]).low(
                self.goal32.each(lambda y: y[z])))
        low = torch.where(self.member > 0, torch.cat(low), -float("inf"))
        return F.one_hot(low.argmax(1), len(case))

    def _goal(self, goal, rows, a) -> Rows:
        """The function that shows that one row of its case holds, for each part: a mean of the rows, with weights
        from the last columns of ``a``. Where it is positive, one of the rows is."""
        if len(self.member) == len(goal.c):
            return goal.each(lambda z: z[self.member.argmax(1)[self.case[rows]]])
        w = a[:, -len(goal.c):] * self.member[self.case[rows]].to(a.dtype)
        w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
        X, R, c, e, size = w @ goal.X, w @ goal.R, w @ goal.c, w @ goal.e, w @ goal.size
        return Rows(X, R, c, e + 8 * (len(goal.c) + 200) * _HALF * size, 1.01 * size)

    def value(self, rows, s, a, b, watch=None):
        return self.quick.parts(s, rows).low(self._goal(self.goal32, rows, a), a, b, watch=watch)

    def sure(self, rows, s, a, b):
        a, b = a.detach().double().clamp(0, 1), b.detach().double().clamp_min(0)
        return self.root.parts(s, rows).low(self._goal(self.goal, rows, a), a, b, sure=True)

    def gains(self, rows, s, a, b):
        watch, part = [], self.quick.parts(s, rows)
        now, lo, up = self.value(rows, s, a, b, watch), part.lo, part.up
        r = torch.cat(watch[::-1], 1) if watch else lo
        r = r.abs() + 1e-9                      # the ReLUs that the goal does not read come last
        return now, torch.where((lo < 0) & (up > 0), -r * lo * up / (up - lo).clamp_min(1e-20), 0.0)

    def layers(self, lb, ub, fit, G=None) -> Bounds:
        """The bounds of all layers: intervals first, then better ones for the ReLUs that they leave open. With ``G``
        only the ReLUs that G y depends on get better bounds and a number."""
        net = self.net
        lb, ub = (torch.tensor(np.asarray(a, dtype=np.float64), device=net.device).reshape(1, *net.shapes[0])
                  for a in (lb, ub))
        bounds, needed = Bounds(net, lb, ub), None if G is None else net.reach(G)
        for op in net.ops:
            if op.kind == "relu" and (needed is None or op.out in needed):
                self._tighten(bounds, op, fit, needed and needed[op.out])
            elif op.kind == "relu":
                bounds.settle(op, bounds.no_rows(), torch.zeros(0, dtype=torch.long, device=net.device))
            bounds.push(op)
        return bounds

    def _tighten(self, bounds, op, fit, needed=None):
        """Better bounds for the inputs of the ReLU layer ``op`` whose sign the intervals leave open."""
        x = op.inputs[0]
        lo, up = (z[x].reshape(-1) for z in (bounds.lo, bounds.up))
        at = _open(lo, up) if needed is None else _open(lo, up) & needed.reshape(-1)
        at, n = at.nonzero().flatten(), self.sure_rows // 2
        kept = [self._piece(bounds, x, z, lo, up, fit) for z in _near(at, bounds.net.shapes[x], n).split(n)]
        rows, places = zip((bounds.no_rows(), at[:0]), *kept)
        bounds.settle(op, Rows.join(rows), torch.cat(places))

    @staticmethod
    def _piece(bounds, x, z, lo, up, fit):
        """Better bounds in ``lo`` and ``up`` for the entries ``z`` of the value ``x``. Returns those that stay open,
        with their rows. The copies made here are the largest of the proof, and they end with this function."""
        rows = bounds.rows(x, z)
        near, both = bounds.small.around(rows.both())
        quick, both32 = near.to(torch.float32), both.each(lambda y: y.float())
        a = _slopes(quick).repeat(2 * len(z), 1)
        with torch.enable_grad():
            a, _, _ = improve(lambda s, a, b: quick.low(both32, a), a, a, torch.zeros_like(a), fit, stop=0.0)
        low, high = near.low(both, a.double().clamp(0, 1), sure=True).chunk(2)
        lo[z], up[z] = torch.fmax(lo[z], low), torch.fmin(up[z], -high)                     # a NaN changes nothing
        left = _open(lo[z], up[z])
        return rows.each(lambda y: y[left]), z[left]


def property_rows(prop, most=1000):
    """The unsafe set of a property as (G, g, cases) for ``Search.prove``.

    The set is an AND of groups, and a group is an OR of half-spaces with one or more rows. A case takes one
    half-space of each group, and the set is empty when no case is reached. With more than ``most`` cases the
    larger groups are left out, which makes the set larger.
    """
    from n2v.specs import unsafe_groups
    choices = [()]
    for group in sorted(unsafe_groups(prop), key=len):
        if len(choices) > 1 and len(choices) * len(group) > most:
            break
        choices = [(*c, h) for c in choices for h in group]
    G = [np.vstack([np.atleast_2d(h.G) for h in c]) for c in choices]
    g = [np.concatenate([np.asarray(h.g).reshape(-1) for h in c]) for c in choices]
    return np.vstack(G), np.concatenate(g), np.repeat(np.arange(len(G)), [len(x) for x in G])


def _slopes(small):
    """First slopes of the lower lines: the smaller area."""
    return (small.up > -small.lo).to(small.lo.dtype)
