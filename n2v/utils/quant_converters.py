"""onnx2torch converters for QuantizeLinear / DequantizeLinear (QDQ models).

onnx2torch ships no converter for ``QuantizeLinear`` / ``DequantizeLinear``, so
fully QDQ-quantized graphs (e.g. VNN-COMP's ``smart_turn_multimodal_2026``)
fail to even load. These converters add the exact ONNX inference semantics so
the model converts and its forward matches onnxruntime, which is the
prerequisite for any downstream analysis (issue #47, "to load").

Scope: this only makes such models LOAD and FORWARD correctly. SOUND set-based
reachability through quantization (a rounding/relaxation step) is a separate,
much harder problem and is not addressed here — reach will raise on these ops
until that lands.

Registration is done against onnx2torch's converter registry from the n2v side
(``third_party/onnx2torch`` is vendored and must not be edited). Import this
module before calling ``onnx2torch.convert``.

Semantics (ONNX opset 13):
  DequantizeLinear:  y = (x - zero_point) * scale
  QuantizeLinear:    y = clamp(round(x / scale) + zero_point, qmin, qmax)
``round`` is round-half-to-even, matching ``torch.round`` and the ONNX spec.
Per-axis (per-channel) scale/zero_point are reshaped to broadcast along ``axis``.
"""

import numpy as np
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from n2v.errors import UnsupportedError
from onnx2torch.node_converters.registry import (
    add_converter,
    _CONVERTER_REGISTRY,
    OperationDescription,
)
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import (
    OnnxMapping,
    OnnxToTorchModule,
    OperationConverterResult,
)

# The saturation range of QuantizeLinear by the ONNX type of its output:
# the types the operator defines up to opset 21.
_RANGES = {
    TensorProto.INT8: (-128, 127),
    TensorProto.UINT8: (0, 255),
    TensorProto.INT16: (-32768, 32767),
    TensorProto.UINT16: (0, 65535),
    TensorProto.INT4: (-8, 7),
    TensorProto.UINT4: (0, 15),
}


def _quantized_type(what: str, zero_point_type, output_dtype: int) -> int:
    """The ONNX type a QuantizeLinear writes: the type of its zero point,
    else its output_dtype attribute, else uint8.

    Raises:
        UnsupportedError: The two disagree, or the type has no range here.
    """
    if zero_point_type is not None and output_dtype and zero_point_type != output_dtype:
        raise UnsupportedError(
            f"{what}: the zero point has type {TensorProto.DataType.Name(zero_point_type)} "
            f"and output_dtype is {TensorProto.DataType.Name(output_dtype)}")
    qtype = zero_point_type if zero_point_type is not None else (output_dtype or TensorProto.UINT8)
    if qtype not in _RANGES:
        raise UnsupportedError(
            f"{what}: no QuantizeLinear to the type {TensorProto.DataType.Name(qtype)}")
    return qtype


def _reshape_qparam(param: torch.Tensor, axis: int, ndim: int) -> torch.Tensor:
    """Reshape a per-axis scale/zero_point to broadcast along ``axis``.

    Per-tensor params (scalar or single element) broadcast as-is.
    """
    if param.ndim == 0 or param.numel() == 1:
        return param.reshape(())
    shape = [1] * ndim
    shape[axis % ndim] = -1
    return param.reshape(shape)


class OnnxDequantizeLinear(nn.Module, OnnxToTorchModule):
    """DequantizeLinear: ``(x - zero_point) * scale`` (float32 output)."""

    def __init__(self, axis: int):
        super().__init__()
        self.axis = axis
        self.register_buffer('scale', torch.empty(0))
        self.register_buffer('zero_point', torch.empty(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        s = _reshape_qparam(self.scale, self.axis, x.ndim)
        z = _reshape_qparam(self.zero_point, self.axis, x.ndim)
        return (x.to(s.dtype) - z.to(s.dtype)) * s


class OnnxQuantizeLinear(nn.Module, OnnxToTorchModule):
    """QuantizeLinear: ``clamp(round(x / scale) + zero_point, qmin, qmax)``.

    Output is the integer-valued result kept as float32 (exactly represents the
    int8/uint8 range), so the following DequantizeLinear reproduces onnxruntime
    numerics without integer-dtype plumbing through the rest of the graph.
    """

    def __init__(self, axis: int, qmin: float, qmax: float):
        super().__init__()
        self.axis = axis
        self.qmin = qmin
        self.qmax = qmax
        self.register_buffer('scale', torch.empty(0))
        self.register_buffer('zero_point', torch.empty(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        s = _reshape_qparam(self.scale, self.axis, x.ndim)
        z = _reshape_qparam(self.zero_point, self.axis, x.ndim)
        q = torch.round(x / s) + z.to(s.dtype)
        return torch.clamp(q, self.qmin, self.qmax)


def _require_no_block_quant(node: OnnxNode) -> None:
    # Opset-21 blocked quantization (block_size attr) is a different, unhandled
    # layout — fail loudly rather than compute a wrong function.
    if node.attributes.get('block_size', 0):
        raise NotImplementedError(
            'Blocked QuantizeLinear/DequantizeLinear (block_size) '
            'is not supported')


def _baked_qparams(node: OnnxNode, graph: OnnxGraph):
    """Read scale and zero_point initializers; default zero_point to zeros.

    Returns the name of the data input, the scale, the zero point and the
    ONNX type of the zero point (None when the node has none). A 4-bit zero
    point is held as int8, which holds its values.
    """
    ins = node.input_values
    if len(ins) < 2 or ins[1] not in graph.initializers:
        raise NotImplementedError(
            f'{node.operation_type} with a non-constant scale is not supported')
    scale = graph.initializers[ins[1]].to_torch()
    if len(ins) > 2 and ins[2]:
        if ins[2] not in graph.initializers:
            raise NotImplementedError(
                f'{node.operation_type} with a non-constant zero_point is '
                f'not supported')
        proto = graph.initializers[ins[2]].proto
        zero_type = proto.data_type
        array = numpy_helper.to_array(proto)
        if zero_type in (TensorProto.INT4, TensorProto.UINT4):
            array = array.astype(np.int8)
        zero_point = torch.from_numpy(array.copy())
    else:
        zero_type = None
        zero_point = torch.zeros_like(scale)
    return ins[0], scale, zero_point, zero_type


def _convert_dequantize_linear(
        node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
    _require_no_block_quant(node)
    axis = node.attributes.get('axis', 1)
    data_input, scale, zero_point, _ = _baked_qparams(node, graph)
    module = OnnxDequantizeLinear(axis=axis)
    module.scale = scale
    module.zero_point = zero_point
    return OperationConverterResult(
        torch_module=module,
        onnx_mapping=OnnxMapping(
            inputs=(data_input,), outputs=node.output_values),
    )


def _convert_quantize_linear(
        node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
    _require_no_block_quant(node)
    axis = node.attributes.get('axis', 1)
    data_input, scale, zero_point, zero_type = _baked_qparams(node, graph)
    qmin, qmax = _RANGES[_quantized_type(
        'QuantizeLinear', zero_type, node.attributes.get('output_dtype', 0))]
    module = OnnxQuantizeLinear(axis=axis, qmin=float(qmin), qmax=float(qmax))
    module.scale = scale
    module.zero_point = zero_point
    return OperationConverterResult(
        torch_module=module,
        onnx_mapping=OnnxMapping(
            inputs=(data_input,), outputs=node.output_values),
    )


# DequantizeLinear since-versions: 10, 13, 19, 21. QuantizeLinear: same.
# Register all so opset resolution finds a match regardless of model opset.
_REGISTRATIONS = (
    ('DequantizeLinear', _convert_dequantize_linear),
    ('QuantizeLinear', _convert_quantize_linear),
)
_VERSIONS = (10, 13, 19, 21)


def _np_reshape_qparam(param: np.ndarray, axis: int, ndim: int) -> np.ndarray:
    if param.ndim == 0 or param.size == 1:
        return param.reshape(())
    shape = [1] * ndim
    shape[axis % ndim] = -1
    return param.reshape(shape)


def _np_dequantize(x, scale, zero_point, axis):
    s = _np_reshape_qparam(scale, axis, x.ndim)
    z = _np_reshape_qparam(zero_point, axis, x.ndim)
    if np.issubdtype(scale.dtype, np.floating) and x.dtype.kind in 'iu':
        # Integer data: the difference is taken in integers, as the operator
        # defines it (an int32 value does not fit float32).
        return (x.astype(np.int64) - z.astype(np.int64)).astype(scale.dtype) * s
    return (x.astype(np.float32) - z.astype(np.float32)) * s


def _np_quantize(x, scale, zero_point, axis, qtype):
    s = _np_reshape_qparam(scale, axis, x.ndim)
    z = _np_reshape_qparam(zero_point, axis, x.ndim)
    qmin, qmax = _RANGES[qtype]
    # round-half-to-even, matching ONNX / torch.round / np.round.
    q = np.round(x / s) + z.astype(np.float32)
    # The graph-fold path returns the true ONNX integer dtype (unlike the
    # runtime module, which keeps float32 to avoid int plumbing through fx):
    # a folded QuantizeLinear becomes an ONNX initializer, and its consumer is
    # always a DequantizeLinear, which dequantizes the integer correctly.
    return np.clip(q, qmin, qmax).astype(zero_point.dtype)


def fold_constant_qdq(onnx_model):
    """Constant-fold Quantize/DequantizeLinear nodes with all-constant inputs.

    In QDQ models the int weights/biases flow ``int_init -> DequantizeLinear ->
    Conv/Gemm/MatMul``. onnx2torch's weight-consuming converters expect a real
    initializer, not a computed value, so those weight-side Q/DQ must be folded
    away into float initializers before conversion. Activation-side Q/DQ (whose
    data input is a dynamic tensor) are left in place for the runtime
    converters. A no-op when the graph has no Q/DQ nodes.
    """
    graph = onnx_model.graph
    if not any(n.op_type in ('QuantizeLinear', 'DequantizeLinear')
               for n in graph.node):
        return onnx_model

    consts = {init.name: numpy_helper.to_array(init)
              for init in graph.initializer}
    types = {init.name: init.data_type for init in graph.initializer}

    changed = True
    while changed:
        changed = False
        for node in list(graph.node):
            if node.op_type not in ('QuantizeLinear', 'DequantizeLinear'):
                continue
            ins = list(node.input)
            # All inputs (data, scale, zero_point) must be constants to fold.
            if not ins or any(name not in consts for name in ins if name):
                continue
            axis, output_dtype = 1, 0
            for attr in node.attribute:
                if attr.name == 'block_size' and attr.i:
                    raise NotImplementedError(
                        'Blocked Q/DQ (block_size) is not supported')
                if attr.name == 'axis':
                    axis = attr.i
                if attr.name == 'output_dtype':
                    output_dtype = attr.i
            x = consts[ins[0]]
            scale = consts[ins[1]]
            has_zero_point = len(ins) > 2 and bool(ins[2])
            if node.op_type == 'DequantizeLinear':
                zero_point = consts[ins[2]] if has_zero_point else np.zeros_like(scale)
                out = _np_dequantize(x, scale, zero_point, axis)
            else:
                qtype = _quantized_type(
                    f'QuantizeLinear {node.name or node.output[0]!r}',
                    types[ins[2]] if has_zero_point else None, output_dtype)
                zero_point = (consts[ins[2]] if has_zero_point else np.zeros(
                    scale.shape, dtype=helper.tensor_dtype_to_np_dtype(qtype)))
                out = _np_quantize(x, scale, zero_point, axis, qtype)

            out_name = node.output[0]
            consts[out_name] = out
            types[out_name] = helper.np_dtype_to_tensor_dtype(out.dtype)
            graph.initializer.append(
                numpy_helper.from_array(out, name=out_name))
            graph.node.remove(node)
            changed = True

    return onnx_model


def _register() -> None:
    for op_type, converter in _REGISTRATIONS:
        for version in _VERSIONS:
            desc = OperationDescription(
                domain='', operation_type=op_type, version=version)
            if desc in _CONVERTER_REGISTRY:
                continue  # already registered (idempotent re-import)
            add_converter(operation_type=op_type, version=version)(converter)


_register()
