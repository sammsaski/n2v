"""Modules of n2v's own for ONNX operators that the onnx2torch module does not compute.

onnx2torch is vendored and is not edited. Where its module for an operator
cannot run, or computes another function than the operator, the module class
is defined here, and its converter takes the place of the vendored one in
onnx2torch's registry. Import this module before calling `onnx2torch.convert`.

Each class keeps the name of the vendored class, so code that tells a layer
by the name of its class reads both alike.
"""

import math
from typing import List, Optional

import torch
from torch import nn

from onnx2torch.node_converters.reduce import OnnxReduceStaticAxes
from onnx2torch.node_converters.registry import _CONVERTER_REGISTRY, OperationDescription
from onnx2torch.node_converters.reshape import OnnxReshape
from onnx2torch.node_converters.split import OnnxSplit13
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import (
    OnnxMapping,
    OnnxToTorchModule,
    OperationConverterResult,
    get_const_value,
    onnx_mapping_from_node,
)


def slice_positions(start: int, end: int, step: int, length: int) -> range:
    """The positions that an ONNX Slice of opset 10 or later keeps along an
    axis of `length` entries.

    A start or an end below zero counts from the end of the axis. For a step
    above zero both are then clamped to [0, length], for a step below zero
    the start to [0, length - 1] and the end to [-1, length - 1].

    Raises:
        ValueError: The step is 0.
    """
    if step == 0:
        raise ValueError("Slice: a step of 0")
    start = start + length if start < 0 else start
    end = end + length if end < 0 else end
    if step > 0:
        return range(min(max(start, 0), length), min(max(end, 0), length), step)
    return range(min(max(start, 0), length - 1), min(max(end, -1), length - 1), step)


class OnnxFlatten(nn.Module, OnnxToTorchModule):
    """ONNX Flatten: the axes before `axis` become the first axis of the
    result and the other axes the second, so an axis of 0 gives (1, n). The
    vendored forward cannot run with an axis of 0."""

    def __init__(self, axis: int = 1):
        super().__init__()
        self.axis = axis

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        axis = self.axis + x.ndim if self.axis < 0 else self.axis
        return x.reshape(math.prod(x.shape[:axis]), -1)


class OnnxSlice(nn.Module, OnnxToTorchModule):
    """ONNX Slice of opset 10 and later, by `slice_positions`. The vendored
    forward turns a negative step into a flip and does not clamp the start,
    so a start before the first entry of the axis selects nothing."""

    def forward(self, input_tensor: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor,  # noqa: D102
                axes: Optional[torch.Tensor] = None,
                steps: Optional[torch.Tensor] = None) -> torch.Tensor:
        count = len(starts)
        axes = range(count) if axes is None else axes
        steps = [1] * count if steps is None else steps
        output = input_tensor
        for start, end, axis, step in zip(starts, ends, axes, steps):
            axis = int(axis)
            kept = slice_positions(int(start), int(end), int(step), output.shape[axis])
            output = output.index_select(
                axis, torch.tensor(list(kept), dtype=torch.long, device=output.device))
        return output


class OnnxSplit18(nn.Module, OnnxToTorchModule):
    """ONNX Split of opset 18 with the attribute num_outputs: `num_splits`
    chunks of ceil(length / num_splits) entries, of which the last can be
    smaller. A Split that gets its sizes as an input is an `OnnxSplit13`."""

    def __init__(self, num_splits: int, axis: int = 0):
        super().__init__()
        self.num_splits = num_splits
        self.axis = axis

    def chunk_sizes(self, length: int) -> List[int]:
        """The number of entries of each chunk of an axis of `length` entries.

        Raises:
            ValueError: The axis is used up before the last chunk.
        """
        chunk = math.ceil(length / self.num_splits)
        last = length - chunk * (self.num_splits - 1)
        if last < 1:
            raise ValueError(f"Split: an axis of length {length} cannot be split into {self.num_splits} "
                             f"chunks of {chunk} entries")
        return [chunk] * (self.num_splits - 1) + [last]

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return torch.split(input_tensor, self.chunk_sizes(input_tensor.shape[self.axis]), dim=self.axis)


def _convert_flatten(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:  # noqa: ARG001
    axis = node.attributes.get('axis', 1)
    module = nn.Flatten(start_dim=1) if axis == 1 else OnnxFlatten(axis=axis)
    return OperationConverterResult(torch_module=module, onnx_mapping=onnx_mapping_from_node(node=node))


def _convert_slice(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:  # noqa: ARG001
    return OperationConverterResult(torch_module=OnnxSlice(), onnx_mapping=onnx_mapping_from_node(node))


def _constant_integers(name: str, graph: OnnxGraph) -> Optional[list]:
    """The entries of a constant integer tensor, or None where the value is
    computed by the graph."""
    try:
        return [int(v) for v in torch.as_tensor(get_const_value(name, graph)).reshape(-1)]
    except KeyError:
        return None


def _convert_reshape(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
    """Reshape, with allowzero=1 read where it changes nothing: the attribute
    gives a 0 in the target shape another meaning, and a constant shape
    without a 0 has the same meaning with and without it."""
    if node.attributes.get('allowzero', 0) == 1:
        shape = _constant_integers(node.input_values[1], graph)
        if shape is None or 0 in shape:
            raise NotImplementedError(
                'Reshape with "allowzero=1" is only read with a constant shape without a 0; '
                f'the shape here is {"computed" if shape is None else shape}')
    return OperationConverterResult(torch_module=OnnxReshape(), onnx_mapping=onnx_mapping_from_node(node))


def _convert_split_18(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:  # noqa: ARG001
    axis, count = node.attributes.get('axis', 0), node.attributes.get('num_outputs')
    if count is None:
        module = OnnxSplit13(axis=axis, num_splits=len(node.output_values))
    else:
        module = OnnxSplit18(axis=axis, num_splits=count)
    return OperationConverterResult(torch_module=module, onnx_mapping=onnx_mapping_from_node(node))


def _convert_reduce_18(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
    """The reductions of opset 18, whose axes are an input and not an
    attribute. Constant axes give the module of the older versions."""
    word = node.operation_type
    axes = None
    if len(node.input_values) > 1 and node.input_values[1]:
        axes = _constant_integers(node.input_values[1], graph)
        if axes is None:
            raise NotImplementedError(f'{word} with axes that the graph computes is not implemented')
    if not axes and node.attributes.get('noop_with_empty_axes', 0) == 1:
        if word not in ('ReduceMax', 'ReduceMean', 'ReduceMin', 'ReduceProd'):
            raise NotImplementedError(f'{word} with "noop_with_empty_axes=1" and no axes is not implemented')
        module = nn.Identity()
    else:
        module = OnnxReduceStaticAxes(
            operation_type=word, axes=axes or None, keepdims=node.attributes.get('keepdims', 1))
    return OperationConverterResult(
        torch_module=module,
        onnx_mapping=OnnxMapping(inputs=(node.input_values[0],), outputs=node.output_values))


# The versions of Flatten, Slice and Reshape are the ones the vendored
# converters are registered for; the reductions and the Split of opset 18 have
# none there.
_REPLACEMENTS = (
    ('Flatten', (1, 9, 11, 13), _convert_flatten),
    ('Slice', (10, 11, 13), _convert_slice),
    ('Reshape', (5, 13, 14), _convert_reshape),
    ('Split', (18,), _convert_split_18),
    ('ReduceMax', (18, 20), _convert_reduce_18),
    ('ReduceMin', (18, 20), _convert_reduce_18),
) + tuple((word, (18,), _convert_reduce_18) for word in (
    'ReduceL1', 'ReduceL2', 'ReduceLogSum', 'ReduceLogSumExp', 'ReduceMean', 'ReduceProd',
    'ReduceSumSquare'))


# Versions that the vendored converters do not know, and the older version whose
# converter reads them: the definition of the operator is the same except for
# the number types it allows. Three operators also got options, and
# model_loader._refuse_misread_nodes refuses a node that uses one: dilations of
# AveragePool, axes of Pad, and antialias, axes, keep_aspect_ratio_policy and
# the coordinate rule 'half_pixel_symmetric' of Resize.
_TENSOR_TYPES = (19, 21, 23, 24, 25)          # opsets that added types for every tensor
_LATER_VERSIONS = {
    'AveragePool': (11, (19, 22)),
    'Constant': (13, _TENSOR_TYPES),
    'ConstantOfShape': (9, (20, 21, 23, 24, 25)),
    'Equal': (13, (19,)),
    'Flatten': (13, (21, 23, 24, 25)),
    'GreaterOrEqual': (12, (16,)),
    'Identity': (16, _TENSOR_TYPES),
    'IsInf': (10, (20,)),
    'IsNaN': (13, (20,)),
    'LessOrEqual': (12, (16,)),
    'MaxPool': (12, (22,)),
    'Pad': (13, (18,) + _TENSOR_TYPES),
    'Reshape': (14, _TENSOR_TYPES),
    'Resize': (13, (18, 19)),
    'Shape': (15, _TENSOR_TYPES),
    'Squeeze': (13, (21, 23, 24, 25)),
    'TopK': (11, (24,)),
    'Transpose': (13, (21, 23, 24, 25)),
    'Unsqueeze': (13, (21, 23, 24, 25)),
    **{word: (known, (22,)) for word, known in (
        ('Acos', 7), ('Asin', 7), ('Atan', 7), ('Conv', 11), ('ConvTranspose', 11), ('Cos', 7),
        ('Dropout', 13), ('Elu', 6), ('GlobalAveragePool', 1), ('HardSigmoid', 6), ('HardSwish', 14),
        ('InstanceNormalization', 6), ('Round', 11), ('Selu', 6), ('Sin', 7), ('Softplus', 1),
        ('Softsign', 1), ('Tan', 7))},
}


def _register() -> None:
    for operation_type, versions, converter in _REPLACEMENTS:
        for version in versions:
            description = OperationDescription(
                domain='', operation_type=operation_type, version=version)
            _CONVERTER_REGISTRY[description] = converter
    for operation_type, (known, versions) in _LATER_VERSIONS.items():
        converter = _CONVERTER_REGISTRY[OperationDescription('', operation_type, known)]
        for version in versions:
            _CONVERTER_REGISTRY.setdefault(OperationDescription('', operation_type, version), converter)


_register()
