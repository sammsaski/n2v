"""Modules of n2v's own for ONNX operators that the onnx2torch module does not compute.

onnx2torch is vendored and is not edited. Where its module for an operator
cannot run, or computes another function than the operator, the module class
is defined here, and its converter takes the place of the vendored one in
onnx2torch's registry. Import this module before calling `onnx2torch.convert`.

Each class keeps the name of the vendored class, so code that tells a layer
by the name of its class reads both alike.
"""

import math
from typing import Optional

import torch
from torch import nn

from onnx2torch.node_converters.registry import _CONVERTER_REGISTRY, OperationDescription
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import (
    OnnxToTorchModule,
    OperationConverterResult,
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


def _convert_flatten(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:  # noqa: ARG001
    axis = node.attributes.get('axis', 1)
    module = nn.Flatten(start_dim=1) if axis == 1 else OnnxFlatten(axis=axis)
    return OperationConverterResult(torch_module=module, onnx_mapping=onnx_mapping_from_node(node=node))


def _convert_slice(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:  # noqa: ARG001
    return OperationConverterResult(torch_module=OnnxSlice(), onnx_mapping=onnx_mapping_from_node(node))


# The versions are the ones the vendored converters are registered for.
_REPLACEMENTS = (
    ('Flatten', (1, 9, 11, 13), _convert_flatten),
    ('Slice', (10, 11, 13), _convert_slice),
)


def _register() -> None:
    for operation_type, versions, converter in _REPLACEMENTS:
        for version in versions:
            description = OperationDescription(
                domain='', operation_type=operation_type, version=version)
            _CONVERTER_REGISTRY[description] = converter


_register()
