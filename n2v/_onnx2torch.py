"""
Loads onnx2torch without torchvision.

onnx2torch imports torchvision for the converters of two operators, and
torchvision loads the compiler of torch, which takes about a second in every
process. This module imports onnx2torch with empty modules in place of the
two, and the table of converters loads the real one when a model asks for its
operator. It has to run before any other import of onnx2torch, so
``n2v/__init__.py`` imports it first.
"""

import sys
import types

# Operator to the module with its converters.
LATER = {
    'NonMaxSuppression': 'onnx2torch.node_converters.nms',
    'RoiAlign': 'onnx2torch.node_converters.roialign',
}


class _Converters(dict):
    """The table of converters. ``get`` is the lookup of onnx2torch."""

    def get(self, description, default=None):
        if description.operation_type == 'NonMaxSuppression':
            import onnx2torch.node_converters.nms  # noqa: F401 - adds its converters
        elif description.operation_type == 'RoiAlign':
            import onnx2torch.node_converters.roialign  # noqa: F401 - adds its converters
        return super().get(description, default)


def _load() -> None:
    if 'onnx2torch' in sys.modules or 'torchvision' in sys.modules:
        return                                  # nothing left to save
    for name in LATER.values():
        sys.modules[name] = types.ModuleType(name)
    try:
        from onnx2torch.node_converters import registry
    finally:
        for name in LATER.values():
            del sys.modules[name]
    registry._CONVERTER_REGISTRY = _Converters(registry._CONVERTER_REGISTRY)


_load()
