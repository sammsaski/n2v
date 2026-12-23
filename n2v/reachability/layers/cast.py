"""
Cast: a change of the type of a tensor's numbers.

A set describes real numbers, and an answer of n2v speaks of the real-valued
function that the stored weights define, not of the rounding of a run in
float32. A cast to float32 or float64 is therefore the identity, and every
rule here returns its input sets, the same objects. A cast to any other type
(an integer type, bool, float16) truncates, saturates or rounds the values,
which no rule here describes, so it is refused.
"""

from typing import List

import torch

from n2v.errors import UnsupportedError
from n2v.reachability.rule import NodeInputs, RuleOptions

# The targets that keep every real value of a set.
_FLOAT_TARGETS = (torch.float32, torch.float64)


def _float_cast(layer, sets: List) -> List:
    """The input sets, after a check that the layer casts to float32 or
    float64.

    Raises:
        UnsupportedError: The layer casts to another type.
    """
    if layer.torch_dtype not in _FLOAT_TARGETS:
        raise UnsupportedError(
            f"Cast to {layer.torch_dtype} changes the values of the tensor; "
            f"only casts to float32 and float64 are supported")
    return sets


def cast_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Cast of stars or image stars to float32 or float64: the identity.

    The sets are returned as they are, which is the exact image of the cast
    in real arithmetic. Their rounding radius goes on with them, and the rule
    does no arithmetic, so the result holds whatever the input held.

    Args:
        layer: The ONNX Cast module; its target type is read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.

    Raises:
        UnsupportedError: The target is not float32 or float64.
    """
    return _float_cast(layer, sets)


def cast_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Cast of zonotopes or image zonotopes to float32 or float64: the
    identity.

    The sets are returned as they are, which is the exact image of the cast
    in real arithmetic. Their rounding radius goes on with them, and the rule
    does no arithmetic, so the result holds whatever the input held.

    Args:
        layer: The ONNX Cast module; its target type is read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.

    Raises:
        UnsupportedError: The target is not float32 or float64.
    """
    return _float_cast(layer, sets)


def cast_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Cast of boxes to float32 or float64: the identity.

    The boxes are returned as they are, which is the exact image of the cast
    in real arithmetic; the rule does no arithmetic.

    Args:
        layer: The ONNX Cast module; its target type is read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.

    Raises:
        UnsupportedError: The target is not float32 or float64.
    """
    return _float_cast(layer, sets)


def cast_hexatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Cast of Hexatopes to float32 or float64: the identity.

    The sets are returned as they are, which is the exact image of the cast
    in real arithmetic. Their rounding radius goes on with them, and the rule
    does no arithmetic, so the result holds whatever the input held.

    Args:
        layer: The ONNX Cast module; its target type is read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.

    Raises:
        UnsupportedError: The target is not float32 or float64.
    """
    return _float_cast(layer, sets)


def cast_octatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Cast of Octatopes to float32 or float64: the identity.

    The sets are returned as they are, which is the exact image of the cast
    in real arithmetic. Their rounding radius goes on with them, and the rule
    does no arithmetic, so the result holds whatever the input held.

    Args:
        layer: The ONNX Cast module; its target type is read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.

    Raises:
        UnsupportedError: The target is not float32 or float64.
    """
    return _float_cast(layer, sets)
