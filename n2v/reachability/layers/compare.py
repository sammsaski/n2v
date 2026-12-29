"""
The rules of the ONNX operators Equal, Less, LessOrEqual, Greater and
GreaterOrEqual, and of a Cast to bool, which is the comparison x != 0.

The result is 1 where the comparison holds and 0 where it does not. The
proven bounds of the two operands decide an entry whose comparison has one
answer for all of their values. Every other entry is any number in [0, 1],
which holds both answers. A Star of such entries has predicate variables of
its own: what ties an answer to the operands is dropped.

The bounds hold the exact operands, rounding radius included, and comparing
two float64 numbers is exact, so no answer is decided that an exact value
contradicts. An operand is compared as a real number: an entry that float32
rounds onto the other operand is not equal to it.
"""

from typing import Any, List, Tuple

import numpy as np
import torch

from n2v.errors import UnsupportedError
from n2v.reachability.layers._elementwise import aligned_operands
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono


def _less(a_lo, a_hi, b_lo, b_hi):
    return a_hi < b_lo, a_lo >= b_hi


def _less_or_equal(a_lo, a_hi, b_lo, b_hi):
    return a_hi <= b_lo, a_lo > b_hi


def _equal(a_lo, a_hi, b_lo, b_hi):
    return (a_lo == b_hi) & (a_hi == b_lo), (a_hi < b_lo) | (a_lo > b_hi)


# For the function of a layer: from the bounds of the operands a and b, the
# entries where the comparison always holds and those where it never does.
_DECISIONS = {
    torch.eq: _equal,
    torch.less: _less,
    torch.less_equal: _less_or_equal,
    torch.greater: lambda a_lo, a_hi, b_lo, b_hi: _less(b_lo, b_hi, a_lo, a_hi),
    torch.greater_equal: lambda a_lo, a_hi, b_lo, b_hi: _less_or_equal(b_lo, b_hi, a_lo, a_hi),
}


def operand_bounds(operand: Any, k: int, lp_solver) -> Tuple[np.ndarray, np.ndarray]:
    """The bounds of piece k of an operand of aligned_operands, as two flat
    arrays; a constant is both of its bounds."""
    if not isinstance(operand, list):
        value = operand.astype(np.float64)
        return value, value
    lo, hi = operand[k].bounds(lp_solver=lp_solver)
    return np.asarray(lo).reshape(-1), np.asarray(hi).reshape(-1)


def _answers(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The least and the greatest answer of every entry, for each piece.

    Raises:
        UnsupportedError: A layer that is none of the comparisons.
    """
    function = getattr(layer, 'compare_function', None)
    to_bool = getattr(layer, 'torch_dtype', None) is torch.bool
    if not to_bool and function not in _DECISIONS:
        raise UnsupportedError(f"The Compare rule does not know the comparison of {type(layer).__name__}")
    operands = aligned_operands(sets, node) if not to_bool else [sets, np.zeros(1)]
    answers = []
    for k in range(len(sets)):
        ends = [end for operand in operands for end in operand_bounds(operand, k, options.lp_solver)]
        if to_bool:
            never, always = _equal(*ends)
        else:
            always, never = _DECISIONS[function](*ends)
        answers.append((np.where(always, 1.0, 0.0), np.where(never, 0.0, 1.0)))
    return answers


def compare_star_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """A comparison with at least one operand of stars: a star that holds
    the image.

    An entry that the bounds of the operands decide is 0 or 1, and every
    other entry is a new predicate variable over [0, 1]. The bounds come from
    LPs and hold the exact operands; the result is exact in floating point
    where it is decided, and its rounding radius is 0.

    Args:
        layer: onnx2torch's OnnxCompare, or OnnxCast to bool (x != 0).
        sets: The stars of the first operand that is a set.
        node: `operands`, `position` and `shapes`: the other operand, a list
            of sets or a constant, its place, and the tensor shapes, from
            which the broadcast is read. Not read for a Cast.
        options: Only `lp_solver` is read: the solver of the bounds.

    Returns:
        One output star per input star, in the order of the input.

    Raises:
        UnsupportedError: a layer that is none of the comparisons.
        NotImplementedError: the tensor shape of an operand is not tracked.
    """
    return [Star.fresh_from_bounds(lo, hi) for lo, hi in _answers(layer, sets, node, options)]


def compare_zono_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """A comparison with at least one operand of zonotopes: a zonotope that
    holds the image.

    An entry that the bounds of the operands decide is 0 or 1, and every
    other entry has a generator of its own over [0, 1]. The bounds hold the
    exact operands, so the result holds the exact image.

    Args:
        layer: onnx2torch's OnnxCompare, or OnnxCast to bool (x != 0).
        sets: The zonotopes of the first operand that is a set.
        node: As for compare_star_approx.
        options: Not read.

    Returns:
        One output zonotope per input zonotope, in the order of the input.

    Raises:
        UnsupportedError: a layer that is none of the comparisons.
        NotImplementedError: the tensor shape of an operand is not tracked.
    """
    return [Zono.from_bounds(lo, hi) for lo, hi in _answers(layer, sets, node, options)]


def compare_box_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """A comparison with at least one operand of boxes: a box that holds the
    image, [0, 0], [1, 1] or [0, 1] in every entry.

    The rule compares the ends of the operands, which is exact in floating
    point, so the result holds the image of every point of the boxes.

    Args:
        layer: onnx2torch's OnnxCompare, or OnnxCast to bool (x != 0).
        sets: The boxes of the first operand that is a set.
        node: As for compare_star_approx.
        options: Not read.

    Returns:
        One output box per input box, in the order of the input.

    Raises:
        UnsupportedError: a layer that is none of the comparisons.
        NotImplementedError: the tensor shape of an operand is not tracked.
    """
    return [Box(lo, hi) for lo, hi in _answers(layer, sets, node, options)]
