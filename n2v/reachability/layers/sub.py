"""
Sub: one operand minus the other, entry by entry.

The difference with a constant is a shift of the set: exact, over the predicate
system of the set, with the rounding of the shifted center in the rounding
radius. The difference of two computed sets is exact for two stars on one
predicate system and an over-approximation otherwise (_elementwise.sum_sets).
"""

from typing import List

from n2v.reachability.layers._elementwise import sum_rule
from n2v.reachability.rule import NodeInputs, RuleOptions


def sub_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Sub of stars and image stars: the exact image. A constant operand shifts
    each star. Two stars are combined only on one predicate system, generator by
    generator, and refused with UnsupportedError on two.

    Args:
        layer: The ONNX module of the node. Its opset 6 attributes broadcast
            and axis are read.
        sets: The sets of one operand.
        node: operands[0] is the other operand: a list of sets, paired with
            sets piece by piece, or a constant array. position is 1 where
            the constant is the first operand of the node. shapes holds the
            tracked shapes of both tensors where they are known.
        options: Not read.

    Returns:
        One set per input set.
    """
    return sum_rule(layer, sets, node, subtract=True, exact=True)


def sub_star_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Sub of stars and image stars: a set that holds the image. As
    sub_star_exact, and two stars on different predicate systems give their
    Minkowski sum.

    Args:
        layer: The ONNX module of the node. Its opset 6 attributes broadcast
            and axis are read.
        sets: The sets of one operand.
        node: operands[0] is the other operand: a list of sets, paired with
            sets piece by piece, or a constant array. position is 1 where
            the constant is the first operand of the node. shapes holds the
            tracked shapes of both tensors where they are known.
        options: Not read.

    Returns:
        One set per input set.
    """
    return sum_rule(layer, sets, node, subtract=True, exact=False)


def sub_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Sub of a zonotope or an image zonotope and a constant: the exact image.
    A second zonotope is refused with UnsupportedError.

    Args:
        layer: The ONNX module of the node. Its opset 6 attributes broadcast
            and axis are read.
        sets: The sets of one operand.
        node: operands[0] is the other operand: a list of sets, paired with
            sets piece by piece, or a constant array. position is 1 where
            the constant is the first operand of the node. shapes holds the
            tracked shapes of both tensors where they are known.
        options: Not read.

    Returns:
        One set per input set.
    """
    return sum_rule(layer, sets, node, subtract=True, exact=True)


def sub_zono_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Sub of zonotopes and image zonotopes: a set that holds the image. A
    constant operand shifts each zonotope, which is exact. Two zonotopes give their
    Minkowski sum.

    Args:
        layer: The ONNX module of the node. Its opset 6 attributes broadcast
            and axis are read.
        sets: The sets of one operand.
        node: operands[0] is the other operand: a list of sets, paired with
            sets piece by piece, or a constant array. position is 1 where
            the constant is the first operand of the node. shapes holds the
            tracked shapes of both tensors where they are known.
        options: Not read.

    Returns:
        One set per input set.
    """
    return sum_rule(layer, sets, node, subtract=True, exact=False)


def sub_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Sub of a box and a constant: the exact image, each end rounded outward.
    A second box is refused with UnsupportedError.

    Args:
        layer: The ONNX module of the node. Its opset 6 attributes broadcast
            and axis are read.
        sets: The sets of one operand.
        node: operands[0] is the other operand: a list of sets, paired with
            sets piece by piece, or a constant array. position is 1 where
            the constant is the first operand of the node. shapes holds the
            tracked shapes of both tensors where they are known.
        options: Not read.

    Returns:
        One set per input set.
    """
    return sum_rule(layer, sets, node, subtract=True, exact=True)


def sub_box_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Sub of boxes: a box that holds the image. A constant operand shifts
    each box, which is exact. Two boxes are combined end by end, rounded outward.

    Args:
        layer: The ONNX module of the node. Its opset 6 attributes broadcast
            and axis are read.
        sets: The sets of one operand.
        node: operands[0] is the other operand: a list of sets, paired with
            sets piece by piece, or a constant array. position is 1 where
            the constant is the first operand of the node. shapes holds the
            tracked shapes of both tensors where they are known.
        options: Not read.

    Returns:
        One set per input set.
    """
    return sum_rule(layer, sets, node, subtract=True, exact=False)


def sub_hexatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Sub of a hexatope and a constant: the exact image, by the affine map
    of the hexatope. A second set is refused.

    Args:
        layer: The ONNX module of the node. Its opset 6 attributes broadcast
            and axis are read.
        sets: The sets of one operand.
        node: operands[0] is the other operand: a list of sets, paired with
            sets piece by piece, or a constant array. position is 1 where
            the constant is the first operand of the node. shapes holds the
            tracked shapes of both tensors where they are known.
        options: Not read.

    Returns:
        One set per input set.
    """
    return sum_rule(layer, sets, node, subtract=True, exact=True)


def sub_octatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Sub of an octatope and a constant: the exact image, by the affine map
    of the octatope. A second set is refused.

    Args:
        layer: The ONNX module of the node. Its opset 6 attributes broadcast
            and axis are read.
        sets: The sets of one operand.
        node: operands[0] is the other operand: a list of sets, paired with
            sets piece by piece, or a constant array. position is 1 where
            the constant is the first operand of the node. shapes holds the
            tracked shapes of both tensors where they are known.
        options: Not read.

    Returns:
        One set per input set.
    """
    return sum_rule(layer, sets, node, subtract=True, exact=True)
