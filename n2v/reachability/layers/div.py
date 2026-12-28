"""
Div: the quotient of two operands, entry by entry.

The quotient by a constant scales the set by its reciprocal: exact, over the
predicate system of the set, with the distance of the float64 reciprocal from
the real one in the rounding radius. The quotient of two computed sets holds
every quotient and is not the exact image: McCormick envelopes for two stars,
interval arithmetic for two boxes and two zonotopes. A constant divided by a computed
set is the constant times an enclosure of the reciprocal of the set. A divisor
whose range holds zero is refused.
"""

from typing import List, Optional

import numpy as np

from n2v.errors import UnsupportedError
from n2v.reachability.layers._elementwise import (
    coerce_set_types,
    constant_per_entry,
    divide_sets,
    expand_operands,
    other_operand,
    refuse_exact_of_two_sets,
    scale_sets,
)
from n2v.reachability.layers._mccormick import mccormick_quotient
from n2v.reachability.layers.mul import product_of_zonos
from n2v.reachability.layers.reciprocal import reciprocal_sets
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.sets.image_zono import ImageZono
from n2v.utils.ns_certificate import _div_dir


def quotient_sets(sets: List, others: List, lp_solver: Optional[str] = None) -> List:
    """
    The quotient of two lists of computed sets, piece k of the one over piece
    k of the other.

    Args:
        sets: The pieces of the numerator.
        others: The pieces of the denominator, as many.
        lp_solver: LP solver for the operand ranges of the McCormick quotient
            of two stars.

    Returns:
        One set per pair.

    Raises:
        NotImplementedError: A denominator whose range holds zero, or two
            set types with no rule for their quotient.
    """
    output_sets = []
    for sa, sb in zip(sets, others):
        sa, sb = coerce_set_types(sa, sb)
        if isinstance(sa, Box) and isinstance(sb, Box):
            blb = np.asarray(sb.lb, dtype=np.float64).flatten()
            bub = np.asarray(sb.ub, dtype=np.float64).flatten()
            if np.any((blb <= 0) & (bub >= 0)):
                raise NotImplementedError(
                    "Element-wise Div: denominator range straddles zero")
            alb = np.asarray(sa.lb, dtype=np.float64).flatten()
            aub = np.asarray(sa.ub, dtype=np.float64).flatten()
            pairs = [(alb, blb), (alb, bub), (aub, blb), (aub, bub)]
            q_lo = np.min([_div_dir(x, y, -1.0) for x, y in pairs], axis=0)
            q_hi = np.max([_div_dir(x, y, 1.0) for x, y in pairs], axis=0)
            output_sets.append(Box(q_lo, q_hi))
        elif isinstance(sa, Star) and isinstance(sb, Star):
            output_sets.append(mccormick_quotient(sa, sb, lp_solver))
        elif isinstance(sa, (Zono, ImageZono)) and isinstance(sb, (Zono, ImageZono)):
            output_sets.append(product_of_zonos(sa, reciprocal_sets([sb])[0]))
        else:
            raise NotImplementedError(
                f"Element-wise div not supported for "
                f"{type(sa).__name__} and {type(sb).__name__}")
    return output_sets


def _div(layer, sets: List, node: NodeInputs, options: RuleOptions, exact: bool) -> List:
    other = other_operand(node)
    if isinstance(other, list):
        if exact:
            refuse_exact_of_two_sets('Div', "the quotient")
        sets, other = expand_operands(layer, sets, other, node)
        return quotient_sets(sets, other, options.lp_solver)
    if node.position == 1:
        if exact and not isinstance(sets[0], Box):
            raise UnsupportedError(
                "The exact method has no rule for a constant divided by a computed set. "
                "Pass layer_methods={'Div': 'approx'}")
        sets, value = constant_per_entry(layer, sets, node)
        return scale_sets(reciprocal_sets(sets, options.lp_solver), value)
    sets, value = constant_per_entry(layer, sets, node)
    return divide_sets(sets, value)


def div_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Div of a star or an image star by a constant: the exact image. A second
    star is refused with UnsupportedError.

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
    return _div(layer, sets, node, options, exact=True)


def div_star_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Div of stars and image stars: a set that holds the image. A constant
    divisor scales each star, which is exact. Two stars give their McCormick quotient.

    Args:
        layer: The ONNX module of the node. Its opset 6 attributes broadcast
            and axis are read.
        sets: The sets of one operand.
        node: operands[0] is the other operand: a list of sets, paired with
            sets piece by piece, or a constant array. position is 1 where
            the constant is the first operand of the node. shapes holds the
            tracked shapes of both tensors where they are known.
        options: lp_solver is the solver of the operand ranges of two stars.

    Returns:
        One set per input set.
    """
    return _div(layer, sets, node, options, exact=False)


def div_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Div of a zonotope or an image zonotope by a constant: the exact image. A
    second zonotope, or a constant numerator, is refused with UnsupportedError.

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
    return _div(layer, sets, node, options, exact=True)


def div_zono_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Div of zonotopes and image zonotopes: a set that holds the image. A constant
    divisor scales each zonotope, which is exact. Two zonotopes give the
    product of the bounds of the numerator and of the reciprocal.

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
    return _div(layer, sets, node, options, exact=False)


def div_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Div of a box by a constant: the exact image, each end rounded outward. A
    second box is refused with UnsupportedError.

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
    return _div(layer, sets, node, options, exact=True)


def div_box_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Div of boxes: a box that holds the image. A constant divisor divides each
    end, which is exact. Two boxes give the box of their quotients.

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
    return _div(layer, sets, node, options, exact=False)
