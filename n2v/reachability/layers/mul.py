"""
Mul: the product of two operands, entry by entry.

The product with a constant scales the set: exact, over the predicate system
of the set, with the rounding of the scaled center and generators in the
rounding radius. The product of two computed sets holds every product and is
not the exact image: McCormick envelopes for two stars, interval arithmetic
over the bounds for two zonotopes or two boxes.
"""

from typing import List, Optional, Union

import numpy as np

from n2v.reachability.layers._band import entry_product_band, finite_ranges
from n2v.reachability.layers._elementwise import (
    coerce_set_types,
    constant_per_entry,
    expand_operands,
    other_operand,
    refuse_exact_of_two_sets,
    scale_sets,
)
from n2v.reachability.layers._mccormick import mccormick_product
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, ImplicitStar, Star, Zono
from n2v.sets.image_zono import ImageZono
from n2v.utils.ns_certificate import _mul_dir


def product_of_boxes(a: 'Box', b: 'Box') -> 'Box':
    """Element-wise multiplication of two Boxes via interval arithmetic,
    with each product rounded outward."""
    pairs = [(a.lb, b.lb), (a.lb, b.ub), (a.ub, b.lb), (a.ub, b.ub)]
    lo = np.min([_mul_dir(x, y, -1.0) for x, y in pairs], axis=0)
    hi = np.max([_mul_dir(x, y, 1.0) for x, y in pairs], axis=0)
    return Box(lo, hi)


def product_of_zonos(a: Union[Zono, ImageZono], b: Union[Zono, ImageZono]) -> Union[Zono, ImageZono]:
    """The entry-by-entry product of two zonotopes, by interval arithmetic.

    A zonotope does not record which generators two sets share, so the
    product is taken over the box of each operand: the four corner products
    of every entry, each rounded outward, and the zonotope of that box. Two
    ImageZonos of one shape give an ImageZono of that shape; two flat
    zonotopes of one size give a flat zonotope.
    """
    lb_a, ub_a = a.bounds()
    lb_b, ub_b = b.bounds()
    if type(a) is not type(b) or lb_a.shape != lb_b.shape:
        raise NotImplementedError(
            f"Element-wise mul of a {type(a).__name__} of shape {lb_a.shape} and a "
            f"{type(b).__name__} of shape {lb_b.shape}")
    pairs = [(lb_a, lb_b), (lb_a, ub_b), (ub_a, lb_b), (ub_a, ub_b)]
    lo = np.min([_mul_dir(x, y, -1.0) for x, y in pairs], axis=0)
    hi = np.max([_mul_dir(x, y, 1.0) for x, y in pairs], axis=0)
    if isinstance(a, ImageZono):
        return ImageZono.from_bounds(lo, hi, shape=(a.height, a.width, a.num_channels))
    return Zono.from_bounds(lo, hi)


def product_sets(sets: List, others: List, lp_solver: Optional[str] = None,
                 options: Optional[RuleOptions] = None) -> List:
    """
    The product of two lists of computed sets, piece k of the one with piece
    k of the other.

    Args:
        sets: The pieces of the first operand.
        others: The pieces of the second operand, as many.
        lp_solver: LP solver for the operand ranges of the McCormick product
            of two stars (a solver outside the HiGHS family is replaced by
            HiGHS).
        options: With smooth_method 'band', two stars with finite ranges are
            multiplied by _band.entry_product_band. None for the default.

    Returns:
        One set per pair.

    Raises:
        NotImplementedError: Two set types with no rule for their product.
    """
    output_sets = []
    for sa, sb in zip(sets, others):
        sa, sb = coerce_set_types(sa, sb)
        if isinstance(sa, Box) and isinstance(sb, Box):
            output_sets.append(product_of_boxes(sa, sb))
        elif isinstance(sa, (Zono, ImageZono)) and isinstance(sb, (Zono, ImageZono)):
            output_sets.append(product_of_zonos(sa, sb))
        elif isinstance(sa, ImplicitStar) and isinstance(sb, ImplicitStar):
            output_sets.append(entry_product_band(sa, sb, (*finite_ranges(sa, options), *finite_ranges(sb, options))))
        elif isinstance(sa, Star) and isinstance(sb, Star):
            band = options is not None and options.smooth_method == 'band' and sa.dim == sb.dim
            ranges = [finite_ranges(s, options) for s in (sa, sb)] if band else [None]
            if any(r is None for r in ranges):
                output_sets.append(mccormick_product(sa, sb, lp_solver))
            else:
                output_sets.append(entry_product_band(sa, sb, (*ranges[0], *ranges[1])))
        else:
            raise NotImplementedError(
                f"Element-wise mul not supported for "
                f"{type(sa).__name__} and {type(sb).__name__}")
    return output_sets


def _mul(layer, sets: List, node: NodeInputs, options: RuleOptions, exact: bool) -> List:
    other = other_operand(node)
    if isinstance(other, list):
        if exact:
            refuse_exact_of_two_sets('Mul', "the product")
        sets, other = expand_operands(layer, sets, other, node)
        return product_sets(sets, other, options.lp_solver, options)
    sets, value = constant_per_entry(layer, sets, node)
    return scale_sets(sets, value)


def mul_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Mul of a star or an image star and a constant: the exact image. A second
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
    return _mul(layer, sets, node, options, exact=True)


def mul_star_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Mul of stars and image stars: a set that holds the image. A constant
    operand scales each star, which is exact. Two stars give their McCormick product.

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
    return _mul(layer, sets, node, options, exact=False)


def mul_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Mul of a zonotope or an image zonotope and a constant: the exact image. A
    second zonotope is refused with UnsupportedError.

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
    return _mul(layer, sets, node, options, exact=True)


def mul_zono_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Mul of zonotopes and image zonotopes: a set that holds the image. A
    constant operand scales each zonotope, which is exact. Two zonotopes give the
    zonotope of the box of their products.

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
    return _mul(layer, sets, node, options, exact=False)


def mul_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Mul of a box and a constant: the exact image, each end rounded outward. A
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
    return _mul(layer, sets, node, options, exact=True)


def mul_box_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Mul of boxes: a box that holds the image. A constant operand scales each
    box, which is exact. Two boxes give the box of their products.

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
    return _mul(layer, sets, node, options, exact=False)
