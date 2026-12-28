"""
The rules of the ONNX operator Where: x where the condition holds, else y.

The proven bounds of the condition, a tensor of 0 and 1, decide an entry
that takes the same branch for all inputs. Such an entry is the entry of
that branch, with its predicate variables. Every other entry is any number
between the least lower and the greatest upper bound of the two branches, in
a variable of its own: what ties the choice to the input is dropped.

The result is the sum of three parts, of which one is not 0 in every entry:
the box of the open entries and the chosen constants, x times the 0-1 mask
of the entries that take it, and y times its mask. The rounding of these
steps goes into the rounding radius of the result (scale_sets, sum_sets).
"""

from typing import Callable, List

import numpy as np

from n2v.errors import UnsupportedError
from n2v.reachability.layers._elementwise import aligned_operands, scale_sets, sum_sets
from n2v.reachability.layers.compare import operand_bounds
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono


def _chosen(sets: List, node: NodeInputs, options: RuleOptions, from_bounds: Callable) -> List:
    """The rule of every set type (module docstring); from_bounds makes the
    set of a box, with variables that no other set has.

    Raises:
        UnsupportedError: A constant branch of integers, on which a later
            Div would truncate, which no rule does; a branch that is not
            finite where it can be chosen.
    """
    condition, *branches = aligned_operands(sets, node)
    for branch in branches:
        if not isinstance(branch, list) and np.issubdtype(branch.dtype, np.integer):
            raise UnsupportedError("Where between integer tensors has no rule; only floating branches have one")
    output_sets = []
    for k in range(len(sets)):
        lowest, highest = operand_bounds(condition, k, options.lp_solver)
        first = lowest > 0
        second = ~first & (highest < 1)
        lo, hi = np.full(first.size, np.inf), np.full(first.size, -np.inf)
        parts = []
        for branch, only, never in zip(branches, (first, second), (second, first)):
            a, b = operand_bounds(branch, k, options.lp_solver)
            if not (np.isfinite(a) & np.isfinite(b) | never).all():
                raise UnsupportedError("Where can choose a branch whose value is not finite")
            boxed = ~never
            if isinstance(branch, list):
                boxed &= ~only
                if only.any():
                    parts += scale_sets([branch[k]], only.astype(np.float64))
            lo[boxed], hi[boxed] = np.minimum(lo, a)[boxed], np.maximum(hi, b)[boxed]
        empty = np.isinf(lo)              # the entries that a set gives
        lo[empty] = hi[empty] = 0.0
        while len(parts) > 1:
            parts = sum_sets(parts[:1], parts[1:], False, False, 'Where')
        box = [from_bounds(lo, hi)]
        output_sets += sum_sets(parts, box, False, False, 'Where') if parts else box
    return output_sets


def where_star_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Where with at least one operand of stars: a star that holds the image.

    An entry whose condition is decided by its bounds is the entry of the
    chosen branch. Every other entry is a new predicate variable between the
    bounds of the two branches. The bounds hold the exact operands, and the
    rounding of the result is in its rounding radius.

    Args:
        layer: Not read.
        sets: The stars of the first operand that is a set.
        node: `operands`, `position` and `shapes`: the other two operands,
            each a list of sets or a constant, the place of `sets`, and the
            tensor shapes, from which the broadcast is read.
        options: Only `lp_solver` is read: the solver of the bounds.

    Returns:
        One output star per input star, in the order of the input.

    Raises:
        UnsupportedError: a constant branch of integers, or a branch that is
            not finite where it can be chosen.
        NotImplementedError: the tensor shape of an operand is not tracked.
    """
    return _chosen(sets, node, options, Star.fresh_from_bounds)


def where_zono_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Where with at least one operand of zonotopes: a zonotope that holds
    the image.

    An entry whose condition is decided by its bounds is the entry of the
    chosen branch. Every other entry has a generator of its own between the
    bounds of the two branches. The bounds hold the exact operands, and the
    rounding of the result is in its rounding radius.

    Args:
        layer: Not read.
        sets: The zonotopes of the first operand that is a set.
        node: As for where_star_approx.
        options: Not read.

    Returns:
        One output zonotope per input zonotope, in the order of the input.

    Raises:
        UnsupportedError: a constant branch of integers, or a branch that is
            not finite where it can be chosen.
        NotImplementedError: the tensor shape of an operand is not tracked.
    """
    return _chosen(sets, node, options, Zono.from_bounds)


def where_box_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Where with at least one operand of boxes: a box that holds the image.

    An entry whose condition is decided by its bounds has the bounds of the
    chosen branch, and every other entry the bounds of both. Each end is
    rounded outward.

    Args:
        layer: Not read.
        sets: The boxes of the first operand that is a set.
        node: As for where_star_approx.
        options: Not read.

    Returns:
        One output box per input box, in the order of the input.

    Raises:
        UnsupportedError: a constant branch of integers, or a branch that is
            not finite where it can be chosen.
        NotImplementedError: the tensor shape of an operand is not tracked.
    """
    return _chosen(sets, node, options, Box)
