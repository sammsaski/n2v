"""
The rules of the ONNX operator Ceil: every entry goes to the smallest
integer not below it. The error ceil(y) - y lies in [0, 1]; it is 0 at an
integer and comes as close to 1 as the entries above the integer below.

The rules are those of n2v.reachability.layers._round_to_integer, with this
function and this interval; that module says why each result is sound in
floating point.
"""

from typing import List

import numpy as np

from n2v.reachability.layers._round_to_integer import (box_image, check_rounding_layer,
                                                       star_relaxation, zono_relaxation)
from n2v.reachability.rule import NodeInputs, RuleOptions

# The interval of ceil(y) - y.
_ERROR = (0.0, 1.0)


def ceil_star_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Ceil of stars and image stars: a star that holds the image.

    The range of every entry is found by LP. An entry whose range goes to
    one integer becomes that integer. Every other entry becomes a new
    predicate variable within [0, 1] of the entry and between the ceil of
    the two ends of its range. A star proven empty is passed on as it is.

    The ranges are padded outward and widened by the input's rounding
    radius, and the bounds of the new rows are rounded upward, so the result
    holds the exact image of the exact input; its rounding radius is 0.

    Args:
        layer: The rounding module (onnx2torch's OnnxRound) whose
            `round_function` is torch.ceil.
        sets: The input sets, each a Star or an ImageStar. An ImageStar
            comes back as an ImageStar of the same shape.
        node: Not read.
        options: Only `lp_solver` is read, as given: the solver of the LPs
            that find the range of each entry, None for the solver of the
            settings. A solver that is not a HiGHS method is replaced by
            HiGHS for these LPs. No other field is read.

    Returns:
        One output set per input set, in the order of the input.

    Raises:
        UnsupportedError: the layer's rounding function is not torch.ceil.
        ValueError: an entry has no finite range: a range LP has no optimum
            and the star is not proven empty (a star with a finite
            predicate box has a finite range), or the rounding radius
            overflows.
    """
    check_rounding_layer(layer, 'ceil', 'Ceil')
    return star_relaxation(sets, np.ceil, _ERROR, options.lp_solver)


def ceil_zono_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Ceil of zonotopes and image zonotopes: a zonotope that holds the
    image.

    An entry whose bounds go to one integer becomes that integer, with no
    generator. Every other entry z = y + e, with e in [0, 1], keeps its
    generators and gets a new one for e.

    The bounds hold the input's rounding radius, the error interval is
    widened by it, and the new center and generator are rounded so that they
    hold that interval, so the result holds the exact image of the exact
    input; its rounding radius is 0.

    Args:
        layer: The rounding module (onnx2torch's OnnxRound) whose
            `round_function` is torch.ceil.
        sets: The input sets, each a Zono or an ImageZono. An ImageZono
            comes back as an ImageZono of the same shape.
        node: Not read.
        options: Not read.

    Returns:
        One output set per input set, in the order of the input.

    Raises:
        UnsupportedError: the layer's rounding function is not torch.ceil.
        ValueError: the rounding radius overflows, so an entry has no
            finite bounds.
    """
    check_rounding_layer(layer, 'ceil', 'Ceil')
    return zono_relaxation(sets, np.ceil, _ERROR)


def ceil_box_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Ceil of boxes: the box from the ceil of the lower bound to the ceil
    of the upper bound, which holds the image.

    The function is monotone and exact on float64 numbers, so the result
    holds the exact image; a box carries no rounding radius.

    Args:
        layer: The rounding module (onnx2torch's OnnxRound) whose
            `round_function` is torch.ceil.
        sets: The input boxes.
        node: Not read.
        options: Not read.

    Returns:
        One output box per input box, in the order of the input.

    Raises:
        UnsupportedError: the layer's rounding function is not torch.ceil.
    """
    check_rounding_layer(layer, 'ceil', 'Ceil')
    return box_image(sets, np.ceil)
