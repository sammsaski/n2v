"""The rules of Cos (an ONNX Cos node, onnx2torch's OnnxFunction of torch.cos).

The rules, the accuracy premise on np.cos they rest on, and how they carry
the rounding radius are described in n2v.reachability.layers._trig.
"""

from typing import List

from n2v.reachability.layers._trig import COS, check_layer, reach_boxes, reach_stars, reach_zonos
from n2v.reachability.rule import NodeInputs, RuleOptions


def cos_star_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Cos on stars and image stars: a relaxation that holds cos(x) for every
    x of the input star.

    The input's variables and rows come first and stay as they are. Each
    entry that is not constant gets a new variable bounded by the range of
    cos over the entry's LP range, and, where cos has one curvature on that
    range, two tangents and a chord moved outward by a bound on their
    rounding. A constant entry is the float64 value of cos there. The
    rounding radius of the input passes on, and a constant entry's radius
    also holds the error of its value.

    Args:
        layer: The Cos layer: a module whose `function` is torch.cos (an
            OnnxFunction). Any other layer is refused.
        sets: The input stars. An image star is flattened, mapped and
            rebuilt in its own height, width and channels; a None entry
            stays None, and a star of dimension 0 is returned as it is.
        node: Not read.
        options: Reads `options.lp_solver`, the solver asked for the range
            LPs of the entries (None for the solver of the settings; these
            LPs run on HiGHS whatever is asked, since their optima are used
            as bounds). Reads no other field. An LP with no optimum (an
            unbounded entry, an empty star) gives the entry the range
            [-1, 1] and no row.

    Returns:
        One star per input star, in the order of the input.

    Raises:
        ValueError: The layer is not Cos, or the solver name is unknown.
        TypeError: The solver is not named by a string.
        UnsupportedError: The solver is not installed.
    """
    check_layer(layer, COS)
    return reach_stars(COS, sets, options.lp_solver)


def cos_zono_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Cos on zonotopes: for each entry, an interval that holds cos over the
    entry's interval, as a zonotope with one generator per entry.

    The interval's center and half-width are rounded so that the zonotope
    holds the interval, and the rounding radius of the input passes on.

    Args:
        layer: The Cos layer: a module whose `function` is torch.cos (an
            OnnxFunction). Any other layer is refused.
        sets: The input zonotopes. An image zonotope comes back as an image
            zonotope of the same height, width and channels.
        node: Not read.
        options: Not read.

    Returns:
        One zonotope per input zonotope, in the order of the input.

    Raises:
        ValueError: The layer is not Cos.
    """
    check_layer(layer, COS)
    return reach_zonos(COS, sets)


def cos_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Cos on boxes: for each entry, the range of cos over the entry's
    interval.

    In real arithmetic this range is the image of the box. The computed
    bounds are moved outward for rounding, and an interval that reaches
    2**52 in size gets [-1, 1], with no extremum located.

    Args:
        layer: The Cos layer: a module whose `function` is torch.cos (an
            OnnxFunction). Any other layer is refused.
        sets: The input boxes.
        node: Not read.
        options: Not read.

    Returns:
        One box per input box, in the order of the input.

    Raises:
        ValueError: The layer is not Cos, or an end of the box is NaN.
    """
    check_layer(layer, COS)
    return reach_boxes(COS, sets)
