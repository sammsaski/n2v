"""
ReduceSum: the rules of the ONNX ReduceSum node (opset 11, axes as an
attribute; opset 13, axes as an input).

The sum over axes is a linear map; every rule returns the exact image in
real arithmetic.

What the rules share, and why their results are sound in floating point,
is in n2v.reachability.layers._reduce.
"""

from typing import List

from n2v.reachability.layers._reduce import reduce_boxes, reduce_stars, reduce_zonos
from n2v.reachability.rule import NodeInputs, RuleOptions


def reduce_sum_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """
    ReduceSum of Star and ImageStar sets: the exact image of each.

    An ImageStar stands for a (1, C, H, W) tensor; with keepdims the
    result is an ImageStar, without it a flat Star in the row-major
    order of the remaining axes.
    A flat Star stands for the tensor of `node.shapes[0]`, in row-major
    order; with no axes the rule sums every entry and needs no shape.
    With noop_with_empty_axes and no axes, the input sets are returned.
    Reads `node.shapes`; reads nothing from `options`.

    Raises:
        UnsupportedError: a flat Star with named axes and no tracked shape;
            a tracked shape of an ImageStar that is not (1, C, H, W); a layer
            of another reduction.
        ModelError: an axis out of range, or a tracked shape whose sizes
            are not those of the set.
        TypeError: a set that is not a Star or an ImageStar.
        ValueError: a result that overflows.

    Sound in floating point: the result carries the input's rounding
    radius reduced the same way plus a bound on the rounding of the
    sums, through the star's affine map for a flat Star and through
    radius_after_linear_map for an ImageStar.
    """
    return reduce_stars(layer, sets, node, 'ReduceSum')


def reduce_sum_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """
    ReduceSum of Zono and ImageZono sets: the exact image of each.

    An ImageZono stands for a (1, C, H, W) tensor; with keepdims the
    result is an ImageZono, without it a flat Zono in the row-major
    order of the remaining axes.
    A flat Zono stands for the tensor of `node.shapes[0]`, in row-major
    order; with no axes the rule sums every entry and needs no shape.
    With noop_with_empty_axes and no axes, the input sets are returned.
    Reads `node.shapes`; reads nothing from `options`.

    Raises:
        UnsupportedError: a flat Zono with named axes and no tracked shape;
            a tracked shape of an ImageZono that is not (1, C, H, W); a layer
            of another reduction.
        ModelError: an axis out of range, or a tracked shape whose sizes
            are not those of the set.
        TypeError: a set that is not a Zono or an ImageZono.
        ValueError: a result that overflows.

    Sound in floating point: the result carries the input's rounding
    radius reduced the same way plus a bound on the rounding of the
    sums, through the zonotope's affine map for a flat Zono and through
    radius_after_linear_map for an ImageZono.
    """
    return reduce_zonos(layer, sets, node, 'ReduceSum')


def reduce_sum_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """
    ReduceSum of Box sets: the exact image of each.

    A flat Box stands for the tensor of `node.shapes[0]`, in row-major
    order; with no axes the rule sums every entry and needs no shape.
    With noop_with_empty_axes and no axes, the input sets are returned.
    Reads `node.shapes`; reads nothing from `options`.

    Raises:
        UnsupportedError: a flat Box with named axes and no tracked shape;
            a layer of another reduction.
        ModelError: an axis out of range, or a tracked shape whose sizes
            are not those of the set.
        TypeError: a set that is not a Box.

    Sound in floating point: every bound is rounded outward, through the
    interval sum of the Box or its affine map.
    """
    return reduce_boxes(layer, sets, node, 'ReduceSum')
