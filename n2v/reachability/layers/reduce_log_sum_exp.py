"""
ReduceLogSumExp: the rules of the ONNX ReduceLogSumExp node.

ReduceLogSumExp over axes of size 1 returns its input, and only that case is
answered: every rule returns its input set unchanged in value, the exact
image. Every other axis is refused.

What the rules share, and why their results are sound in floating point,
is in n2v.reachability.layers._reduce.
"""

from typing import List

from n2v.reachability.layers._reduce import reduce_boxes, reduce_stars, reduce_zonos
from n2v.reachability.rule import NodeInputs, RuleOptions


def reduce_log_sum_exp_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """
    ReduceLogSumExp of Star and ImageStar sets over axes of size 1,
    where it returns its input: the exact image.

    An ImageStar reduced over axes of size 1 gives the same values: an
    ImageStar with keepdims, without it a flat Star in the row-major
    order of the remaining axes.
    A flat Star whose reduced axes in `node.shapes[0]` all have size 1
    is returned itself. Reads `node.shapes`; reads nothing from `options`.

    Raises:
        UnsupportedError: an axis whose size is not 1; a flat Star without
            a tracked shape; a tracked shape of an ImageStar that is not
            (1, C, H, W); a layer of another reduction.
        ModelError: an axis out of range, or a tracked shape whose sizes
            are not those of the set.
        TypeError: a set that is not a Star or an ImageStar.

    Sound in floating point: a reduction of one element is that element,
    with no rounding, and the result keeps the input's rounding radius
    entry by entry.
    """
    return reduce_stars(layer, sets, node, 'ReduceLogSumExp')


def reduce_log_sum_exp_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """
    ReduceLogSumExp of Zono and ImageZono sets over axes of size 1,
    where it returns its input: the exact image.

    An ImageZono reduced over axes of size 1 gives the same values: an
    ImageZono with keepdims, without it a flat Zono in the row-major
    order of the remaining axes.
    A flat Zono whose reduced axes in `node.shapes[0]` all have size 1
    is returned itself. Reads `node.shapes`; reads nothing from `options`.

    Raises:
        UnsupportedError: an axis whose size is not 1; a flat Zono without
            a tracked shape; a tracked shape of an ImageZono that is not
            (1, C, H, W); a layer of another reduction.
        ModelError: an axis out of range, or a tracked shape whose sizes
            are not those of the set.
        TypeError: a set that is not a Zono or an ImageZono.

    Sound in floating point: a reduction of one element is that element,
    with no rounding, and the result keeps the input's rounding radius
    entry by entry.
    """
    return reduce_zonos(layer, sets, node, 'ReduceLogSumExp')


def reduce_log_sum_exp_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """
    ReduceLogSumExp of Box sets over axes of size 1,
    where it returns its input: the exact image.

    A flat Box whose reduced axes in `node.shapes[0]` all have size 1
    is returned itself. Reads `node.shapes`; reads nothing from `options`.

    Raises:
        UnsupportedError: an axis whose size is not 1; a flat Box without
            a tracked shape; a layer of another reduction.
        ModelError: an axis out of range, or a tracked shape whose sizes
            are not those of the set.
        TypeError: a set that is not a Box.

    Sound in floating point: a reduction of one element is that element,
    with no rounding.
    """
    return reduce_boxes(layer, sets, node, 'ReduceLogSumExp')
