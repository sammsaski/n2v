"""
Negation: the image of a set under x -> -x.

The map is linear, so every rule here is exact. Multiplying by -1 is exact in
floating point too: no rule rounds, and each result carries the input's
rounding radius unchanged. A star keeps its provenance token, since its
predicate system is the same.
"""

from typing import List

import numpy as np

from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono


def neg_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Negation of stars and image stars: the center and every generator
    change sign; the predicate system, the rounding radius and the token
    stay.

    Args:
        layer: Not read.
        sets: The input stars or image stars.
        node: Not read.
        options: Not read.

    Returns:
        One output set per input set, of the same type.
    """
    output = []
    for s in sets:
        if isinstance(s, ImageStar):
            output.append(ImageStar._trusted(
                -s.V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                rounding_radius=s.rounding_radius, token=s.token))
        else:
            output.append(Star._trusted(
                -s.V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                rounding_radius=s.rounding_radius, token=s.token))
    return output


def neg_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Negation of zonotopes and image zonotopes: the center and every
    generator change sign; the rounding radius stays.

    Args:
        layer: Not read.
        sets: The input zonotopes or image zonotopes.
        node: Not read.
        options: Not read.

    Returns:
        One output set per input set, of the same type.
    """
    output = []
    for s in sets:
        if isinstance(s, ImageZono):
            output.append(ImageZono._trusted(
                -s.c, -s.V, s.height, s.width, s.num_channels,
                rounding_radius=s.rounding_radius))
        else:
            output.append(Zono._trusted(-s.c, -s.V, rounding_radius=s.rounding_radius))
    return output


def neg_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Negation of boxes: the bounds change sign and trade places.

    Args:
        layer: Not read.
        sets: The input boxes.
        node: Not read.
        options: Not read.

    Returns:
        One box per input box.
    """
    return [Box._trusted(-s.ub, -s.lb) for s in sets]


def neg_hexatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Negation of Hexatopes: the affine map with the matrix -I, which keeps
    the rounding radius (a row of -I selects one entry and rounds nothing).

    Args:
        layer: Not read.
        sets: The input Hexatopes.
        node: Not read.
        options: Not read.

    Returns:
        One Hexatope per input Hexatope.
    """
    return [s.affine_map(-np.eye(s.dim)) for s in sets]


def neg_octatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Negation of Octatopes: the affine map with the matrix -I, which keeps
    the rounding radius (a row of -I selects one entry and rounds nothing).

    Args:
        layer: Not read.
        sets: The input Octatopes.
        node: Not read.
        options: Not read.

    Returns:
        One Octatope per input Octatope.
    """
    return [s.affine_map(-np.eye(s.dim)) for s in sets]
