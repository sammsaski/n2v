"""
Identity: the layer that returns its input.

Every rule returns the input sets, the same objects: the image is exact, and
each set keeps its rounding radius and its provenance token.
"""

from typing import List

from n2v.reachability.rule import NodeInputs, RuleOptions


def identity_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Identity of stars or image stars: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def identity_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Identity of zonotopes or image zonotopes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def identity_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Identity of boxes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def identity_hexatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Identity of Hexatopes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def identity_octatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Identity of Octatopes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets
