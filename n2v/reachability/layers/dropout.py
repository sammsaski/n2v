"""
Dropout: in evaluation mode the layer returns its input, so every rule here
returns its input sets, the same objects: the image is exact, and each set
keeps its rounding radius and its provenance token.
"""

from typing import List

from n2v.reachability.rule import NodeInputs, RuleOptions


def dropout_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Dropout in evaluation mode of stars or image stars: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def dropout_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Dropout in evaluation mode of zonotopes or image zonotopes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def dropout_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Dropout in evaluation mode of boxes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def dropout_hexatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Dropout in evaluation mode of Hexatopes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def dropout_octatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Dropout in evaluation mode of Octatopes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets
