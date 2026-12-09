"""
Unsqueeze: insert axes of size 1.

The order of the entries of the tensor does not change, so a flat set is
returned as it is, the same object: the image is exact, and the set keeps its
rounding radius and its provenance token. An image set stores a height, a
width and a number of channels, which cannot say which axis the operation
inserted; a later operation that reads them would pick the wrong axis. An
image set is therefore refused.
"""

from typing import List

from n2v.reachability.layers._rank_change import flat_sets_unchanged
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono


def unsqueeze_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Unsqueeze of stars: a flat star is returned as it is, and an image star is refused.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.

    Raises:
        NotImplementedError: One of the sets is an ImageStar.
    """
    return flat_sets_unchanged(sets, ImageStar)


def unsqueeze_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Unsqueeze of zonotopes: a flat zonotope is returned as it is, and an image zonotope is refused.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.

    Raises:
        NotImplementedError: One of the sets is an ImageZono.
    """
    return flat_sets_unchanged(sets, ImageZono)


def unsqueeze_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Unsqueeze of boxes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def unsqueeze_hexatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Unsqueeze of Hexatopes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets


def unsqueeze_octatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Unsqueeze of Octatopes: the sets are returned as they are.

    Args:
        layer: Not read.
        sets: The input sets.
        node: Not read.
        options: Not read.

    Returns:
        The input sets, the same objects.
    """
    return sets
