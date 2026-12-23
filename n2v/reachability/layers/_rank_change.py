"""What the rules of Squeeze and Unsqueeze share."""

from typing import List


def flat_sets_unchanged(sets: List, image_type: type) -> List:
    """The input sets as they are, after a check that none of them is an
    image set of the given type.

    Raises:
        NotImplementedError: One of the sets is of the image type.
    """
    for s in sets:
        if isinstance(s, image_type):
            raise NotImplementedError(
                f"Squeeze/Unsqueeze on a spatial {image_type.__name__} needs tensor-shape "
                "tracking (its H,W,C metadata cannot encode the rank change); "
                "flatten before the squeeze."
            )
    return sets
