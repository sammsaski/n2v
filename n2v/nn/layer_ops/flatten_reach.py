"""
Flatten layer reachability operations.

torch flattens a tensor without moving its entries: the output holds them in
the row-major order of the input, for every legal pair of axes. The axes
change only the shape of the output, which no rule keeps: the result is
always flat. An image set stands for the tensor (1, C, H, W) and stores its
entries in (height, width, channel) order, so its Flatten is the flat set of
its entries in (channel, height, width) order (ImageStar.flatten_to_star,
ImageZono.flatten_to_zono; ImageStar.to_star keeps the stored order
instead). A flat set is already in the tensor's order and is returned as it
is. The axes are read only to refuse those that do not fit the image's
tensor.

No rule computes anything: the result moves the entries of its input, the
rounding radius moves with them, and a star keeps its predicate.
"""

import torch.nn as nn
from typing import List
from onnx2torch.node_converters.flatten import OnnxFlatten

from n2v.errors import UnsupportedError
from n2v.sets import Star, Zono, Box, ImageStar, ImageZono, Hexatope, Octatope
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.utils import onnx_modules


def _torch_flatten_takes(start: int, end: int, rank: int) -> bool:
    """Whether torch flattens a tensor of this rank from axis start to axis
    end: both axes in [-rank, rank - 1], and the start axis not after the end
    axis once a negative axis counts from the end."""
    if not (-rank <= start < rank and -rank <= end < rank):
        return False
    return start % rank <= end % rank


def _check_axes(layer, image) -> None:
    """Refuse a Flatten whose axes do not fit the tensor of an image set.

    An image set stands for the tensor (1, C, H, W), or for (C, H, W) in a
    model without a batch axis; a pair of axes that torch takes on either
    tensor is answered. The axis of the ONNX node may lie in [-4, 4] for a
    rank-4 tensor, as ONNX defines it, which holds the range of a rank-3
    tensor. A layer of another class is not checked.

    Raises:
        UnsupportedError: The axes fit neither tensor.
    """
    if isinstance(layer, (OnnxFlatten, onnx_modules.OnnxFlatten)):
        if -4 <= layer.axis <= 4:
            return
        problem = f"axis={layer.axis} is outside [-4, 4]"
    elif isinstance(layer, nn.Flatten):
        start, end = layer.start_dim, layer.end_dim
        if _torch_flatten_takes(start, end, 4) or _torch_flatten_takes(start, end, 3):
            return
        if not -4 <= start <= 3:
            problem = f"start_dim={start} is outside [-4, 3]"
        elif not -4 <= end <= 3:
            problem = f"end_dim={end} is outside [-4, 3]"
        else:
            problem = f"start_dim={start} comes after end_dim={end}"
    else:
        return
    c, h, w = image.num_channels, image.height, image.width
    raise UnsupportedError(
        f"{layer!r} cannot flatten an image set: {problem} for the tensor "
        f"(1, {c}, {h}, {w}) that the set stands for, and the axes do not fit "
        f"({c}, {h}, {w}) either.")


def _refuse_image_sets(rule: str, sets, own=None) -> None:
    """Refuse an image set of a class the rule does not take: any image set
    that is not an instance of `own`, every image set when `own` is None."""
    for s in sets:
        if isinstance(s, (ImageStar, ImageZono)) and not (own is not None and isinstance(s, own)):
            name = type(s).__name__
            raise UnsupportedError(
                f"{rule} does not take an {name}; reach_layer hands an {name} "
                f"to the Flatten rule of its own class.")


def flatten_star_exact(layer: nn.Flatten, sets: List[Star], node: NodeInputs,
                       options: RuleOptions) -> List[Star]:
    """
    The exact Flatten of stars.

    An ImageStar becomes the flat Star of its entries in (channel, height,
    width) order, the order of torch's flatten of the tensor it stands for;
    a flat set comes back as the same object. A star with an unbounded or
    empty predicate is flattened like any other.

    Args:
        layer: The Flatten layer (nn.Flatten or OnnxFlatten), or None. Its
            axes are read only to refuse those that do not fit the
            tensor of an ImageStar.
        sets: Stars and ImageStars.
        node: Not read.
        options: Not read.

    Returns:
        A new list with one flat set per input set, in input order.

    Raises:
        UnsupportedError: The axes fit no tensor that an ImageStar stands
            for, or the list holds an ImageZono (flatten_zono_exact takes
            it).

    Sound in floating point: the entries, the predicate and the rounding
    radius are moved, never computed.
    """
    _refuse_image_sets('flatten_star_exact', sets, own=ImageStar)
    output_stars = []

    for star in sets:
        if isinstance(star, ImageStar):
            _check_axes(layer, star)
            output_star = star.flatten_to_star()
        else:
            # A flat set is already in the tensor's order.
            output_star = star

        output_stars.append(output_star)

    return output_stars


def flatten_zono_exact(layer: nn.Flatten, sets: List[Zono], node: NodeInputs,
                       options: RuleOptions) -> List[Zono]:
    """
    The exact Flatten of zonotopes.

    An ImageZono becomes the flat Zono of its entries in (channel, height,
    width) order, the order of torch's flatten of the tensor it stands for;
    a flat set comes back as the same object.

    Args:
        layer: The Flatten layer (nn.Flatten or OnnxFlatten), or None. Its
            axes are read only to refuse those that do not fit the
            tensor of an ImageZono.
        sets: Zonos and ImageZonos.
        node: Not read.
        options: Not read.

    Returns:
        A new list with one flat set per input set, in input order.

    Raises:
        UnsupportedError: The axes fit no tensor that an ImageZono stands
            for, or the list holds an ImageStar (flatten_star_exact takes
            it).

    Sound in floating point: the center, the generators and the rounding
    radius are moved, never computed.
    """
    _refuse_image_sets('flatten_zono_exact', sets, own=ImageZono)
    output_zonos = []

    for zono in sets:
        if isinstance(zono, ImageZono):
            _check_axes(layer, zono)
            output_zono = zono.flatten_to_zono()
        else:
            output_zono = zono

        output_zonos.append(output_zono)

    return output_zonos


def flatten_box_exact(layer: nn.Flatten, sets: List[Box], node: NodeInputs,
                      options: RuleOptions) -> List[Box]:
    """
    The exact Flatten of boxes: a box is flat, so its Flatten is the box.

    Args:
        layer: Not read.
        sets: Boxes.
        node: Not read.
        options: Not read.

    Returns:
        The input list itself.

    Raises:
        UnsupportedError: The list holds an image set (the rule of its own
            class takes it).

    Sound in floating point: nothing is computed.
    """
    _refuse_image_sets('flatten_box_exact', sets)
    return sets


def flatten_hexatope_exact(layer: nn.Flatten, sets: List[Hexatope], node: NodeInputs,
                           options: RuleOptions) -> List[Hexatope]:
    """
    The exact Flatten of hexatopes: a hexatope is flat, so its Flatten is the
    hexatope.

    Args:
        layer: Not read.
        sets: Hexatopes.
        node: Not read.
        options: Not read.

    Returns:
        The input list itself.

    Raises:
        UnsupportedError: The list holds an image set (the rule of its own
            class takes it).

    Sound in floating point: nothing is computed; each set keeps its
    rounding radius.
    """
    _refuse_image_sets('flatten_hexatope_exact', sets)
    return sets


def flatten_octatope_exact(layer: nn.Flatten, sets: List[Octatope], node: NodeInputs,
                           options: RuleOptions) -> List[Octatope]:
    """
    The exact Flatten of octatopes: an octatope is flat, so its Flatten is
    the octatope.

    Args:
        layer: Not read.
        sets: Octatopes.
        node: Not read.
        options: Not read.

    Returns:
        The input list itself.

    Raises:
        UnsupportedError: The list holds an image set (the rule of its own
            class takes it).

    Sound in floating point: nothing is computed; each set keeps its
    rounding radius.
    """
    _refuse_image_sets('flatten_octatope_exact', sets)
    return sets
