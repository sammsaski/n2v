"""
Transpose: the entries of a tensor in another order of its axes.

Every entry of the output is one entry of the input, so every rule here moves
the rows of the center and of the generators, and the entries of the rounding
radius with them, and leaves the predicate system as it is: the rules are
exact, and they do no arithmetic, so the result holds the exact image of the
exact input whenever the input held the exact input.

An image set carries its shape, so every permutation that keeps the batch
axis in front is answered. A flat set carries none: it is answered from the
tracked shape of its node's input (node.shapes[0]), and refused without one,
since neither the rank of the tensor nor the length of its first axis is
known then. A flat set of dimension 0 has no entries to reorder and is
answered without a shape.
"""

from typing import List

import numpy as np

from n2v.errors import UnsupportedError
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, ImplicitStar, Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono


def _image_perm(layer, rank: int = 4) -> List[int]:
    """The permutation of the layer; the reverse of all axes when it names
    none, as ONNX defines."""
    perm = layer.perm
    if perm is None:
        perm = list(range(rank))[::-1]
    return [int(p) for p in perm]


def _flat_order(layer, node: NodeInputs, s) -> np.ndarray:
    """The order of the entries of a flat set after the transpose: entry k of
    the output is entry order[k] of the input.

    Raises:
        UnsupportedError: No shape of the input is tracked and the set has
            entries, or the perm is not a permutation of the axes of the
            tracked shape.
        ValueError: The tracked shape does not have the set's number of
            entries.
    """
    if not node.shapes:
        if s.dim == 0:
            return np.arange(0)
        raise UnsupportedError(
            f"Transpose with perm={layer.perm} of a flat {type(s).__name__} needs the "
            f"tracked shape of its input: without it, the rank of the tensor and the "
            f"length of its first axis are unknown")
    shape = tuple(int(n) for n in node.shapes[0])
    rank = len(shape)
    if layer.perm is None:
        perm = list(range(rank))[::-1]
    else:
        perm = [int(p) for p in layer.perm]
        # onnxruntime rejects any other perm, a negative axis included.
        if sorted(perm) != list(range(rank)):
            raise UnsupportedError(
                f"Transpose with perm={layer.perm} on a tensor of shape {shape}: the "
                f"perm is not a permutation of the axes 0 to {rank - 1} of the tensor")
    if int(np.prod(shape)) != s.dim:
        raise ValueError(
            f"The tracked shape {shape} of the Transpose input has {int(np.prod(shape))} "
            f"entries; the {type(s).__name__} has {s.dim}")
    return np.transpose(np.arange(s.dim).reshape(shape), perm).reshape(-1)


def transpose_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Transpose of stars and image stars: the exact image.

    The rows of the basis and the entries of the rounding radius move
    together; the constraint rows and the predicate bounds stay.
    The rule does no arithmetic, so the result carries the input's radius,
    moved, and holds every point the input held.

    Args:
        layer: The ONNX Transpose module; its perm is read.
        sets: The input stars or image stars.
        node: For a flat star, shapes[0] is the tracked shape of the input
            tensor. Not read for an image star.
        options: Not read.

    Returns:
        One output set per input set, of the same type.

    Raises:
        NotImplementedError: An image star with a perm that is not of rank 4
            or that moves the batch axis.
        UnsupportedError: A flat star with entries and no tracked shape, or
            with a perm that is not a permutation of the axes of the tracked
            shape.
        ValueError: The tracked shape does not have the star's number of
            entries.
    """
    output_sets = []
    for s in sets:
        if isinstance(s, ImageStar):
            perm = _image_perm(layer)
            if len(perm) != 4 or perm[0] != 0:
                raise NotImplementedError(
                    f"ImageStar transpose requires a batch-preserving "
                    f"rank-4 perm, got {perm}"
                )
            spatial = [p - 1 for p in perm[1:]]   # over (C, H, W)
            V_chw = np.transpose(s.V, (2, 0, 1, 3))
            V_hwc = np.transpose(np.transpose(V_chw, spatial + [3]), (1, 2, 0, 3))
            radius_chw = np.transpose(s.rounding_radius, (2, 0, 1))
            radius_hwc = np.transpose(np.transpose(radius_chw, spatial), (1, 2, 0))
            output_sets.append(ImageStar._trusted(
                np.ascontiguousarray(V_hwc), s.C, s.d, s.predicate_lb, s.predicate_ub,
                rounding_radius=np.ascontiguousarray(radius_hwc)))
        elif isinstance(s, ImplicitStar):
            output_sets.append(s.selected(_flat_order(layer, node, s)))
        else:
            order = _flat_order(layer, node, s)
            output_sets.append(Star._trusted(
                s.V[order], s.C, s.d, s.predicate_lb, s.predicate_ub,
                rounding_radius=s.rounding_radius[order]))
    return output_sets


def transpose_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Transpose of zonotopes and image zonotopes: the exact image.

    The rows of the center and of the generators and the entries of the
    rounding radius move together. The rule does no arithmetic, so the result
    carries the input's radius, moved, and holds every point the input held.

    Args:
        layer: The ONNX Transpose module; its perm is read.
        sets: The input zonotopes or image zonotopes.
        node: For a flat zonotope, shapes[0] is the tracked shape of the
            input tensor. Not read for an image zonotope.
        options: Not read.

    Returns:
        One output set per input set, of the same type.

    Raises:
        NotImplementedError: An image zonotope with a perm that is not of
            rank 4 or that moves the batch axis.
        UnsupportedError: A flat zonotope with entries and no tracked shape,
            or with a perm that is not a permutation of the axes of the
            tracked shape.
        ValueError: The tracked shape does not have the zonotope's number of
            entries.
    """
    output_sets = []
    for s in sets:
        if isinstance(s, ImageZono):
            perm = _image_perm(layer)
            if len(perm) != 4 or perm[0] != 0:
                raise NotImplementedError(
                    f"ImageZono transpose requires a batch-preserving "
                    f"rank-4 perm, got {perm}"
                )
            spatial = [p - 1 for p in perm[1:]]
            h, w, c = s.height, s.width, s.num_channels
            # The new place of each row, found by sending the row numbers
            # through the same permutation as the data.
            idx = np.arange(h * w * c).reshape(h, w, c)      # stored as H, W, C
            idx_chw = np.transpose(idx, (2, 0, 1))
            idx_t = np.transpose(idx_chw, spatial)
            c_new, h_new, w_new = idx_t.shape
            rows = np.transpose(idx_t, (1, 2, 0)).flatten()  # the new H, W, C order
            radius = s.rounding_radius.reshape(-1)[rows].reshape(h_new, w_new, c_new)
            flat = s.to_zono()
            output_sets.append(ImageZono._trusted(
                flat.center[rows], flat.generators[rows, :], h_new, w_new, c_new,
                rounding_radius=radius))
        else:
            order = _flat_order(layer, node, s)
            output_sets.append(Zono._trusted(
                s.center[order], s.generators[order], rounding_radius=s.rounding_radius[order]))
    return output_sets


def transpose_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Transpose of boxes: the exact image.

    The lower and the upper bounds move together; no number is computed.

    Args:
        layer: The ONNX Transpose module; its perm is read.
        sets: The input boxes.
        node: shapes[0] is the tracked shape of the input tensor.
        options: Not read.

    Returns:
        One box per input box.

    Raises:
        UnsupportedError: A box with entries and no tracked shape, or a perm
            that is not a permutation of the axes of the tracked shape.
        ValueError: The tracked shape does not have the box's number of
            entries.
    """
    output_sets = []
    for s in sets:
        order = _flat_order(layer, node, s)
        output_sets.append(Box._trusted(s.lb[order], s.ub[order]))
    return output_sets
