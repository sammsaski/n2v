"""
Concat: the tensors of several operands, one behind the other along an axis.

Every entry of the output is one entry of one operand, so no number is
computed and every entry keeps the rounding radius it had. What a rule
returns depends on the predicate systems of the operands. Stars on one
predicate system share their variables, and their concatenation is the exact
image. Stars on different systems are put side by side, each on its own
variables (_join.join_star_systems), and zonotopes and boxes are stacked on
separate generators and bounds: a set that holds the image and drops what
ties the operands together.

The rule receives the pieces of one operand in `sets` and the other operands
in `node.operands`, in the order of the node: a list of sets, piece k of it
paired with `sets[k]`, or a constant array, which takes its entries as a
point. `node.position` is the place of `sets` among the operands. A flat set
stands for its tensor in row-major order: with the tracked shapes in
`node.shapes` (of `sets` first, then of the other operands) any axis is
answered, and without them only the first axis behind the batch axis.
"""

from typing import Any, List

import numpy as np

from n2v.errors import UnsupportedError
from n2v.reachability.layers._join import join_star_systems, same_predicate_system
from n2v.reachability.layers._layout import image_tensor_axis, select_entries
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, ImplicitStar, Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono


def point_set_like(template: Any, const_flat: np.ndarray) -> Any:
    """The one point ``const_flat`` as a flat set of ``template``'s type,
    over no variables of its own.

    Lets ONNX Concat bring a constant operand (e.g. the ViT cls token) into
    the set algebra, so that it occupies its entries. A Star over no
    predicate variables joins every piece of the other operands exactly and
    adds no block; a Zono without generators and a point Box do the same.
    A constant next to an image set is refused: the constant is a tensor in
    (channel, height, width) order and no image set is built from it.
    """
    const_flat = np.asarray(const_flat, dtype=np.float64).reshape(-1)
    if isinstance(template, Star):
        return Star(const_flat.reshape(-1, 1), np.zeros((0, 0)), np.zeros((0, 1)))
    if isinstance(template, Zono):
        return Zono(const_flat.reshape(-1, 1), np.zeros((const_flat.size, 0)))
    if isinstance(template, Box):
        return Box(const_flat.copy(), const_flat.copy())
    if isinstance(template, ImplicitStar):
        return ImplicitStar.combined([], const_flat)
    raise NotImplementedError(
        f"Concat with a constant operand is not supported for set type "
        f"{type(template).__name__}")


def concat_pieces(pieces: List, axis: int, exact: bool = False) -> Any:
    """
    One piece of every operand, concatenated along a stored axis.

    Args:
        pieces: One set per operand, in the order of the node, all of one
            type.
        axis: The stored axis: 0 for flat sets, and 0, 1 or 2 (height,
            width, channel) for image sets.
        exact: Refuse pieces that are not stars on one predicate system. A
            star over no variables (a constant) joins every other exactly.

    Returns:
        The concatenated set.

    Raises:
        NotImplementedError: Pieces of different types, or of a type with no
            rule.
        UnsupportedError: With exact, pieces on different predicate systems.
    """
    first = pieces[0]
    if all(isinstance(s, ImplicitStar) for s in pieces):
        return ImplicitStar.stacked(pieces)
    kinds = sorted({type(s).__name__ for s in pieces})
    if len(kinds) > 1:
        raise NotImplementedError(
            f"Concat of sets of different types ({', '.join(kinds)})")
    if exact:
        varied = [s for s in pieces if s.num_generators > 0]
        if not isinstance(first, (Star, ImageStar)) or not all(
                same_predicate_system(varied[0], s) for s in varied[1:]):
            raise UnsupportedError(
                "The exact method has no rule for the Concat of sets on different predicate "
                "systems. Pass layer_methods={'Concat': 'approx'}")

    if isinstance(first, ImageStar):
        V_list, joint_C, joint_d, pred_lb, pred_ub = join_star_systems(pieces)
        n_cols = V_list[0].shape[1]
        V_imgs = [Vj.reshape(s.V.shape[0], s.V.shape[1], s.V.shape[2], n_cols)
                  for s, Vj in zip(pieces, V_list)]
        V_out = np.concatenate(V_imgs, axis=axis)
        out = ImageStar(V_out, joint_C, joint_d, pred_lb, pred_ub)
        out.rounding_radius = np.concatenate([s.rounding_radius for s in pieces], axis=axis)
        return out

    if isinstance(first, Star):
        V_list, joint_C, joint_d, pred_lb, pred_ub = join_star_systems(pieces)
        out = Star(np.vstack(V_list), joint_C, joint_d, pred_lb, pred_ub)
        out.rounding_radius = np.concatenate([s.rounding_radius for s in pieces])
        return out

    if isinstance(first, ImageZono):
        # Generator columns of different operands cannot be taken for the
        # same noise symbols, so each operand keeps columns of its own.
        total_gen = sum(s.num_generators for s in pieces)
        col_off = 0
        centers = []
        generators = []
        for s in pieces:
            own = np.zeros(s.shape + (total_gen,))
            own[..., col_off:col_off + s.num_generators] = s.generators
            col_off += s.num_generators
            centers.append(s.center)
            generators.append(own)
        out = ImageZono(np.concatenate(centers, axis=axis), np.concatenate(generators, axis=axis))
        out.rounding_radius = np.concatenate([s.rounding_radius for s in pieces], axis=axis)
        return out

    if isinstance(first, Zono):
        gens = [s.generators for s in pieces]
        V_out = np.zeros((sum(g.shape[0] for g in gens), sum(g.shape[1] for g in gens)))
        row_off = col_off = 0
        for g in gens:
            V_out[row_off:row_off + g.shape[0], col_off:col_off + g.shape[1]] = g
            row_off += g.shape[0]
            col_off += g.shape[1]
        out = Zono(np.concatenate([s.center for s in pieces]), V_out)
        out.rounding_radius = np.concatenate([s.rounding_radius for s in pieces])
        return out

    if isinstance(first, Box):
        return Box(np.vstack([s.lb for s in pieces]), np.vstack([s.ub for s in pieces]))

    raise NotImplementedError(f"Concat not supported for {type(first).__name__}")


def _concat(layer, sets: List, node: NodeInputs, exact: bool) -> List:
    operands = list(node.operands)
    operands.insert(node.position, sets)
    # A constant operand takes its entries as a point of the sets' type.
    lists = [operand if isinstance(operand, list)
             else [point_set_like(sets[0], np.asarray(operand, dtype=np.float64).reshape(-1))] * len(sets)
             for operand in operands]

    if isinstance(sets[0], (ImageStar, ImageZono)):
        # The tensor of an image set is (1, C, H, W); the set stores (H, W, C).
        stored_axis = {1: 2, 2: 0, 3: 1}[image_tensor_axis(layer.axis, "Concat")]
        return [concat_pieces([pieces[k] for pieces in lists], stored_axis, exact)
                for k in range(len(sets))]

    # Stacking the operands in order is the concatenation along the outermost
    # axis. With the tensor shapes tracked, the rows are moved to the order of
    # a concatenation along any other axis.
    stacked = [concat_pieces([pieces[k] for pieces in lists], 0, exact) for k in range(len(sets))]
    if node.shapes:
        shapes = list(node.shapes[1:])
        shapes.insert(node.position, node.shapes[0])
        axis = layer.axis % len(shapes[0])
        base = 0
        blocks = []
        for shape in shapes:
            size = int(np.prod(shape))
            blocks.append(np.arange(size).reshape(tuple(shape)) + base)
            base += size
        rows = np.concatenate(blocks, axis=axis).flatten()
        for s in stacked:
            if s.dim != base:
                raise ValueError(
                    f"Concat: the tracked shapes {shapes} hold {base} entries but the stacked "
                    f"set has dim {s.dim}")
        if np.array_equal(rows, np.arange(base)):
            return stacked
        return select_entries(stacked, rows, base)
    if layer.axis not in (0, 1):
        raise NotImplementedError(
            f"Concat along axis {layer.axis} of flat sets: the tensor shapes of its operands are "
            f"not tracked; give input_shape")
    return stacked


def concat_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Concat of stars and image stars on one predicate system: the exact
    image.

    Args:
        layer: The ONNX Concat module; its axis is read.
        sets: The pieces of one operand.
        node: operands holds the other operands in the order of the node,
            each a list of sets paired with sets piece by piece or a
            constant array. position is the place of sets among the
            operands. shapes holds the tracked shapes of every operand's
            tensor, that of sets first, where they are known.
        options: Not read.

    Returns:
        One set per piece of sets.

    Raises:
        UnsupportedError: Operands on different predicate systems.
        NotImplementedError: Operands of different types; the batch axis of
            an image set; an inner axis of flat sets without tracked shapes.
        ValueError: The tracked shapes do not hold the entries of the sets.
    """
    return _concat(layer, sets, node, exact=True)


def concat_star_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Concat of stars and image stars: a set that holds the image. Operands
    on one predicate system share their variables, which is exact. Operands
    on different systems stand side by side on their own variables. Arguments
    as in concat_star_exact."""
    return _concat(layer, sets, node, exact=False)


def concat_zono_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Concat of zonotopes and image zonotopes: a set that holds the image,
    every operand on generators of its own. Arguments as in
    concat_star_exact."""
    return _concat(layer, sets, node, exact=False)


def concat_box_approx(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """Concat of boxes: the box of the stacked bounds, which holds the image.
    Arguments as in concat_star_exact."""
    return _concat(layer, sets, node, exact=False)
