"""
What the rules of Add, Sub, Mul and Div share.

Each of the four operations takes two operands, entry by entry. The rule
receives the sets of one operand in `sets` and the other operand in
`node.operands[0]`: a list of sets, piece k of it paired with `sets[k]`, or a
constant array. `node.position` is 1 where the constant is the first operand
of the node (c - x). `node.shapes` holds the tracked shape of the tensor of
`sets` and of the other operand, in that order, where both are known.

Broadcasting. A flat set stands for its tensor in row-major order, so the
broadcast of the two operands is read from the tracked shapes. Without them
only a constant of one entry, or of one value per entry, is answered. An
image set stands for the tensor (1, C, H, W).
"""

from typing import Any, List, Optional, Tuple

import numpy as np

from n2v.errors import UnsupportedError
from n2v.reachability.layers._join import same_predicate_system, shared_system
from n2v.reachability.layers._layout import in_stored_order, select_entries
from n2v.reachability.layers._scale_shift import scale_shift
from n2v.reachability.rule import NodeInputs
from n2v.sets import Box, Hexatope, ImplicitStar, Octatope, Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.ns_certificate import _add_dir, _div_dir, _mul_dir


def other_operand(node: NodeInputs) -> Any:
    """The operand of the node beside `sets`: a list of sets or a constant
    array.

    Raises:
        NotImplementedError: The node does not have two operands.
    """
    if len(node.operands) != 1:
        raise NotImplementedError(
            f"an operation of two operands was given {len(node.operands) + 1}")
    return node.operands[0]


def legacy_broadcast_shape(module, first_shape, second_shape) -> Optional[Tuple[int, ...]]:
    """
    The shape the second operand of an opset 6 Add, Sub, Mul or Div takes
    under broadcast=1 with an axis: its own shape placed at that axis of the
    first operand, with ones elsewhere. None for a node without these
    attributes, whose operands broadcast from the last axis.

    Raises:
        NotImplementedError: The node has the attributes and the tensor
            shape of an operand is not known.
    """
    if getattr(module, 'broadcast', None) != 1 or getattr(module, 'axis', None) is None:
        return None
    if first_shape is None or second_shape is None:
        raise NotImplementedError(
            "an opset 6 node with broadcast=1 and an axis needs the tensor shapes of its "
            "operands; give input_shape")
    rank = len(first_shape)
    axis = module.axis + rank if module.axis < 0 else module.axis
    placed = (1,) * axis + tuple(int(d) for d in second_shape)
    return placed + (1,) * (rank - len(placed))


def expand_operands(layer, sets: List, others: List, node: NodeInputs) -> Tuple[List, List]:
    """Two lists of computed sets, each expanded to the broadcast shape of
    the two tensors by an exact selection of entries (for example (1, 3, 6)
    with (1, 3, 1)). Without tracked shapes the lists are returned as they
    are.

    Raises:
        NotImplementedError: An opset 6 node with broadcast=1 and an axis,
            without tracked shapes.
    """
    shape_a, shape_b = node.shapes[:2] if len(node.shapes) >= 2 else (None, None)
    shape_b = legacy_broadcast_shape(layer, shape_a, shape_b) or shape_b
    if shape_a is None or shape_b is None or tuple(shape_a) == tuple(shape_b):
        return sets, others
    out_shape = np.broadcast_shapes(tuple(shape_a), tuple(shape_b))

    def expand(sets_x, shape_x):
        size = int(np.prod(shape_x))
        if int(np.prod(out_shape)) == size and sets_x and sets_x[0].dim == size:
            return sets_x  # same flat order, no expansion needed
        rows = np.broadcast_to(np.arange(size).reshape(shape_x), out_shape).flatten()
        return select_entries(sets_x, rows, size)

    return expand(sets, shape_a), expand(others, shape_b)


def aligned_operands(sets: List, node: NodeInputs) -> List[Any]:
    """Every operand of the node, in the order of the node, brought to the
    broadcast shape of all of them: a list of flat sets, or a constant as a
    flat array of its own type, in tensor order.

    Raises:
        NotImplementedError: The tensor shape of an operand is not tracked.
    """
    operands, shapes = list(node.operands), list(node.shapes[1:])
    if len(node.shapes) != len(operands) + 1:
        raise NotImplementedError(
            "the operands broadcast by their tensor shapes, and one is not tracked; give input_shape")
    operands.insert(node.position, sets)
    shapes.insert(node.position, node.shapes[0])
    out_shape = np.broadcast_shapes(*(tuple(shape) for shape in shapes))
    aligned = []
    for operand, shape in zip(operands, shapes):
        if isinstance(operand, list):
            size = int(np.prod(shape))
            rows = np.broadcast_to(np.arange(size).reshape(shape), out_shape).flatten()
            aligned.append(select_entries(operand, rows, size))
        else:
            aligned.append(np.broadcast_to(np.asarray(operand), out_shape).flatten())
    return aligned


def constant_per_entry(layer, sets: List, node: NodeInputs) -> Tuple[List, np.ndarray]:
    """The constant operand of the node as float64 values that fit the sets:
    one entry, or one value per entry in tensor order. Where the broadcast
    of the two tensors has more entries than the sets, the sets are expanded
    to it by an exact selection of entries.

    Returns:
        The sets and the values.

    Raises:
        NotImplementedError: A constant of several entries against a flat
            set without a tracked shape and of another size; a broadcast
            that adds entries to an image set; an opset 6 node with
            broadcast=1 and an axis whose first operand is the constant, or
            without a tracked shape.
        ValueError: The tracked shape does not have the set's number of
            entries.
    """
    value = np.asarray(other_operand(node)).astype(np.float64)
    in_shape = node.shapes[0] if node.shapes else None
    if node.position == 1:
        if getattr(layer, 'broadcast', None) == 1 and getattr(layer, 'axis', None) is not None:
            raise NotImplementedError(
                "an opset 6 node with broadcast=1 and an axis whose first operand is a constant")
    else:
        placed = legacy_broadcast_shape(layer, in_shape, value.shape)
        if placed is not None:
            value = value.reshape(placed)

    # A (M,) constant against a (1, R, M) tensor repeats across the leading
    # axes. On a flat set this is read from the tracked shape; without one
    # only a constant of one entry, or of the set's size, is answered.
    first = sets[0]
    set_dim = first.dim
    if (value.size != set_dim or (in_shape is not None and value.size != 1)) \
            and not isinstance(first, (ImageStar, ImageZono)):
        if in_shape is not None and int(np.prod(in_shape)) != set_dim:
            raise ValueError(
                f"the tracked shape {tuple(in_shape)} of the input does not have the "
                f"{set_dim} entries of the set")
        if in_shape is not None and value.size != 1:
            out_shape = np.broadcast_shapes(in_shape, value.shape)
            if int(np.prod(out_shape)) != set_dim:
                # A broadcast that adds entries, e.g. (1, 24, 1) + (54,) ->
                # (1, 24, 54): the set is expanded by the broadcast map.
                rows = np.broadcast_to(np.arange(set_dim).reshape(in_shape), out_shape).flatten()
                sets = select_entries(sets, rows, set_dim)
                set_dim = int(np.prod(out_shape))
            value = np.broadcast_to(value, out_shape).flatten().copy()
        elif value.size == 1:
            value = np.full(set_dim, value.item())
        else:
            raise NotImplementedError(
                f"constant of shape {np.shape(value)} against a flat set of {set_dim} entries: "
                f"the tensor shape of the input is not tracked, so the broadcast cannot be read; "
                f"give input_shape")

    # An image set stands for the tensor (1, C, H, W). A constant of more
    # than one entry is broadcast against that shape, as ONNX does, to one
    # value per entry in (C, H, W) order; its number of entries alone does
    # not say which axis it runs along.
    first = sets[0]
    if isinstance(first, (ImageStar, ImageZono)) and value.size != 1:
        image_shape = (1, first.num_channels, first.height, first.width)
        try:
            out_shape = tuple(np.broadcast_shapes(image_shape, value.shape))
        except ValueError:
            out_shape = None
        if out_shape != image_shape:
            raise NotImplementedError(
                f"constant of shape {np.shape(value)} against the image tensor "
                f"{image_shape}: the broadcast "
                + ("is not defined" if out_shape is None else f"gives {out_shape}, which adds entries"))
        value = np.broadcast_to(value, image_shape).reshape(-1).copy()
    return sets, value


def shift_sets(sets: List, bias: np.ndarray) -> List:
    """The sets plus a constant, entry by entry: the exact image.

    A Star or a Zono (image sets included) keeps its predicate system, and
    the rounding of the shifted center goes into the rounding radius. A Box
    takes each end rounded outward. A Hexatope or an Octatope is shifted by
    its own affine map, which bounds its rounding.

    Args:
        sets: The sets.
        bias: The constant, of one entry or of one value per entry in tensor
            order.

    Raises:
        NotImplementedError: A constant of another number of entries than
            the set, or a set type with no rule.
    """
    output_sets = []
    for s in sets:
        if isinstance(s, (Hexatope, Octatope)):
            shift = np.asarray(bias, dtype=np.float64).reshape(-1)
            if shift.size not in (1, s.dim):
                raise NotImplementedError(
                    f"add/sub: constant of size {shift.size} does not broadcast against a "
                    f"{type(s).__name__} of dim {s.dim}")
            output_sets.append(s.affine_map(
                np.eye(s.dim), np.broadcast_to(shift, (s.dim,)).copy()))
        elif isinstance(s, (Star, Zono, ImageStar, ImageZono, ImplicitStar)):
            shift = in_stored_order(s, bias)
            output_sets.append(scale_shift(s, np.ones_like(shift), shift))
        elif isinstance(s, Box):
            column = np.asarray(bias).reshape(-1, 1)
            # Rounded outward, so the Box contains every x + bias.
            output_sets.append(Box(_add_dir(s.lb, column, -1.0), _add_dir(s.ub, column, 1.0)))
        else:
            raise NotImplementedError(f"add/sub not supported for {type(s).__name__}")
    return output_sets


def scale_sets(input_sets: List, scale: np.ndarray,
                          scale_error: Optional[np.ndarray] = None) -> List:
    """
    The sets times a constant, entry by entry (ONNX Mul and Div with a
    constant operand).

    A Star or a Zono (image sets included) keeps its predicate system; its
    center and generators are scaled in float64 and the rounding of that
    computation is added to the rounding radius (scale_shift). A Box takes
    each end from the product that gives it, rounded outward.

    Args:
        input_sets: The sets.
        scale: The constant, of one entry or of one value per entry in
            tensor order.
        scale_error: A bound on |real factor - scale| in the shape of scale,
            for a factor that is not a float64 number itself (the reciprocal
            of a divisor); None for a factor that is exactly scale. Not read
            for a Box.

    Returns:
        One scaled set per input set.

    Raises:
        NotImplementedError: A set type with no rule, or a constant of
            another number of entries than the set.
        ValueError: An entry of the constant or of the result overflows.
    """
    output_sets = []
    for s in input_sets:
        if isinstance(s, (Star, Zono, ImageStar, ImageZono, ImplicitStar)):
            factor = in_stored_order(s, scale)
            es = None if scale_error is None else in_stored_order(s, scale_error)
            output_sets.append(scale_shift(s, factor, np.zeros_like(factor), es))
        elif isinstance(s, Box):
            # Box: handle negative scale by taking min/max
            scale_col = np.asarray(scale, dtype=np.float64).reshape(-1, 1)
            new_lb = np.minimum(_mul_dir(scale_col, s.lb, -1.0),
                                _mul_dir(scale_col, s.ub, -1.0))
            new_ub = np.maximum(_mul_dir(scale_col, s.lb, 1.0),
                                _mul_dir(scale_col, s.ub, 1.0))
            output_sets.append(Box(new_lb, new_ub))
        else:
            raise NotImplementedError(
                f"Mul by constant not supported for {type(s).__name__}"
            )
    return output_sets


def divide_sets(input_sets: List, divisor: np.ndarray) -> List:
    """
    The sets divided by a constant, entry by entry (ONNX Div whose second
    operand is a constant).

    A Box is divided directly, each quotient rounded outward. Another set is
    scaled by the float64 reciprocal of the divisor, and the distance of that
    number from the real reciprocal goes into the rounding radius.

    Args:
        input_sets: The sets.
        divisor: The divisor, of one entry or of one value per entry in
            tensor order.

    Returns:
        One set per input set.

    Raises:
        NotImplementedError: A divisor with a zero entry, or what
            scale_sets refuses.
    """
    divisor = np.asarray(divisor, dtype=np.float64).flatten()
    if np.any(divisor == 0):
        raise NotImplementedError("Div by a constant with a zero entry")
    reciprocal = 1.0 / divisor
    # The real reciprocal and its float64 rounding both lie between the
    # quotient rounded down and the quotient rounded up.
    ones = np.ones_like(divisor)
    reciprocal_error = _add_dir(_div_dir(ones, divisor, 1.0), -_div_dir(ones, divisor, -1.0), 1.0)
    output_sets = []
    for s in input_sets:
        if isinstance(s, Box):
            c = divisor.reshape(-1, 1)
            q_lo = np.minimum(_div_dir(s.lb, c, -1.0), _div_dir(s.ub, c, -1.0))
            q_hi = np.maximum(_div_dir(s.lb, c, 1.0), _div_dir(s.ub, c, 1.0))
            output_sets.append(Box(q_lo, q_hi))
        else:
            output_sets.extend(scale_sets([s], reciprocal, reciprocal_error))
    return output_sets


def negated(s):
    """The set -s. A sign change is exact, so the predicate system and the
    rounding radius stay."""
    if isinstance(s, ImageStar):
        return ImageStar._from_star(negated(s.to_star()), s.height, s.width, s.num_channels)
    if isinstance(s, ImageZono):
        return ImageZono._from_zono(negated(s.to_zono()), s.height, s.width, s.num_channels)
    if isinstance(s, Star):
        return Star._trusted(-s.V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                             rounding_radius=s.rounding_radius)
    return Zono._trusted(-s.center, -s.generators, rounding_radius=s.rounding_radius)


def sum_of_stars(sa: Star, sb: Star) -> Star:
    """
    The sum of two flat stars.

    Two stars that share predicate variables (shared_system) are read over
    one system, where the sum is exact: the two centers and the generators of
    each variable are added. A float64 sum is off its real value by at most
    2**-53 times its own size, so the rounding of row i is at most 2**-53
    times the term magnitude of the result, which goes into the rounding
    radius beside the radii of both operands. Two stars that share none give
    the Minkowski sum over both sets of variables, which holds every sum but
    drops what ties the operands together.
    """
    shared = shared_system(sa, sb)
    if shared is None:
        return sa.minkowski_sum(sb)
    sa, sb = shared
    with np.errstate(over='ignore', invalid='ignore'):
        V = sa.V + sb.V
    if not np.all(np.isfinite(V)):
        raise ValueError("The sum of two stars has an entry that overflows")
    total = Star._trusted(V, sa.C, sa.d, sa.predicate_lb, sa.predicate_ub,
                          rounding_radius=np.zeros(sa.dim))
    magnitude, _ = total._term_magnitude()
    radius = _add_dir(_add_dir(sa.rounding_radius, sb.rounding_radius, 1.0),
                      _mul_dir(magnitude, 2.0 ** -53, 1.0), 1.0)
    return Star._trusted(V, sa.C, sa.d, sa.predicate_lb, sa.predicate_ub,
                         rounding_radius=radius)


def sum_sets(sets: List, others: List, subtract: bool, exact: bool, word: str) -> List:
    """
    The sum or the difference of two lists of computed sets, piece k of the
    one with piece k of the other.

    Two stars that share predicate variables (_join.shared_system: branches
    computed from a common ancestor, or one operand computed from the other)
    are added generator by generator. Two stars that share none, and two
    zonotopes, give the Minkowski sum, which holds every sum and drops what
    ties the operands together. Two Boxes are added end by end, rounded
    outward. The rounding of every float64 sum goes into the rounding radius
    of the result, beside the radii of the operands.

    Args:
        sets: The pieces of the first operand.
        others: The pieces of the second operand, as many.
        subtract: The difference, sets minus others.
        exact: Refuse a pair that is not two stars on one predicate system.
        word: 'Add' or 'Sub', for the refusals.

    Returns:
        One set per pair.

    Raises:
        NotImplementedError: Two set types with no rule for their sum.
        UnsupportedError: With exact, operands that are not two stars on one
            predicate system.
    """
    output_sets = []
    for sa, sb in zip(sets, others):
        sa, sb = coerce_set_types(sa, sb)
        if isinstance(sa, ImplicitStar) and isinstance(sb, ImplicitStar):
            output_sets.append(sa.plus(sb, -1.0 if subtract else 1.0))
            continue
        both = (type(sa), type(sb))
        if not (both in ((Box, Box), (ImageStar, ImageStar), (ImageZono, ImageZono))
                or (isinstance(sa, Star) and isinstance(sb, Star))
                or (isinstance(sa, Zono) and isinstance(sb, Zono))):
            raise NotImplementedError(
                f"Residual {word.lower()} not supported for "
                f"{type(sa).__name__} and {type(sb).__name__}")
        if exact and not (isinstance(sa, (Star, ImageStar)) and isinstance(sb, type(sa))
                          and same_predicate_system(sa, sb)):
            raise UnsupportedError(
                f"The exact method has no rule for the {word} of two sets on different predicate "
                f"systems. Pass layer_methods={{'{word}': 'approx'}}")
        if isinstance(sa, Box) and isinstance(sb, Box):
            if subtract:
                out = Box(_add_dir(sa.lb, -sb.ub, -1.0), _add_dir(sa.ub, -sb.lb, 1.0))
            else:
                out = Box(_add_dir(sa.lb, sb.lb, -1.0), _add_dir(sa.ub, sb.ub, 1.0))
        elif isinstance(sa, ImageStar) and isinstance(sb, ImageStar):
            other = negated(sb) if subtract else sb
            out = ImageStar._from_star(sum_of_stars(sa.to_star(), other.to_star()),
                sa.height, sa.width, sa.num_channels)
        elif isinstance(sa, Star) and isinstance(sb, Star):
            out = sum_of_stars(sa, negated(sb) if subtract else sb)
        elif isinstance(sa, ImageZono) and isinstance(sb, ImageZono):
            other = negated(sb) if subtract else sb
            out = ImageZono._from_zono(sa.to_zono().minkowski_sum(other.to_zono()), 
                sa.height, sa.width, sa.num_channels)
        else:
            out = sa.minkowski_sum(negated(sb) if subtract else sb)
        output_sets.append(out)
    return output_sets


def coerce_set_types(sa: Any, sb: Any) -> Tuple[Any, Any]:
    """
    The two sets of a pair in one form.

    Handles cases where one branch produces an ImageStar/ImageZono and
    the other produces a Star/Zono (e.g., after flatten in one branch).

    Returns:
        Tuple (sa_coerced, sb_coerced) with compatible types.
    """
    # ImageStar + Star -> flatten ImageStar to Star
    if isinstance(sa, ImageStar) and isinstance(sb, Star) and not isinstance(sb, ImageStar):
        return sa.flatten_to_star(), sb
    if isinstance(sb, ImageStar) and isinstance(sa, Star) and not isinstance(sa, ImageStar):
        return sa, sb.flatten_to_star()

    # ImageZono + Zono -> flatten ImageZono in CHW order, like
    # flatten_to_star above (its c/V are stored in HWC order)
    if isinstance(sa, ImageZono) and isinstance(sb, Zono):
        return sa.flatten_to_zono(), sb
    if isinstance(sb, ImageZono) and isinstance(sa, Zono):
        return sa, sb.flatten_to_zono()

    return sa, sb


def refuse_exact_of_two_sets(word: str, what: str) -> None:
    """Refuse the exact method at a node whose two operands are computed
    sets and whose rule holds the image without being it."""
    raise UnsupportedError(
        f"The exact method has no rule for {what} of two computed sets. "
        f"Pass layer_methods={{'{word}': 'approx'}}")


def sum_rule(layer, sets: List, node: NodeInputs, subtract: bool, exact: bool) -> List:
    """The body of every rule of Add and Sub."""
    word = 'Sub' if subtract else 'Add'
    other = other_operand(node)
    if isinstance(other, list):
        sets, other = expand_operands(layer, sets, other, node)
        return sum_sets(sets, other, subtract, exact, word)
    if subtract and node.position == 1:
        # c - x = (-x) + c
        sets, value = constant_per_entry(layer, scale_sets(sets, np.array(-1.0)), node)
        return shift_sets(sets, value)
    sets, value = constant_per_entry(layer, sets, node)
    return shift_sets(sets, -value if subtract else value)
