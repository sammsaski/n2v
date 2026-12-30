"""MatMul: the matrix product of two operands.

The product with a constant matrix (x @ W or W @ x) is an affine map of the
set, the exact image for a Star, a Zono, a Hexatope and an Octatope. The
constant is `node.operands[0]`, and `node.position` is 1 where it is the
first operand of the node. A flat set stands for its tensor in row-major
order: with the tracked shape `node.shapes[0]`, W is applied to every matrix
of the leading axes. W may also hold one matrix per index of leading axes of
its own, as the queries of a decoder that do not depend on the input, split
into heads.

The product of two sets, `scale * (left @ right)` where both operands depend
on the input, as the products Q @ K^T and A @ V of an attention block, is
not an affine map, so no rule returns its exact image. Each approx rule reads the interval of every entry of both operands,
multiplies the two boxes with an interval matrix product in midpoint and
radius form, and returns the result as a box. The result holds
`scale * (x @ y)` for every member x of the left operand and every member y
of the right one, taken as independent: whatever ties the two operands
together is dropped, so the result can be much wider than the image, but it
misses no point of it.

The operands come as two lists of sets of one class, paired index by index,
with the shape of each operand's tensor; the entries of a flat set are its
tensor in row-major order. The product follows `numpy.matmul`: the last two
axes are the matrix axes and the leading axes broadcast.

Floating point. The arithmetic is float64 with round to nearest and gradual
underflow (the assumptions of `n2v.utils.ns_certificate`). The midpoint and
the radius of each operand interval are rounded so that the interval is held
exactly, each end of the product moves outward by a bound on the rounding of
its sums (`rounded_sum_error`), and the scale is applied with outward
rounding. The operand intervals hold each operand's rounding radius, so the
result holds the product of the exact sets, and a resulting Star or Zono has
the radius 0.
"""

from typing import List, Sequence, Tuple

import numpy as np

from n2v.errors import UnsupportedError
from n2v.reachability.layers._band import product_band
from n2v.reachability.layers._scale_shift import scale_shift
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.sets._rounding import widened
from n2v.utils.lpsolver import _bound_lp_solver, _outward_lp_ranges
from n2v.utils.ns_certificate import _add_dir, _mul_dir, rounded_sum_error


def _as_flat(lb: np.ndarray, ub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lb, ub) as 1-D float64 arrays regardless of (n,) vs (n, 1)."""
    return (np.asarray(lb, dtype=np.float64).reshape(-1),
            np.asarray(ub, dtype=np.float64).reshape(-1))


def _star_bounds(star, bounds: str, lp_solver: str):
    """The interval of every entry of a star, as two flat arrays that hold
    the exact set the star was computed for. 'estimate' is the interval
    estimate over the predicate box, rounded outward; a star without a
    predicate box gives the padded LP bounds that it computes after making
    its box finite, infinite where it cannot. 'lp' is one pair of LPs per
    entry over the whole predicate system, solved on HiGHS and padded
    outward. Any other word raises ValueError."""
    if bounds == "lp":
        lo, hi = star._stored_ranges(lp_solver=_bound_lp_solver(lp_solver))
        lo, hi = _outward_lp_ranges(lo, hi, star.V)
    elif bounds == "estimate":
        lo, hi = star._stored_estimate()
    else:
        raise ValueError(f"unknown bounds mode {bounds!r}")
    # Both queries bound the stored star; the radius makes them bounds of
    # the exact set that the star was computed for.
    return widened(lo, hi, star.rounding_radius)


def _interval_matmul(
    al: np.ndarray, au: np.ndarray, bl: np.ndarray, bu: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sound interval matmul ``C = A @ B`` (Rump midpoint--radius form).

    For ``A in [al, au]``, ``B in [bl, bu]`` (batched over leading axes):

        Am = (al+au)/2,  Ar = (au-al)/2,   Bm, Br likewise
        Cm = Am @ Bm
        Cr = |Am| @ Br + Ar @ |Bm| + Ar @ Br
        C  in [Cm - Cr, Cm + Cr]

    Soundness: each product term's deviation from ``Am*Bm`` is bounded by
    ``|Am|*Br + Ar*|Bm| + Ar*Br``; summing over the contraction index gives
    ``Cr``. The enclosure therefore contains every ``A@B`` with ``A in [al,au]``,
    ``B in [bl,bu]``. Shapes follow ``np.matmul`` broadcasting.

    The computation is round-to-nearest float64, made rigorous against exact
    arithmetic: the radii are rounded up so that ``[Am - Ar, Am + Ar]``
    contains ``[al, au]`` exactly, and the result moves outward by a bound on
    the rounding of the matmuls: `rounded_sum_error` of the magnitude
    |Am| @ |Bm| + Cr, with k products and k + 2 terms for a contraction of
    length k.
    Infinite or overflowing entries make the affected bounds infinite.
    """
    al, au, bl, bu = (np.asarray(x, dtype=np.float64) for x in (al, au, bl, bu))
    k = al.shape[-1]
    with np.errstate(over='ignore', invalid='ignore'):
        am = 0.5 * (al + au)
        ar = np.maximum(_add_dir(au, -am, 1.0), _add_dir(am, -al, 1.0))
        bm = 0.5 * (bl + bu)
        br = np.maximum(_add_dir(bu, -bm, 1.0), _add_dir(bm, -bl, 1.0))
        cm = am @ bm
        cr = np.abs(am) @ br + ar @ np.abs(bm) + ar @ br
        cr = cr + rounded_sum_error(np.abs(am) @ np.abs(bm) + cr, k, k + 2)
        lo, hi = cm - cr, cm + cr
    # A NaN (an infinite midpoint or radius) leaves only the infinite bound.
    return (np.where(np.isnan(lo), -np.inf, lo),
            np.where(np.isnan(hi), np.inf, hi))


def _scaled_bounds(
    cl: np.ndarray, cu: np.ndarray, scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Multiply an interval by a (possibly negative) scalar, sign-safe and
    rounded outward."""
    return (np.minimum(_mul_dir(scale, cl, -1.0), _mul_dir(scale, cu, -1.0)),
            np.maximum(_mul_dir(scale, cl, 1.0), _mul_dir(scale, cu, 1.0)))


def _check_shapes(dim: int, shape: Sequence[int], which: str) -> Tuple[int, ...]:
    shape = tuple(int(s) for s in shape)
    if int(np.prod(shape)) != dim:
        raise ValueError(
            f"{which} shape {shape} (prod={int(np.prod(shape))}) does not match "
            f"set dim {dim}")
    if len(shape) < 2:
        raise UnsupportedError(
            f"MatMul of two sets has no rule for a {which} operand of shape {shape}. "
            f"Give both operands two or more axes")
    return shape


def _concretize_bounds(
    left_lb, left_ub, right_lb, right_ub,
    left_shape, right_shape, scale,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shared core: interval matmul of two operand boxes -> flat output box."""
    al = left_lb.reshape(left_shape)
    au = left_ub.reshape(left_shape)
    bl = right_lb.reshape(right_shape)
    bu = right_ub.reshape(right_shape)
    cl, cu = _interval_matmul(al, au, bl, bu)
    cl, cu = _scaled_bounds(cl, cu, scale)
    return cl.reshape(-1), cu.reshape(-1)


def _reject_unimplemented_mode(mode: str) -> None:
    if mode == "mccormick":
        raise NotImplementedError(
            "bilinear_matmul mode='mccormick' (a product that keeps the "
            "variables of the operands) has no rule yet; use mode='concretize'")
    if mode != "concretize":
        raise ValueError(f"unknown bilinear_matmul mode {mode!r}")


def _operand_shapes(node: NodeInputs) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """The tensor shapes of the left and the right operand of a product of
    two sets.

    Raises:
        NotImplementedError: The shapes are not tracked.
    """
    if len(node.shapes) < 2:
        raise NotImplementedError(
            "MatMul of two computed sets: the tensor shapes of its operands are not tracked; "
            "give input_shape")
    return node.shapes[0], node.shapes[1]


def _map_of_stacked_matrices(weight: np.ndarray, constant_first: bool,
                             in_shape: Sequence[int]) -> np.ndarray:
    """The matrix A with `y.ravel() = A @ x.ravel()` for `y = weight @ x`, or
    `y = x @ weight`, as numpy.matmul defines it: the leading axes of weight
    (..., M, K) and of x broadcast. A holds entries of weight and zeros only,
    so it is exact.

    Args:
        weight: The constant, three axes or more.
        constant_first: The constant is the first operand.
        in_shape: The tensor shape of x.

    Raises:
        ValueError: The matrix axes or the leading axes do not fit.
    """
    # A 1-D x is one column on the right and one row on the left.
    if len(in_shape) == 1:
        in_shape = (in_shape[0], 1) if constant_first else (1, in_shape[0])
    lead, (rows, cols) = tuple(in_shape[:-2]), in_shape[-2:]
    inner = weight.shape[-1] if constant_first else weight.shape[-2]
    if inner != (rows if constant_first else cols):
        raise ValueError(
            f"MatMul shape mismatch: constant {weight.shape} as the "
            f"{'first' if constant_first else 'second'} operand vs data {tuple(in_shape)}")
    joint = np.broadcast_shapes(weight.shape[:-2], lead)
    matrices = np.broadcast_to(weight, joint + weight.shape[-2:]).reshape(-1, *weight.shape[-2:])
    # The matrix of x that each output matrix reads.
    read = np.broadcast_to(np.arange(int(np.prod(lead))).reshape(lead), joint).reshape(-1)
    # W (M, K) @ x (K, N) is kron(W, I_N) on the row-major entries, and
    # x (R, K) @ W (K, M) is kron(I_R, W^T).
    blocks = [np.kron(W, np.eye(cols)) if constant_first else np.kron(np.eye(rows), W.T)
              for W in matrices]
    height, width = blocks[0].shape
    A = np.zeros((height * len(blocks), width * int(np.prod(lead))))
    for i, (block, j) in enumerate(zip(blocks, read)):
        A[i * height:(i + 1) * height, j * width:(j + 1) * width] = block
    return A


def _matmul_by_constant(sets: List, node: NodeInputs) -> List:
    """The sets times the constant matrix of the node, each by its own
    affine map, which bounds its rounding.

    Raises:
        NotImplementedError: Without a tracked shape: a constant with one
            matrix per leading index, and W @ x on a set that is not one
            column of W's size.
        ValueError: The tracked shape does not have the set's number of
            entries, or does not fit the constant.
    """
    weight = np.asarray(node.operands[0]).astype(np.float64)
    constant_first = node.position == 1
    in_shape = node.shapes[0] if node.shapes else None

    # A 1-D operand contracts that axis (vector dot). It is promoted to 2-D,
    # (K,) -> (K, 1) on the right and (K,) -> (1, K) on the left; squeezing
    # the contracted axis does not reorder the remaining entries.
    while weight.ndim > 2 and weight.shape[0] == 1:
        weight = weight[0]
    if weight.ndim > 2:
        if in_shape is None:
            raise NotImplementedError(
                f"MatMul with a constant of shape {weight.shape}, one matrix per leading index: "
                f"the tensor shape of the other operand is not tracked, so its leading axes "
                f"cannot be told; give input_shape")
        in_shape = tuple(int(v) for v in in_shape)
        if int(np.prod(in_shape)) != sets[0].dim:
            raise ValueError(
                f"the tracked shape {in_shape} of the MatMul input does not have the "
                f"{sets[0].dim} entries of the set")
        return _mapped(sets, _map_of_stacked_matrices(weight, constant_first, in_shape))
    if weight.ndim == 1:
        weight = weight.reshape(1, -1) if constant_first else weight.reshape(-1, 1)

    size = sets[0].dim
    if constant_first:
        # y = W (M, K) @ x (..., K, N): on the flat set, one copy of
        # kron(W, I_N) for every index of the leading axes. Written through
        # the x @ W' path below, with W' the transpose of that matrix.
        K = weight.shape[1]
        if size == K:
            eff = weight        # x is one column of K entries
        else:
            if in_shape is None:
                raise NotImplementedError(
                    f"MatMul(W, x) with W of shape {weight.shape} on a set of {size} entries: "
                    f"the tensor shape of x is not tracked, so the columns and the leading axes "
                    f"of x cannot be told apart; give input_shape")
            in_shape = tuple(int(v) for v in in_shape)
            if int(np.prod(in_shape)) != size:
                raise ValueError(
                    f"the tracked shape {in_shape} of the MatMul input does not have the "
                    f"{size} entries of the set")
            if len(in_shape) < 2 or in_shape[-2] != K:
                raise ValueError(
                    f"MatMul(W, x) shape mismatch: weight {weight.shape} vs data {in_shape}")
            copies = int(np.prod(in_shape[:-2]))
            eff = np.kron(np.eye(copies), np.kron(weight, np.eye(in_shape[-1])))
        weight = eff.T
        in_shape = None  # the expansion below is for a constant on the right

    # Batched MatMul: data (1, R, K) @ W (K, M) applies W per row. On the
    # flat set (dim R*K) this is the block-diagonal affine map kron(I_R, W^T).
    if in_shape is not None:
        entries = int(np.prod(in_shape))
        if entries != size:
            raise ValueError(
                f"the tracked shape {tuple(in_shape)} of the MatMul input does not have the "
                f"{size} entries of the set")
        rows = entries // int(weight.shape[0])
        if rows * weight.shape[0] != entries:
            raise ValueError(
                f"MatMul shape mismatch: input {in_shape} vs weight {weight.shape}")
        if rows > 1:
            weight = np.kron(np.eye(rows), weight.T).T

    # y = x @ W is y = W^T x on the column of entries.
    return _mapped(sets, np.ascontiguousarray(weight.T))


def _mapped(sets: List, matrix: np.ndarray) -> List:
    """The image of every set under one matrix."""
    if all(type(s) is Star for s in sets):
        return Star._affine_map_each(sets, matrix, None)
    return [s.affine_map(matrix) for s in sets]


def _other_operand(node: NodeInputs):
    """The second operand of the node: a constant matrix or a list of sets.

    Raises:
        NotImplementedError: The node gives no second operand.
    """
    if not node.operands:
        raise NotImplementedError("MatMul: the node gives no second operand")
    return node.operands[0]


def _refuse_two_sets(node: NodeInputs) -> None:
    if isinstance(_other_operand(node), list):
        raise UnsupportedError(
            "The exact method has no rule for the matrix product of two computed sets. "
            "Pass layer_methods={'MatMul': 'approx'}")


def matmul_star_exact(layer, sets: List[Star], node: NodeInputs, options: RuleOptions) -> List[Star]:
    """MatMul of stars and a constant matrix: the exact image.

    Args:
        layer: Not read.
        sets: The input stars.
        node: operands[0] is the constant matrix. position is 1 where it is
            the first operand of the node (W @ x). shapes[0] is the tracked
            shape of the tensor of sets, where it is known.
        options: Not read.

    Returns:
        One star per input star.

    Raises:
        UnsupportedError: The other operand is a list of sets.
        NotImplementedError: The node gives no second operand.
        NotImplementedError, ValueError: As _matmul_by_constant.
    """
    _refuse_two_sets(node)
    return _matmul_by_constant(sets, node)


def matmul_zono_exact(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """MatMul of zonotopes and a constant matrix: the exact image. Arguments
    and refusals as in matmul_star_exact."""
    _refuse_two_sets(node)
    return _matmul_by_constant(sets, node)


def matmul_hexatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """MatMul of hexatopes and a constant matrix: the exact image. Arguments
    and refusals as in matmul_star_exact."""
    _refuse_two_sets(node)
    return _matmul_by_constant(sets, node)


def matmul_octatope_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """MatMul of octatopes and a constant matrix: the exact image. Arguments
    and refusals as in matmul_star_exact."""
    _refuse_two_sets(node)
    return _matmul_by_constant(sets, node)


def _refuse_other_classes(rule: str, cls: type, left: Sequence, right: Sequence) -> None:
    """Raise UnsupportedError unless every set of both operand lists is of
    the class `cls` itself. A set of another family, a subclass, an image
    set (whose entries are stored in height, width, channel order, not in
    the tensor's order) or a probabilistic set has no rule here."""
    for side, sets in (("left", left), ("right", right)):
        for position, s in enumerate(sets):
            if type(s) is not cls:
                raise UnsupportedError(
                    f"{rule}: the {side} operand at position {position} is of class "
                    f"{type(s).__name__}; this rule takes {cls.__name__} operands only")


def _require_finite_product(rule: str, pair: int, left: Tuple[np.ndarray, np.ndarray],
                            right: Tuple[np.ndarray, np.ndarray], cl: np.ndarray,
                            cu: np.ndarray, remedy: str) -> None:
    """Raise ValueError where an entry of the product of one pair is not
    finite, which no set over new variables can hold. The message names the
    entry of an operand that has no finite range, with the remedy, or else
    the entry of the product that overflows."""
    if np.isfinite(cl).all() and np.isfinite(cu).all():
        return
    for side, (lo, hi) in (("left", left), ("right", right)):
        unbounded = np.flatnonzero(~(np.isfinite(lo) & np.isfinite(hi)))
        if unbounded.size:
            raise ValueError(
                f"{rule}: entry {unbounded[0]} of the {side} operand of pair {pair} "
                f"has no finite range, which the interval product needs{remedy}")
    overflow = np.flatnonzero(~(np.isfinite(cl) & np.isfinite(cu)))
    raise ValueError(f"{rule}: entry {overflow[0]} of the product of pair {pair} overflows")


def matmul_box_approx(
    layer, sets: List[Box], node: NodeInputs, options: RuleOptions,
) -> List[Box]:
    """The product `scale * (left @ right)` of Box operands, by interval
    arithmetic.

    Returns, for each pair, a Box that holds `scale * (x @ y)` for every x
    in the left Box and every y in the right one: an enclosure, wider than
    the image wherever an entry of the product sums several terms. An
    infinite operand bound, or an overflow, gives an infinite bound where
    the product needs it. The ends are rounded outward (module docstring),
    so the Box holds the product in exact arithmetic; a Box carries no
    rounding radius.

    A constant matrix in `operands[0]` gives the interval image of each Box
    under that matrix instead (_matmul_by_constant), which holds the image.

    Args:
        layer: Not read; the product of two sets has no parameters.
        sets: The left operands, a list of Boxes.
        node: Reads `operands[0]`, the list of right operands, paired with
            `sets` index by index; `shapes[0]` and `shapes[1]`, the tensor
            shapes of the left and the right operand; `constants['scale']`,
            the factor on the product, 1.0 when absent; and
            `arguments['mode']`, 'concretize' when absent, the one mode with
            a rule. Ignores the other entries.
        options: Not read.

    Returns:
        One Box per pair of operands.

    Raises:
        UnsupportedError: a set of either list is not of the class Box
            itself (another family, an image set, a subclass, a
            probabilistic set).
        NotImplementedError: mode 'mccormick', a product that keeps the
            variables of the operands, which has no rule yet.
        ValueError: any other mode; operand lists of different lengths; a
            shape whose entries are not the set's or that has fewer than two
            axes.
    """
    if not isinstance(_other_operand(node), list):
        return _matmul_by_constant(sets, node)
    mode = node.arguments.get("mode", "concretize")
    _reject_unimplemented_mode(mode)
    right_boxes = node.operands[0]
    _refuse_other_classes("matmul_box_approx", Box, sets, right_boxes)
    left_shape, right_shape = _operand_shapes(node)
    scale = node.constants.get("scale", 1.0)
    if len(sets) != len(right_boxes):
        raise ValueError(
            f"operand list lengths differ: {len(sets)} vs "
            f"{len(right_boxes)}")
    out: List[Box] = []
    for lb_box, rb_box in zip(sets, right_boxes):
        ls = _check_shapes(lb_box.dim, left_shape, "left")
        rs = _check_shapes(rb_box.dim, right_shape, "right")
        ll, lu = _as_flat(lb_box.lb, lb_box.ub)
        rl, ru = _as_flat(rb_box.lb, rb_box.ub)
        cl, cu = _concretize_bounds(ll, lu, rl, ru, ls, rs, scale)
        out.append(Box(cl, cu))
    return out


def matmul_zono_approx(
    layer, sets: List[Zono], node: NodeInputs, options: RuleOptions,
) -> List[Zono]:
    """The product `scale * (left @ right)` of Zono operands, by interval
    arithmetic on their bounds.

    Each zonotope is reduced to the interval of every entry, `bounds()`,
    which holds its rounding radius. Returns, for each pair, the box of the
    interval product as a Zono (`Zono.from_bounds`): an enclosure of
    `scale * (x @ y)` over every member x and y, which drops the generators
    the two operands share. The ends are rounded outward (module
    docstring), so the result holds the product of the exact sets, and its
    rounding radius is 0.

    Args:
        layer: Not read; the product of two sets has no parameters.
        sets: The left operands, a list of Zonos.
        node: Reads `operands[0]`, the list of right operands, paired with
            `sets` index by index; `shapes[0]` and `shapes[1]`, the tensor
            shapes of the left and the right operand; `constants['scale']`,
            the factor on the product, 1.0 when absent; and
            `arguments['mode']`, 'concretize' when absent, the one mode with
            a rule. Ignores the other entries.
        options: Not read.

    Returns:
        One Zono per pair of operands.

    Raises:
        UnsupportedError: a set of either list is not of the class Zono
            itself (another family, an ImageZono, a subclass, a
            probabilistic set).
        NotImplementedError: mode 'mccormick', a product that keeps the
            variables of the operands, which has no rule yet.
        ValueError: any other mode; operand lists of different lengths; a
            shape whose entries are not the set's or that has fewer than two
            axes; an entry of an operand without a finite range, or an entry
            of the product that overflows (no zonotope holds an infinite
            interval).
    """
    if not isinstance(_other_operand(node), list):
        return _matmul_by_constant(sets, node)
    mode = node.arguments.get("mode", "concretize")
    _reject_unimplemented_mode(mode)
    right_zonos = node.operands[0]
    _refuse_other_classes("matmul_zono_approx", Zono, sets, right_zonos)
    left_shape, right_shape = _operand_shapes(node)
    scale = node.constants.get("scale", 1.0)
    if len(sets) != len(right_zonos):
        raise ValueError(
            f"operand list lengths differ: {len(sets)} vs "
            f"{len(right_zonos)}")
    out: List[Zono] = []
    for pair, (lz, rz) in enumerate(zip(sets, right_zonos)):
        ls = _check_shapes(lz.dim, left_shape, "left")
        rs = _check_shapes(rz.dim, right_shape, "right")
        ll, lu = _as_flat(*lz.bounds())
        rl, ru = _as_flat(*rz.bounds())
        cl, cu = _concretize_bounds(ll, lu, rl, ru, ls, rs, scale)
        _require_finite_product("matmul_zono_approx", pair, (ll, lu), (rl, ru), cl, cu, "")
        out.append(Zono.from_bounds(cl, cu))
    return out


def matmul_star_approx(
    layer, sets: List[Star], node: NodeInputs, options: RuleOptions,
) -> List[Star]:
    """The product `scale * (left @ right)` of Star operands, by interval
    arithmetic on their ranges.

    Each star is reduced to the interval of every entry, as `options.ranges`
    says, widened by its rounding radius. Returns, for each pair, the box of
    the interval product as a Star over new predicate variables
    (`Star.fresh_from_bounds`): an enclosure of
    `scale * (x @ y)` over every member x and y, which keeps no variable of
    the operands. The ends are rounded outward (module docstring), so the
    result holds the product of the exact sets, and its rounding radius is
    0.

    A star without a predicate box is answered where the padded LP bounds
    it computes are finite. Under 'estimate', a star whose predicate box
    holds an infinite bound is refused wherever an entry depends on that
    variable, even when its rows bound the variable; 'lp' reads the rows.
    An empty star over a finite predicate box is answered like any other.

    Args:
        layer: Not read; the product of two sets has no parameters.
        sets: The left operands, a list of Stars.
        node: Reads `operands[0]`, the list of right operands, paired with
            `sets` index by index; `shapes[0]` and `shapes[1]`, the tensor
            shapes of the left and the right operand; `constants['scale']`,
            the factor on the product, 1.0 when absent; and
            `arguments['mode']`, 'concretize' when absent, the one mode with
            a rule. Ignores the other entries.
        options: Reads `ranges`, how the range of each entry of an operand
            is read: 'estimate', the interval estimate over the bounds of the
            star's variables, or 'lp', one pair of LPs per entry, padded
            outward. Reads `lp_solver` for those LPs as it is given (None for
            the solver of the settings); a solver that is not a HiGHS variant
            is replaced by HiGHS. Reads `smooth_method`: with 'band' the
            result is the affine part of the product around the middle of
            the ranges plus a bound of the rest (_band.product_band), over
            the variables of both operands and new ones, in place of the
            box. Operands with equal predicate systems are then read as sets
            over the same variables (_join.same_predicate_system), so two
            unrelated sets that look alike must not be passed. In a graph
            the tags of the new variables rule that out. Ignores the other
            fields.

    Returns:
        One Star per pair of operands, over new predicate variables unless
        `smooth_method` is 'band'.

    Raises:
        UnsupportedError: a set of either list is not of the class Star
            itself (another family, an ImageStar, a subclass, a
            probabilistic set).
        NotImplementedError: mode 'mccormick', a product by McCormick rows,
            which has no rule. `smooth_method` 'band' keeps the variables of
            the operands.
        ValueError: any other mode, or any other word in `ranges`; operand
            lists of different lengths; a shape whose entries are not the
            set's or that has fewer than two axes; an entry of an operand
            without a finite range (a variable without a bound, or an empty
            star known by its rows alone), with the remedy
            `Star.with_finite_predicate_box`; an entry of the product that
            overflows.
    """
    if not isinstance(_other_operand(node), list):
        return _matmul_by_constant(sets, node)
    mode = node.arguments.get("mode", "concretize")
    _reject_unimplemented_mode(mode)
    right_stars = node.operands[0]
    _refuse_other_classes("matmul_star_approx", Star, sets, right_stars)
    left_shape, right_shape = _operand_shapes(node)
    scale = node.constants.get("scale", 1.0)
    if len(sets) != len(right_stars):
        raise ValueError(
            f"operand list lengths differ: {len(sets)} vs "
            f"{len(right_stars)}")
    out: List[Star] = []
    for pair, (ls_star, rs_star) in enumerate(zip(sets, right_stars)):
        ls = _check_shapes(ls_star.dim, left_shape, "left")
        rs = _check_shapes(rs_star.dim, right_shape, "right")
        ll, lu = _star_bounds(ls_star, options.ranges, options.lp_solver)
        rl, ru = _star_bounds(rs_star, options.ranges, options.lp_solver)
        cl, cu = _concretize_bounds(ll, lu, rl, ru, ls, rs, scale)
        _require_finite_product(
            "matmul_star_approx", pair, (ll, lu), (rl, ru), cl, cu,
            "; give the star a finite predicate box first (Star.with_finite_predicate_box)")
        if options.smooth_method != 'band':
            out.append(Star.fresh_from_bounds(cl, cu))
            continue
        low, high = _concretize_bounds(ll, lu, rl, ru, ls, rs, 1.0)
        product = product_band(ls_star, rs_star, ls, rs, (ll, lu, rl, ru), low.reshape(-1),
                               high.reshape(-1), _interval_matmul)
        out.append(product if scale == 1.0 else scale_shift(
            product, np.full(product.dim, float(scale)), np.zeros(product.dim)))
    return out
