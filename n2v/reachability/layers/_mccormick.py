"""
The product and the quotient of two stars, entry by entry, by McCormick
envelopes.

Each entry of the result is a new predicate variable, bounded by the box of
the product or quotient over the ranges of its two operands and tied to them
by the four envelope rows. The result holds every product or quotient and is
not the exact image.
"""

from typing import Optional, Tuple

import numpy as np

from n2v.reachability.layers._join import block_system, same_predicate_system
from n2v.sets import Star
from n2v.utils.lpsolver import _bound_lp_solver, _outward_lp_ranges
from n2v.utils.ns_certificate import _ETA, _add_dir, _div_dir, _mul_dir
from n2v.utils.predicate_cone import append_rows, with_owners_of


# Above the rounding of a McCormick coefficient or right-hand side relative to
# the sizes of its products: at most three products and two sums, 2**-53 each.
_ROW_ROUNDING = 2.0 ** -50


def _mccormick_row_slack(p: float, q: float, k: float, Vy: np.ndarray, Vx: np.ndarray,
                         cy: float, cx: float, reach: np.ndarray,
                         radius_y: float, radius_x: float) -> float:
    """
    What to add to the right-hand side of the McCormick row

        (p Vy + q Vx) alpha + (a stored number) z <= p k - p cy - q cx

    or of its negative, so that the row holds in real arithmetic for the
    operands x and y that the two stars stand for.

    The row is computed in float64. A product is off by at most 2**-53 of
    its size plus the smallest float64 number, a sum by 2**-53 of its size,
    and a product with a zero factor is exact; _ROW_ROUNDING of the sizes
    covers a coefficient and the right-hand side. The error of a coefficient
    counts times the reach of its predicate variable (the larger size of its
    two bounds), and is infinite for a variable without bounds, which leaves
    the box of z as the bound. The rounding radius of an operand counts
    times the size of the operand's factor in the row. The z term is a
    stored number times z and is not rounded. The sum is rounded upward.
    """
    def off(x, y):
        size = np.abs(np.asarray(x * y, dtype=np.float64))
        return np.where((np.asarray(x) != 0) & (np.asarray(y) != 0),
                        _ROW_ROUNDING * size + _ETA, 0.0)

    with np.errstate(over='ignore', invalid='ignore'):
        coefficient = off(p, Vy) + off(q, Vx)
        moved = np.sum(np.where(coefficient > 0, coefficient * reach, 0.0))
        slack = (moved + off(p, k) + off(p, cy) + off(q, cx)
                 + abs(p) * radius_y + abs(q) * radius_x)
        return float(np.nextafter(slack * (1.0 + 2.0 ** -30), np.inf))


def _predicate_reach(pred_lb, pred_ub, n: int) -> np.ndarray:
    """The larger size of the two bounds of each of n predicate variables;
    +inf for a variable without a bound on one side."""
    if pred_lb is None or pred_ub is None:
        return np.full(n, np.inf)
    return np.maximum(np.abs(np.asarray(pred_lb, dtype=np.float64).reshape(-1)),
                      np.abs(np.asarray(pred_ub, dtype=np.float64).reshape(-1)))


def _mccormick_operand_ranges(star: 'Star', solver,
                              operand: str) -> Tuple[np.ndarray, np.ndarray]:
    """Per-dimension ranges of one operand of a McCormick Mul/Div, before
    the outward pad the callers apply.

    The ranges are those of the stored arrays: the LP range, or the rigorous
    interval estimate on a dimension whose LP
    returns no optimum (a solver failure, or a presolve 'infeasible' that is
    not a certificate). The envelopes need a bounded box, so a range that is
    still not finite raises.

    Args:
        star: the operand
        solver: LP solver (already mapped by ``_bound_lp_solver``)
        operand: the operand's name, for the error message

    Returns:
        ``(lo, hi)``, 1-D float64 arrays of length ``star.dim``.
    """
    lo, hi = star._stored_ranges(lp_solver=solver)
    # The operand the star stands for lies within its rounding radius of the
    # stored star, so the box is moved outward by that radius.
    radius = star.rounding_radius.reshape(-1)
    lo = _add_dir(lo, -radius, -1.0)
    hi = _add_dir(hi, radius, 1.0)
    bad = ~(np.isfinite(lo) & np.isfinite(hi))
    if np.any(bad):
        i = int(np.argmax(bad))
        raise ValueError(
            f"McCormick: no LP optimum and no finite interval estimate for "
            f"dimension {i} of the {operand} ([{lo[i]}, {hi[i]}])")
    return lo, hi


def mccormick_product(sa: 'Star', sb: 'Star', lp_solver: Optional[str] = None) -> 'Star':
    """
    Element-wise multiplication of two Stars using McCormick relaxation.

    If the two Stars constrain the identical predicate system (see
    :func:`same_predicate_system`), the shared coupling is kept exactly;
    otherwise their predicate systems are joined block-diagonally
    (`block_system`) — sound, over-approximate.

    For z_i = x_i * y_i with x_i in [a_i, b_i], y_i in [c_i, d_i]:
      z >= a*y + c*x - a*c   (lower envelope 1)
      z >= b*y + d*x - b*d   (lower envelope 2)
      z <= a*y + d*x - a*d   (upper envelope 1)
      z <= b*y + c*x - b*c   (upper envelope 2)

    New predicate variables z_i are introduced for each output dimension.
    """
    N = sa.dim
    if sb.dim != N:
        raise ValueError(
            f"McCormick mul: operand dims differ ({sa.dim} vs {sb.dim}); "
            f"broadcasting must be resolved by the caller")

    if same_predicate_system(sa, sb):
        # Identical predicate systems: keep the shared (exact) coupling.
        n = sa.num_generators
        sa_V, sb_V = sa.V, sb.V
        joint_C = (np.asarray(sa.C, dtype=np.float64).reshape(-1, n)
                   if np.asarray(sa.C).size else np.zeros((0, n)))
        joint_C = with_owners_of(joint_C, sa.C)
        joint_d = (np.asarray(sa.d, dtype=np.float64).reshape(-1, 1)
                   if np.asarray(sa.d).size else np.zeros((0, 1)))
        joint_pred_lb, joint_pred_ub = sa.predicate_lb, sa.predicate_ub
    else:
        # Different predicate systems (e.g. approx-star ReLU appended
        # relaxation predicates on one branch): block-diagonal join —
        # sound, over-approximate (inter-branch correlation dropped).
        # Zero-padding the smaller system instead would silently
        # identify UNRELATED predicate variables and can produce an
        # under-approximation.
        joint_C, joint_d, joint_pred_lb, joint_pred_ub = \
            block_system([sa, sb])
        n1, n2 = sa.num_generators, sb.num_generators
        n = n1 + n2
        sa_V = np.hstack([sa.V, np.zeros((sa.V.shape[0], n2))])
        sb_V = np.hstack([sb.V[:, :1],
                          np.zeros((sb.V.shape[0], n1)),
                          sb.V[:, 1:]])

    # Get bounds for both operands via LP (HiGHS whatever lp_solver is: the
    # outward pad below is sized for it, see _bound_lp_solver)
    solver = _bound_lp_solver(lp_solver)
    lbs_a, ubs_a = _mccormick_operand_ranges(sa, solver, "first operand")
    lbs_b, ubs_b = _mccormick_operand_ranges(sb, solver, "second operand")

    # SOUNDNESS: the envelopes and the z box below are valid only on a box
    # that contains the operands; pad the LP ranges outward.
    a, b = _outward_lp_ranges(lbs_a, ubs_a, sa_V[:, :n + 1])  # bounds on x
    c, d = _outward_lp_ranges(lbs_b, ubs_b, sb_V[:, :n + 1])  # bounds on y

    # Interval arithmetic for z predicate bounds (rounded outward: the
    # verification LP enforces the predicate box without slack)
    pairs = [(a, c), (a, d), (b, c), (b, d)]
    z_lb = np.min([_mul_dir(x, y, -1.0) for x, y in pairs], axis=0)
    z_ub = np.max([_mul_dir(x, y, 1.0) for x, y in pairs], axis=0)

    # Build new V matrix: [constant_col | old_pred_cols | new_z_cols]
    # The output is z_i, so V maps the new z predicate variables to output.
    V1 = np.zeros((N, n + 1))  # zero contribution from old predicates
    V2 = np.eye(N)             # identity for new z variables
    new_V = np.hstack([V1, V2])

    # Carry forward the joint predicate constraints, padded with zeros
    # for the new z variables
    constraint_blocks_C = []
    constraint_blocks_d = []

    if joint_C.size > 0:
        constraint_blocks_C.append(
            np.hstack([joint_C, np.zeros((joint_C.shape[0], N))]))
        constraint_blocks_d.append(joint_d)

    # Extract V coefficients for x and y in terms of shared predicates
    Vx = sa_V[:, 1:n + 1]  # (N, n)
    cx = sa_V[:, 0]         # (N,)
    Vy = sb_V[:, 1:n + 1]  # (N, n)
    cy = sb_V[:, 0]         # (N,)

    # McCormick envelope constraints, each right-hand side moved outward by
    # what rounding and the operands' rounding radii can take from the row.
    reach = _predicate_reach(joint_pred_lb, joint_pred_ub, n)
    radius_x, radius_y = sa.rounding_radius.reshape(-1), sb.rounding_radius.reshape(-1)

    def slack(i, p, q):
        return _mccormick_row_slack(p, q, q, Vy[i], Vx[i], cy[i], cx[i], reach,
                                    radius_y[i], radius_x[i])

    C_rows = []
    d_rows = []

    for i in range(N):
        # Lower 1: z_i >= a_i*y_i + c_i*x_i - a_i*c_i
        # Rewrite: -(z_i) + a_i*(Vy_i @ alpha + cy_i) + c_i*(Vx_i @ alpha + cx_i) <= a_i*c_i
        # => (a_i*Vy_i + c_i*Vx_i) @ alpha - z_i <= a_i*c_i - a_i*cy_i - c_i*cx_i
        row = np.zeros(n + N)
        row[:n] = a[i] * Vy[i] + c[i] * Vx[i]
        row[n + i] = -1
        rhs = a[i] * c[i] - a[i] * cy[i] - c[i] * cx[i]
        C_rows.append(row)
        d_rows.append(rhs + slack(i, a[i], c[i]))

        # Lower 2: z_i >= b_i*y_i + d_i*x_i - b_i*d_i
        row = np.zeros(n + N)
        row[:n] = b[i] * Vy[i] + d[i] * Vx[i]
        row[n + i] = -1
        rhs = b[i] * d[i] - b[i] * cy[i] - d[i] * cx[i]
        C_rows.append(row)
        d_rows.append(rhs + slack(i, b[i], d[i]))

        # Upper 1: z_i <= a_i*y_i + d_i*x_i - a_i*d_i
        row = np.zeros(n + N)
        row[:n] = -(a[i] * Vy[i] + d[i] * Vx[i])
        row[n + i] = 1
        rhs = -a[i] * d[i] + a[i] * cy[i] + d[i] * cx[i]
        C_rows.append(row)
        d_rows.append(rhs + slack(i, a[i], d[i]))

        # Upper 2: z_i <= b_i*y_i + c_i*x_i - b_i*c_i
        row = np.zeros(n + N)
        row[:n] = -(b[i] * Vy[i] + c[i] * Vx[i])
        row[n + i] = 1
        rhs = -b[i] * c[i] + b[i] * cy[i] + c[i] * cx[i]
        C_rows.append(row)
        d_rows.append(rhs + slack(i, b[i], c[i]))

    C_mc = np.array(C_rows)
    d_mc = np.array(d_rows).reshape(-1, 1)

    constraint_blocks_C.append(C_mc)
    constraint_blocks_d.append(d_mc)

    new_C = append_rows(np.vstack(constraint_blocks_C), joint_C)
    new_d = np.vstack(constraint_blocks_d)

    # Predicate bounds: joint predicates + new z variables
    if joint_pred_lb is not None:
        new_pred_lb = np.vstack([
            np.asarray(joint_pred_lb, dtype=np.float64).reshape(-1, 1),
            z_lb.reshape(-1, 1)])
        new_pred_ub = np.vstack([
            np.asarray(joint_pred_ub, dtype=np.float64).reshape(-1, 1),
            z_ub.reshape(-1, 1)])
    else:
        # Even with no original predicate bounds, z variables need bounds
        new_pred_lb = np.vstack([np.full((n, 1), -np.inf), z_lb.reshape(-1, 1)])
        new_pred_ub = np.vstack([np.full((n, 1), np.inf), z_ub.reshape(-1, 1)])

    return Star(new_V, new_C, new_d, new_pred_lb, new_pred_ub)


def mccormick_quotient(sa: 'Star', sb: 'Star', lp_solver: Optional[str] = None) -> 'Star':
    """
    Element-wise division z = x / y of two Stars.

    Encodes the bilinear identity x_i = z_i * y_i with McCormick
    envelopes over the joint predicate system: fresh predicate
    variables z_i are bounded by interval division, and the four
    McCormick planes for the product z*y over
    [z_lb, z_ub] x [y_lb, y_ub] couple x, y and z. Sound
    over-approximation; raises if any denominator range straddles zero.

    Predicate systems are kept shared when identical and joined
    block-diagonally otherwise (same policy as mccormick_product).
    """
    N = sa.dim
    if sb.dim != N:
        raise ValueError(
            f"McCormick div: operand dims differ ({sa.dim} vs {sb.dim}); "
            f"broadcasting must be resolved by the caller")

    if same_predicate_system(sa, sb):
        n = sa.num_generators
        sa_V, sb_V = sa.V, sb.V
        joint_C = (np.asarray(sa.C, dtype=np.float64).reshape(-1, n)
                   if np.asarray(sa.C).size else np.zeros((0, n)))
        joint_C = with_owners_of(joint_C, sa.C)
        joint_d = (np.asarray(sa.d, dtype=np.float64).reshape(-1, 1)
                   if np.asarray(sa.d).size else np.zeros((0, 1)))
        joint_pred_lb, joint_pred_ub = sa.predicate_lb, sa.predicate_ub
    else:
        joint_C, joint_d, joint_pred_lb, joint_pred_ub = \
            block_system([sa, sb])
        n1, n2 = sa.num_generators, sb.num_generators
        n = n1 + n2
        sa_V = np.hstack([sa.V, np.zeros((sa.V.shape[0], n2))])
        sb_V = np.hstack([sb.V[:, :1],
                          np.zeros((sb.V.shape[0], n1)),
                          sb.V[:, 1:]])

    # Per-dimension ranges of numerator x and denominator y via LP (HiGHS,
    # see mccormick_product)
    solver = _bound_lp_solver(lp_solver)
    a, b = _mccormick_operand_ranges(sa, solver, "numerator")
    c, d = _mccormick_operand_ranges(sb, solver, "denominator")

    # SOUNDNESS: pad the LP ranges outward (see mccormick_product),
    # before the zero-straddle check so a denominator that reaches zero
    # within the LP tolerance is rejected.
    a, b = _outward_lp_ranges(a, b, sa_V[:, :n + 1])
    c, d = _outward_lp_ranges(c, d, sb_V[:, :n + 1])

    if np.any((c <= 0) & (d >= 0)):
        bad = int(np.argmax((c <= 0) & (d >= 0)))
        raise NotImplementedError(
            f"Element-wise Div: denominator range [{c[bad]}, {d[bad]}] "
            f"(dimension {bad}) straddles zero")

    # Interval division bounds for the quotient z (rounded outward)
    pairs = [(a, c), (a, d), (b, c), (b, d)]
    z_lb = np.min([_div_dir(x, y, -1.0) for x, y in pairs], axis=0)
    z_ub = np.max([_div_dir(x, y, 1.0) for x, y in pairs], axis=0)

    # Output star: z variables only
    new_V = np.hstack([np.zeros((N, n + 1)), np.eye(N)])

    constraint_blocks_C = []
    constraint_blocks_d = []
    if joint_C.size > 0:
        constraint_blocks_C.append(
            np.hstack([joint_C, np.zeros((joint_C.shape[0], N))]))
        constraint_blocks_d.append(joint_d)

    Vx = sa_V[:, 1:n + 1]
    cx = sa_V[:, 0]
    Vy = sb_V[:, 1:n + 1]
    cy = sb_V[:, 0]

    # McCormick planes for the identity x = z*y with z in [zl, zu] and
    # y in [c, d]; rows are over [alpha | z]. Each right-hand side is moved
    # outward by what rounding and the operands' rounding radii can take
    # from the row; x enters every row with the factor -1 or 1.
    reach = _predicate_reach(joint_pred_lb, joint_pred_ub, n)
    radius_x, radius_y = sa.rounding_radius.reshape(-1), sb.rounding_radius.reshape(-1)

    def slack(i, p, k):
        return _mccormick_row_slack(p, -1.0, k, Vy[i], Vx[i], cy[i], cx[i], reach,
                                    radius_y[i], radius_x[i])

    C_rows = []
    d_rows = []
    for i in range(N):
        zl, zu = z_lb[i], z_ub[i]

        # x >= zl*y + c*z - zl*c  =>  zl*y + c*z - x <= zl*c
        row = np.zeros(n + N)
        row[:n] = zl * Vy[i] - Vx[i]
        row[n + i] = c[i]
        C_rows.append(row)
        d_rows.append(zl * c[i] - zl * cy[i] + cx[i] + slack(i, zl, c[i]))

        # x >= zu*y + d*z - zu*d  =>  zu*y + d*z - x <= zu*d
        row = np.zeros(n + N)
        row[:n] = zu * Vy[i] - Vx[i]
        row[n + i] = d[i]
        C_rows.append(row)
        d_rows.append(zu * d[i] - zu * cy[i] + cx[i] + slack(i, zu, d[i]))

        # x <= zl*y + d*z - zl*d  =>  x - zl*y - d*z <= -zl*d
        row = np.zeros(n + N)
        row[:n] = Vx[i] - zl * Vy[i]
        row[n + i] = -d[i]
        C_rows.append(row)
        d_rows.append(-zl * d[i] + zl * cy[i] - cx[i] + slack(i, zl, d[i]))

        # x <= zu*y + c*z - zu*c  =>  x - zu*y - c*z <= -zu*c
        row = np.zeros(n + N)
        row[:n] = Vx[i] - zu * Vy[i]
        row[n + i] = -c[i]
        C_rows.append(row)
        d_rows.append(-zu * c[i] + zu * cy[i] - cx[i] + slack(i, zu, c[i]))

    constraint_blocks_C.append(np.array(C_rows))
    constraint_blocks_d.append(np.array(d_rows).reshape(-1, 1))

    new_C = append_rows(np.vstack(constraint_blocks_C), joint_C)
    new_d = np.vstack(constraint_blocks_d)

    if joint_pred_lb is not None:
        new_pred_lb = np.vstack([
            np.asarray(joint_pred_lb, dtype=np.float64).reshape(-1, 1),
            z_lb.reshape(-1, 1)])
        new_pred_ub = np.vstack([
            np.asarray(joint_pred_ub, dtype=np.float64).reshape(-1, 1),
            z_ub.reshape(-1, 1)])
    else:
        new_pred_lb = np.vstack([np.full((n, 1), -np.inf),
                                 z_lb.reshape(-1, 1)])
        new_pred_ub = np.vstack([np.full((n, 1), np.inf),
                                 z_ub.reshape(-1, 1)])

    return Star(new_V, new_C, new_d, new_pred_lb, new_pred_ub)
