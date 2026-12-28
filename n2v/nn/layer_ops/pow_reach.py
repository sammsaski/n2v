"""
Pow(x, p): the power of a set by a constant whole exponent p, and Pow(c, x):
a positive constant to the power of a set.

The exponent is a constant of the graph node, not an attribute of a module.
The graph walk hands it over as the second operand of the node,
`node.operands[0]`: an array that must hold one whole number in every entry,
and whose shape may broadcast the base to a larger tensor, read from the
tracked shape of the base. A caller without a graph gives the whole number
itself in `node.constants['exponent']`. The exponents 0 and 1 are answered
without a relaxation: x ** 1 is the set itself and x ** 0 is the constant 1,
which has a rule for stars only.
All Pow nodes of the VNN-COMP corpus are of this form (p = 2 for ml4acopf,
collins and smart_turn, p = 3 for nn4sys pensieve); the base is always a
computed set, and there is no exponential form `c ** x`.

The form `c ** x`, for one positive number c, is monotone in x. Each entry gets
the range between its two ends, on a predicate variable or generator of its
own: the ties to x are dropped. For boxes the rule is exact.

The rules, per entry with range [l, u]:

  * Box: the range of x ** p over [l, u]. The image of a box under a power
    taken entry by entry is the box of these ranges, so the rule is exact.
  * Zono: the box of the same ranges, as a zonotope with one generator per
    entry. Every input generator is dropped, so the rule is approximate.
  * Star: one new predicate variable z per entry that varies, bounded by
    the range of x ** p over [l, u], and tied to the entry where x ** p has
    one curvature there:

      - convex (p even, or p odd with l >= 0): z lies above the tangent
        lines at l and u (a convex function lies above its tangents) and
        below the chord from (l, l ** p) to (u, u ** p);
      - concave (p odd with u <= 0): the mirror, tangents above and the
        chord below;
      - p odd with l < 0 < u: the box of z alone.

    An entry with no generator is the constant c, and its value is c ** p.

Rounding. Every number of a result holds the real image in exact
arithmetic. The ends of a range are moved outward by the error bound of the
power that gave them. Each new row of a Star is moved outward by a bound on
what the errors of the powers and slopes it uses can cost it over the range,
and by the rounding of its stored coefficients and right-hand side
(ns_certificate.stored_row_slack). A constant entry is the float64 value of
c ** p with a rounding radius that covers that evaluation. Where the input
carries a rounding radius r, an entry's radius is multiplied by an upper
bound of the slope `p |x| ** (p - 1)` over the range widened by r.

The accuracy of `**` is an assumption, the one place where this file trusts
a library function: for a float64 number x and a whole number k that float64
holds exactly, the float64 value v of x ** k, as numpy computes it for a
float64 scalar, is within 2 units of roundoff (u = 2**-53) of x ** k
relative to it where x ** k is at least 2**-1022 in size, and within 2**-1074
of it below. The rules charge `4 gamma_3 |v| + 2**-1074` (about 12 u relative,
six times the assumption), and for a slope k * x ** (k - 1), one more
rounded product, `4 gamma_3 |v| + (k + 1) 2**-1074`: the absolute part of a
subnormal power is multiplied by k. Measured on this machine against exact
rationals (k from 2 to 1100, 10,120 bases at both signs, normal and
subnormal results): the power within 0.99 u relative and 0.5 times 2**-1074
absolute. The same bound is assumed of c ** x for a positive float64 number c
and any float64 exponent. Measured against 50-digit decimals (233,120 pairs, c
from 3e-4 to 3e3 and close to 1): within 1.01 u and 0.5 times 2**-1074.

The exponent itself must be a float64 number, or the powers would be taken
with a neighbor of it; an exponent above 2**53, where p - 1 is not a float64
number, gives no slope and no tangent row.
"""

import numpy as np
from typing import List, Optional

from n2v.errors import UnsupportedError
from n2v.reachability.layers._layout import select_entries
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Star, Zono, Box
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.lpsolver import _bound_lp_solver, _outward_lp_ranges
from n2v.utils.ns_certificate import (_ETA, _SAFETY, _add_dir, _gamma, _mul_dir,
                                      _widen_relative, outward_center_radius,
                                      stored_row_slack)
from n2v.utils.predicate_cone import append_rows

# The relative part of the error bound of a computed power (module docstring).
_POWER_ERROR = _SAFETY * _gamma(3)
# Every whole number up to this is a float64 number, so p - 1 is one exactly
# when p is at most this plus 1.
_EXACT_WHOLE = 2 ** 53


def _validate_p(p) -> int:
    pf = float(p)
    if not pf.is_integer() or pf < 0:
        raise NotImplementedError(
            f"Pow exponent {p} not supported (only non-negative integers)")
    if isinstance(p, (int, np.integer)) and int(p) != int(pf):
        # float64 would round it to a neighbor, of the other parity when p
        # is odd: the rules compute their powers with float64 exponents.
        raise UnsupportedError(
            f"Pow exponent {p} not supported (an integer that float64 does "
            f"not hold)")
    return int(pf)


def _powers(x: np.ndarray, k: int) -> np.ndarray:
    """x ** k entry by entry, each as a float64 scalar power (the form whose
    accuracy the module docstring states). An overflow gives an infinite
    entry and no warning."""
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        return np.array([v ** k for v in np.asarray(x, dtype=np.float64).reshape(-1)],
                        dtype=np.float64)


def _power_error(v: np.ndarray, absolute: float = _ETA) -> np.ndarray:
    """An upper bound of the error of computed powers v: 4 gamma_3 |v| plus
    `absolute`, rounded up (module docstring). Never NaN."""
    return _add_dir(_mul_dir(_POWER_ERROR, np.abs(v), 1.0), absolute, 1.0)


def _range_of_power(l: np.ndarray, u: np.ndarray, p: int,
                    f_l: np.ndarray, f_u: np.ndarray):
    """The range of x ** p over each interval [l_i, u_i], from the computed
    powers f_l = l ** p and f_u = u ** p, with each end moved outward by the
    error bound of the power that gave it.

    An end computed at an input of exactly 0 is exact and stays (0 ** p is 0
    for p >= 1 and 1 for p = 0). For p even with l < 0 < u the lower end is
    the exact 0: the least value for p >= 2, and below the value 1 for p = 0.

    Returns:
        (lo, hi): float64 arrays; an end beyond float64 is infinite.
    """
    if p % 2:                                     # increasing
        lo, hi, x_lo, x_hi = f_l, f_u, l, u
    else:
        across = (l < 0.0) & (u > 0.0)
        left = f_l >= f_u                         # the larger value is at l
        hi = np.where(left, f_l, f_u)
        x_hi = np.where(left, l, u)
        lo = np.where(across, 0.0, np.where(left, f_u, f_l))
        x_lo = np.where(across, 0.0, np.where(left, u, l))
    return _widen_relative(lo, hi, x_lo, x_hi, 3)


def _slope_times(m: np.ndarray, p: int, r: np.ndarray) -> np.ndarray:
    """An upper bound of p |x| ** (p - 1) r, the size of the slope of x ** p
    times r, for |x| <= m, rounded up; m >= 0, r >= 0. The power is
    multiplied by r before p, so that a small r keeps the product finite
    where p |x| ** (p - 1) alone is beyond float64."""
    if p == 0:
        return np.zeros_like(m)
    if p - 1 <= _EXACT_WHOLE:
        power = _powers(m, p - 1)
    else:
        # p - 1 is not a float64 number: a power at least as large, p for
        # m >= 1 and the float64 number below p (at most p - 1) for m < 1.
        below = int(np.nextafter(float(p), 0.0))
        power = np.where(m >= 1.0, _powers(m, p), _powers(m, below))
    power = _add_dir(power, _power_error(power), 1.0)
    return _mul_dir(_mul_dir(power, r, 1.0), float(p), 1.0)


# --------------------------------------------------------------------------
# Star
# --------------------------------------------------------------------------

def _node_exponent(sets: List, node: NodeInputs):
    """The sets and the whole exponent of the node. Where the exponent's
    shape broadcasts the base to a larger tensor, the sets are expanded to
    it by an exact selection of entries.

    Raises:
        NotImplementedError: The node gives no exponent; the exponent is a
            computed set (base ** x); an integer beyond 2**53; of several
            entries with no tracked shape of the base; not the same in
            every entry; or no non-negative whole number.
    """
    if not node.operands:
        if 'exponent' not in node.constants:
            raise NotImplementedError("Pow: the node gives no exponent")
        return sets, _validate_p(node.constants['exponent'])
    exponent = node.operands[0]
    if isinstance(exponent, list) or node.position == 1:
        raise NotImplementedError(
            "Pow with a non-constant exponent (base**x) is not supported")
    exponent = np.asarray(exponent)
    if exponent.dtype.kind in 'iu' and np.any((exponent > 2 ** 53) | (exponent < -(2 ** 53))):
        raise NotImplementedError(
            "Pow with an integer exponent beyond 2**53, which float64 does not hold")
    exp_arr = exponent.astype(np.float64)
    if exp_arr.size != 1:
        first = sets[0]
        base_shape = node.shapes[0] if node.shapes else None
        if base_shape is None and isinstance(first, (ImageStar, ImageZono)):
            base_shape = (1, first.num_channels, first.height, first.width)
        if base_shape is None:
            raise NotImplementedError(
                f"Pow with an exponent of shape {exp_arr.shape}: the tensor shape of the base "
                f"is not tracked, so the broadcast cannot be read; give input_shape")
        base_shape = tuple(int(v) for v in base_shape)
        out_shape = np.broadcast_shapes(base_shape, exp_arr.shape)
        size = int(np.prod(base_shape))
        if int(np.prod(out_shape)) != size:
            rows = np.broadcast_to(np.arange(size).reshape(base_shape), out_shape).flatten()
            sets = select_entries(sets, rows, size)
    uniq = np.unique(exp_arr)
    if uniq.size != 1:
        raise NotImplementedError(
            f"Pow with a non-uniform exponent {uniq.tolist()} is not supported")
    p = float(uniq[0])
    if not p.is_integer() or p < 0:
        raise NotImplementedError(
            f"Pow exponent {p} not supported (only non-negative integers)")
    return sets, int(p)


def _node_base(node: NodeInputs) -> Optional[float]:
    """The constant c of a node `c ** x`, None for a node `x ** p`.

    Raises:
        NotImplementedError: The base is a computed set, of an integer type
            (ONNX then truncates the result), or no single positive finite
            number.
    """
    if node.position != 1:
        return None
    base = node.operands[0] if node.operands else None
    if base is None or isinstance(base, list):
        raise NotImplementedError("Pow with a computed base and a computed exponent is not supported")
    base = np.asarray(base)
    if base.dtype.kind != 'f' or base.size != 1 or not 0.0 < float(base.reshape(-1)[0]) < np.inf:
        raise NotImplementedError(
            "Pow with a computed exponent is supported for one positive finite floating number as the base only")
    return float(base.reshape(-1)[0])


def _range_of_exponential(base: float, l: np.ndarray, u: np.ndarray):
    """The range of base ** x over each interval [l_i, u_i], moved outward by
    the error bound of the power; the value 1 at an end of exactly 0 stays."""
    x_lo, x_hi = (l, u) if base >= 1.0 else (u, l)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        lo, hi = (np.array([np.float64(base) ** v for v in x], dtype=np.float64) for x in (x_lo, x_hi))
    lo, hi = _widen_relative(lo, hi, x_lo, x_hi, 3)
    return np.maximum(lo, 0.0), hi


def _exponential_ends(base: float, l, u, what: str):
    """`_range_of_exponential` for a set that cannot hold an infinite end."""
    l, u = (np.asarray(e, dtype=np.float64).reshape(-1) for e in (l, u))
    lo, hi = _range_of_exponential(base, l, u)
    beyond = np.flatnonzero(~np.isfinite(hi))
    if beyond.size:
        i = int(beyond[0])
        raise ValueError(f"Pow of a {what}: {base!r} ** x on entry {i}, whose range is [{l[i]!r}, {u[i]!r}], "
                         f"is beyond float64")
    return lo, hi


def _exponential_star(star: Star, base: float, lp_solver: Optional[str]) -> Star:
    """The box of base ** x over the entries of a star, on new variables."""
    if star.dim == 0:
        return star
    l, u = _entry_ranges(star, lp_solver)
    # The LP ranges are padded; the interval estimate can be the tighter one.
    low, high = star._stored_estimate()
    l, u = np.maximum(l, np.ravel(low)), np.minimum(u, np.ravel(high))
    radius = np.asarray(star.rounding_radius, dtype=np.float64).reshape(-1)
    lo, hi = _exponential_ends(base, _add_dir(l, -radius, -1.0), _add_dir(u, radius, 1.0), 'star')
    return Star.fresh_from_bounds(lo, hi)


def _refuse_zero(p: int) -> None:
    """x ** 0 has a rule for stars only."""
    if p == 0:
        raise NotImplementedError("Pow with exponent 0 only supported for star sets")


def _constant_one(sets: List) -> List:
    """x ** 0 on stars and image stars: the constant 1, over the predicate
    system of each input."""
    out = []
    for s in sets:
        V = np.zeros_like(s.V)
        if isinstance(s, ImageStar):
            V[:, :, :, 0] = 1.0
            out.append(ImageStar(V, s.C, s.d, s.predicate_lb, s.predicate_ub))
        else:
            V[:, 0] = 1.0
            out.append(Star(V, s.C, s.d, s.predicate_lb, s.predicate_ub))
    return out


def pow_star_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """x ** p on stars and image stars for p = 1 and p = 0: the exact image,
    the star itself and the constant 1.

    Args:
        layer: Not read.
        sets: The input stars.
        node: The exponent, as _node_exponent reads it.
        options: Not read.

    Returns:
        One star per input star.

    Raises:
        UnsupportedError: An exponent of 2 or more, whose rule is an
            over-approximation, or a set as the exponent.
        NotImplementedError: As _node_exponent and _node_base.
    """
    if _node_base(node) is not None:
        raise UnsupportedError("The exact method has no rule for a power whose exponent is a star. "
                               "Pass layer_methods={'Pow': 'approx'}")
    sets, p = _node_exponent(sets, node)
    if p == 1:
        return list(sets)
    if p == 0:
        return _constant_one(sets)
    raise UnsupportedError(
        f"The exact method has no rule for the power {p} of a star. "
        f"Pass layer_methods={{'Pow': 'approx'}}")


def pow_zono_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """x ** 1 on zonotopes and image zonotopes: the zonotope itself. The
    exponent 0 is refused with NotImplementedError and every other exponent
    with UnsupportedError. Arguments as in pow_star_exact."""
    if _node_base(node) is not None:
        raise UnsupportedError("The exact method has no rule for a power whose exponent is a zonotope. "
                               "Pass layer_methods={'Pow': 'approx'}")
    sets, p = _node_exponent(sets, node)
    if p == 1:
        return list(sets)
    _refuse_zero(p)
    raise UnsupportedError(
        f"The exact method has no rule for the power {p} of a zonotope. "
        f"Pass layer_methods={{'Pow': 'approx'}}")


def pow_star_approx(layer, sets: List, node: NodeInputs,
                    options: RuleOptions) -> List:
    """x ** p on stars and image stars: an enclosure of the image.

    In real arithmetic the result holds the image of the star: each entry
    that varies gets a new predicate variable over the range of x ** p,
    tied to the entry by the tangent and chord rows of the module
    docstring, and an entry with no generator gets its value. The old
    predicate variables and rows come first, unchanged.

    The result is sound in floating point: the range of each entry is the
    LP range of the stored star padded outward, every bound and right-hand
    side is moved outward by the error of the powers and of its own
    storage, and the rounding radius holds the error of a constant entry's
    value and the input's radius times the largest slope on the widened
    range.

    Args:
        layer: The module of the node. Not read: the exponent is an input of
            the graph node, not an attribute of the module.
        sets: The input stars. An image star is flattened, mapped and
            rebuilt in its own height, width and channels.
        node: The exponent p, which must be a non-negative whole number, as
            _node_exponent reads it.
        options: Reads `options.lp_solver`, the solver asked for the range
            LPs of the entries (None for the solver of the settings; these
            LPs run on HiGHS whatever is asked, since their optima are used
            as bounds). Reads no other field.

    Returns:
        One star per input star, in the order of the input. A star of
        dimension 0 is returned as it is.

    Raises:
        NotImplementedError: The exponent is not a non-negative whole number;
            UnsupportedError (a NotImplementedError) where it is an integer
            that float64 does not hold (an odd one above 2**53, for example).
        ValueError: The solver name is unknown; an entry has no finite range
            (a star without a finite predicate box, for example), where the
            message names the remedy Star.with_finite_predicate_box; or a
            number of the relaxation (a power, a slope, a bound, a row, the
            rounding radius) is beyond float64. An empty star with a finite predicate box raises
            nothing: where an LP finds no optimum, the range is the interval
            estimate over the predicate box, and the rows of the star stay in
            front.

    A node `c ** x` gives the box of its ranges on new predicate variables.
    """
    base = _node_base(node)
    if base is None:
        sets, p = _node_exponent(sets, node)
        if p == 1:
            return list(sets)
        if p == 0:
            return _constant_one(sets)
    out = []
    for s in sets:
        star = s.to_star() if isinstance(s, ImageStar) else s
        res = (_pow_single_star(star, p, options.lp_solver) if base is None
               else _exponential_star(star, base, options.lp_solver))
        if isinstance(s, ImageStar):
            res = ImageStar._from_star(res, s.height, s.width, s.num_channels)
        out.append(res)
    return out


def _entry_ranges(I: Star, lp_solver: Optional[str]):
    """The range of every entry of the stored star: its LP range, padded
    outward (_bound_lp_solver, _outward_lp_ranges); an entry with no
    generator is its center exactly.

    Where an LP gives no optimum (the star is empty, the LP is unbounded, or
    the solve failed), the range is the interval estimate over the predicate
    box, which holds every point of the star in each case.

    Raises:
        ValueError: An entry has no finite range.
    """
    solver = _bound_lp_solver(lp_solver)
    N = I.dim
    lbs = np.zeros(N)
    ubs = np.zeros(N)
    estimate = None
    for i in range(N):
        lo, hi = I._stored_range(i, solver)
        if lo is None or hi is None:
            if estimate is None:
                estimate = I.estimate_bounds()
            lo, hi = estimate[0][i], estimate[1][i]
        lbs[i], ubs[i] = lo, hi
    lbs, ubs = _outward_lp_ranges(lbs, ubs, I.V)
    unbounded = np.flatnonzero(~(np.isfinite(lbs) & np.isfinite(ubs)))
    if unbounded.size:
        i = int(unbounded[0])
        raise ValueError(
            f"Pow of a star: entry {i} has no finite range ([{lbs[i]!r}, "
            f"{ubs[i]!r}]), and the relaxation of a power needs one; give the "
            f"star a finite predicate box first (Star.with_finite_predicate_box)")
    return lbs, ubs


def _beyond_float64(p: int, i: int, l: float, u: float) -> ValueError:
    return ValueError(
        f"Pow of a star: x ** {p} on entry {i}, whose range is [{l!r}, {u!r}], "
        f"needs a number beyond float64")


def _pow_single_star(I: Star, p: int, lp_solver: str) -> Optional[Star]:
    if I is None or I.dim == 0:
        return I
    N, n = I.dim, I.num_generators
    lbs, ubs = _entry_ranges(I, lp_solver)
    radius_in = np.asarray(I.rounding_radius, dtype=np.float64).reshape(-1)

    # Only an entry with no generator has a range of width 0: every other
    # range is padded by at least 2e-7.
    const_mask = np.abs(ubs - lbs) < 1e-12
    vary = np.where(~const_mask)[0]
    m = len(vary)

    # The radius: every entry moves by at most its slope bound on the range
    # widened by the input's radius, times that radius.
    extent = _add_dir(np.maximum(np.abs(lbs), np.abs(ubs)), radius_in, 1.0)
    radius = _slope_times(extent, p, radius_in)

    V1 = np.zeros((N, n + 1))
    values = _powers(lbs[const_mask], p)
    V1[const_mask, 0] = values
    # The value of a constant is exact at 0 and within its error bound
    # elsewhere. A value beyond float64 has an infinite bound, refused here
    # with every other radius beyond float64.
    radius[const_mask] = _add_dir(
        radius[const_mask],
        np.where(lbs[const_mask] == 0.0, 0.0, _power_error(values)), 1.0)
    for i in np.flatnonzero(~np.isfinite(radius)):
        raise _beyond_float64(p, int(i), lbs[i], ubs[i])
    V2 = np.zeros((N, m))
    V2[vary, np.arange(m)] = 1.0
    new_V = np.hstack([V1, V2])

    if m == 0:
        # The predicate system is the input's.
        return Star._trusted(new_V, I.C, I.d, I.predicate_lb, I.predicate_ub,
                             rounding_radius=radius)

    C_old = (np.asarray(I.C, dtype=np.float64).reshape(-1, n)
             if np.asarray(I.C).size else np.zeros((0, n)))
    d_old = (np.asarray(I.d, dtype=np.float64).reshape(-1, 1)
             if np.asarray(I.d).size else np.zeros((0, 1)))
    rows, rhs = [], []
    if C_old.shape[0]:
        rows.append(np.hstack([C_old, np.zeros((C_old.shape[0], m))]))
        rhs.append(d_old)

    f_l, f_u = _powers(lbs[vary], p), _powers(ubs[vary], p)
    z_lb, z_ub = _range_of_power(lbs[vary], ubs[vary], p, f_l, f_u)
    beyond = np.flatnonzero(~(np.isfinite(z_lb) & np.isfinite(z_ub)))
    if beyond.size:
        idx = int(vary[beyond[0]])
        raise _beyond_float64(p, idx, lbs[idx], ubs[idx])
    # The term magnitude bounds sum_j |V_ij| |a_j| over the predicate box,
    # which the stored-row slack of every new row needs.
    magnitude, weight = I._term_magnitude()
    even = (p % 2 == 0)
    tangents = p - 1 <= _EXACT_WHOLE

    for j, idx in enumerate(vary):
        l, u = lbs[idx], ubs[idx]
        Vrow = I.V[idx, 1:n + 1]
        cval = I.V[idx, 0]
        fl, fu = f_l[j], f_u[j]
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            # The slope of x ** 0 is 0, also at 0, where 0 ** -1 is not a number.
            dfl, dfu = ((p * l ** (p - 1), p * u ** (p - 1)) if tangents and p
                        else (0.0, 0.0))
            secant = (fu - fl) / (u - l)
        row_rules = _relaxation_rows(l, u, cval, fl, fu, dfl, dfu, secant, p,
                                     even, tangents)
        for slope, z_coef, terms, raise_by in row_rules:
            # z_coef z + slope * (Vrow a) <= sum(terms) + raise_by, with the
            # right-hand side summed in the order of the terms.
            with np.errstate(over='ignore', invalid='ignore'):
                coef = slope * Vrow
                value = terms[0] + terms[1] + terms[2]
            if not (np.all(np.isfinite(coef)) and np.isfinite(value)):
                raise _beyond_float64(p, int(idx), l, u)
            size = _add_dir(_mul_dir(abs(slope), magnitude[idx], 1.0),
                            _add_dir(_add_dir(abs(terms[0]), abs(terms[1]), 1.0),
                                     abs(terms[2]), 1.0), 1.0)
            slack = stored_row_slack(size, 2, 3, reach=weight)
            bound = _add_dir(_add_dir(value, raise_by, 1.0), slack, 1.0)
            if not np.isfinite(bound):
                # The slack is infinite where the row reaches a predicate
                # variable without a finite bound, or where its size is
                # beyond float64: the row then states nothing.
                continue
            r = np.zeros(n + m)
            r[:n] = coef
            r[n + j] = z_coef
            _append_row(rows, rhs, r, float(bound))

    new_C = append_rows(np.vstack(rows) if rows else np.zeros((0, n + m)), I)
    new_d = np.vstack(rhs) if rhs else np.zeros((0, 1))

    if I.predicate_lb is not None:
        plb = np.asarray(I.predicate_lb, dtype=np.float64).reshape(-1, 1)
        pub = np.asarray(I.predicate_ub, dtype=np.float64).reshape(-1, 1)
    else:
        plb = np.full((n, 1), -np.inf)
        pub = np.full((n, 1), np.inf)
    new_plb = np.vstack([plb, z_lb.reshape(-1, 1)])
    new_pub = np.vstack([pub, z_ub.reshape(-1, 1)])
    return Star._trusted(new_V, new_C, new_d, new_plb, new_pub,
                         rounding_radius=radius)


def _relaxation_rows(l, u, c, fl, fu, dfl, dfu, secant, p, even, tangents):
    """The rows of one entry with range [l, u], x = c + g a, as
    (slope, z_coef, terms, raise_by): the row
    z_coef z + slope (g a) <= sum(terms) + raise_by, where the three terms
    are float64 products of the computed powers fl, fu, slopes dfl, dfu,
    chord slope `secant` and the center c, and raise_by bounds, from
    above, what the errors of those numbers can cost the row over [l, u].

    A tangent at a with computed slope t and value fa holds the graph
    within err(fa) + err(t) (u - l): by convexity t x - x ** p is at most
    t a - a ** p + |t - p a ** (p - 1)| |x - a|. A chord anchored at the
    computed fl holds a convex graph once it holds both ends, since the
    chord minus a convex function is concave; the same with the signs
    turned for a concave graph.
    """
    err_l, err_u = float(_power_error(fl)), float(_power_error(fu))
    if l == 0.0:
        err_l = 0.0                                # 0 ** p is exact
    if u == 0.0:
        err_u = 0.0
    width_up = float(_add_dir(u, -l, 1.0))
    width_down = float(_add_dir(u, -l, -1.0))
    rows = []

    def tangent_raise(a, fa, t, err_a):
        err_t = float(_power_error(t, float(_mul_dir(float(p) + 1.0, _ETA, 1.0))))
        if a == 0.0:
            err_t = 0.0                            # the slope at 0 is exact
        return float(_add_dir(err_a, _mul_dir(err_t, width_up, 1.0), 1.0))

    with np.errstate(over='ignore', invalid='ignore'):
        if even or l >= 0:                         # convex on [l, u]
            if tangents:
                for a, fa, t, err_a in ((l, fl, dfl, err_l), (u, fu, dfu, err_u)):
                    # z >= f(a) + t (x - a), stored as
                    # t (g a) - z <= t a - f(a) - t c
                    rows.append((t, -1.0, (t * a, -fa, -(t * c)),
                                 tangent_raise(a, fa, t, err_a)))
            # z <= fl + secant (x - l): the chord holds f(u) once it is
            # raised by f(u) - fl - secant (u - l), with secant (u - l)
            # bounded below.
            span = float(_mul_dir(secant, width_down if secant >= 0 else width_up, -1.0))
            at_u = float(_add_dir(_add_dir(_add_dir(fu, err_u, 1.0), -fl, 1.0), -span, 1.0))
            rows.append((-secant, 1.0, (fl, -(secant * l), secant * c),
                         max(0.0, err_l, at_u)))
        elif u <= 0:                               # concave on [l, u]
            if tangents:
                for a, fa, t, err_a in ((l, fl, dfl, err_l), (u, fu, dfu, err_u)):
                    # z <= f(a) + t (x - a), stored as
                    # z - t (g a) <= f(a) - t a + t c
                    rows.append((-t, 1.0, (fa, -(t * a), t * c),
                                 tangent_raise(a, fa, t, err_a)))
            # z >= fl + secant (x - l), with secant (u - l) bounded above.
            span = float(_mul_dir(secant, width_up if secant >= 0 else width_down, 1.0))
            at_u = float(_add_dir(_add_dir(fl, span, 1.0),
                                  -float(_add_dir(fu, -err_u, -1.0)), 1.0))
            rows.append((secant, -1.0, (secant * l, -fl, -(secant * c)),
                         max(0.0, err_l, at_u)))
        # else: p odd and l < 0 < u, the box of z alone.
    return rows


def _append_row(rows, rhs, row, val):
    rows.append(row.reshape(1, -1))
    rhs.append(np.array([[val]], dtype=np.float64))


# --------------------------------------------------------------------------
# Zono / Box
# --------------------------------------------------------------------------

def pow_zono_approx(layer, sets: List, node: NodeInputs,
                    options: RuleOptions) -> List:
    """x ** p on zonotopes and image zonotopes: an enclosure of the image.

    Each entry gets a generator of its own that spans the range of x ** p
    over the bounds of the entry; the input generators are dropped. In
    real arithmetic the result is the box of these ranges, which holds the
    image.

    The result is sound in floating point: the bounds of the input hold its
    rounding radius, the ends of each range are moved outward by the error
    bound of the power, and the center and generators are rounded so that
    the stored zonotope holds that box (outward_center_radius). The result
    therefore has the rounding radius 0.

    Args:
        layer: The module of the node. Not read: the exponent is an input of
            the graph node, not an attribute of the module.
        sets: The input zonotopes. An image zonotope gives an image
            zonotope of the same height, width and channels.
        node: The exponent p, which must be a non-negative whole number, as
            _node_exponent reads it.
        options: Not read.

    Returns:
        One zonotope per input zonotope, in the order of the input.

    Raises:
        NotImplementedError: The exponent is 0 or no non-negative whole number;
            UnsupportedError (a NotImplementedError) where it is an integer
            that float64 does not hold (an odd one above 2**53, for example).
        ValueError: The range of x ** p on an entry is beyond float64, which
            a zonotope cannot hold.

    A node `c ** x` gives the box of its ranges in the same way.
    """
    base = _node_base(node)
    if base is None:
        sets, p = _node_exponent(sets, node)
        if p == 1:
            return list(sets)
        _refuse_zero(p)
    out = []
    for z in sets:
        lb, ub = z.bounds()
        lb = np.asarray(lb, dtype=np.float64).reshape(-1)
        ub = np.asarray(ub, dtype=np.float64).reshape(-1)
        if base is None:
            zlo, zhi = _range_of_power(lb, ub, p, _powers(lb, p), _powers(ub, p))
        else:
            zlo, zhi = _exponential_ends(base, lb, ub, 'zonotope')
        beyond = np.flatnonzero(~(np.isfinite(zlo) & np.isfinite(zhi)))
        if beyond.size:
            i = int(beyond[0])
            raise ValueError(
                f"Pow of a zonotope: x ** {p} on entry {i}, whose range is "
                f"[{lb[i]!r}, {ub[i]!r}], is beyond float64")
        c, rad = outward_center_radius(zlo, zhi)
        c = c.reshape(-1, 1)
        if isinstance(z, ImageZono):
            out.append(ImageZono._trusted(
                c, np.diag(rad), z.height, z.width, z.num_channels,
                rounding_radius=np.zeros((z.height, z.width, z.num_channels))))
        else:
            out.append(Zono._trusted(c, np.diag(rad), rounding_radius=np.zeros(c.shape[0])))
    return out


def pow_box_exact(layer, sets: List, node: NodeInputs,
                  options: RuleOptions) -> List:
    """x ** p on boxes: the range of x ** p over each entry's interval.

    In real arithmetic this is the image of the box. In floating point each
    end is moved outward by the error bound of the power that gave it, so
    the stored box holds the image. An end beyond float64, or an infinite
    end of the input, gives an infinite end.

    Args:
        layer: The module of the node. Not read: the exponent is an input of
            the graph node, not an attribute of the module.
        sets: The input boxes.
        node: The exponent p, which must be a non-negative whole number, as
            _node_exponent reads it.
        options: Not read.

    Returns:
        One box per input box, in the order of the input.

    Raises:
        NotImplementedError: The exponent is 0 or no non-negative whole number;
            UnsupportedError (a NotImplementedError) where it is an integer
            that float64 does not hold (an odd one above 2**53, for example).
    """
    base = _node_base(node)
    if base is None:
        sets, p = _node_exponent(sets, node)
        if p == 1:
            return list(sets)
        _refuse_zero(p)
    out = []
    for b in sets:
        lo = np.asarray(b.lb, dtype=np.float64).flatten()
        hi = np.asarray(b.ub, dtype=np.float64).flatten()
        if base is None:
            zlo, zhi = _range_of_power(lo, hi, p, _powers(lo, p), _powers(hi, p))
        else:
            zlo, zhi = _range_of_exponential(base, lo, hi)
        out.append(Box._trusted(zlo.reshape(-1, 1), zhi.reshape(-1, 1)))
    return out
