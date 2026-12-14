"""A finite, proven box for the predicate variables of a star.

Interval bounds over a star are undefined where a predicate variable has an
infinite bound: 0 * inf is NaN, and a NaN bound reads as a stably active
neuron. Reach and the verifiers therefore ask for a finite predicate box
first (`Star.with_finite_predicate_box`). This module computes that box from
the arrays of the star, so that every star type can use it.

The box is computed by LP and then proven. An LP optimum is the solver's
word: a face taken from it and moved out by a fixed pad was measured to
leave members out when the rows are badly scaled. `_proven_box` holds the
proof, and `_proven_empty` the one for a system that the LPs call infeasible.
"""

import logging
from fractions import Fraction
from typing import List, Optional, Tuple

import numpy as np

from n2v.utils import lpsolver
from n2v.utils.ns_certificate import _add_dir, outward_interval_bounds

logger = logging.getLogger(__name__)

# How far the computed faces are moved out before they are proven, relative to
# 1 + |face|. A box that is not proven at one margin is tried at the next;
# after the last one it is refused. The first margin sits above the pad of an
# LP bound (1e-7), so an accurate solve on a system with an interior passes
# at once. The large margins are for a system so thin that no point of it can
# be checked in float64: its rows are loosened for the proof, and a loosened
# sliver can be many times longer than the sliver.
_FACE_MARGINS = (1e-6, 1e-4, 1e-2, 1.0, 1e2)


class NoFiniteBox(ValueError):
    """No proven finite predicate box exists for the system that was given."""


def finite_predicate_box(
    C: np.ndarray,
    d: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    lp_solver: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """A finite box that holds every point of `{a : C a <= d, lb <= a <= ub}`.

    A box that is finite already is returned as it is, with no LP. Otherwise
    each infinite side is computed as an LP optimum over the whole system, and
    the result is proven before it is returned (`_proven_box`), so the system
    cut by the new box is the same set. Finite sides are never changed.

    Args:
        C: The rows, (m, n) float64; m may be 0.
        d: The right-hand sides, (m,).
        lb, ub: The box, (n,) each; an entry may be infinite.
        lp_solver: The solver of the second solve of each side (None is the
            one set with n2v.set_lp_solver). The first solve and the proof
            always run on HiGHS.

    Returns:
        `(lb, ub, empty)`. With `empty` False, the finite box. With `empty`
        True, the system has no point, with a proof (`_proven_empty`), and
        the box is the one that was given.

    Raises:
        NoFiniteBox: a variable is unbounded over the system, the LPs gave no
            answer or contradict each other, they call the system infeasible
            and emptiness is not proven, or the computed box is not proven.
            Nothing can be computed soundly over such a system.
        ValueError: the box holds NaN, or a row or right-hand side is not
            finite. NaN is corrupted data, not a bound.
    """
    if np.isnan(lb).any() or np.isnan(ub).any():
        raise ValueError(
            "the star's predicate box contains NaN -- corrupted bounds, not an interval; refusing "
            "to compute a finite box (a failure of an LP over NaN must never pass for emptiness)")
    if np.all(np.isfinite(lb)) and np.all(np.isfinite(ub)):
        return lb, ub, False
    if not (np.all(np.isfinite(C)) and np.all(np.isfinite(d))):
        raise ValueError(
            "the star's C/d rows contain non-finite entries -- refusing to compute a finite "
            "predicate box over a corrupted polytope")

    faces = _faces_by_lp(C, d, lb, ub, lp_solver)
    if faces is None:
        if _proven_empty(C, d, lb, ub, lp_solver):
            return lb, ub, True
        raise NoFiniteBox(
            "the bound LP reported the star's predicate polytope infeasible, but emptiness could "
            "not be confirmed with a proof: no trustworthy finite predicate box exists")
    new_lb, new_ub = _proven_box(C, d, lb, ub, *faces)
    return new_lb, new_ub, False


def _faces_by_lp(C, d, lb, ub, lp_solver):
    """The infinite sides of `[lb, ub]` as padded LP optima over the system.

    Each side is solved twice, with presolve off (`_solve_lp_careful`) and
    with the caller's solver, and the more outward optimum is kept: on badly
    conditioned rows either solve can stop inside the true range by more than
    the pad. The box is then widened to hold every solution point the solves
    returned, since each of them is a point of the system up to the solver's
    tolerance.

    Returns:
        `(new_lb, new_ub, points)`, where `points` are the solution points,
        or None when the solves of a side call the system infeasible and
        none of them found an optimum.

    Raises:
        NoFiniteBox: a variable is reported unbounded, the solves of a side
            gave no answer, or a computed lower bound lies above its upper
            bound (the LPs contradict each other).
    """
    n = lb.size
    rows, rhs = (C, d) if C.shape[0] else (None, None)
    new_lb, new_ub = lb.copy(), ub.copy()
    points: List[np.ndarray] = []
    for j in range(n):
        for minimize, bound in ((True, new_lb), (False, new_ub)):
            if np.isfinite(bound[j]):
                continue
            f = np.zeros(n)
            f[j] = 1.0
            solves = [
                lpsolver._solve_lp_careful(f, rows, rhs, lb, ub, minimize=minimize),
                lpsolver.solve_lp(f, rows, rhs, lb=lb, ub=ub, lp_solver=lp_solver,
                                  minimize=minimize),
            ]
            statuses = [status for _, _, status, _ in solves]
            optimal = [(x, value) for x, value, status, _ in solves
                       if status in ('optimal', 'optimal_inaccurate')
                       and value is not None and np.isfinite(value)]
            if 'unbounded' in statuses:
                raise NoFiniteBox(
                    f"predicate variable {j} is reported unbounded over the star's predicate "
                    f"polytope (statuses {statuses!r}): no trustworthy finite predicate box "
                    f"exists, and the certified bound engines require one")
            if not optimal:
                if 'infeasible' in statuses:
                    return None
                raise NoFiniteBox(
                    f"the bound LPs for predicate variable {j} failed (statuses {statuses!r}): "
                    f"no trustworthy finite predicate box exists, and the certified bound "
                    f"engines require one")
            # The more outward optimum. An 'infeasible' from the other solve
            # is outvoted by it: emptiness is never claimed without a proof.
            values = [value for _, value in optimal]
            value = min(values) if minimize else max(values)
            pad = lpsolver._lp_pad(value)
            bound[j] = value - pad if minimize else value + pad
            points += [np.asarray(x, dtype=np.float64).reshape(-1)
                       for x, _ in optimal if x is not None]

    # A lower bound above an upper bound is an empty box, which every
    # specification would read as UNSAT. On a system the LPs did not call
    # infeasible it can only mean that they contradict each other.
    crossed = np.flatnonzero(new_lb > new_ub)
    if crossed.size:
        raise NoFiniteBox(
            f"the bound LPs contradict each other on predicate variables {crossed.tolist()} "
            f"(lower bound above upper bound): no trustworthy finite predicate box exists")

    points = [p for p in points if p.size == n and np.all(np.isfinite(p))]
    if points:
        low = np.min(points, axis=0)
        high = np.max(points, axis=0)
        low = low - lpsolver._lp_pad(low)
        high = high + lpsolver._lp_pad(high)
        computed_lb, computed_ub = ~np.isfinite(lb), ~np.isfinite(ub)
        new_lb[computed_lb] = np.minimum(new_lb[computed_lb], low[computed_lb])
        new_ub[computed_ub] = np.maximum(new_ub[computed_ub], high[computed_ub])
    return new_lb, new_ub, points


def _proven_box(C, d, lb, ub, new_lb, new_ub, points):
    """A box that is proven to hold the system, from the candidate
    `[new_lb, new_ub]`.

    The proof. Write P for `{a : C a <= d, lb <= a <= ub}` and B for a finite
    box that equals `[lb, ub]` on its finite sides. Suppose P has a point in
    B, and on every other side of B the range of that variable over P cut by B
    stays strictly inside. Then P lies in B: P is convex, so a point of P
    outside B would be joined to the point inside by a segment of P, the
    segment would leave B through one of those sides, and the range over the
    cut would reach that side.

    Both premises are checked by machine. The ranges come from `lp_bounds`,
    which proves each bound from the solver's multipliers over the finite box
    B. The point inside is `x`, a point of the candidate that an LP places
    as far inside the rows as it can (`_central_point`): its rows are
    evaluated with outward rounding, and a row it misses is loosened by the
    amount it misses (`_loosened`). The loosened system contains P and
    provably holds `x`, so a box proven to hold the loosened system holds P.
    For a P with an interior, `x` meets every row and nothing is loosened.

    B is the candidate with its computed sides moved out by a margin: a
    solver returns a face that lies within its tolerance of the optimum as
    the optimum itself, so without a margin the ranges would touch the
    sides. Once P is known to lie in B, the proven range of a variable over
    P cut by B is its range over P. Those ranges are the box that is
    returned: it is tighter than B, and proven as well.

    Raises:
        NoFiniteBox: the box is not proven at the largest margin.
    """
    n = lb.size
    computed_lb, computed_ub = ~np.isfinite(lb), ~np.isfinite(ub)
    rows, rhs = None, None
    if C.shape[0]:
        x = _central_point(C, d, new_lb, new_ub)
        if x is None:
            x = np.mean(points, axis=0) if points else 0.5 * (new_lb + new_ub)
            x = np.clip(x, new_lb, new_ub)
        rows, rhs = C, _loosened(C, d, x)

    sides = ([(j, True) for j in np.flatnonzero(computed_lb)]
             + [(j, False) for j in np.flatnonzero(computed_ub)])
    objectives = []
    for j, _ in sides:
        f = np.zeros(n)
        f[j] = 1.0
        objectives.append(f)
    flags = [minimize for _, minimize in sides]

    for margin in _FACE_MARGINS:
        out_lb = np.where(computed_lb, new_lb - margin * (1.0 + np.abs(new_lb)), lb)
        out_ub = np.where(computed_ub, new_ub + margin * (1.0 + np.abs(new_ub)), ub)
        if not (np.all(np.isfinite(out_lb)) and np.all(np.isfinite(out_ub))):
            continue
        ranges = lpsolver.lp_bounds(objectives, rows, rhs, out_lb, out_ub, flags)
        if all(_is_proven(bound) and (bound.value > out_lb[j] if minimize
                                      else bound.value < out_ub[j])
               for (j, minimize), bound in zip(sides, ranges)):
            break
        logger.debug("the predicate box is not proven with its computed faces moved out by "
                     "%g (1 + |face|)", margin)
    else:
        raise NoFiniteBox(
            f"the computed predicate box could not be proven to hold the star's predicate "
            f"polytope, with its faces moved out by up to {_FACE_MARGINS[-1]:g} (1 + |face|): "
            f"no trustworthy finite predicate box exists")

    if rows is not None and np.any(rhs != d):
        # The ranges above are those of the loosened system. The system
        # itself lies in the box now, so its own ranges are proven too.
        own = lpsolver.lp_bounds(objectives, C, d, out_lb, out_ub, flags)
        ranges = [mine if _is_proven(mine) else loose for mine, loose in zip(own, ranges)]
    proven_lb, proven_ub = lb.copy(), ub.copy()
    for (j, minimize), bound in zip(sides, ranges):
        (proven_lb if minimize else proven_ub)[j] = bound.value
    return proven_lb, proven_ub


def _is_proven(bound) -> bool:
    """Whether an answer of `lp_bounds` is a bound that holds whatever the
    accuracy of the solve was."""
    return bound.status == 'optimal' and bound.proven


def _proven_empty(C, d, lb, ub, lp_solver) -> bool:
    """Whether `{a : C a <= d, lb <= a <= ub}` has no point, with a proof.

    A proof of emptiness needs a finite box: the certificate of the LP layer
    bounds each variable's term by the ends of its box. The system gets one
    here although it has no point to start from. Its rows are loosened until
    they provably hold a point (`_loosened`), the loosened system gets its
    proven box as every system with a point does, and the system that was
    given lies in the loosened one, so it lies in that box. Over the box the
    LP layer decides (`check_feasibility`, which answers "empty" from a
    checked certificate where HiGHS returns one).

    A loosened system that is unbounded has no box. The solver's dual ray
    may still refute the system in exact arithmetic (`_refuted_exactly`).

    False means that emptiness is not proven.
    """
    if np.any(lb > ub):
        return True
    if not C.shape[0]:
        return False
    x = _central_point(C, d, lb, ub)
    if x is None:
        x = np.clip(np.zeros(lb.size), lb, ub)
    loose = _loosened(C, d, x)
    try:
        faces = _faces_by_lp(C, loose, lb, ub, lp_solver)
        if faces is None:
            return _refuted_exactly(C, d, lb, ub)
        box_lb, box_ub = _proven_box(C, loose, lb, ub, *faces)
    except NoFiniteBox as refusal:
        logger.debug("no finite box for a proof of emptiness: %s", refusal)
        return _refuted_exactly(C, d, lb, ub)
    return not lpsolver.check_feasibility(A=C, b=d, lb=box_lb, ub=box_ub)


def has_checked_point(C, d, lb, ub) -> bool:
    """Whether a point of `{a : C a <= d, lb <= a <= ub}` is found and checked.

    The point is the one an LP places as far inside the rows as it can
    (`_central_point`), moved into the box. It counts only when every row
    holds at it with the rounding of the row sums accounted for
    (`_loosened` moves no right-hand side). True is a proof that the set
    has a point. False says nothing: a set that is thin or that has points
    on its border alone gives no point that can be checked.
    """
    if np.any(lb > ub) or np.isnan(lb).any() or np.isnan(ub).any():
        return False
    x = _central_point(C, d, lb, ub) if C.shape[0] else None
    if x is None:
        x = np.clip(np.zeros(lb.size), lb, ub)
    if not np.all(np.isfinite(x)):
        return False
    return not C.shape[0] or bool(np.array_equal(_loosened(C, d, x), d))


def _refuted_exactly(C, d, lb, ub) -> bool:
    """Whether the solver's dual ray refutes `{a : C a <= d, lb <= a <= ub}`
    in exact arithmetic.

    For multipliers `y >= 0`, every point of the system has
    `(C'y)'a <= y'd`. So the system is empty when the least value of
    `(C'y)'a` over the box lies above `y'd`. Over an infinite side that
    least value is finite only where the entry of `C'y` is exactly zero, or
    has the sign that needs the finite side, and float64 sums cannot
    promise an exact zero. The sums are therefore taken in fractions. A
    float is an exact rational, and any nonnegative `y` serves, so the
    solver's ray is used as it comes; either sign of it is tried, since the
    conventions differ.

    A ray whose entries do not cancel exactly proves nothing here, and the
    answer is False.
    """
    status, ray = lpsolver._feasibility_robust(C, d, lb, ub)
    if status != 'infeasible' or ray is None:
        return False
    ray = np.nan_to_num(np.asarray(ray, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    rows = [[Fraction(v) for v in row] for row in C.tolist()]
    rhs = [Fraction(v) for v in d.tolist()]
    for sign in (1.0, -1.0):
        y = [Fraction(max(sign * v, 0.0)) for v in ray.tolist()]
        used = [i for i, weight in enumerate(y) if weight]
        if not used:
            continue
        least = Fraction(0)
        for j in range(lb.size):
            entry = sum(y[i] * rows[i][j] for i in used)
            if entry == 0:
                continue
            end = lb[j] if entry > 0 else ub[j]
            if not np.isfinite(end):
                break
            least += entry * Fraction(float(end))
        else:
            if least > sum(y[i] * rhs[i] for i in used):
                return True
    return False


def _central_point(C, d, lb, ub) -> Optional[np.ndarray]:
    """A point of the box `[lb, ub]` that an LP places as far inside the rows
    `C a <= d` as it can, or None when the LP finds no optimum.

    The LP minimizes `s` over `C a - s w <= d` with `s >= -1`, where `w_i`
    is the sum of the absolute entries of row i. A negative optimum is a
    point at distance `-s` or more from every row; a positive one is the
    point that misses the rows by the least. Either serves the proofs of this
    module, which check the point themselves: a point well inside needs no
    loosening, and a near one keeps the loosened system small.
    """
    n = lb.size
    objective = np.zeros(n + 1)
    objective[n] = 1.0
    rows = np.hstack([C, -np.abs(C).sum(axis=1, keepdims=True)])
    x, _, status, _ = lpsolver._solve_lp_careful(
        objective, rows, d, np.append(lb, -1.0), np.append(ub, np.inf), minimize=True)
    if status != 'optimal' or x is None:
        return None
    point = np.asarray(x, dtype=np.float64).reshape(-1)[:n]
    if not np.all(np.isfinite(point)):
        return None
    return np.clip(point, lb, ub)


def _loosened(C, d, x) -> np.ndarray:
    """Right-hand sides `d' >= d` with `C x <= d'` in exact arithmetic: each
    row that `x` misses is moved out by a rigorous bound on what it misses."""
    # outward_interval_bounds over the box [x, x] bounds C x - d from above.
    _, excess = outward_interval_bounds(-d, C, x, x)
    return _add_dir(d, np.maximum(excess, 0.0), 1.0)


def box_cut_by_single_entry_rows(C, d, lb, ub) -> Tuple[np.ndarray, np.ndarray]:
    """The box `[lb, ub]` cut by every row of `C a <= d` that has a single
    nonzero entry.

    Such a row reads `c a_j <= d_i`: an upper side `d_i / c` of variable j
    for a positive c, a lower side for a negative one. The quotient is taken
    in fractions and rounded outward, so each side holds every point of its
    row. A row whose right-hand side is infinite, or whose quotient is
    beyond the largest float, states no finite side and is passed over.

    Returns:
        `(lb, ub)`, new arrays. A lower side above its upper side means that
        the rows contradict each other: the system has no point.
    """
    lb, ub = lb.copy(), ub.copy()
    nonzero = C != 0
    for i in np.flatnonzero(nonzero.sum(axis=1) == 1):
        if not np.isfinite(d[i]):
            continue
        j = int(np.flatnonzero(nonzero[i])[0])
        c = float(C[i, j])
        exact = Fraction(float(d[i])) / Fraction(c)
        try:
            side = float(exact)
        except OverflowError:
            continue
        if c > 0:
            if Fraction(side) < exact:
                side = float(np.nextafter(side, np.inf))
            ub[j] = min(ub[j], side)
        else:
            if Fraction(side) > exact:
                side = float(np.nextafter(side, -np.inf))
            lb[j] = max(lb[j], side)
    return lb, ub
