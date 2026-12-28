"""The phase decisions that the rules of ReLU, LeakyReLU and Sign share.

A neuron is below zero, above zero or crossing zero over a star. These helpers
give the range of a neuron that decides it, intersect the given bounds of a
layer with a star's own enclosure, keep a neuron whose range ends within the
LP pad of 0 in one star, and settle a thin neuron on a certificate of
emptiness. The rule files relu_reach.py, leakyrelu_reach.py and sign_reach.py
use them.
"""

import logging
from fractions import Fraction
from typing import Optional

import numpy as np

from n2v.sets import Star
from n2v.utils.lpsolver import LPFailure, _bound_lp_solver, _exact_dual_bound, _lp_pad
from n2v.utils.predicate_cone import append_rows

logger = logging.getLogger(__name__)

# SOUNDNESS: an LP optimum that decides a neuron's phase is padded outward by
# _lp_pad and solved with HiGHS (_bound_lp_solver); both live in
# n2v.utils.lpsolver, shared with every other op that uses LP optima as bounds.


def intersect_precomputed(lb, ub, precomputed_bounds, pad: bool = False):
    """The interval enclosure `(lb, ub)` of a star intersected with the
    given bounds of its layer, `precomputed_bounds = (pre_lb, pre_ub)` (from
    the bound pre-pass, or a caller such as nn/bab.py).

    Returns `(lb, ub)` in the shape of the inputs: per neuron the larger
    lower and the smaller upper bound of the two, or the star's own
    `(lb, ub)` unchanged where the given bounds are dropped. With
    `pad=True` the given bounds are first widened outward by the LP pad
    (the exact paths, where they only save LPs); the approximate paths use
    them as given.

    Given bounds that hold every point of the star meet its own enclosure in
    every neuron. When the intersection is crossed in any neuron (its lower
    bound above its upper bound), the given bounds describe other neurons
    (for example a pre-pass that laid an image out in another order) or the
    star is empty: the given bounds of the whole layer are dropped, with a
    warning, and the star's own enclosure is returned. A NaN bound is
    ignored. Given bounds of another size raise `ValueError` (numpy would
    broadcast a size-1 array to every neuron).

    A caller may rely on this: the result holds every point that both the
    star's enclosure and the given bounds hold, and where the intersection
    is crossed in any neuron it is the star's own enclosure in every neuron.
    Given bounds that leave out points of the star while still meeting its
    enclosure in every neuron are not detected; the caller hands over bounds
    that hold the star.
    """
    shape = np.shape(lb)
    lb = np.asarray(lb, dtype=np.float64).reshape(-1)
    ub = np.asarray(ub, dtype=np.float64).reshape(-1)
    pre_lb, pre_ub = precomputed_bounds
    pre_lb = np.asarray(pre_lb, dtype=np.float64).reshape(-1)
    pre_ub = np.asarray(pre_ub, dtype=np.float64).reshape(-1)
    if pre_lb.size != lb.size or pre_ub.size != lb.size:
        raise ValueError(
            f"precomputed bounds have {pre_lb.size}/{pre_ub.size} entries but "
            f"the layer has {lb.size} neurons")
    if pad:
        pre_lb = pre_lb - _lp_pad(pre_lb)
        pre_ub = pre_ub + _lp_pad(pre_ub)
    new_lb = np.fmax(lb, pre_lb)
    new_ub = np.fmin(ub, pre_ub)
    disjoint = new_lb > new_ub
    if np.any(disjoint):
        logger.warning(
            f"precomputed bounds miss the star's own enclosure at "
            f"{int(np.count_nonzero(disjoint))} of {lb.size} neurons (the "
            f"bounds describe other neurons, or the star is empty); "
            f"ignoring them for this layer")
        return lb.reshape(shape), ub.reshape(shape)
    return new_lb.reshape(shape), new_ub.reshape(shape)


def _certified_empty(I: Star, lp_solver: Optional[str]) -> bool:
    """Whether `I` is shown empty: True only where `Star.is_empty` answers
    True, which that method gives as a proven answer. False where it answers False, and where no solve decides
    the question (`LPFailure`), which is not evidence of emptiness. A caller
    drops `I` only on True."""
    try:
        return I.is_empty(lp_solver=lp_solver)
    except LPFailure as e:
        logger.debug(f'emptiness check undecided ({e}); keeping the star')
        return False


# A proven end of a range that is closer to 0 than this fraction of the other
# end lies within the error of its proof: the proof of the LP layer matches
# the optimum of a well-conditioned LP to about 1e-11 of its numbers.
_PROOF_ERROR = 1e-9


def within_proof_error(near: float, far: float) -> bool:
    """Whether the proven end `near` of a range lies within the error of its
    proof of 0, measured against the other end `far` (_PROOF_ERROR). Such an
    end may be 0 itself."""
    return bool(np.isfinite(far) and abs(near) <= _PROOF_ERROR * abs(far))


def within_pad_of_zero(end: float) -> bool:
    """Whether the padded end `end` of a range (`phase_range`) lies within
    twice its LP pad of 0: the LP optimum behind it can then be 0 itself, or
    on the other side of 0."""
    return bool(abs(end) <= 2.0 * _lp_pad(end))


def proven_on_side(star: Star, index: int, side: int) -> bool:
    """Whether entry `index` of every stored point of `star` is at or above
    0 (`side` +1) or at or below 0 (`side` -1), proven in exact arithmetic
    (`lpsolver._exact_dual_bound`). False means that no proof was found.

    A bound that the LP layer proves in float64 is rounded outward, so it
    cannot show that a range ends at 0 itself. This proof can, where the
    solver's multipliers are the exact ones: for a range that a row of the
    star ends at 0. It reads the stored arrays of `star`, not its rounding
    radius.
    """
    if star.num_generators == 0:
        c = float(star.V[index, 0])
        return c >= 0 if side == 1 else c <= 0
    rows = star.C if star.C.shape[0] else None
    rhs = star.d.reshape(-1) if star.C.shape[0] else None
    bound = _exact_dual_bound(star.V[index, 1:], rows, rhs, star.predicate_lb, star.predicate_ub,
                              minimize=side == 1)
    if bound is None:
        return False
    end = Fraction(float(star.V[index, 0])) + bound
    return end >= 0 if side == 1 else end <= 0


def phase_range(I: Star, index: int, lp_solver: Optional[str]):
    """The range of entry `index` over the star `I`, for deciding the phase of
    that neuron.

    Returns None only when the LPs give no optimum and `I` is shown empty
    (`_certified_empty`); an empty `I` can also give a range. Otherwise
    returns `(lo, hi, pad_lo, pad_hi)` with `lo <= x <= hi` for every point
    `x` of `I` as stored:

    - an entry with no nonzero generator gives its center value as both
      bounds, with zero pads;
    - otherwise the LP minimum and maximum (solved with HiGHS whatever
      `lp_solver` names, unless it names a HiGHS variant), each moved
      outward by its LP pad `pad_lo` or `pad_hi`;
    - where the LPs give no optimum and `I` is not shown empty: the outward
      interval bound over the predicate box (`Star._stored_estimate`), or
      `(-inf, inf)` when `I` has no predicate box, with zero pads. The
      neuron is then undecided, never dropped.

    A nonzero `pad_lo` or `pad_hi` lets a caller tell a bound that lies
    within its pad of 0 (where the sign of the LP optimum is not reliable)
    from a decided one. The range is that of the stored arrays of `I`: it
    does not hold the rounding radius of `I` in that entry.
    """
    row = I.V[index, 1:]
    if not np.any(row != 0):
        c = float(I.V[index, 0])
        return c, c, 0.0, 0.0

    solver = _bound_lp_solver(lp_solver)
    xmin, xmax = I._stored_range(index, solver)
    if xmin is None or xmax is None:
        if _certified_empty(I, solver):
            return None
        if I.predicate_lb is None or I.predicate_ub is None:
            return -np.inf, np.inf, 0.0, 0.0
        lo, hi = I._stored_estimate([index])
        return float(lo[0]), float(hi[0]), 0.0, 0.0

    pad_lo, pad_hi = _lp_pad(xmin), _lp_pad(xmax)
    return xmin - pad_lo, xmax + pad_hi, pad_lo, pad_hi


def phase_sliver_star(I: Star, index: int, row_scale: float, width: float) -> Star:
    """The star `I` with entry `index` scaled by `row_scale` (center and
    generators) and one new predicate variable `t` in
    `[min(0, width), max(0, width)]` added to that entry; every other entry,
    row and bound of `I` stays.

    This keeps a neuron whose LP bound lies within its pad of 0 in one star:
    the entry is the map of one phase of `x` plus `t`, which covers the
    other phase over the band of width `|width|` that the LP cannot rule
    out (for example ReLU with an LP minimum `lo` in `[-pad, pad)`:
    `y = x + t` with `t` in `[0, -lo]`, since `relu(x) - x = max(0, -x)` is
    at most `-lo`). The caller chooses `row_scale` and `width` so that the
    band holds the other phase. The result is wider than the image by at
    most `|width|`, in that one entry.

    The bounds of `t` go into the predicate box when `I` has one, and in two
    constraint rows when it has none. The result is built with the public
    `Star` constructor: it has a rounding radius of 0.
    """
    t_lb, t_ub = min(0.0, width), max(0.0, width)

    new_V = np.hstack([I.V, np.zeros((I.dim, 1))])
    new_V[index, :-1] = row_scale * new_V[index, :-1]
    new_V[index, -1] = 1.0

    new_C = append_rows(np.hstack([I.C, np.zeros((I.C.shape[0], 1))]), I)
    new_d = I.d
    if I.predicate_lb is not None and I.predicate_ub is not None:
        new_pred_lb = np.vstack([I.predicate_lb, [[t_lb]]])
        new_pred_ub = np.vstack([I.predicate_ub, [[t_ub]]])
    else:
        # no predicate box to carry the bounds of t: add them as rows
        rows = np.zeros((2, I.num_generators + 1))
        rows[0, -1] = -1.0
        rows[1, -1] = 1.0
        new_C = append_rows(np.vstack([new_C, rows]), I)
        new_d = np.vstack([I.d, [[-t_lb], [t_ub]]])
        new_pred_lb = new_pred_ub = None

    return Star(new_V, new_C, new_d, new_pred_lb, new_pred_ub)


def thin_neuron_side(I: Star, index: int, xmin: float, xmax: float,
                      pad_lo: float, pad_hi: float,
                      lp_solver: Optional[str]) -> Optional[int]:
    """The side of 0 that entry `index` of `I` keeps, for a neuron whose
    padded range `[xmin, xmax]` (with the pads `pad_lo`, `pad_hi`, as
    `phase_range` returns them) lies within the pads of 0.

    Such a neuron is split by the exact rules. When the LP optimum before
    the pad lies on one side of 0, the child on the other side is usually
    empty. Returns +1 (the entry is at least 0) or -1 (at most 0) only when
    `I` cut by the row of the other side is shown empty (`_certified_empty`);
    otherwise None, and the caller splits. The cut is on the stored arrays
    of `I`; the rounding radius of `I` is not read.
    """
    solver = _bound_lp_solver(lp_solver)
    c = I.V[index, 0]
    row = I.V[index, 1:I.num_generators + 1].reshape(1, -1)
    for side, raw_on_side, a, b in ((1, xmin + pad_lo >= 0, row, -c),
                                    (-1, xmax - pad_hi <= 0, -row, c)):
        if raw_on_side:
            # the other side: row * alpha <= -c (x <= 0) or >= -c (x >= 0)
            other = Star(I.V, append_rows(np.vstack([I.C, a]), I), np.vstack([I.d, [[b]]]),
                         I.predicate_lb, I.predicate_ub)
            if _certified_empty(other, solver):
                return side
    return None


def get_maxs(
    star: Star,
    indices: np.ndarray,
    lp_solver: Optional[str],
    fallback: np.ndarray,
) -> np.ndarray:
    """Upper bounds of the entries `indices` of `star`, for phase decisions.

    Per entry, the LP maximum (solved with HiGHS whatever `lp_solver` names,
    unless it names a HiGHS variant) moved outward by its LP pad, and capped
    by `fallback`. An entry whose LP gives no optimum keeps its `fallback`,
    and so does an entry whose padded maximum is NaN.

    A caller may rely on this: where `fallback` is an upper bound of the
    stored arrays of `star` in each entry, so is the result. The bounds do
    not hold the rounding radius of `star`.

    Args:
        star: The star.
        indices: The entries, one array of indices.
        lp_solver: The LP solver the caller names.
        fallback: An upper bound per index (for example the interval
            estimate), used where the LP gives no optimum and as a cap.

    Returns:
        One upper bound per index, a float64 array.
    """
    solver = _bound_lp_solver(lp_solver)
    fallback = np.asarray(fallback, dtype=np.float64).reshape(-1)
    xmax = fallback.copy()

    for i, idx in enumerate(indices):
        result = star._stored_max(int(idx), solver)
        if result is not None:
            xmax[i] = np.fmin(result + _lp_pad(result), fallback[i])

    return xmax


def get_mins(
    star: Star,
    indices: np.ndarray,
    lp_solver: Optional[str],
    fallback: np.ndarray,
) -> np.ndarray:
    """Lower bounds of the entries `indices` of `star`, for phase decisions.

    Per entry, the LP minimum (solved with HiGHS whatever `lp_solver` names,
    unless it names a HiGHS variant) moved outward by its LP pad, and
    raised to `fallback` where that is larger. An entry whose LP gives no
    optimum keeps its `fallback`, and so does an entry whose padded minimum
    is NaN.

    A caller may rely on this: where `fallback` is a lower bound of the
    stored arrays of `star` in each entry, so is the result. The bounds do
    not hold the rounding radius of `star`.

    Args:
        star: The star.
        indices: The entries, one array of indices.
        lp_solver: The LP solver the caller names.
        fallback: A lower bound per index (for example the interval
            estimate), used where the LP gives no optimum and as a floor.

    Returns:
        One lower bound per index, a float64 array.
    """
    solver = _bound_lp_solver(lp_solver)
    fallback = np.asarray(fallback, dtype=np.float64).reshape(-1)
    xmin = fallback.copy()

    for i, idx in enumerate(indices):
        result = star._stored_min(int(idx), solver)
        if result is not None:
            xmin[i] = np.fmax(result - _lp_pad(result), fallback[i])

    return xmin
