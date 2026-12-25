"""Bounds that hold in exact arithmetic, computed in float64 (CPU, NumPy).

Each function returns a bound on a quantity that is defined in real numbers:
the range of an affine row over a box, the optimum of an LP. It computes in
round-to-nearest float64 and moves its result outward by a proven bound on
the rounding error, so the bound holds for the set as defined and not for
its rounded image.

Functions
    - ``outward_interval_bounds``: the range of ``c + V alpha`` over a box,
      each end moved only by the rounding of the terms it sums (the range
      estimates of ``Star`` and ``ImageStar``, the bounds of ``Zono``).
    - ``outward_interval_slack``: one symmetric slack for a caller that
      computes the round-to-nearest range itself (the row slack of the
      emptiness proof in ``lpsolver``).
    - ``outward_spec_rows``: the rows ``H y <= g`` of an unsafe region written
      over the predicate variables, with the right-hand side moved outward
      (``Star.intersect_half_space`` and the violation LP).
    - ``ns_bound`` and ``ns_bounds_population``: the Neumaier-Shcherbina
      bound on the optimum of one LP and of many. It turns the approximate
      multipliers of any solver into a proven bound. ``lpsolver`` takes it
      behind every HiGHS optimum and behind its proof of emptiness; the GPU
      bounds of the refinement engine return it as their value.
    - ``_add_dir``, ``_mul_dir``, ``_div_dir``, ``_widen_sum``,
      ``_widen_relative``: directed rounding for elementwise interval
      arithmetic (the interval pre-pass and the reach of a ``Box``).
    - ``rounded_sum_error``, ``stored_row_slack``, ``outward_ends``: the
      error model, one function per bound. A caller that rounds a sum of
      its own takes its error term from them and does not build one from
      the constants below.
    - ``require_gradual_underflow``: the check that the process computes in
      the floating-point mode that the bounds assume.
    - ``exact_float64``: the data as float64, refused where float64 would
      round a number.

The Neumaier-Shcherbina bound
    For ``max c'x`` subject to ``A x <= b``, ``Aeq x = beq`` and
    ``lb <= x <= ub``, take any ``y >= 0`` and any ``z``, and let
    ``r = c - A'y - Aeq'z`` (the reduced cost). For every feasible ``x``::

        c'x  =  b'y + beq'z + r'x - y'(b - A x)  <=  b'y + beq'z + r'x

    and ``r'x`` over the box is at most ``sum_j max(r_j lb_j, r_j ub_j)``.
    Nothing is asked of the multipliers but the sign of ``y``, so a poor
    pair only loosens the bound. A minimum is bounded as ``-max (-c)'x``.

Rounding
    The argument assumes IEEE binary64 with round to nearest, gradual
    underflow (subnormal numbers are not flushed to zero) and no extended
    precision. A sum of ``k`` products, added in any order, is then within
    ``gamma_k`` times the sum of the magnitudes of its terms of its exact
    value, plus what its products lose to underflow (``gamma_k = k u /
    (1 - k u)``, ``u = 2^-53``, ``eta = 2^-1074``; Higham, Accuracy and
    Stability of Numerical Algorithms, section 3.1). A product that
    underflows loses at most ``eta / 2``, and the additions after it can
    grow that by the factor ``1 + gamma_(k-1)``; the functions charge a
    whole ``eta`` for each product. They add such a bound outward,
    multiplied by ``_SAFETY``. For a range over a box the move is
    ``_SAFETY * gamma_(k+1)`` relative to the magnitudes summed: about
    1e-13 for 200 terms. For the bound on an LP it grows with the
    magnitudes of the rows and their multipliers times the reach of the
    box, not with the optimum.

    Nothing here can see the rounding mode. Underflow can be checked, and
    ``require_gradual_underflow`` does: with tiny numbers flushed to zero a
    bound can be wrong without notice.

    Rows computed in one call can differ in the last bits from the same rows
    computed one at a time, because the matrix products group their sums
    differently. Both results hold.

Types of the data
    Every function computes in float64 and proves its bound for the numbers
    it computed with. Data of another type are read as given where every
    number is a float64 number (float32, float16, integers that float64
    holds) and refused where one is not (``exact_float64``): a rounded
    ``np.longdouble`` can leave the bound inside the exact value. The
    multipliers of an LP are exempt, because any multipliers give a valid
    bound.

Values that are not finite
    No function returns NaN. NaN fails every comparison, so a NaN bound can
    read as a decided one. A bound that cannot be computed (an overflow, a
    NaN in the data) is the infinity that claims nothing. An infinite end of
    a box is allowed; it makes a bound infinite where the bound needs that
    end.
"""

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from n2v.errors import N2VError

# Unit roundoff for IEEE-754 binary64 (round to nearest). One ULP of relative
# error per elementary operation is bounded by ``u``.
_U = 2.0 ** -53
# The factor on every error bound. An error bound is itself computed in
# floating point: from magnitudes that are rounded sums, by a rounded
# product, and it is added to the value with one more rounding. A factor
# slightly above 1 covers all of that; 4 leaves room and costs nothing that
# a verdict notices.
_SAFETY = 4.0
# Smallest positive subnormal binary64. With gradual underflow a product that
# lands in the subnormal range carries an absolute error of at most half of
# this on top of the relative ``u`` (sums carry none), so ``gamma_k`` alone
# does not bound a sum of tiny products. Made from its bits: Python computes
# 2.0 ** -1074 when it compiles the file, and where tiny numbers are flushed
# to zero at that moment, a 0 stays in the bytecode cache for later runs.
_ETA = float(np.array([1], dtype=np.uint64).view(np.float64)[0])
# A computed product of at least this magnitude did not underflow: the
# smallest normal binary64 is 2^-1022.
_UNDERFLOW_RANGE = 2.0 ** -1021
# Row block of the interval kernels, in matrix elements (16 MB of float64):
# bounds their temporaries independently of the size of the set.
_ROW_BLOCK_ELEMS = 1 << 21
# Column 0 of the (rows, 2) interval-kernel arrays is the lower bound (moved
# toward -inf), column 1 the upper bound (moved toward +inf).
_DIRECTION = np.array([-1.0, 1.0])


def _gamma(k: int) -> float:
    """Higham's ``gamma_k = k u / (1 - k u)`` for one count ``k``, the
    relative error bound of a sum of ``k`` products."""
    ku = k * _U
    # Guard against the (astronomically unlikely) k u >= 1 for huge k.
    return ku / (1.0 - ku) if ku < 1.0 else np.inf


def _gamma_rows(k):
    """``gamma_(k+1)`` for an array ``k`` of counts: the bound for a row of
    ``k`` products and one constant term. Note the index: ``_gamma(k)`` is
    ``gamma_k``."""
    ku = (k + 1) * _U
    return np.where(ku < 1.0, ku / (1.0 - ku), np.inf)


def _row_blocks(G, width):
    """Yield ``(row_slice, block)`` over the rows of ``G`` (shape
    ``(..., n)``) flattened to ``(-1, n)``, sized so that ``(block, width)``
    temporaries stay near ``_ROW_BLOCK_ELEMS`` elements.

    The blocks are views when the leading axes of ``G`` merge without a copy
    (a C-ordered basis). Otherwise (e.g. a transposed ImageStar basis) each
    block is gathered on its own, so the whole tensor is never copied.
    """
    lead = G.shape[:-1]
    rows = int(np.prod(lead))
    step = max(1, _ROW_BLOCK_ELEMS // max(width, 1))
    dims = [(d, st) for d, st in zip(lead, G.strides[:-1]) if d != 1]
    mergeable = all(s0 == s1 * d1 for (_, s0), (d1, s1) in zip(dims, dims[1:]))
    G2 = G.reshape(rows, G.shape[-1]) if mergeable else None
    for start in range(0, rows, step):
        sl = slice(start, min(start + step, rows))
        if G2 is not None:
            yield sl, G2[sl]
        else:
            yield sl, G[np.unravel_index(np.arange(sl.start, sl.stop), lead)]


# ---------------------------------------------------------------------------
# The error model: one function per bound
# ---------------------------------------------------------------------------

# Every integer of at most this magnitude is a float64 number.
_EXACT_INTEGERS = 2.0 ** 53


def exact_float64(name: str, value) -> np.ndarray:
    """``value`` as a float64 array that holds the same numbers.

    The functions of this module compute in float64 and prove their bounds
    for the numbers they computed with. A float64, float32 or float16 array
    converts without change, and so does an integer that float64 can hold.
    Any other number would be rounded on the way in, and the bound would
    then hold for the rounded number and not for the one given. NaN and the
    infinities convert as they are; each function has its own rule for
    them.

    Args:
        name: What the array is called in the error message.
        value: An array, or anything ``np.asarray`` reads as one.

    Raises:
        ValueError: an entry is not a float64 number: a ``np.longdouble``
            with more digits or a wider range, an integer that float64
            rounds.
    """
    given = np.asarray(value)
    kind = given.dtype.kind
    if kind == "f" and given.dtype.itemsize <= 8:
        # float64, float32 and float16: every value is a float64 number.
        return given.astype(np.float64, copy=False)
    with np.errstate(over="ignore", invalid="ignore"):
        converted = given.astype(np.float64)
    if kind in "biu" and np.all(np.abs(converted) < _EXACT_INTEGERS):
        return converted
    # Python compares an integer, a float and an extended float by value,
    # without rounding either side.
    same = converted.astype(object) == given.astype(object)
    if not np.all(same | np.isnan(converted)):
        raise ValueError(
            f"{name} holds a number that float64 cannot hold exactly (its "
            f"type is {given.dtype}); convert the data to float64 first, so "
            f"that the bound is about the numbers you chose")
    return converted


def rounded_sum_error(magnitude, products, terms):
    """A bound on the rounding error of a sum that was computed in float64.

    The sum has ``terms`` terms. ``products`` of them are products of two
    float64 numbers, each rounded once; the others are float64 numbers as
    given. The terms are added in any order. With ``M`` the sum of the
    magnitudes of the exact terms, the computed sum is within ::

        gamma_terms * M  +  (1 + gamma_terms) * products * eta / 2

    of the exact one (module docstring, "Rounding"). The value returned is
    ``_SAFETY * (gamma_terms * magnitude + products * eta)``.

    The factor ``_SAFETY`` covers three roundings on top of that bound: of
    a ``magnitude`` that the caller computed in float64 as the sum of the
    magnitudes of the same terms, of the arithmetic of this function, and
    of the one addition that applies the result to the sum. It does so for
    fewer than 2^51 terms.

    A sum of one term that is not a product is that term, and its bound is
    exactly 0. The bound is never NaN: where it cannot be computed (a
    magnitude that is NaN, an overflow) it is ``+inf``.

    Args:
        magnitude: The sum of the magnitudes of the terms, or a number
            above it.
        products: How many of the terms are products.
        terms: How many terms the sum has, the products included.

    Returns:
        The bound as a float64 array; the three arguments broadcast.
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    products = np.asarray(products)
    terms = np.asarray(terms)
    with np.errstate(over="ignore", invalid="ignore"):
        error = _SAFETY * (_gamma_rows(terms - 1) * magnitude
                           + products * _ETA)
    error = np.where((products == 0) & (terms <= 1), 0.0, error)
    return np.where(np.isnan(error), np.inf, error)


def stored_row_slack(magnitude, products, terms, reach=0.0):
    """The slack that keeps a stored row from cutting off a point of the
    exact row.

    A row ``a'x <= b`` is stored: each coefficient and the right-hand side
    were computed in float64, as sums of at most ``terms`` terms of which
    at most ``products`` are products (see ``rounded_sum_error``). The exact
    row ``A'x <= B`` has the same sums without rounding. For every ``x``
    with ``|x_j| <= X_j`` ::

        A'x <= B   implies   a'x <= b + slack

    so a caller that adds the slack to the stored right-hand side loses no
    point of the exact row.

    The value returned is ``_SAFETY * (gamma_terms * magnitude + products *
    eta * (1 + reach))``. The factor ``1 + reach`` is what a bound on one
    computed sum does not have: a product that underflows inside a
    coefficient is off by up to ``eta / 2`` whatever its size, and ``x_j``
    multiplies that error.

    The slack is never NaN: where it cannot be computed (a magnitude or a
    reach that is NaN, an overflow) it is ``+inf``, and the row then states
    nothing.

    Args:
        magnitude: Per row, the sum over the variables of ``X_j`` times the
            magnitudes of the terms of coefficient ``j``, plus the
            magnitudes of the terms of the right-hand side. It may be
            computed in float64.
        products: The largest number of products in one stored number.
        terms: The largest number of terms in one stored number.
        reach: The sum of the ``X_j`` over the variables whose coefficient
            holds a product; 0 when only the right-hand side is rounded.

    Returns:
        The slack as a float64 array of the shape of ``magnitude``.
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        slack = _SAFETY * (_gamma_rows(np.asarray(terms) - 1) * magnitude
                           + products * _ETA * (1.0 + reach))
    return np.where(np.isnan(slack), np.inf, slack)


def outward_ends(lo, hi, error):
    """The interval ``[lo, hi]`` with each end moved outward by ``error``.

    ``lo`` and ``hi`` are the float64 values of two sums, and ``error`` is
    the bound of ``rounded_sum_error`` for them; its factor ``_SAFETY``
    also covers the rounding of the two additions made here. The interval
    returned then holds the exact values of both sums.

    No end is NaN. An end that is not finite, or whose error is not finite,
    becomes the infinity on its own side, which claims nothing.

    Returns:
        ``(lo - error, hi + error)`` as float64 arrays.
    """
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        usable = np.isfinite(error)
        return (np.where(usable & np.isfinite(lo), lo - error, -np.inf),
                np.where(usable & np.isfinite(hi), hi + error, np.inf))


# The two products of ``require_gradual_underflow``, written as bit patterns:
# a float written as ``2.0 ** -1074`` is itself computed, and comes out as 0
# in the mode that the check looks for. The products are exact, so the
# expected bits are known. First row: 2^-1022 * 0.5 = 2^-1023, a subnormal
# result (lost with flush-to-zero). Second row: 2^-1074 * 2^100 = 2^-974, a
# subnormal operand (lost with denormals-are-zero).
_TINY_OPERANDS = np.array([0x0010000000000000, 0x0000000000000001],
                          dtype=np.uint64).view(np.float64)
_TINY_FACTORS = np.array([0.5, 2.0 ** 100])
_TINY_PRODUCTS = np.array([0x0008000000000000, 0x0310000000000000],
                          dtype=np.uint64)


def require_gradual_underflow() -> None:
    """Raise unless tiny numbers keep their value in the calling thread.

    Every bound of this module assumes gradual underflow (module docstring,
    "Rounding"). A program can switch it off for speed:
    ``torch.set_flush_denormal(True)`` sets the processor's flush-to-zero
    and denormals-are-zero modes, and NumPy and Python floats then compute
    under them as well. A product in the subnormal range is then 0. That
    error is far above the ``eta / 2`` that the bounds allow for, so a bound
    can be wrong without any notice.

    The check is two products at the edge of the range, compared by their
    bits (a comparison of floats would itself read a subnormal as 0). It
    reads the mode at the time of the call and keeps no record, because the
    mode belongs to a thread and can change. It is meant for the places
    where a verdict is decided.

    Raises:
        N2VError: a product of tiny numbers lost its value.
    """
    products = (_TINY_OPERANDS * _TINY_FACTORS).view(np.uint64)
    if products.tolist() != _TINY_PRODUCTS.tolist():
        raise N2VError(
            "tiny numbers are flushed to zero in this thread (the "
            "flush-to-zero or denormals-are-zero mode of the processor is "
            "on, as after torch.set_flush_denormal(True)). The bounds of "
            "n2v assume gradual underflow and can be wrong in this mode. "
            "Switch it off, for example with torch.set_flush_denormal(False).")


def outward_interval_bounds(center, generators, lb, ub):
    """Rigorous interval enclosure of ``c + V alpha`` over the box
    ``lb <= alpha <= ub``, computed in round-to-nearest float64.

    Per output coordinate the lower bound is the sum
    ``c + sum_{g_j > 0} g_j lb_j + sum_{g_j < 0} g_j ub_j`` (the upper bound
    swaps the endpoints), and each direction is moved outward only by the
    rounding error of the terms that direction actually sums:

    - A product with a zero factor is an exact zero and adds no error. A
      direction whose products are all exact zeros is the exact center and is
      returned unchanged: a row with no nonzero generator, or the lower bound
      of a ReLU relaxation variable on ``[0, u]``.
    - A row with at most one nonzero generator whose chosen endpoint is ``0``
      or ``+-1`` is ``c + g`` with one rounding (the product is exact). The
      exact error of that addition is recovered with Knuth's TwoSum, and the
      bound moves to the adjacent float only when the error points inward.
      An exactly computed bound therefore stays exact, e.g. the lower bound 0
      of ``[0, 1]`` written as ``0.5 + 0.5 alpha``.
    - Otherwise a sum of ``k + 1`` terms (``k`` nonzero generators) is off by
      at most ``gamma_{k+1} * sum |terms|`` in any summation order (Higham's
      inner-product bound), plus half a subnormal per product that
      underflows. The bound moves by ``SAFETY`` times that.

    Without the outward move the interval can sit a few ulps INSIDE the true
    range, enough to classify a neuron whose true upper bound is +1e-17 as
    stably inactive (its output zeroed), which is an under-approximation. A
    move where the bound is exact costs no soundness but turns a neuron whose
    bound is exactly 0 into a crossing one (an extra split in exact reach).

    The enclosure is rigorous for ``c`` and ``V`` as given. It does not
    cover rounding committed by whatever computed them (e.g. the affine map
    of a Linear layer, done in round-to-nearest), so an exact bound here can
    still sit an ulp inside the range of the real-number network.

    Infinite box entries are handled: a zero generator times an infinite
    endpoint contributes 0 (not NaN); a nonzero one makes that direction
    infinite. Rows are processed in blocks, so the temporaries stay bounded
    however large the set is.

    Args:
        center: Centers, shape ``(...)``.
        generators: Generators, shape ``(..., nVar)``.
        lb, ub: Predicate box, ``nVar`` entries each.

    Returns:
        ``(lo, hi)``, float64 arrays of shape ``(...)`` with
        ``lo <= c + V alpha <= hi`` for every ``alpha`` in the box.
    """
    G = exact_float64("generators", generators)
    out_shape = G.shape[:-1]
    n = G.shape[-1]
    rows = int(np.prod(out_shape))
    c = np.broadcast_to(exact_float64("center", center),
                        out_shape).reshape(-1)
    if n == 0 or rows == 0:
        return c.reshape(out_shape).copy(), c.reshape(out_shape).copy()

    # Row 0 holds lb, row 1 ub; every quantity below is such a pair.
    B = np.vstack([exact_float64("lb", lb).reshape(-1),
                   exact_float64("ub", ub).reshape(-1)])
    finite = np.isfinite(B)
    has_inf = not finite.all()
    if has_inf:
        B = np.where(finite, B, 0.0)
    absB = np.abs(B)
    # One matrix product of the positive and one of the negative generator
    # parts against these column pairs gives every per-row quantity at once.
    # A sum of nonnegative indicator-weighted generators is > 0 exactly when
    # some generator of that sign meets a flagged endpoint.
    #   pair 0  endpoint values (infinite entries zeroed, flagged by pair 4)
    #   pair 1  endpoint magnitudes (term magnitudes)
    #   pair 2  endpoint != 0 (the product is not an exact zero)
    #   pair 3  endpoint not in {0, +-1} (the product may round)
    #   pair 4  endpoint infinite (only when the box has one)
    nonzero = (B != 0.0) | ~finite
    cols = [B, absB, nonzero, nonzero & (absB != 1.0) & finite]
    if has_inf:
        cols.append(~finite)
    M = np.vstack(cols).T.astype(np.float64)

    bounds = np.empty((rows, 2))
    # Overflow is not an error here: an overflowing sum or magnitude makes
    # that direction infinite (see ``_outward_both``).
    with np.errstate(over="ignore", invalid="ignore"):
        for sl, blk in _row_blocks(G, max(n, M.shape[1])):
            m = blk.shape[0]
            # (m, pair, side): side 0 feeds the lower bound, side 1 the upper.
            # A positive generator meets lb in the lower bound, a negative one
            # ub, so the negative part's sides are swapped.
            P = (np.maximum(blk, 0.0) @ M).reshape(m, -1, 2)
            N = (np.minimum(blk, 0.0) @ M).reshape(m, -1, 2)[:, :, ::-1]
            bounds[sl] = _outward_both(
                c[sl][:, None], P[:, 0] + N[:, 0], P[:, 1] - N[:, 1],
                (P[:, 2] > 0.0) | (N[:, 2] < 0.0),
                (P[:, 3] > 0.0) | (N[:, 3] < 0.0),
                ((P[:, 4] > 0.0) | (N[:, 4] < 0.0)) if has_inf else None,
                np.count_nonzero(blk, axis=1)[:, None])
    return (bounds[:, 0].reshape(out_shape).copy(),
            bounds[:, 1].reshape(out_shape).copy())


def _outward_both(c, part, gen_mag, live, may_round, unbounded, k):
    """Both directions of :func:`outward_interval_bounds` for a block of rows.

    ``part``, ``gen_mag``, ``live``, ``may_round`` and ``unbounded`` are
    ``(rows, 2)`` (lower, upper): the generator part of the sum, its sum of
    term magnitudes, a product that is not an exact zero, a product whose
    endpoint is not in ``{0, +-1}``, and a nonzero generator on an infinite
    endpoint. ``c`` is the center and ``k`` the nonzero generators, ``(rows,
    1)``.
    """
    val = c + part
    # The center and k products: k + 1 terms.
    err = rounded_sum_error(np.abs(c) + gen_mag, k, k + 1)
    slack = np.where(live, err, 0.0)
    out = val + _DIRECTION * slack
    # Overflowing or infinite terms: the only honest bound is infinite.
    bad = np.isinf(slack) | np.isnan(out)
    # At most one nonzero generator and an exact product: ``part`` is exact,
    # so the only rounding is ``c + part`` and TwoSum gives its exact error.
    single = (k <= 1) & ~may_round & np.isfinite(val)
    if single.any():
        rows, side = np.nonzero(single)
        cs, ps, vs = c[rows, 0], part[rows, side], val[rows, side]
        d = _DIRECTION[side]
        bb = vs - cs
        rounding = (cs - (vs - bb)) + (ps - bb)    # exact: (cs + ps) - vs
        out[rows, side] = np.where(d * rounding > 0.0,
                                   np.nextafter(vs, d * np.inf), vs)
        # TwoSum is error-free unless an intermediate overflows.
        bad[rows, side] = ~np.isfinite(rounding)
    if unbounded is not None:
        bad |= unbounded
    return np.where(bad, _DIRECTION * np.inf, out)


def outward_interval_slack(center_abs, generators, lb, ub):
    """Rigorous symmetric outward slack for an interval bound of
    ``c + V alpha`` over the box ``lb <= alpha <= ub`` that the CALLER
    computes in round-to-nearest float64.

    A row with ``k`` nonzero generators is a ``(k + 1)``-term sum; its
    forward error is at most ``gamma_{k+1}`` times the sum of the absolute
    values of its terms (plus the underflow term, see ``_ETA``). Subtracting
    the returned slack from the lower bound and adding it to the upper bound
    makes the interval a rigorous enclosure. A row with no nonzero generator
    is the exact center and gets zero slack. :func:`outward_interval_bounds`
    is tighter (it charges each direction only for its own terms and keeps
    exactly computed bounds exact) and is what the set classes use. The
    certified emptiness check in ``n2v.utils.lpsolver`` (``_careful_emptiness``,
    behind ``confirm_infeasible`` and ``check_feasibility``) slackens its rows
    with this function.

    Shapes: ``center_abs`` (...,), ``generators`` (..., nVar), ``lb``/``ub``
    (nVar,). Infinite box entries are handled: a zero generator times an
    infinite bound contributes 0 (not NaN); a nonzero one yields an infinite
    slack, i.e. an unbounded coordinate, which is the truthful answer. The
    slack is never NaN: a row with a generator or a center that is not
    finite gets ``+inf``.
    """
    G = exact_float64("generators", generators)
    out_shape = G.shape[:-1]
    n = G.shape[-1]
    rows = int(np.prod(out_shape))
    absmax = np.maximum(np.abs(exact_float64("lb", lb).ravel()),
                        np.abs(exact_float64("ub", ub).ravel()))
    finite = np.isfinite(absmax)
    cols = [np.where(finite, absmax, 0.0)]
    if not finite.all():
        cols.append(~finite)
    M = np.stack(cols, axis=1).astype(np.float64)
    mag = np.zeros(rows)
    unbounded = np.zeros(rows, dtype=bool)
    k = np.zeros(rows, dtype=np.int64)
    c_abs = np.broadcast_to(exact_float64("center_abs", center_abs),
                            out_shape).reshape(-1)
    # Overflow yields an infinite slack, which is the honest answer.
    with np.errstate(over="ignore", invalid="ignore"):
        # Row blocks keep the |V| temporary bounded (no full-size copies).
        for sl, blk in _row_blocks(G, max(n, M.shape[1])):
            R = np.abs(blk) @ M
            mag[sl] = R[:, 0]
            if M.shape[1] > 1:
                unbounded[sl] = R[:, 1] > 0.0
            k[sl] = np.count_nonzero(blk, axis=1)
        magnitude = c_abs + mag
        magnitude[unbounded] = np.inf
    # The center and k products: k + 1 terms. A magnitude that is NaN comes
    # from data that is not finite (inf * 0, a NaN entry) and gives +inf.
    return rounded_sum_error(magnitude, k, k + 1).reshape(out_shape)


def outward_spec_rows(H, g, V, pred_lb=None, pred_ub=None):
    """Rows of ``H (c + V' alpha) <= g`` over the predicate variables, with the
    right-hand side inflated OUTWARD by a rigorous bound on the rounding of
    ``H V'`` and ``g - H c``.

    Returns ``(H_alpha, rhs)`` with ``H_alpha = H @ V'`` (k, nVar) and
    ``rhs = g - H c + slack`` (k,). Any emptiness / disjointness certificate
    that is rigorous for the returned rows is then valid for the star and
    halfspace AS DEFINED: without the slack, a set that touches the halfspace
    at exact margin 0 is routinely rounded 1e-17 into "disjoint", and a
    rigorous certificate (Farkas/NS) then proves the wrong system empty --
    a false UNSAT (measured: the fc662_s8_touch golden case).

    The slack is ``SAFETY * (gamma_{dim+nVar+2} * (|H||c| + |g| + (|H||V'|)|alpha|_max)
    + (dim+nVar+2) * eta * (1 + sum |alpha|_max))`` per row. The ``eta``
    term is the absolute error of products that underflow (see ``_ETA``),
    which the relative term does not bound: with subnormal products it
    rounds to zero, and a touching set was then declared disjoint. The
    ``|alpha|_max`` parts are charged for each predicate variable whose two
    bounds are finite. The rounding of a coefficient of a variable with no
    finite bound cannot be charged to the right-hand side, so a row with a
    nonzero product on such a variable gets the right-hand side ``+inf``.

    The right-hand side is never NaN. One that cannot be computed (an
    overflow, a NaN or ``+inf`` in ``g``, or the row over an unbounded
    variable above) is ``+inf``: the row then holds everywhere, which
    claims nothing. A row with ``g = -inf``, which no point satisfies,
    keeps ``-inf``.
    """
    H = exact_float64("H", H)
    g = exact_float64("g", g).reshape(-1)
    V = exact_float64("V", V)
    with np.errstate(over="ignore", invalid="ignore"):
        H_alpha, rhs = _spec_rows(H, g, V, pred_lb, pred_ub)
    rhs = np.where(np.isfinite(rhs), rhs, np.inf)
    return H_alpha, np.where(g == -np.inf, -np.inf, rhs)


def _spec_rows(H, g, V, pred_lb, pred_ub):
    """The arithmetic of ``outward_spec_rows``, on float64 arrays."""
    c = V[:, 0]
    Vg = V[:, 1:]
    H_alpha = H @ Vg
    rhs = g - H @ c
    absH = np.abs(H)
    magnitude = absH @ np.abs(c) + np.abs(g)
    # Each entry of H c and of H V' sums ``dim`` products; an underflowed
    # product is off by up to eta/2 absolutely, and the H V' part is scaled
    # by |alpha| <= |alpha|_max.
    reach = 0.0
    unbounded = np.zeros(H.shape[0], dtype=bool)
    if Vg.shape[1]:
        products = absH @ np.abs(Vg)
        if pred_lb is None or pred_ub is None:
            absmax = np.full(Vg.shape[1], np.inf)
        else:
            absmax = np.maximum(np.abs(exact_float64("pred_lb", pred_lb).ravel()),
                                np.abs(exact_float64("pred_ub", pred_ub).ravel()))
        finite = np.isfinite(absmax)
        magnitude = magnitude + products[:, finite] @ absmax[finite]
        reach = float(np.sum(absmax[finite]))
        unbounded = np.any(products[:, ~finite] != 0.0, axis=1)
    k_ops = V.shape[0] + Vg.shape[1] + 2
    rhs = rhs + stored_row_slack(magnitude, k_ops, k_ops, reach)
    return H_alpha, np.where(unbounded, np.inf, rhs)


def _one_block(n: int, name_A: str, name_b: str, A, b, y):
    """One block of rows of a single LP for ``ns_bound``: ``(A, b, y)`` of
    shapes ``(m, n)``, ``(m,)`` and ``(m,)`` in float64. Rows given without
    their right-hand side cannot be used and count as no rows; that leaves
    a bound for a larger feasible set, which still holds. Missing
    multipliers are zeros.

    Raises:
        ValueError: the rows do not have the shape ``(m, n)``. The same
            entries in another shape would be read as other rows.
    """
    if A is None or b is None or np.size(b) == 0:
        return np.zeros((0, n)), np.zeros(0), np.zeros(0)
    b = exact_float64(name_b, b).reshape(-1)
    A = exact_float64(name_A, A)
    if A.shape != (b.size, n):
        raise ValueError(
            f"{name_A} has shape {A.shape}; {b.size} rows over {n} variables "
            f"have shape ({b.size}, {n})")
    y = (np.zeros(b.size) if y is None
         else np.asarray(y, dtype=np.float64).reshape(-1))
    return A, b, y


def ns_bound(
    c: np.ndarray,
    y: Optional[np.ndarray],
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    minimize: bool = False,
    Aeq: Optional[np.ndarray] = None,
    beq: Optional[np.ndarray] = None,
    z: Optional[np.ndarray] = None,
) -> float:
    """A proven bound on ``min`` or ``max c'x`` subject to ``A x <= b``,
    ``Aeq x = beq`` and ``lb <= x <= ub`` (see the module docstring).

    Args:
        c: Objective, shape ``(n,)`` or ``(n, 1)``.
        y: Multipliers of the rows ``A x <= b``, shape ``(m,)`` or
            ``(m, 1)``; ``None`` or empty when there are no such rows. A
            negative entry and one that is not finite are taken as zero.
        A, b: The inequality rows; ``None`` for an LP on the box alone.
        lb, ub: The box, shape ``(n,)`` or ``(n, 1)``; ``None`` for no bound
            on that side. An entry may be infinite.
        minimize: True for a lower bound on the minimum, False for an upper
            bound on the maximum. In both senses the multipliers are those
            of the maximization the bound is proven for: of ``c'x`` itself,
            or of ``(-c)'x`` when ``minimize`` is True.
        Aeq, beq: The equality rows, if any.
        z: Multipliers of the equality rows, of either sign, shape ``(p,)``
            or ``(p, 1)``. One that is not finite is taken as zero.

    Returns:
        A float at or beyond the exact optimum (``>= max``, ``<= min``)
        whatever the multipliers are. It is ``+inf`` (``-inf`` for a
        minimum) where nothing is proven; never NaN.

    Raises:
        ValueError: the objective, the rows or the box hold a number that
            float64 cannot hold (``exact_float64``), or a block of rows
            does not have the shape ``(m, n)``.
    """
    c = exact_float64("c", c).reshape(-1)
    n = c.size
    lb = (np.full(n, -np.inf) if lb is None
          else exact_float64("lb", lb).reshape(-1))
    ub = (np.full(n, np.inf) if ub is None
          else exact_float64("ub", ub).reshape(-1))
    A, b, y = _one_block(n, "A", "b", A, b, y)
    Aeq, beq, z = _one_block(n, "Aeq", "beq", Aeq, beq, z)
    bound = ns_bounds_population(
        c[None, :, None], y[None, :, None], A[None], b[None], lb[None],
        ub[None], [minimize], Aeq=Aeq[None], beq=beq[None],
        Z=z[None, :, None])
    return float(bound[0, 0])


def _usable_rows(name_A: str, name_b: str, A, b, Y, nonnegative: bool):
    """One block of rows of a population as the proof can use it: ``(A, b,
    Y)`` in float64, shapes ``(B, m, n)``, ``(B, m)`` and ``(B, m, k)``.

    Weak duality holds for any multipliers, so one that cannot be used is
    replaced by zero, which only loosens the bound: a multiplier that is NaN
    or infinite, a negative one on an inequality (``nonnegative``), and
    every multiplier of a row with a coefficient or a right-hand side that
    is not finite. Such a row is zeroed as well, which keeps ``0 * inf`` out
    of the products; a row with the right-hand side ``+inf`` states nothing
    in any case.
    """
    A = exact_float64(name_A, A)
    b = exact_float64(name_b, b)
    Y = np.asarray(Y, dtype=np.float64)
    usable = np.isfinite(b) & np.isfinite(A).all(axis=2)
    Y = np.where(np.isfinite(Y) & usable[:, :, None], Y, 0.0)
    if nonnegative:
        Y = np.maximum(Y, 0.0)
    if not usable.all():
        A = np.where(usable[:, :, None], A, 0.0)
        b = np.where(usable, b, 0.0)
    return A, b, Y


def ns_bounds_population(
    C: np.ndarray,
    Y: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    minimize_flags: Sequence[bool],
    Aeq: Optional[np.ndarray] = None,
    beq: Optional[np.ndarray] = None,
    Z: Optional[np.ndarray] = None,
) -> np.ndarray:
    """The Neumaier-Shcherbina bounds of ``B`` LPs with ``k`` objectives
    each, in array operations (see the module docstring). ``ns_bound`` is
    this function for one LP and one objective.

    All arithmetic is float64, and the data must hold float64 numbers
    (``exact_float64``), so the proof is about the numbers the caller
    holds. The multipliers are converted as they come: any multipliers give
    a valid bound. Zero rows (``A`` row and ``b`` entry 0) and zero-width
    variables (``lb = ub = 0``) contribute nothing and may pad a population
    of LPs of different sizes.

    Args:
        C: Objectives, shape ``(B, n, k)``.
        Y: Multipliers of the inequality rows, shape ``(B, m, k)``. A
            negative entry and one that is not finite are taken as zero.
        A, b: Inequality rows ``A x <= b``, shapes ``(B, m, n)`` and
            ``(B, m)``.
        lb, ub: The boxes, shape ``(B, n)``. An entry may be infinite.
        minimize_flags: One flag per objective column, shared by the LPs:
            True for a lower bound on the minimum. The multipliers of such a
            column are those of the maximization of ``-c``.
        Aeq, beq: Equality rows ``Aeq x = beq``, shapes ``(B, p, n)`` and
            ``(B, p)``, if any.
        Z: Multipliers of the equality rows, of either sign, shape
            ``(B, p, k)``. One that is not finite is taken as zero. Without
            ``Z`` the equality rows are left out of the proof.

    Returns:
        The bounds, shape ``(B, k)``: each at or beyond the exact optimum of
        its LP, ``+inf`` (``-inf`` for a minimum) where nothing is proven,
        never NaN.

    Raises:
        ValueError: the objectives, the rows or the boxes hold a number
            that float64 cannot hold (``exact_float64``).
    """
    C = exact_float64("C", C)
    B, n, k = C.shape
    # The rows as one block W x (<= or =) h with the multipliers w.
    W, h, w = _usable_rows("A", "b", A, b, Y, nonnegative=True)
    if Aeq is not None and Z is not None and np.shape(Aeq)[1] > 0:
        Weq, heq, weq = _usable_rows("Aeq", "beq", Aeq, beq, Z,
                                     nonnegative=False)
        W = np.concatenate([W, Weq], axis=1)
        h = np.concatenate([h, heq], axis=1)
        w = np.concatenate([w, weq], axis=1)
    m = W.shape[1]
    # A NaN end of the box is no end. The ends get an axis for the objectives.
    lb = exact_float64("lb", lb)
    ub = exact_float64("ub", ub)
    lb = np.where(np.isnan(lb), -np.inf, lb)[:, :, None]
    ub = np.where(np.isnan(ub), np.inf, ub)[:, :, None]
    # min c'x = -max (-c)'x: bound the maximum of the flipped objective and
    # flip the result back.
    sign = np.where(np.asarray(minimize_flags, dtype=bool), -1.0, 1.0)
    G = C * sign[None, None, :]

    # Overflow, inf - inf and 0 * inf are expected below. Each ends in a
    # value that is not finite, and the last lines turn that into +inf.
    with np.errstate(all="ignore"):
        if m:
            # W'w and h'w, each a sum of m products. ``live`` counts the
            # products that are not exactly zero: only those can round or
            # underflow.
            Wt = np.transpose(W, (0, 2, 1))
            w_live = (w != 0.0).astype(np.float64)
            Wtw = Wt @ w
            err_Wtw = (_gamma(m) * (np.abs(Wt) @ np.abs(w))
                       + ((Wt != 0.0).astype(np.float64) @ w_live) * _ETA)
            hw = np.einsum("bm,bmk->bk", h, w)
            err_hw = (_gamma(m) * np.einsum("bm,bmk->bk", np.abs(h), np.abs(w))
                      + np.einsum("bm,bmk->bk", (h != 0.0).astype(np.float64),
                                  w_live) * _ETA)
        else:
            Wtw = err_Wtw = np.zeros((B, n, k))
            hw = err_hw = np.zeros((B, k))

        # The reduced cost; its exact value lies within err_r of r.
        r = G - Wtw
        err_r = err_Wtw + _U * np.abs(r)

        # The box term of a coordinate is max(r lb, r ub) for the exact
        # reduced cost. Three cases:
        #   - r is exactly zero (the objective entry is 0 and so is every
        #     product of its column): the term is 0 and no end of the box
        #     is needed, so an end may be infinite;
        #   - the sign of r is certain: the term is r times the end on that
        #     side, within err_r times that end's magnitude; the other end
        #     is not needed;
        #   - otherwise the exact reduced cost may point either way: the
        #     term is within err_r times the larger end's magnitude of the
        #     computed one (max(r lb, r ub) changes by at most that when r
        #     changes by err_r), and both ends are needed.
        exactly_zero = (r == 0.0) & (err_r == 0.0)
        certain = np.abs(r) > _SAFETY * err_r
        end = np.where(r >= 0.0, ub, lb)
        box = np.where(exactly_zero, 0.0, r * end)
        reach = np.where(certain, np.abs(end),
                         np.maximum(np.abs(lb), np.abs(ub)))
        # A product r * end in the subnormal range, and the error terms of
        # one, can lose up to eta each.
        underflow = np.where((reach != 0.0) & (np.abs(box) < _UNDERFLOW_RANGE),
                             2.0 * _ETA, 0.0)
        err_box = np.where(exactly_zero, 0.0,
                           _U * np.abs(box) + reach * err_r + underflow)

        # h'w and the n box terms, an (n + 1)-term sum.
        total = hw + np.sum(box, axis=1)
        err_sum = _gamma(n + 1) * (np.abs(hw) + np.sum(np.abs(box), axis=1))
        upper = total + _SAFETY * (err_hw + np.sum(err_box, axis=1) + err_sum)

    # A value that is not finite proves nothing: +inf is the upper bound
    # that claims nothing (NaN and -inf come from overflow, from an end of
    # the box that is needed and infinite, or from NaN in the data).
    upper = np.where(np.isfinite(upper), upper, np.inf)
    return upper * sign[None, :]


# ---------------------------------------------------------------------------
# Directed rounding for elementwise interval arithmetic (the IBP bound
# pre-pass and Box reach). Each helper returns a bound moved toward -inf
# (d = -1) or +inf (d = +1) past the round-to-nearest result, and leaves a
# result that is provably exact where it is. The operands are converted to
# float64 first (exact for float32 values), so the one rounding is a float64
# one and a one-ulp move covers it.
#
# A finite operation that overflows to +-inf is not exact: its exact value
# lies just beyond the largest finite double. ``nextafter`` toward the other
# side gives that largest double, a valid bound; the side of the overflow
# stays infinite.
#
# An operation with no value (``inf - inf``, ``inf / inf``, a zero divisor or
# a NaN operand) returns ``d * inf``, the bound that claims nothing, never NaN:
# NaN fails every comparison, so a NaN bound can read as a decided one.
# ---------------------------------------------------------------------------

def _add_dir(a: np.ndarray, b: np.ndarray, d: float) -> np.ndarray:
    """``a + b`` rounded toward ``d * inf``. TwoSum gives the exact error of
    the one rounding, so the result moves one ulp only when that error points
    past it (an exact sum stays exact)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        s = a + b
        bb = s - a
        err = (a - (s - bb)) + (b - bb)    # exact: (a + b) - s
        out = np.where(d * err > 0.0, np.nextafter(s, d * np.inf), s)
        finite_in = np.isfinite(a) & np.isfinite(b)
        # A finite sum that overflowed (see above).
        out = np.where(finite_in & ~np.isfinite(s),
                       np.nextafter(s, d * np.inf), out)
    # An infinite operand gives an infinite (exact) sum; a TwoSum
    # intermediate that overflowed leaves the error unknown, and ``inf - inf``
    # has no value, so those bounds become infinite.
    return np.where((finite_in & np.isfinite(s) & ~np.isfinite(err))
                    | np.isnan(s), d * np.inf, out)


def _add_dir_scalar(a: float, b: float, d: float) -> float:
    """_add_dir for two numbers, returned as a float: the same result to
    the bit, without the cost of array operations on one entry. For a sum
    that runs once per LP bound."""
    a, b = float(a), float(b)
    s = a + b
    if math.isnan(s):
        return d * math.inf
    if math.isinf(s):
        # An infinite operand gives an exact infinite sum; a finite sum that
        # overflowed steps back toward the side it is rounded to.
        return s if math.isinf(a) or math.isinf(b) else math.nextafter(s, d * math.inf)
    bb = s - a
    err = (a - (s - bb)) + (b - bb)    # exact: (a + b) - s
    if not math.isfinite(err):
        return d * math.inf
    return math.nextafter(s, d * math.inf) if d * err > 0.0 else s


def _mul_dir(a: np.ndarray, b: np.ndarray, d: float) -> np.ndarray:
    """``a * b`` rounded toward ``d * inf``: a product with a zero or +-1
    factor, or with an infinite factor, is exact; any other moves one ulp
    (one rounding, including underflow to 0 and overflow to +-inf). A zero
    times an infinite factor is 0, not NaN, as in ``outward_interval_bounds``:
    an infinite interval endpoint stands for unbounded reals, and 0 times
    any real is 0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        aa, ab = np.abs(a), np.abs(b)
        zero_inf = ((aa == 0.0) & np.isinf(b)) | (np.isinf(a) & (ab == 0.0))
        p = np.where(zero_inf, 0.0, a * b)
        exact = ((aa == 0.0) | (ab == 0.0) | (aa == 1.0) | (ab == 1.0)
                 | ~(np.isfinite(a) & np.isfinite(b)))
        out = np.where(exact, p, np.nextafter(p, d * np.inf))
    return np.where(np.isnan(out), d * np.inf, out)


def _div_dir(a: np.ndarray, b: np.ndarray, d: float) -> np.ndarray:
    """``a / b`` rounded toward ``d * inf`` (one rounding, including overflow;
    exact for a zero numerator, a divisor of +-1, or an infinite operand).
    A zero divisor has no quotient (``1 / 0.0`` is ``+inf`` and ``1 / -0.0``
    ``-inf``, by the sign of the zero alone), and neither has ``inf / inf``:
    both give ``d * inf``."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        q = a / b
        exact = ((a == 0.0) | (np.abs(b) == 1.0)
                 | ~(np.isfinite(a) & np.isfinite(b)))
        out = np.where(exact, q, np.nextafter(q, d * np.inf))
    return np.where((b == 0.0) | np.isnan(out), d * np.inf, out)


def outward_center_radius(lb: np.ndarray,
                          ub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Center ``c`` and half-width ``r`` of the interval ``[lb, ub]`` such
    that ``[c - r, c + r]`` contains ``[lb, ub]`` in exact arithmetic: the
    zonotope (``c + r alpha``, ``alpha in [-1, 1]``) of a box.

    The round-to-nearest ``(lb + ub) / 2`` and ``(ub - lb) / 2`` miss an
    endpoint by an ulp in about half of all intervals. Here ``c`` is the
    rounded midpoint and ``r`` the larger of ``ub - c`` and ``c - lb``, each
    rounded up, so an exact midpoint and half-width (e.g. ``[0, 1]``) are
    unchanged. Each bound is halved before the sum, so the midpoint of finite
    bounds never overflows. A zonotope has no unbounded form: an interval
    with an infinite bound gets center 0 and an infinite half-width.

    Returns:
        ``(c, r)``, float64 arrays with the shape of ``lb`` and ``ub``.
    """
    lb = exact_float64("lb", lb)
    ub = exact_float64("ub", ub)
    with np.errstate(invalid='ignore'):
        c = 0.5 * lb + 0.5 * ub
    c = np.where(np.isfinite(c), c, 0.0)
    r = np.maximum(_add_dir(ub, -c, 1.0), _add_dir(c, -lb, 1.0))
    return c, r


def _widen_sum(lo: np.ndarray, hi: np.ndarray, mag: np.ndarray,
               count: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Move ``lo`` / ``hi``, each computed in round-to-nearest as a sum of at
    most ``count`` nonzero products plus one added constant (in any order),
    outward by a rigorous bound on that rounding: ``gamma_{count+2}`` times
    ``mag``, an upper bound on the sum of the terms' magnitudes, plus half a
    subnormal per product for underflow (Higham's inner-product bound),
    times ``_SAFETY``. Where ``count`` is 0 every product is an exact zero, the
    sum is the constant, and the bounds are left exact."""
    count = np.asarray(count, dtype=np.float64)
    error = np.where(count > 0, rounded_sum_error(mag, count, count + 2), 0.0)
    # An overflowing magnitude or bound leaves only the infinite bound.
    return outward_ends(lo, hi, error)


def _widen_relative(lo: np.ndarray, hi: np.ndarray, x_lo: np.ndarray,
                    x_hi: np.ndarray, ops: int) -> Tuple[np.ndarray, np.ndarray]:
    """Move bounds computed by an elementwise function of accuracy
    ``gamma_ops`` (relative) outward, leaving values at an input of exactly 0
    unchanged (``tanh(0)`` and ``sigmoid(0)`` are exact).

    The arithmetic is float64 whatever the type of ``lo`` and ``hi`` (a pad
    of ``gamma_ops`` relative rounds away in float32). The premise is the
    caller's: the function values must come from a float64 evaluation, since
    a float32 function has float32 accuracy. A value that is not finite
    widens to the infinite bound on its side, never to NaN."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        new_lo = np.where(x_lo == 0.0, lo,
                          lo - (_SAFETY * _gamma(ops) * np.abs(lo) + _ETA))
        new_hi = np.where(x_hi == 0.0, hi,
                          hi + (_SAFETY * _gamma(ops) * np.abs(hi) + _ETA))
    return (np.where(np.isfinite(new_lo), new_lo, -np.inf),
            np.where(np.isfinite(new_hi), new_hi, np.inf))


__all__ = ["outward_interval_bounds", "outward_interval_slack",
           "outward_spec_rows", "outward_center_radius", "ns_bound",
           "ns_bounds_population", "rounded_sum_error", "stored_row_slack",
           "outward_ends", "require_gradual_underflow", "exact_float64"]
