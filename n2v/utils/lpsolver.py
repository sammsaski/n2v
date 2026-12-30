"""
Linear programs: one interface to three solver routes, and the checks that
say what a solve may be trusted for.

The LP is ``min`` or ``max f'x`` subject to ``A x <= b``, ``Aeq x = beq`` and
``lb <= x <= ub``.

Routes
    - ``highspy``, the direct HiGHS interface. It is the default, and a batch
      of objectives over the same rows builds its model once.
    - ``scipy.optimize.linprog`` with a HiGHS method. It takes the LPs with
      equality rows or solver keywords, the methods ``'highs-ds'`` and
      ``'highs-ipm'``, and every HiGHS LP on a machine without ``highspy``.
    - CVXPY, with the solver the caller names.

Input
    Each public function checks its arrays once, before any solve
    (``_checked_system``): shapes that do not fit, NaN, an infinite entry
    that states nothing, and sparse matrices are refused. A row whose
    right-hand side is plus infinity holds everywhere and is dropped. A
    solver that is not installed is refused with ``UnsupportedError``.

What a solve may be trusted for
    - An optimum used as a bound. A solver's optimum is accurate only to the
      solver's tolerance. The HiGHS routes return the more outward of the
      solver's value and a bound that is proven from the solver's
      multipliers with float64 rounding accounted for
      (``_outward_optimum``). That bound exists where the ends of the box
      that it uses are finite; ``solve_lp`` says under ``'proven'`` in its
      info whether it did. ``lp_bounds`` is the query for bounds: HiGHS
      whatever solver is named, the proof, the safety margin on top, and
      each value returned with its status and that flag.
    - Emptiness. A status ``'infeasible'`` is a report, not a proof. Only
      ``confirm_infeasible`` (and ``check_feasibility``, which uses it) says
      that a system has no point.
    - A point. The returned ``x`` is the solver's point; nothing here checks
      it.

A solve that gives no answer has the status 'failed' or 'error' and is
logged at DEBUG on the logger n2v.lp.
"""

import logging
import threading
import warnings
from contextlib import contextmanager
from fractions import Fraction
from typing import (Any, Dict, List, Literal, NamedTuple, Optional, Sequence,
                    Tuple)

import numpy as np
from scipy.optimize import linprog as scipy_linprog
from scipy.sparse import issparse

from n2v._budget import TimeIsUp, check_time
from n2v.config import HIGHS_SOLVERS, resolve_lp_solver
# Profiler hook (no-op when profiling is disabled)
from n2v.profiling import count
from n2v.utils.ns_certificate import (
    _add_dir_scalar,
    exact_float64,
    ns_bound,
    ns_bounds_population,
    outward_interval_slack,
)

# highspy is optional. Without it every HiGHS LP runs through scipy, and
# emptiness has no machine-checked proof, because scipy returns no dual ray.
try:
    import highspy
    _HAS_HIGHSPY = True
except ImportError:
    _HAS_HIGHSPY = False

logger = logging.getLogger("n2v.lp")


class LPFailure(RuntimeError):
    """A feasibility question that no solve decided.

    ``check_feasibility`` answers with a bool, and a bool has no room for
    "the solver gave up". A caller that read such a solve as "empty" would
    turn a solver failure into a false UNSAT, because an empty set is safe.
    So a solve that ends 'unbounded', 'failed' or 'error' raises, and
    each caller decides what a failure means for it (the refinement engine
    answers UNKNOWN for that branch).
    """


# How an LP solve ended, as a plain string:
#   'optimal', 'infeasible', 'unbounded': the solver's answers.
#   'optimal_inaccurate': an optimum that a CVXPY solver reports at reduced
#       accuracy.
#   'failed': the solver stopped without an answer (a limit, numerical
#       trouble, an undecided status).
#   'error': the solver raised.
# 'failed' and 'error' say nothing about the LP; the reason is in the solve's
# info under 'detail'.
LPStatus = Literal['optimal', 'optimal_inaccurate', 'infeasible', 'unbounded',
                   'failed', 'error']


# The statuses that carry an optimal value, and those that decide the LP.
_OPTIMAL = ('optimal', 'optimal_inaccurate')
_DECIDED = ('optimal', 'infeasible', 'unbounded')


def _undecided(status: LPStatus, detail: str, solver: str):
    """The result of a solve that gave no answer: no point, no value,
    `status` ('failed' or 'error') and the reason under 'detail'."""
    return None, None, status, {'solver': solver, 'detail': detail}


# ============================================================================
# Input checks
# ============================================================================

def _dense(name: str, value) -> np.ndarray:
    """``value`` as a float64 array that holds the same numbers. A number
    that float64 would round is refused (``ns_certificate.exact_float64``):
    a proven optimum is about the LP as given. A ``scipy.sparse`` matrix is
    refused: the row scaling and the proofs below work on dense rows, and no
    caller in the library has sparse ones."""
    if issparse(value):
        raise TypeError(
            f"{name} is a scipy.sparse matrix; the LP functions take dense "
            f"arrays (pass {name}.toarray())")
    return exact_float64(name, value)


def _not_finite(a: np.ndarray) -> str:
    """What makes ``a`` not finite, for an error message."""
    return "NaN" if np.isnan(a).any() else "an infinite entry"


def _checked_objective(f) -> np.ndarray:
    """The objective as a flat float64 array.

    Raises:
        ValueError: an entry is NaN or infinite.
    """
    f = _dense("f", f).reshape(-1)
    if not np.all(np.isfinite(f)):
        raise ValueError(f"the objective f holds {_not_finite(f)}")
    return f


def _checked_rows(name_A: str, name_b: str, A, b, n: int, equality: bool):
    """One block of rows as ``(A, b)`` of shapes ``(m, n)`` and ``(m,)``, or
    ``(None, None)`` when the block holds no row.

    An inequality row with right-hand side ``+inf`` holds for every point and
    is dropped. That keeps ``0 * inf`` out of the proofs, where one such row
    used to turn a proof of emptiness into NaN.

    Raises:
        ValueError: one of the two is given without the other, the shapes do
            not fit ``n``, an entry is NaN, a coefficient is infinite, an
            equality has an infinite right-hand side, or an inequality has
            the right-hand side ``-inf``.
    """
    if A is None and b is None:
        return None, None
    if A is None or b is None:
        given, missing = (name_A, name_b) if b is None else (name_b, name_A)
        raise ValueError(f"{given} is given without {missing}")
    A = _dense(name_A, A)
    b = _dense(name_b, b).reshape(-1)
    if A.ndim != 2 or A.shape[1] != n:
        raise ValueError(
            f"{name_A} has shape {A.shape}; an LP in {n} variables takes "
            f"rows of shape (m, {n})")
    if b.size != A.shape[0]:
        raise ValueError(
            f"{name_b} has {b.size} entries for the {A.shape[0]} rows of "
            f"{name_A}")
    if not np.all(np.isfinite(A)):
        raise ValueError(f"{name_A} holds {_not_finite(A)}")
    if np.isnan(b).any():
        raise ValueError(f"{name_b} holds NaN")
    if equality:
        if np.isinf(b).any():
            raise ValueError(
                f"{name_b} holds an infinite entry; an equality needs a "
                f"finite right-hand side")
    else:
        if np.any(b == -np.inf):
            raise ValueError(
                f"{name_b} holds -inf; no point satisfies such a row")
        says_nothing = b == np.inf
        if says_nothing.any():
            A, b = A[~says_nothing], b[~says_nothing]
    if A.shape[0] == 0:
        return None, None
    return A, b


def _checked_bound(name: str, bound, n: int, leaves_no_value: float):
    """A bound array as a flat float64 array of ``n`` entries, or ``None``.
    ``-inf`` in ``lb`` and ``+inf`` in ``ub`` mean no bound on that side.

    Raises:
        ValueError: the size is not ``n``, an entry is NaN, or an entry is
            ``leaves_no_value`` (``+inf`` for ``lb``, ``-inf`` for ``ub``).
    """
    if bound is None:
        return None
    bound = _dense(name, bound).reshape(-1)
    if bound.size != n:
        raise ValueError(
            f"{name} has {bound.size} entries for an LP in {n} variables")
    if np.isnan(bound).any():
        raise ValueError(f"{name} holds NaN")
    if np.any(bound == leaves_no_value):
        raise ValueError(
            f"{name} holds {leaves_no_value:+}; that leaves the variable no "
            f"value")
    return bound


def _checked_system(n: int, A, b, Aeq, beq, lb, ub):
    """The rows and the box of an LP in ``n`` variables, checked and in the
    form every route below expects: ``(A, b, Aeq, beq, lb, ub)`` as dense
    float64 arrays, each ``None`` where the LP has none (a block with no
    rows counts as none).

    Raises:
        TypeError: a matrix is sparse.
        ValueError: see ``_checked_rows`` and ``_checked_bound``.
    """
    A, b = _checked_rows("A", "b", A, b, n, equality=False)
    Aeq, beq = _checked_rows("Aeq", "beq", Aeq, beq, n, equality=True)
    lb = _checked_bound("lb", lb, n, leaves_no_value=np.inf)
    ub = _checked_bound("ub", ub, n, leaves_no_value=-np.inf)
    return A, b, Aeq, beq, lb, ub


def _dimension(A, Aeq, lb, ub) -> Optional[int]:
    """The number of variables of a system given without an objective, read
    from the first of ``A``, ``Aeq``, ``lb``, ``ub`` that is given; ``None``
    when none is."""
    for name, rows in (("A", A), ("Aeq", Aeq)):
        if rows is not None:
            rows = _dense(name, rows)
            if rows.ndim != 2:
                raise ValueError(
                    f"{name} has shape {rows.shape}; rows have shape (m, n)")
            return rows.shape[1]
    for bound in (lb, ub):
        if bound is not None:
            return int(np.size(bound))
    return None


def _checked_batch(objectives, minimize_flags, A, b, lb, ub):
    """The input of a batch of LPs over the same rows, checked: the
    objectives as flat float64 arrays of one length, one flag per objective
    (all minimize when none are given), and the system of
    ``_checked_system``. Returns ``(objectives, minimize_flags, A, b, lb,
    ub)``."""
    objectives = [_checked_objective(obj) for obj in objectives]
    n = objectives[0].size
    if not all(obj.size == n for obj in objectives):
        raise ValueError("All objectives must have the same length")
    if minimize_flags is None:
        minimize_flags = [True] * len(objectives)
    elif len(minimize_flags) != len(objectives):
        raise ValueError(
            f"minimize_flags length ({len(minimize_flags)}) must match "
            f"objectives length ({len(objectives)})"
        )
    A, b, _, _, lb, ub = _checked_system(n, A, b, None, None, lb, ub)
    return objectives, list(minimize_flags), A, b, lb, ub


def _checked_constants(constants, number: int) -> np.ndarray:
    """The constants of ``lp_bounds`` as ``number`` finite floats (zeros when
    none are given). A constant that float64 would round is refused like
    the other data (``_dense``)."""
    if constants is None:
        return np.zeros(number)
    constants = exact_float64("constants", constants).reshape(-1)
    if constants.size != number:
        raise ValueError(
            f"constants length ({constants.size}) must match objectives "
            f"length ({number})")
    if not np.all(np.isfinite(constants)):
        raise ValueError("constants holds a value that is not finite")
    return constants


# ============================================================================
# LP optima used as bounds
# ============================================================================

# SOUNDNESS: an LP optimum is exact only to the solver's tolerance (HiGHS
# reported a MAX up to 5e-10 below the true max on thin wedges). Wherever an
# optimum is used as a bound (a neuron's phase, the box of a relaxation, the
# range of a McCormick operand) it is padded outward by _LP_PAD * (1 + |v|).
# The pad is sized for HiGHS, so those LPs run on the solver _bound_lp_solver
# picks.
#
# ``lp_bounds`` does all of that in one call. ``_lp_pad``,
# ``_bound_lp_solver`` and ``_outward_lp_ranges`` serve the callers that
# solve with ``solve_lp_batch`` and pad by hand.
_LP_PAD = 1e-7


def _lp_pad(v):
    """Outward pad of an LP optimum ``v`` (scalar or array)."""
    return _LP_PAD * (1.0 + np.abs(v))


def _bound_lp_solver(lp_solver: Optional[str]) -> str:
    """The solver for the LPs whose optimum is used as a bound.

    ``_LP_PAD`` is sized for HiGHS (scipy linprog or highspy). The CVXPY
    solvers stop at their own tolerances, which can be far larger: SCS
    reported maxima up to 3.6e-5 below the true max and OSQP up to 1.6e-5,
    both with status 'optimal', and 'optimal_inaccurate' is accepted as well.
    A bound taken from such a value can leave out reachable points (a false
    UNSAT), so these LPs are solved with HiGHS whatever solver the caller
    chose. A HiGHS variant the caller picked is kept.
    """
    solver = resolve_lp_solver(lp_solver)
    return solver if solver in HIGHS_SOLVERS else 'highs'


def _outward_lp_ranges(lo, hi, V) -> Tuple[np.ndarray, np.ndarray]:
    """Pad the LP ranges ``[lo, hi]`` of the dimensions of a set with basis
    ``V = [center | generators]`` outward by ``_lp_pad``.

    A dimension whose generator row is all zero is the constant ``V[i, 0]``;
    its range is set to that value exactly, without padding, so an op can
    still treat it as a constant.

    Args:
        lo, hi: LP lower/upper bounds, one per row of ``V``.
        V: the set's basis, shape ``(N, 1 + n)`` (an image basis
            ``(H, W, C, 1 + n)`` is read in its flat HWC row order).

    Returns:
        ``(lo, hi)`` as 1-D float64 arrays of length N.
    """
    V = np.asarray(V, dtype=np.float64)
    V = V.reshape(-1, V.shape[-1])
    lo = np.asarray(lo, dtype=np.float64).reshape(-1)
    hi = np.asarray(hi, dtype=np.float64).reshape(-1)
    exact = ~np.any(V[:, 1:] != 0, axis=1)
    lo = np.where(exact, V[:, 0], lo - _lp_pad(lo))
    hi = np.where(exact, V[:, 0], hi + _lp_pad(hi))
    return lo, hi


# HiGHS drops every constraint-matrix entry with |a| <= small_matrix_value
# (default 1e-9). Each highspy model built here lowers that to 1e-12, the
# smallest value HiGHS accepts. scipy is asked for the same, and whether it
# hands the option to HiGHS is measured (_SCIPY_SMALL_MATRIX_VALUE).
_HIGHS_SMALL_MATRIX_VALUE = 1e-12
_HIGHS_DEFAULT_SMALL_MATRIX_VALUE = 1e-9

# HiGHS rejects a model with an entry above its large_matrix_value (1e15);
# every scaled entry is kept below 2^49 (5.6e14).
_HIGHS_LARGE_EXPONENT = 49

# A row is multiplied by 2^3 at most to bring a small entry above the
# threshold (see "Scaling by powers of two" below).
_ROW_MULTIPLY_EXPONENT = 3


def _new_highs(presolve: bool = True):
    """A silent ``highspy.Highs`` with the lowered small-matrix threshold,
    optionally with presolve off. Options must be set before rows are added:
    HiGHS drops small entries as the rows come in."""
    h = highspy.Highs()
    h.silent()
    h.setOptionValue("small_matrix_value", _HIGHS_SMALL_MATRIX_VALUE)
    if not presolve:
        h.setOptionValue("presolve", "off")
    return h


# Model statuses that decide an LP. With presolve on, the lowered threshold
# and row-scaled rows, HiGHS was measured to end in kUnknown on feasible,
# well-posed LPs (a 220-row star from ml4acopf) that a presolve-off solve
# decides at once. An LP left undecided by a presolve-on model is therefore
# re-solved once by _solve_lp_no_presolve, as _scipy_linprog does for scipy.
_HIGHS_DECIDED = (
    frozenset({highspy.HighsModelStatus.kOptimal,
               highspy.HighsModelStatus.kInfeasible,
               highspy.HighsModelStatus.kUnbounded})
    if _HAS_HIGHSPY else frozenset())


def _add_le_rows(h, A, b):
    """Add the rows ``A x <= b`` (dense ``A``) to the HiGHS model ``h`` in
    one call. An all-zero row is kept, so ``0 <= b_i`` still constrains.

    HiGHS rejects the whole call when one entry exceeds its
    large_matrix_value (1e15); the rows are then added one by one, so only
    the offending rows are lost. A lost row relaxes the system: an optimum
    only moves outward, and a relaxed system without a point has none with
    the row either."""
    m = A.shape[0]
    if m == 0:
        return
    b = np.asarray(b, dtype=np.float64)
    r, c = np.nonzero(A)
    starts = np.searchsorted(r, np.arange(m)).astype(np.int32)
    inf = highspy.kHighsInf
    if h.addRows(m, np.full(m, -inf), b, c.size, starts, c.astype(np.int32),
                 A[r, c]) != highspy.HighsStatus.kError:
        return
    for i in range(m):
        nz = np.nonzero(A[i])[0]
        h.addRow(-inf, float(b[i]), len(nz), nz.astype(np.int32), A[i, nz])


_filter_lock = threading.Lock()
_filter_users = 0       # solves that run right now with the filter below
_filters_before = None  # the warnings.catch_warnings() that puts the old filters back


@contextmanager
def _unrecognized_options_allowed():
    """Silences scipy's warning about options that it hands on to HiGHS. The
    filters of ``warnings`` belong to the whole process, and the solves of a
    star can run on threads: the first one that starts sets the filter, and
    the last one that ends puts the old filters back."""
    global _filter_users, _filters_before
    with _filter_lock:
        if _filter_users == 0:
            _filters_before = warnings.catch_warnings()
            _filters_before.__enter__()
            warnings.filterwarnings('ignore', message='Unrecognized options')
        _filter_users += 1
    try:
        yield
    finally:
        with _filter_lock:
            _filter_users -= 1
            if _filter_users == 0:
                _filters_before.__exit__(None, None, None)


def _scipy_linprog(c, options=None, **kwargs):
    """``scipy.optimize.linprog`` with the lowered small-matrix threshold
    requested for its HiGHS methods. scipy forwards options it does not know
    to HiGHS verbatim (older versions ignore them); either way it warns, and
    the warning is silenced here. A solve that ends in numerical trouble
    (scipy status 4) is retried once with presolve off, which decides most
    of them. HiGHS stops at the ``time_limit`` of the options, or when the
    time limit around this code is over, which raises TimeIsUp (as in
    run_highs)."""
    def solve(options):
        left = check_time()
        first = highs and left <= options.get('time_limit', float('inf')) and left < float('inf')
        res = scipy_linprog(c, options=dict(options, time_limit=left) if first else options, **kwargs)
        if first and res.status == 1 and 'time limit' in str(res.message).lower():
            raise TimeIsUp
        return res

    options = dict(options or {})
    highs = str(kwargs.get('method', 'highs')).startswith('highs')
    if highs:
        options.setdefault('small_matrix_value', _HIGHS_SMALL_MATRIX_VALUE)
    with _unrecognized_options_allowed():
        res = solve(options)
        if (res.status == 4 and highs
                and options.get('presolve', True) is not False):
            retry = solve(dict(options, presolve=False))
            if retry.status != 4:
                res = retry
    return res


def _measured_scipy_small_matrix_value() -> float:
    """The size at or below which scipy's HiGHS drops a row entry, found by
    one solve: max x0 with x0 - 2^-33 x1 <= 0 and 0 <= x1 <= 2^33 is 1 with
    the entry 2^-33 (1.2e-10) and 0 without it. Newer scipy versions hand
    the lowered threshold to HiGHS, older ones ignore it."""
    entry = 2.0 ** -33
    res = _scipy_linprog([-1.0, 0.0], A_ub=[[1.0, -entry]], b_ub=[0.0],
                         bounds=[(0.0, None), (0.0, 1.0 / entry)],
                         method='highs')
    kept = res.status == 0 and res.x[0] > 0.5
    return (_HIGHS_SMALL_MATRIX_VALUE if kept
            else _HIGHS_DEFAULT_SMALL_MATRIX_VALUE)


# Measured when the module loads (one LP with one row), so that every scipy
# route scales its rows against the threshold that scipy's HiGHS applies.
_SCIPY_SMALL_MATRIX_VALUE = _measured_scipy_small_matrix_value()


def _scipy_status(res) -> LPStatus:
    """The status of a scipy ``linprog`` result. scipy also files solver
    failures under its infeasible code 2 (HiGHS kModelError, e.g. a matrix
    entry above 1e15), and its failure messages name HiGHS's primal status
    ("model_status is Unknown; primal_status is Infeasible" under code 4), so
    a verdict is read only from code 2 / 3 together with the matching HiGHS
    text. Everything else is 'failed'."""
    msg = str(getattr(res, 'message', '')).lower()
    if res.status == 0:
        return 'optimal'
    if res.status == 2 and 'problem is infeasible' in msg:
        return 'infeasible'
    if res.status == 3 and 'problem is unbounded' in msg:
        return 'unbounded'
    return 'failed'


# ============================================================================
# Scaling by powers of two
# ============================================================================
#
# HiGHS drops a row entry at or below its small-matrix threshold and applies
# its 1e-7 tolerances to the rows as they are given, so the scale of a row
# changes what HiGHS solves. Each HiGHS route therefore hands the solver the
# rows divided by a power of two per row (``_scaled_system``). A division by a
# power of two is exact in binary floating point short of underflow, so the
# scaled rows have the same points.
#
# A row is multiplied by 8 at most to bring a small entry above the
# threshold. HiGHS's tolerances are absolute, so it holds a row multiplied by
# 2^k to k binary orders more than the other rows. Measured on a star of
# 3,575 rows from the ml4acopf benchmark, where rounding had left entries
# near 1e-42 beside entries near 1, over 14 objectives: with rows multiplied
# by 8 at most every optimum was within 3e-8 of the one for the rows left
# alone; by up to 2^13, optima were 2e-5 inside it; by up to 2^30, 0.3
# inside it; and by up to 2^48 one solve made no progress for minutes. An
# entry that a factor of 8 does not save is lost to the solver, which
# _scaled_system reports.
#
# The columns are not scaled. Dividing a column by 2^c multiplies the cost and
# the bounds of its variable by 2^c, and HiGHS's tolerances are absolute in
# the solver's variables: measured on the row 2^66 x0 + 2^-30 x1 <= 2^66 with
# x1 = 0, column factors that kept every entry made the cost of x0 2^-45, and
# HiGHS answered max x0 = 0 for the exact 1.

def _row_scaled(A, b, keep_above: float = _HIGHS_SMALL_MATRIX_VALUE):
    """``(A / s, b / s, s)`` with ``s_i`` a power of two per row (pass the
    solver's small-matrix threshold as ``keep_above``).

    The factor of a row follows four rules, the later one winning:
      1. bring the largest ``|entry|`` into [0.5, 1);
      2. stop dividing where the smallest nonzero ``|entry|`` would fall
         below ``2 * keep_above`` (the solver would drop it and solve another
         system);
      3. where the smallest entry is still below that, multiply the row
         until it is not, if a factor of 8 or less does it
         (_ROW_MULTIPLY_EXPONENT);
      4. always divide until the largest entry is below 2^49 (HiGHS rejects a
         model with an entry above 1e15).
    A row whose entries are too far apart for these rules keeps an entry at
    or below ``keep_above``; ``_drops_an_entry`` finds it. An all-zero row
    is left as it is.

    Measured on known-feasible polytopes: unscaled rows with ~1e-7..1e-9
    coefficients were dropped or distorted (optima cutting off the known
    point, feasible systems reported infeasible); scaling every row down to
    [0.5, 1) pushed the small entries of rows with a wide coefficient range
    under the threshold instead (optima up to 0.5 inside the true range);
    with rule 2 and the lowered threshold, neither.
    """
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    absA = np.abs(A)
    # the largest entry is m * 2^e with m in [0.5, 1); frexp gives 0 for 0
    _, e = np.frexp(np.max(absA, axis=1, initial=0.0))
    # the smallest nonzero entry is at least 2^(e_min - 1), and keep_above is
    # below 2^e_keep: dividing by 2^whole leaves it at 2 * keep_above or more
    # (a negative exponent multiplies)
    absA[absA == 0.0] = np.inf
    _, e_min = np.frexp(np.min(absA, axis=1, initial=np.inf))
    e_keep = int(np.frexp(keep_above)[1])
    whole = e_min - e_keep - 2
    # rules 1 and 2
    plain = np.where(e > 0, np.minimum(e, np.maximum(whole, 0)), e)
    # rule 3
    short = plain - whole
    plain = np.where((short > 0) & (short <= _ROW_MULTIPLY_EXPONENT),
                     whole, plain)
    # rule 4
    e = np.maximum(plain, e - _HIGHS_LARGE_EXPONENT)
    if not e.any():
        return A, b, np.ones(A.shape[0])
    scale = np.ldexp(1.0, e)
    return A / scale[:, None], b / scale, scale


def _drops_an_entry(A_scaled, keep_above: float) -> bool:
    """Whether the solver would drop an entry of the scaled rows: a nonzero
    entry at or below ``keep_above``."""
    if A_scaled is None:
        return False
    absA = np.abs(A_scaled)
    return bool(np.any((absA <= keep_above) & (absA != 0.0)))


class _Scaled(NamedTuple):
    """The rows and the box of an LP as a HiGHS route hands them to the
    solver (built by ``_scaled_system``)."""

    A: Optional[np.ndarray]          # scaled inequality rows, or None
    b: Optional[np.ndarray]
    Aeq: Optional[np.ndarray]        # scaled equality rows, or None
    beq: Optional[np.ndarray]
    lb: np.ndarray                   # the box, -inf / +inf where there is
    ub: np.ndarray                   # no bound
    row_scale: Optional[np.ndarray]  # s_i of the inequality rows, or None
    eq_scale: Optional[np.ndarray]   # s_i of the equality rows, or None
    intact: bool                     # no entry is at or below the threshold


def _scaled_system(n: int, A, b, Aeq, beq, lb, ub,
                   keep_above: float) -> _Scaled:
    """Scale the rows of an LP in ``n`` variables for a HiGHS route whose
    small-matrix threshold is ``keep_above``.

    Each row is divided by its own power of two (``_row_scaled``). A row
    whose entries span more binary orders than the solver holds keeps an
    entry at or below the threshold; ``intact`` is then False. The solver
    would solve another system, and the caller must not take its answer for
    this one unless it can check it.
    """
    lb = np.full(n, -np.inf) if lb is None else lb
    ub = np.full(n, np.inf) if ub is None else ub
    row_scale = eq_scale = None
    if A is not None:
        A, b, row_scale = _row_scaled(A, b, keep_above)
    if Aeq is not None:
        Aeq, beq, eq_scale = _row_scaled(Aeq, beq, keep_above)
    intact = not (_drops_an_entry(A, keep_above)
                  or _drops_an_entry(Aeq, keep_above))
    return _Scaled(A, b, Aeq, beq, lb, ub, row_scale, eq_scale, intact)


# The reason given when a HiGHS route refuses an LP whose scaled rows are not
# intact and whose optimum is not proven for the rows as given
# (``_outward_optimum``).
_ENTRY_LOST = (
    "a row coefficient is too small beside the others of its row to reach "
    "HiGHS, which drops entries at or below its small-matrix threshold, and "
    "no optimum could be proven for the rows as given (that takes the "
    "solver's multipliers and finite ends of the box where the proof uses "
    "them)")


def _iteration_limit(rows: int, n: int, presolve: bool) -> int:
    """The simplex iterations one solve may take.

    With the lowered threshold, the simplex of HiGHS was measured to cycle:
    on a star of 1109 rows and 393 variables whose entries go down to 3e-12
    (a product inside a transformer block), 3 of 128 objectives were not
    solved after 400,000 iterations. With presolve off all 128 took under
    1,000 each, but a larger star of the same network had one that was not
    solved with presolve off either. A solve with presolve on that reaches
    the limit is repeated with presolve off; one with presolve off gets four
    times the iterations, and at its limit it is undecided: the LP has no
    optimum for the caller, who has a sound answer for that. The limit
    counts iterations and not seconds, so a run can be repeated.
    """
    limit = 5_000 + 10 * (rows + n)
    return limit if presolve else 4 * limit


def _highs_model(n: int, system: _Scaled, presolve: bool = True):
    """A highspy model of the rows and the box of ``system``, without an
    objective. Every highspy model of this module is built here."""
    h = _new_highs(presolve=presolve)
    rows = 0 if system.A is None else system.A.shape[0]
    h.setOptionValue("simplex_iteration_limit", _iteration_limit(rows, n, presolve))
    h.addVars(n, system.lb, system.ub)
    if system.A is not None:
        _add_le_rows(h, system.A, system.b)
    return h


def _run_highs(h, n: int, cost: np.ndarray, minimize: bool):
    """Solve the model ``h`` for one objective; returns HiGHS's model
    status."""
    h.changeObjectiveSense(highspy.ObjSense.kMinimize if minimize
                           else highspy.ObjSense.kMaximize)
    h.changeColsCost(n, np.arange(n, dtype=np.int32), cost)
    return run_highs(h)


def run_highs(h, seconds: float = float('inf')):
    """Run the model ``h`` as it is and return HiGHS's model status. HiGHS
    stops after ``seconds``, or when the time limit around this code is over
    (see n2v._budget), whichever comes first.

    Raises:
        TimeIsUp: The time limit around this code is over, by our clock or by
            the timer of HiGHS. The status kTimeLimit is returned only for
            the caller's own ``seconds``: for the other limit, a caller could
            take it for a solve that failed.
    """
    left = check_time()
    limit = min(left, seconds)
    # HiGHS adds up the runs of a model. A model that ran under a limit may run again without one.
    h.setOptionValue("time_limit", h.getRunTime() + limit if limit < float('inf') else highspy.kHighsInf)
    h.run()
    status = h.getModelStatus()
    if status == highspy.HighsModelStatus.kTimeLimit and left <= seconds:
        raise TimeIsUp
    return status


# ============================================================================
# The optimum pushed outward to a proven bound
# ============================================================================

def _highs_row_multipliers(h, scale, minimize):
    """Row multipliers ``y >= 0`` (up to clamping) for the unscaled rows from
    a solved highspy model's row duals, or ``None`` if HiGHS has none. HiGHS
    reports ``d(objective)/d(rhs)``: nonpositive on a binding row of a
    minimization, nonnegative for a maximization. A row of the scaled system
    ``A_i / s_i`` with dual ``y_i`` is the unscaled row with ``y_i / s_i``."""
    sol = h.getSolution()
    if not getattr(sol, 'dual_valid', True):
        return None
    y = np.asarray(sol.row_dual, dtype=np.float64)
    if scale is not None and y.size != scale.size:
        return None      # HiGHS rejected rows (see _add_le_rows)
    if minimize:
        y = -y
    return y if scale is None else y / scale


def _scipy_row_multipliers(res, scale):
    """As ``_highs_row_multipliers`` for a scipy result (scipy minimizes, and
    reports the ``A_ub`` marginals, ``d(objective)/d(b_ub)``), or ``None``
    when the method gives no marginals."""
    marg = getattr(getattr(res, 'ineqlin', None), 'marginals', None)
    if marg is None:
        return None
    y = -np.asarray(marg, dtype=np.float64).flatten()
    return y if scale is None else y / scale


def _scipy_eq_multipliers(res, scale):
    """The multipliers of the equality rows of a scipy result, of either
    sign, for the unscaled rows (as ``_scipy_row_multipliers``), or ``None``
    when the method gives no marginals."""
    marg = getattr(getattr(res, 'eqlin', None), 'marginals', None)
    if marg is None:
        return None
    z = -np.asarray(marg, dtype=np.float64).flatten()
    return z if scale is None else z / scale


# The reason of a 'failed' answer where the solver calls a value optimal that
# is not a finite number and nothing is proven in its place.
_NO_NUMBER = (
    "the solver reported an optimum that is not a finite number, and no "
    "bound could be proven in its place (HiGHS reads a cost of 1e20 or more "
    "as infinite)")


def _more_outward(fval: float, bound: float, minimize: bool) -> float:
    """The more outward of the optimum ``fval`` that a solver reports and
    the finite ``bound`` proven for it. A value that is not finite states
    nothing, and the bound then stands alone: HiGHS reads a cost of 1e20 or
    more as infinite and then reports ``inf`` or NaN as the optimum."""
    if not np.isfinite(fval):
        return bound
    return min(fval, bound) if minimize else max(fval, bound)


def _outward_optimum(fval, f, y, A, b, box, minimize, Aeq=None, beq=None,
                     z=None) -> Tuple[float, bool]:
    """The optimum ``fval`` that a solver reports for ``min``/``max f'x``
    subject to ``A x <= b``, ``Aeq x = beq`` and ``box = (lb, ub)``, pushed
    outward to the bound that the solver's multipliers prove. Returns the
    value and whether a proof stands behind it.

    For any multipliers ``y >= 0`` of the inequality rows and any ``z`` of
    the equality rows, ``ns_certificate.ns_bound`` holds the true optimum
    with float64 rounding accounted for, computed from the rows as given
    (unscaled). With the solver's own multipliers it matches a
    well-conditioned optimum to about 1e-11 relative. On ill-conditioned
    rows HiGHS's value can land inside the true range (measured about 1e-5
    relative on column-scaled polytopes: a neuron's phase decided wrongly, a
    false UNSAT through exact reach), and the bound stays on the safe side.
    The more outward of the two is returned, so the result is never tighter
    than the solver's value (``_more_outward``).

    There is no proof, and ``fval`` comes back as it is, when the bound
    needs an end of the box that is infinite, and when a block of rows has
    no multipliers: the bound that leaves rows out is valid, and far too
    loose to stand in for an optimum. The caller answers 'failed' where
    that `fval` is not a finite number (_NO_NUMBER).
    """
    if A is None or np.size(A) == 0:
        A, b, y = None, None, None
    elif y is None:
        return fval, False
    if Aeq is None or np.size(Aeq) == 0:
        Aeq, beq, z = None, None, None
    elif z is None:
        return fval, False
    bound = ns_bound(f, y, A=A, b=b, lb=box[0], ub=box[1], minimize=minimize,
                     Aeq=Aeq, beq=beq, z=z)
    if not np.isfinite(bound):
        return fval, False
    return _more_outward(fval, bound, minimize), True


def _outward_optima(results, certify, A, b, box, chunk: int = 256) -> List[int]:
    """``_outward_optimum`` for several objectives over the same inequality
    rows, in place on ``results``. ``certify`` lists ``(i, f, y, minimize)``
    for each optimal ``results[i]`` whose row multipliers ``y`` are known;
    the bounds are computed in vectorized chunks
    (``ns_bounds_population``). Returns the positions whose value is now
    proven."""
    proven: List[int] = []
    if not certify:
        return proven
    n = box[0].size
    if A is None or b is None or np.size(A) == 0:
        A, b = np.zeros((0, n)), np.zeros(0)
    m = A.shape[0]
    for s in range(0, len(certify), chunk):
        part = certify[s:s + chunk]
        F = np.stack([f for _, f, _, _ in part], axis=1)
        Y = (np.stack([y for _, _, y, _ in part], axis=1) if m
             else np.zeros((0, len(part))))
        flags = [mn for _, _, _, mn in part]
        r = ns_bounds_population(F[None], Y[None], A[None], b[None],
                                 box[0][None], box[1][None], flags)[0]
        for (i, _, _, mn), ri in zip(part, r):
            if np.isfinite(ri):
                results[i] = _more_outward(results[i], ri, mn)
                proven.append(i)
    return proven


# ============================================================================
# Solving
# ============================================================================

def solve_lp_batch(
    objectives: List[np.ndarray],
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    minimize_flags: Optional[List[bool]] = None,
    lp_solver: Optional[str] = None,
) -> List[Optional[float]]:
    """
    Solve multiple LPs sharing the same constraints but different objectives.

    On the default route the HiGHS model is built once and each objective
    only changes the cost vector.

    Args:
        objectives: List of objective vectors, each shape (n,)
        A: Inequality constraint matrix (m, n), shared across all LPs
        b: Inequality constraint vector (m,), shared across all LPs
        lb: Lower bounds (n,), shared
        ub: Upper bounds (n,), shared
        minimize_flags: List of booleans (True=minimize, False=maximize).
                        If None, all minimize.
        lp_solver: One of LP_SOLVERS (n2v.config); None for the solver set
            with n2v.set_lp_solver.

    Returns:
        One optimal value per objective, or None where the LP has no optimum
        (infeasible or unbounded) or the solve gave no answer. The HiGHS
        routes return each value pushed outward to a proven bound where
        there is one, as ``solve_lp`` does. ``lp_bounds`` tells the two
        meanings of None apart and says which values are proven.

    Raises:
        UnsupportedError: the solver is not installed.
        TypeError, ValueError: the arrays cannot be read as an LP (see
            ``_checked_system``), or the objectives or the flags do not fit
            together.
    """
    if len(objectives) == 0:
        return []

    solver = resolve_lp_solver(lp_solver)

    objectives, minimize_flags, A, b, lb, ub = _checked_batch(
        objectives, minimize_flags, A, b, lb, ub)
    n = objectives[0].size

    count("n_lp_solves", len(objectives))

    if _HAS_HIGHSPY and solver == 'highs':
        return _solve_batch_highspy(objectives, A, b, lb, ub, minimize_flags, n)

    if solver in HIGHS_SOLVERS:
        return _solve_batch_scipy(objectives, A, b, lb, ub, minimize_flags,
                                  solver)

    results = []
    for f, do_min in zip(objectives, minimize_flags):
        _, fval, status, _ = _solve_lp_cvxpy(
            f, A, b, None, None, lb, ub, solver, do_min)
        results.append(fval if status in _OPTIMAL else None)
    return results


class LPBound(NamedTuple):
    """The answer of ``lp_bounds`` for one objective.

    Attributes:
        value: The bound, on the outward side of the optimum (at or below a
            minimum, at or above a maximum) with the safety margin added;
            None unless `status` is 'optimal'.
        status: 'optimal', or why there is no value. 'infeasible' and
            'unbounded' are the solver's reports (an 'infeasible' is no
            proof of emptiness; confirm_infeasible gives one). 'failed' and
            'error' mean that the solve gave no answer.
        proven: True when ``value`` holds the exact optimum whatever the
            accuracy of the solve was. False when it is the solver's value
            with the margin, which holds as long as the solver's error
            stays below the margin.
    """

    value: Optional[float]
    status: LPStatus
    proven: bool


# The CVXPY solvers whose replacement by HiGHS has been logged by
# ``lp_bounds``: one notice per solver and process.
_REPLACED_SOLVERS_LOGGED: set = set()


def lp_bounds(
    objectives: Sequence[np.ndarray],
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    minimize_flags: Optional[Sequence[bool]] = None,
    lp_solver: Optional[str] = None,
    constants: Optional[Sequence[float]] = None,
    margin: bool = True,
) -> List[LPBound]:
    """Bounds on ``constants[i] + objectives[i]'x`` over the set
    ``{x : A x <= b, lb <= x <= ub}``: the query for every LP optimum that
    is used as a bound (the range of a set, the phase of a neuron, the box
    of a relaxation).

    Each LP runs on HiGHS, and its optimum is moved outward twice. First to
    the bound that the solver's row multipliers prove
    (``_outward_optimum``), where they prove one. Then by the safety margin
    ``_LP_PAD * (1 + |value|)``, taken on the value with its constant, so
    that it also covers the rounding of that sum.

    An objective that is all zero is its constant. That number is returned
    as it is, proven and without a margin, so a caller can still treat the
    entry as a constant.

    A CVXPY solver is replaced by HiGHS here, with one logged notice per
    solver: the proof is built from row multipliers, which the CVXPY route
    does not return, and the margin is sized for HiGHS.

    Args:
        objectives: The objective vectors, each of shape ``(n,)``.
        A, b: The rows ``A x <= b`` shared by the LPs, shapes ``(m, n)`` and
            ``(m,)``.
        lb, ub: The box, shape ``(n,)``; ``None`` for no bound on that side.
        minimize_flags: One flag per objective: True for a lower bound (a
            minimum), False for an upper bound. ``None`` minimizes all.
        lp_solver: The caller's solver; None is the one set with
            n2v.set_lp_solver.
        constants: One constant per objective, added to its optimum.
            ``None`` adds nothing.
        margin: False leaves the safety margin out: the constant is added
            to the optimum with outward rounding and nothing else is added.
            Such a bound holds the exact optimum where it is proven; where
            it is not, it is the solver's value, and the caller adds a
            margin of its own.

    Returns:
        One ``LPBound`` per objective, in the order given.

    Raises:
        UnsupportedError: the solver named is not installed.
        TypeError, ValueError: the arrays cannot be read as an LP (see
            ``_checked_system``), or the objectives, the flags and the
            constants do not fit together.
    """
    if len(objectives) == 0:
        return []
    requested = resolve_lp_solver(lp_solver)
    objectives, minimize_flags, A, b, lb, ub = _checked_batch(
        objectives, minimize_flags, A, b, lb, ub)
    n = objectives[0].size
    constants = _checked_constants(constants, len(objectives))

    solver = _bound_lp_solver(requested)
    if solver != requested and requested not in _REPLACED_SOLVERS_LOGGED:
        _REPLACED_SOLVERS_LOGGED.add(requested)
        logger.warning(
            "bounds are computed with HiGHS and not with %s: a bound is "
            "proven from the solver's row multipliers, which the CVXPY "
            "route does not return", requested)

    count("n_lp_solves", len(objectives))

    if _HAS_HIGHSPY and solver == 'highs':
        optima = _optima_highspy(objectives, A, b, lb, ub, minimize_flags, n)
    else:
        optima = _optima_scipy(objectives, A, b, lb, ub, minimize_flags,
                               solver)
    return [_as_bound(f, constant, do_min, optimum, margin)
            for f, constant, do_min, optimum
            in zip(objectives, constants, minimize_flags, optima)]


def _exact_dual_bound(
    f: np.ndarray,
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    minimize: bool = True,
) -> Optional[Fraction]:
    """A bound on the minimum (or the maximum) of `f'x` over
    `{x : A x <= b, lb <= x <= ub}` in exact arithmetic, or None.

    One HiGHS solve gives multipliers `y >= 0` of the rows. Weak duality
    holds for any such multipliers: every point of the set has
    `f'x <= y'b + sum_j max(r_j lb_j, r_j ub_j)` with `r = f - A'y`, and
    the mirror image for a minimum. The sums are taken in fractions, each
    float read as the rational it is, so the bound has no rounding in it.
    Where the multipliers are the exact ones of the LP it is the optimum
    itself. `lp_bounds` proves its bounds in float64 and moves them
    outward by a bound on the rounding, so it cannot show that an optimum
    is exactly 0. This function can, and that is what it is for: the side
    of 0 of a neuron whose range ends at 0.

    Args:
        f: The objective, shape `(n,)`.
        A, b: The rows `A x <= b`, shapes `(m, n)` and `(m,)`.
        lb, ub: The box, shape `(n,)`; `None` for no bound on that side.
        minimize: True for a bound at or below the minimum, False for one
            at or above the maximum.

    Returns:
        The bound, or None where the solve has no optimum or no multipliers,
        where highspy is not installed, and where the bound needs an end of
        the box that is infinite.
    """
    f = _checked_objective(f)
    n = f.size
    A, b = _rows_or_none(A, b)
    lb, ub = _bound_or_none(lb), _bound_or_none(ub)
    if not _HAS_HIGHSPY:
        return None
    system = _scaled_system(n, A, b, None, None, lb, ub,
                            _HIGHS_SMALL_MATRIX_VALUE)
    h = _highs_model(n, system)
    count("n_lp_solves", 1)
    if _run_highs(h, n, f, minimize) != highspy.HighsModelStatus.kOptimal:
        return None
    y = None
    if A is not None:
        y = _highs_row_multipliers(h, system.row_scale, minimize)
        if y is None:
            return None
        y = np.where(np.isfinite(y), np.maximum(y, 0.0), 0.0)
    # The multipliers are those of a maximization: of f'x, or of (-f)'x.
    goal = [Fraction(float(v)) for v in (-f if minimize else f)]
    total = Fraction(0)
    reduced = goal
    if y is not None:
        used = [(i, Fraction(float(y[i]))) for i in np.flatnonzero(y)]
        total = sum((weight * Fraction(float(b[i])) for i, weight in used),
                    Fraction(0))
        reduced = [goal[j] - sum((weight * Fraction(float(A[i, j]))
                                  for i, weight in used if A[i, j]), Fraction(0))
                   for j in range(n)]
    for j, entry in enumerate(reduced):
        if entry == 0:
            continue
        end = system.ub[j] if entry > 0 else system.lb[j]
        if not np.isfinite(end):
            return None
        total += entry * Fraction(float(end))
    return -total if minimize else total


# One optimum of a batch: the value (None unless the status is 'optimal'),
# the status, and whether the value is proven.
_Optimum = Tuple[Optional[float], LPStatus, bool]


def _as_bound(f: np.ndarray, constant: float, minimize: bool,
              optimum: _Optimum, margin: bool = True) -> LPBound:
    """The optimum of ``f'x`` as the bound on ``constant + f'x`` that
    ``lp_bounds`` returns. Where the sum or its margin overflows, the bound
    is the infinity on the outward side, which claims nothing, and it is
    not proven. Without the margin the sum is rounded outward."""
    value, status, proven = optimum
    if status != 'optimal':
        return LPBound(None, status, False)
    if not f.any():
        return LPBound(float(constant), status, True)
    if not margin:
        bound = _add_dir_scalar(value, constant, -1.0 if minimize else 1.0)
        return LPBound(bound, status, proven and bool(np.isfinite(bound)))
    # Python floats: an overflow gives an infinity, and the margin of an
    # infinity gives one or NaN, without a warning.
    value = float(constant) + float(value)
    margin = float(_lp_pad(value))
    bound = value - margin if minimize else value + margin
    if not np.isfinite(bound):
        return LPBound(-np.inf if minimize else np.inf, status, False)
    return LPBound(bound, status, proven)


def _optimum_of(result) -> _Optimum:
    """The ``_Optimum`` of the ``(x, fval, status, info)`` of one solve."""
    _, fval, status, info = result
    if status != 'optimal':
        return None, status, False
    return fval, status, bool((info or {}).get('proven', False))


def _log_undecided(k: int, result) -> None:
    """Log at DEBUG when the solve of objective ``k`` of a batch, given as
    its ``(x, fval, status, info)``, gave no answer."""
    _, _, status, info = result
    if status not in _DECIDED:
        logger.debug("objective %d of a batch gave no answer: %s", k,
                     (info or {}).get('detail', status))


def _one_by_one(solve, objectives, minimize_flags) -> List[_Optimum]:
    """A batch over rows that are not intact (``_scaled_system``), solved as
    single LPs with ``solve(f, minimize)``: only a single solve proves its
    optimum for the rows as given."""
    optima = []
    for k, (f, do_min) in enumerate(zip(objectives, minimize_flags)):
        result = solve(f, do_min)
        _log_undecided(k, result)
        optima.append(_optimum_of(result))
    return optima


def _with_proofs(optima: List[_Optimum], certify, A, b, box) -> List[_Optimum]:
    """``optima`` with each value that ``certify`` lists pushed outward
    (``_outward_optima``) and flagged where a proof stands behind it. A
    value that is not a finite number after that is no optimum: its answer
    is 'failed' (_NO_NUMBER)."""
    values = [value for value, _, _ in optima]
    proven = set(_outward_optima(values, certify, A, b, box))
    answers = []
    for k, (value, (_, status, was_proven)) in enumerate(zip(values, optima)):
        if value is not None and not np.isfinite(value):
            logger.debug("objective %d of a batch gave no answer: %s", k,
                         _NO_NUMBER)
            answers.append((None, 'failed', False))
        else:
            answers.append((value, status, was_proven or k in proven))
    return answers


def _optima_highspy(
    objectives: List[np.ndarray],
    A: Optional[np.ndarray],
    b: Optional[np.ndarray],
    lb: Optional[np.ndarray],
    ub: Optional[np.ndarray],
    minimize_flags: List[bool],
    n: int,
) -> List[_Optimum]:
    """The optima of a batch on the direct highspy route: one model, and one
    solve per objective that changes only the cost vector. After a solve
    that reaches the iteration limit the rest of the batch runs on a model
    with presolve off."""
    A, b = _rows_or_none(A, b)
    lb, ub = _bound_or_none(lb), _bound_or_none(ub)
    system = _scaled_system(n, A, b, None, None, lb, ub,
                            _HIGHS_SMALL_MATRIX_VALUE)
    if not system.intact:
        return _one_by_one(
            lambda f, do_min: _solve_lp_highspy(f, A, b, lb, ub, do_min),
            objectives, minimize_flags)
    h, presolve = _highs_model(n, system), True

    optima: List[_Optimum] = []
    certify = []    # optima to push outward (see _outward_optima)
    for k, (f, do_min) in enumerate(zip(objectives, minimize_flags)):
        model_status = _run_highs(h, n, f, do_min)
        if presolve and model_status == highspy.HighsModelStatus.kIterationLimit:
            # The next objectives would cycle on these rows as well.
            h, presolve = _highs_model(n, system, presolve=False), False
            model_status = _run_highs(h, n, f, do_min)
        if model_status == highspy.HighsModelStatus.kOptimal:
            y = _highs_row_multipliers(h, system.row_scale, do_min)
            if y is not None or A is None:
                certify.append((k, f, y, do_min))
            optima.append((h.getInfoValue("objective_function_value")[1],
                           'optimal', False))
        elif model_status == highspy.HighsModelStatus.kInfeasible:
            optima.append((None, 'infeasible', False))
        elif model_status == highspy.HighsModelStatus.kUnbounded:
            optima.append((None, 'unbounded', False))
        elif not presolve:
            # Undecided with presolve off as well: the retry is this solve.
            logger.debug("objective %d of a batch gave no answer: %s", k, model_status.name)
            optima.append((None, 'failed', False))
        else:
            # Not decided: retry with presolve off (see _HIGHS_DECIDED). Its
            # optimum is already pushed outward, so it is not certified again.
            retry = _solve_lp_no_presolve(f, A, b, lb, ub, minimize=do_min)
            _log_undecided(k, retry)
            optima.append(_optimum_of(retry))

        # Clear solver state for next solve but keep model
        h.clearSolver()

    return _with_proofs(optima, certify, A, b, (system.lb, system.ub))


def _solve_batch_highspy(
    objectives: List[np.ndarray],
    A: Optional[np.ndarray],
    b: Optional[np.ndarray],
    lb: Optional[np.ndarray],
    ub: Optional[np.ndarray],
    minimize_flags: List[bool],
    n: int,
) -> List[Optional[float]]:
    """``solve_lp_batch`` on the direct highspy route: the values of
    ``_optima_highspy``."""
    return [value for value, _, _ in _optima_highspy(
        objectives, A, b, lb, ub, minimize_flags, n)]


def _optima_scipy(
    objectives: List[np.ndarray],
    A: Optional[np.ndarray],
    b: Optional[np.ndarray],
    lb: Optional[np.ndarray],
    ub: Optional[np.ndarray],
    minimize_flags: List[bool],
    solver: str,
) -> List[_Optimum]:
    """The optima of a batch through scipy's ``linprog``: the HiGHS methods
    'highs-ds' and 'highs-ipm', and every HiGHS solver on a machine without
    highspy. The rows are scaled once; each objective is its own solve."""
    n = objectives[0].size
    system = _scaled_system(n, A, b, None, None, lb, ub,
                            _SCIPY_SMALL_MATRIX_VALUE)
    if not system.intact:
        return _one_by_one(
            lambda f, do_min: _solve_lp_scipy(f, A, b, None, None, lb, ub,
                                              solver, do_min),
            objectives, minimize_flags)
    bounds = list(zip(system.lb, system.ub))

    optima: List[_Optimum] = []
    certify = []    # optima to push outward (see _outward_optima)
    for k, (f, do_min) in enumerate(zip(objectives, minimize_flags)):
        try:
            res = _scipy_linprog(c=f if do_min else -f, A_ub=system.A,
                                 b_ub=system.b, bounds=bounds, method=solver)
        except Exception as e:
            warnings.warn(
                f"LP solve failed for objective {k}: {e}",
                RuntimeWarning,
                stacklevel=4,
            )
            optima.append((None, 'error', False))
            continue
        status = _scipy_status(res)
        if status != 'optimal':
            if status == 'failed':
                logger.debug("objective %d of a batch gave no answer: %s",
                             k, res.message)
            optima.append((None, status, False))
            continue
        y = _scipy_row_multipliers(res, system.row_scale)
        if y is not None or A is None:
            certify.append((k, f, y, do_min))
        optima.append((res.fun if do_min else -res.fun, status, False))

    return _with_proofs(optima, certify, A, b, (system.lb, system.ub))


def _solve_batch_scipy(
    objectives: List[np.ndarray],
    A: Optional[np.ndarray],
    b: Optional[np.ndarray],
    lb: Optional[np.ndarray],
    ub: Optional[np.ndarray],
    minimize_flags: List[bool],
    solver: str,
) -> List[Optional[float]]:
    """``solve_lp_batch`` through scipy's ``linprog``: the values of
    ``_optima_scipy``."""
    return [value for value, _, _ in _optima_scipy(
        objectives, A, b, lb, ub, minimize_flags, solver)]


def _rows_or_none(A, b):
    """``(A, b)`` as float64 arrays of shapes ``(m, n)`` and ``(m,)``, or
    ``(None, None)`` when there is no row. The solve functions below a public
    function get checked input; this keeps them usable when called alone."""
    if A is None or b is None or np.size(A) == 0:
        return None, None
    return (np.asarray(A, dtype=np.float64),
            np.asarray(b, dtype=np.float64).reshape(-1))


def _bound_or_none(bound):
    """A bound array as a flat float64 array, or ``None``."""
    return (None if bound is None
            else np.asarray(bound, dtype=np.float64).reshape(-1))


def _solve_highs_once(f, A, b, lb, ub, minimize: bool, presolve: bool):
    """One LP without equality rows on a fresh highspy model. Returns
    ``(x, fval, status, info)`` like ``solve_lp``: the optimum is pushed
    outward to the proven bound where there is one (``_outward_optimum``),
    and ``info['proven']`` says whether there was.

    An LP whose scaled rows are not intact (``_scaled_system``) is answered
    only with a proven optimum, because the proof is about the rows as
    given. Anything else the solver says is about another system and is
    reported as 'failed'.
    """
    label = 'highspy' if presolve else 'highspy-nopresolve'
    f = np.asarray(f, dtype=np.float64).reshape(-1)
    n = f.size
    A, b = _rows_or_none(A, b)
    lb, ub = _bound_or_none(lb), _bound_or_none(ub)
    system = _scaled_system(n, A, b, None, None, lb, ub,
                            _HIGHS_SMALL_MATRIX_VALUE)

    h = _highs_model(n, system, presolve=presolve)
    model_status = _run_highs(h, n, f, minimize)

    if model_status == highspy.HighsModelStatus.kOptimal:
        y = _highs_row_multipliers(h, system.row_scale, minimize)
        fval, proven = _outward_optimum(
            h.getInfoValue("objective_function_value")[1], f, y, A, b,
            (system.lb, system.ub), minimize)
        if not np.isfinite(fval):
            return _undecided('failed', _NO_NUMBER, label)
        if not (proven or system.intact):
            return _undecided('failed', _ENTRY_LOST, label)
        x_opt = np.array(h.getSolution().col_value)
        return x_opt, fval, 'optimal', {'solver': label, 'proven': proven}
    if not system.intact:
        return _undecided('failed', _ENTRY_LOST, label)
    if model_status == highspy.HighsModelStatus.kUnbounded:
        return None, None, 'unbounded', {'solver': label}
    if model_status == highspy.HighsModelStatus.kInfeasible:
        return None, None, 'infeasible', {'solver': label}
    # Anything else (kUnknown, kModelEmpty from rejected inputs, limits, solve
    # errors, kUnboundedOrInfeasible, ...) is a FAILURE, not a verdict: callers
    # that treat 'infeasible' as an emptiness certificate (e.g. vacuous-UNSAT
    # paths) must never see solver failures collapsed into it.
    return _undecided(
        'failed',
        f"HiGHS ended with the model status {model_status.name}", label)


def _solve_lp_highspy(
    f: np.ndarray,
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    minimize: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[float], LPStatus, Dict[str, Any]]:
    """Solve one LP on the direct highspy route (no equality rows).

    A solve that HiGHS leaves undecided is retried once with presolve off
    (see ``_HIGHS_DECIDED``). That solve's 'infeasible' is no stronger than
    this one's would have been, and every verdict path confirms an
    'infeasible' before reading it as empty.
    """
    result = _solve_highs_once(f, A, b, lb, ub, minimize, presolve=True)
    if result[2] in _DECIDED:
        return result
    retry = _solve_lp_no_presolve(f, A, b, lb, ub, minimize=minimize)
    return retry if retry[2] in _DECIDED else result


def solve_lp(
    f: np.ndarray,
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    Aeq: Optional[np.ndarray] = None,
    beq: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    lp_solver: Optional[str] = None,
    minimize: bool = True,
    **solver_kwargs
) -> Tuple[Optional[np.ndarray], Optional[float], LPStatus, Dict[str, Any]]:
    """
    Solve linear programming problem.

    Solves::

        min/max f^T * x
        subject to:
            A * x <= b       (inequality constraints)
            Aeq * x = beq    (equality constraints)
            lb <= x <= ub    (bounds)

    Args:
        f: Objective coefficient vector (n,) or (n, 1)
        A: Inequality constraint matrix (m, n)
        b: Inequality constraint vector (m,) or (m, 1)
        Aeq: Equality constraint matrix (p, n)
        beq: Equality constraint vector (p,) or (p, 1)
        lb: Lower bounds (n,) or (n, 1)
        ub: Upper bounds (n,) or (n, 1)
        lp_solver: Solver to use:

            - None: the solver set with n2v.set_lp_solver
            - 'highs': HiGHS, through highspy where installed
            - 'highs-ds': HiGHS dual simplex
            - 'highs-ipm': HiGHS interior point method
            - Any CVXPY solver name ('CLARABEL', 'SCS', 'OSQP', etc.)
        minimize: If True, minimize; otherwise maximize
        **solver_kwargs: Keywords for the solver, handed to scipy's
            ``linprog`` on a HiGHS solver (``options={'time_limit': 5}``)
            and to CVXPY's ``solve`` otherwise. The direct highspy route
            takes none, so a HiGHS LP with keywords runs through scipy.

    Returns:
        Tuple of (x, fval, status, info):

        - x: Optimal solution vector (or None)
        - fval: Optimal objective value (or None). The HiGHS routes
          (highspy and scipy) return the more outward of the solver's
          value and a proven bound built from the solver's multipliers
          (see ``_outward_optimum``), where that bound exists; the
          value then never lies inside the true optimum.
        - status: How the solve ended: one of the six strings of
          LPStatus
        - info: Dictionary with solver information. With an optimum, under
          ``'proven'`` whether ``fval`` is such a proven bound (never
          on the CVXPY route). Under ``'detail'`` the reason of a
          solve that gave no answer.

    Raises:
        UnsupportedError: the solver is not installed.
        TypeError, ValueError: the arrays cannot be read as an LP (see
            ``_checked_system``).
    """
    solver = resolve_lp_solver(lp_solver)
    f = _checked_objective(f)
    A, b, Aeq, beq, lb, ub = _checked_system(f.size, A, b, Aeq, beq, lb, ub)

    count("n_lp_solves")

    if (_HAS_HIGHSPY and solver == 'highs'
            and Aeq is None and not solver_kwargs):
        result = _solve_lp_highspy(f, A, b, lb, ub, minimize)
    elif solver in HIGHS_SOLVERS:
        result = _solve_lp_scipy(
            f, A, b, Aeq, beq, lb, ub, solver, minimize, **solver_kwargs)
    else:
        result = _solve_lp_cvxpy(
            f, A, b, Aeq, beq, lb, ub, solver, minimize, **solver_kwargs)

    status, info = result[2], result[3]
    if status in ('failed', 'error'):
        logger.debug("solve_lp on %s gave no answer: %s", solver,
                     info.get('detail', status))
    return result


def _solve_lp_scipy(
    f: np.ndarray,
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    Aeq: Optional[np.ndarray] = None,
    beq: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    method: str = 'highs',
    minimize: bool = True,
    **solver_kwargs
) -> Tuple[Optional[np.ndarray], Optional[float], LPStatus, Dict[str, Any]]:
    """Solve one LP with a HiGHS method of ``scipy.optimize.linprog``.

    ``solver_kwargs`` go to ``linprog`` as they are. The optimum is pushed
    outward and flagged as in ``_solve_highs_once``; the proof takes the
    multipliers of the equality rows as well. An LP whose scaled rows are
    not intact is answered as there.
    """
    f = np.asarray(f, dtype=np.float64).reshape(-1)
    n = f.size
    A, b = _rows_or_none(A, b)
    Aeq, beq = _rows_or_none(Aeq, beq)
    lb, ub = _bound_or_none(lb), _bound_or_none(ub)
    label = f'scipy_{method}'

    system = _scaled_system(n, A, b, Aeq, beq, lb, ub,
                            _SCIPY_SMALL_MATRIX_VALUE)

    try:
        result = _scipy_linprog(
            c=f if minimize else -f,
            A_ub=system.A,
            b_ub=system.b,
            A_eq=system.Aeq,
            b_eq=system.beq,
            bounds=list(zip(system.lb, system.ub)),
            method=method,
            **solver_kwargs
        )
    except Exception as e:
        return _undecided('error', str(e), label)

    # SOUNDNESS: 'infeasible' is verdict-bearing, so it is read from the
    # status code and the HiGHS text together, never from a failure message
    # that merely mentions a primal status.
    status = _scipy_status(result)
    info = {
        'solver': label,
        'num_iters': result.nit if hasattr(result, 'nit') else None,
        'message': result.message,
    }
    if status == 'optimal':
        y = _scipy_row_multipliers(result, system.row_scale)
        z = _scipy_eq_multipliers(result, system.eq_scale)
        fval, proven = _outward_optimum(
            result.fun if minimize else -result.fun, f, y, A, b,
            (system.lb, system.ub), minimize, Aeq, beq, z)
        if not np.isfinite(fval):
            return _undecided('failed', _NO_NUMBER, label)
        if not (proven or system.intact):
            return _undecided('failed', _ENTRY_LOST, label)
        info['proven'] = proven
        return result.x, fval, status, info
    if not system.intact:
        return _undecided('failed', _ENTRY_LOST, label)
    if status == 'failed':
        info['detail'] = str(result.message)
    return None, None, status, info


def _solve_lp_cvxpy(
    f: np.ndarray,
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    Aeq: Optional[np.ndarray] = None,
    beq: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    solver: Optional[str] = None,
    minimize: bool = True,
    **solver_kwargs
) -> Tuple[Optional[np.ndarray], Optional[float], LPStatus, Dict[str, Any]]:
    """Solve one LP with a CVXPY solver. ``solver_kwargs`` go to CVXPY's
    ``solve``. The rows are handed over as given, and the optimum is the
    solver's own: nothing here pushes it outward, and ``info['proven']`` is
    False."""
    import cvxpy as cp  # here, because it takes long to load and few runs need it
    check_time()
    f = np.asarray(f, dtype=np.float64).reshape(-1)
    A, b = _rows_or_none(A, b)
    Aeq, beq = _rows_or_none(Aeq, beq)
    lb, ub = _bound_or_none(lb), _bound_or_none(ub)

    x = cp.Variable(f.size)
    objective = cp.Minimize(f @ x) if minimize else cp.Maximize(f @ x)
    constraints = []
    if A is not None:
        constraints.append(A @ x <= b)
    if Aeq is not None:
        constraints.append(Aeq @ x == beq)
    if lb is not None:
        constraints.append(x >= lb)
    if ub is not None:
        constraints.append(x <= ub)
    prob = cp.Problem(objective, constraints)

    # With None, CVXPY chooses the solver.
    label = solver or 'cvxpy'
    try:
        prob.solve(solver=solver, **solver_kwargs)
    except Exception as e:
        return _undecided('error', str(e), label)

    stats = getattr(prob, 'solver_stats', None)
    info = {
        'solver': stats.solver_name if stats is not None else label,
        'num_iters': stats.num_iters if stats is not None else None,
        'setup_time': stats.setup_time if stats is not None else None,
        'solve_time': stats.solve_time if stats is not None else None,
    }
    if prob.status in ('optimal', 'optimal_inaccurate'):
        info['proven'] = False
        return x.value, prob.value, prob.status, info
    if prob.status in ('infeasible', 'unbounded'):
        return None, None, prob.status, info
    # Every other status decides nothing: a limit, a solver error, and the
    # '*_inaccurate' verdicts of first-order solvers, which are explicitly
    # uncertified claims and must never surface as verdicts.
    info['detail'] = f"CVXPY reported the status {prob.status!r}"
    return None, None, 'failed', info


# ============================================================================
# Emptiness
# ============================================================================

def _feasibility_robust(A, b, lb, ub):
    """Feasibility of ``{A x <= b, lb <= x <= ub}`` solved the careful way:
    HiGHS with presolve OFF on a scaled system (scipy with presolve off as
    the fallback). Returns `(status, ray)` with status 'optimal' (a point
    exists), 'infeasible' or 'failed', and `ray` the solver's dual ray for
    the rows as given (None when unavailable).

    Rationale: HiGHS's default presolve declares FEASIBLE systems infeasible
    when coefficient scales fall near its 1e-7 tolerances (measured 2026-09-16:
    false 'infeasible' on 5-75 of 300 known-feasible systems at coefficient
    scales 1e-7..1e-9, and on triangle-relaxed neurons with a variable range
    ~1e-8 -- 0 of 300 with presolve off). The plain status is therefore not a
    certificate of emptiness on its own.

    A system whose scaled rows are not intact (_scaled_system) reaches the
    solver without some of its entries, so the solver reports on another
    system. Its 'infeasible' is returned only where the dual ray proves that
    the rows as given have no point (_farkas_certified_empty, which needs a
    finite box). Anything else it says is 'failed'.
    """
    A, b = _rows_or_none(A, b)
    lb, ub = _bound_or_none(lb), _bound_or_none(ub)
    n = _dimension(A, None, lb, ub)
    if n is None:
        return 'failed', None
    system = _scaled_system(
        n, A, b, None, None, lb, ub,
        _HIGHS_SMALL_MATRIX_VALUE if _HAS_HIGHSPY
        else _SCIPY_SMALL_MATRIX_VALUE)
    if not system.intact and not _can_certify(A, lb, ub):
        return 'failed', None
    f = np.zeros(n)

    if _HAS_HIGHSPY:
        h = _highs_model(n, system, presolve=False)
        st = _run_highs(h, n, f, minimize=True)
        if st == highspy.HighsModelStatus.kOptimal:
            return ('optimal' if system.intact else 'failed'), None
        if st == highspy.HighsModelStatus.kInfeasible:
            ray = None
            try:
                _, has_ray, ray_s = h.getDualRay()
                # (a ray shorter than A means HiGHS rejected rows; unusable)
                if has_ray and A is not None and len(ray_s) == A.shape[0]:
                    # a ray of the scaled rows A_i / s_i is the ray
                    # y_i / s_i of the rows as given
                    ray = (np.asarray(ray_s, dtype=np.float64).reshape(-1)
                           / system.row_scale)
            except Exception:  # pragma: no cover - API drift
                ray = None
            if not system.intact and (
                    ray is None
                    or not _farkas_certified_empty(A, b, lb, ub, ray)):
                return 'failed', None
            return 'infeasible', ray
        return 'failed', None

    res = _scipy_linprog(f, A_ub=system.A, b_ub=system.b,
                         bounds=list(zip(system.lb, system.ub)),
                         method='highs', options={'presolve': False})
    status = _scipy_status(res)
    return (status if status in ('optimal', 'infeasible') else 'failed'), None


def _farkas_certified_empty(A, b, lb, ub, ray) -> bool:
    """Rigorous emptiness from a dual ray, via the NS certificate.

    For any ``y >= 0`` and every feasible ``x``: ``0 = 0'x >= min_box (A'y)'x
    - y'b``. The NS bound evaluates the right-hand side with outward rounding,
    so a strictly positive value is a machine-checked proof that no feasible
    ``x`` exists -- exactly the certificate the batched contraction uses.
    Either sign of the ray is tried (solver conventions differ); a wrong sign
    only yields a vacuous bound, never a false certificate.
    """
    if A is None or not np.size(A) or ray is None:
        return False
    if lb is None or ub is None:
        return False
    lb = np.asarray(lb, dtype=np.float64).flatten()
    ub = np.asarray(ub, dtype=np.float64).flatten()
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        return False
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).flatten()
    n = A.shape[1]
    for sign in (-1.0, 1.0):
        y = np.nan_to_num(np.clip(sign * ray, 0.0, None), nan=0.0,
                          posinf=0.0, neginf=0.0)
        if not np.any(y):
            continue
        # certified upper bound on max 0'x over the system; < 0 => empty
        u0 = ns_bound(np.zeros(n), y, A=A, b=b, lb=lb, ub=ub)
        if np.isfinite(u0) and u0 < 0.0:
            return True
    return False


# Row slack used when no machine-checked certificate can be formed (see
# ``confirm_infeasible``): the size of HiGHS's own 1e-7 primal feasibility
# tolerance, so a presolve-off 'infeasible' is accepted only if the system
# stays infeasible after every row is loosened by about that much.
_UNCERTIFIED_ROW_SLACK = 1e-7


def _stacked_rows(A, b, Aeq=None, beq=None):
    """``A x <= b`` and ``Aeq x = beq`` as one inequality system, each
    equality written as the two rows ``+-Aeq x <= +-beq``. Returns
    ``(None, None)`` when there are no rows."""
    blocks, rhs = [], []
    if A is not None:
        blocks.append(np.asarray(A, dtype=np.float64))
        rhs.append(np.asarray(b, dtype=np.float64).flatten())
    if Aeq is not None:
        Aeq = np.asarray(Aeq, dtype=np.float64)
        beq = np.asarray(beq, dtype=np.float64).flatten()
        blocks += [Aeq, -Aeq]
        rhs += [beq, -beq]
    if not blocks:
        return None, None
    return np.vstack(blocks), np.concatenate(rhs)


def _can_certify(A, lb, ub) -> bool:
    """Whether a machine-checked emptiness certificate can be formed: it needs
    the solver's dual ray (highspy), at least one row, and a finite box (the
    NS bound multiplies each column's reduced cost by its box endpoint, which
    is infinite for an unbounded column)."""
    if not _HAS_HIGHSPY or A is None or np.size(A) == 0:
        return False
    if lb is None or ub is None:
        return False
    return bool(np.all(np.isfinite(np.asarray(lb, dtype=np.float64)))
                and np.all(np.isfinite(np.asarray(ub, dtype=np.float64))))


def _careful_emptiness(A, b, lb, ub, tol: float = _UNCERTIFIED_ROW_SLACK):
    """Shared core of ``confirm_infeasible`` and ``check_feasibility`` for
    ``{A x <= b, lb <= x <= ub}`` (equalities already stacked as rows).

    Returns `(status, evidence)`: `status` is the deciding careful solve's
    status ('optimal', 'infeasible' or 'failed'); `evidence` is
    'certificate' when emptiness is machine-checked, 'status' when only a
    presolve-off 'infeasible' supports it (no certificate could be formed),
    and None when emptiness is not shown.
    """
    if A is not None:
        A = np.asarray(A, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64).flatten()
    if _can_certify(A, lb, ub):
        lb = np.asarray(lb, dtype=np.float64).flatten()
        ub = np.asarray(ub, dtype=np.float64).flatten()
        # rigorous bound on the round-to-nearest error of each row's residual
        # A_i x - b_i over the box (a (k_i + 1)-term sum, k_i the nonzeros)
        b_s = b + outward_interval_slack(np.abs(b), A, lb, ub)
        status, ray = _feasibility_robust(A, b_s, lb, ub)
        if status != 'infeasible':
            return status, None
        if ray is not None:
            certified = _farkas_certified_empty(A, b_s, lb, ub, ray)
            return status, ('certificate' if certified else None)
        # 'infeasible' without a dual ray: decide as without a certificate
    b_t = None if A is None else b + tol * (1.0 + np.abs(b))
    status, _ = _feasibility_robust(A, b_t, lb, ub)
    return status, ('status' if status == 'infeasible' else None)


def confirm_infeasible(A, b, lb, ub, Aeq=None, beq=None,
                       tol: float = _UNCERTIFIED_ROW_SLACK, *,
                       proof_only: bool = False) -> bool:
    """Return True only if ``{A x <= b, Aeq x = beq, lb <= x <= ub}`` is
    infeasible ROBUSTLY. A plain 'infeasible' from the default solve is not
    evidence (presolve artefacts on tiny-scale systems, measured). Each
    equality is handled as a pair of opposite rows.

    With highspy and a finite box (the case on verdict paths: reach keeps
    finite predicate boxes) emptiness is machine-checked:

      1. every row is slackened by a rigorous bound on the round-to-nearest
         error of evaluating its residual over the box,
         ``SAFETY * gamma_{k_i+1} * (|A_i| max(|lb|, |ub|) + |b_i|)`` with
         ``k_i`` the row's nonzeros (``outward_interval_slack``). A box point
         whose rows pass a float64 check is therefore never certified away,
         while the slack stays a few ulps per term. (A flat
         ``1e-7 * (1 + |b_i|)`` on every star row was amplified by the output
         weights into ~1e-6 relative and turned certified-disjoint stars into
         UNKNOWN; rounding of the spec rows themselves is covered by
         ``outward_spec_rows``.)
      2. re-solve with presolve OFF on row-scaled data; feasible -> False;
      3. on 'infeasible' require the solver's dual ray to pass the
         outward-rounded Farkas/NS check (``_farkas_certified_empty``): a
         machine-checked proof that the slackened system, and hence the
         given one, is empty.

    The certificate decides emptiness in real arithmetic. A system whose only
    "feasible" points pass a float64 check through rounding alone (a spec
    threshold equal to a float64-evaluated output, say) can be certified
    empty; it is empty over the reals.

    Without a finite box (the NS bound is infinite on an unbounded column),
    without highspy (scipy returns no dual ray) or without a ray, no
    certificate can be formed. The presolve-off 'infeasible' status is then
    accepted on rows slackened by ``tol * (1 + |b_i|)``, a margin the size
    of the solver's own primal tolerance, so a system the solver can only
    just call infeasible is not declared empty. That is evidence, not a
    proof (it is the trust main placed in these statuses): on badly
    conditioned rows a feasible system can still come back empty. Every
    caller reaches this only after another solve already reported the
    system infeasible, so two differently configured solves must agree.

    This is the single emptiness certificate used on verdict paths; an
    unconfirmed 'infeasible' is treated as "not decided" (never as empty).
    With `proof_only=True` the answer is True only on the machine-checked
    certificate, never on the status alone.

    Raises:
        TypeError, ValueError: the arrays cannot be read as a system (see
            ``_checked_system``).
    """
    n = _dimension(A, Aeq, lb, ub)
    if n is None:
        return False    # no row and no bound: every point of any space
    A, b, Aeq, beq, lb, ub = _checked_system(n, A, b, Aeq, beq, lb, ub)
    A, b = _stacked_rows(A, b, Aeq, beq)
    _, evidence = _careful_emptiness(A, b, lb, ub, tol)
    if proof_only:
        return evidence == 'certificate'
    return evidence is not None


def _solve_lp_no_presolve(f, A, b, lb, ub, minimize: bool = True):
    """Solve an LP the careful way (HiGHS, presolve off, scaled rows). It is
    the retry of a solve that HiGHS left undecided, and the first half of
    ``_solve_lp_careful``. Returns `(x, fval, status, info)` like solve_lp;
    'failed' without highspy.
    """
    if not _HAS_HIGHSPY:
        return _undecided('failed', "highspy is not installed",
                          'highspy-nopresolve')
    return _solve_highs_once(f, A, b, lb, ub, minimize, presolve=False)


def _solve_lp_careful(f, A, b, lb, ub, minimize: bool = True):
    """``_solve_lp_no_presolve``, with scipy's HiGHS (presolve off, scaled
    rows) standing in when highspy is absent. For LP optima used as bounds
    without a certificate (``Star.with_finite_predicate_box``): the default
    presolve was measured to move such optima far inside the true range on
    tiny-coefficient systems. The input is checked as in ``solve_lp``."""
    f = _checked_objective(f)
    A, b, _, _, lb, ub = _checked_system(f.size, A, b, None, None, lb, ub)
    if _HAS_HIGHSPY:
        return _solve_lp_no_presolve(f, A, b, lb, ub, minimize=minimize)
    return _solve_lp_scipy(f, A, b, None, None, lb, ub, 'highs',
                           minimize, options={'presolve': False})


def check_feasibility(
    A: Optional[np.ndarray] = None,
    b: Optional[np.ndarray] = None,
    Aeq: Optional[np.ndarray] = None,
    beq: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    lp_solver: Optional[str] = None,
) -> bool:
    """
    Check whether ``{A x <= b, Aeq x = beq, lb <= x <= ub}`` may be feasible.

    The answer is one-sided: False only when ``confirm_infeasible``'s
    emptiness test accepts (a machine-checked certificate when highspy is
    available and the box is finite). True means "not shown empty": feasible,
    or infeasible by less than the test can resolve. That is the safe reading
    on verdict paths, where an empty set is vacuously safe.

    Args:
        Same as solve_lp (excluding f and minimize)

    Returns:
        False if the system is shown empty, True otherwise.

    Raises:
        LPFailure: no solve decided the question (a solver limit or numerical
            failure); that is not evidence of emptiness.
        UnsupportedError: the solver is not installed.
        TypeError, ValueError: the arrays cannot be read as a system (see
            ``_checked_system``), or nothing states the number of variables.
    """
    solver = resolve_lp_solver(lp_solver)

    n = _dimension(A, Aeq, lb, ub)
    if n is None:
        raise ValueError("Cannot determine problem dimension")
    A, b, Aeq, beq, lb, ub = _checked_system(n, A, b, Aeq, beq, lb, ub)

    A_all, b_all = None, None
    if _HAS_HIGHSPY and solver == 'highs':
        A_all, b_all = _stacked_rows(A, b, Aeq, beq)
    if _can_certify(A_all, lb, ub):
        # One careful solve decides here. Running the default solve first
        # would only duplicate it: that solve's 'infeasible' is not a
        # certificate and has to be confirmed by this same careful solve.
        status, evidence = _careful_emptiness(A_all, b_all, lb, ub)
        if evidence == 'certificate':
            return False
        if evidence is None and status in ('optimal', 'infeasible'):
            return True
        # The careful solve failed, or reported 'infeasible' without a dual
        # ray: the default solve below must agree before anything is empty.

    # Use zero objective (feasibility problem)
    f = np.zeros(n)

    _, _, status, _ = solve_lp(
        f, A, b, Aeq, beq, lb, ub, lp_solver=solver, minimize=True
    )

    # SOUNDNESS: only an explicit ``infeasible`` status is evidence of
    # emptiness. Every other non-optimal status ('unbounded', 'failed',
    # 'error') means the solver did not decide the question, and callers
    # that read a plain False as "provably empty" would turn a solver failure
    # into a false UNSAT (empty set => vacuously safe). Raise instead, so the
    # caller must decide explicitly (the refine engine degrades to UNKNOWN).
    if status in _OPTIMAL:
        return True
    if status == 'infeasible':
        # SOUNDNESS: the default solve's 'infeasible' is not a certificate on
        # tiny-scale or near-degenerate systems (presolve artefact, measured).
        # Confirm robustly; an unconfirmed infeasibility is reported as
        # FEASIBLE, i.e. "not provably empty", which is the safe direction.
        return not confirm_infeasible(A, b, lb, ub, Aeq=Aeq, beq=beq)
    raise LPFailure(
        f"feasibility LP did not decide: solver status {str(status)!r}; "
        f"this is not evidence of emptiness"
    )
