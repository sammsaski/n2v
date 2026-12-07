"""
What the LP functions refuse, what they ignore, and what they report.

``solve_lp``, ``solve_lp_batch``, ``check_feasibility`` and
``confirm_infeasible`` read an LP given as arrays. These tests fix the inputs
they refuse (a solver that is not installed, a number that is not a number, a
number that float64 would round, a sparse matrix), the rows they ignore (a right-hand side of plus infinity), and
the status and the solve count they report.
"""

import logging
import types
import typing

import cvxpy as cp
import numpy as np
import pytest
from scipy import sparse

from n2v.config import CVXPY_SOLVER_PACKAGES, HIGHS_SOLVERS, LP_SOLVERS
from n2v.errors import UnsupportedError
from n2v.profiling import PHASE, profile, region
from n2v.sets import Star
from n2v.utils import lpsolver
from n2v.utils.lpsolver import (
    LPStatus,
    check_feasibility,
    confirm_infeasible,
    lp_bounds,
    solve_lp,
    solve_lp_batch,
)

# The triangle x0 + 2 x1 <= 4, x0 >= 1/2, x0 - x1 <= 5/2 inside the box
# [0, 3]^2, with one equality row for the functions that take one.
_F = np.array([1.0, -1.0])
_A = np.array([[1.0, 2.0], [-1.0, 0.0], [1.0, -1.0]])
_B = np.array([4.0, -0.5, 2.5])
_AEQ = np.array([[1.0, 1.0]])
_BEQ = np.array([2.0])
_LB = np.zeros(2)
_UB = np.full(2, 3.0)

# One solver per route of the LP layer: direct highspy, scipy, CVXPY.
_ROUTES = [None, "highs-ds", "CLARABEL"]


def _stopped_solve():
    """``solve_lp`` on a feasible LP in 4 variables that the dual simplex of
    scipy's HiGHS does not finish within the one iteration it is allowed
    (data in multiples of 1/64)."""
    rng = np.random.default_rng(3)
    A = np.round(rng.normal(size=(6, 4)) * 64) / 64
    b = np.round(rng.uniform(1, 2, size=6) * 64) / 64
    f = np.round(rng.normal(size=4) * 64) / 64
    return solve_lp(f, A, b, lb=-np.ones(4), ub=np.ones(4),
                    lp_solver="highs-ds", options={"maxiter": 1})


def _lp(**changed):
    """The triangle LP as keyword arguments, with ``changed`` replacing or
    removing (value ``...``) some of them. Every array is a fresh copy."""
    args = dict(f=_F, A=_A, b=_B, Aeq=_AEQ, beq=_BEQ, lb=_LB, ub=_UB)
    args.update(changed)
    return {name: np.array(value, dtype=float) for name, value in args.items()
            if value is not ...}


def _with_entry(name, value):
    """The triangle LP with the first entry of the array ``name`` replaced by
    ``value``."""
    array = _lp()[name]
    array.flat[0] = value
    return array


# How each function is called with the pieces of an LP that it takes.
_CALLS = {
    "solve_lp": lambda lp, solver: solve_lp(lp_solver=solver, **lp),
    "solve_lp_batch": lambda lp, solver: solve_lp_batch(
        [lp["f"]], lp.get("A"), lp.get("b"), lp.get("lb"), lp.get("ub"),
        lp_solver=solver),
    "lp_bounds": lambda lp, solver: lp_bounds(
        [lp["f"]], lp.get("A"), lp.get("b"), lp.get("lb"), lp.get("ub"),
        lp_solver=solver),
    "check_feasibility": lambda lp, solver: check_feasibility(
        lp_solver=solver, **{k: v for k, v in lp.items() if k != "f"}),
    "confirm_infeasible": lambda lp, solver: confirm_infeasible(
        lp.get("A"), lp.get("b"), lp.get("lb"), lp.get("ub"),
        Aeq=lp.get("Aeq"), beq=lp.get("beq")),
}

# The arrays each function takes.
_TAKES = {
    "solve_lp": ["f", "A", "b", "Aeq", "beq", "lb", "ub"],
    "solve_lp_batch": ["f", "A", "b", "lb", "ub"],
    "lp_bounds": ["f", "A", "b", "lb", "ub"],
    "check_feasibility": ["A", "b", "Aeq", "beq", "lb", "ub"],
    "confirm_infeasible": ["A", "b", "Aeq", "beq", "lb", "ub"],
}


def _lp_for(entry, **changed):
    """The triangle LP cut down to the arrays that ``entry`` takes."""
    lp = _lp(**changed)
    return {name: lp[name] for name in _TAKES[entry] if name in lp}


_ENTRY_AND_ARRAY = [(entry, name) for entry in _TAKES for name in _TAKES[entry]]


# ---------------------------------------------------------------------------
# A solver that is not installed
# ---------------------------------------------------------------------------

def _a_solver_that_is_not_installed():
    """The name of a CVXPY solver that n2v lists and this environment lacks."""
    installed = set(cp.installed_solvers())
    missing = sorted(set(CVXPY_SOLVER_PACKAGES) - installed)
    if not missing:
        pytest.skip("every CVXPY solver that n2v names is installed here")
    return missing[0]


@pytest.mark.parametrize("entry", ["solve_lp", "solve_lp_batch", "lp_bounds",
                                   "check_feasibility"])
def test_a_solver_that_is_not_installed_is_refused(entry):
    """Each function that takes a solver raises ``UnsupportedError`` for one
    that is not installed, and the message names the solver and the package
    that provides it. ``solve_lp`` returned an error status, the batch
    returned None for every objective, as it does for an infeasible LP, and
    ``check_feasibility`` raised ``LPFailure``."""
    name = _a_solver_that_is_not_installed()
    with pytest.raises(UnsupportedError) as refusal:
        _CALLS[entry](_lp_for(entry), name)
    message = str(refusal.value)
    assert name in message and "not installed" in message
    assert CVXPY_SOLVER_PACKAGES[name] in message


def test_every_cvxpy_solver_names_its_package():
    """Each solver that runs through CVXPY is listed with the Python package
    that provides it, which the refusal of a missing solver names. The HiGHS
    solvers run on scipy and need none."""
    for solver in LP_SOLVERS:
        if solver not in HIGHS_SOLVERS:
            assert CVXPY_SOLVER_PACKAGES[solver], solver
    assert CVXPY_SOLVER_PACKAGES["GUROBI"] == "gurobipy"


# ---------------------------------------------------------------------------
# Numbers that are not numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry, name", _ENTRY_AND_ARRAY)
@pytest.mark.parametrize("solver", _ROUTES)
def test_nan_is_refused(entry, name, solver):
    """A NaN anywhere in an LP raises ``ValueError`` naming the array. A NaN
    objective came back as the optimum NaN with the status 'optimal', and a
    row with a NaN was dropped and the LP solved without it."""
    lp = _lp_for(entry, **{name: _with_entry(name, np.nan)})
    with pytest.raises(ValueError, match=f"(?s){name}\\b.*NaN"):
        _CALLS[entry](lp, solver)


@pytest.mark.parametrize("entry, name", _ENTRY_AND_ARRAY)
def test_a_number_that_float64_would_round_is_refused(entry, name):
    """An array with an integer that float64 cannot hold (``2^53 + 1``)
    raises ``ValueError`` naming the array. The LP functions compute in
    float64 and their proofs are about the numbers they computed with: such
    a number was rounded without notice, and an optimum flagged as proven
    could lie inside the exact one."""
    lp = _lp_for(entry)
    array = np.round(lp[name]).astype(np.int64)
    array.flat[0] = 2 ** 53 + 1
    lp[name] = array
    with pytest.raises(ValueError,
                       match=f"{name} holds a number that float64"):
        _CALLS[entry](lp, None)


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52,
                    reason="np.longdouble is float64 on this platform")
def test_an_extended_float_that_float64_would_round_is_refused():
    """``max x`` over ``[0, 2^-1100]`` with the box end in extended
    precision: ``solve_lp`` answered 0 and flagged it as proven, below the
    exact maximum. The constant of ``lp_bounds`` is data like the rest."""
    tiny = np.array([np.ldexp(np.longdouble(1), -1100)])
    with pytest.raises(ValueError, match="ub holds a number that float64"):
        solve_lp(np.array([1.0]), lb=np.zeros(1), ub=tiny, minimize=False)
    with pytest.raises(ValueError, match="f holds a number that float64"):
        lp_bounds([tiny], lb=np.zeros(1), ub=np.ones(1))
    wide = np.array([np.longdouble(1) + np.ldexp(np.longdouble(1), -60)])
    for constants in (wide, [2 ** 53 + 1]):
        with pytest.raises(ValueError,
                           match="constants holds a number that float64"):
            lp_bounds([np.zeros(1)], lb=np.zeros(1), ub=np.ones(1),
                      constants=constants)


def test_integer_data_gives_the_answer_of_the_same_floats():
    """An LP given in integers is the LP of the same numbers in float64:
    the same point, optimum and bound. Catches a check that refuses a type
    and not a number."""
    f, A, b = [1, -1], [[1, 2], [-1, 0], [1, -1]], [4, 0, 2]
    lb, ub = [0, 0], [3, 3]
    as_int = [np.array(v, dtype=np.int64) for v in (f, A, b, lb, ub)]
    as_float = [np.array(v, dtype=np.float64) for v in (f, A, b, lb, ub)]
    x_i, fval_i, status_i, _ = solve_lp(*as_int[:3], lb=as_int[3], ub=as_int[4])
    x_f, fval_f, status_f, _ = solve_lp(*as_float[:3], lb=as_float[3],
                                        ub=as_float[4])
    assert status_i == status_f == "optimal"
    assert fval_i == fval_f and x_i.tolist() == x_f.tolist()
    assert (lp_bounds([as_int[0]], *as_int[1:], constants=[5])
            == lp_bounds([as_float[0]], *as_float[1:], constants=[5.0]))


# Infinite entries that state nothing an LP can hold: an infinite coefficient,
# an equality with an infinite right-hand side, a row that nothing satisfies,
# and a variable whose bound leaves it no value.
_NO_MEANING = [("f", np.inf), ("f", -np.inf), ("A", np.inf), ("A", -np.inf),
               ("Aeq", np.inf), ("beq", np.inf), ("beq", -np.inf),
               ("b", -np.inf), ("lb", np.inf), ("ub", -np.inf)]


@pytest.mark.parametrize("entry", list(_TAKES))
@pytest.mark.parametrize("name, value", _NO_MEANING)
def test_an_infinite_entry_without_a_meaning_is_refused(entry, name, value):
    """An infinite objective or row coefficient, an infinite right-hand side
    of an equality, a right-hand side of minus infinity, a lower bound of
    plus infinity and an upper bound of minus infinity raise ``ValueError``
    naming the array."""
    if name not in _TAKES[entry]:
        pytest.skip(f"{entry} takes no {name}")
    lp = _lp_for(entry, **{name: _with_entry(name, value)})
    with pytest.raises(ValueError, match=f"{name}\\b"):
        _CALLS[entry](lp, None)


@pytest.mark.parametrize("solver", _ROUTES)
def test_an_open_bound_is_no_bound(solver):
    """A lower bound of minus infinity and an upper bound of plus infinity
    are valid: the variable has no bound on that side. The rows alone hold
    the triangle, so the optimum is the one of the bounded LP."""
    tol = 1e-6
    _, bounded, status, _ = solve_lp(_F, _A, _B, lb=_LB, ub=_UB,
                                     lp_solver=solver)
    assert status == "optimal"
    _, value, status, _ = solve_lp(
        _F, np.vstack([_A, [0.0, -1.0]]), np.append(_B, 0.0),
        lb=np.full(2, -np.inf), ub=np.full(2, np.inf), lp_solver=solver)
    assert status == "optimal"
    assert value == pytest.approx(bounded, abs=tol)


# ---------------------------------------------------------------------------
# Rows that say nothing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("solver", _ROUTES)
def test_a_row_with_an_infinite_right_hand_side_changes_no_answer(solver):
    """Rows whose right-hand side is plus infinity (one with coefficients and
    one without) hold for every point. Each function answers as it does
    without them, in both senses, to the last bit."""
    A = np.vstack([_A, [1.0, 1.0], [0.0, 0.0]])
    b = np.concatenate([_B, [np.inf, np.inf]])
    for minimize in (True, False):
        plain = solve_lp(_F, _A, _B, lb=_LB, ub=_UB, lp_solver=solver,
                         minimize=minimize)
        padded = solve_lp(_F, A, b, lb=_LB, ub=_UB, lp_solver=solver,
                          minimize=minimize)
        assert padded[2] == plain[2] == "optimal"
        assert padded[1] == plain[1]
    flags = [True, False]
    assert (solve_lp_batch([_F, _F], A, b, _LB, _UB, flags, lp_solver=solver)
            == solve_lp_batch([_F, _F], _A, _B, _LB, _UB, flags,
                              lp_solver=solver))
    assert check_feasibility(A=A, b=b, lb=_LB, ub=_UB, lp_solver=solver)


def test_only_rows_with_an_infinite_right_hand_side_is_an_lp_on_the_box():
    """When every row has the right-hand side plus infinity, the LP is the
    one over the box alone."""
    A, b = np.array([[1.0, 1.0], [0.0, 0.0]]), np.full(2, np.inf)
    for solver in _ROUTES:
        _, value, status, _ = solve_lp(_F, A, b, lb=_LB, ub=_UB,
                                       lp_solver=solver)
        assert status in ("optimal", "optimal_inaccurate"), (solver, status)
        assert value == pytest.approx(-3.0, abs=1e-6), solver


def test_a_row_that_says_nothing_does_not_hide_an_empty_system():
    """The rows x1 <= -2 and 0 <= +inf on the box [-1, 1]^2 have no point.
    The second row multiplied a zero with an infinity inside the proof of
    emptiness, so the proof failed and the empty set was kept."""
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    b = np.array([-2.0, np.inf])
    lb, ub = -np.ones(2), np.ones(2)
    assert confirm_infeasible(A, b, lb, ub) is True
    assert check_feasibility(A=A, b=b, lb=lb, ub=ub) is False
    star = Star(np.hstack([np.zeros((2, 1)), np.eye(2)]), A,
                b.reshape(-1, 1), lb.reshape(-1, 1), ub.reshape(-1, 1))
    assert star.is_empty_set() is True


# ---------------------------------------------------------------------------
# Sparse matrices
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry", list(_TAKES))
@pytest.mark.parametrize("name", ["A", "Aeq"])
@pytest.mark.parametrize("solver", _ROUTES)
def test_a_sparse_matrix_is_refused(entry, name, solver):
    """A ``scipy.sparse`` row matrix raises ``TypeError`` that says to pass
    a dense array, on every function and route. Most routes crashed on one
    inside numpy; the others solved it without the row scaling and without
    the proof."""
    if name not in _TAKES[entry]:
        pytest.skip(f"{entry} takes no {name}")
    lp = _lp_for(entry)
    lp[name] = sparse.csr_matrix(lp[name])
    with pytest.raises(TypeError, match="(?s)sparse.*dense"):
        _CALLS[entry](lp, solver)


# ---------------------------------------------------------------------------
# What is reported
# ---------------------------------------------------------------------------

def test_lpstatus_lists_the_six_statuses():
    """A status is a plain string, and the type LPStatus lists the six."""
    assert typing.get_args(LPStatus) == (
        "optimal", "optimal_inaccurate", "infeasible", "unbounded", "failed",
        "error")


@pytest.mark.parametrize("solver", _ROUTES)
def test_the_status_is_a_plain_string(solver):
    """On every route solve_lp reports how the solve ended as a plain string
    of LPStatus, and a solve without an optimum has no value."""
    _, _, status, _ = solve_lp(_F, _A, _B, lb=_LB, ub=_UB, lp_solver=solver)
    assert type(status) is str and status == "optimal"

    empty = solve_lp(_F, np.array([[1.0, 0.0]]), np.array([-1.0]), lb=_LB,
                     ub=_UB, lp_solver=solver)
    assert type(empty[2]) is str and empty[2] == "infeasible"
    assert empty[1] is None

    open_ended = solve_lp(_F, _A[:1], _B[:1], lp_solver=solver)
    assert type(open_ended[2]) is str and open_ended[2] == "unbounded"
    assert open_ended[1] is None


def _raising(*args, **kwargs):
    raise RuntimeError("solver crashed")


def _at_a_limit(*args, **kwargs):
    """What scipy's linprog returns for a solve that HiGHS stopped."""
    return types.SimpleNamespace(status=1, message="Iteration limit reached")


def _lost_entry_solve(solver):
    """solve_lp on rows of which one entry is too small to reach HiGHS, and
    which have no point as HiGHS sees them."""
    return solve_lp(_F, np.array([[1.0, 1e-30], [-1.0, 0.0]]),
                    np.array([1.0, -2.0]), lb=np.array([0.0, -1.0]),
                    ub=np.array([4.0, 1.0]), lp_solver=solver)


def _highspy_at_a_limit(monkeypatch):
    if not lpsolver._HAS_HIGHSPY:
        pytest.skip("highspy is not installed")
    limit = lpsolver.highspy.HighsModelStatus.kIterationLimit
    monkeypatch.setattr(lpsolver, "_run_highs", lambda *args: limit)
    return solve_lp(_F, _A, _B, lb=_LB, ub=_UB)


def _cvxpy_at_a_limit(monkeypatch):
    monkeypatch.setattr(cp.Problem, "status",
                        property(lambda self: "user_limit"))
    return solve_lp(_F, _A, _B, lb=_LB, ub=_UB, lp_solver="CLARABEL")


def _scipy_raises(monkeypatch):
    monkeypatch.setattr(lpsolver, "scipy_linprog", _raising)
    return solve_lp(_F, _A, _B, lb=_LB, ub=_UB, lp_solver="highs-ds")


def _cvxpy_raises(monkeypatch):
    monkeypatch.setattr(cp.Problem, "solve", _raising)
    return solve_lp(_F, _A, _B, lb=_LB, ub=_UB, lp_solver="CLARABEL")


def _careful_solve_without_highspy(monkeypatch):
    monkeypatch.setattr(lpsolver, "_HAS_HIGHSPY", False)
    return lpsolver._solve_lp_no_presolve(_F, _A, _B, _LB, _UB)


# Each way a solve ends without an answer: the solve, its status, and words
# of the reason it gives.
_NO_ANSWER = {
    "scipy stops at a limit":
        (lambda monkeypatch: _stopped_solve(), "failed", "limit"),
    "highspy stops at a limit":
        (_highspy_at_a_limit, "failed", "kiterationlimit"),
    "CVXPY stops at a limit": (_cvxpy_at_a_limit, "failed", "user_limit"),
    "an entry is lost on the default route":
        (lambda monkeypatch: _lost_entry_solve(None), "failed", "too small"),
    "an entry is lost on the scipy route":
        (lambda monkeypatch: _lost_entry_solve("highs-ds"), "failed",
         "too small"),
    "the careful solve has no highspy":
        (_careful_solve_without_highspy, "failed", "not installed"),
    "scipy raises": (_scipy_raises, "error", "solver crashed"),
    "CVXPY raises": (_cvxpy_raises, "error", "solver crashed"),
}


@pytest.mark.parametrize("name", list(_NO_ANSWER))
def test_a_solve_without_an_answer_is_failed_or_error(name, monkeypatch):
    """A solve that the solver does not finish, or whose rows did not reach
    the solver whole, is 'failed', and one in which the solver raises is
    'error'. Both are plain strings, come without a point and a value, and
    give the reason in the info under 'detail'."""
    solve, status, reason = _NO_ANSWER[name]
    x, fval, reported, info = solve(monkeypatch)
    assert type(reported) is str and reported == status
    assert x is None and fval is None
    assert reason in info["detail"].lower()


def test_a_bound_carries_a_plain_string_status():
    """lp_bounds reports the status of each bound as a plain string of
    LPStatus."""
    bound, = lp_bounds([_F], _A, _B, _LB, _UB)
    assert type(bound.status) is str and bound.status == "optimal"

    empty, = lp_bounds([_F], np.array([[1.0, 0.0]]), np.array([-1.0]), _LB,
                       _UB)
    assert type(empty.status) is str and empty.status == "infeasible"
    assert empty.value is None


def test_a_bound_without_an_answer_is_failed_or_error(monkeypatch, caplog):
    """On the scipy route of a batch a solve that HiGHS stopped gives a
    'failed' bound and a DEBUG record with scipy's message, and a solve in
    which scipy raised gives an 'error' bound and a warning."""
    monkeypatch.setattr(lpsolver, "_scipy_linprog", _at_a_limit)
    with caplog.at_level(logging.DEBUG, logger="n2v.lp"):
        stopped, = lp_bounds([_F], _A, _B, _LB, _UB, lp_solver="highs-ds")
    assert type(stopped.status) is str
    assert stopped == (None, "failed", False)
    assert "Iteration limit" in caplog.records[-1].getMessage()

    monkeypatch.setattr(lpsolver, "_scipy_linprog", _raising)
    with pytest.warns(RuntimeWarning, match="solver crashed"):
        crashed, = lp_bounds([_F], _A, _B, _LB, _UB, lp_solver="highs-ds")
    assert type(crashed.status) is str
    assert crashed == (None, "error", False)


@pytest.mark.skipif(not lpsolver._HAS_HIGHSPY,
                    reason="the retry is on the highspy route")
@pytest.mark.parametrize("rows, status", [
    ((np.array([[1.0, 0.0]]), np.array([-1.0]), _LB, _UB), "infeasible"),
    ((_A[:1], _B[:1], None, None), "unbounded"),
])
def test_an_lp_that_highs_decides_is_solved_once(rows, status, monkeypatch):
    """'infeasible' and 'unbounded' are answers: only a solve without an
    answer is solved a second time with presolve off."""
    careful_solve = lpsolver._solve_lp_no_presolve
    second_solves = []

    def counted(*args, **kwargs):
        second_solves.append(args)
        return careful_solve(*args, **kwargs)

    monkeypatch.setattr(lpsolver, "_solve_lp_no_presolve", counted)
    A, b, lb, ub = rows
    assert solve_lp(_F, A, b, lb=lb, ub=ub)[2] == status
    assert not second_solves


def test_a_single_solve_is_counted_like_a_batch_solve():
    """The profiler's ``n_lp_solves`` counts one for each ``solve_lp`` call
    and one for each objective of a batch, on every route. Single solves
    were not counted, so the profiler's LP count read low."""
    for solver in _ROUTES:
        with profile(level="operation") as p:
            with region("lps", PHASE):
                solve_lp(_F, _A, _B, lb=_LB, ub=_UB, lp_solver=solver)
                solve_lp(_F, _A, _B, lb=_LB, ub=_UB, lp_solver=solver,
                         minimize=False)
                solve_lp_batch([_F, -_F, _F], _A, _B, _LB, _UB,
                               lp_solver=solver)
        total = sum(r.counters.get("n_lp_solves", 0) for r in p.records())
        assert total == 5, solver


def test_an_undecided_solve_is_logged_on_the_lp_logger(caplog):
    """A solve that ends without an answer leaves one DEBUG record on the
    logger ``n2v.lp`` that says why."""
    with caplog.at_level(logging.DEBUG, logger="n2v.lp"):
        _stopped_solve()
    records = [r for r in caplog.records if r.name == "n2v.lp"]
    assert len(records) == 1 and records[0].levelno == logging.DEBUG
    assert "limit" in records[0].getMessage().lower()


def test_a_solve_in_which_the_solver_raised_is_logged(caplog, monkeypatch):
    """A solve in which the solver raised leaves one DEBUG record on the
    logger n2v.lp with what the solver said."""
    with caplog.at_level(logging.DEBUG, logger="n2v.lp"):
        _scipy_raises(monkeypatch)
    records = [r for r in caplog.records if r.name == "n2v.lp"]
    assert len(records) == 1 and records[0].levelno == logging.DEBUG
    assert "solver crashed" in records[0].getMessage()
