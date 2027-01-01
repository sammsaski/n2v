"""
Unit tests for the process-wide settings in ``n2v.config``.

The settings are the worker count, the size threshold and the two switches of
parallel LP solving, and the default LP solver. These tests fix the values
each setting accepts, what the two decision functions answer at each size,
that the library's readers of the settings follow them, the names of the LP
solvers, and the ways to set a setting: the two functions and the with
block.
"""

import importlib
import multiprocessing
from concurrent.futures import Future, ThreadPoolExecutor

import cvxpy as cp
import numpy as np
import pytest

import n2v
from n2v.config import (CVXPY_SOLVER_PACKAGES, HIGHS_SOLVERS, LP_SOLVERS,
                        check_lp_solver, config_context, get_config,
                        get_n_workers, resolve_lp_solver, set_lp_solver,
                        set_parallel, should_use_parallel)
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops import relu_reach
from n2v.sets import ImageStar, Star, star
from n2v.utils.lpsolver import solve_lp
from n2v.reachability.rule import NodeInputs, RuleOptions


@pytest.fixture(autouse=True)
def _settings_restored():
    """Undo what a test sets, so that every test starts from the values n2v
    starts with."""
    with config_context():
        yield


def _set(name, value):
    """Set the setting `name` for a block and return what is stored."""
    with config_context(**{name: value}):
        return get_config()[name]


# ---------------------------------------------------------------------------
# The settings module
# ---------------------------------------------------------------------------

def test_n2v_config_is_the_settings_module():
    """n2v.config is the module n2v/config.py: no other object is bound to
    the name."""
    assert n2v.config is importlib.import_module("n2v.config")


# ---------------------------------------------------------------------------
# What each setting accepts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["n_workers", "parallel_threshold"])
@pytest.mark.parametrize("value", [0, -1, 0.5])
def test_a_count_below_one_is_refused(name, value):
    """The worker count and the threshold are counts: 0, a negative number
    and a fraction below 1 raise ValueError and leave the setting as it
    was."""
    before = get_config()
    with pytest.raises(ValueError, match=name):
        _set(name, value)
    assert get_config() == before


@pytest.mark.parametrize("name", ["n_workers", "parallel_threshold"])
def test_a_count_of_one_is_accepted(name):
    """1 is the smallest valid worker count and the smallest valid
    threshold."""
    assert _set(name, 1) == 1


@pytest.mark.parametrize("name", ["n_workers", "parallel_threshold"])
@pytest.mark.parametrize("value, error", [
    (2.5, ValueError),
    (4.0, ValueError),
    (float("nan"), ValueError),
    (float("inf"), ValueError),
    (np.float64(3.0), ValueError),
    (True, TypeError),
    ("4", TypeError),
    (None, TypeError),
    ([2], TypeError),
], ids=repr)
def test_a_count_that_is_not_an_integer_is_refused(name, value, error):
    """A count is an integer. A float (a whole one too), NaN and infinity
    raise ``ValueError``; a bool and a value that is no number raise
    ``TypeError``. The message names the setting and the value, and the
    setting stays as it was. A stored NaN made a range query of 20 or more
    dimensions wait forever, and a stored 2.5 crashed the exact ReLU in its
    process pool."""
    before = get_config()
    with pytest.raises(error) as refusal:
        _set(name, value)
    assert name in str(refusal.value) and repr(value) in str(refusal.value)
    assert get_config() == before


@pytest.mark.parametrize("name", ["n_workers", "parallel_threshold"])
def test_a_numpy_integer_is_stored_as_an_int(name):
    """A numpy integer is an integer; it is stored as a Python int."""
    stored = _set(name, np.int64(3))
    assert stored == 3
    assert type(stored) is int


@pytest.mark.parametrize("name", ["parallel_lp", "auto_parallel"])
@pytest.mark.parametrize("value", [1, 0, "false", "auto", None], ids=repr)
def test_a_switch_that_is_not_a_bool_is_refused(name, value):
    """The two switches take ``True`` or ``False`` only. Any other value
    raises ``TypeError`` naming the setting and the value; the string
    ``'false'`` was read as on."""
    before = get_config()
    with pytest.raises(TypeError) as refusal:
        _set(name, value)
    assert name in str(refusal.value) and repr(value) in str(refusal.value)
    assert get_config() == before


def test_the_defaults():
    """The values n2v starts with: sequential LPs below 10 dimensions,
    threads from 10 dimensions on, 4 workers, HiGHS under the name
    'highs'."""
    assert get_config() == {
        "parallel_lp": False,
        "n_workers": 4,
        "auto_parallel": True,
        "parallel_threshold": 10,
        "lp_solver": "highs",
    }


# ---------------------------------------------------------------------------
# The two decision functions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_workers, expected", [
    (8, {9: 2, 10: 4, 19: 4, 20: 8}),
    (1, {1: 1, 9: 1, 10: 1, 19: 1, 20: 1, 500: 1}),
    (3, {9: 2, 10: 3, 19: 3, 20: 3}),
])
def test_get_n_workers_caps_small_problems(n_workers, expected):
    """A problem below 10 dimensions gets at most 2 workers, one below 20 at
    most 4, a larger one the configured count; never more than configured."""
    with config_context(n_workers=n_workers):
        assert {dim: get_n_workers(dim) for dim in expected} == expected


def test_should_use_parallel_with_the_defaults_switches_at_the_threshold():
    """With the defaults the threads start at exactly 10 dimensions."""
    assert should_use_parallel(9) is False
    assert should_use_parallel(10) is True


@pytest.mark.parametrize("dim", [0, 1, 9, 10, 10_000])
def test_should_use_parallel_is_false_with_both_switches_off(dim):
    """With ``parallel_lp`` and ``auto_parallel`` off no size is parallel."""
    with config_context(auto_parallel=False):
        assert should_use_parallel(dim) is False


@pytest.mark.parametrize("dim", [0, 1, 9])
def test_should_use_parallel_is_true_with_parallel_lp_on(dim):
    """``parallel_lp`` answers for every size, below the threshold too."""
    with config_context(parallel_lp=True):
        assert should_use_parallel(dim) is True


# ---------------------------------------------------------------------------
# set_parallel, get_config
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("auto_before", [True, False])
def test_set_parallel_true_leaves_auto_parallel_as_it_was(auto_before):
    """``set_parallel(True)`` switches ``parallel_lp`` on and does not touch
    ``auto_parallel``."""
    with config_context(auto_parallel=auto_before):
        set_parallel(True)
        assert get_config()["parallel_lp"] is True
        assert get_config()["auto_parallel"] is auto_before


def test_set_parallel_false_clears_auto_parallel():
    """``set_parallel(False)`` switches both ``parallel_lp`` and
    ``auto_parallel`` off, so no size is solved in parallel."""
    assert get_config()["auto_parallel"] is True
    set_parallel(False)
    assert get_config()["parallel_lp"] is False
    assert get_config()["auto_parallel"] is False


def test_get_config_returns_exactly_the_five_settings():
    """``get_config()`` is a dict of the five settings with their current
    values, the solver as its name."""
    set_parallel(True, n_workers=6, threshold=25)
    set_lp_solver("highs-ipm")
    assert get_config() == {
        "parallel_lp": True,
        "n_workers": 6,
        "auto_parallel": True,
        "parallel_threshold": 25,
        "lp_solver": "highs-ipm",
    }


def test_get_config_returns_a_copy():
    """The dictionary is the caller's: changing it changes no setting. The
    functions stay the only way to change one, with their checks."""
    get_config()["n_workers"] = 0
    get_config()["lp_solver"] = "simplex"
    assert get_config()["n_workers"] == 4
    assert get_config()["lp_solver"] == "highs"


# ---------------------------------------------------------------------------
# The readers of the settings
# ---------------------------------------------------------------------------

class _RecordingThreadPool(ThreadPoolExecutor):
    """A thread pool that records the worker count of every pool built."""

    built = []

    def __init__(self, max_workers=None, *args, **kwargs):
        type(self).built.append(max_workers)
        super().__init__(max_workers, *args, **kwargs)


@pytest.fixture
def thread_pools(monkeypatch):
    """The worker counts of the thread pools that the range queries of a
    `Star` build during the test. An `ImageStar` is answered by its flat
    star, so its pools are built there as well."""
    _RecordingThreadPool.built = []
    monkeypatch.setattr(star, "ThreadPoolExecutor", _RecordingThreadPool)
    return _RecordingThreadPool.built


def _box_star(dim):
    return Star.from_bounds(-np.ones((dim, 1)), np.ones((dim, 1)))


def _box_image_star(dim):
    """An image star of ``dim`` pixels in one row and one channel."""
    return ImageStar.from_bounds(-np.ones((1, dim, 1)), np.ones((1, dim, 1)),
                                 shape=(1, dim, 1))


@pytest.mark.parametrize("make_set", [_box_star, _box_image_star],
                         ids=["Star", "ImageStar"])
@pytest.mark.parametrize("dim, n_workers, pools", [
    (9, 8, []),         # below the threshold: one batched solve, no pool
    (10, 8, [4]),       # at the threshold: threads, capped at 4 below 20
    (19, 8, [4]),
    (20, 8, [8]),       # from 20 on: the configured count
    (12, 3, [3]),       # never more than configured
])
@pytest.mark.parametrize("query", ["_stored_ranges", "bounds"])
def test_stored_ranges_follows_the_settings(make_set, dim, n_workers, pools,
                                         query, thread_pools):
    """`_stored_ranges()` with `parallel=None`, and `bounds()`, build a
    thread pool exactly when `should_use_parallel(dim)` is true, with
    `get_n_workers(dim)` workers, and the ranges are those of the box
    either way."""
    with config_context(n_workers=n_workers):
        lb, ub = getattr(make_set(dim), query)()
    assert thread_pools == pools
    np.testing.assert_allclose(np.ravel(lb), -1.0, atol=1e-6)
    np.testing.assert_allclose(np.ravel(ub), 1.0, atol=1e-6)


@pytest.mark.parametrize("make_set", [_box_star, _box_image_star],
                         ids=["Star", "ImageStar"])
def test_stored_ranges_with_parallel_lp_on_uses_threads_below_the_threshold(
        make_set, thread_pools):
    """With ``parallel_lp`` on, a set below the threshold is solved on
    threads as well, with the cap of 2 workers for fewer than 10
    dimensions."""
    set_parallel(True, n_workers=8)
    make_set(5)._stored_ranges()
    assert thread_pools == [2]


class _SynchronousPool:
    """Stands in for the process pool of the exact ReLU: records the worker
    count and runs each task at once in this process."""

    built = []

    def __init__(self, max_workers=None, mp_context=None):
        type(self).built.append(max_workers)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args, **kwargs):
        future = Future()
        future.set_result(fn(*args, **kwargs))
        return future


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="starts no process without fork")
@pytest.mark.parametrize("n_workers, n_stars, pool_size", [
    (4, 3, 3),      # fewer stars than workers: one worker per star
    (2, 5, 2),      # more stars than workers: the configured count
])
def test_exact_relu_sizes_its_process_pool_from_the_settings(
        monkeypatch, n_workers, n_stars, pool_size):
    """relu_star_exact with n_workers=None and parallel_lp on gives its
    process pool min(the setting n_workers, number of stars) workers."""
    _SynchronousPool.built = []
    monkeypatch.setattr(relu_reach, "ProcessPoolExecutor", _SynchronousPool)
    set_parallel(True, n_workers=n_workers)
    stars = [Star.from_bounds(np.full((2, 1), 1.0 + k),
                              np.full((2, 1), 2.0 + k))
             for k in range(n_stars)]

    out = relu_reach.relu_star_exact(None, stars, NodeInputs(), RuleOptions())

    assert _SynchronousPool.built == [pool_size]
    assert len(out) == n_stars


# ---------------------------------------------------------------------------
# The names of the LP solvers
# ---------------------------------------------------------------------------

# The solvers that are installed with CVXPY and need no license, and the
# solvers of the list that this environment lacks.
_BUNDLED = [name for name in ("CLARABEL", "OSQP", "SCS")
            if name in cp.installed_solvers()]
_MISSING = sorted(set(CVXPY_SOLVER_PACKAGES) - set(cp.installed_solvers()))

# The triangle x0 + 2 x1 <= 4, 3 x0 + x1 <= 6, x1 - x0 <= 1 in [0, 5]^2; the
# minimum of -x0 - 1.5 x1 is -3.4, at (1.6, 1.2).
_A = np.array([[1.0, 2.0], [3.0, 1.0], [-1.0, 1.0]])
_B = np.array([4.0, 6.0, 1.0])
_F = np.array([-1.0, -1.5])


def test_the_list_is_the_highs_solvers_and_the_cvxpy_solvers():
    """A solver argument takes the three HiGHS names and CVXPY's names of
    the solvers that n2v lists, each once. Every CVXPY name is one that
    CVXPY knows, so a name that passes the check is never unknown to the
    backend it is handed to."""
    assert HIGHS_SOLVERS == ("highs", "highs-ds", "highs-ipm")
    assert LP_SOLVERS == HIGHS_SOLVERS + tuple(CVXPY_SOLVER_PACKAGES)
    assert len(set(LP_SOLVERS)) == len(LP_SOLVERS)
    assert set(CVXPY_SOLVER_PACKAGES) <= set(cp.settings.SOLVERS)


@pytest.mark.parametrize("name", list(HIGHS_SOLVERS) + _BUNDLED)
def test_a_solver_that_can_run_passes_the_check_and_solves(name):
    """Every HiGHS name and every CVXPY solver that is installed with CVXPY
    passes check_lp_solver, stands for itself, and solves an LP to its
    optimum when it is named."""
    check_lp_solver(name)
    assert resolve_lp_solver(name) == name
    _, value, status, _ = solve_lp(_F, _A, _B, lb=np.zeros(2),
                                   ub=np.full(2, 5.0), lp_solver=name)
    assert status == "optimal"
    assert value == pytest.approx(-3.4, abs=1e-3)


@pytest.mark.parametrize("name, error", [
    ("simplex", ValueError), ("", ValueError), ("Highs", ValueError),
    ("gurobi", ValueError), (3, TypeError), (None, TypeError),
    (("highs",), TypeError), (b"highs", TypeError),
], ids=repr)
def test_a_name_that_is_not_in_the_list_is_refused(name, error):
    """A name is one of the strings of the list, spelled as there: another
    string raises ValueError with the list, and a value that is not a
    string raises TypeError. Both functions and the with block refuse it,
    and the setting keeps its value."""
    set_lp_solver("highs-ds")
    for refuse in (check_lp_solver, set_lp_solver, _in_a_block):
        with pytest.raises(error) as refusal:
            refuse(name)
        if error is ValueError:
            assert all(valid in str(refusal.value) for valid in LP_SOLVERS)
    if name is not None:
        with pytest.raises(error):
            resolve_lp_solver(name)
    assert get_config()["lp_solver"] == "highs-ds"


def test_none_stands_for_the_solver_that_is_set():
    """As a solver argument None is the solver of the setting, read when the
    call is made: a later change of the setting is followed."""
    assert resolve_lp_solver(None) == "highs"
    set_lp_solver("highs-ipm")
    assert resolve_lp_solver(None) == "highs-ipm"
    assert resolve_lp_solver("highs-ds") == "highs-ds"


# ---------------------------------------------------------------------------
# The solver setting
# ---------------------------------------------------------------------------

def test_the_default_solver_is_highs():
    """n2v starts with HiGHS under the name 'highs'."""
    assert get_config()["lp_solver"] == "highs"
    assert resolve_lp_solver(None) == "highs"


def _in_a_block(solver):
    with config_context(lp_solver=solver):
        pytest.fail("the block must not run")


@pytest.mark.skipif(not _MISSING,
                    reason="every CVXPY solver of the list is installed here")
@pytest.mark.parametrize("set_it", [set_lp_solver, _in_a_block],
                         ids=["set_lp_solver", "config_context"])
def test_a_solver_that_is_not_installed_is_refused_when_it_is_set(set_it):
    """Setting a solver that this environment cannot run raises
    UnsupportedError with the package to install, and the setting keeps its
    value. Accepted, it failed at a later LP, once as a volume of 0."""
    missing = _MISSING[0]
    set_lp_solver("highs-ds")
    with pytest.raises(UnsupportedError,
                       match=CVXPY_SOLVER_PACKAGES[missing]):
        set_it(missing)
    assert get_config()["lp_solver"] == "highs-ds"


@pytest.mark.parametrize("name", _BUNDLED)
def test_an_installed_cvxpy_solver_is_set(name):
    """A CVXPY solver that is installed is accepted and reported under its
    name."""
    set_lp_solver(name)
    assert get_config()["lp_solver"] == name
    assert resolve_lp_solver(None) == name


# ---------------------------------------------------------------------------
# set_parallel checks before it changes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("enabled", ["false", "off", "AUTO", 1, 0, None, 2.0],
                         ids=repr)
def test_set_parallel_refuses_what_is_not_a_bool_or_auto(enabled):
    """Only True, False and 'auto' choose a mode. A truth test read 'false'
    and 'off' as "on"."""
    before = get_config()
    with pytest.raises(TypeError, match="enabled"):
        set_parallel(enabled)
    assert get_config() == before


@pytest.mark.parametrize("counts, error", [
    ({"n_workers": 0}, ValueError),
    ({"n_workers": 2.5}, ValueError),
    ({"threshold": 0}, ValueError),
    ({"threshold": "many"}, TypeError),
    ({"n_workers": 6, "threshold": -1}, ValueError),
], ids=repr)
@pytest.mark.parametrize("enabled", [True, False, "auto"])
def test_set_parallel_changes_nothing_when_a_count_is_refused(enabled, counts,
                                                             error):
    """A call that raises leaves all five settings as they were: the mode
    and the other count are not applied first."""
    # each mode would change a switch
    with config_context(auto_parallel=enabled is True):
        before = get_config()
        with pytest.raises(error):
            set_parallel(enabled, **counts)
        assert get_config() == before


@pytest.mark.parametrize("enabled", [True, False, "auto"])
def test_set_parallel_applies_both_counts_in_every_mode(enabled):
    """The worker count and the threshold are set whatever the mode. The
    count was dropped with 'auto' and the threshold with a bool."""
    set_parallel(enabled, n_workers=7, threshold=33)
    assert get_config()["n_workers"] == 7
    assert get_config()["parallel_threshold"] == 33


def test_set_parallel_auto_is_the_mode_n2v_starts_with():
    """set_parallel('auto') after any other mode gives the two switches
    their starting values."""
    for mode in (True, False):
        set_parallel(mode)
        set_parallel("auto")
        settings = get_config()
        assert settings["parallel_lp"] is False
        assert settings["auto_parallel"] is True


# ---------------------------------------------------------------------------
# config_context
# ---------------------------------------------------------------------------

def test_config_context_is_a_name_of_the_package():
    """n2v.config_context is the function of the settings module, beside
    the two setters and get_config."""
    assert n2v.config_context is config_context


def test_config_context_changes_settings_for_the_block_only():
    """The keywords apply inside the block and the five settings are back
    when it ends."""
    before = get_config()
    with config_context(lp_solver="highs-ds", n_workers=9, parallel_lp=True):
        assert get_config() == {**before, "lp_solver": "highs-ds",
                                "n_workers": 9, "parallel_lp": True}
    assert get_config() == before


def test_config_context_restores_what_the_block_did_also_after_an_error():
    """Changes made inside the block with the two functions are undone when
    the block ends, here by an exception, which passes through."""
    before = get_config()
    with pytest.raises(RuntimeError, match="inside"):
        with config_context():
            set_parallel(False, n_workers=3, threshold=2)
            set_lp_solver("highs-ipm")
            raise RuntimeError("inside")
    assert get_config() == before


@pytest.mark.parametrize("changes, error, word", [
    ({"parallel_lp": True, "n_workers": 0}, ValueError, "n_workers"),
    ({"n_workers": 9, "lp_solver": "simplex"}, ValueError, "simplex"),
    ({"n_workers": 9, "auto_parallel": "off"}, TypeError, "auto_parallel"),
    ({"workers": 3}, TypeError, "workers"),
], ids=repr)
def test_config_context_changes_nothing_when_a_value_is_refused(changes, error,
                                                               word):
    """A value that is refused, or a keyword that is not a setting, raises
    before the block runs, and the settings that came before it in the call
    are not left changed."""
    before = get_config()
    with pytest.raises(error, match=word):
        with config_context(**changes):
            pytest.fail("the block must not run")
    assert get_config() == before


def test_config_context_takes_what_get_config_returns():
    """config_context(**get_config()) sets a saved state again, and blocks
    nest."""
    defaults = get_config()
    with config_context():
        set_parallel(True, n_workers=6, threshold=25)
        set_lp_solver("highs-ipm")
        saved = get_config()
    assert get_config() == defaults
    with config_context(**saved):
        assert get_config() == saved
        with config_context(n_workers=2):
            assert get_config() == {**saved, "n_workers": 2}
        assert get_config() == saved
    assert get_config() == defaults

