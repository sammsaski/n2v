"""
The settings of n2v, and the names of the LP solvers.

Settings
    Five settings apply to the whole process:

    - lp_solver: the solver of every LP that names none. 'highs' unless
      changed.
    - parallel_lp: solve the LPs of a range query on several threads,
      whatever the size of the query.
    - auto_parallel and parallel_threshold: do so only for a query over at
      least parallel_threshold dimensions.
    - n_workers: the size of a thread or process pool.

    set_lp_solver and set_parallel change them, get_config reads them, and
    config_context changes them for the length of a with block. A value is
    checked when it is set, so one that cannot be used is refused there and
    not at the first LP.

LP solvers
    A solver is named by a string, one of LP_SOLVERS, spelled as listed
    there. An argument that takes a solver also takes None, which stands for
    the solver that is set here.

    The HiGHS solvers run on scipy and highspy. Every other solver runs
    through CVXPY and needs its own package; check_lp_solver refuses one
    that this environment does not have.

    An LP whose optimum is used as a bound runs on HiGHS whatever solver is
    named (see lp_bounds in n2v.utils.lpsolver).

Threads and processes
    The settings are one object in this process. A thread reads them when it
    runs. A worker process does not see what the process that started it has
    set: with the spawn start method it imports n2v anew and reads the
    starting values. Code that starts a pool therefore reads the solver and
    the worker count once, before it starts the pool, and hands them to the
    workers as plain values.
"""

import contextlib
import functools
import numbers
from typing import FrozenSet, Iterator, Optional, Union

import cvxpy as cp

from n2v.errors import UnsupportedError


# ---------------------------------------------------------------------------
# The LP solvers
# ---------------------------------------------------------------------------

# HiGHS: 'highs' lets it choose its method, 'highs-ds' is its dual simplex
# and 'highs-ipm' its interior point method. The three names are also the
# method names of scipy.optimize.linprog.
HIGHS_SOLVERS = ('highs', 'highs-ds', 'highs-ipm')

# The solvers that CVXPY runs, under CVXPY's names, each with the Python
# package that provides it (as CVXPY's installation guide names the package).
CVXPY_SOLVER_PACKAGES = {
    'CLARABEL': 'clarabel',
    'SCS': 'scs',
    'ECOS': 'ecos',
    'OSQP': 'osqp',
    'GUROBI': 'gurobipy',
    'MOSEK': 'mosek',
    'CBC': 'cylp',
    'GLPK': 'cvxopt',
    'GLPK_MI': 'cvxopt',
    'CPLEX': 'cplex',
    'COPT': 'coptpy',
    'XPRESS': 'xpress',
    'PIQP': 'piqp',
    'PROXQP': 'proxsuite',
    'SCIP': 'pyscipopt',
    'NAG': 'naginterfaces',
    'CUOPT': 'cuopt',
    'DAQP': 'daqp',
    'SDPA': 'sdpa-python',
}

# Every name that a solver argument takes.
LP_SOLVERS = HIGHS_SOLVERS + tuple(CVXPY_SOLVER_PACKAGES)


@functools.lru_cache(maxsize=None)
def _cvxpy_installed() -> FrozenSet[str]:
    """The solver names CVXPY finds in this environment.

    Read once per process: CVXPY takes about a millisecond to list them, and
    the list is needed for every LP that names a CVXPY solver.
    """
    return frozenset(cp.installed_solvers())


def check_lp_solver(name: str) -> None:
    """Raise unless `name` is an LP solver that this environment can run.

    Raises:
        TypeError: `name` is not a string.
        ValueError: `name` is not one of LP_SOLVERS; the message lists them.
        UnsupportedError: the solver's package is not installed; the message
            names the package and the solvers that are installed.
    """
    if not isinstance(name, str):
        raise TypeError(f"An LP solver is named by a string, got {name!r}")
    if name not in LP_SOLVERS:
        raise ValueError(
            f"Unknown LP solver: {name!r}. Valid names: "
            f"{', '.join(LP_SOLVERS)}")
    if name in HIGHS_SOLVERS or name in _cvxpy_installed():
        return
    installed = [solver for solver in LP_SOLVERS
                 if solver in HIGHS_SOLVERS or solver in _cvxpy_installed()]
    raise UnsupportedError(
        f"LP solver {name!r} is not installed: it runs through CVXPY, which "
        f"does not find it. Install the Python package "
        f"{CVXPY_SOLVER_PACKAGES[name]!r}, or use one of the installed "
        f"solvers: {', '.join(installed)}.")


# ---------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------

def _as_count(name: str, value) -> int:
    """`value` as an int when it is an integer of at least 1.

    The worker count sizes thread and process pools and the threshold is
    compared with a number of dimensions, so both must be whole numbers. A
    float is refused even when it is whole, and so are NaN and infinity: a
    pool sized NaN never returns and one sized 2.5 crashes on start.

    Raises:
        TypeError: `value` is a bool or is not a number.
        ValueError: `value` is a number but not an integer of at least 1.
    """
    message = f"{name} must be an integer of at least 1, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(message)
    if not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(message)
    return int(value)


def _as_switch(name: str, value) -> bool:
    """`value` when it is True or False.

    Nothing else is read as a switch: bool('false') is True, so a truth test
    would turn a misspelled argument into "on".

    Raises:
        TypeError: `value` is not a bool.
    """
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be True or False, got {value!r}")
    return value


class Config:
    """The five settings (see the module docstring). One instance, `config`,
    holds them for the process."""

    def __init__(self) -> None:
        self.reset()

    @property
    def parallel_lp(self) -> bool:
        """Solve the LPs of a range query on several threads, whatever the
        size of the query."""
        return self._parallel_lp

    @parallel_lp.setter
    def parallel_lp(self, value: bool) -> None:
        self._parallel_lp = _as_switch("parallel_lp", value)

    @property
    def n_workers(self) -> int:
        """The size of a thread or process pool: an integer of at least 1."""
        return self._n_workers

    @n_workers.setter
    def n_workers(self, value: int) -> None:
        self._n_workers = _as_count("n_workers", value)

    @property
    def auto_parallel(self) -> bool:
        """Use threads for a range query over at least parallel_threshold
        dimensions."""
        return self._auto_parallel

    @auto_parallel.setter
    def auto_parallel(self, value: bool) -> None:
        self._auto_parallel = _as_switch("auto_parallel", value)

    @property
    def parallel_threshold(self) -> int:
        """The number of dimensions from which auto_parallel uses threads:
        an integer of at least 1."""
        return self._parallel_threshold

    @parallel_threshold.setter
    def parallel_threshold(self, value: int) -> None:
        self._parallel_threshold = _as_count("parallel_threshold", value)

    @property
    def lp_solver(self) -> str:
        """The solver of an LP that names none: one of LP_SOLVERS, installed
        in this environment."""
        return self._lp_solver

    @lp_solver.setter
    def lp_solver(self, value: str) -> None:
        check_lp_solver(value)
        self._lp_solver = value

    def should_use_parallel(self, dim: int) -> bool:
        """Whether a range query over `dim` dimensions uses threads."""
        if self.parallel_lp:
            return True
        return self.auto_parallel and dim >= self.parallel_threshold

    def get_n_workers(self, dim: int) -> int:
        """The number of workers for a range query over `dim` dimensions:
        n_workers, capped at 2 below 10 dimensions and at 4 below 20. A
        small query finishes before a larger pool has started."""
        if dim < 10:
            return min(2, self.n_workers)
        if dim < 20:
            return min(4, self.n_workers)
        return self.n_workers

    def reset(self) -> None:
        """Set the five settings to the values that n2v starts with."""
        self._parallel_lp = False
        self._n_workers = 4
        self._auto_parallel = True
        self._parallel_threshold = 10
        self._lp_solver = 'highs'

    def __repr__(self) -> str:
        return (f"Config(parallel_lp={self.parallel_lp}, "
                f"n_workers={self.n_workers}, "
                f"auto_parallel={self.auto_parallel}, "
                f"parallel_threshold={self.parallel_threshold}, "
                f"lp_solver={self.lp_solver!r})")


# The settings of this process.
config = Config()


def resolve_lp_solver(lp_solver: Optional[str]) -> str:
    """The solver that a solver argument stands for: the solver that is set
    for None, else the name itself, checked as by check_lp_solver."""
    if lp_solver is None:
        return config.lp_solver
    check_lp_solver(lp_solver)
    return lp_solver


def set_parallel(enabled: Union[bool, str] = True,
                 n_workers: Optional[int] = None,
                 threshold: Optional[int] = None) -> None:
    """Choose when the LPs of a range query are solved on several threads.

    Every argument is checked before any setting changes, so a call that
    raises leaves the settings as they were.

    Args:
        enabled: True: always. False: never. 'auto': for a query over at
            least `threshold` dimensions, which is how n2v starts.
        n_workers: The size of a thread or process pool; None keeps the
            current one (4 at the start).
        threshold: The number of dimensions from which 'auto' uses threads;
            None keeps the current one (10 at the start).

    Raises:
        TypeError: `enabled` is not a bool or 'auto', or a count is not a
            number.
        ValueError: a count is not an integer of at least 1.

    Example:
        >>> import n2v
        >>> n2v.set_parallel(True, n_workers=8)
        >>> n2v.set_parallel('auto', threshold=20)
    """
    auto = isinstance(enabled, str) and enabled == 'auto'
    if not (auto or isinstance(enabled, bool)):
        raise TypeError(
            f"enabled must be True, False or 'auto', got {enabled!r}")
    if n_workers is not None:
        n_workers = _as_count("n_workers", n_workers)
    if threshold is not None:
        threshold = _as_count("threshold", threshold)

    if auto:
        config.parallel_lp = False
        config.auto_parallel = True
    else:
        config.parallel_lp = enabled
        if not enabled:
            config.auto_parallel = False
    if n_workers is not None:
        config.n_workers = n_workers
    if threshold is not None:
        config.parallel_threshold = threshold


def set_lp_solver(solver: str) -> None:
    """Set the solver of every LP that names none.

    Args:
        solver: One of LP_SOLVERS: 'highs', 'highs-ds', 'highs-ipm', or
            CVXPY's name of a solver ('CLARABEL', 'GUROBI', ...).

    Raises:
        TypeError, ValueError: `solver` names no solver.
        UnsupportedError: the solver is not installed; the message names the
            package to install.

    Example:
        >>> import n2v
        >>> n2v.set_lp_solver('highs-ds')
    """
    config.lp_solver = solver


def get_config() -> dict:
    """The five settings as a dictionary. config_context(**get_config())
    sets them again."""
    return {
        'parallel_lp': config.parallel_lp,
        'n_workers': config.n_workers,
        'auto_parallel': config.auto_parallel,
        'parallel_threshold': config.parallel_threshold,
        'lp_solver': config.lp_solver,
    }


@contextlib.contextmanager
def config_context(**changes) -> Iterator[None]:
    """Change settings for the length of a with block.

    The keywords are the keys of get_config. When the block ends, also by
    an exception, all five settings are what they were when it began,
    whatever the block did to them. A value that is refused raises before
    the block runs and leaves the settings as they were. Without a keyword
    the block only saves and restores.

    The settings belong to the process: another thread that runs during the
    block sees the changed values.

    Example:
        >>> import n2v
        >>> with n2v.config_context(lp_solver='highs-ds', n_workers=8):
        ...     pass

    Raises:
        TypeError: a keyword is not a setting.
        TypeError, ValueError, UnsupportedError: a value is refused, as by
            set_parallel and set_lp_solver.
    """
    saved = get_config()
    unknown = sorted(set(changes) - set(saved))
    if unknown:
        raise TypeError(
            f"config_context() got {', '.join(map(repr, unknown))}; the "
            f"settings are {', '.join(map(repr, saved))}")
    try:
        for name, value in changes.items():
            setattr(config, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(config, name, value)


__all__ = ['HIGHS_SOLVERS', 'CVXPY_SOLVER_PACKAGES', 'LP_SOLVERS',
           'check_lp_solver', 'resolve_lp_solver', 'Config', 'config',
           'set_parallel', 'set_lp_solver', 'get_config', 'config_context']
