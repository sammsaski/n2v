"""
Cone LPs: the LPs of a star over the predicate variables that they depend on.

A rule that relaxes a neuron adds one predicate variable and a few rows that
bound it by the input of the neuron. Such rows belong to the new variable:
whatever values the earlier variables take, the true output of the neuron
satisfies them. The variable can therefore be left out of an LP, together with
its rows, when neither the objective nor another row mentions it, and the
optimum stays the same.

What is left for an objective is its cone: the variables of the objective and,
in turn, those of the rows that belong to them. Rows that belong to no variable
(the cuts of an exact rule, half-spaces, unsafe regions) are shared. They stay
in every LP, with their cones. In a graph network the cone is the k-hop
neighborhood of a node, and in a convolutional network the receptive field of a
pixel. In a dense network it holds every variable, and the LP stays as it was.

Soundness. A cone LP has some of the rows of the whole LP and no others. Its
feasible set is larger, so each bound of `lp_bounds` that is proven for it holds
for the star, and a proof that it is empty proves that the star is empty. This
does not depend on which variable a row is said to belong to. Only the claim
that no bound becomes wider rests on that.

`ConstraintMatrix` carries the owner of each row with the rows of a star. Every
array operation gives an array without owners, for which the whole LP is solved.
Rules that add rows name the owners with `append_rows`, `stack_blocks`,
`stack_after_start` and `box_rows`, and rules that drop rows keep them with
`select`. `lp_bounds`, `solve_lp_batch`, `solve_lp` and `check_feasibility` take
the arguments of their namesakes in `n2v.utils.lpsolver` and solve cone LPs
where this saves time.
"""

import contextlib
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from n2v.utils import lpsolver
from n2v.utils.ns_certificate import outward_interval_bounds

SHARED = -1
# With few variables, or a cone that covers most of them, one model for all
# objectives is cheaper than one model per cone.
_MIN_VARIABLES = 16
_MAX_CONE_FRACTION = 0.5
_enabled = True


@contextlib.contextmanager
def whole_lps():
    """Solve every LP over all variables within the block. For comparisons in
    tests and benchmarks; the setting is the same for all threads."""
    global _enabled
    before, _enabled = _enabled, False
    try:
        yield
    finally:
        _enabled = before


class ConstraintMatrix(np.ndarray):
    """A constraint matrix ``C`` that knows which predicate each row belongs to.

    Attributes:
        owner: One predicate index per row, ``SHARED`` for rows that belong to
            none, or ``None`` when the owners are unknown.
    """

    def __new__(cls, C, owner):
        C = np.asarray(C, dtype=np.float64)
        owner = np.asarray(owner, dtype=np.int64).reshape(-1)
        if C.ndim != 2 or owner.size != C.shape[0]:
            raise ValueError(f"need one owner per row, got {owner.size} for shape {C.shape}")
        obj = C.view(cls)
        obj.owner = owner
        obj.flags.writeable = False       # see __setitem__
        return obj

    def __array_finalize__(self, obj):
        # Views, slices, copies and results of arithmetic have no known owners.
        self.owner = None
        self._index = None

    def __setitem__(self, key, value):
        # The cones are read from the entries, so an edit drops the owners. An
        # edit through a view would go unnoticed: views are read-only.
        if self.owner is not None:
            self.flags.writeable = True
            self.owner = self._index = None
        super().__setitem__(key, value)


def with_owners_of(C, source) -> np.ndarray:
    """The matrix ``C``, a checked copy of ``source``, with the owners that
    ``source`` carries."""
    owner = getattr(source, 'owner', None)
    return C if owner is None or C.shape != source.shape else ConstraintMatrix(C, owner)


def _owners(C, n_rows: int) -> np.ndarray:
    """The owner of each row, ``SHARED`` for all if the matrix does not know them."""
    owner = getattr(C, 'owner', None)
    return np.full(n_rows, SHARED) if owner is None else owner


def box_rows(C) -> ConstraintMatrix:
    """Tag the rows of an input box: each bounds a single predicate."""
    C = np.asarray(C, dtype=np.float64)
    return ConstraintMatrix(C, np.argmax(C != 0, axis=1) if C.size else np.zeros(C.shape[0]))


def append_rows(new_C, old, local: bool = True) -> ConstraintMatrix:
    """Tag ``new_C``, which extends ``old`` by rows below and columns to the right.

    A new row that mentions exactly one new predicate belongs to it. Other new
    rows are shared. This is right for any relaxation whose input bounds hold for
    every feasible value of the earlier predicates.

    Args:
        new_C: The extended matrix.
        old: The star or constraint matrix it extends; its rows keep their owners.
        local: Set to ``False`` when the relaxation uses bounds from elsewhere
            that can be tighter than the star's own. The new rows then also cut
            the earlier predicates, so they are shared.
    """
    new_C = np.asarray(new_C, dtype=np.float64)
    old_C, n = (old.C, old.num_generators) if hasattr(old, 'num_generators') else (old, np.shape(old)[1])
    # n predicates and m rows are old. The rest of new_C is new.
    m = np.shape(old_C)[0] if np.size(old_C) else 0
    owner = np.full(new_C.shape[0], SHARED)
    owner[:m] = _owners(old_C, m)
    if local and new_C.shape[1] > n:
        fresh = new_C[m:, n:] != 0
        one = np.count_nonzero(fresh, axis=1) == 1
        owner[m:][one] = n + np.argmax(fresh[one], axis=1)
    return ConstraintMatrix(new_C, owner)


def stack_blocks(new_C, blocks: Sequence[Tuple[np.ndarray, int]]) -> ConstraintMatrix:
    """Tag a matrix made of blocks stacked from top to bottom.

    Args:
        new_C: The stacked matrix.
        blocks: ``(C, column offset)`` for each block, in row order.
    """
    owner = []
    for C, offset in blocks:
        o = _owners(C, np.asarray(C).shape[0] if np.asarray(C).size else 0)
        owner.append(np.where(o == SHARED, SHARED, o + offset))
    return ConstraintMatrix(new_C, np.concatenate(owner) if owner else [])


def stack_after_start(new_C, first, second, rows: np.ndarray, start: int) -> ConstraintMatrix:
    """Tag the matrix of two systems with the same first variables.

    Args:
        new_C: The rows of ``first``, then the chosen ones of ``second``. Its
            columns are the variables of ``first``, then those of ``second``
            after the common ones.
        first, second: The matrices of the two systems.
        rows: Which rows of ``second`` are in ``new_C``, as a mask.
        start: The number of common variables.
    """
    owner = _owners(second, len(rows))[rows]
    moved = np.where(owner < start, owner, owner + np.shape(first)[1] - start)      # SHARED stays
    return ConstraintMatrix(new_C, np.concatenate([_owners(first, new_C.shape[0] - owner.size), moved]))


def select(C, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """``C[rows][:, columns]`` with the owners of ``C``. Each row must keep the
    column that it belongs to."""
    part = np.asarray(C)[np.ix_(rows, columns)]
    owner = getattr(C, 'owner', None)
    if owner is None:
        return part
    owner = owner[rows]
    return ConstraintMatrix(part, np.where(owner == SHARED, SHARED, np.searchsorted(columns, owner)))


def _gather(indptr, data, keys):
    """Concatenate the CSR slices ``data[indptr[k]:indptr[k + 1]]`` for all keys."""
    start, count = indptr[keys], indptr[keys + 1] - indptr[keys]
    if not count.sum():
        return data[:0]
    offset = np.repeat(start - np.concatenate([[0], np.cumsum(count)[:-1]]), count)
    return data[offset + np.arange(count.sum())]


class _Cones:
    """Which variables the rows of a :class:`ConstraintMatrix` tie together.

    A row that belongs to a variable and mentions no other is a bound of that
    variable. It enters the box of an LP and not its rows, rounded outward. A
    shared row stays a row even with one coefficient: that coefficient can be
    rounding noise, and dividing by it would magnify the error.
    """

    def __init__(self, C: ConstraintMatrix):
        self.n = C.shape[1]
        self.C = np.asarray(C)
        sparse = csr_matrix(self.C)
        sparse.eliminate_zeros()
        self._indptr, self._columns = sparse.indptr, sparse.indices
        # Rows of one owner with a single entry become part of the predicate box, see `box`.
        entries = np.diff(sparse.indptr)
        single = np.flatnonzero((entries == 1) & (C.owner != SHARED))
        self._bound_row = single
        self._bound_column = sparse.indices[sparse.indptr[single]]
        self._bound_entry = sparse.data[sparse.indptr[single]]

        # The rows of each variable, one after another. A row without entries
        # states 0 <= d and is kept as a shared one.
        owner = np.where(entries == 0, SHARED, C.owner)
        order = np.argsort(owner, kind='stable')
        order = order[(entries[order] > 1) | (owner[order] == SHARED)]
        # SHARED is -1, so the shared rows come first.
        first = np.searchsorted(owner[order], 0)
        self.shared_rows, self._rows = order[:first], order[first:]
        self._row_ptr = np.searchsorted(owner[self._rows], np.arange(self.n + 1))
        self._in_shared = np.zeros(self.n, dtype=bool)
        self.shared_cone = self.cone(_gather(self._indptr, self._columns, self.shared_rows))
        self._in_shared[self.shared_cone] = True

    def cone(self, support: np.ndarray) -> np.ndarray:
        """The variables that an LP depends on whose objective has this support."""
        # Breadth first: from variables to the rows they own, and on to the variables of those rows.
        seen = self._in_shared.copy()
        front = np.unique(support)
        front = front[~seen[front]]
        while front.size:
            seen[front] = True
            rows = _gather(self._row_ptr, self._rows, front)
            front = np.unique(_gather(self._indptr, self._columns, rows))
            front = front[~seen[front]]
        return np.flatnonzero(seen)

    def rows(self, cone: np.ndarray) -> np.ndarray:
        """The rows of the LP over these variables."""
        return np.concatenate([self.shared_rows, _gather(self._row_ptr, self._rows, cone)])

    def box(self, d: np.ndarray, lb, ub) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The predicate box cut by the rows that are bounds, None where a side
        passes the other: the whole LP decides then."""
        lb = np.full(self.n, -np.inf) if lb is None else np.array(lb, dtype=np.float64).reshape(-1)
        ub = np.full(self.n, np.inf) if ub is None else np.array(ub, dtype=np.float64).reshape(-1)
        rhs, up = d[self._bound_row], self._bound_entry > 0
        # A quotient that is exact, as for an entry of 1 or -1, stays exact.
        value = rhs / self._bound_entry
        inexact = np.abs(self._bound_entry) != 1.0
        value = np.where(inexact, np.nextafter(value, np.where(up, np.inf, -np.inf)), value)
        np.minimum.at(ub, self._bound_column[up], value[up])
        np.maximum.at(lb, self._bound_column[~up], value[~up])
        return (lb, ub) if np.all(lb <= ub) else None


def cones_of(C) -> Optional[_Cones]:
    """The cones of ``C``, kept on the array, or None when it has no owners."""
    if getattr(C, 'owner', None) is None:
        return None
    if C._index is None:
        C._index = _Cones(C)
    return C._index


def _usable(C, d, lb, ub):
    """``(cones, d, lb, ub)`` where cone LPs can save time, else None."""
    if not _enabled or C is None or C.size == 0 or C.shape[1] <= _MIN_VARIABLES:
        return None
    cones = cones_of(C)
    if cones is None or cones.shared_cone.size > _MAX_CONE_FRACTION * cones.n:
        return None
    d = np.asarray(d, dtype=np.float64).reshape(-1)
    box = cones.box(d, lb, ub)
    return None if box is None else (cones, d, *box)


class _Job:
    """The objectives `members` over one LP."""

    def __init__(self, members, objectives, A, b, lb, ub, columns=None):
        self.members, self.objectives = members, objectives
        self.A, self.b, self.lb, self.ub, self.columns = A, b, lb, ub, columns

    @property
    def is_box(self) -> bool:
        return self.columns is not None and self.A is None and bool(
            np.isfinite(self.lb).all() and np.isfinite(self.ub).all())


def _jobs(objectives, A, b, lb, ub) -> List[_Job]:
    """The LPs that answer all objectives. Objectives with one cone share a
    model. Those whose cone is most of the variables share the whole LP."""
    objectives = [np.asarray(f, dtype=np.float64).reshape(-1) for f in objectives]
    parts = _usable(A, b, lb, ub)
    if parts is None or any(f.size != parts[0].n for f in objectives):
        return [_Job(range(len(objectives)), objectives, A, b, lb, ub)]
    cones, d, low, high = parts
    groups, whole, jobs = {}, [], []
    for i, f in enumerate(objectives):
        # Objectives with the same support have the same cone.
        groups.setdefault(np.packbits(f != 0).tobytes(), []).append(i)
    for members in groups.values():
        columns = cones.cone(np.flatnonzero(objectives[members[0]]))
        rows = cones.rows(columns)
        if rows.size and columns.size > _MAX_CONE_FRACTION * cones.n:
            whole += members
            continue
        jobs.append(_Job(members, [objectives[i][columns] for i in members],
                         cones.C[np.ix_(rows, columns)] if rows.size else None,
                         d[rows] if rows.size else None, low[columns], high[columns], columns))
    if whole:
        jobs.append(_Job(whole, [objectives[i] for i in whole], A, b, lb, ub))
    return jobs


def _over_a_box(job: _Job, minimize_flags) -> List[float]:
    """The optima over a box, rounded outward: interval arithmetic, no LP."""
    low, high = outward_interval_bounds(np.zeros(len(job.members)), np.array(job.objectives), job.lb, job.ub)
    return [float(low[k] if minimize_flags[i] else high[k]) for k, i in enumerate(job.members)]


# ------------------------------------------- the functions of n2v.utils.lpsolver

def lp_bounds(objectives: Sequence[np.ndarray], A=None, b=None, lb=None, ub=None,
              minimize_flags: Optional[Sequence[bool]] = None, lp_solver: Optional[str] = None,
              constants: Optional[Sequence[float]] = None, margin: bool = True) -> List[lpsolver.LPBound]:
    """`n2v.utils.lpsolver.lp_bounds`, by cone LPs where the rows have owners."""
    flags = [True] * len(objectives) if minimize_flags is None else list(minimize_flags)
    constants = np.zeros(len(objectives)) if constants is None else np.asarray(constants, dtype=np.float64).reshape(-1)
    answers: List = [None] * len(objectives)
    for job in _jobs(objectives, A, b, lb, ub):
        if job.is_box:
            found = [lpsolver._as_bound(f, constants[i], flags[i], (value, 'optimal', True), margin)
                     for i, f, value in zip(job.members, job.objectives, _over_a_box(job, flags))]
        else:
            found = lpsolver.lp_bounds(job.objectives, job.A, job.b, job.lb, job.ub, [flags[i] for i in job.members],
                                       lp_solver, [constants[i] for i in job.members], margin)
        for i, answer in zip(job.members, found):
            answers[i] = answer
    return answers


def solve_lp_batch(objectives: Sequence[np.ndarray], A=None, b=None, lb=None, ub=None,
                   minimize_flags: Optional[Sequence[bool]] = None,
                   lp_solver: Optional[str] = None) -> List[Optional[float]]:
    """`n2v.utils.lpsolver.solve_lp_batch`, by cone LPs where the rows have owners."""
    flags = [True] * len(objectives) if minimize_flags is None else list(minimize_flags)
    answers: List[Optional[float]] = [None] * len(objectives)
    for job in _jobs(objectives, A, b, lb, ub):
        found = _over_a_box(job, flags) if job.is_box else lpsolver.solve_lp_batch(
            job.objectives, job.A, job.b, job.lb, job.ub, [flags[i] for i in job.members], lp_solver)
        for i, answer in zip(job.members, found):
            answers[i] = answer
    return answers


def solve_lp(f: np.ndarray, A=None, b=None, lb=None, ub=None, lp_solver: Optional[str] = None,
             minimize: bool = True) -> Tuple[Optional[float], str]:
    """`(value, status)` of `n2v.utils.lpsolver.solve_lp`, by a cone LP where the
    rows have owners."""
    job, = _jobs([f], A, b, lb, ub)
    if job.is_box:
        return _over_a_box(job, [minimize])[0], 'optimal'
    _, value, status, _ = lpsolver.solve_lp(f=job.objectives[0], A=job.A, b=job.b, lb=job.lb, ub=job.ub,
                                            lp_solver=lp_solver, minimize=minimize)
    return value, status


def check_feasibility(A=None, b=None, lb=None, ub=None, lp_solver: Optional[str] = None) -> bool:
    """`n2v.utils.lpsolver.check_feasibility`. Only the shared rows can make a
    star empty, so only their cone is checked where the rows have owners."""
    parts = _usable(A, b, lb, ub)
    if parts is None:
        return lpsolver.check_feasibility(A=A, b=b, lb=lb, ub=ub, lp_solver=lp_solver)
    cones, d, low, high = parts
    columns = cones.shared_cone
    rows = cones.rows(columns)
    if not rows.size:
        return True
    if not columns.size:
        return bool(np.all(d[rows] >= 0.0))
    return lpsolver.check_feasibility(A=cones.C[np.ix_(rows, columns)], b=d[rows],
                                      lb=low[columns], ub=high[columns], lp_solver=lp_solver)
