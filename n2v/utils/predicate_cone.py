"""
Cone LPs: solve a star-set LP over the predicates it depends on.

Relaxing a neuron adds one predicate variable and a few rows that bound it by the
neuron's input. Such rows *belong* to the new predicate. Whatever feasible values
the earlier predicates take, the true activation value satisfies the new rows, so
the new predicate can always be completed. It follows that a predicate can be
dropped from an LP, together with its rows, when neither the objective nor any
kept row mentions it. The optimum does not change.

For a query this leaves its *cone*: the predicates in the objective and,
transitively, those in the rows that belong to them. Rows that belong to no
predicate (input half-spaces, exact splits, unsafe regions) are *shared* and are
always kept, with their cones. In a graph network the cone is the k-hop
neighbourhood of a node, in a CNN the receptive field of a pixel. In a dense
network it is every predicate, and the LP is the one that was solved before.

:class:`ConstraintMatrix` carries the owner of each row along with ``Star.C``. Any
array operation on it returns an array without owners, for which the full LP is
solved. Set operations that keep the structure use :func:`append_rows` and
:func:`stack_blocks`.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from n2v.utils.lpsolver import check_feasibility, solve_lp_batch

SHARED = -1
# With few predicates, or a cone that covers most of them, one model for all
# queries is cheaper than one model per cone.
_MIN_PREDICATES = 16
_MAX_CONE_FRACTION = 0.5
_FEASIBILITY_TOL = 1e-9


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
        return obj

    def __array_finalize__(self, obj):
        # Views, slices, copies and results of arithmetic have no known owners.
        self.owner = None
        self._index = None

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.owner = self._index = None          # the structure may have changed


def as_constraint_array(C) -> np.ndarray:
    """``C`` as float64, keeping its row owners when it has them."""
    if isinstance(C, ConstraintMatrix) and C.owner is not None:
        return C
    return np.asarray(C, dtype=np.float64)


def _owners(C, n_rows: int) -> np.ndarray:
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
    old_C, n = (old.C, old.nVar) if hasattr(old, 'nVar') else (old, np.shape(old)[1])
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


def _gather(indptr, data, keys):
    """Concatenate the CSR slices ``data[indptr[k]:indptr[k + 1]]`` for all keys."""
    start, count = indptr[keys], indptr[keys + 1] - indptr[keys]
    if not count.sum():
        return data[:0]
    offset = np.repeat(start - np.concatenate([[0], np.cumsum(count)[:-1]]), count)
    return data[offset + np.arange(count.sum())]


class ConeIndex:
    """Dependency structure of a :class:`ConstraintMatrix`.

    Rows that belong to a predicate and mention no other are bounds on it and never
    enter an LP as rows; :meth:`bounds` folds them in. A shared row stays a row even
    with one coefficient. The coefficient can be tiny, or rounding noise, and dividing
    by it would cut the star where the solver, with its tolerance, does not.
    """

    def __init__(self, C: ConstraintMatrix):
        self.n = C.shape[1]
        self.C = csr_matrix(np.asarray(C))
        self.C.eliminate_zeros()
        nnz = np.diff(self.C.indptr)
        self._empty = np.flatnonzero(nnz == 0)
        simple = np.flatnonzero((nnz == 1) & (C.owner != SHARED))
        self._bound_col = self.C.indices[self.C.indptr[simple]]
        self._bound_coef = self.C.data[self.C.indptr[simple]]
        self._bound_row = simple

        coupling = (nnz > 1) | ((nnz == 1) & (C.owner == SHARED))
        order = np.argsort(C.owner, kind='stable')
        order = order[coupling[order]]
        owner = C.owner[order]
        first = np.searchsorted(owner, 0)
        self._shared_rows = order[:first]
        self._rows = order[first:]
        self._row_ptr = np.searchsorted(owner[first:], np.arange(self.n + 1))
        self._in_shared = np.zeros(self.n, dtype=bool)
        seed = _gather(self.C.indptr, self.C.indices, np.flatnonzero(C.owner == SHARED))
        self.shared_cone = self.cone(seed)
        self._in_shared[self.shared_cone] = True

    def cone(self, support: np.ndarray) -> np.ndarray:
        """Predicates that an LP whose objective has this support depends on."""
        seen = self._in_shared.copy()
        front = np.unique(support)
        front = front[~seen[front]]
        while front.size:
            seen[front] = True
            rows = _gather(self._row_ptr, self._rows, front)
            front = np.unique(_gather(self.C.indptr, self.C.indices, rows))
            front = front[~seen[front]]
        return np.flatnonzero(seen)

    def restrict(self, cols: np.ndarray):
        """``(A, rows)``: the rows of an LP over the cone ``cols``."""
        rows = np.concatenate([self._shared_rows, _gather(self._row_ptr, self._rows, cols)])
        return self.C[rows][:, cols], rows

    def bounds(self, d, pred_lb, pred_ub) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Predicate bounds including the rows that are bounds, None if they clash.

        A clash can come from rounding, so it is left to the full LP to decide."""
        lb = np.full(self.n, -np.inf) if pred_lb is None else np.array(pred_lb, float).reshape(-1)
        ub = np.full(self.n, np.inf) if pred_ub is None else np.array(pred_ub, float).reshape(-1)
        if np.any(d[self._empty] < -_FEASIBILITY_TOL):
            return None
        value, up = d[self._bound_row] / self._bound_coef, self._bound_coef > 0
        np.minimum.at(ub, self._bound_col[up], value[up])
        np.maximum.at(lb, self._bound_col[~up], value[~up])
        if np.any(lb > ub + _FEASIBILITY_TOL):
            return None
        return np.minimum(lb, ub), ub


def cone_index(C) -> Optional[ConeIndex]:
    """Index of ``C``, cached on the array, or None when its owners are unknown."""
    if getattr(C, 'owner', None) is None:
        return None
    if C._index is None:
        C._index = ConeIndex(C)
    return C._index


def _usable_index(C) -> Optional[ConeIndex]:
    from n2v.config import config
    if not config.cone_lp or C is None or C.size == 0 or C.shape[1] <= _MIN_PREDICATES:
        return None
    index = cone_index(C)
    return index if index and index.shared_cone.size <= _MAX_CONE_FRACTION * index.n else None


def _solve_jobs(jobs, lp_solver, n_workers: int):
    """Solve ``(members, objectives, flags, A, b, lb, ub)`` jobs, yielding their values."""
    def run(job):
        members, F, flags, A, b, lb, ub = job
        return members, solve_lp_batch(F, A=A, b=b, lb=lb, ub=ub, minimize_flags=flags,
                                       lp_solver=lp_solver)

    def run_safely(job):
        try:
            return run(job)
        except Exception:                 # a failed LP must not stop the other workers
            return job[0], [None] * len(job[0])

    if n_workers <= 1 or len(jobs) <= 1:
        yield from map(run, jobs)
        return
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        yield from pool.map(run_safely, jobs)


def solve_star_lps(C, d, pred_lb, pred_ub, objectives: Sequence[np.ndarray],
                   minimize_flags: Sequence[bool], lp_solver,
                   n_workers: int = 1) -> List[Optional[float]]:
    """Optimise each objective over ``{a : C a <= d, pred_lb <= a <= pred_ub}``.

    Returns the optimal values, ``None`` where the LP is infeasible or fails. The
    values are those of the full LP. Queries with the same support share a model,
    and a cone without rows needs no LP at all.
    """
    results: List[Optional[float]] = [None] * len(objectives)
    jobs, whole = [], list(range(len(objectives)))
    index = _usable_index(C)
    if index is not None:
        d_flat = np.asarray(d, dtype=np.float64).reshape(-1)
        bounds = index.bounds(d_flat, pred_lb, pred_ub)
    if index is not None and bounds is not None:
        lb, ub = bounds
        whole, groups = [], {}
        objectives = [np.asarray(f, dtype=np.float64).reshape(-1) for f in objectives]
        for i, f in enumerate(objectives):
            groups.setdefault(np.packbits(f != 0).tobytes(), []).append(i)
        for members in groups.values():
            cols = index.cone(np.flatnonzero(objectives[members[0]]))
            A, rows = index.restrict(cols)
            F = np.array([objectives[i][cols] for i in members])
            low = np.array([minimize_flags[i] for i in members])
            if rows.size == 0 and np.isfinite(lb[cols]).all() and np.isfinite(ub[cols]).all():
                sign = np.where(low, 1.0, -1.0)
                G = F * sign[:, None]
                values = sign * (np.maximum(G, 0) @ lb[cols] + np.minimum(G, 0) @ ub[cols])
                for i, v in zip(members, values):
                    results[i] = float(v)
            elif cols.size > _MAX_CONE_FRACTION * index.n:
                whole.extend(members)
            else:
                jobs.append((members, list(F), low.tolist(), A if rows.size else None,
                             d_flat[rows] if rows.size else None, lb[cols], ub[cols]))
    if whole:
        rows = C is not None and C.size > 0
        for part in np.array_split(sorted(whole), min(max(n_workers, 1), len(whole))):
            jobs.append((part, [objectives[i] for i in part], [minimize_flags[i] for i in part],
                         C if rows else None, d if rows else None, pred_lb, pred_ub))
    for members, values in _solve_jobs(jobs, lp_solver, n_workers):
        for i, v in zip(members, values):
            results[i] = v
    return results


def star_is_feasible(C, d, pred_lb, pred_ub, lp_solver) -> bool:
    """Whether ``{a : C a <= d, pred_lb <= a <= pred_ub}`` has a point.

    Only shared rows can make a star empty, so only their cone is checked.
    """
    index, bounds = _usable_index(C), None
    if index is not None:
        d_flat = np.asarray(d, dtype=np.float64).reshape(-1)
        bounds = index.bounds(d_flat, pred_lb, pred_ub)
    if bounds is None:
        rows = C is not None and C.size > 0
        return check_feasibility(A=C if rows else None, b=d if rows else None,
                                 lb=pred_lb, ub=pred_ub, lp_solver=lp_solver)
    cols = index.shared_cone
    A, rows = index.restrict(cols)
    if not rows.size:
        return True
    return check_feasibility(A=A, b=d_flat[rows], lb=bounds[0][cols], ub=bounds[1][cols],
                             lp_solver=lp_solver)
