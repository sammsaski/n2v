"""Volume of a set and of a union of sets.

A volume is measured in the space of the set: a set of dimension n in n
dimensions. A set that is flat there (a point, a segment in the plane, a
star whose basis has a rank below n) has volume 0, by every method.

    box_volume      the closed form of a box (Box.volume)
    star_volume     one star (Star.volume; every other set type is measured
                    as a star, through its to_star)
    union_volume    a union of sets. It is never the sum of its members:
                    the sets that reach returns overlap.
    union_bbox      the box around a union

Two methods measure a star. Both work in the space of the star, for any
number of predicate variables.

    'exact'  The corners of the predicate polytope are listed and mapped to
             the space of the star, and the volume is that of their convex
             hull. Exact in real arithmetic. The number of corners can
             double with each predicate variable.
    'mc'     Points are drawn uniformly from a box around the set and tested
             for membership. The estimate comes with an interval that holds
             the volume with the confidence asked for.

No verdict of n2v rests on a volume.
"""

import logging
import math
import multiprocessing
import numbers
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from functools import reduce
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from n2v.config import resolve_lp_solver
from n2v.sets.base import is_probabilistic
from n2v.utils.lpsolver import LPFailure, solve_lp
from n2v.utils.ns_certificate import _add_dir, _mul_dir

logger = logging.getLogger(__name__)

# With no method named, the corners are listed for a star with at most this
# many predicate variables that move its points, and the volume is sampled
# for a larger one. A cube in 10 variables has 1024 corners, listed and
# measured in well under a second; in 14 variables the list takes seconds and
# the hull of the mapped corners can fail.
_MAX_LISTED_VARIABLES = 10

# The room that every row must leave a point for it to count as inside the
# predicate polytope, in the coordinates where the box of the predicate
# variables is the unit cube and every row has length 1. A polytope with no
# such point is treated as one without interior.
_ROOM = 1e-9

# The LPs that place the corners run on HiGHS whatever solver the caller
# names: the room of a row is read to 1e-9, an accuracy that the first-order
# solvers do not reach.
_CORNER_LP_SOLVER = 'highs'

# The exact method computes in floating point. Its lower and upper bound are
# the value moved by this share of the volume of the box around the mapped
# corners. Measured against exact arithmetic on random stars in 1 to 4
# dimensions, the error stays below 1e-15 of that volume.
_ROUNDING = 1e-12


@dataclass
class VolumeEstimate:
    """A volume and what is known about it.

    Attributes:
        mean: The volume: the computed value of the exact method, the
            estimate of the sampling method.
        se: The standard error of a sampled estimate; None for a value that
            is not sampled.
        ci_low, ci_high: The interval that holds the volume with the
            confidence asked for (Hoeffding's bound). Both are the value
            itself when it is not sampled.
        method: 'exact' or 'mc', the method that gave the value. A volume of
            0 that is known before any sample is 'exact'.
        n_samples: The number of points drawn; None without a sample.
        lower, upper: Bounds that do not rest on the sample. For the exact
            method: the value moved down and up by a margin for the rounding
            of the computation. For a sampled star: 0 and the volume of the
            box around it. For a union: see union_volume.
        meta: More about the run: 'notes' says why a volume is 0;
            'confidence' and 'bbox' (the sampled box) belong to a sample;
            'largest_member' to a union.
    """

    mean: float
    se: Optional[float]
    ci_low: float
    ci_high: float
    method: str
    n_samples: Optional[int]
    lower: float = 0.0
    upper: float = math.inf
    meta: dict = field(default_factory=dict)


def _no_volume(reason: str) -> VolumeEstimate:
    """Volume 0, known without a sample."""
    return VolumeEstimate(mean=0.0, se=None, ci_low=0.0, ci_high=0.0, method='exact',
                          n_samples=None, lower=0.0, upper=0.0, meta={'notes': reason})


def _product(factors: np.ndarray, direction: float) -> float:
    """The product of factors that are not negative, rounded toward
    direction * inf and never below 0."""
    return max(0.0, float(reduce(lambda a, b: _mul_dir(a, b, direction), factors, 1.0)))


def box_volume(lb, ub) -> VolumeEstimate:
    """The volume of the box [lb, ub]: the product of its widths.

    A box with an entry of width 0 is flat and has volume 0, also where
    another entry is unbounded. Any other box with an unbounded entry has an
    infinite volume.

    Args:
        lb, ub: The two ends of the box, lb <= ub in every entry.

    Returns:
        The volume with method 'exact'. lower and upper are the product
        rounded down and up, so they hold the product of the stored numbers.
    """
    lb = np.asarray(lb, dtype=np.float64).reshape(-1)
    ub = np.asarray(ub, dtype=np.float64).reshape(-1)
    if lb.size == 0 or np.any(lb == ub):
        return _no_volume("a box with an entry of width 0 is flat")
    value = float(np.prod(ub - lb))
    return VolumeEstimate(mean=value, se=None, ci_low=value, ci_high=value, method='exact',
                          n_samples=None, lower=_product(_add_dir(ub, -lb, -1.0), -1.0),
                          upper=_product(_add_dir(ub, -lb, 1.0), 1.0))


def star_volume(star, method: Optional[str] = None, n_samples: int = 100_000, seed: int = 0,
                confidence: float = 0.99, *, lp_solver: Optional[str] = None) -> VolumeEstimate:
    """The volume of a star in its own space.

    The star is the stored one: its rounding radius is not counted, since it
    lies far below the accuracy of the number.

    Args:
        star: The star.
        method: 'exact' lists the corners of the predicate polytope and
            measures the convex hull of their images. 'mc' draws points from
            the box around the star and counts the members. None is 'exact'
            for a star with at most 10 predicate variables that move its
            points, and 'mc' for a larger one.
        n_samples: The number of points that 'mc' draws.
        seed: The seed of the draws.
        confidence: The confidence of the interval of 'mc', strictly between
            0 and 1.
        lp_solver: The LP solver of the membership tests, of the bounds and
            of the finite predicate box (None is the one set with
            n2v.set_lp_solver). The LPs that place the corners run on HiGHS.

    Returns:
        The volume. A star that is proven empty, or that its basis and its
        predicate box show to be flat in its space, has volume 0 with method
        'exact' whatever method was asked for, and meta['notes'] says which.
        A star that only its rows make flat is found flat by 'exact'; 'mc'
        does not look at the rows before it draws, and gives an estimate of
        0 with its interval.

    Raises:
        ValueError: an unknown method; n_samples below 1; a confidence that
            is not strictly between 0 and 1; a star that is not bounded.
        TypeError: n_samples is not an integer.
        RuntimeError: 'exact' could not list the corners or measure their
            hull (the message names 'mc'), or an LP gave no answer
            (LPFailure).
    """
    if method not in (None, 'exact', 'mc'):
        raise ValueError(f"method must be 'exact', 'mc' or None, got {method!r}")
    n_samples = _count("n_samples", n_samples)
    _check_confidence(confidence)
    solver = resolve_lp_solver(lp_solver)
    flat = _flat_star(star)
    if flat is not None:
        return flat
    if method is None:
        listed = _moving_basis(star).shape[1] <= _MAX_LISTED_VARIABLES
        method = 'exact' if listed else 'mc'
    if method == 'exact':
        return _exact_volume(star, solver)
    if star.is_empty(lp_solver=solver):
        return _no_volume("the star is empty")
    lb, ub = star.bounds(lp_solver=solver)
    if np.any(ub < lb):
        return _no_volume("the star is empty")
    _refuse_unbounded(lb, ub, "the star")
    estimate = _sampled_volume([star], [(lb, ub)], lb, ub, n_samples, n_samples, seed,
                               confidence, solver, n_workers=1)
    return replace(estimate, upper=min(estimate.upper, _product(_add_dir(ub, -lb, 1.0), 1.0)))


def _count(name: str, value) -> int:
    """`value` as an int when it is an integer of at least 1, by the rule of
    the counts of the settings (n2v.config): a float is refused even when it
    is whole."""
    message = f"{name} must be an integer of at least 1, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(message)
    if not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(message)
    return int(value)


def _check_confidence(confidence: float) -> None:
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must lie strictly between 0 and 1, got {confidence!r}")


def _refuse_unbounded(lb: np.ndarray, ub: np.ndarray, what: str) -> None:
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        raise ValueError(f"{what} is not bounded in every entry, so no box around it can be "
                         f"sampled: bounds {lb.tolist()} to {ub.tolist()}")


# --------------------------------------------------------------------------- #
# Flat stars                                                                    #
# --------------------------------------------------------------------------- #
def _moving_basis(star) -> np.ndarray:
    """The basis vectors of the predicate variables that move a point of the
    star: the vector is not zero and the box of the variable has two
    different ends."""
    basis = star.V[:, 1:]
    count = basis.shape[1]
    lb = np.full(count, -np.inf) if star.predicate_lb is None else star.predicate_lb.reshape(-1)
    ub = np.full(count, np.inf) if star.predicate_ub is None else star.predicate_ub.reshape(-1)
    return basis[:, np.any(basis != 0, axis=0) & (lb < ub)]


def _rank(matrix: np.ndarray) -> int:
    """The rank of a matrix.

    Each row and then each column is scaled to largest entry 1 first, so the
    units of the entries of the star and of its predicate variables do not
    decide the answer.
    """
    rows = np.abs(matrix).max(axis=1, initial=0.0)
    matrix = matrix[rows > 0] / rows[rows > 0, None]
    columns = np.abs(matrix).max(axis=0, initial=0.0)
    matrix = matrix[:, columns > 0] / columns[columns > 0]
    return int(np.linalg.matrix_rank(matrix)) if matrix.size else 0


def _flat_star(star) -> Optional[VolumeEstimate]:
    """Volume 0 for a star that its basis shows to be flat; None for any
    other star."""
    if star.dim == 0:
        return _no_volume("a star of dimension 0")
    if _rank(_moving_basis(star)) < star.dim:
        return _no_volume("rank-deficient basis: the star is flat in its space")
    return None


# --------------------------------------------------------------------------- #
# The exact method                                                              #
# --------------------------------------------------------------------------- #
def _exact_volume(star, solver: str) -> VolumeEstimate:
    """The volume of the convex hull of the mapped corners of a star that
    its basis does not show to be flat."""
    star, empty = star.with_finite_predicate_box(lp_solver=solver)
    polytope = None if empty else _unit_polytope(star)
    if polytope is None:
        return _no_volume("the star is empty")
    basis, A, b = polytope
    interior = _interior_point(A, b)
    if interior is not None:
        # In z = t - interior the polytope is A z <= b - A interior.
        b = b - A @ interior
    elif basis.shape[1] <= star.dim:
        return _no_volume("the predicate polytope has no interior: the star is empty or flat")
    else:
        subspace = _own_subspace(A, b)
        if subspace is None:
            return _no_volume("the star is empty")
        directions, A, b = subspace
        basis = basis @ directions
        if _rank(basis) < star.dim:
            return _no_volume("the rows hold the star in a flat part of its space")
    corners = _corners(A, b)
    # The center is left out: a shift changes no volume, and the corners
    # keep their accuracy for a star that lies far from the origin.
    images = corners @ basis.T
    value = _hull_volume(images)
    margin = _ROUNDING * float(np.prod(np.ptp(images, axis=0)))
    return VolumeEstimate(mean=value, se=None, ci_low=value, ci_high=value, method='exact',
                          n_samples=None, lower=max(0.0, value - margin), upper=value + margin,
                          meta={'n_corners': int(corners.shape[0])})


def _unit_polytope(star) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The predicate polytope of a star with a finite predicate box, in the
    coordinates where that box is the unit cube.

    A predicate variable a_j with the box [l_j, u_j] is l_j + (u_j - l_j) t_j.
    A variable whose box is one number stays at that number, and a variable
    that no basis vector and no row uses is left out: neither changes the
    set. In these coordinates the size of the box of a variable does not
    reach the LP or the corner list, both of which work to an absolute
    tolerance.

    Returns:
        (basis, A, b): the star is a shifted copy of the points basis t for
        A t <= b. The rows of A have length 1, and the 2 k rows of the cube
        0 <= t <= 1 come last. None when the star is empty: its box is
        inverted, or a row that no variable enters cannot hold.
    """
    lb, ub = star.predicate_lb.reshape(-1), star.predicate_ub.reshape(-1)
    if np.any(lb > ub):
        return None
    width = ub - lb
    basis = star.V[:, 1:] * width
    rows = star.C * width
    offsets = star.d.reshape(-1) - star.C @ lb
    # A variable whose box is one number has width 0, so nothing of it is left
    # in the basis or in the rows.
    used = np.any(basis != 0, axis=0) | np.any(rows != 0, axis=0)
    basis, rows = basis[:, used], rows[:, used]
    lengths = np.linalg.norm(rows, axis=1)
    if np.any(offsets[lengths == 0] < 0):
        return None
    kept = lengths > 0
    count = basis.shape[1]
    A = np.vstack([rows[kept] / lengths[kept, None], np.eye(count), -np.eye(count)])
    b = np.concatenate([offsets[kept] / lengths[kept], np.ones(count), np.zeros(count)])
    return basis, A, b


def _solution(x, status: str, info: dict) -> np.ndarray:
    """The point of an LP that ended with an optimum."""
    if status not in ('optimal', 'optimal_inaccurate'):
        raise LPFailure(f"an LP of the volume computation ended {status!r}: {info.get('detail')}")
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _interior_point(A: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    """A point of {t in the unit cube : A t <= b} that every row leaves room,
    or None when the LP finds none.

    The rows have length 1, so the LP asks for the center of the largest ball
    inside the polytope. The room is read from the point itself, not from the
    solver's word.
    """
    rows, count = A.shape
    radius = np.zeros(count + 1)
    radius[count] = 1.0
    x, _, status, info = solve_lp(radius, np.hstack([A, np.ones((rows, 1))]), b,
                                  lb=np.zeros(count + 1), ub=np.ones(count + 1),
                                  lp_solver=_CORNER_LP_SOLVER, minimize=False)
    if status == 'infeasible':
        return None
    point = _solution(x, status, info)[:count]
    return point if np.min(b - A @ point) > _ROOM else None


def _own_subspace(A: np.ndarray, b: np.ndarray):
    """A polytope {t in the unit cube : A t <= b} without interior, in
    coordinates of the affine subspace that it spans.

    Each row is minimized over the polytope. A row with no room even at its
    own minimizer holds with equality on the whole polytope. Every other row
    has room at its minimizer, so the mean of those minimizers has room in
    each of them. With the columns of N an orthonormal basis of the
    directions along the equality rows, the polytope is the set of points
    mean + N z with A' z <= b'.

    Returns:
        (N, A', b'), where z = 0 has room in every row of A' and those rows
        have length 1. None when the polytope is empty.
    """
    count = A.shape[1]
    minimizers = np.empty_like(A)
    for i, row in enumerate(A):
        x, _, status, info = solve_lp(row, A, b, lb=np.zeros(count), ub=np.ones(count),
                                      lp_solver=_CORNER_LP_SOLVER)
        if status == 'infeasible':
            return None
        minimizers[i] = _solution(x, status, info)
    loose = b - np.einsum('ij,ij->i', A, minimizers) > _ROOM
    if not loose.any():
        return np.zeros((count, 0)), np.zeros((0, 0)), np.zeros(0)
    center = minimizers[loose].mean(axis=0)
    directions = np.eye(count)
    if not loose.all():
        _, sizes, along = np.linalg.svd(A[~loose])
        independent = int(np.sum(sizes > sizes[0] * max(A.shape) * np.finfo(np.float64).eps))
        directions = along[independent:].T
    rows = A[loose] @ directions
    offsets = b[loose] - A[loose] @ center
    lengths = np.linalg.norm(rows, axis=1)
    # A row along the equality rows has the same room everywhere in the
    # subspace, so it cuts nothing off.
    kept = lengths > _ROOM
    return directions, rows[kept] / lengths[kept, None], offsets[kept] / lengths[kept]


def _not_measured(error: Exception) -> RuntimeError:
    first = str(error).strip().partition("\n")[0]
    return RuntimeError(
        f"method='exact' could not list the corners of the star and measure their hull "
        f"({first}); method='mc' estimates the volume by sampling")


def _corners(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The corners of the bounded polytope {z : A z <= b}, which holds z = 0
    with room in every row; one corner per row of the result."""
    count = A.shape[1]
    if count == 1:
        ends = b / A[:, 0]
        below, above = ends[A[:, 0] < 0], ends[A[:, 0] > 0]
        if below.size == 0 or above.size == 0:
            raise _not_measured(ValueError("the predicate polytope is not bounded"))
        return np.array([[below.max()], [above.min()]])
    try:
        corners = HalfspaceIntersection(np.hstack([A, -b[:, None]]), np.zeros(count)).intersections
    except QhullError as error:
        raise _not_measured(error) from error
    if not np.all(np.isfinite(corners)):
        raise _not_measured(ValueError("a corner is not finite"))
    return corners


def _hull_volume(points: np.ndarray) -> float:
    """The volume of the convex hull of points given as rows.

    The hull is computed with every entry scaled to span 1, so that entries
    in very different units do not look flat to its absolute tolerance.
    """
    spans = np.ptp(points, axis=0)
    if points.shape[1] == 1 or np.any(spans == 0):
        return float(np.prod(spans))
    try:
        return float(ConvexHull(points / spans).volume * np.prod(spans))
    except QhullError as error:
        raise _not_measured(error) from error


# --------------------------------------------------------------------------- #
# The sampling method                                                           #
# --------------------------------------------------------------------------- #
def _half_width(scale: float, n_samples: int, confidence: float) -> float:
    """The half-width of the two-sided Hoeffding interval of a mean of
    n_samples draws in [0, scale]: 2 exp(-2 n h^2 / scale^2) = 1 - confidence."""
    return scale * math.sqrt(math.log(2.0 / (1.0 - confidence)) / (2.0 * n_samples))


def _count_members(stars: list, boxes: list, points: np.ndarray, solver: str) -> int:
    """How many of the points lie in at least one star.

    A point is tested only against the stars whose box holds it, and only
    until one star holds it. Each star answers for all its points in one
    call.
    """
    inside = np.zeros(points.shape[0], dtype=bool)
    for star, (lb, ub) in zip(stars, boxes):
        todo = np.flatnonzero(~inside & np.all((points >= lb) & (points <= ub), axis=1))
        if todo.size:
            inside[todo] = star.contains(points[todo], lp_solver=solver)
    return int(inside.sum())


# What a worker process counts against: (stars, boxes, solver), set once per
# process by _keep, so that the stars are sent to a worker once and not with
# every batch of points.
_kept = None


def _keep(stars: list, boxes: list, solver: str) -> None:
    global _kept
    _kept = (stars, boxes, solver)


def _count_kept(points: np.ndarray) -> int:
    stars, boxes, solver = _kept
    return _count_members(stars, boxes, points, solver)


def _count_in_processes(stars: list, boxes: list, batches, solver: str, processes: int) -> int:
    """_count_members over batches of points, each batch in one of several
    worker processes.

    The workers are started anew and do not copy this process: a copy would
    carry the locks of the threads that torch and the LP solvers run. A new
    worker starts with the settings of a fresh n2v, so the caller's solver
    is handed to it by name.
    """
    spawn = multiprocessing.get_context('spawn')
    try:
        with ProcessPoolExecutor(max_workers=processes, mp_context=spawn, initializer=_keep,
                                 initargs=(stars, boxes, solver)) as pool:
            return sum(pool.map(_count_kept, batches))
    except BrokenProcessPool as error:
        raise RuntimeError(
            "a worker process of the volume estimate stopped before it answered. Each worker "
            "imports the calling script again, so a script that asks for n_workers above 1 "
            "must make the call under `if __name__ == '__main__':`") from error


def _sampled_volume(stars: list, boxes: list, lb: np.ndarray, ub: np.ndarray, n_samples: int,
                    batch_size: int, seed: int, confidence: float, solver: str,
                    n_workers: int) -> VolumeEstimate:
    """The volume of the part of a union of stars inside the box [lb, ub],
    from uniform draws: the share of the draws that are members times the
    volume of the box. `boxes` holds the bounds of each star."""
    region = float(np.prod(ub - lb))
    if region == 0.0:
        return _no_volume("the sampled box is flat")
    rng = np.random.default_rng(seed)
    sizes = [min(batch_size, n_samples - drawn) for drawn in range(0, n_samples, batch_size)]
    batches = (rng.uniform(lb, ub, size=(size, lb.size)) for size in sizes)
    processes = min(n_workers, len(sizes))
    if processes == 1:
        inside = sum(_count_members(stars, boxes, points, solver) for points in batches)
    else:
        inside = _count_in_processes(stars, boxes, batches, solver, processes)
    drawn = sum(sizes)
    share = inside / drawn
    mean = share * region
    half = _half_width(region, drawn, confidence)
    return VolumeEstimate(
        mean=mean, se=math.sqrt(share * (1 - share) / drawn) * region,
        ci_low=max(0.0, mean - half), ci_high=mean + half, method='mc', n_samples=drawn,
        meta={'confidence': confidence, 'bbox': (lb.tolist(), ub.tolist()),
              'n_workers': processes})


# --------------------------------------------------------------------------- #
# A union of sets                                                               #
# --------------------------------------------------------------------------- #
def _as_stars(sets: Sequence) -> list:
    """The sets of a union as stars of one dimension."""
    members = list(sets)
    if not members:
        raise ValueError("a union needs at least one set")
    for member in members:
        if is_probabilistic(member) or not hasattr(member, 'to_star'):
            raise TypeError(f"a union is measured over sound sets, got a {type(member).__name__}")
    stars = [member.to_star() for member in members]
    dims = sorted({star.dim for star in stars})
    if len(dims) > 1:
        raise ValueError(f"the sets of a union must have one dimension, got {dims}")
    return stars


def _around(boxes: list) -> Tuple[np.ndarray, np.ndarray]:
    """The box around the boxes of the members."""
    return (np.min([lb for lb, _ in boxes], axis=0), np.max([ub for _, ub in boxes], axis=0))


def union_bbox(sets: Sequence, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The box around a union of sets: in every entry the smallest lower and
    the largest upper bound of a member (the bounds() of each set as a star).

    Args:
        sets: The sets, at least one, all of one dimension.
        lp_solver: The LP solver (None is the one set with
            n2v.set_lp_solver).

    Returns:
        (lb, ub): two vectors with one entry per dimension. Every point of
        every set lies between them.

    Raises:
        ValueError: no set, or sets of different dimensions.
        TypeError: a member is not a sound set.
    """
    solver = resolve_lp_solver(lp_solver)
    return _around([star.bounds(lp_solver=solver) for star in _as_stars(sets)])


def union_volume(sets: Sequence, bbox: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                 n_samples: int = 1_000_000, batch_size: int = 50_000, seed: int = 0,
                 confidence: float = 0.99, lp_solver: Optional[str] = None,
                 n_workers: int = 1) -> VolumeEstimate:
    """The volume of a union of sets.

    The members can overlap, so their volumes are not added up. Points are
    drawn uniformly from a box around the union, and a point counts once
    however many members hold it. Beside the estimate the result carries two
    bounds that do not rest on the sample.

    A member is tested for all its points in one call. A star with
    independent generators and no rounding radius answers by algebra; any
    other star solves one LP per point that lies in its box, and
    `n_workers` spreads those over processes.

    Args:
        sets: The sets, at least one, all of one dimension. Each is measured
            as a star (to_star).
        bbox: The box (lb, ub) to draw from; None is the box around the
            union (union_bbox). A box that does not hold the union gives the
            volume of the part of the union inside it.
        n_samples: The number of points drawn.
        batch_size: How many points are drawn and tested at a time.
        seed: The seed of the draws.
        confidence: The confidence of the interval, strictly between 0 and 1.
        lp_solver: The LP solver (None is the one set with
            n2v.set_lp_solver).
        n_workers: The number of processes that test the batches. 1 tests
            them in this process. With more, the calling script must make
            the call under `if __name__ == '__main__':`.

    Returns:
        The estimate with method 'mc', its standard error and its interval.
        lower and upper bound the volume of the whole union, whatever box
        was sampled. lower is the largest exact volume of a member, and
        meta['largest_member'] is the index of that member (None when no
        member has one above 0). upper is the smaller of the sum of the
        members' exact volumes and the volume of the box around the union.
        The exact volume is computed for the members whose corners are
        listed with no method named (star_volume); a union with a larger
        member has only the box as its upper bound. A union with upper bound
        0 has volume 0 with method 'exact', and no point is drawn.

    Raises:
        ValueError: no set; sets of different dimensions; a count below 1; a
            confidence that is not strictly between 0 and 1; a bbox that is
            not two finite vectors with lb <= ub; a union that is not
            bounded while no bbox is given.
        TypeError: a member is not a sound set, or a count is not an integer.
        RuntimeError: an LP gave no answer (LPFailure), or a worker process
            stopped before it answered.
    """
    stars = _as_stars(sets)
    n_samples = _count("n_samples", n_samples)
    batch_size = _count("batch_size", batch_size)
    n_workers = _count("n_workers", n_workers)
    _check_confidence(confidence)
    solver = resolve_lp_solver(lp_solver)
    boxes = [star.bounds(lp_solver=solver) for star in stars]
    around = _around(boxes)
    lower, upper, largest = _bounds_from_members(stars, around, solver)
    about_union = {'largest_member': largest, 'n_members': len(stars)}
    if upper == 0.0:
        return replace(_no_volume("no member of the union has volume"), meta=about_union)
    if bbox is None:
        _refuse_unbounded(*around, "the union")
        lb, ub = around
    else:
        lb, ub = _checked_bbox(bbox, stars[0].dim)
    estimate = _sampled_volume(stars, boxes, lb, ub, n_samples, batch_size, seed, confidence,
                               solver, n_workers)
    return replace(estimate, lower=lower, upper=upper, meta={**estimate.meta, **about_union})


def _checked_bbox(bbox, dim: int) -> Tuple[np.ndarray, np.ndarray]:
    lb, ub = (np.asarray(end, dtype=np.float64).reshape(-1) for end in bbox)
    if not (lb.shape == ub.shape == (dim,) and np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))
            and np.all(lb <= ub)):
        raise ValueError(f"bbox must be two finite vectors (lb, ub) of {dim} entries with "
                         f"lb <= ub, got {bbox!r}")
    return lb, ub


def _listed_volume(star, solver: str) -> Optional[VolumeEstimate]:
    """The exact volume of a member whose corners are listed with no method
    named; None for a larger member, and for one that the exact method does
    not measure."""
    flat = _flat_star(star)
    if flat is not None:
        return flat
    if _moving_basis(star).shape[1] > _MAX_LISTED_VARIABLES:
        return None
    try:
        return _exact_volume(star, solver)
    except RuntimeError as error:
        logger.warning("union_volume: a member has no exact volume, so it adds nothing to the "
                       "lower bound and the sum of the members is no upper bound: %s", error)
        return None


def _bounds_from_members(stars: list, around: Tuple[np.ndarray, np.ndarray],
                         solver: str) -> Tuple[float, float, Optional[int]]:
    """The bounds on the volume of a union that its members give.

    The union holds each member, so it is at least as large as the largest.
    It lies in the box around it, and it is no larger than the members
    together.

    Returns:
        (lower, upper, largest): `largest` is the index of the member with
        the largest exact volume, None when none is above 0.
    """
    lower, together, largest = 0.0, 0.0, None
    for index, star in enumerate(stars):
        exact = _listed_volume(star, solver)
        if exact is None:
            together = math.inf
        else:
            together = float(_add_dir(together, exact.upper, 1.0))
            if exact.lower > lower:
                lower, largest = exact.lower, index
    lb, ub = around
    box = 0.0 if np.any(ub < lb) else _product(_add_dir(ub, -lb, 1.0), 1.0)
    return lower, min(together, box), largest
