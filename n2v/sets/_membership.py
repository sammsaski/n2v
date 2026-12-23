"""
Membership of points in a star, proven for many points at once.

A point x lies in the star {c + G a : C a <= d, lb <= a <= ub} when the
system

    c a0 + G a = x,   a0 = 1,   C a <= d,   lb <= a <= ub

has a solution. Any multipliers y >= 0 of the rows C and z of the rows of x
give an inequality that every solution satisfies, and with it a number that
is below zero only when there is no solution: the bound of Neumaier and
Shcherbina (n2v.utils.ns_certificate), evaluated with outward rounding.
`proven_outside` evaluates that number for many points with multipliers that
are fixed for the star. They come from the pseudoinverse R of G and ask, for
the predicate values R (x - c) of a point, whether a side of the box or a row
of C is broken, and whether x - c has a part that no generator reaches.

A point that is called outside here is outside, whatever the multipliers
are. For a star with independent generators these multipliers are the exact
test in real arithmetic, so a point that is not called outside lies in the
star or within rounding of it. For any other star they are a filter, and an
LP decides the points that pass (Star.contains).

This module imports no set class.
"""

from typing import Optional, Tuple

import numpy as np

from n2v.sets._rounding import abs_times
from n2v.utils.ns_certificate import _add_dir, ns_bounds_population, rounded_sum_error

# proven_outside holds one multiplier vector per test, each as long as a
# point. A star whose tests need more numbers than this is left to the LP.
_MAX_MULTIPLIER_ENTRIES = 1 << 22
# The points are processed in blocks of about this many numbers.
_BLOCK_ENTRIES = 1 << 22


def points_as_rows(points, dim: int, kind: str) -> Tuple[np.ndarray, bool]:
    """The caller's points as float64 rows, and whether one point was given.

    Args:
        points: One point (dim entries, as a vector or a column), or several
            points as rows, (N, dim)
        dim: The number of entries of a point of the set
        kind: The name of the set type, for the message

    Returns:
        `(rows, one_point)`: the points as an array (N, dim), and True when
        the caller gave one point and is owed one answer.

    Raises:
        ValueError: the points do not have dim entries each.
    """
    points = np.asarray(points, dtype=np.float64)
    one_point = points.ndim == 1 or (points.shape == (dim, 1) and dim != 1)
    rows = points.reshape(1, -1) if one_point else points
    if rows.ndim != 2 or rows.shape[1] != dim:
        raise ValueError(
            f"A point of this {kind} has {dim} entries, got an array of shape {points.shape}"
        )
    return rows, one_point


def images_as_rows(points, shape: Tuple[int, ...]) -> Tuple[np.ndarray, bool]:
    """The caller's images as float64 rows, and whether one image was given.

    Args:
        points: One image of the shape `shape`, or several, (N, *shape)
        shape: The shape of one point of the set

    Returns:
        `(rows, one_image)`: the images flattened in the stored order, one
        per row, and True when the caller gave one image and is owed one
        answer.

    Raises:
        ValueError: the array is neither one image nor a batch of images. A
            flat vector is refused, since it does not say its layout.
    """
    points = np.asarray(points, dtype=np.float64)
    one_image = points.shape == shape
    if not one_image and points.shape[1:] != shape:
        raise ValueError(
            f"An image of this set has the shape {shape}, got an array of shape {points.shape}"
        )
    return points.reshape(-1, int(np.prod(shape))), one_image


def independent_generators(generators: np.ndarray) -> bool:
    """Whether no generator is a combination of the others, by numpy's rank.

    A point of a star with independent generators has one vector of
    predicate values, so the tests of `proven_outside` decide it.
    """
    dim, n = generators.shape
    return n <= dim and int(np.linalg.matrix_rank(generators)) == n


def proven_outside(V: np.ndarray, C: np.ndarray, d: np.ndarray, lb: np.ndarray, ub: np.ndarray,
                   points: np.ndarray, tol=0.0) -> Optional[np.ndarray]:
    """Which points are proven to lie outside a star.

    Args:
        V: The center and the generators, (dim, 1 + n)
        C, d: The rows C a <= d, (k, n) and (k,)
        lb, ub: The predicate box, n entries each
        points: The points as rows, (N, dim), every entry finite
        tol: A point is outside when no point of the star is within tol of
            it in every entry; one number, or one number per entry (+inf
            for an entry that is not asked)

    Returns:
        N bools. True is a proof. False decides nothing, except for a star
        with independent generators (module docstring). None when no test
        was made: the box is not finite, or the tests would need more than
        `_MAX_MULTIPLIER_ENTRIES` numbers.
    """
    dim, n = V.shape[0], V.shape[1] - 1
    k = C.shape[0]
    tests = 2 * n + k + 2 * dim
    if dim * tests > _MAX_MULTIPLIER_ENTRIES:
        return None
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        return None
    G = V[:, 1:]
    # Generators too small for float64 to invert give entries that are not
    # finite; no test is made then.
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        try:
            R = np.linalg.pinv(G)
        except np.linalg.LinAlgError:
            return None
        unreached = np.eye(dim) - G @ R
        C_R = C @ R
    # One test per row of W: an inequality  W (x - c) <= bound  that holds
    # for every point of the star. In order: the upper and the lower sides of
    # the box, the rows of C, and both signs of each unreached direction.
    W = np.vstack([R, -R, C_R, unreached, -unreached])
    if not np.all(np.isfinite(W)):
        return None
    Z = -W.T
    Y = np.zeros((k, tests))
    Y[np.arange(k), 2 * n + np.arange(k)] = 1.0

    # The bound is  y'd + z'x + max over the box of (-C'y - V'z)'(a0, a).
    # Everything but z'x is the same for all points: it is the bound of the
    # system with x = 0.
    rows = np.hstack([np.zeros((k, 1)), C])
    fixed = ns_bounds_population(
        np.zeros((1, n + 1, tests)), Y[None], rows[None], d[None],
        np.concatenate([[1.0], lb])[None], np.concatenate([[1.0], ub])[None],
        [False] * tests, Aeq=V[None], beq=np.zeros((1, dim)), Z=Z[None])[0]
    abs_Z = np.abs(Z)
    slack = np.broadcast_to(np.asarray(tol, dtype=np.float64), (dim,))
    if np.any(slack > 0):
        # A point within the slack of the star moves z'x by at most sum_i slack_i |z_i|.
        fixed = _add_dir(fixed, abs_times(Z.T, slack), 1.0)

    outside = np.zeros(points.shape[0], dtype=bool)
    block = max(1, _BLOCK_ENTRIES // tests)
    for start in range(0, points.shape[0], block):
        X = points[start:start + block]
        with np.errstate(over='ignore', invalid='ignore'):
            zx = X @ Z
            error = rounded_sum_error(np.abs(X) @ abs_Z, dim, dim)
        upper = _add_dir(_add_dir(zx, error, 1.0), fixed, 1.0)
        outside[start:start + block] = np.any(upper < 0.0, axis=1)
    return outside
