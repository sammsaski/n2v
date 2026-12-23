"""
Helpers for drawing sets.

The points these functions return come from LPs solved to ordinary accuracy.
They are for pictures and never for a proof.
"""

from typing import List, Optional

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from n2v.utils.lpsolver import solve_lp

__all__ = ['star_vertices']


def star_vertices(star, n_directions: int = 64,
                  projection: Optional[List[int]] = None) -> Optional[np.ndarray]:
    """Corner points of a star in two or three dimensions, for drawing.

    One LP per direction finds the point of the star that lies furthest in
    that direction. A corner that no direction singles out is missed, so
    more directions give more of the corners.

    Args:
        star: The Star. It must have 2 or 3 dimensions unless `projection`
            is given.
        n_directions: Number of directions: angles around the circle in two
            dimensions, points of a Fibonacci lattice on the sphere in three
            (at least 2 there).
        projection: The 2 or 3 coordinates to draw, for a star of more
            dimensions.

    Returns:
        The points as an array (n_points, 2 or 3), in the order of their
        convex hull where one can be built. The centre alone for a star
        with no predicate variable. None when no LP has an optimum, which
        is the case for an empty star.

    Raises:
        ValueError: The star, or the projection, does not have 2 or 3
            coordinates; or `n_directions` is below 2 in three dimensions.
    """
    if projection is None:
        if star.dim not in (2, 3):
            raise ValueError(
                f"Star dimension is {star.dim}. Use projection=[i, j] or "
                "[i, j, k] to project to 2D or 3D for visualization.")
        projection = list(range(star.dim))
    elif len(projection) not in (2, 3):
        raise ValueError(
            f"Projection must be to 2 or 3 dimensions, got {len(projection)}")

    center = star.V[projection, 0]
    generators = star.V[projection, 1:]
    n_alpha = generators.shape[1]
    if n_alpha == 0:
        return center.reshape(1, -1)

    if len(projection) == 2:
        angles = np.linspace(0, 2 * np.pi, n_directions, endpoint=False)
        directions = np.column_stack([np.cos(angles), np.sin(angles)])
    else:
        directions = _fibonacci_sphere(n_directions)

    rows = star.C if star.C.size > 0 else None
    rhs = star.d.flatten() if star.d.size > 0 else None
    lb = None if star.predicate_lb is None else star.predicate_lb.flatten()
    ub = None if star.predicate_ub is None else star.predicate_ub.flatten()
    points = []
    for direction in directions:
        # The furthest point in `direction` maximizes direction . (center +
        # generators alpha), so it minimizes -(generators^T direction) . alpha.
        alpha, _, status, _ = solve_lp(-generators.T @ direction, rows, rhs,
                                       lb=lb, ub=ub)
        if status == 'optimal':
            points.append(center + generators @ np.asarray(alpha).flatten())

    if not points:
        return None
    points = np.array(points)
    if len(points) < 3:
        return points
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:
        # The points lie on a line or in a plane: no hull to order them by.
        return points


def _fibonacci_sphere(n: int) -> np.ndarray:
    """`n` points spread evenly over the unit sphere (the Fibonacci
    lattice), as an array (n, 3).

    Raises:
        ValueError: `n` is below 2 (the lattice runs from one pole to the
            other).
    """
    if n < 2:
        raise ValueError(f"a sphere needs at least 2 directions, got {n}")
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    index = np.arange(n)
    y = 1 - 2 * index / (n - 1)          # from 1 down to -1
    radius = np.sqrt(1 - y * y)
    theta = golden_angle * index
    return np.column_stack([np.cos(theta) * radius, y, np.sin(theta) * radius])
