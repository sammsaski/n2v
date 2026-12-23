"""Operations on stars that the closed loop is built from."""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg

from n2v.reachability.ode.flow import widen_star
from n2v.sets import Box, Star
from n2v.sets._rounding import abs_times
from n2v.sets.star import fresh_predicate_tag
from n2v.utils.lpsolver import LPFailure
from n2v.utils.ns_certificate import _add_dir, rounded_sum_error


def marked(star: Star) -> Star:
    """The same star with one more predicate variable, unused, whose box no
    other star has. A star whose predicate system starts with the system of
    this one was then computed from it (`over_variables_of`)."""
    rows = star.C.shape[0]
    tag = fresh_predicate_tag()
    return Star._trusted(
        np.hstack([star.V, np.zeros((star.dim, 1))]), np.hstack([star.C, np.zeros((rows, 1))]), star.d,
        np.vstack([star.predicate_lb, [[0.0]]]), np.vstack([star.predicate_ub, [[tag]]]),
        rounding_radius=star.rounding_radius)


# A rounding radius above this share of the size of the state becomes generators.
_RADIUS_SHARE = 1e-9


def settled(star: Star) -> Star:
    """The star, with a rounding radius that has grown too large written as
    one more predicate variable per entry.

    A layer maps the radius by the absolute values of its weights. No two
    contributions ever cancel, so in a closed loop the radius can double at
    every step while the loop itself is stable: on the cruise control
    example of the documentation it grows from 1e-11 to 1e8 in 40 steps.
    Generators are mapped by the weights themselves and shrink with the
    loop.
    """
    lb, ub = star.estimate_bounds()
    size = max(1.0, float(np.max(np.maximum(np.abs(lb), np.abs(ub)), initial=0.0)))
    if not np.any(star.rounding_radius > _RADIUS_SHARE * size):
        return star
    grown = np.flatnonzero(star.rounding_radius)
    k, rows = grown.size, star.C.shape[0]
    generators = np.zeros((star.dim, k))
    generators[grown, np.arange(k)] = star.rounding_radius[grown]
    return Star._trusted(
        np.hstack([star.V, generators]), np.hstack([star.C, np.zeros((rows, k))]), star.d,
        np.vstack([star.predicate_lb, -np.ones((k, 1))]), np.vstack([star.predicate_ub, np.ones((k, 1))]),
        rounding_radius=np.zeros(star.dim))


def _starts_with(star: Star, base: Star) -> bool:
    """Whether the predicate system of `star` is that of `base` with rows
    and variables added, the new variables with no part in the old rows."""
    rows, n = base.C.shape
    return (star.num_generators >= n and star.C.shape[0] >= rows
            and star.predicate_lb is not None and star.predicate_ub is not None
            and np.array_equal(star.C[:rows, :n], base.C) and not np.any(star.C[:rows, n:])
            and np.array_equal(star.d[:rows], base.d)
            and np.array_equal(star.predicate_lb[:n], base.predicate_lb)
            and np.array_equal(star.predicate_ub[:n], base.predicate_ub))


def stacked(base: Star, image: Star) -> Tuple[Star, bool]:
    """The pairs (x, y) of a point of `base` and its image in one star.

    A rule of a layer keeps the predicate variables of its input in front
    and adds its own. Where `image` was computed that way, one value of the
    variables gives a point and its own image, and nothing is lost. A rule
    that writes its output over new variables gives a star of its own; every
    point is then paired with every image, which holds the true pairs.

    Args:
        base: A star made by `marked`, or a map of one.
        image: A star that a network returned for `base`.

    Returns:
        (pairs, linked): the star of the pairs, and whether each point is
        paired with its own image only.
    """
    extra = image.num_generators - base.num_generators
    radius = np.concatenate([base.rounding_radius, image.rounding_radius])
    if _starts_with(image, base):
        V = np.vstack([np.hstack([base.V, np.zeros((base.dim, extra))]), image.V])
        return Star._trusted(V, image.C, image.d, image.predicate_lb, image.predicate_ub,
                             rounding_radius=radius), True
    return product(base, image), False


def product(a: Star, b: Star) -> Star:
    """Every pair (x, y) of a point of `a` and a point of `b`."""
    above = np.vstack([a.V, np.zeros((b.dim, a.V.shape[1]))])
    below = np.vstack([np.zeros((a.dim, b.V.shape[1])), b.V])
    return Star._trusted(above, a.C, a.d, a.predicate_lb, a.predicate_ub,
                         rounding_radius=np.concatenate([a.rounding_radius, np.zeros(b.dim)])
                         ).minkowski_sum(
        Star._trusted(below, b.C, b.d, b.predicate_lb, b.predicate_ub,
                      rounding_radius=np.concatenate([np.zeros(a.dim), b.rounding_radius])))


def enclosing_star(stars: Sequence[Star]) -> Optional[Star]:
    """One star with as many predicate variables as states that holds all
    the given ones: their smallest box along the main directions of their
    generators (`_axes`), cut by their smallest box along the axes of the
    state.

    None when every star is proven empty.
    """
    stars = [star for star in stars if not proven_empty(star)]
    if not stars:
        return None
    dim = stars[0].dim
    centers = np.stack([star.center for star in stars], axis=1)
    spread = np.hstack([centers - centers.mean(axis=1, keepdims=True)]
                       + [star.generators * _half_widths(star) for star in stars])
    forward, back = _axes(spread)

    def hull(images: List[Star]) -> Tuple[np.ndarray, np.ndarray]:
        lows, highs = zip(*(image.bounds() for image in images))
        return np.min(lows, axis=0), np.max(highs, axis=0)

    lb, ub = hull(stars)
    low, high = hull([star.affine_map(forward) for star in stars])
    # x - back (forward x) = (I - back forward) x is not 0 in float64.
    left_over = np.abs(np.eye(dim) - back @ forward)
    left_over = _add_dir(left_over, rounded_sum_error(np.abs(back) @ np.abs(forward), dim, dim + 1), 1.0)
    size = np.maximum(np.abs(lb), np.abs(ub))
    star = widen_star(Box(low, high).to_star().affine_map(back), abs_times(left_over, size))
    return star.intersect_half_space(np.vstack([np.eye(dim), -np.eye(dim)]), np.concatenate([ub, -lb]))


def _axes(spread: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The directions of the new box, as (forward, back) with y = forward x
    and x = back y up to rounding.

    The directions are generators of the set itself: the ones that a QR
    factorization with pivoting picks, the longest first and each next one
    for the part that the others do not span. The image of a box under a
    linear map is then its own hull. Rows are scaled first, so that a state
    in metres does not hide one in radians.
    """
    dim = spread.shape[0]
    scale = np.linalg.norm(spread, axis=1)
    scale[scale == 0.0] = 1.0
    scaled = spread / scale[:, None]
    Q, _, order = scipy.linalg.qr(np.hstack([scaled, 1e-9 * np.eye(dim)]), mode='economic', pivoting=True)
    columns = np.hstack([scaled, 1e-9 * np.eye(dim)])[:, order[:dim]]
    columns = columns / np.linalg.norm(columns, axis=0)
    if np.linalg.cond(columns) < 1e6:
        return np.linalg.inv(columns) / scale, columns * scale[:, None]
    return Q.T / scale, Q * scale[:, None]


def proven_empty(star: Star) -> bool:
    """Whether the star is proven to have no point. A solver without an
    answer proves nothing."""
    try:
        return star.is_empty()
    except LPFailure:
        return False


def _half_widths(star: Star) -> np.ndarray:
    """Half the width of each predicate variable's range."""
    return ((star.predicate_ub - star.predicate_lb) / 2.0).reshape(-1)
