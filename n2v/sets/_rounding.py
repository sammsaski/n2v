"""
The rounding radius of a star or a zonotope, and the rules that carry it.

A set operation computes the arrays of its result in float64, and float64
rounds. The stored result can therefore miss points of the exact result by
a few units in the last place. The rounding radius of a set says by how
much: one number per entry, such that every point of the exact set has a
point of the stored set within the radius in every entry. A set built from
the caller's arrays has the radius 0.

The rules, each proven for IEEE binary64 with round to nearest (the
assumptions of n2v.utils.ns_certificate, section "Rounding"):

The affine map x -> W x + b
    The stored center is the computed W c + b and the stored generators are
    the computed W V. For one predicate point a, the exact image of the
    stored point c + V a differs from the new stored point by the rounding
    of the center plus the rounding of each generator times |a_j|. Row i of
    W with k nonzero entries is a sum of k products, and of b_i where there
    is a bias. By the bound of a rounded sum, entry i is off by at most

        gamma_k (sum_j |W_ij| T_j + |b_i|)  +  products_i * weight * eta

    where T = |c| + |V| max|a| is the term magnitude of the set, weight is
    1 + sum_j max|a_j|, and products_i counts the entries of the row that
    are not 0, 1 or -1 (a product by those is exact). A point that was
    already off by the radius r is off by at most |W| r after the map. A row
    that only selects one entry (a single 1 or -1, no bias) adds nothing.

The sum of two sets
    The radii add, and the one addition of the two centers adds its own
    rounding error, which is computed exactly.

A hull of two sets
    A point between a point of each set is as far from its stored point as
    the larger of the two radii. The arithmetic that writes the hull is
    covered by generators of its own (Star.convex_hull, Zono.convex_hull),
    so it adds nothing to the radius.

The cut by a half-space H x <= g
    A point of the exact set that satisfies the rows has a stored point
    that satisfies H x <= g + |H| r. The stored set is cut by these rows,
    so no such point is lost.

Bounds and membership read the radius: bounds() is wider by it on each
side, and contains() accepts a point that lies within it.

Every function returns an upper bound, never NaN. An entry is +inf where
the bound cannot be given: an unbounded predicate variable with a generator
in that row, or an overflow.
"""

from typing import Optional, Tuple

import numpy as np

from n2v.utils.ns_certificate import (_ETA, _UNDERFLOW_RANGE, _add_dir, _mul_dir,
                                      rounded_sum_error)


def _row_counts(W: np.ndarray, abs_W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per row of W: how many entries are not zero, and how many of those
    are not 1 or -1 (the products that can round)."""
    terms = np.count_nonzero(W, axis=1)
    units = abs_W == 1.0
    if not units.any():
        return terms, terms
    return terms, terms - np.count_nonzero(units, axis=1)


def _row_sums(abs_W: np.ndarray, x: np.ndarray, plus: Optional[np.ndarray] = None) -> np.ndarray:
    """abs_W x + plus as float64 sums, one number per row. Zero times +inf
    counts as zero: a row is +inf where it has a nonzero entry at a +inf of
    x."""
    finite = np.isfinite(x)
    bounded = bool(finite.all())
    with np.errstate(over='ignore', invalid='ignore'):
        value = abs_W @ (x if bounded else np.where(finite, x, 0.0))
        if plus is not None:
            value = value + plus
    if not bounded:
        value = np.where(np.any(abs_W[:, ~finite] != 0.0, axis=1), np.inf, value)
    return value


def _upper(value: np.ndarray, products, terms) -> np.ndarray:
    """An upper bound of the exact sums behind `value`: float64 sums of at
    most `terms` terms that are not negative, of which at most `products` are
    products that can round.

    Every term is at least 0, so a computed sum is its own magnitude. The
    safety factor of rounded_sum_error covers the rounding of that sum and of
    the addition here.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        return value + rounded_sum_error(value, products, terms)


def abs_times(W: np.ndarray, x: np.ndarray, plus: Optional[np.ndarray] = None) -> np.ndarray:
    """An upper bound of |W| x, or of |W| x + plus, one number per row of W.

    Args:
        W: A matrix, (m, n), every entry finite
        x: n numbers that are not negative; +inf is allowed, and zero times
            +inf counts as zero
        plus: m finite numbers that are not negative, optional

    Returns:
        m numbers. Without `plus`, exactly 0 where x is 0 in every entry.
    """
    x = np.asarray(x, dtype=np.float64)
    if plus is None and not np.any(x):
        return np.zeros(W.shape[0])
    # Every entry of a row counts as a product: no pass over W to count.
    n = W.shape[1]
    return _upper(_row_sums(np.abs(W), x, plus), n, n if plus is None else n + 1)


def abs_times_stacked(W: np.ndarray, x: np.ndarray, plus: np.ndarray) -> np.ndarray:
    """abs_times for g matrices in one pass.

    Args:
        W: The matrices, (g, m, n), every entry finite
        x: (g, n) numbers that are finite and not negative
        plus: (g, m) finite numbers that are not negative

    Returns:
        An upper bound of |W_i| x_i + plus_i for each i, (g, m).
    """
    with np.errstate(over='ignore', invalid='ignore'):
        value = (np.abs(W) @ x[:, :, None])[:, :, 0] + plus
    n = W.shape[2]
    return _upper(value, n, n + 1)


def sum_rounding_error(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|(a + b) - fl(a + b)| per entry: the rounding error of the float64
    sum, 0 where the sum is exact. The sum must be finite; an entry where it
    is not gives +inf.

    The error of one float64 addition is a float64 number, and the six
    operations of TwoSum (Knuth) compute it exactly. Next to the largest
    float64 they can overflow on the way; the entry is then the gap from the
    sum to the float below it in size, which the error cannot exceed.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        total = a + b
        part = total - a
        error = np.abs((a - (total - part)) + (b - part))
        if not np.all(np.isfinite(error)):
            size = np.abs(total)
            error = np.where(np.isfinite(error), error, size - np.nextafter(size, 0.0))
            error = np.where(np.isfinite(total), error, np.inf)
    return error


def _own_rounding(scale: np.ndarray, products: np.ndarray, terms: np.ndarray,
                  biased: Optional[np.ndarray], weight: float) -> np.ndarray:
    """What the arithmetic of one map adds to the radius.

    `scale` is |W| T + |b| per row, as an upper bound or as a float64 sum of
    those terms (the safety factor of rounded_sum_error covers the rounding
    of that sum). The two counts say how each row of W was summed. `biased`
    is true where the row adds a bias that is not 0, or None.
    """
    if biased is not None:
        terms = terms + biased
    # A row without a rounded product loses nothing to underflow.
    with np.errstate(invalid='ignore'):
        underflows = np.where(products == 0, 0.0, products * weight)
    return rounded_sum_error(scale, underflows, terms)


def radius_after_linear_map(scale: np.ndarray, spread: Optional[np.ndarray], terms, products,
                            weight: float, biased: Optional[np.ndarray] = None) -> np.ndarray:
    """The rounding radius of the image of a set under a linear map, with a
    bias or without, that the caller applied without writing it as a
    matrix: a convolution, a pool, a scaling by channel.

    The model is that of the affine map (module docstring). Entry i of the
    result is a sum of products w_ij x_j over the entries j of the set that
    feed it, plus b_i where there is a bias, computed in float64. The caller
    applies the operation itself and hands over, per entry i:

        scale_i     sum_j |w_ij| T_j + |b_i|, as a float64 sum or a number
                    above it, with T the term magnitude of the set
        spread_i    sum_j |w_ij| r_j as a float64 sum, with r the rounding
                    radius of the set; the bias does not enter
        terms_i     how many terms w_ij x_j the sum has at most, the bias
                    not counted
        products_i  how many of those terms are products that can round, at
                    most; a weight of 0, 1 or -1 gives an exact product

    The bound of a rounded sum holds for its terms added in any order, so
    the caller may let a library choose the order (a blocked or a pairwise
    sum, the order of a convolution). It does not cover an algorithm that
    transforms the data first, such as a fast Fourier transform. A count
    above the true one is safe: the sum can be read as one with more terms,
    of which the extra ones are an exact 0 that adds no rounding, and the
    bound grows with each count. Given the counts of the matrix and the sums
    that radius_after_affine_map computes, the result is that function's to
    the bit.

    Args:
        scale: m numbers, as above; +inf where the bound cannot be given
        spread: m numbers, as above, or None when the radius of the set is
            0 in every entry. A float64 sum of products can underflow to 0
            while the radius is not 0, so an array of zeros still pays for
            the underflow of its products.
        terms: An integer, or m integers
        products: An integer, or m integers
        weight: At least 1 + sum_j max|a_j| over the predicate variables
            whose bound is finite
        biased: m booleans, true where entry i adds a bias that is not 0, or
            None when the map has no bias

    Returns:
        The radius of the image, m entries.
    """
    terms, products = np.asarray(terms), np.asarray(products)
    if biased is not None:
        biased = np.asarray(biased, dtype=bool)
    own = _own_rounding(scale, products, terms, biased, weight)
    if spread is None:
        return own
    return _add_dir(_upper(spread, products, terms), own, 1.0)


class AffineMapRounding:
    """The rounding radius of images under one map x -> W x + b, when the
    new center and generators are float64 products by W (module docstring).

    What depends on W and b alone (|W|, the counts per row, |b|) is computed
    once, here, and radius() adds what depends on the set. A layer that maps
    many sets by the same map prepares it once.

    Args:
        W: The matrix, (m, n), every entry finite
        b: The bias, m entries, or None
    """

    def __init__(self, W: np.ndarray, b: Optional[np.ndarray]):
        self._abs_W = np.abs(W)
        self._terms, self._products = _row_counts(W, self._abs_W)
        self._abs_b = None if b is None else np.abs(b)
        self._biased = None if b is None else b != 0.0

    def radius(self, magnitude: np.ndarray, weight: float, radius: np.ndarray) -> np.ndarray:
        """The rounding radius of the image of one set.

        Args:
            magnitude: The term magnitude of the set, n entries: at least
                |c| + |V| max|a| per entry
            weight: At least 1 + sum_j max|a_j| over the predicate variables
                whose bound is finite
            radius: The rounding radius of the set, n entries

        Returns:
            The radius of the image, m entries.
        """
        scale = _row_sums(self._abs_W, magnitude, self._abs_b)
        spread = _row_sums(self._abs_W, radius) if np.any(radius) else None
        return radius_after_linear_map(scale, spread, self._terms, self._products, weight,
                                       self._biased)

    def radius_each(self, magnitudes: np.ndarray, weights: np.ndarray,
                    radii: np.ndarray) -> np.ndarray:
        """radius() for several sets in one pass. A layer that maps many
        small sets pays the array operations once, not once per set.

        Args:
            magnitudes: The term magnitudes, (n, k): one column per set
            weights: The k weights
            radii: The rounding radii, (n, k)

        Returns:
            The radii of the images, (m, k). Column j bounds what radius()
            bounds for set j. Its sums are float64 sums of the same terms,
            which the bound of a rounded sum covers in any order, so the two
            can differ in the last place.
        """
        if not (np.all(np.isfinite(magnitudes)) and np.all(np.isfinite(radii))):
            return np.column_stack([self.radius(magnitudes[:, j], float(weights[j]), radii[:, j])
                                    for j in range(magnitudes.shape[1])])
        terms, products = self._terms[:, None], self._products[:, None]
        biased = None if self._biased is None else self._biased[:, None]
        with np.errstate(over='ignore', invalid='ignore'):
            scale = self._abs_W @ magnitudes
            if self._abs_b is not None:
                scale = scale + self._abs_b[:, None]
        own = _own_rounding(scale, products, terms, biased, weights[None, :])
        carried = radii.any(axis=0)
        if not carried.any():
            return own
        with np.errstate(over='ignore', invalid='ignore'):
            spread = self._abs_W @ radii
        total = _add_dir(_upper(spread, products, terms), own, 1.0)
        return np.where(carried[None, :], total, own)


def radius_after_affine_map(W: np.ndarray, b: Optional[np.ndarray], magnitude: np.ndarray,
                            weight: float, radius: np.ndarray) -> np.ndarray:
    """The rounding radius of the image of a set under x -> W x + b, when
    the new center and generators are float64 products by W (module
    docstring).

    Args:
        W: The matrix, (m, n), every entry finite
        b: The bias, m entries, or None
        magnitude: The term magnitude of the set, n entries: at least
            |c| + |V| max|a| per entry
        weight: At least 1 + sum_j max|a_j| over the predicate variables
            whose bound is finite
        radius: The rounding radius of the set, n entries

    Returns:
        The radius of the image, m entries.
    """
    return AffineMapRounding(W, b).radius(magnitude, weight, radius)


def radius_after_scaling(factor: np.ndarray, b: Optional[np.ndarray], magnitude: np.ndarray,
                         weight: float, radius: np.ndarray) -> np.ndarray:
    """The same for the map x_i -> factor_i x_i + b_i, entry by entry: the
    affine map by a diagonal matrix, without building the matrix. The
    arguments have the shape of the set."""
    size = np.abs(factor)
    terms = (factor != 0.0).astype(np.int64)
    products = ((factor != 0.0) & (size != 1.0)).astype(np.int64)
    scale = _mul_dir(size, magnitude, 1.0)
    if b is not None:
        scale = _add_dir(scale, np.abs(b), 1.0)
    own = _own_rounding(scale, products, terms, None if b is None else b != 0.0, weight)
    if not np.any(radius):
        return own
    return _add_dir(_mul_dir(size, radius, 1.0), own, 1.0)


def radius_after_sum(center_a: np.ndarray, center_b: np.ndarray,
                     radius_a: np.ndarray, radius_b: np.ndarray) -> np.ndarray:
    """The rounding radius of the sum of two sets whose new center is the
    float64 sum of the two centers and whose generators are copied."""
    error = sum_rounding_error(center_a, center_b)
    if not (np.any(radius_a) or np.any(radius_b)):
        return error
    return _add_dir(_add_dir(radius_a, radius_b, 1.0), error, 1.0)


def midpoint_hull_error(center_a: np.ndarray, center_b: np.ndarray) -> np.ndarray:
    """How far the float64 midpoint (a + b) / 2 plus or minus the float64
    half difference (a - b) / 2 can be from a and from b, per entry: an upper
    bound, 0 where both are exact.

    A hull written around that midpoint, with the half difference as a
    generator, holds both operands once it has a generator of this size in
    each entry where it is not 0. Halving is exact except in the subnormal
    range. The sum and the difference must be finite.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        total, difference = center_a + center_b, center_a - center_b
    error = _add_dir(sum_rounding_error(center_a, center_b),
                     sum_rounding_error(center_a, -center_b), 1.0)
    tiny = (((total != 0.0) & (np.abs(total) < _UNDERFLOW_RANGE))
            | ((difference != 0.0) & (np.abs(difference) < _UNDERFLOW_RANGE)))
    return _add_dir(_mul_dir(0.5, error, 1.0), np.where(tiny, 2.0 * _ETA, 0.0), 1.0)


def widened(lb: np.ndarray, ub: np.ndarray, radius: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The bounds moved outward by the radius, rounded outward. Bounds of a
    stored set become bounds of the exact set."""
    if not np.any(radius):
        return lb, ub
    return _add_dir(lb, -radius, -1.0), _add_dir(ub, radius, 1.0)
