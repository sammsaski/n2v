"""
The zonotope: the image of the cube [-1, 1]^m under an affine map.
"""

import numpy as np
from typing import Optional, Tuple, Union, TYPE_CHECKING

from n2v.sets._membership import points_as_rows
from n2v.sets._rounding import (abs_times, midpoint_hull_error, radius_after_affine_map,
                                radius_after_sum, widened)
from n2v.sets.base import (ReachableSet, affine_operands, float64_copy, next_token,
                           refuse_unordered_bounds)
from n2v.sets.image_star import ImageStar
from n2v.sets.star import Star
from n2v.utils.ns_certificate import outward_center_radius, outward_interval_bounds

# n2v.sets.box and n2v.sets.image_zono import this module, so it cannot
# import them at the top. They are imported here for the type hints only,
# and inside the two methods that build a Box or an ImageZono.
if TYPE_CHECKING:
    from n2v.sets.box import Box
    from n2v.sets.image_zono import ImageZono


class Zono(ReachableSet):
    """
    Zonotope class.

    A Zonotope is defined by:
        Z = {c + V*alpha | -1 <= alpha_i <= 1 for all i}
    where c is the center and V = [v1, v2, ..., vn] are generators.

    Attributes:
        c: Center as a column (n, 1)
        V: Generator matrix (n, m) where m is number of generators
        dim: Dimension of the zonotope
        shape: The shape of one point, (n,)
        center: Center as a vector of n entries (a view of c)
        generators: The generator matrix (the same array as V)
        rounding_radius: One number per entry: how far rounding in the
            operations behind this set may have moved a point (0 for a set
            built by the public constructor)
    """

    def __init__(self, c: Optional[np.ndarray] = None, V: Optional[np.ndarray] = None):
        """
        Build a zonotope from the caller's arrays.

        The arrays are checked and stored as float64 copies, so the zonotope
        does not change when the caller changes an array afterwards. Its
        rounding radius is zero.

        Args:
            c: Center vector (n,) or (n, 1)
            V: Generator matrix (n, m). Without c and V the result is the
                zonotope of dimension 0.

        Raises:
            TypeError: an array cannot be read as numbers.
            ValueError: only one of c and V is given, an array holds NaN or
                an infinite entry, or the shapes do not fit each other.
        """
        if c is None and V is None:
            self._store(np.zeros((0, 1)), np.zeros((0, 0)), rounding_radius=np.zeros(0))
            return
        if c is None or V is None:
            raise ValueError("Must provide both c and V, or neither")
        c = float64_copy("c", c, finite=True)
        V = float64_copy("V", V, finite=True)
        if c.ndim == 1:
            c = c.reshape(-1, 1)
        if c.ndim != 2 or c.shape[1] != 1:
            raise ValueError("Center must be a column vector")
        if V.ndim == 1:
            V = V.reshape(-1, 1)
        if V.ndim != 2:
            raise ValueError(f"Generators must be a matrix, got an array of shape {V.shape}")
        if c.shape[0] != V.shape[0]:
            raise ValueError(
                f"Dimension mismatch: center has {c.shape[0]} dims, "
                f"generators have {V.shape[0]} dims"
            )
        self._store(c, V, rounding_radius=np.zeros(c.shape[0]))

    @classmethod
    def _trusted(cls, c: np.ndarray, V: np.ndarray, *, rounding_radius: np.ndarray) -> 'Zono':
        """A zonotope over these very arrays: no check and no copy.

        For library code whose arrays are its own, float64 and finite: c a
        column (n, 1), V (n, m). The rounding radius (n entries) is required,
        so that no caller drops it.
        """
        zono = object.__new__(cls)
        zono._store(c, V, rounding_radius=rounding_radius)
        return zono

    def _store(self, c: np.ndarray, V: np.ndarray, *, rounding_radius: np.ndarray) -> None:
        """Set every attribute of a zonotope. Both constructors end here."""
        self.c = c
        self.V = V
        self.dim = c.shape[0]
        self.rounding_radius = rounding_radius

    @property
    def center(self) -> np.ndarray:
        """The center, a vector of n entries (a view of c)."""
        return self.c[:, 0]

    @property
    def generators(self) -> np.ndarray:
        """The generators, (n, m) (the same array as V)."""
        return self.V

    def __repr__(self) -> str:
        """Return string representation of the Zonotope."""
        return f"Zono(dim={self.dim}, n_generators={self.V.shape[1] if self.V.size > 0 else 0})"

    @classmethod
    def from_bounds(cls, lb: np.ndarray, ub: np.ndarray) -> 'Zono':
        """
        Create Zonotope from axis-aligned box bounds.

        Args:
            lb: Lower bounds (n,) or (n, 1)
            ub: Upper bounds (n,) or (n, 1)

        Returns:
            Zonotope with center (lb+ub)/2 and one generator per dimension
            whose half-width is rounded outward, so the zonotope contains the
            box exactly.

        Raises:
            ValueError: the bounds differ in size, a bound holds NaN or is
                infinite, or a lower bound lies above its upper bound.
        """
        lb = float64_copy("lb", lb, finite=True).reshape(-1, 1)
        ub = float64_copy("ub", ub, finite=True).reshape(-1, 1)

        if lb.shape != ub.shape:
            raise ValueError(f"lb and ub must have same shape, got {lb.shape} and {ub.shape}")
        refuse_unordered_bounds(lb, ub)

        c, r = outward_center_radius(lb, ub)
        V = np.diag(r.flatten())

        return cls(c, V)

    # ======================== Geometric Operations ========================

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'Zono':
        """
        The image of the zonotope under x -> W x + b.

        The new center W c + b and the new generators W V are computed in
        float64. The rounding of that computation is bounded and added to
        the rounding radius (n2v.sets._rounding), so the result with its
        radius holds the exact image.

        Args:
            W: Mapping matrix (m, dim), or one row of dim entries
            b: Mapping vector with one entry per row of W, optional

        Returns:
            New Zono of dimension m

        Raises:
            ValueError: W is not a matrix with dim columns, b does not have
                one entry per row of W, W or b holds NaN or an infinite
                entry, or an entry of the image overflows.
        """
        W, b = affine_operands(W, b, self.dim, finite=True)
        with np.errstate(over='ignore', invalid='ignore'):
            new_c = W @ self.c
            if b is not None:
                new_c[:, 0] += b
            new_V = W @ self.V
        if not (np.all(np.isfinite(new_c)) and np.all(np.isfinite(new_V))):
            raise ValueError("The image of the zonotope under this map has an entry that overflows")
        radius = radius_after_affine_map(W, b, self._term_magnitude(), 1.0 + self.V.shape[1],
                                         self.rounding_radius)
        return Zono._trusted(new_c, new_V, rounding_radius=radius)

    def _term_magnitude(self) -> np.ndarray:
        """What the rounding of an operation on this zonotope scales with:
        |c_i| + sum_j |V_ij| per entry (its coefficients are in [-1, 1])."""
        return abs_times(self.V, np.ones(self.V.shape[1]), plus=np.abs(self.c.reshape(-1)))

    def minkowski_sum(self, other: 'Zono') -> 'Zono':
        """
        The Minkowski sum with another zonotope: every x + y with x in this
        zonotope and y in the other.

        The generators of both are kept. The two centers are added in
        float64; the rounding of that addition and the radii of both make
        the rounding radius of the result (n2v.sets._rounding).

        Args:
            other: Another Zono of the same dimension

        Returns:
            New Zono with the generators of both

        Raises:
            TypeError: `other` is not a Zono.
            ValueError: the dimensions differ, or the sum of the centers
                overflows.
        """
        if not isinstance(other, Zono):
            raise TypeError("Can only compute Minkowski sum with another Zono")
        if self.dim != other.dim:
            raise ValueError(f"Dimension mismatch: {self.dim} vs {other.dim}")

        with np.errstate(over='ignore', invalid='ignore'):
            new_c = self.c + other.c
        if not np.all(np.isfinite(new_c)):
            raise ValueError("The sum of the two centers overflows")
        radius = radius_after_sum(self.c.reshape(-1), other.c.reshape(-1),
                                  self.rounding_radius, other.rounding_radius)
        return Zono._trusted(new_c, np.hstack([self.V, other.V]), rounding_radius=radius)

    def convex_hull(self, other: 'Zono') -> 'Zono':
        """
        A zonotope that contains this one, the other one, and every point
        between a point of each.

        The convex hull of two zonotopes is no zonotope in general; this is
        the enclosure of Girard (HSCC 2005): the center is the midpoint
        (c1 + c2) / 2, and the generators are those of both and the half
        difference (c1 - c2) / 2. The midpoint and the half difference are
        computed in float64. Where one of them is not exact, the entry gets
        a generator of its own that covers the rounding, so the result holds
        both operands exactly. The rounding radius of the result is the
        larger one of the two operands, entry by entry.

        Args:
            other: Another Zono of the same dimension

        Returns:
            New Zono with the generators of both, the half difference, and
            one generator per entry whose midpoint or half difference rounds

        Raises:
            TypeError: `other` is not a Zono.
            ValueError: the dimensions differ, or the sum or the difference
                of the centers overflows.
        """
        if not isinstance(other, Zono):
            raise TypeError("Can only compute convex hull with another Zono")
        if self.dim != other.dim:
            raise ValueError(f"Dimension mismatch: {self.dim} vs {other.dim}")

        c1, c2 = self.c.reshape(-1), other.c.reshape(-1)
        with np.errstate(over='ignore', invalid='ignore'):
            total, difference = c1 + c2, c1 - c2
        if not (np.all(np.isfinite(total)) and np.all(np.isfinite(difference))):
            raise ValueError("The sum or the difference of the two centers overflows")
        error = midpoint_hull_error(c1, c2)
        rounded = np.flatnonzero(error)
        cover = np.zeros((self.dim, rounded.size))
        cover[rounded, np.arange(rounded.size)] = error[rounded]
        new_V = np.hstack([self.V, other.V, (0.5 * difference).reshape(-1, 1), cover])
        radius = np.maximum(self.rounding_radius, other.rounding_radius)
        return Zono._trusted((0.5 * total).reshape(-1, 1), new_V, rounding_radius=radius)

    # ======================== Order Reduction ========================

    def order_reduction_box(self, n_max: int) -> 'Zono':
        """
        A zonotope with at most n_max generators that contains this one.

        The n_max - dim generators of largest 2-norm are kept. The others are
        replaced by their interval hull: at most dim generators along the
        axes, with radii rounded outward. With n_max = dim the result is the
        interval hull of all generators. The center and the rounding radius
        are kept.

        Based on: Girard (HSCC 2008), Althoff (CDC 2017), Combastel (ECC 2003)

        Args:
            n_max: The largest number of generators of the result, at least dim

        Returns:
            New Zono. It has the generators of this one when those are no
            more than n_max.

        Raises:
            ValueError: n_max is no integer or is below dim.
        """
        if isinstance(n_max, bool) or not isinstance(n_max, (int, np.integer)):
            raise ValueError(f"n_max must be an integer, got {n_max!r}")
        if n_max < self.dim:
            raise ValueError(f"n_max ({n_max}) must be >= dimension ({self.dim})")

        n_gens = self.V.shape[1]
        if n_gens <= n_max:
            return Zono._trusted(self.c, self.V, rounding_radius=self.rounding_radius)

        # The generators by 2-norm, largest first: the first n_max - dim stay.
        sorted_indices = np.argsort(-np.linalg.norm(self.V, axis=0))
        n_keep = n_max - self.dim
        V_kept = self.V[:, sorted_indices[:n_keep]]

        # Over-approximate removed generators with interval hull. The radius
        # sum_j |V_removed[i, j]| is rounded outward (the upper bound of
        # V_removed alpha over [-1, 1]^k): a round-to-nearest sum lands below
        # the exact one about half the time, and the reduced Zono then misses
        # the original by a few ulps.
        V_removed = self.V[:, sorted_indices[n_keep:]]
        n_removed = V_removed.shape[1]
        _, radius = outward_interval_bounds(
            np.zeros(self.dim), V_removed,
            -np.ones(n_removed), np.ones(n_removed))
        V_hull = np.diag(radius)[:, radius != 0]

        return Zono._trusted(self.c, np.hstack([V_kept, V_hull]),
                             rounding_radius=self.rounding_radius)

    def reduce_order(self, target_order: int) -> 'Zono':
        """
        A zonotope of at most the given order that contains this one.

        The order of a zonotope is its number of generators divided by its
        dimension. The reduction is order_reduction_box with a budget of
        target_order * dim generators.

        Args:
            target_order: The largest order of the result, at least 1

        Returns:
            New Zono with at most target_order * dim generators

        Raises:
            ValueError: target_order is no integer or is below 1.
        """
        if isinstance(target_order, bool) or not isinstance(target_order, (int, np.integer)):
            raise ValueError(f"target_order must be an integer, got {target_order!r}")
        if target_order < 1:
            raise ValueError(f"target_order must be >= 1, got {target_order}")
        return self.order_reduction_box(target_order * self.dim)

    # ======================== Conversion Methods ========================

    def to_star(self) -> 'Star':
        """
        The same set as a star; the rounding radius is kept.

        Returns:
            Star object with constraints -1 <= alpha_i <= 1
        """
        n_gens = self.V.shape[1]

        # V matrix: [c, v1, v2, ..., vn]
        V_star = np.hstack([self.c, self.V])

        # Constraints: -1 <= alpha_i <= 1 for all generators
        # This gives: -alpha_i <= 1 and alpha_i <= 1
        C = np.vstack([np.eye(n_gens), -np.eye(n_gens)])
        d = np.ones((2 * n_gens, 1))

        pred_lb = -np.ones((n_gens, 1))
        pred_ub = np.ones((n_gens, 1))

        return Star._trusted(V_star, C, d, pred_lb, pred_ub,
                             rounding_radius=self.rounding_radius, token=next_token())

    def to_image_zono(self, height: int, width: int, num_channels: int) -> 'ImageZono':
        """
        The same zonotope as an image zonotope, over the same arrays.

        Args:
            height: Image height
            width: Image width
            num_channels: Number of channels

        Returns:
            ImageZono object. The entries are read in the order
            (height, width, channel). Nothing is copied.

        Raises:
            ValueError: the sizes do not give the dimension of this zonotope.
        """
        # Inside the method: n2v.sets.image_zono imports this module.
        from n2v.sets.image_zono import ImageZono
        height, width, num_channels = ImageZono._checked_sizes(self.dim, height, width, num_channels)
        return ImageZono._trusted(
            self.c, self.V, height, width, num_channels,
            rounding_radius=self.rounding_radius.reshape(height, width, num_channels))

    def to_image_star(self, height: int, width: int, num_channels: int) -> 'ImageStar':
        """The same set as an image star. The entries are read in the order
        (height, width, channel)."""
        star = self.to_star()
        return star.to_image_star(height, width, num_channels)

    # ======================== Bounds and Range Methods ========================

    def get_box(self) -> 'Box':
        """
        The bounding box of the zonotope, as a Box. It is bounds(), so it
        holds the rounding radius: a box carries none.

        Returns:
            Box object
        """
        # Inside the method: n2v.sets.box imports this module.
        from n2v.sets.box import Box

        lb, ub = self.bounds()
        return Box(lb.reshape(-1, 1), ub.reshape(-1, 1))

    def bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every entry.

        The bounds are c_i -+ sum_j |V_ij|, rounded outward and moved
        outward by the rounding radius, so every point of the zonotope lies
        inside them, and every point of the exact set that the zonotope
        was computed for.

        Args:
            lp_solver: Not used. Every set type takes it; a zonotope solves no LP.

        Returns:
            (lb, ub): two new vectors of n entries.
        """
        return widened(*self._stored_bounds(), self.rounding_radius)

    def _stored_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds of the stored arrays, without the rounding radius: two
        new vectors of n entries."""
        # SOUNDNESS: the sums are round-to-nearest; move each bound outward by
        # a rigorous bound on its own rounding so the interval is an enclosure
        # (same computation as Star.estimate_ranges -- zonotope bounds feed
        # neuron classification).
        n_gens = self.V.shape[1]
        return outward_interval_bounds(self.c.reshape(-1), self.V,
                                       -np.ones(n_gens), np.ones(n_gens))

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The same as bounds(): the bounds of a zonotope need no LP."""
        return self.bounds()

    def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds of the stored arrays as two columns (n, 1): bounds()
        without the rounding radius. An older name, which the layer kernels
        read."""
        lb, ub = self._stored_bounds()
        return lb.reshape(-1, 1), ub.reshape(-1, 1)

    def get_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """The same as get_bounds(). An older name."""
        return self.get_bounds()

    def estimate_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """The same as get_bounds(). An older name."""
        return self.get_bounds()

    def get_range(self, index: int) -> Tuple[float, float]:
        """
        The bounds of one entry of the stored arrays, without the rounding
        radius. An older name.

        Args:
            index: Dimension index (0-based)

        Returns:
            Tuple of (lb, ub) for that dimension
        """
        if index < 0 or index >= self.dim:
            raise ValueError(f"Invalid index {index}, dimension is {self.dim}")

        # Outward-rounded, see bounds.
        n_gens = self.V.shape[1]
        lb, ub = outward_interval_bounds(self.c[index, 0], self.V[index, :],
                                         -np.ones(n_gens), np.ones(n_gens))
        return float(lb), float(ub)

    def is_empty(self, *, lp_solver: Optional[str] = None) -> bool:
        """False: a zonotope always holds its center.

        Args:
            lp_solver: Not used. Every set type takes it; a zonotope solves no LP.
        """
        return False

    def sample(self, n: int, *, seed: Optional[int] = None) -> np.ndarray:
        """
        Draw points of the zonotope.

        Each point is c + V a for coefficients a drawn uniformly from the
        cube [-1, 1]^m. The points are not uniform over the zonotope. The sum
        is computed in float64, so a point can miss the set by the rounding
        of that sum.

        Args:
            n: Number of points
            seed: Seed of the draw; the same seed gives the same points

        Returns:
            The points as rows, (n, dim).

        Raises:
            ValueError: n is negative.
        """
        if n < 0:
            raise ValueError(f"The number of points must not be negative, got {n}")
        a = np.random.default_rng(seed).uniform(-1.0, 1.0, size=(n, self.V.shape[1]))
        return self.c.reshape(1, -1) + a @ self.V.T

    def contains(self, points: np.ndarray, *, tol: float = 0.0,
                 lp_solver: Optional[str] = None) -> Union[bool, np.ndarray]:
        """
        Whether points lie in the zonotope (Star.contains on its star).

        A point of the zonotope is never rejected: False is answered only
        with a proof that the point is outside. A point outside is accepted
        when it is too close to the zonotope for a proof: within rounding
        for independent generators, within the accuracy of the LP solver
        otherwise. A point with a NaN or an infinite entry is not a member.

        Args:
            points: One point (dim entries, as a vector or a column), or
                several points as rows, (N, dim)
            tol: How far outside a point may lie in an entry and still be
                accepted; 0 by default
            lp_solver: The LP solver (None is the one set with
                n2v.set_lp_solver)

        Returns:
            A bool for one point; an array of N bools for N rows.

        Raises:
            ValueError: the points do not have dim entries each, or tol is
                negative, infinite or NaN.
            LPFailure: no solve decided a point.
        """
        rows, one_point = points_as_rows(points, self.dim, "zonotope")
        inside = self.to_star().contains(rows, tol=tol, lp_solver=lp_solver)
        return bool(inside[0]) if one_point else inside

    def get_interval_hull(self) -> 'Zono':
        """
        Get interval hull (axis-aligned zonotope).

        Returns:
            Zono with dim generators (axis-aligned)
        """
        box = self.get_box()
        return box.to_zono()

    def get_vertices(self) -> np.ndarray:
        """
        The points c + V a for every a with entries -1 and 1.

        Every vertex of the zonotope is among them; with more generators than
        dimensions most of them are inside points.

        Warning: Exponential in number of generators (2^m points).

        Returns:
            Array where each column is one of the points, (dim, 2^m)

        Raises:
            ValueError: the zonotope has more than 20 generators.
        """
        n_gens = self.V.shape[1]
        n_vertices = 2 ** n_gens

        if n_gens > 20:
            raise ValueError(
                f"Too many generators ({n_gens}) for vertex enumeration. "
                f"This would create 2^{n_gens} = {n_vertices} points."
            )

        vertices = np.zeros((self.dim, n_vertices))

        for i in range(n_vertices):
            # Convert i to binary: 0 -> -1, 1 -> +1
            binary = np.array([(i >> j) & 1 for j in range(n_gens)])
            alpha = (2 * binary - 1).reshape(-1, 1)  # Map {0, 1} to {-1, +1}, column vector

            # Compute vertex: c is (dim, 1), V @ alpha is (dim, 1)
            vertices[:, i] = (self.c + self.V @ alpha).flatten()

        return vertices
