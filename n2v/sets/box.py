"""
The box: an axis-aligned set given by a lower and an upper bound per entry.
"""

from typing import List, Optional, Tuple, Union

import numpy as np

from n2v.sets._membership import points_as_rows
from n2v.sets.base import (ReachableSet, affine_operands, float64_copy,
                           is_probabilistic, refuse_unordered_bounds)
from n2v.sets.star import Star
from n2v.sets.volume import VolumeEstimate, box_volume
from n2v.sets.zono import Zono
from n2v.utils.ns_certificate import (_add_dir, outward_center_radius,
                                     outward_interval_bounds)


def _refuse_operand(other, operation: str, takes: str = "a Box") -> None:
    """Refuse an operand of Box.`operation` that is no Box.

    Raises:
        NotImplementedError: `other` is a sound set of another type.
        TypeError: `other` is a probabilistic set, or no set.
    """
    name = type(other).__name__
    if isinstance(other, ReachableSet):
        raise NotImplementedError(f"Box.{operation} takes {takes}, not a {name}")
    if is_probabilistic(other):
        raise TypeError(
            f"Box.{operation} takes {takes}, got the probabilistic set {name}: the result of a "
            f"Box operation is a sound set, and a probabilistic set may miss outputs")
    raise TypeError(f"Box.{operation} takes {takes}, got {name}")


class Box(ReachableSet):
    """
    The box B = {x | lb <= x <= ub}.

    A bound may be infinite: an entry may be unbounded on a side. A box
    always holds at least one point, because the constructor refuses a lower
    bound above its upper bound. Its arithmetic rounds the bounds outward,
    so a box carries no rounding radius.

    Attributes:
        lb: Lower bounds, a column (n, 1)
        ub: Upper bounds, a column (n, 1)
        dim: The number of entries n
        shape: The shape of one point, (n,)
        center: The center, a vector of n entries
        generators: The generators of the box as a zonotope, one column per
            entry whose two bounds differ
    """

    def __init__(self, lb: np.ndarray, ub: np.ndarray):
        """
        Build a box from the caller's bounds.

        The bounds are checked and stored as float64 copies, so the box does
        not change when the caller changes an array afterwards.

        Args:
            lb: Lower bounds: n entries as a vector or a column, or one number
            ub: Upper bounds, in the same form

        Raises:
            TypeError: a bound cannot be read as numbers.
            ValueError: the bounds are not two vectors of one length, a bound
                holds NaN, a lower bound lies above its upper bound, a lower
                bound is +inf or an upper bound is -inf.
        """
        lb = self._column("lb", lb)
        ub = self._column("ub", ub)
        if lb.shape[0] != ub.shape[0]:
            raise ValueError("Lower and upper bounds must have same dimension")
        refuse_unordered_bounds(lb, ub)
        self._store(lb, ub)

    @classmethod
    def from_bounds(cls, lb: np.ndarray, ub: np.ndarray) -> 'Box':
        """The box [lb, ub]: Box(lb, ub) under the name every set type has."""
        return cls(lb, ub)

    @staticmethod
    def _column(name: str, bound) -> np.ndarray:
        """`bound` as a float64 column of its own; one number is a box of dimension 1."""
        bound = float64_copy(name, bound)
        if bound.ndim <= 1:
            return bound.reshape(-1, 1)
        if bound.ndim != 2 or bound.shape[1] != 1:
            raise ValueError("Lower and upper bounds must be column vectors")
        return bound

    @classmethod
    def _trusted(cls, lb: np.ndarray, ub: np.ndarray) -> 'Box':
        """A box over these very arrays: no check and no copy.

        For library code whose bounds are its own float64 columns (n, 1)
        with no NaN and no lower bound above its upper bound.
        """
        box = object.__new__(cls)
        box._store(lb, ub)
        return box

    def _store(self, lb: np.ndarray, ub: np.ndarray) -> None:
        """Set every attribute of a box. Both constructors end here."""
        self.lb = lb
        self.ub = ub
        self.dim = lb.shape[0]

    @property
    def shape(self) -> Tuple[int, ...]:
        """The shape of one point of the box, (n,)."""
        return (self.dim,)

    def _center_and_radius(self) -> Tuple[np.ndarray, np.ndarray]:
        """The center and the half-widths, two vectors of n entries.

        The half-widths are rounded outward, so [c - r, c + r] contains
        [lb, ub] exactly. An entry with an infinite bound gets center 0 and
        an infinite half-width (see outward_center_radius).
        """
        center, radius = outward_center_radius(self.lb, self.ub)
        return center.reshape(-1), radius.reshape(-1)

    @property
    def center(self) -> np.ndarray:
        """The center of the box, a vector of n entries (computed on each read)."""
        return self._center_and_radius()[0]

    @property
    def generators(self) -> np.ndarray:
        """The generators of the box as a zonotope, (n, k): one column per
        entry whose half-width is not zero, holding that half-width (computed
        on each read)."""
        radius = self._center_and_radius()[1]
        wide = np.flatnonzero(radius)
        generators = np.zeros((self.dim, wide.size))
        generators[wide, np.arange(wide.size)] = radius[wide]
        return generators

    def _is_bounded(self) -> bool:
        """Whether every bound is finite."""
        return bool(np.isfinite(self.lb).all() and np.isfinite(self.ub).all())

    def __repr__(self) -> str:
        if self.dim == 0:
            return "Box(dim=0)"
        return f"Box(dim={self.dim}, lb_range=[{self.lb.min():.3f}, {self.lb.max():.3f}], " \
               f"ub_range=[{self.ub.min():.3f}, {self.ub.max():.3f}])"

    # ======================== Partitioning Methods ========================

    def single_partition(self, part_id: int, part_num: int) -> List['Box']:
        """
        Cut one entry of the box into parts of equal width.

        Args:
            part_id: Index of the entry to cut (0-based)
            part_num: Number of parts

        Returns:
            The parts, in order along the entry. Their union is the box and
            neighbors share their cut point.

        Raises:
            ValueError: no such entry, fewer than one part, or more than one
                part of an entry with an infinite bound.
        """
        if part_id < 0 or part_id >= self.dim:
            raise ValueError(f"Invalid partition index: {part_id}")
        if part_num < 1:
            raise ValueError("Number of partitions must be >= 1")

        if part_num == 1:
            return [self]

        lo, hi = self.lb[part_id, 0], self.ub[part_id, 0]
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError(
                f"Entry {part_id} of the box has an infinite bound, so it has "
                f"no parts of equal width"
            )
        interval = (hi - lo) / part_num
        # Cut points in round-to-nearest, shared by adjacent pieces so there
        # are no gaps; the outer ends are the box's own bounds, since
        # lb + part_num * interval can land an ulp below ub.
        cuts = np.clip(lo + np.arange(part_num + 1) * interval, lo, hi)
        cuts[0], cuts[-1] = lo, hi

        boxes = []
        for i in range(part_num):
            new_lb = self.lb.copy()
            new_ub = self.ub.copy()
            new_lb[part_id] = cuts[i]
            new_ub[part_id] = cuts[i + 1]
            boxes.append(Box(new_lb, new_ub))

        return boxes

    def partition(self, part_indexes: List[int], part_numbers: List[int]) -> List['Box']:
        """
        Cut several entries of the box into parts of equal width.

        Args:
            part_indexes: Indices of the entries to cut
            part_numbers: Number of parts for each of them

        Returns:
            The boxes of the grid (one per combination of parts)
        """
        if len(part_indexes) != len(part_numbers):
            raise ValueError("part_indexes and part_numbers must have same length")

        boxes = [self]

        for idx, num in zip(part_indexes, part_numbers):
            new_boxes = []
            for box in boxes:
                new_boxes.extend(box.single_partition(idx, num))
            boxes = new_boxes

        return boxes

    # ======================== Transformation Methods ========================

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'Box':
        """
        The smallest box around the image of this box under x -> W x + b.

        Each output bound is b_i + sum_j min/max(W_ij lb_j, W_ij ub_j),
        rounded outward (outward_interval_bounds), so the result contains the
        exact image of the box. The image itself is a box only when W has one
        nonzero entry per row.

        Args:
            W: Mapping matrix (m, n), or one row of n entries
            b: Mapping vector (m,) or (m, 1), optional

        Returns:
            New Box object

        Raises:
            ValueError: W is not a matrix with n columns, b does not have one
                entry per row of W, or W or b holds NaN.
        """
        W, b = affine_operands(W, b, self.dim)
        center = np.zeros(W.shape[0]) if b is None else b
        new_lb, new_ub = outward_interval_bounds(
            center, W, self.lb.reshape(-1), self.ub.reshape(-1))
        return Box(new_lb.reshape(-1, 1), new_ub.reshape(-1, 1))

    # ======================== Conversion Methods ========================

    def to_zono(self) -> 'Zono':
        """The box as a zonotope: center + generators alpha, alpha in [-1, 1].

        The half-widths are rounded outward, so the zonotope contains the
        box, and is larger by at most one unit in the last place per side.

        Raises:
            ValueError: the box has an infinite bound (a zonotope has no
                infinite generator).
        """
        if not self._is_bounded():
            raise ValueError(
                "A box with an infinite bound has no zonotope form: a zonotope "
                "has no infinite generator")
        return Zono(self.center, self.generators)

    def to_star(self) -> 'Star':
        """The box as a star over variables in [-1, 1].

        The star is in NORMALISED coordinates (``c + rad * alpha``,
        ``alpha in [-1, 1]``); reconstructing a corner from ``alpha = +-1``
        reproduces the original bound only to 1 ulp. The exact float64
        bounds are attached so witness code can snap a point back into the
        user's box before it is emitted (a zero-tolerance replay rejects a
        witness 1 ulp outside the box).

        Raises:
            ValueError: the box has an infinite bound (the generator of that
                entry would be infinite).
        """
        if not self._is_bounded():
            raise ValueError(
                "A box with an infinite bound has no star over variables in "
                "[-1, 1]: the generator of that entry would be infinite")
        S = self.to_zono().to_star()
        S._raw_lb = np.asarray(self.lb, dtype=np.float64).reshape(-1).copy()
        S._raw_ub = np.asarray(self.ub, dtype=np.float64).reshape(-1).copy()
        return S

    def volume(self, *, method: Optional[str] = None, n_samples: int = 100_000, seed: int = 0,
               confidence: float = 0.99, lp_solver: Optional[str] = None) -> VolumeEstimate:
        """The volume of the box: the product of its widths, exact
        (n2v.sets.volume.box_volume).

        A box with an entry of width 0 has volume 0. Any other box with an
        infinite bound has an infinite volume. method='mc' asks for the
        sampled estimate that every set type offers (ReachableSet.volume);
        the other options belong to it.
        """
        if method == 'mc':
            return super().volume(method=method, n_samples=n_samples, seed=seed,
                                  confidence=confidence, lp_solver=lp_solver)
        if method not in (None, 'exact'):
            raise ValueError(f"method must be 'exact', 'mc' or None, got {method!r}")
        return box_volume(self.lb, self.ub)

    # ======================== Sampling Methods ========================

    def sample(self, n: int, *, seed: Optional[int] = None) -> np.ndarray:
        """
        Draw points of the box, uniformly at random.

        Args:
            n: Number of points
            seed: Seed of the draw; the same seed gives the same points

        Returns:
            The points as rows, (n, dim). Every one lies in the box.

        Raises:
            ValueError: n is negative, or the box has an infinite bound (it
                has no uniform distribution).
        """
        if n < 0:
            raise ValueError(f"The number of points must not be negative, got {n}")
        if not self._is_bounded():
            raise ValueError(
                "A box with an infinite bound has no uniform distribution to draw from")
        lb, ub = self.lb.reshape(-1), self.ub.reshape(-1)
        r = np.random.default_rng(seed).random((n, self.dim))
        # A weighted mean of the two ends does not overflow where ub - lb
        # would; the clip takes back the last rounding.
        return np.clip(lb * (1.0 - r) + ub * r, lb, ub)

    # ======================== Getter Methods ========================

    def bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every entry.

        Args:
            lp_solver: Not used. Every set type takes it; a box solves no LP.

        Returns:
            (lb, ub): two new vectors of n entries, exact for a box.
        """
        return self.lb.reshape(-1).copy(), self.ub.reshape(-1).copy()

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The same as bounds(): the bounds of a box need no estimate."""
        return self.bounds()

    def get_range(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds as two new columns (n, 1). An older name of bounds()."""
        return self.lb.copy(), self.ub.copy()

    def estimate_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds as two new columns (n, 1). An older name of estimate_bounds()."""
        return self.lb.copy(), self.ub.copy()

    def get_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds as two new columns (n, 1). An older name of bounds()."""
        return self.lb.copy(), self.ub.copy()

    def is_empty(self, *, lp_solver: Optional[str] = None) -> bool:
        """False: a box always holds a point (see the class docstring).

        Args:
            lp_solver: Not used. Every set type takes it; a box solves no LP.
        """
        return False

    def get_vertices(self) -> np.ndarray:
        """
        Get all vertices of the box.

        Returns:
            Array where each column is a vertex (dim, 2^dim)
        """
        # Generate all 2^dim vertices using binary enumeration
        n_vertices = 2 ** self.dim
        vertices = np.zeros((self.dim, n_vertices))

        for i in range(n_vertices):
            # Convert i to binary and use as selector for lb/ub
            binary = [(i >> j) & 1 for j in range(self.dim)]
            for j in range(self.dim):
                vertices[j, i] = self.ub.flat[j] if binary[j] else self.lb.flat[j]

        # Remove duplicate vertices
        vertices = np.unique(vertices, axis=1)

        return vertices

    # ======================== Set Operations ========================

    def _checked_operand(self, other, operation: str) -> 'Box':
        """`other`, once it is known to be a box of this dimension.

        Raises:
            NotImplementedError: `other` is a sound set of another type.
            TypeError: `other` is a probabilistic set, or no set.
            ValueError: `other` is a box of another dimension.
        """
        if not isinstance(other, Box):
            _refuse_operand(other, operation)
        if self.dim != other.dim:
            raise ValueError(
                f"Dimension mismatch: self has dim {self.dim}, other has dim {other.dim}"
            )
        return other

    def minkowski_sum(self, other: 'Box') -> 'Box':
        """
        Compute the Minkowski sum of two boxes.

        The Minkowski sum of two boxes is a box with bounds:
            new_lb = self.lb + other.lb
            new_ub = self.ub + other.ub

        Args:
            other: Another Box of the same dimension

        Returns:
            New Box representing the Minkowski sum

        Raises:
            ValueError: If dimensions don't match
            NotImplementedError: If other is a set of another type
        """
        other = self._checked_operand(other, "minkowski_sum")
        # Rounded outward: the sum contains every x + y.
        new_lb = _add_dir(self.lb, other.lb, -1.0)
        new_ub = _add_dir(self.ub, other.ub, 1.0)

        return Box(new_lb, new_ub)

    def convex_hull(self, other: 'Box') -> 'Box':
        """
        Compute the smallest box that contains both boxes.

        It encloses their convex hull, which is a box only in special cases.

        Args:
            other: Another Box of the same dimension

        Returns:
            New Box containing both boxes

        Raises:
            ValueError: If dimensions don't match
            NotImplementedError: If other is a set of another type
        """
        other = self._checked_operand(other, "convex_hull")
        hull_lb = np.minimum(self.lb, other.lb)
        hull_ub = np.maximum(self.ub, other.ub)

        return Box(hull_lb, hull_ub)

    def contains(self, points: np.ndarray, *, tol: float = 0.0) -> Union[bool, np.ndarray]:
        """
        Whether points lie in the box.

        A point of the box is never rejected. A point outside is accepted
        only when no entry is farther than `tol` from the box. A point with
        NaN is not a member.

        Args:
            points: One point (n entries, as a vector or a column), or
                several points as rows, (N, n)
            tol: How far outside a point may lie and still be accepted;
                0 by default

        Returns:
            A bool for one point; an array of N bools for N rows.

        Raises:
            ValueError: the points do not have n entries each, or tol is
                negative, infinite or NaN.
        """
        if not 0 <= tol < np.inf:
            raise ValueError(f"tol must be a finite number that is not negative, got {tol!r}")
        rows, one_point = points_as_rows(points, self.dim, "box")
        lb, ub = self.lb.reshape(-1), self.ub.reshape(-1)
        if tol > 0:
            # Rounded toward the box, so the accepted region is not wider than tol.
            lb, ub = _add_dir(lb, -tol, 1.0), _add_dir(ub, tol, -1.0)
        inside = np.all((rows >= lb) & (rows <= ub), axis=1)
        return bool(inside[0]) if one_point else inside

    def intersect(self, other: 'Box') -> Optional['Box']:
        """
        Compute the intersection of two boxes.

        Args:
            other: Another Box of the same dimension

        Returns:
            New Box representing the intersection, or None if boxes don't intersect

        Raises:
            ValueError: If dimensions don't match
            NotImplementedError: If other is a set of another type
        """
        other = self._checked_operand(other, "intersect")
        new_lb = np.maximum(self.lb, other.lb)
        new_ub = np.minimum(self.ub, other.ub)

        # Check if intersection is empty
        if np.any(new_lb > new_ub):
            return None

        return Box(new_lb, new_ub)

    def union(self, other: 'Box') -> 'Box':
        """
        Compute the union of two boxes (over-approximation).

        Since the exact union of two boxes is not necessarily a box,
        this returns the smallest box containing both (same as convex_hull).

        Args:
            other: Another Box of the same dimension

        Returns:
            New Box representing the bounding box of the union

        Raises:
            ValueError: If dimensions don't match
            NotImplementedError: If other is a set of another type
        """
        return self.convex_hull(self._checked_operand(other, "union"))

    # ======================== Static Methods ========================

    @staticmethod
    def box_hull(boxes: List['Box']) -> 'Box':
        """
        Compute bounding box that contains all input boxes.

        Args:
            boxes: List of Box objects of one dimension

        Returns:
            Single Box containing all input boxes

        Raises:
            ValueError: If the list is empty or the dimensions differ
            NotImplementedError: If a member is a sound set of another type
            TypeError: If a member is a probabilistic set, or no set
        """
        if not boxes:
            raise ValueError("Cannot compute hull of empty box list")
        if not isinstance(boxes[0], Box):
            _refuse_operand(boxes[0], "box_hull", takes="boxes")
        for box in boxes[1:]:
            boxes[0]._checked_operand(box, "box_hull")

        all_lb = np.hstack([box.lb for box in boxes])
        all_ub = np.hstack([box.ub for box in boxes])

        hull_lb = np.min(all_lb, axis=1, keepdims=True)
        hull_ub = np.max(all_ub, axis=1, keepdims=True)

        return Box(hull_lb, hull_ub)
