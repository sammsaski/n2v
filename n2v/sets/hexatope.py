"""
The Hexatope: the image, under an affine map, of a set cut out by
difference rows.

A Hexatope is {c + G x : x in K}, where the kernel K is the set of x in R^p
that satisfy rows of three forms: x_i - x_j <= b, x_i <= b and -x_i <= b
(n2v.sets._constraints.DifferenceConstraintSystem). The rows may leave a
variable unbounded.

Reference: Bak et al., "The hexatope and octatope abstract domains for
neural network verification", Formal Methods in System Design 64 (2024).
"""

from typing import Optional, Tuple, Union

import numpy as np

from n2v.sets._constraints import (DifferenceConstraint, DifferenceConstraintSystem,
                                   affine_image, asks_for_flow, box_parts, checked_index,
                                   checked_parts, cut_system, flow_ranges, flow_value,
                                   interval_bounds, kernel_rows, kernel_star)
from n2v.sets._membership import points_as_rows
from n2v.sets._rounding import widened
from n2v.sets.base import ReachableSet
from n2v.sets.box import Box
from n2v.sets.star import Star

__all__ = ['Hexatope', 'DifferenceConstraintSystem', 'DifferenceConstraint']


class Hexatope(ReachableSet):
    """
    Hexatope class.

    A Hexatope is defined by:
        H = {c + G x | x satisfies the rows of dcs}
    where c is the center, G = [g1, g2, ..., gp] are generators, and every
    row of dcs is x_i - x_j <= b, x_i <= b or -x_i <= b.

    Attributes:
        center: Center, a vector of n entries
        generators: Generator matrix (n, p), one column per variable
        dcs: The rows over the p variables (a DifferenceConstraintSystem).
            The set owns it: a row is added by cutting the set
            (intersect_half_space), not by writing to dcs
        dim: Dimension of the Hexatope, n
        shape: The shape of one point, (n,)
        rounding_radius: One number per entry: how far rounding in the
            operations behind this set may have moved a point (0 for a set
            built by the public constructor)
    """

    def __init__(self, center: np.ndarray, generators: np.ndarray,
                 dcs: DifferenceConstraintSystem):
        """
        Build a Hexatope from the caller's arrays and rows.

        The arrays are checked and stored as float64 copies, and the rows
        are copied, so the Hexatope does not change when the caller changes
        one of them afterwards. Its rounding radius is zero.

        Args:
            center: Center vector (n,) or (n, 1)
            generators: Generator matrix (n, p); one-dimensional data is
                read as one column
            dcs: The rows, over p variables

        Raises:
            TypeError: an array cannot be read as numbers, or dcs is not a
                DifferenceConstraintSystem.
            ValueError: an array holds NaN or an infinite entry, or the
                shapes do not fit each other.
        """
        center, generators = checked_parts("Hexatope", center, generators, dcs,
                                           DifferenceConstraintSystem)
        self._store(center, generators, dcs.copy(), rounding_radius=np.zeros(center.shape[0]))

    @classmethod
    def _trusted(cls, center: np.ndarray, generators: np.ndarray,
                 dcs: DifferenceConstraintSystem, *, rounding_radius: np.ndarray,
                 variable_box: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> 'Hexatope':
        """A Hexatope over these very arrays and rows: no check and no copy.

        For library code whose arrays are its own, float64 and finite:
        center a vector of n entries, generators (n, p), dcs over p
        variables and written to by no one afterwards. The rounding radius
        (n entries) is required, so that no caller drops it. A caller that
        keeps the rows of another Hexatope hands on its box of the
        variables; without one it is computed from the rows.
        """
        hexatope = object.__new__(cls)
        hexatope._store(center, generators, dcs, rounding_radius=rounding_radius,
                        variable_box=variable_box)
        return hexatope

    def _store(self, center: np.ndarray, generators: np.ndarray,
               dcs: DifferenceConstraintSystem, *, rounding_radius: np.ndarray,
               variable_box: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> None:
        """Set every attribute of a Hexatope. Both constructors end here."""
        self._center = center
        self._generators = generators
        self.dcs = dcs
        self.rounding_radius = rounding_radius
        # The bounds of each variable that the rows imply, rounded outward:
        # nearly every operation reads them, so they are computed once.
        self._variable_box = dcs.variable_bounds() if variable_box is None else variable_box

    @property
    def center(self) -> np.ndarray:
        """The center, a vector of n entries."""
        return self._center

    @property
    def generators(self) -> np.ndarray:
        """The generators, (n, p)."""
        return self._generators

    @property
    def dim(self) -> int:
        """The dimension of the Hexatope: the number of entries of a point."""
        return self._center.shape[0]

    @property
    def nVar(self) -> int:
        """The number of variables. An older name of num_generators, which
        the layer kernels read."""
        return self._generators.shape[1]

    def __repr__(self) -> str:
        """Return string representation of the Hexatope."""
        return (f"Hexatope(dim={self.dim}, nVar={self.nVar}, "
                f"nConstraints={len(self.dcs.constraints)})")

    @classmethod
    def from_bounds(cls, lb: np.ndarray, ub: np.ndarray) -> 'Hexatope':
        """
        Create a Hexatope from axis-aligned box bounds.

        Args:
            lb: Lower bounds (n,) or (n, 1)
            ub: Upper bounds (n,) or (n, 1)

        Returns:
            Hexatope with center (lb+ub)/2, one generator per dimension and
            every variable in [-1, 1]. The half-widths are rounded outward,
            so the Hexatope contains the box exactly.

        Raises:
            ValueError: the bounds differ in size, a bound holds NaN or is
                infinite, or a lower bound lies above its upper bound.
        """
        center, half_widths = box_parts(lb, ub)
        dcs = DifferenceConstraintSystem(center.shape[0])
        for i in range(center.shape[0]):
            dcs.add_constraint(i, None, 1.0)
            dcs.add_constraint(None, i, 1.0)
        return cls._trusted(center, np.diag(half_widths), dcs,
                            rounding_radius=np.zeros(center.shape[0]))

    # ======================== Geometric Operations ========================

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'Hexatope':
        """
        The image of the Hexatope under x -> W x + b.

        The new center W c + b and the new generators W G are computed in
        float64. The rounding of that computation is bounded and added to
        the rounding radius (n2v.sets._rounding), so the result with its
        radius holds the exact image. The rows are unchanged and shared with
        this Hexatope.

        Args:
            W: Mapping matrix (m, dim), or one row of dim entries
            b: Mapping vector with one entry per row of W, optional

        Returns:
            New Hexatope of dimension m

        Raises:
            ValueError: W is not a matrix with dim columns, b does not have
                one entry per row of W, W or b holds NaN or an infinite
                entry, or an entry of the image overflows.
        """
        center, generators, radius = affine_image(
            "Hexatope", self._center, self._generators, self._variable_box, self.rounding_radius, W, b)
        return Hexatope._trusted(center, generators, self.dcs, rounding_radius=radius,
                                 variable_box=self._variable_box)

    def intersect_half_space(self, H: np.ndarray, g: np.ndarray, *,
                             lp_solver: Optional[str] = None) -> 'Hexatope':
        """
        A Hexatope that holds every point of this one that satisfies
        H y <= g.

        The rows are written over the variables, (H G) x <= g - H c, and
        rounded outward. A row that is a difference row up to its scale (one
        variable, or two with coefficients of exactly equal size and
        opposite sign) is added as it is, and the result is the cut set. Any
        other row is no difference row: the result is then the tightest
        Hexatope around the cut set that the certified LP layer gives
        (n2v.sets._constraints.cut_system), which is larger than the cut
        set. A Hexatope with a rounding radius r is cut by H y <= g + |H| r.

        Args:
            H: Half-space matrix, (rows, dim), or one row of dim entries
            g: Half-space vector, one entry per row
            lp_solver: The LP solver (None is the one set with
                n2v.set_lp_solver)

        Returns:
            New Hexatope; the center and the generators are shared with
            this one.

        Raises:
            ValueError: H does not have dim columns, or g does not have one
                entry per row of H.
        """
        rows, bounds = kernel_rows(self._center, self._generators, self._variable_box,
                                   self.rounding_radius, H, g)
        return Hexatope._trusted(self._center, self._generators,
                                 cut_system(self.dcs, rows, bounds, lp_solver),
                                 rounding_radius=self.rounding_radius)

    # ======================== Conversion Methods ========================

    def to_star(self) -> Star:
        """
        The same set as a star; the rounding radius is kept.

        Returns:
            Star whose rows are the rows of dcs. Its predicate box holds the
            bounds of each variable that the rows imply, and is infinite
            where they leave a variable unbounded.
        """
        return kernel_star(self._center, self._generators, self.dcs, self._variable_box,
                           self.rounding_radius)

    def _stored_star(self) -> Star:
        """The star of the stored arrays, with no rounding radius."""
        return kernel_star(self._center, self._generators, self.dcs, self._variable_box,
                           np.zeros(self.dim))

    def get_box(self, *, lp_solver: Optional[str] = None) -> Box:
        """
        The bounding box of the Hexatope, as a Box. It is bounds(), so it
        holds the rounding radius: a box carries none.

        Args:
            lp_solver: The LP solver (None is the one set with
                n2v.set_lp_solver)

        Returns:
            Box object
        """
        lb, ub = self.bounds(lp_solver=lp_solver)
        return Box(lb.reshape(-1, 1), ub.reshape(-1, 1))

    # ======================== Bounds and Range Methods ========================

    def bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every entry, by LP.

        The bounds are those of the star of the set (Star.bounds): each is
        the optimum of the entry over the rows as the certified LP layer
        returns it, on the outward side, and moved outward by the rounding
        radius. So every point of the Hexatope lies inside the bounds, and
        every point of the exact set that the Hexatope was computed for. An
        entry that depends on an unbounded variable can have an infinite
        bound.

        Args:
            lp_solver: The LP solver (None is the one set with
                n2v.set_lp_solver)

        Returns:
            (lb, ub): two new vectors of n entries.
        """
        return self.to_star().bounds(lp_solver=lp_solver)

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        A lower and an upper bound of every entry without an LP.

        Every variable is taken over the bounds that the rows imply for it
        alone, so the estimate is wider than bounds() where rows tie two
        variables together. It is rounded outward and moved outward by the
        rounding radius, and it is infinite where an entry depends on a
        variable that the rows leave unbounded.

        Returns:
            (lb, ub): two new vectors of n entries.
        """
        return widened(*interval_bounds(self._center, self._generators, self._variable_box),
                       self.rounding_radius)

    def is_empty(self, *, lp_solver: Optional[str] = None) -> bool:
        """
        Whether the Hexatope is proven to have no point.

        True is a proof: a row that no point satisfies, or a cycle of rows
        whose bounds add up, in exact arithmetic, to less than 0. A cycle
        whose cost is within rounding of 0 can be missed, and the answer is
        then False.

        Args:
            lp_solver: Not used. Every set type takes it; the rows of a
                Hexatope are decided on their graph.
        """
        return not self.dcs.is_feasible()

    def contains(self, points: np.ndarray, *, tol: float = 0.0,
                 lp_solver: Optional[str] = None) -> Union[bool, np.ndarray]:
        """
        Whether points lie in the Hexatope (Star.contains on its star).

        A point of the Hexatope is never rejected: False is answered only
        with a proof that the point is outside. A point outside is accepted
        when it is too close to the set for a proof: within rounding for
        independent generators, within the accuracy of the LP solver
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
        rows, one_point = points_as_rows(points, self.dim, "Hexatope")
        inside = self.to_star().contains(rows, tol=tol, lp_solver=lp_solver)
        return bool(inside[0]) if one_point else inside

    def sample(self, n: int, *, seed: Optional[int] = None) -> np.ndarray:
        """
        Draw up to n points of the Hexatope (Star.sample on its star).

        Variable points are drawn uniformly from the box of the variables
        and kept where they satisfy every row, so a Hexatope whose rows
        leave little of that box returns fewer than n points, or none. The
        points are not uniform over the Hexatope. A point c + G x is
        computed in float64, so it can miss the set by the rounding of that
        sum.

        Args:
            n: Number of points at most
            seed: Seed of the draw; the same seed gives the same points

        Returns:
            The points as rows, (k, dim) with k <= n.

        Raises:
            ValueError: n is negative, or the rows leave a variable
                unbounded.
        """
        return self.to_star().sample(n, seed=seed)

    # ======================== Range queries with a choice of solver ========================
    #
    # These three answer for the stored arrays, without the rounding radius.
    # With solver='lp' the answer comes from the certified LP layer, as in
    # bounds(). With solver='mcf' it comes from the minimum-cost flow on the
    # graph of the rows (n2v.sets._constraints.flow_optimum), which is
    # experimental and not certified: a value can lie inside the exact range
    # or beyond it, and the solve can fail to end. No proof takes a bound
    # from 'mcf'.

    def optimize_linear(self, objective: np.ndarray, maximize: bool = True,
                        solver: Optional[str] = None) -> Optional[float]:
        """
        The largest, or the smallest, value of objective . y over the stored
        set.

        Args:
            objective: One coefficient per entry of the set
            maximize: True for the largest value, False for the smallest
            solver: 'lp' or 'mcf' (see the note above)

        Returns:
            With 'lp', a bound on the outward side of the optimum (infinite
            where no finite bound is proven). With 'mcf', the value of the
            flow, or None where the flow problem has no answer.

        Raises:
            ValueError: `solver` is neither 'lp' nor 'mcf', or the objective
                does not have dim entries.
        """
        use_flow = asks_for_flow(solver)
        objective = np.asarray(objective, dtype=np.float64).reshape(-1)
        if objective.shape[0] != self.dim:
            raise ValueError(f"Objective size {objective.shape[0]} != dim {self.dim}")
        if use_flow:
            return flow_value(self.dcs, objective @ self._generators,
                              float(objective @ self._center), maximize)
        low, high = self._stored_star().affine_map(objective).bounds()
        return float(high[0] if maximize else low[0])

    def get_range(self, index: int, solver: str) -> Tuple[Optional[float], Optional[float]]:
        """
        The range of one entry of the stored set.

        Args:
            index: Dimension index (0-based)
            solver: 'lp' or 'mcf' (see the note above)

        Returns:
            (min, max). With 'mcf' both are None where the flow problem has
            no answer for one of them.

        Raises:
            ValueError: `solver` is neither 'lp' nor 'mcf', or the index is
                out of range.
        """
        use_flow = asks_for_flow(solver)
        index = checked_index(index, self.dim)
        entry = np.zeros(self.dim)
        entry[index] = 1.0
        if not use_flow:
            low, high = self._stored_star().affine_map(entry).bounds()
            return float(low[0]), float(high[0])
        low = self.optimize_linear(entry, maximize=False, solver=solver)
        high = self.optimize_linear(entry, maximize=True, solver=solver)
        if low is None or high is None:
            return None, None
        return low, high

    def get_ranges(self, solver: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        The range of every entry of the stored set.

        With 'mcf', an entry for which the flow has no answer, an infinite
        one, or a lower end above the upper end is answered by 'lp'.

        Args:
            solver: 'lp' or 'mcf' (see the note above)

        Returns:
            (lb, ub): two columns (n, 1).

        Raises:
            ValueError: `solver` is neither 'lp' nor 'mcf'.
        """
        use_flow = asks_for_flow(solver)
        lb, ub = self._stored_star().bounds()
        if use_flow:
            lb, ub = flow_ranges(self._center, self._generators, self.dcs, (lb, ub))
        return lb.reshape(-1, 1), ub.reshape(-1, 1)

    # ======================== Older names ========================

    def get_bounds(self, solver: str) -> Tuple[np.ndarray, np.ndarray]:
        """The same as get_ranges(solver). An older name."""
        return self.get_ranges(solver)

    def estimate_range(self, index: int) -> Tuple[float, float]:
        """
        The interval estimate of one entry of the stored arrays:
        estimate_bounds() without the rounding radius. An older name.

        Raises:
            ValueError: the index is out of range.
        """
        index = checked_index(index, self.dim)
        lb, ub = interval_bounds(self._center[index:index + 1], self._generators[index:index + 1],
                                 self._variable_box)
        return float(lb[0]), float(ub[0])

    def estimate_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """The interval estimate of the stored arrays as two columns (n, 1):
        estimate_bounds() without the rounding radius. An older name, which
        the layer kernels read."""
        lb, ub = interval_bounds(self._center, self._generators, self._variable_box)
        return lb.reshape(-1, 1), ub.reshape(-1, 1)

    def is_empty_set(self) -> bool:
        """The same as is_empty(). An older name."""
        return self.is_empty()
