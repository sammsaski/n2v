"""
The graph star: a star whose points are node feature matrices.

A graph star holds a set of matrices X of shape (num_nodes, num_features),
one row of features per node of a graph:

    X = V[:, :, 0] + sum_j a_j V[:, :, j + 1],   C a <= d,   predicate_lb <= a <= predicate_ub

The predicate variables a are shared by all nodes and features. The set can
carry the graph it lives on, so that a layer finds it there: an adjacency
matrix, or an edge list with edge features over the same predicate
variables.

Translated from NNV's MATLAB GraphStar.m.
"""

import copy
from typing import Optional, Tuple, Union

import numpy as np

from n2v._budget import check_time
from n2v.sets._rounding import (AffineMapRounding, radius_after_linear_map, radius_after_scaling,
                                radius_after_sum)
from n2v.sets.base import ReachableSet, float64_copy, refuse_unordered_bounds
from n2v.sets.star import Star

from n2v.utils.ns_certificate import outward_center_radius
from n2v.utils.predicate_cone import box_rows, select, with_owners_of


class GraphStar(ReachableSet):
    """
    A star whose points are node feature matrices, (num_nodes, num_features).

    Representation::

        X(n, f) = V[n, f, 0] + sum_{j=1}^{num_generators} a_j * V[n, f, j]
        subject to: C * a <= d
                    predicate_lb <= a <= predicate_ub

    The flat view (to_star) reads the entries in row-major order, node by
    node and feature by feature within a node.

    Attributes:
        V: Basis tensor (num_nodes, num_features, 1 + num_generators), where
            V[:, :, 0] is the center and V[:, :, 1:] are the generators
        C: Constraint matrix (rows, num_generators)
        d: Constraint vector (rows, 1)
        predicate_lb: Lower bounds of the predicate variables
            (num_generators, 1), or None
        predicate_ub: Upper bounds of the predicate variables
            (num_generators, 1), or None
        num_nodes: The number of nodes
        num_features: The number of features of each node
        dim: The number of entries, num_nodes * num_features
        num_generators: The number of predicate variables
        center: The center matrix, (num_nodes, num_features) (a view of V)
        generators: The generator matrices, (num_nodes, num_features,
            num_generators) (a view of V)
        rounding_radius: One number per entry, (num_nodes, num_features): how
            far rounding in the operations behind this set may have moved a
            point (0 for a set built by the public constructor)
        adjacency: The adjacency matrix of the graph, (num_nodes, num_nodes),
            or None
        edge_basis: Edge features over the same predicate variables,
            (num_edges, edge_features, 1 + num_generators) with the center
            first as in V, or None
        edge_index: The edges, (2, num_edges): row 0 holds the source node
            and row 1 the target node of each edge, or None
    """

    def __init__(
        self,
        V: np.ndarray,
        C: Optional[np.ndarray] = None,
        d: Optional[np.ndarray] = None,
        predicate_lb: Optional[np.ndarray] = None,
        predicate_ub: Optional[np.ndarray] = None,
        *,
        adjacency: Optional[np.ndarray] = None,
        edge_basis: Optional[np.ndarray] = None,
        edge_index: Optional[np.ndarray] = None,
    ) -> None:
        """
        Build a graph star from the caller's arrays.

        The arrays are checked and stored as copies in C order, float64 and
        the edge list as integers, so the set does not change when the
        caller changes an array afterwards and its flat view never copies.
        The set gets a rounding radius of zero.

        Args:
            V: Basis tensor (num_nodes, num_features, 1 + n)
            C: Constraint matrix (rows, n); none means no rows
            d: Constraint vector, one entry per row of C, (rows, 1) or (rows,)
            predicate_lb: Predicate lower bounds (n, 1) or (n,)
            predicate_ub: Predicate upper bounds (n, 1) or (n,)
            adjacency: The adjacency matrix (num_nodes, num_nodes), optional
            edge_basis: Edge features over the same predicate variables,
                (num_edges, edge_features, 1 + n), optional; it comes with
                edge_index
            edge_index: The edges (2, num_edges) as node indices from 0,
                optional

        Raises:
            TypeError: an array cannot be read as numbers.
            ValueError: an array holds NaN, V, C, the adjacency or the edge
                basis holds an infinite entry, an entry of the edge list is
                not the index of a node, edge_basis comes without
                edge_index, or the shapes do not fit each other.
        """
        V = float64_copy("V", V, finite=True)
        if V.ndim != 3 or V.shape[2] == 0:
            raise ValueError(
                "V must have the shape (num_nodes, num_features, 1 + num_generators), "
                f"got {V.shape}")
        n = V.shape[2] - 1
        given_C = C
        C = np.zeros((0, n)) if C is None else float64_copy("C", C, finite=True)
        d = np.zeros((0, 1)) if d is None else float64_copy("d", d)

        # No constraint rows (C omitted or empty): store a (0, n) matrix so
        # rows can be stacked onto it, and d as a column (same rules as Star).
        if C.size == 0 and (C.ndim != 2 or C.shape[0] == 0):
            C = np.zeros((0, n))
        if d.size == 0:
            d = np.zeros((0, 1))
        elif d.ndim == 1:
            d = d.reshape(-1, 1)

        if C.ndim != 2:
            raise ValueError(f"C must be a matrix of {n} columns, got shape {C.shape}")
        if C.shape[1] != n:
            raise ValueError(
                f"C has {C.shape[1]} columns but V implies {n} predicate variables")
        if d.ndim != 2 or d.shape[1] != 1:
            raise ValueError(f"d must have one column, got shape {d.shape}")
        # A right-hand side needs its row, also where C has no row at all.
        if C.shape[0] != d.shape[0]:
            raise ValueError(f"C has {C.shape[0]} rows but d has {d.shape[0]} rows")

        if predicate_lb is not None:
            predicate_lb = float64_copy("predicate_lb", predicate_lb).reshape(-1, 1)
            if predicate_lb.shape[0] != n:
                raise ValueError(
                    f"predicate_lb has {predicate_lb.shape[0]} entries and the set has {n} generators")
        if predicate_ub is not None:
            predicate_ub = float64_copy("predicate_ub", predicate_ub).reshape(-1, 1)
            if predicate_ub.shape[0] != n:
                raise ValueError(
                    f"predicate_ub has {predicate_ub.shape[0]} entries and the set has {n} generators")

        num_nodes = V.shape[0]
        if adjacency is not None:
            adjacency = _checked_adjacency(adjacency, num_nodes)
        if edge_basis is not None:
            edge_basis = float64_copy("edge_basis", edge_basis, finite=True)
            if edge_basis.ndim != 3 or edge_basis.shape[2] != n + 1:
                raise ValueError(
                    f"edge_basis must have the shape (num_edges, edge_features, {n + 1}), "
                    f"got {edge_basis.shape}")
            if edge_index is None:
                raise ValueError("Pass edge_index together with edge_basis")
        if edge_index is not None:
            edge_index = _checked_edge_index(edge_index, num_nodes)
            if edge_basis is not None and edge_index.shape[1] != edge_basis.shape[0]:
                raise ValueError(
                    f"edge_index has {edge_index.shape[1]} edges but edge_basis has "
                    f"{edge_basis.shape[0]}")

        C = with_owners_of(C, given_C)
        self._store(V, C, d, predicate_lb, predicate_ub,
                    rounding_radius=np.zeros(V.shape[:2]), adjacency=adjacency,
                    edge_basis=edge_basis, edge_index=edge_index)

    @classmethod
    def _trusted(cls, V: np.ndarray, C: np.ndarray, d: np.ndarray,
                 predicate_lb: Optional[np.ndarray], predicate_ub: Optional[np.ndarray], *,
                 rounding_radius: np.ndarray, adjacency: Optional[np.ndarray] = None,
                 edge_basis: Optional[np.ndarray] = None,
                 edge_index: Optional[np.ndarray] = None) -> 'GraphStar':
        """A graph star over these very arrays: no check and no copy.

        For library code whose arrays are its own, float64 and consistent:
        V (num_nodes, num_features, n + 1) in C order, C (rows, n), d
        (rows, 1), each predicate bound (n, 1) or None, and the graph data
        as the public constructor stores it. The rounding radius,
        (num_nodes, num_features), is required, so that no caller drops it.
        """
        star = object.__new__(cls)
        star._store(V, C, d, predicate_lb, predicate_ub, rounding_radius=rounding_radius,
                    adjacency=adjacency, edge_basis=edge_basis, edge_index=edge_index)
        return star

    @classmethod
    def _from_star(cls, star: Star, num_nodes: int, num_features: int, *,
                   adjacency: Optional[np.ndarray] = None) -> 'GraphStar':
        """The same set as a graph star: the entries of the flat star are read
        node by node, (node, feature) in row-major order. The arrays are
        shared, and the rounding radius is kept.

        Raises:
            ValueError: the sizes do not give the dimension of the star.
        """
        if num_nodes * num_features != star.dim:
            raise ValueError(
                f"{num_nodes} nodes of {num_features} features are {num_nodes * num_features} "
                f"entries, but the star has dimension {star.dim}")
        shape = (num_nodes, num_features)
        return cls._trusted(
            star.V.reshape(shape + (star.num_generators + 1,)), star.C, star.d,
            star.predicate_lb, star.predicate_ub,
            rounding_radius=star.rounding_radius.reshape(shape), adjacency=adjacency)

    def _store(self, V, C, d, predicate_lb, predicate_ub, *, rounding_radius,
               adjacency, edge_basis, edge_index) -> None:
        """Set every attribute of a graph star. Both constructors end here."""
        check_time()
        self.V = V
        self.num_nodes, self.num_features = V.shape[:2]
        self.dim = self.num_nodes * self.num_features
        self.C = C
        self.d = d
        self.predicate_lb = predicate_lb
        self.predicate_ub = predicate_ub
        self.rounding_radius = rounding_radius
        self.adjacency = adjacency
        self.edge_basis = edge_basis
        self.edge_index = edge_index

    def _over_same_predicates(self, V: np.ndarray, rounding_radius: np.ndarray, *,
                              same_nodes: bool = True) -> 'GraphStar':
        """A graph star with the new arrays V and their rounding radius over
        the predicate system of this one. It keeps the graph data where its
        nodes are the nodes of this set."""
        graph = {}
        if same_nodes:
            graph = dict(adjacency=self.adjacency, edge_basis=self.edge_basis,
                         edge_index=self.edge_index)
        return GraphStar._trusted(V, self.C, self.d, self.predicate_lb, self.predicate_ub,
                                  rounding_radius=rounding_radius, **graph)

    def _with_graph_of(self, other: 'GraphStar') -> 'GraphStar':
        """This set with the graph data of `other`: its adjacency, its edge
        list and its edge features. The arrays of this set are shared.

        The two sets have the same nodes, and the predicate variables of
        `other` are the first ones of this set, as after a layer rule that
        adds variables at the end. The edge features of `other` are the same
        function of those first variables, so they get no coefficient on the
        ones that follow.
        """
        edge_basis = other.edge_basis
        extra = self.num_generators - other.num_generators
        if edge_basis is not None and extra > 0:
            edge_basis = np.concatenate([edge_basis, np.zeros(edge_basis.shape[:2] + (extra,))],
                                        axis=2)
        return GraphStar._trusted(self.V, self.C, self.d, self.predicate_lb, self.predicate_ub,
                                  rounding_radius=self.rounding_radius,
                                  adjacency=other.adjacency, edge_basis=edge_basis,
                                  edge_index=other.edge_index)

    @property
    def center(self) -> np.ndarray:
        """The center matrix, (num_nodes, num_features) (a view of V)."""
        return self.V[:, :, 0]

    @property
    def generators(self) -> np.ndarray:
        """The generator matrices, (num_nodes, num_features, num_generators)
        (a view of V)."""
        return self.V[:, :, 1:]

    def __repr__(self) -> str:
        """Return string representation of the GraphStar."""
        return (f"GraphStar(num_nodes={self.num_nodes}, num_features={self.num_features}, "
                f"num_generators={self.num_generators})")

    # ======================== Conversion Methods ========================

    def to_star(self) -> Star:
        """
        The flat star over the same arrays, entries in row-major order: node
        by node, and feature by feature within a node. Nothing is copied.

        It is the same set, so it keeps the rounding radius.
        GraphStar._from_star goes back the same way.

        Returns:
            Star object with V of shape (num_nodes * num_features, 1 + num_generators)
        """
        return Star._trusted(
            self.V.reshape(self.dim, self.V.shape[2]), self.C, self.d,
            self.predicate_lb, self.predicate_ub,
            rounding_radius=self.rounding_radius.reshape(-1))

    # ======================== Factory Methods ========================

    @classmethod
    def from_bounds(cls, lb: np.ndarray, ub: np.ndarray, *,
                    adjacency: Optional[np.ndarray] = None) -> 'GraphStar':
        """
        The graph star of a box of node feature matrices: one predicate
        variable in [-1, 1] for each entry whose two bounds differ, in
        row-major order.

        The center and the half-widths are rounded outward, so the set holds
        the box in exact arithmetic. An entry whose two bounds are equal
        keeps its value as the center and gets no predicate variable.

        Args:
            lb: Lower bound matrix (num_nodes, num_features)
            ub: Upper bound matrix of the same shape
            adjacency: The adjacency matrix (num_nodes, num_nodes), optional

        Returns:
            GraphStar object

        Raises:
            TypeError: a bound cannot be read as numbers.
            ValueError: a bound holds NaN or an infinite entry, the bounds
                are not two matrices of one shape, a lower bound lies above
                its upper bound, a half-width overflows, or the adjacency
                does not fit.
        """
        lb = float64_copy("lb", lb, finite=True)
        ub = float64_copy("ub", ub, finite=True)
        if lb.ndim != 2 or lb.shape != ub.shape:
            raise ValueError(
                "lb and ub must be two matrices of the shape (num_nodes, num_features), "
                f"got the shapes {lb.shape} and {ub.shape}")
        refuse_unordered_bounds(lb, ub)
        center, radius = outward_center_radius(lb, ub)
        if not np.all(np.isfinite(radius)):
            raise ValueError("The half-width of an entry overflows float64")
        wide = ub != lb
        nodes, features = np.nonzero(wide)
        n = nodes.size
        V = np.zeros(lb.shape + (n + 1,))
        V[:, :, 0] = np.where(wide, center, lb)
        V[nodes, features, 1 + np.arange(n)] = radius[nodes, features]
        return cls(V, box_rows(np.vstack([np.eye(n), -np.eye(n)])), np.ones((2 * n, 1)),
                   -np.ones((n, 1)), np.ones((n, 1)), adjacency=adjacency)

    # ======================== Bounds ========================

    def bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every entry, by LP.

        Answered by the flat star (Star.bounds, which says what the bounds
        rest on).

        Args:
            lp_solver: The solver of the caller's choice; None is the one set
                with n2v.set_lp_solver.

        Returns:
            (lb, ub): two new arrays of shape (num_nodes, num_features).
        """
        lb, ub = self.to_star().bounds(lp_solver=lp_solver)
        return lb.reshape(self.shape), ub.reshape(self.shape)

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every entry by interval arithmetic
        over the predicate box, with no LP (Star.estimate_bounds).

        Returns:
            (lb, ub): two new arrays of shape (num_nodes, num_features).
        """
        lb, ub = self.to_star().estimate_bounds()
        return lb.reshape(self.shape), ub.reshape(self.shape)

    def _stored_estimate(self, rows=None) -> Tuple[np.ndarray, np.ndarray]:
        """The interval bounds of the stored arrays, for the layer rules, as
        two vectors with the entries in row-major order (node, feature):
        Star._stored_estimate on the flat star."""
        return self.to_star()._stored_estimate(rows)

    # ======================== Evaluation Methods ========================

    def evaluate(self, pred_val: np.ndarray) -> np.ndarray:
        """
        The point of the set at given predicate values.

        Args:
            pred_val: Predicate values, shape (num_generators,) or
                (num_generators, 1)

        Returns:
            Matrix of shape (num_nodes, num_features)

        Raises:
            ValueError: pred_val does not have one entry per predicate
                variable.
        """
        pred_val = np.asarray(pred_val, dtype=np.float64).reshape(-1)
        if pred_val.shape[0] != self.num_generators:
            raise ValueError(
                f"Predicate vector has {pred_val.shape[0]} elements, expected {self.num_generators}")
        return self.center + self.generators @ pred_val

    def contains(self, points: np.ndarray, *, tol: float = 0.0,
                 lp_solver: Optional[str] = None) -> Union[bool, np.ndarray]:
        """
        Whether node feature matrices lie in the set (Star.contains on the
        flat star).

        A point of the set is never rejected: False is answered only with a
        proof that the point is outside. A point with a NaN or an infinite
        entry is not a member.

        Args:
            points: One matrix, (num_nodes, num_features), or several,
                (k, num_nodes, num_features)
            tol: How far outside a point may lie in an entry and still be
                accepted; 0 by default
            lp_solver: The LP solver (None is the one set with
                n2v.set_lp_solver)

        Returns:
            A bool for one matrix; an array of k bools for k matrices.

        Raises:
            ValueError: the points do not have the shape of the set, or tol
                is negative, infinite or NaN.
            LPFailure: no solve decided a point.
        """
        points = np.asarray(points, dtype=np.float64)
        one_point = points.shape == self.shape
        if not one_point and points.shape[1:] != self.shape:
            raise ValueError(
                f"A point of this set has the shape {self.shape}, got an array of shape "
                f"{points.shape}")
        inside = self.to_star().contains(points.reshape(-1, self.dim), tol=tol,
                                         lp_solver=lp_solver)
        return bool(inside[0]) if one_point else inside

    def sample(self, n: int, *, seed: Optional[int] = None) -> np.ndarray:
        """
        Draw up to n points of the set (Star.sample on the flat star).

        Args:
            n: Number of points at most
            seed: Seed of the draw; the same seed gives the same points

        Returns:
            The points, (k, num_nodes, num_features) with k <= n.

        Raises:
            ValueError: n is negative, or the set has no finite predicate box
                and none can be proven.
        """
        return self.to_star().sample(n, seed=seed).reshape((-1,) + self.shape)

    # ======================== Set Operations ========================

    def is_empty(self, *, lp_solver: Optional[str] = None) -> bool:
        """
        Whether the set has no point (Star.is_empty on the flat star: True
        only with a proof).

        Args:
            lp_solver: The solver of the caller's choice; None is the one set
                with n2v.set_lp_solver.
        """
        return self.to_star().is_empty(lp_solver=lp_solver)

    def with_finite_predicate_box(self, *, lp_solver: Optional[str] = None) -> Tuple['GraphStar', bool]:
        """This set over a finite predicate box, or the proof that it is empty
        (Star.with_finite_predicate_box on the flat star).

        A graph star whose predicate box is finite is returned as it is, with
        no LP. Otherwise the new graph star is the same set: it shares the
        arrays of this one and keeps all its attributes but the box.

        Args:
            lp_solver: The solver of the second solve of each side (None is
                the one set with n2v.set_lp_solver).

        Returns:
            `(graph_star, empty)`. `empty` is True only with a proof that the
            set has no point, and the graph star is then this one.

        Raises:
            ValueError: no proven finite box exists, or the box or the rows
                hold NaN.
        """
        flat = self.to_star()
        star, empty = flat.with_finite_predicate_box(lp_solver=lp_solver)
        if star is flat:
            return self, empty
        graph = copy.copy(self)
        graph.predicate_lb = star.predicate_lb
        graph.predicate_ub = star.predicate_ub
        return graph, False

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'GraphStar':
        """
        The image of the set under a map that keeps its shape.

        A one-dimensional W holds one factor per entry, in row-major order
        (node, feature): x -> W * x + b, entry by entry. A square matrix W
        is applied to the flat view in that order: x -> W x + b. A map of
        the features of each node is affine_map_right, a map across the
        nodes affine_map_left.

        The new arrays are computed in float64; their rounding is bounded
        and added to the rounding radius by the rule of the affine map
        (n2v.sets._rounding). The predicate system and the graph are kept.

        Args:
            W: dim factors, or a matrix (dim, dim)
            b: The bias as a matrix (num_nodes, num_features), or flat (a
                vector or a column of dim entries) in row-major order;
                optional

        Returns:
            New GraphStar of the same shape

        Raises:
            ValueError: W is neither dim factors nor a (dim, dim) matrix, b
                is neither a matrix of this shape nor flat with dim entries,
                W or b holds NaN or an infinite entry, or an entry of the
                result overflows.
        """
        W = np.asarray(W, dtype=np.float64)
        if W.shape not in ((self.dim,), (self.dim, self.dim)):
            raise ValueError(
                f"W must hold {self.dim} factors or be a ({self.dim}, {self.dim}) matrix, "
                f"got an array of shape {W.shape}")
        if b is not None:
            b = np.asarray(b, dtype=np.float64)
            if b.shape not in (self.shape, (self.dim,), (self.dim, 1)):
                raise ValueError(
                    f"b must be a matrix of shape {self.shape} or flat with {self.dim} entries, "
                    f"got an array of shape {b.shape}")
            b = b.reshape(-1)
        flat = self.to_star()
        if W.ndim == 2:
            image = flat.affine_map(W, b)
            return self._over_same_predicates(image.V.reshape(self.V.shape),
                                              image.rounding_radius.reshape(self.shape))

        _refuse_not_finite(W, b)
        with np.errstate(over='ignore', invalid='ignore'):
            new_V = flat.V * W[:, np.newaxis]
            if b is not None:
                new_V[:, 0] += b
        _refuse_overflow(new_V)
        magnitude, weight = flat._term_magnitude()
        radius = radius_after_scaling(W, b, magnitude, weight, flat.rounding_radius)
        return self._over_same_predicates(new_V.reshape(self.V.shape), radius.reshape(self.shape))

    def affine_map_right(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'GraphStar':
        """
        The image of the set under X -> X W + b: the feature vector x of
        every node goes to x W + b, one affine map for all nodes.

        The new arrays are computed in float64. On the flat view the map is
        block diagonal, with the block W^T for each node, so the rule of the
        affine map (n2v.sets._rounding) gives each node the bound of the map
        x -> W^T x + b on its own feature vector (AffineMapRounding.radius_each
        with one column per node). That bound is added to the rounding
        radius. The predicate system and the graph are kept.

        Args:
            W: Weight matrix (num_features, out_features)
            b: Bias with out_features entries, the same for every node;
                optional

        Returns:
            New GraphStar of shape (num_nodes, out_features)

        Raises:
            ValueError: W is not a matrix with num_features rows, b does not
                have one entry per column of W, W or b holds NaN or an
                infinite entry, or an entry of the image overflows.
        """
        W = np.asarray(W, dtype=np.float64)
        if W.ndim != 2 or W.shape[0] != self.num_features:
            raise ValueError(
                f"W must be a matrix with {self.num_features} rows, got an array of shape {W.shape}")
        if b is not None:
            b = np.asarray(b, dtype=np.float64).reshape(-1)
            if b.shape[0] != W.shape[1]:
                raise ValueError(
                    f"b must have one entry per column of W ({W.shape[1]}), got {b.shape[0]}")
        _refuse_not_finite(W, b)
        with np.errstate(over='ignore', invalid='ignore'):
            # (out_features, num_features) times each node's (num_features, 1 + n).
            new_V = np.matmul(W.T, self.V)
            if b is not None:
                new_V[:, :, 0] += b
        _refuse_overflow(new_V)
        magnitude, weight = self.to_star()._term_magnitude()
        radius = AffineMapRounding(W.T, b).radius_each(
            magnitude.reshape(self.shape).T, np.full(self.num_nodes, weight),
            self.rounding_radius.T)
        return self._over_same_predicates(new_V, np.ascontiguousarray(radius.T))

    def affine_map_left(self, A: np.ndarray) -> 'GraphStar':
        """
        The image of the set under X -> A X: every feature column x goes to
        A x, one linear map across the nodes (an aggregation over the graph,
        for example by a normalized adjacency matrix).

        The new arrays are computed in float64. The rule of the affine map
        (n2v.sets._rounding) gives each feature column the bound of the map
        x -> A x on that column (AffineMapRounding.radius_each with one
        column per feature), which is added to the rounding radius. The
        predicate system is kept, and the graph where A is square.

        Args:
            A: Matrix (out_nodes, num_nodes)

        Returns:
            New GraphStar of shape (out_nodes, num_features)

        Raises:
            ValueError: A is not a matrix with num_nodes columns, A holds NaN
                or an infinite entry, or an entry of the image overflows.
        """
        A = np.asarray(A, dtype=np.float64)
        if A.ndim != 2 or A.shape[1] != self.num_nodes:
            raise ValueError(
                f"A must be a matrix with {self.num_nodes} columns, got an array of shape {A.shape}")
        _refuse_not_finite(A)
        with np.errstate(over='ignore', invalid='ignore'):
            new_V = np.tensordot(A, self.V, axes=([1], [0]))
        _refuse_overflow(new_V)
        magnitude, weight = self.to_star()._term_magnitude()
        radius = AffineMapRounding(A, None).radius_each(
            magnitude.reshape(self.shape), np.full(self.num_features, weight),
            self.rounding_radius)
        return self._over_same_predicates(new_V, radius,
                                          same_nodes=A.shape[0] == self.num_nodes)

    def add(self, other: np.ndarray) -> 'GraphStar':
        """
        The set shifted by a constant matrix: `other` is added to the center.

        The sum is computed in float64. The rule of the sum of two sets
        (n2v.sets._rounding), with the constant as a set of one point and
        radius 0, adds the rounding error of that addition, computed
        exactly, to the rounding radius. The predicate system and the graph
        are kept.

        Args:
            other: Matrix (num_nodes, num_features)

        Returns:
            New GraphStar of the same shape

        Raises:
            TypeError: other cannot be read as numbers.
            ValueError: other is not a matrix of the shape of the set, holds
                NaN or an infinite entry, or an entry of the sum overflows.
        """
        other = float64_copy("other", other, finite=True)
        if other.shape != self.shape:
            raise ValueError(
                f"other must be a matrix of shape {self.shape}, got an array of shape {other.shape}")
        new_V = self.V.copy()
        with np.errstate(over='ignore', invalid='ignore'):
            new_V[:, :, 0] += other
        _refuse_overflow(new_V)
        radius = radius_after_sum(self.center, other, self.rounding_radius, np.zeros(self.shape))
        return self._over_same_predicates(new_V, radius)

    def add_set(self, other: 'GraphStar') -> 'GraphStar':
        """
        The set of the sums X + Y, where X and Y are the points of the two
        sets at the same predicate values.

        Both sets must be written over one predicate system, the same C, d
        and predicate bounds, as two sets are that came from one set by maps
        that keep its predicate variables. Their centers and their
        generators are added.

        The sum is computed in float64. Its rounding radius follows the rule
        of the affine map (n2v.sets._rounding) for the map (x, y) -> x + y on
        the two sets stacked over their shared predicate variables: each
        entry is a sum of two terms that are not products, which adds the
        bound of that rounded sum to the radii of the two sets. The graph of
        this set is kept.

        Args:
            other: A GraphStar of the same shape over the same predicate
                system

        Returns:
            New GraphStar of the same shape

        Raises:
            TypeError: other is not a GraphStar.
            ValueError: the shapes differ, the predicate systems differ, or
                an entry of the sum overflows.
        """
        if not isinstance(other, GraphStar):
            raise TypeError(f"other must be a GraphStar, got {type(other).__name__}")
        if self.V.shape != other.V.shape:
            raise ValueError(
                f"The two sets have the basis shapes {self.V.shape} and {other.V.shape}")
        if not self._has_predicate_system_of(other):
            raise ValueError("The two sets are written over different predicate systems")
        with np.errstate(over='ignore', invalid='ignore'):
            new_V = self.V + other.V
        _refuse_overflow(new_V)
        magnitude, weight = self.to_star()._term_magnitude()
        other_magnitude, other_weight = other.to_star()._term_magnitude()
        with np.errstate(over='ignore'):
            scale = magnitude + other_magnitude
        spread = None
        if np.any(self.rounding_radius) or np.any(other.rounding_radius):
            with np.errstate(over='ignore'):
                spread = (self.rounding_radius + other.rounding_radius).reshape(-1)
        radius = radius_after_linear_map(scale, spread, 2, 0, max(weight, other_weight))
        return self._over_same_predicates(new_V, radius.reshape(self.shape))

    def _has_predicate_system_of(self, other: 'GraphStar') -> bool:
        """Whether the two sets have equal C, d and predicate bounds."""
        if self.C.shape != other.C.shape or not np.array_equal(self.C, other.C):
            return False
        if self.d.shape != other.d.shape or not np.array_equal(self.d, other.d):
            return False
        for mine, theirs in ((self.predicate_lb, other.predicate_lb),
                             (self.predicate_ub, other.predicate_ub)):
            if (mine is None) != (theirs is None):
                return False
            if mine is not None and not np.array_equal(mine, theirs):
                return False
        return True

    # ======================== Subgraph ========================

    def extract_subgraph(
        self,
        node_indices: np.ndarray,
        sub_adjacency: Optional[np.ndarray] = None,
    ) -> 'GraphStar':
        """
        The set on a subset of the nodes, with the predicate variables that
        none of those nodes depends on removed.

        The rows of V for `node_indices` are kept, in that order, with their
        rounding radius: nothing is computed. A predicate variable whose
        generators are zero on every kept node is removed, so that the LPs
        of a k-hop subgraph scale with the subgraph rather than the whole
        graph (GraphNeuralNetwork.reach_subgraph). A row of C that names a
        removed variable is removed with it, and a set without a variable
        left is the center alone.

        The result holds every point of this set read on the kept nodes:
        removing a row only relaxes what the kept variables may take. It is
        the same set where this set has a point and no row of C ties a kept
        variable to a removed one, as for a set from from_bounds. Otherwise
        it can be larger.

        Translated from NNV's GraphStar.extractSubgraph.m.

        Args:
            node_indices: Indices of the nodes to keep, from 0, in the order
                of the result
            sub_adjacency: The adjacency matrix of the subgraph, (k, k) for
                k kept nodes, optional

        Returns:
            A GraphStar over the kept nodes, without edge data.

        Raises:
            TypeError: node_indices is a boolean mask, or sub_adjacency
                cannot be read as numbers.
            ValueError: sub_adjacency holds NaN or an infinite entry, or it
                does not have one row and one column per kept node.
        """
        if np.asarray(node_indices).dtype == bool:
            raise TypeError("node_indices is a boolean mask, pass np.flatnonzero(node_indices)")
        node_indices = np.asarray(node_indices, dtype=np.int64)
        sub_V = self.V[node_indices, :, :]
        radius = self.rounding_radius[node_indices]
        if sub_adjacency is not None:
            sub_adjacency = _checked_adjacency(sub_adjacency, sub_V.shape[0])
        n = self.num_generators
        if n == 0:
            return GraphStar._trusted(sub_V, self.C, self.d, self.predicate_lb, self.predicate_ub,
                                      rounding_radius=radius, adjacency=sub_adjacency)

        live = np.flatnonzero(np.any(sub_V[:, :, 1:].reshape(-1, n) != 0.0, axis=0))
        if live.size == 0:
            return GraphStar._trusted(
                np.ascontiguousarray(sub_V[:, :, :1]), np.zeros((0, 0)), np.zeros((0, 1)),
                np.zeros((0, 1)), np.zeros((0, 1)),
                rounding_radius=radius, adjacency=sub_adjacency)

        # Keep a row only where it names no removed variable. Removing a row
        # that ties a kept variable to a removed one relaxes the system. A
        # row kept without its removed columns would fix those variables at 0
        # and could lose points of the set.
        removed = np.ones(n, dtype=bool)
        removed[live] = False
        names_live = np.any(self.C[:, live] != 0.0, axis=1)
        names_removed = np.any(self.C[:, removed] != 0.0, axis=1)
        kept_rows = names_live & ~names_removed
        return GraphStar._trusted(
            np.ascontiguousarray(sub_V[:, :, np.concatenate([[0], 1 + live])]),
            select(self.C, np.flatnonzero(kept_rows), live), self.d[kept_rows],
            None if self.predicate_lb is None else self.predicate_lb[live],
            None if self.predicate_ub is None else self.predicate_ub[live],
            rounding_radius=radius, adjacency=sub_adjacency)


def _checked_adjacency(adjacency, num_nodes: int) -> np.ndarray:
    """The caller's adjacency matrix as a float64 copy, checked against the
    number of nodes."""
    adjacency = float64_copy("adjacency", adjacency, finite=True)
    if adjacency.shape != (num_nodes, num_nodes):
        raise ValueError(
            f"The adjacency matrix must have the shape ({num_nodes}, {num_nodes}), "
            f"got {adjacency.shape}")
    return adjacency


def _checked_edge_index(edge_index, num_nodes: int) -> np.ndarray:
    """The caller's edge list as a new int64 array in C order, checked
    against the number of nodes."""
    given = np.asarray(edge_index)
    try:
        with np.errstate(invalid='ignore'):
            edges = given.astype(np.int64, order='C')
    except (TypeError, ValueError) as error:
        raise TypeError("edge_index cannot be read as an array of node indices") from error
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError(f"edge_index must have the shape (2, num_edges), got {edges.shape}")
    if not np.array_equal(edges, given) or np.any(edges < 0) or np.any(edges >= num_nodes):
        raise ValueError(f"edge_index must hold node indices from 0 to {num_nodes - 1}")
    return edges


def _refuse_not_finite(W: np.ndarray, b: Optional[np.ndarray] = None) -> None:
    """Refuse a map whose matrix or bias holds NaN or an infinite entry."""
    if not np.all(np.isfinite(W)) or (b is not None and not np.all(np.isfinite(b))):
        raise ValueError("The map must not hold NaN or an infinite entry")


def _refuse_overflow(V: np.ndarray) -> None:
    """Refuse the arrays of a result that overflowed float64."""
    if not np.all(np.isfinite(V)):
        raise ValueError("The image of the set under this map has an entry that overflows")
