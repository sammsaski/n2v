"""
The row systems of the Hexatope and the Octatope, and what the two set types
share.

Both set types are {c + G x : x in K}. They differ in the rows that cut out
the kernel K. A Hexatope has differences, x_i - x_j <= b, and bounds of one
variable, x_i <= b and -x_i <= b. An Octatope also has sums: its rows are
a_i x_i + a_j x_j <= b with a_i and a_j in {-1, 0, 1} (unit coefficients,
two variables per inequality: UTVPI).

A system keeps one bound per row direction, the smallest one given. A bound
of +inf is no row. A row that no point satisfies (a bound of -inf, or the
row 0 <= b with b < 0) makes the system empty, and the system says so.

Three things are read from the rows without an LP, on the graph whose edge
from j to i with cost b stands for x_i - x_j <= b:

- the bounds of each variable (shortest paths, rounded outward),
- emptiness (a cycle of negative cost, summed again in exact arithmetic),
- the minimum-cost flow query (flow_optimum), which is experimental.

Every bound that a proof uses comes from the certified LP layer
(n2v.utils.lpsolver.lp_bounds): through the star of the set (kernel_star),
or through cut_system here.

The second half of the module holds the bodies that the two set classes
share. The classes have no common class of their own, so each body is a
function over the parts of a set: its center, its generators, its system,
the box of its variables (the bounds that the rows imply for each variable,
which a set computes once, when it is built) and its rounding radius.

Reference: Bak et al., "The hexatope and octatope abstract domains for
neural network verification", Formal Methods in System Design 64 (2024).
"""

import logging
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np

from n2v.profiling import count
from n2v.sets._rounding import abs_times, radius_after_affine_map
from n2v.sets.base import (affine_operands, float64_copy, next_token,
                           refuse_unordered_bounds)
from n2v.sets.star import Star
from n2v.utils.lpsolver import confirm_infeasible, lp_bounds
from n2v.utils.ns_certificate import (_add_dir, _div_dir, outward_center_radius,
                                      outward_interval_bounds, outward_spec_rows)

logger = logging.getLogger(__name__)

_LARGEST = float(np.finfo(np.float64).max)


# ============================== The graph of a system ==============================

def _path_bounds(nodes: int, tails: np.ndarray, heads: np.ndarray, costs: np.ndarray,
                 source: int) -> np.ndarray:
    """An upper bound of x_v - x_source for every node v, +inf where the rows
    give none.

    Each value is the cost of a walk from the source to v, summed with every
    addition rounded up. The rows along a walk add up to a row that every
    point of the system satisfies, so each value is a true bound, also when
    the search stops early (after `nodes` rounds, which happens only around
    a cycle whose cost is negative or within rounding of 0).
    """
    dist = np.full(nodes, np.inf)
    dist[source] = 0.0
    for _ in range(nodes):
        shorter = dist.copy()
        np.minimum.at(shorter, heads, _add_dir(dist[tails], costs, 1.0))
        if np.array_equal(shorter, dist):
            break
        dist = shorter
    return dist


def _negative_cycle(nodes: int, tails: np.ndarray, heads: np.ndarray, costs: np.ndarray) -> bool:
    """Whether the graph has a cycle whose cost, summed in exact arithmetic,
    is below 0. True is a proof that the system has no point.

    The cycle is searched in float64 (Bellman-Ford from every node at once).
    A cycle that the search reports is summed again in rationals, and only
    that sum decides. A cycle whose cost is within rounding of 0 can be
    missed; the answer is then False, which claims nothing.
    """
    if costs.size == 0:
        return False
    dist = np.zeros(nodes)
    last_edge = np.full(nodes, -1)
    improved = np.empty(0, dtype=np.int64)
    for _ in range(nodes + 1):
        with np.errstate(over='ignore'):
            through = dist[tails] + costs
        better = np.flatnonzero(through < dist[heads])
        if better.size == 0:
            return False
        # For each node the best of the edges that improve it.
        order = better[np.lexsort((through[better], heads[better]))]
        first = np.ones(order.size, dtype=bool)
        first[1:] = heads[order][1:] != heads[order][:-1]
        improved = order[first]
        dist[heads[improved]] = through[improved]
        last_edge[heads[improved]] = improved
    # Still improving after `nodes` rounds: the edges last used lead back
    # into a cycle. The search can also run on from rounding alone (around a
    # cycle of cost 0), so every node that still improved is tried.
    seen = set()
    for node in heads[improved]:
        start = _node_on_cycle(int(node), nodes, tails, last_edge)
        if start is None or start in seen:
            continue
        seen.add(start)
        if _cycle_cost(start, nodes, tails, costs, last_edge) < 0:
            return True
    return False


def _node_on_cycle(node: int, nodes: int, tails: np.ndarray, last_edge: np.ndarray) -> Optional[int]:
    """Walk back along the edges last used, far enough to stand on a cycle
    of them. None where the walk ends."""
    for _ in range(nodes):
        if last_edge[node] < 0:
            return None
        node = int(tails[last_edge[node]])
    return node


def _cycle_cost(start: int, nodes: int, tails: np.ndarray, costs: np.ndarray,
                last_edge: np.ndarray) -> Fraction:
    """The cost of the cycle of last-used edges through `start`, in exact
    arithmetic; 0 where the walk does not come back."""
    node, total = start, Fraction(0)
    for _ in range(nodes + 1):
        edge = last_edge[node]
        if edge < 0:
            return Fraction(0)
        total += Fraction(float(costs[edge]))
        node = int(tails[edge])
        if node == start:
            return total
    return Fraction(0)


def _half_up(value: float) -> float:
    """value / 2, rounded up where the halving is not exact (it is exact
    except for the smallest numbers)."""
    half = value / 2.0
    return float(half if 2.0 * half == value else np.nextafter(half, np.inf))


# ============================== Difference rows ==============================

@dataclass(frozen=True)
class DifferenceConstraint:
    """The row x_i - x_j <= b. None in the place of a variable stands for 0,
    so (i, None, b) is x_i <= b and (None, j, b) is -x_j <= b."""
    i: Optional[int]
    j: Optional[int]
    b: float


class DifferenceConstraintSystem:
    """
    The rows of a Hexatope: x_i - x_j <= b, x_i <= b and -x_i <= b over
    num_vars variables.

    One bound is kept per row direction, the smallest one given.

    Attributes:
        num_vars: The number of variables
        constraints: The rows, one per direction
        has_impossible_row: True once a row was added that no point
            satisfies (a bound of -inf, or 0 <= b with b < 0). The system
            then has no point, whatever its other rows say.
    """

    def __init__(self, num_vars: int):
        """
        A system without rows: every point of R^num_vars.

        Args:
            num_vars: Number of variables in the system.

        Raises:
            ValueError: num_vars is not a whole number, or is negative.
        """
        if isinstance(num_vars, bool) or int(num_vars) != num_vars or num_vars < 0:
            raise ValueError(f"num_vars must be a whole number of variables, got {num_vars!r}")
        self.num_vars = int(num_vars)
        self._bounds: Dict[Tuple[Optional[int], Optional[int]], float] = {}
        self.has_impossible_row = False

    def _variable(self, index) -> Optional[int]:
        """`index` as a variable of the system, or None for the constant 0."""
        if index is None:
            return None
        if isinstance(index, bool) or int(index) != index or not 0 <= index < self.num_vars:
            raise ValueError(
                f"Invalid variable indices: {index!r} is not a variable of a system of "
                f"{self.num_vars} variables (0 to {self.num_vars - 1}; None stands for the constant 0)")
        return int(index)

    def add_constraint(self, i: Optional[int], j: Optional[int], b: float) -> None:
        """
        Add the row x_i - x_j <= b.

        None in the place of a variable stands for 0: add_constraint(i, None,
        b) is x_i <= b, and add_constraint(None, j, b) is -x_j <= b. A row
        with the same variable on both sides is 0 <= b.

        Raises:
            ValueError: i or j is not a variable of the system, or b is NaN.
        """
        i, j = self._variable(i), self._variable(j)
        b = float(b)
        if np.isnan(b):
            raise ValueError("The bound of a row must not be NaN")
        if i == j:
            self.add_zero_row(b)
        elif b == -np.inf:
            self.has_impossible_row = True
        elif b < self._bounds.get((i, j), np.inf):
            self._bounds[(i, j)] = b

    def add_zero_row(self, b: float) -> None:
        """Add the row 0 <= b: no row for b >= 0, and for b < 0 a row that
        no point satisfies."""
        if b < 0:
            self.has_impossible_row = True

    def add_unit_row(self, variables: List[int], signs: List[int], b: float) -> bool:
        """
        Add a row whose coefficients are +1 or -1 on one or two variables,
        where this system can hold it.

        Returns:
            False for the sum of two variables and for its negative, which
            are no difference rows; nothing is added then.
        """
        if len(variables) == 1:
            if signs[0] > 0:
                self.add_constraint(variables[0], None, b)
            else:
                self.add_constraint(None, variables[0], b)
            return True
        if signs[0] == signs[1]:
            return False
        plus, minus = variables if signs[0] > 0 else variables[::-1]
        self.add_constraint(plus, minus, b)
        return True

    @property
    def constraints(self) -> List[DifferenceConstraint]:
        """The rows, one per direction, in the order in which the directions
        were first given."""
        return [DifferenceConstraint(i, j, b) for (i, j), b in self._bounds.items()]

    def copy(self) -> 'DifferenceConstraintSystem':
        """A system with the same rows that shares nothing with this one."""
        new = DifferenceConstraintSystem(self.num_vars)
        new._bounds = dict(self._bounds)
        new.has_impossible_row = self.has_impossible_row
        return new

    def to_matrix_form(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        The rows as A x <= b: A of shape (rows, num_vars) and b of shape
        (rows,).

        A system that a row has made empty carries the row 0 <= -1, so that
        the matrix form is empty as well.
        """
        rows = len(self._bounds) + self.has_impossible_row
        A = np.zeros((rows, self.num_vars))
        b = np.zeros(rows)
        for k, ((i, j), bound) in enumerate(self._bounds.items()):
            if i is not None:
                A[k, i] = 1.0
            if j is not None:
                A[k, j] = -1.0
            b[k] = bound
        if self.has_impossible_row:
            b[-1] = -1.0
        return A, b

    def template(self) -> Tuple[np.ndarray, List[tuple]]:
        """
        Every row direction this system can hold: x_i, -x_i, and x_i - x_j
        for every ordered pair.

        Returns:
            (directions, keys): the directions as rows, (count, num_vars),
            and for each one the arguments of add_constraint without the
            bound.
        """
        p = self.num_vars
        eye = np.eye(p)
        first, second = np.nonzero(~np.eye(p, dtype=bool))
        directions = np.vstack([eye, -eye, eye[first] - eye[second]])
        keys = ([(i, None) for i in range(p)] + [(None, i) for i in range(p)]
                + [(int(i), int(j)) for i, j in zip(first, second)])
        return directions, keys

    def _edges(self) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """The graph of the rows: the number of nodes, and for every row
        x_i - x_j <= b the edge from j to i with cost b (tails, heads,
        costs). The constant 0 is the last node."""
        anchor = self.num_vars
        tails = np.array([anchor if j is None else j for (_, j) in self._bounds], dtype=np.int64)
        heads = np.array([anchor if i is None else i for (i, _) in self._bounds], dtype=np.int64)
        costs = np.array(list(self._bounds.values()), dtype=np.float64)
        return self.num_vars + 1, tails, heads, costs

    def is_feasible(self) -> bool:
        """
        Whether the system may have a point. False is a proof that it has
        none: a row that no point satisfies, or a cycle of rows whose bounds
        add up, in exact arithmetic, to less than 0.
        """
        return not (self.has_impossible_row or _negative_cycle(*self._edges()))

    def variable_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        A lower and an upper bound of every variable that the rows imply,
        rounded outward; -inf and +inf where the rows give none.

        Returns:
            (lb, ub): two new vectors of num_vars entries.
        """
        nodes, tails, heads, costs = self._edges()
        anchor = self.num_vars
        upper = _path_bounds(nodes, tails, heads, costs, anchor)[:anchor]
        # On the reversed graph a walk from the constant to i bounds 0 - x_i.
        lower = -_path_bounds(nodes, heads, tails, costs, anchor)[:anchor]
        return lower, upper

    def to_constraint_graph(self) -> nx.DiGraph:
        """
        The graph of the rows for the minimum-cost flow query: a node per
        variable, and for every row x_i - x_j <= b the edge from j to i with
        cost b. A system with a row on one variable has one more node, the
        last one, for the constant 0.
        """
        nodes, tails, heads, costs = self._edges()
        if not (np.any(tails == self.num_vars) or np.any(heads == self.num_vars)):
            nodes -= 1
        G = nx.DiGraph()
        G.add_nodes_from(range(nodes))
        for tail, head, cost in zip(tails, heads, costs):
            G.add_edge(int(tail), int(head), cost=float(cost), capacity=float('inf'))
        return G

    def flow_form(self, w: np.ndarray) -> Tuple['DifferenceConstraintSystem', np.ndarray]:
        """The difference rows and the objective that flow_optimum takes for
        the objective w x over this system: the system itself and w."""
        return self, np.asarray(w, dtype=np.float64)


# ============================== Rows with unit coefficients ==============================

@dataclass(frozen=True)
class UTVPIConstraint:
    """The row ai x_i + aj x_j <= b with ai and aj in {-1, 0, 1}. With
    i == j both coefficients stand on x_i."""
    i: int
    j: int
    ai: int
    aj: int
    b: float

    def __post_init__(self):
        if self.ai not in (-1, 0, 1) or self.aj not in (-1, 0, 1):
            raise ValueError("UTVPI coefficients must be in {-1, 0, 1}")
        if self.ai == 0 and self.aj == 0:
            raise ValueError("At least one coefficient must be non-zero")


class UTVPIConstraintSystem:
    """
    The rows of an Octatope: ai x_i + aj x_j <= b with ai and aj in
    {-1, 0, 1}, over num_vars variables.

    One bound is kept per row direction, the smallest one given.

    Attributes:
        num_vars: The number of variables
        constraints: The rows, one per direction
        has_impossible_row: True once a row was added that no point
            satisfies (a bound of -inf, or 0 <= b with b < 0). The system
            then has no point, whatever its other rows say.
    """

    def __init__(self, num_vars: int):
        """
        A system without rows: every point of R^num_vars.

        Args:
            num_vars: Number of variables in the system.

        Raises:
            ValueError: num_vars is not a whole number, or is negative.
        """
        if isinstance(num_vars, bool) or int(num_vars) != num_vars or num_vars < 0:
            raise ValueError(f"num_vars must be a whole number of variables, got {num_vars!r}")
        self.num_vars = int(num_vars)
        # A row on two variables is kept as (i, ai, j, aj) with i < j, and a
        # row on one variable as (i, ai, i, 0).
        self._bounds: Dict[Tuple[int, int, int, int], float] = {}
        self.has_impossible_row = False

    def add_constraint(self, i: int, j: int, ai: int, aj: int, b: float) -> None:
        """
        Add the row ai x_i + aj x_j <= b.

        With i == j both coefficients stand on x_i: (i, i, 1, 0, b) is
        x_i <= b, and (i, i, 1, 1, b) is 2 x_i <= b, kept as x_i <= b / 2.

        Raises:
            ValueError: i or j is not a variable of the system, a
                coefficient is not -1, 0 or 1, both are 0, or b is NaN.
        """
        for index in (i, j):
            if isinstance(index, bool) or int(index) != index or not 0 <= index < self.num_vars:
                raise ValueError(
                    f"Invalid variable indices: i={i}, j={j}; the system has "
                    f"{self.num_vars} variables (0 to {self.num_vars - 1})")
        row = UTVPIConstraint(int(i), int(j), ai, aj, float(b))
        b = row.b
        if np.isnan(b):
            raise ValueError("The bound of a row must not be NaN")
        if row.i == row.j:
            total = row.ai + row.aj
            if total == 0:
                self.add_zero_row(b)
                return
            if abs(total) == 2:
                b = _half_up(b)
            key = (row.i, int(np.sign(total)), row.i, 0)
        elif row.ai == 0:
            key = (row.j, row.aj, row.j, 0)
        elif row.aj == 0:
            key = (row.i, row.ai, row.i, 0)
        elif row.i < row.j:
            key = (row.i, row.ai, row.j, row.aj)
        else:
            key = (row.j, row.aj, row.i, row.ai)
        if b == -np.inf:
            self.has_impossible_row = True
        elif b < self._bounds.get(key, np.inf):
            self._bounds[key] = b

    def add_zero_row(self, b: float) -> None:
        """Add the row 0 <= b: no row for b >= 0, and for b < 0 a row that
        no point satisfies."""
        if b < 0:
            self.has_impossible_row = True

    def add_unit_row(self, variables: List[int], signs: List[int], b: float) -> bool:
        """
        Add a row whose coefficients are +1 or -1 on one or two variables.

        Returns:
            True: this system holds every such row.
        """
        if len(variables) == 1:
            self.add_constraint(variables[0], variables[0], signs[0], 0, b)
        else:
            self.add_constraint(variables[0], variables[1], signs[0], signs[1], b)
        return True

    @property
    def constraints(self) -> List[UTVPIConstraint]:
        """The rows, one per direction, in the order in which the directions
        were first given. A row on two variables reads (i, j, ai, aj, b)
        with i < j, and a row on one variable (i, i, ai, 0, b)."""
        return [UTVPIConstraint(i, j, ai, aj, b) for (i, ai, j, aj), b in self._bounds.items()]

    def copy(self) -> 'UTVPIConstraintSystem':
        """A system with the same rows that shares nothing with this one."""
        new = UTVPIConstraintSystem(self.num_vars)
        new._bounds = dict(self._bounds)
        new.has_impossible_row = self.has_impossible_row
        return new

    def to_matrix_form(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        The rows as A x <= b: A of shape (rows, num_vars) and b of shape
        (rows,).

        A system that a row has made empty carries the row 0 <= -1, so that
        the matrix form is empty as well.
        """
        rows = len(self._bounds) + self.has_impossible_row
        A = np.zeros((rows, self.num_vars))
        b = np.zeros(rows)
        for k, ((i, ai, j, aj), bound) in enumerate(self._bounds.items()):
            A[k, i] = ai
            if aj:
                A[k, j] = aj
            b[k] = bound
        if self.has_impossible_row:
            b[-1] = -1.0
        return A, b

    def template(self) -> Tuple[np.ndarray, List[tuple]]:
        """
        Every row direction this system can hold: x_i and -x_i, and for
        every pair i < j the four rows with coefficients +1 or -1 on both.

        Returns:
            (directions, keys): the directions as rows, (count, num_vars),
            and for each one the arguments of add_constraint without the
            bound.
        """
        p = self.num_vars
        eye = np.eye(p)
        first, second = np.triu_indices(p, k=1)
        blocks = [eye, -eye]
        keys = [(i, i, 1, 0) for i in range(p)] + [(i, i, -1, 0) for i in range(p)]
        for ai, aj in ((1, -1), (-1, 1), (1, 1), (-1, -1)):
            blocks.append(ai * eye[first] + aj * eye[second])
            keys += [(int(i), int(j), ai, aj) for i, j in zip(first, second)]
        return np.vstack(blocks), keys

    def to_dcs(self) -> DifferenceConstraintSystem:
        """
        Difference rows over twice the variables that hold for every point
        of this system (Theorem 7 of the reference).

        Variable i becomes the pair x+_i (index 2 i) and x-_i (index
        2 i + 1), read as x+_i = x_i and x-_i = -x_i. A row on two variables
        becomes two difference rows, and x_i <= b becomes
        x+_i - x-_i <= 2 b.
        """
        dcs = DifferenceConstraintSystem(2 * self.num_vars)
        dcs.has_impossible_row = self.has_impossible_row
        for (i, ai, j, aj), b in self._bounds.items():
            plus_i, minus_i = (2 * i, 2 * i + 1) if ai == 1 else (2 * i + 1, 2 * i)
            if aj == 0:
                # Doubling is exact; a bound that overflows is replaced by
                # the largest number on its side, which is a weaker row.
                dcs.add_constraint(plus_i, minus_i, float(np.clip(2.0 * b, -_LARGEST, np.inf)))
                continue
            plus_j, minus_j = (2 * j, 2 * j + 1) if aj == 1 else (2 * j + 1, 2 * j)
            # ai x_i + aj x_j <= b, written once from each variable.
            dcs.add_constraint(plus_i, minus_j, b)
            dcs.add_constraint(plus_j, minus_i, b)
        return dcs

    def is_feasible(self) -> bool:
        """
        Whether the system may have a point. False is a proof that it has
        none: a row that no point satisfies, or a cycle of negative cost,
        summed in exact arithmetic, among the difference rows of to_dcs.
        """
        return self.to_dcs().is_feasible()

    def variable_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        A lower and an upper bound of every variable that the rows imply,
        rounded outward; -inf and +inf where the rows give none.

        Returns:
            (lb, ub): two new vectors of num_vars entries.
        """
        nodes, tails, heads, costs = self.to_dcs()._edges()
        lower = np.full(self.num_vars, -np.inf)
        upper = np.full(self.num_vars, np.inf)
        for i in range(self.num_vars):
            # A walk from x-_i to x+_i bounds x+_i - x-_i = 2 x_i, and one
            # from x+_i to x-_i bounds -2 x_i.
            upper[i] = _half_up(_path_bounds(nodes, tails, heads, costs, 2 * i + 1)[2 * i])
            lower[i] = -_half_up(_path_bounds(nodes, tails, heads, costs, 2 * i)[2 * i + 1])
        return lower, upper

    def flow_form(self, w: np.ndarray) -> Tuple[DifferenceConstraintSystem, np.ndarray]:
        """The difference rows and the objective that flow_optimum takes for
        the objective w x over this system: the rows of to_dcs, and w / 2 on
        each x+_i and -w / 2 on each x-_i (x_i = (x+_i - x-_i) / 2)."""
        expanded = np.empty(2 * self.num_vars)
        expanded[0::2] = 0.5 * np.asarray(w, dtype=np.float64)
        expanded[1::2] = -expanded[0::2]
        return self.to_dcs(), expanded


ConstraintSystem = Union[DifferenceConstraintSystem, UTVPIConstraintSystem]


# ============================== The minimum-cost flow query ==============================

def flow_optimum(dcs: DifferenceConstraintSystem, w: np.ndarray, constant: float,
                 maximize: bool) -> Optional[float]:
    """
    The optimum of w x + constant over a system of difference rows, as the
    cost of a minimum-cost flow on the graph of the rows (Theorem 5 of the
    reference).

    Experimental and not certified. The value comes from networkx's network
    simplex on float64 data, with every cost shifted where one is negative
    and a capacity on every edge, and it is not rounded outward. It can lie
    inside the exact range or beyond it, the solve can fail to end, and a
    system without rows raises ValueError. No bound that a proof uses is
    taken from here.

    Args:
        dcs: The difference rows.
        w: One coefficient per variable.
        constant: Added to the optimum.
        maximize: True for the maximum, False for the minimum.

    Returns:
        The value, or None where the flow problem has no answer.
    """
    G = dcs.to_constraint_graph()
    sign = 1.0 if maximize else -1.0
    demands = np.zeros(G.number_of_nodes())
    demands[:dcs.num_vars] = sign * np.asarray(w, dtype=np.float64)
    # The node of the constant 0 takes what the variables leave over; in a
    # system without a row on one variable the first variable does.
    soak = dcs.num_vars if G.number_of_nodes() > dcs.num_vars else 0
    demands[soak] -= demands.sum()
    for node in range(G.number_of_nodes()):
        G.nodes[node]['demand'] = float(demands[node])
    if not np.isclose(sum(G.nodes[node]['demand'] for node in G.nodes()), 0):
        return None

    # network_simplex is given costs that are not negative: all are shifted.
    min_cost = min(data['cost'] for _, _, data in G.edges(data=True))
    cost_shift = 0.0
    if min_cost < 0:
        cost_shift = abs(min_cost) + 1e-10
        for u, v in G.edges():
            G[u][v]['cost'] += cost_shift

    # A finite capacity on every edge, above any flow the demands can need.
    capacity = G.number_of_nodes() * float(np.sum(np.abs(demands))) + 1.0
    for u, v in G.edges():
        G[u][v]['capacity'] = capacity

    count("n_mcf_solves", 1)
    try:
        flow_cost, flow = nx.network_simplex(G, demand='demand', weight='cost')
    except (nx.NetworkXUnfeasible, nx.NetworkXUnbounded):
        return None
    except nx.NetworkXError as error:
        logger.warning("The minimum-cost flow solver stopped with an error: %s", error)
        return None
    if not np.isfinite(flow_cost):
        return None
    if cost_shift > 0:
        flow_cost -= cost_shift * sum(flow[u][v] for u in flow for v in flow[u])
    return sign * (flow_cost + sign * constant)


# ============================== What the two set classes share ==============================

def checked_parts(what: str, center, generators, system: ConstraintSystem,
                  system_type: type) -> Tuple[np.ndarray, np.ndarray]:
    """
    The center and the generators of a new set as float64 copies, checked
    against each other and against the system.

    Returns:
        (center, generators): a vector of n entries and a matrix (n, p).

    Raises:
        TypeError: an array cannot be read as numbers, or the system is not
            of the type of the set.
        ValueError: an array holds NaN or an infinite entry, or the shapes
            do not fit each other.
    """
    if not isinstance(system, system_type):
        raise TypeError(
            f"The rows of a {what} are a {system_type.__name__}, got {type(system).__name__}")
    center = float64_copy("center", center, finite=True)
    generators = float64_copy("generators", generators, finite=True)
    if center.ndim == 2 and center.shape[1] == 1:
        center = center.reshape(-1)
    if center.ndim != 1:
        raise ValueError(f"The center must be a vector or a column, got an array of shape {center.shape}")
    if generators.ndim == 1:
        generators = generators.reshape(-1, 1)
    if generators.ndim != 2:
        raise ValueError(f"The generators must be a matrix, got an array of shape {generators.shape}")
    if generators.shape[0] != center.shape[0]:
        raise ValueError(
            f"Dimension mismatch: the center has {center.shape[0]} entries, "
            f"the generators have {generators.shape[0]} rows")
    if system.num_vars != generators.shape[1]:
        raise ValueError(
            f"Dimension mismatch: the rows are over {system.num_vars} variables, "
            f"the generators have {generators.shape[1]} columns")
    return center, generators


def box_parts(lb, ub) -> Tuple[np.ndarray, np.ndarray]:
    """
    The center and the half-widths of the box [lb, ub], rounded so that
    center -+ half-width holds the box.

    Returns:
        (center, half_widths): two vectors of n entries.

    Raises:
        ValueError: the bounds differ in size, a bound holds NaN or is
            infinite, or a lower bound lies above its upper bound.
    """
    lb = float64_copy("lb", lb, finite=True).reshape(-1)
    ub = float64_copy("ub", ub, finite=True).reshape(-1)
    if lb.shape != ub.shape:
        raise ValueError(f"lb and ub must have the same size, got {lb.shape[0]} and {ub.shape[0]}")
    refuse_unordered_bounds(lb, ub)
    return outward_center_radius(lb, ub)


def affine_image(what: str, center: np.ndarray, generators: np.ndarray,
                 box: Tuple[np.ndarray, np.ndarray], rounding_radius: np.ndarray,
                 W, b) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The parts of the image of a set under x -> W x + b.

    The new center W c + b and the new generators W G are computed in
    float64. The rounding of that computation is bounded and added to the
    rounding radius (n2v.sets._rounding), with the size of each variable
    read from the box of the variables.

    Returns:
        (center, generators, rounding_radius) of the image.

    Raises:
        ValueError: W is not a matrix with one column per entry of the set,
            b does not have one entry per row of W, W or b holds NaN or an
            infinite entry, or an entry of the image overflows.
    """
    W, b = affine_operands(W, b, center.shape[0], finite=True)
    with np.errstate(over='ignore', invalid='ignore'):
        new_center = W @ center
        if b is not None:
            new_center += b
        new_generators = W @ generators
    if not (np.all(np.isfinite(new_center)) and np.all(np.isfinite(new_generators))):
        raise ValueError(f"The image of the {what} under this map has an entry that overflows")
    reach = np.maximum(np.abs(box[0]), np.abs(box[1]))
    magnitude = abs_times(generators, reach, plus=np.abs(center))
    weight = 1.0 + float(np.sum(reach[np.isfinite(reach)]))
    return new_center, new_generators, radius_after_affine_map(W, b, magnitude, weight, rounding_radius)


def kernel_star(center: np.ndarray, generators: np.ndarray, system: ConstraintSystem,
                box: Tuple[np.ndarray, np.ndarray], rounding_radius: np.ndarray) -> Star:
    """
    The same set as a star: the rows of the system as the rows of the star,
    and the box of the variables as its predicate box. The box is rounded
    outward, so it cuts off no point, and it is infinite where the rows
    leave a variable unbounded.
    """
    C, d = system.to_matrix_form()
    V = np.hstack([center.reshape(-1, 1), generators])
    return Star._trusted(V, C, d.reshape(-1, 1), box[0].reshape(-1, 1).copy(), box[1].reshape(-1, 1).copy(),
                         rounding_radius=rounding_radius, token=next_token())


def interval_bounds(center: np.ndarray, generators: np.ndarray,
                    box: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    The interval estimate of c + G x: every variable taken over the box of
    the variables, rounded outward. Infinite where an entry depends on a
    variable that the rows leave unbounded.

    Returns:
        (lb, ub): two new vectors of n entries, for the stored arrays.
    """
    low, high = outward_interval_bounds(center, generators, box[0], box[1])
    return (np.asarray(low, dtype=np.float64).reshape(-1),
            np.asarray(high, dtype=np.float64).reshape(-1))


def checked_index(index, dim: int) -> int:
    """`index` as an entry of a set of dimension `dim`.

    Raises:
        ValueError: it is no whole number from 0 to dim - 1.
    """
    if isinstance(index, bool) or int(index) != index or not 0 <= index < dim:
        raise ValueError(f"Invalid index {index}, dimension is {dim}")
    return int(index)


def asks_for_flow(solver: str) -> bool:
    """Whether a range query asks for the minimum-cost flow.

    Raises:
        ValueError: `solver` is neither 'lp' nor 'mcf'.
    """
    if solver not in ('lp', 'mcf'):
        raise ValueError(f"Unknown solver {solver!r}. Must be 'lp' or 'mcf'.")
    return solver == 'mcf'


def flow_value(system: ConstraintSystem, w: np.ndarray, constant: float,
               maximize: bool) -> Optional[float]:
    """The optimum of w x + constant over a system by the minimum-cost flow
    (flow_optimum): experimental and not certified."""
    dcs, weights = system.flow_form(w)
    return flow_optimum(dcs, weights, constant, maximize)


def flow_ranges(center: np.ndarray, generators: np.ndarray, system: ConstraintSystem,
                lp_ranges: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    The range of every entry of c + G x by the minimum-cost flow
    (experimental and not certified).

    An entry for which the flow has no answer, an infinite one, or a lower
    end above the upper end is answered from `lp_ranges`.

    Returns:
        (lb, ub): two new vectors of n entries.
    """
    lb, ub = lp_ranges[0].copy(), lp_ranges[1].copy()
    for i in range(center.shape[0]):
        low = flow_value(system, generators[i], center[i], maximize=False)
        high = flow_value(system, generators[i], center[i], maximize=True)
        if low is not None and high is not None and np.isfinite(low) and np.isfinite(high) and low <= high:
            lb[i], ub[i] = low, high
    return lb, ub


def kernel_rows(center: np.ndarray, generators: np.ndarray, box: Tuple[np.ndarray, np.ndarray],
                rounding_radius: np.ndarray, H, g) -> Tuple[np.ndarray, np.ndarray]:
    """
    The half-spaces H y <= g on a set, written over its variables:
    (H G) x <= g - H c, rounded outward.

    A set with a rounding radius r is cut by H y <= g + |H| r: a point of
    the exact set that satisfies the rows can sit r away from its stored
    point (n2v.sets._rounding).

    Returns:
        (rows, bounds): (k, p) and (k,).

    Raises:
        ValueError: H does not have one column per entry of the set, or g
            does not have one entry per row of H.
    """
    dim = center.shape[0]
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    g = np.asarray(g, dtype=np.float64).reshape(-1)
    if H.ndim != 2 or H.shape[1] != dim:
        raise ValueError(f"H must be a matrix with {dim} columns, got an array of shape {H.shape}")
    if H.shape[0] != g.shape[0]:
        raise ValueError(f"H has {H.shape[0]} rows but g has {g.shape[0]} entries")
    if np.any(rounding_radius):
        g = _add_dir(g, abs_times(H, rounding_radius), 1.0)
    return outward_spec_rows(H, g, np.hstack([center.reshape(-1, 1), generators]), box[0], box[1])


def _unit_row(row: np.ndarray, bound: float) -> Optional[Tuple[List[int], List[int], float]]:
    """
    A row w x <= bound with one nonzero coefficient, or two of exactly equal
    size, as a row with coefficients of size 1: the variables, their signs,
    and the bound divided by that size, rounded up. None for every other
    row.

    The sizes must be equal as float64 numbers. Sizes that are only close
    give another row, and dividing by one of them would cut off points.
    """
    support = np.flatnonzero(row)
    if support.size not in (1, 2):
        return None
    sizes = np.abs(row[support])
    if sizes[0] != sizes[-1]:
        return None
    scaled = float(_div_dir(np.float64(bound), sizes[0], 1.0))
    return [int(k) for k in support], [int(s) for s in np.sign(row[support])], scaled


def cut_system(system: ConstraintSystem, rows: np.ndarray, bounds: np.ndarray,
               lp_solver: Optional[str]) -> ConstraintSystem:
    """
    A system of the same type that holds every point of `system` that
    satisfies rows x <= bounds.

    A row that the system can hold as it is (one variable, or two with
    coefficients of exactly equal size, and for difference rows of opposite
    sign) is added with its bound rounded up. For the other rows the result
    is the tightest system around the cut set that the certified LP layer
    gives: one LP per row direction of the system, each bound on the
    outward side of its optimum, and a direction without a usable LP bound
    keeps the bound it has. The result is then larger than the cut set.

    The cut is made empty only where a row holds nowhere, or where the LP
    layer proves that no point is left (confirm_infeasible). LPs that only
    report infeasible leave the system as it was.

    Args:
        system: The rows of the set.
        rows, bounds: The cut over the variables, (k, p) and (k,).
        lp_solver: The caller's solver; None is the one set with
            n2v.set_lp_solver.

    Returns:
        A new system.
    """
    new = system.copy()
    general = []
    for row, bound in zip(rows, bounds):
        if bound == np.inf or not np.all(np.isfinite(row)):
            # A row that holds everywhere, or one that overflowed: no cut.
            continue
        if bound == -np.inf or not np.any(row):
            new.add_zero_row(-1.0 if bound == -np.inf else bound)
            continue
        unit = _unit_row(row, bound)
        if unit is None or not new.add_unit_row(*unit):
            general.append(np.append(row, bound))
    if not general:
        return new

    general = np.array(general)
    A, b = new.to_matrix_form()
    A = np.vstack([A, general[:, :-1]])
    b = np.concatenate([b, general[:, -1]])
    lb, ub = new.variable_bounds()
    finite_box = bool(np.all(np.isfinite(lb)) and np.all(np.isfinite(ub)))
    directions, keys = new.template()
    answers = lp_bounds(list(directions), A, b, lb, ub,
                        minimize_flags=[False] * len(keys), lp_solver=lp_solver)
    reported_empty = False
    for key, answer in zip(keys, answers):
        # Without a finite box a solver can report an optimum for an LP that
        # has none, so there only a proven bound is taken.
        if answer.status == 'optimal' and (finite_box or answer.proven):
            new.add_constraint(*key, answer.value)
        reported_empty = reported_empty or answer.status == 'infeasible'
    if reported_empty and confirm_infeasible(A, b, lb, ub):
        new.add_zero_row(-1.0)
    return new
