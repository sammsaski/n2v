"""
Branch and bound over ReLU phases, with one LP per node, for small networks.

The triangle relaxation of all crossing neurons is one linear program over
the predicate variables ``a`` of the input and one variable ``y`` per
crossing neuron. A split keeps this program and only tightens one bound: the
phase "off" sets ``y <= 0``, the phase "on" turns the upper side of the
triangle into ``y <= z``, where ``z`` is the input of the neuron. So the
solver keeps its basis from node to node, and a node costs a few pivots. For
one hidden layer all splits together describe the network exactly.

Soundness. ``z`` is the stored value of the star, without its rounding
radius, as in the ReLU rule of the star itself. For every input point there
is a point of the program with ``y = relu(z)`` everywhere. It satisfies "off"
where ``z <= 0`` and "on" where ``z >= 0``, so the two children cover their
parent. The distance from the stored values to the exact outputs is the
rounding radius, which is part of the rows of the unsafe region
(``Star.intersect_half_space``). Smaller triangles (``_Program.tighten``) hold
for the points of the unsafe region, and only these matter. The solver only
proposes: a node is closed, and a triangle drawn, by ``ns_bound``, a bound on
the original arrays that holds for any multipliers and includes its own
rounding. A counterexample is a point of the input set whose output, computed
by the model, lies in the region.
"""

from __future__ import annotations

import time
from typing import List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from n2v.nn.layer_ops.relu_reach import relu_star_approx
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.refine.bab import _eval_mode_model, _finite_input_star, _require_float64_model
from n2v.refine.reach_relaxed import LinearLayer, ReluLayer, extract_layers
from n2v.refine.types import LinearSpec, RefineResult, Status
from n2v.refine.witness import is_true_counterexample, violation_lp
from n2v.sets.star import Star
from n2v.utils import lpsolver as lp
from n2v.utils.lpsolver import LPFailure, _farkas_certified_empty
from n2v.utils.ns_certificate import _add_dir, ns_bound, outward_interval_slack, require_gradual_underflow

_OFF, _ON = -1, 1
# A tree with more nodes than this gets smaller triangles, in rounds, for at
# most this share of the time that is left.
_SMALL_TREE, _ROUNDS, _TIGHTEN_SHARE = 50, 3, 0.1


class _Crossing(NamedTuple):
    """The crossing neurons of all layers: neuron i has the variable
    ``column[i]`` and the input ``center[i] + generators[i] @ x``, which lies
    between ``lower[i]`` and ``upper[i]``. The rows of the input set,
    ``rows x <= ends``, hold as well."""

    column: np.ndarray
    center: np.ndarray
    generators: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    rows: np.ndarray
    ends: np.ndarray


def _relaxed(input_star: Star, layers, most: int) -> Optional[Tuple[Star, _Crossing]]:
    """The triangle relaxation of the network, or None with more than ``most``
    crossing neurons or a layer that is neither Linear nor ReLU."""
    star, parts, count = input_star, [], 0
    for layer in layers:
        if isinstance(layer, LinearLayer):
            star = star.affine_map(layer.W, layer.b)
            continue
        if not isinstance(layer, ReluLayer):
            return None
        lower, upper = (np.ravel(end) for end in star._stored_estimate())
        cross = np.flatnonzero((lower < 0.0) & (upper > 0.0))
        k, m = star.num_generators, cross.size
        count += m
        if count > most:
            return None
        center, generators = star.V[cross, 0], star.V[cross, 1:]
        [star] = relu_star_approx(None, [star], NodeInputs(), RuleOptions())
        # The rows below rely on one new variable per crossing neuron.
        if star.num_generators != k + m or not np.array_equal(star.V[cross, 1:], np.eye(m, k + m, k=k)):
            return None
        parts.append((k + np.arange(m), center, generators, lower[cross], upper[cross]))
    total = star.num_generators
    return star, _Crossing(
        np.concatenate([p[0] for p in parts] or [np.zeros(0, dtype=int)]),
        np.concatenate([p[1] for p in parts] or [np.zeros(0)]),
        np.vstack([np.pad(p[2], ((0, 0), (0, total - p[2].shape[1]))) for p in parts] or [np.zeros((0, total))]),
        *(np.concatenate([p[k] for p in parts] or [np.zeros(0)]) for k in (3, 4)),
        np.pad(input_star.C, ((0, 0), (0, total - input_star.num_generators))), np.ravel(input_star.d))


def _minimum(solver, cost, A, b, lower, upper) -> Tuple[float, Optional[np.ndarray]]:
    """(bound, x) of the LP that the solver holds: a proven lower bound on
    ``cost x`` under ``A x <= b`` and the box, inf when it is proven empty and
    -inf when nothing is proven, and the point of the solver, if any. The last
    rows of A are the other sides of the last rows of the solver."""
    def both_sides(y):
        sides = b.size - y.size
        return np.concatenate([y, -y[y.size - sides:]])
    solver.run()
    status = solver.getModelStatus()
    if status == lp.highspy.HighsModelStatus.kInfeasible:
        _, has_ray, ray = solver.getDualRay()
        empty = has_ray and _farkas_certified_empty(A, b, lower, upper, both_sides(np.asarray(ray)))
        return (np.inf if empty else -np.inf), None
    if status != lp.highspy.HighsModelStatus.kOptimal:
        return -np.inf, None
    solution = solver.getSolution()
    dual = both_sides(-np.asarray(solution.row_dual))
    use = dual > 0.0                                        # a row left out only weakens the bound
    bound = ns_bound(cost, dual[use], A[use], b[use], lower, upper, minimize=True)
    return (bound if np.isfinite(bound) else -np.inf), np.asarray(solution.col_value)


def _ends(empty, low, high) -> Tuple[np.ndarray, np.ndarray]:
    """The two ends of rows of a solver: none for an empty row."""
    return np.where(empty, -np.inf, low), np.where(empty, np.inf, high)


class _Program:
    """The LP of one unsafe region: the smallest value of one of its rows
    under the others, the triangles and the phases."""

    def __init__(self, star: Star, crossing: _Crossing, spec: LinearSpec):
        self.crossing, p = crossing, spec.g.size
        cut = star.intersect_half_space(spec.G, spec.g)
        rows, ends = np.asarray(cut.C)[-p:], np.asarray(cut.d).ravel()[-p:]
        self.lower, self.upper = star.predicate_lb.ravel(), star.predicate_ub.ravel().copy()
        least = np.where(rows > 0, rows * self.lower, rows * self.upper).sum(axis=1) - ends
        first = int(np.argmax(least))                       # any row is sound; this one is the farthest away
        others = np.arange(p) != first
        self.cost, self.end = rows[first], ends[first]
        self._always = np.vstack([crossing.rows, rows[others]]), np.concatenate([crossing.ends, ends[others]])
        self.columns = crossing.column.astype(np.int32)
        self.on = -crossing.generators
        self.on[np.arange(self.columns.size), self.columns] += 1.0      # was 0: z does not depend on its own y
        # The ends of z over the points of the region, and the phases that follow.
        self.low, self.high = crossing.lower.copy(), crossing.upper.copy()
        self.fixed = np.zeros(self.columns.size, dtype=np.int8)
        self._load()

    def _load(self) -> None:
        """Write the rows for the present ends of z, and give them to the
        solver. An open neuron has three: 0 <= y - z <= -low, which holds
        for y = relu(z) and z >= low, and the face y <= a (z - low)."""
        c, m = self.crossing, self.columns.size
        # The face as in the ReLU rule of a star: the slope is raised over its
        # rounding, and the slack covers the rounding of the row.
        some = np.flatnonzero(self.fixed == 0)
        low, high, center = self.low[some], self.high[some], c.center[some]
        with np.errstate(over="ignore"):
            width = high - low
        a = high / width
        wide = np.isinf(width)                              # the ends are finite and their difference is not
        a[wide] = (0.5 * high[wide]) / (0.5 * high[wide] - 0.5 * low[wide])
        a = np.nextafter(a * (1.0 + 2.0 ** -50), np.inf)    # the step covers a slope below the normal numbers
        faces = -a[:, None] * c.generators[some]
        ends = a * center - a * low + outward_interval_slack(np.abs(a * center) + np.abs(a * low), faces,
                                                             self.lower, self.upper)
        faces[np.arange(some.size), self.columns[some]] += 1.0
        self.A = np.vstack([self._always[0], faces, self.on, -self.on])
        self.b = np.concatenate([self._always[1], ends, _add_dir(c.center, -np.minimum(self.low, 0.0), 1.0),
                                 -c.center])
        self.rows = np.arange(self.b.size - 2 * m, self.b.size - m, dtype=np.int32)
        self.solver, self._empty = self._solver(self.A, self.b, self.upper, self.cost)
        self.usable = self.solver is not None and all(
            np.isfinite(v).all() for v in (self.A, self.b, self.cost, self.end, self.lower, self.upper))

    def _solver(self, A, b, upper, cost):
        """(solver, empty): a solver with the rows A x <= b, the last ones as
        other sides, and which of its rows are empty. The solver leaves out a
        row with an entry that it takes for infinite. Such a row is given as
        an empty row without ends, which keeps the positions of the others. A
        row less only weakens what the solver proposes. The solver is None
        when it does not hold every row."""
        m = self.columns.size
        solver, count = lp._new_highs(presolve=False), b.size - m
        solver.addVars(cost.size, self.lower, upper)
        rows = A[:count]
        empty = np.abs(rows).max(axis=1, initial=0.0) >= solver.getOptionValue("large_matrix_value")[1]
        lp._add_le_rows(solver, np.where(empty[:, None], 0.0, rows), np.where(empty, np.inf, b[:count]))
        if solver.getNumRow() != count:
            return None, empty
        if m:
            sides = np.arange(count - m, count, dtype=np.int32)
            solver.changeRowsBounds(m, sides, *_ends(empty[sides], -b[count:], b[count - m:count]))
        solver.changeColsCost(cost.size, np.arange(cost.size, dtype=np.int32), cost)
        return solver, empty

    def limits(self, phases: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(upper, b): the upper ends of the variables and of the rows under
        the phases."""
        off, on = ((phases == phase) | (self.fixed == phase) for phase in (_OFF, _ON))
        upper, b = self.upper.copy(), self.b.copy()
        upper[self.columns[off]] = 0.0
        b[self.rows[on]] = self.crossing.center[on]
        return upper, b

    def node(self, phases: np.ndarray, seconds: float) -> Tuple[bool, Optional[np.ndarray]]:
        """(closed, point): whether the node holds no point of the region, and
        otherwise the point the solver proposes, if it has one."""
        upper, b = self.limits(phases)
        if self.columns.size:
            self.solver.changeColsBounds(self.columns.size, self.columns, self.lower[self.columns],
                                         upper[self.columns])
            self.solver.changeRowsBounds(self.rows.size, self.rows,
                                         *_ends(self._empty[self.rows], self.crossing.center, b[self.rows]))
        self.solver.setOptionValue("time_limit", self.solver.getRunTime() + max(seconds, 1e-3))
        bound, x = _minimum(self.solver, self.cost, self.A, b, self.lower, upper)
        return bound > self.end, x

    def tighten(self, until: float) -> bool:
        """Smaller triangles, from the smallest and the largest z of every
        open neuron over the points of the region: two LPs per neuron, with
        the row of the objective among the rows. Stops at the time ``until``.
        True when no point of the region is left."""
        upper, b = self.limits(self.fixed)
        A, b = np.vstack([self.cost, self.A]), np.append(self.end, b)
        (solver, _), every = self._solver(A, b, upper, self.cost), np.arange(self.cost.size, dtype=np.int32)
        if solver is None:
            return False
        c = self.crossing
        for i in np.flatnonzero(self.fixed == 0):
            for sign in (1.0, -1.0):
                now = time.monotonic()
                if now >= until:
                    break
                cost = sign * c.generators[i]
                solver.changeColsCost(every.size, every, cost)
                solver.setOptionValue("time_limit", solver.getRunTime() + until - now)
                bound, _ = _minimum(solver, cost, A, b, self.lower, upper)
                if bound == np.inf:
                    return True
                if sign > 0:
                    self.low[i] = max(self.low[i], _add_dir(c.center[i], bound, -1.0))
                else:
                    self.high[i] = min(self.high[i], _add_dir(c.center[i], -bound, 1.0))
        self.fixed = np.where(self.high <= 0.0, _OFF, np.where(self.low >= 0.0, _ON, 0)).astype(np.int8)
        self.upper[self.columns] = np.minimum(self.upper[self.columns], np.maximum(self.high, 0.0))
        self._load()
        return False

    def split(self, phases: np.ndarray, x: np.ndarray) -> Optional[Tuple[int, int]]:
        """(neuron, phase): the open neuron to split at the point x, and its
        phase there. "Off" moves y down by y, "on" by y - z. Both children
        must be closed in the end, so the product of the two effects on the
        objective decides, and where the objective takes no part, the product
        of the two moves."""
        c = self.crossing
        y, z = x[c.column], c.center + c.generators @ x
        both = np.where((phases == 0) & (self.fixed == 0) & (y > 0.0) & (y > z), y * (y - z), 0.0)
        for score in (both * np.minimum(self.cost[c.column], 0.0) ** 2, both):
            if score.size and score.max() > 0.0:
                neuron = int(np.argmax(score))
                return neuron, _ON if z[neuron] > 0.0 else _OFF
        return None


def verify_refine_phases(input_star: Star, model, spec: Union[LinearSpec, Sequence[LinearSpec]], *,
                         time_budget: Optional[float] = None, node_budget: int = 1_000_000,
                         max_crossing: int = 1000) -> RefineResult:
    """Decide a small Linear and ReLU network by splits of its ReLU phases.

    Args:
        input_star: The input set.
        model: A float64 ``nn.Sequential`` of Linear and ReLU layers.
        spec: One unsafe region ``{y : G y <= g}``, or a list of them (unsafe
            is an output in any of the list). Each region of a list has its
            own tree and an equal share of the time that is left.
        time_budget: Seconds, or None. Checked before every node, and one LP
            stops when the time is up.
        node_budget: The largest number of nodes.
        max_crossing: With more crossing neurons in the first relaxation the
            answer is UNKNOWN, because the program would be too large.

    Returns:
        UNSAT when every region is refuted, SAT with a point of the input set
        whose output lies in a region, UNKNOWN otherwise.

    Raises:
        TypeError: the model is not float64, or no chain of plain layers.
    """
    _require_float64_model(model, "verify_refine_phases")
    model = _eval_mode_model(model)
    require_gradual_underflow()
    input_star, decided = _finite_input_star(input_star, None, "verify_refine_phases")
    if decided is not None:
        return RefineResult(decided, 0, 0)
    relaxed = _relaxed(input_star, extract_layers(model), max_crossing)
    if relaxed is None:
        return RefineResult(Status.UNKNOWN, 0, 0)
    specs = [spec] if isinstance(spec, LinearSpec) else list(spec)
    end = np.inf if time_budget is None else time.monotonic() + time_budget
    nodes = depth = 0
    proved = True
    for index, region in enumerate(specs):
        now = time.monotonic()
        result = _search(relaxed, input_star, model, region, now + (end - now) / (len(specs) - index),
                         node_budget - nodes)
        nodes, depth = nodes + result.nodes, max(depth, result.max_depth)
        if result.status is Status.SAT:
            return RefineResult(Status.SAT, nodes, depth, counterexample_x=result.counterexample_x)
        proved &= result.status is Status.UNSAT
    return RefineResult(Status.UNSAT if proved else Status.UNKNOWN, nodes, depth)


def _deepest(star: Star, program: _Program, phases: np.ndarray, spec: LinearSpec, input_star: Star,
             model) -> Optional[np.ndarray]:
    """The point of the node that lies deepest in the region, if it is a
    counterexample."""
    upper, b = program.limits(phases)
    try:
        found = violation_lp(Star(star.V, program.A, b[:, None], program.lower, upper), spec, include_Cd=True)
    except LPFailure:
        return None
    if found is None:
        return None
    k = input_star.num_generators
    unsafe, point, _ = is_true_counterexample(np.clip(found[0][:k], program.lower[:k], upper[:k]), input_star, model,
                                              spec)
    return point if unsafe else None


def _search(relaxed: Tuple[Star, _Crossing], input_star: Star, model, spec: LinearSpec, end: float,
            node_budget: int) -> RefineResult:
    """The tree of one region, depth first."""
    program = _Program(*relaxed, spec)
    if not program.usable:
        return RefineResult(Status.UNKNOWN, 0, 0)
    inputs = input_star.num_generators
    pending: List[np.ndarray] = [np.zeros(relaxed[1].column.size, dtype=np.int8)]
    nodes = depth = 0
    while pending:
        now = time.monotonic()
        if nodes >= node_budget or now >= end:
            return RefineResult(Status.UNKNOWN, nodes, depth)
        if nodes == _SMALL_TREE:
            until = now + _TIGHTEN_SHARE * (end - now)
            if any(program.tighten(until) for _ in range(_ROUNDS)):
                return RefineResult(Status.UNSAT, nodes, depth)
            if not program.usable:
                return RefineResult(Status.UNKNOWN, nodes, depth)
            now = time.monotonic()
        phases = pending.pop()
        nodes, depth = nodes + 1, max(depth, int(np.count_nonzero(phases)))
        closed, x = program.node(phases, end - now)
        if closed:
            continue
        if x is None:
            return RefineResult(Status.UNKNOWN, nodes, depth)
        a = np.clip(x[:inputs], program.lower[:inputs], program.upper[:inputs])
        unsafe, point, _ = is_true_counterexample(a, input_star, model, spec)
        if unsafe:
            return RefineResult(Status.SAT, nodes, depth, counterexample_x=point)
        choice = program.split(phases, x)
        if choice is None:
            # The program is exact at x, but x lies on the edge of the region
            # and misses it by rounding. The point deepest inside may not.
            point = _deepest(relaxed[0], program, phases, spec, input_star, model)
            return RefineResult(Status.UNKNOWN if point is None else Status.SAT, nodes, depth, counterexample_x=point)
        neuron, there = choice
        for phase in (-there, there):       # the phase at the point comes first: a counterexample is likely near it
            child = phases.copy()
            child[neuron] = phase
            pending.append(child)
    return RefineResult(Status.UNSAT, nodes, depth)
