"""A plant in closed loop with a neural network controller."""

import numbers
import os
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from n2v.nn.neural_network import NeuralNetwork
from n2v.nn.reach import ReachConfig, reach
from n2v.nncs._star_tools import enclosing_star, marked, product, proven_empty, settled, stacked
from n2v.nncs.plants import Plant, positive_integer
from n2v.reachability.ode.flow import Segment, SetGrowthError
from n2v.nncs.results import NNCSReachResult, NNCSVerifyResult, Trajectory
from n2v.sets import Star
from n2v.sets.base import ReachableSet
from n2v.specs.types import in_unsafe_region, unsafe_groups
from n2v.utils.model_preprocessing import model_number_type
from n2v.utils.verify_specification import verify_specification


def _count(n: int, what: str) -> str:
    """The number with its noun, in the plural where needed, for messages."""
    return f"{n} {what}{'' if n == 1 else 's'}"


# relax_factor is the share of the neurons without a linear program and must be above 0; this one leaves none out.
_TIGHT = ReachConfig(method='approx', relax_method='area', relax_factor=1e-9)


class NNCS:
    """A neural network control system: a plant and a network that steers it.

    At each sample time k the network reads the reference and the output of
    the plant, and its answer is the control until the next sample:

        u[k] = controller(reference, y[k - d1], y[k - d2], ...)

    The input of the network is one vector: first the reference, if there is
    one, then the outputs in the order of `delays`. An output from before the
    start is 0.

    Args:
        controller: A torch module, a NeuralNetwork, or the path of an ONNX
            file. Its input and output are flat vectors.
        plant: A plant of `n2v.nncs`.
        delays: Which outputs the network reads, as numbers of steps back.
            The default (0,) is the current output alone.

    Example:
        >>> plant = n2v.nncs.LinearODE([[0, 1], [0, 0]], [[0], [1]], control_period=0.1)
        >>> system = n2v.nncs.NNCS(controller, plant)
        >>> initial = n2v.Box([0.9, -0.1], [1.0, 0.1])
        >>> unsafe = n2v.HalfSpace([[-1, 0]], [-1.5])       # position >= 1.5
        >>> print(system.verify(initial, unsafe, steps=30))
    """

    def __init__(self, controller, plant: Plant, *, delays: Sequence[int] = (0,)) -> None:
        if isinstance(controller, (str, os.PathLike)):
            controller = NeuralNetwork.from_onnx(controller)
        elif isinstance(controller, nn.Module):
            if next(controller.children(), None) is None:
                # n2v reads the layers of a container, so a single layer needs one.
                controller = nn.Sequential(controller).train(controller.training)
            controller = NeuralNetwork(controller)
        elif not isinstance(controller, NeuralNetwork):
            raise TypeError(
                f"controller must be a torch.nn.Module, a NeuralNetwork or the path of an ONNX "
                f"file, got {type(controller).__name__}")
        if not isinstance(plant, Plant):
            raise TypeError(f"plant must be a plant of n2v.nncs, got {type(plant).__name__}")
        delays = tuple(delays)
        if (not delays or len(set(delays)) < len(delays)
                or any(not isinstance(d, numbers.Integral) or isinstance(d, bool) or d < 0 for d in delays)):
            raise ValueError(
                f"delays must be different integers of at least 0, one per output that the "
                f"controller reads, got {delays}")
        self.controller = controller
        self.plant = plant
        self.delays = tuple(int(d) for d in delays)

    def __repr__(self) -> str:
        delays = "" if self.delays == (0,) else f", delays={self.delays}"
        return f"NNCS({self.controller!r}, {self.plant!r}{delays})"

    # ------------------------------------------------------------------ #
    # Simulation
    # ------------------------------------------------------------------ #
    def simulate(self, x0, steps: int, *, reference=None) -> Trajectory:
        """Run the system from one initial state, or from several.

        The network is evaluated in its own number type and the plant in
        float64.

        Args:
            x0: One state, or one state per row.
            steps: The number of control steps.
            reference: The reference for the whole run, a vector; or one
                vector per step, as an array (steps, entries).

        Returns:
            A Trajectory; a batch of them when `x0` has two axes.
        """
        steps = positive_integer("steps", steps)
        x0 = np.asarray(x0, dtype=np.float64)
        if x0.ndim not in (1, 2) or x0.shape[-1] != self.plant.num_states:
            raise ValueError(f"The plant has {_count(self.plant.num_states, 'state')}, and x0 has the "
                             f"shape {x0.shape}")
        x = np.atleast_2d(x0)
        reference = np.zeros(0) if reference is None else np.asarray(reference, dtype=np.float64)
        if reference.ndim < 2:
            reference = np.tile(reference.reshape(1, -1), (steps, 1))
        if reference.shape[0] != steps:
            raise ValueError(f"reference has {reference.shape[0]} rows for {_count(steps, 'step')}")
        return self._run(x, np.broadcast_to(reference, (len(x),) + reference.shape), single=x0.ndim == 1)

    def _run(self, x: np.ndarray, references: np.ndarray, single: bool = False) -> Trajectory:
        """Simulate from each row of x, with references (rows, steps, entries)."""
        rows, steps = references.shape[:2]
        dtype = model_number_type(self.controller.model)
        outputs, states, controls, path = [], [x], [], [x[:, None, :]]
        for k in range(steps):
            outputs.append(x @ self.plant.C.T)
            # An output from before the start is 0, as for the sets.
            seen = [outputs[k - d] if k >= d else np.zeros_like(outputs[0]) for d in self.delays]
            given = np.hstack([references[:, k]] + seen)
            # One row at a time: a batch can round differently from a single input.
            u = np.stack([self._answer(row, dtype) for row in given])
            inside = self.plant.trajectory(x, u)
            x = inside[:, -1]
            states.append(x)
            controls.append(u)
            path.append(inside)
        parts = path[1].shape[1]
        period = self.plant.control_period
        run = (np.stack(states, axis=1), np.stack(controls, axis=1), np.concatenate(path, axis=1))
        if single:
            run = tuple(values[0] for values in run)
        return Trajectory(times=period * np.arange(steps + 1), states=run[0], controls=run[1],
                          path_times=period * (np.arange(steps * parts + 1) / parts), path_states=run[2])

    def _answer(self, given: np.ndarray, dtype: torch.dtype) -> np.ndarray:
        """The control for one input vector of the network, given in the network's own number type."""
        try:
            out = self.controller.forward(torch.as_tensor(given[None, :], dtype=dtype))
        except RuntimeError as error:
            raise ValueError(f"The controller does not take a vector of {_count(given.size, 'entry')} "
                             f"({self._input_words(given.size)}): {error}") from error
        u = out.detach().cpu().double().numpy().reshape(-1)
        self._check_controls(u.size)
        return u

    def _input_words(self, size: int) -> str:
        """How the entries of the network's input are made up, for messages."""
        outputs = self.plant.num_outputs * len(self.delays)
        return f"{size - outputs} of the reference and {outputs} of the plant's output"

    def _check_controls(self, size: int) -> None:
        """Raise if the network does not give one entry per input of the plant."""
        if size != self.plant.num_inputs:
            raise ValueError(f"The controller has {_count(size, 'output')} and the plant takes "
                             f"{_count(self.plant.num_inputs, 'input')}")

    # ------------------------------------------------------------------ #
    # Reachability
    # ------------------------------------------------------------------ #
    def reach(self, initial_set, steps: int, *, reference=None, method: str = 'approx',
              config: Optional[ReachConfig] = None, max_variables: Optional[int] = None,
              max_sets: Optional[int] = None) -> NNCSReachResult:
        """Sets that hold every state the system can reach.

        Args:
            initial_set: The set of initial states: a Box, a Star or another
                set of n2v.
            steps: The number of control steps.
            reference: The reference: a vector, or a set when it is only
                known to lie in one. The reference may take another value of
                the set at every step.
            method: 'approx' keeps one star per step and over-approximates
                the network. 'exact' splits the stars at the ReLUs, and their
                number can grow at every step.
            config: The options of the network's reach, a `ReachConfig` with
                the same method. By default 'approx' bounds the input of
                every ReLU by a linear program, since the loop feeds a loose
                set back into the network. For a large network,
                `ReachConfig(method='approx')` uses quick estimates instead.
            max_variables: Replace a star by a simpler one that holds it when
                it has more predicate variables than this. Each step adds
                some, so a long run gets slower without a limit.
            max_sets: Replace the stars of a step by one star that holds them
                all when there are more than this.

        Returns:
            An NNCSReachResult.

        Raises:
            SetGrowthError: The sets of a nonlinear plant grew without bound
                within one step.
        """
        started = time.perf_counter()
        run = self._prepare(initial_set, steps, reference, method, config, max_variables, max_sets)
        for _ in range(run.steps):
            run.advance()
        return run.result(time.perf_counter() - started)

    def _prepare(self, initial_set, steps, reference, method, config, max_variables, max_sets) -> '_ReachRun':
        """Check the arguments that `reach` and `verify` share, and set up the run."""
        n = self.plant.num_states
        if isinstance(initial_set, type) or not isinstance(initial_set, ReachableSet):
            raise TypeError(f"initial_set must be a set such as n2v.Box or n2v.Star, got "
                            f"{type(initial_set).__name__}")
        initial = initial_set.to_star()
        if initial.dim != n:
            raise ValueError(f"The plant has {_count(n, 'state')}, and the initial set has {initial.dim}")
        if method not in ('approx', 'exact'):
            raise ValueError(f"method must be 'approx' or 'exact', got {method!r}")
        if config is None:
            config = _TIGHT if method == 'approx' else ReachConfig(method='exact')
        elif config.method != method:
            raise ValueError(f"config is for the method {config.method!r}, and the method is {method!r}")
        if reference is None:
            reference = np.zeros(0)
        if isinstance(reference, ReachableSet):
            reference, _ = reference.to_star().with_finite_predicate_box()
        else:
            reference = np.asarray(reference, dtype=np.float64).reshape(-1)
            if not np.all(np.isfinite(reference)):
                raise ValueError("reference holds NaN or an infinite entry")
        limits = [None if limit is None else positive_integer(name, limit)
                  for name, limit in (("max_variables", max_variables), ("max_sets", max_sets))]
        return _ReachRun(self, initial, positive_integer("steps", steps), reference, config, *limits)

    # ------------------------------------------------------------------ #
    # Verification
    # ------------------------------------------------------------------ #
    def verify(self, initial_set, unsafe, steps: int, *, reference=None, method: str = 'approx',
               config: Optional[ReachConfig] = None, max_variables: Optional[int] = None,
               max_sets: Optional[int] = None, samples: int = 100, seed: int = 0) -> NNCSVerifyResult:
        """Can the system enter an unsafe set?

        First `samples` trajectories are simulated to find one that does.
        Then the reachable sets are computed step by step and separated from
        the unsafe set, for a continuous plant also between the samples. The
        run stops at the first time where that fails.

        Args:
            initial_set: As in `reach`.
            unsafe: The unsafe states: a HalfSpace `G x <= g`, whose rows
                hold together, or a list of HalfSpaces, any of which is
                unsafe. The other forms of a property of n2v are taken too.
            steps: The number of control steps.
            reference: As in `reach`.
            method: As in `reach`.
            config: As in `reach`.
            max_variables: As in `reach`.
            max_sets: As in `reach`.
            samples: How many trajectories to simulate; 0 for none.
            seed: The seed of the samples.

        Returns:
            An NNCSVerifyResult.
        """
        started = time.perf_counter()
        groups = unsafe_groups(unsafe)
        if groups[0][0].dim != self.plant.num_states:
            raise ValueError(f"The plant has {_count(self.plant.num_states, 'state')}, and the unsafe "
                             f"set is over {groups[0][0].dim}")
        run = self._prepare(initial_set, steps, reference, method, config, max_variables, max_sets)

        def answer(verdict, reason, at=None, counterexample=None):
            seconds = time.perf_counter() - started
            return NNCSVerifyResult(verdict, reason, at, counterexample,
                                    None if verdict == 'SAT' else run.result(seconds), seconds)

        samples = positive_integer("samples", samples, least=0)
        try:
            found = self._search(run, groups, samples, seed) if samples else None
        except SetGrowthError as error:
            return answer('UNKNOWN', str(error))
        if found is not None:
            trajectory, at = found
            return answer('SAT', f"a simulated trajectory is unsafe at time {at:g}", at, trajectory)

        spec = [{'Hg': group} for group in groups]
        if not _missed(run.states[0], spec):
            return answer('UNKNOWN', "the initial set was not separated from the unsafe set", 0.0)
        for k in range(run.steps):
            try:
                segments = run.advance()
            except SetGrowthError as error:
                return answer('UNKNOWN', str(error), float(run.times[k]))
            for segment in segments:
                if not _missed([segment.to_star()], spec):
                    return answer('UNKNOWN', f"the sets between time {segment.start_time:g} and "
                                  f"{segment.end_time:g} were not separated from the unsafe set",
                                  segment.start_time)
            # A segment holds its own end, so a continuous plant is done.
            if not segments and not _missed(run.states[-1], spec):
                at = run.times[len(run.states) - 1]
                return answer('UNKNOWN', f"the sets at time {at:g} were not separated from the unsafe "
                              f"set", float(at))
        return answer('UNSAT', f"no reachable state of {_count(run.steps, 'step')} is unsafe")

    def _search(self, run: '_ReachRun', groups, samples: int, seed: int) -> Optional[Tuple[Trajectory, float]]:
        """The first simulated trajectory with an unsafe state, and the time
        of that state."""
        points = _points(run.initial, samples, seed)
        if len(points) == 0:
            return None
        if isinstance(run.reference, Star):
            drawn = _points(run.reference, len(points) * run.steps, seed + 1)
            if len(drawn) == 0:
                return None
            order = np.random.default_rng(seed).integers(len(drawn), size=(len(points), run.steps))
            # Every trajectory takes another value of the reference at every step, as the sets allow.
            references = drawn[order]
        else:
            references = np.broadcast_to(run.reference, (len(points), run.steps, run.reference.size))
        batch = self._run(points, references)
        for i, path in enumerate(batch.path_states):
            for j, state in enumerate(path):
                if in_unsafe_region(state, groups):
                    return (Trajectory(batch.times, batch.states[i], batch.controls[i],
                                       batch.path_times, path), float(batch.path_times[j]))
        return None


def _missed(stars: Sequence[Star], spec) -> bool:
    """Whether no star meets the unsafe set. No star is no state at all."""
    return not stars or verify_specification(list(stars), spec).verdict == 'UNSAT'


def _points(star: Star, count: int, seed: int) -> np.ndarray:
    """Points of a star to simulate from: corners of a box, and samples."""
    rng = np.random.default_rng(seed)
    if star.num_generators == 0:
        return star.V[:, 0][None, :] if not star.is_empty() else np.zeros((0, star.dim))
    if hasattr(star, '_raw_lb'):
        lb, ub = star._raw_lb, star._raw_ub
        wide = np.flatnonzero(ub > lb)
        corners = np.tile(lb, (min(count // 2, 2 ** min(wide.size, 30)), 1))
        # All corners if there are few enough, otherwise random ones.
        if 2 ** min(wide.size, 30) <= count // 2:
            bits = (np.arange(len(corners))[:, None] >> np.arange(wide.size)) & 1
        else:
            bits = rng.integers(2, size=(len(corners), wide.size))
        corners[:, wide] = np.where(bits, ub[wide], lb[wide])
        return np.vstack([corners, rng.uniform(lb, ub, size=(count - len(corners), lb.size))])
    return star.sample(count, seed=seed)


class _ReachRun:
    """The state of one reach computation, one control step at a time.

    Each star of the current step is over the vector (x[k], y[k-1], ...,
    y[k-D]), where D is the largest delay.
    """

    def __init__(self, system: NNCS, initial: Star, steps: int, reference, config: ReachConfig,
                 max_variables: Optional[int], max_sets: Optional[int]) -> None:
        self.system, self.plant = system, system.plant
        self.initial, self.steps, self.reference, self.config = initial, steps, reference, config
        self.max_variables, self.max_sets = max_variables, max_sets
        self.times = self.plant.control_period * np.arange(steps + 1)
        n, p, depth = self.plant.num_states, self.plant.num_outputs, max(system.delays)
        self.exact = config.method == 'exact' and self.plant.exact_step

        # Rows that read parts of the vector (x, history).
        size = n + p * depth
        # `_read_state` gives x[k], `_read_outputs` the outputs that the network reads, and `_read_history`
        # the outputs (y[k], ..., y[k-D+1]) that the next step still needs.
        self._read_state = np.eye(n, size)
        outputs = [np.hstack([self.plant.C, np.zeros((p, p * depth))])]
        outputs += [np.eye(p, size, n + p * i) for i in range(depth)]
        self._read_outputs = np.vstack([outputs[d] for d in system.delays])
        self._read_history = np.vstack(outputs[:depth]) if depth else np.zeros((0, size))

        start, empty = initial.with_finite_predicate_box()
        if not empty and start.num_generators:
            empty = proven_empty(start)
        self.states: List[Tuple[Star, ...]] = [() if empty else (initial,)]
        self.controls: List[Tuple[Star, ...]] = []
        self.segments: List[Segment] = []
        self._current = [] if empty else [marked(start.affine_map(np.eye(size, n)))]

    def advance(self) -> List[Segment]:
        """Compute one control step. Returns its segments."""
        controls, following, segments = [], [], []
        for star in map(settled, self._reduced(self._current)):
            n = star.dim
            for joint in self._with_control(star):
                size = joint.dim
                controls.append(joint.affine_map(np.eye(size - n, size, n)))
                # `joint` is over (x, history, u). The plant needs (x, u).
                pair = joint.affine_map(np.vstack([
                    np.hstack([self._read_state, np.zeros((self.plant.num_states, size - n))]),
                    np.eye(size - n, size, n)]))
                end, inside = self.plant.reach_step(pair, len(self.controls))
                segments += inside
                if len(self._read_history):
                    # Append the outputs that later steps read. They are put on top, so that they stay linked
                    # with the variables of `joint`, and rolled below the state.
                    end, _ = stacked(joint.affine_map(np.hstack(
                        [self._read_history, np.zeros((len(self._read_history), size - n))])), end)
                    h = len(self._read_history)
                    end = end.affine_map(np.roll(np.eye(end.dim), h, axis=1))
                following.append(end)
        self._current = following
        self.states.append(tuple(star if star.dim == self.plant.num_states
                                 else star.affine_map(self._read_state) for star in following))
        self.controls.append(tuple(controls))
        self.segments += segments
        return segments

    def _with_control(self, star: Star) -> List[Star]:
        """The vector of the star with the control below it."""
        W = self._read_outputs
        if isinstance(self.reference, Star):
            # The reference may change at every step, so each step gets variables of its own for it.
            pair = marked(product(star, self.reference))
            r = self.reference.dim
            reads = np.vstack([np.eye(r, pair.dim, star.dim), np.hstack([W, np.zeros((len(W), r))])])
            given = pair.affine_map(reads)
            star = pair.affine_map(np.eye(star.dim, pair.dim))
        else:
            r = self.reference.size
            given = star.affine_map(np.vstack([np.zeros((r, star.dim)), W]),
                                    np.concatenate([self.reference, np.zeros(len(W))]))
        answer = self._network(given)
        joints = []
        for u in answer:
            self.system._check_controls(u.dim)
            joint, linked = stacked(star, u)
            self.exact = self.exact and linked
            joints.append(joint)
        self.exact = self.exact and answer.exact
        return joints

    def _network(self, given: Star):
        """The output stars of the network, with a clear message if its input has another size."""
        try:
            return reach(self.system.controller, given, self.config.method, config=self.config)
        except (RuntimeError, ValueError) as error:
            # Tell a controller of another size from a failure of the reach.
            self.system._answer(np.zeros(given.dim), model_number_type(self.system.controller.model))
            raise error

    def _reduced(self, stars: List[Star]) -> List[Star]:
        """The stars within the limits `max_sets` and `max_variables`. A star that is replaced makes the result
        inexact.
        """
        if self.max_sets is not None and len(stars) > self.max_sets:
            hull = enclosing_star(stars)
            self.exact = False
            return [] if hull is None else [marked(hull)]
        if self.max_variables is None:
            return stars
        out = []
        for star in stars:
            if star.num_generators > self.max_variables:
                self.exact = False
                star = enclosing_star([star])
                if star is None:
                    continue
                star = marked(star)
            out.append(star)
        return out

    def result(self, seconds: float) -> NNCSReachResult:
        """What has been computed so far, as `verify` may stop early."""
        done = len(self.states)
        return NNCSReachResult(self.times[:done], tuple(self.states), tuple(self.controls),
                               tuple(self.segments), self.config.method, self.exact, seconds)
