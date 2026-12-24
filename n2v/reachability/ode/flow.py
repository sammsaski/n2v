"""The sets that an ordinary differential equation carries a star to.

`LinearFlow` steps x' = A x + B u + c with the matrix exponential.
`NonlinearFlow` replaces x' = f(x, u) by its linearization at the middle of
the states and bounds what that leaves out, over a box that holds every
state of the step (conservative linearization, Althoff, Stursberg and Buss
2008). Both act on a star of the pairs (x, u), so the dependence of the
states on the constant inputs u is kept, and both give the sets between the
ends of the substeps as well. The plants of `n2v.nncs` and the rule of a
`NeuralODE` layer use them.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from n2v.errors import N2VError
from n2v.reachability.ode.intervals import Interval, PoleError, matrix_times
from n2v.reachability.ode.matrix_exponential import exponential, multiply
from n2v.sets import Box, Star
from n2v.sets._rounding import abs_times, widened
from n2v.utils.ns_certificate import _add_dir, _mul_dir, rounded_sum_error


class SetGrowthError(N2VError, ArithmeticError):
    """No bounded set was found that holds the states of one step. The
    states can escape to infinity, or the set is too large for the step."""


def widen_star(star: Star, radius: np.ndarray) -> Star:
    """The star, with `radius` added to its rounding radius."""
    if not np.any(radius):
        return star
    return Star._trusted(star.V, star.C, star.d, star.predicate_lb, star.predicate_ub,
                         rounding_radius=_add_dir(star.rounding_radius, radius, 1.0))


@dataclass(frozen=True, eq=False)
class Segment:
    """The states of a continuous plant between two sample times.

    Every state between `start_time` and `end_time` lies in the convex hull
    of `start` and `end`, moved by at most `error` in each entry.

    Attributes:
        start: The states at the start.
        end: The states at the end, over the same predicate variables.
        error: How far a trajectory can leave the straight line between its
            two ends, one number per state.
        start_time: The time of the start.
        end_time: The time of the end.
        step: The control step that the segment belongs to, from 0.
        substep: The number of the segment within the step, from 0.
    """
    start: Star
    end: Star
    error: np.ndarray
    start_time: float
    end_time: float
    step: int
    substep: int

    def bounds(self, W=None) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of the state, or of W x, over the segment.

        Args:
            W: One row per expression, one column per state; None for the
                state itself.

        Returns:
            (lb, ub): two vectors.
        """
        ends = [star if W is None else star.affine_map(np.atleast_2d(np.asarray(W, dtype=np.float64)))
                for star in (self.start, self.end)]
        return self.hull(*(star.bounds() for star in ends), W)

    def hull(self, start, end, W=None) -> Tuple[np.ndarray, np.ndarray]:
        """`bounds` from the bounds (lb, ub) of the two ends."""
        error = self.error
        if W is not None:
            error = abs_times(np.atleast_2d(np.asarray(W, dtype=np.float64)), error)
        return widened(np.minimum(start[0], end[0]), np.maximum(start[1], end[1]), error)

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of the state over the segment, without an LP."""
        return self.hull(self.start.estimate_bounds(), self.end.estimate_bounds())

    def to_star(self) -> Star:
        """One star that holds every state of the segment."""
        return self.start.convex_hull(self.end).minkowski_sum(Box(-self.error, self.error).to_star())


def with_box(star: Star, radius: np.ndarray) -> Star:
    """The star, widened by [-radius, radius], as one new variable per entry."""
    k, rows = star.dim, star.C.shape[0]
    return Star._trusted(
        np.hstack([star.V, np.diag(radius)]), np.hstack([star.C, np.zeros((rows, k))]), star.d,
        np.vstack([star.predicate_lb, -np.ones((k, 1))]), np.vstack([star.predicate_ub, np.ones((k, 1))]),
        rounding_radius=star.rounding_radius)


def require_finite(*arrays) -> None:
    """Raise if a bound is infinite or NaN, since every set after it would be useless."""
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise SetGrowthError(
            "The states of one step were not enclosed by a bounded set. More substeps, a smaller "
            "initial set or fewer steps can help")


def translated(step, *arguments):
    """The answer of `step`, with a pole or an overflow as a SetGrowthError."""
    try:
        return step(*arguments)
    except (PoleError, OverflowError) as error:
        raise SetGrowthError(f"The sets reached a point where the next step has no bound: {error}") from error


class LinearFlow:
    """The flow of x' = A x + B u + c with a constant u.

    Args:
        equation: The matrix [A, B, c], one row per state.
        spread: How far each entry of the true matrix may be from that of
            `equation`; None for the matrix itself.
        duration: The length of one step.
        substeps: In how many parts a step is cut.

    Attributes:
        maps: For the end of each part, the state as a map of (x, u, 1): a
            matrix and the largest error of each of its entries.
    """

    def __init__(self, equation: np.ndarray, spread: Optional[np.ndarray], duration: float,
                 substeps: int) -> None:
        n, size = equation.shape
        spread = np.zeros((n, size)) if spread is None else spread
        self.num_states, self.duration, self.substeps = n, duration, substeps
        A = equation[:, :n]
        # (x, u, 1) solves a linear equation without input: u and 1 stay as they are.
        M = np.zeros((size, size))
        M[:n] = equation
        M_spread = np.zeros((size, size))
        M_spread[:n] = spread
        states = [exponential(M, duration, substeps, i, M_spread)
                  for i in range(substeps + 1)]
        # x''(t) = A x'(t) = A (A x(t) + B u + c), at the start of each part.
        second = multiply((A, spread[:, :n]), (equation, spread))
        self.maps = [(mid[:n], rad[:n]) for mid, rad in states[1:]]
        self._second = [multiply(second, state) for state in states[:-1]]
        # x'' solves v' = A v, so within a part it grows by exp(|A| h) at most.
        mid, rad = exponential(np.abs(A), duration, substeps, spread=spread[:, :n])
        self._growth = _add_dir(np.abs(mid), rad, 1.0)

    def reach(self, joint: Star, step: int = 0) -> Tuple[Star, List[Segment]]:
        """The states one step later over the predicate variables of `joint`,
        a star of pairs (x, u), and the states in between."""
        lb, ub = joint.estimate_bounds()
        size = np.append(np.maximum(np.abs(lb), np.abs(ub)), 1.0)

        def image(mid, rad):
            return widen_star(joint.affine_map(mid[:, :-1], mid[:, -1]), abs_times(rad, size))

        # The square of the length of a part over 8. Every step is rounded up, so it is never 0.
        length = _mul_dir(self.duration / self.substeps, 1.0 + 2.0 ** -51, 1.0)
        eighth = _mul_dir(_mul_dir(length, length, 1.0), 0.125, 1.0)
        start = joint.affine_map(np.eye(self.num_states, joint.dim))
        segments = []
        for i in range(self.substeps):
            end = image(*self.maps[i])
            low, high = image(*self._second[i]).estimate_bounds()
            bend = abs_times(self._growth, np.maximum(np.abs(low), np.abs(high)))
            segments.append(Segment(
                start, end, _mul_dir(eighth, bend, 1.0),
                self.duration * (step + i / self.substeps),
                self.duration * (step + (i + 1) / self.substeps), step, i))
            start = end
        return start, segments


class NonlinearFlow:
    """The flow of x' = f(x, u) with a constant u.

    Args:
        dynamics: What gives ranges of f and of its derivatives
            (n2v.reachability.ode.dynamics).
        num_states: The number of states.
        duration: The length of one step.
        substeps: In how many parts a step is cut. f is linearized once per
            part.
    """

    def __init__(self, dynamics, num_states: int, duration: float, substeps: int) -> None:
        self.dynamics, self.num_states = dynamics, num_states
        self.duration, self.substeps = duration, substeps

    def reach(self, joint: Star, step: int = 0, between: bool = True) -> Tuple[Star, List[Segment]]:
        """The states one step later, over the predicate variables of `joint`,
        a star of pairs (x, u), and one more per state; and the states in
        between, unless `between` is False.

        Raises:
            SetGrowthError: No bounded set was found.
        """
        return translated(self._reach, joint, step, between)

    def _reach(self, joint: Star, step: int, between: bool) -> Tuple[Star, List[Segment]]:
        """`reach`, where a pole or an overflow still has its own exception."""
        n, dim = self.num_states, joint.dim
        # The length of a part, rounded up, and its square over 8.
        length = _mul_dir(self.duration / self.substeps, 1.0 + 2.0 ** -51, 1.0)
        eighth = _mul_dir(_mul_dir(length, length, 1.0), 0.125, 1.0)
        known = Interval(*joint.bounds())
        require_finite(known.lo, known.hi)
        control = known[n:]

        # The states at the start of a part are a map of `joint` (`main`, still
        # over (x, u)) plus the errors so far, one column of `errors` each.
        main, errors = joint, np.zeros((n, 0))
        states, start, segments = known[:n], joint.affine_map(np.eye(n, dim)), []
        for i in range(self.substeps):
            tube, speed = self._tube(states, control, length)
            box = Interval(np.concatenate([tube.lo, control.lo]), np.concatenate([tube.hi, control.hi]))
            J, c, error = self.dynamics.linearized(box, self._span(main, errors, box, speed, length))
            require_finite(J, c, error)

            main, errors = self._advanced(main, errors, J, c, error)
            radius = abs_times(errors, np.ones(errors.shape[1]))
            state = main.affine_map(np.eye(n, dim))
            end = with_box(state, radius)
            if between:
                # x'' = f_x(x, u) x' over the part.
                bend = (self.dynamics.slopes(box)[:, :n] * speed[None, :]).sum(1).size()
                require_finite(bend)
                segments.append(Segment(
                    start, end, _mul_dir(eighth, bend, 1.0),
                    self.duration * (step + i / self.substeps),
                    self.duration * (step + (i + 1) / self.substeps), step, i))
            start = end
            low, high = state.estimate_bounds()
            states = Interval(np.maximum(_add_dir(low, -radius, -1.0), tube.lo),
                              np.minimum(_add_dir(high, radius, 1.0), tube.hi))
        return end, segments

    @staticmethod
    def _span(main: Star, errors: np.ndarray, box: Interval, speed: Interval, length: float) -> Callable:
        """The function W -> a range of W (x, u) over the part, for a matrix W.

        A state of the part is a state of the start plus at most `length`
        times a speed. The star knows how the entries of the start depend on
        each other, which the box does not."""
        n, m = errors.shape[0], main.dim - errors.shape[0]
        moved = speed * Interval(0.0, length)
        moved = Interval(np.append(moved.lo, np.zeros(m)), np.append(moved.hi, np.zeros(m)))

        def span(W: np.ndarray) -> Interval:
            start = Interval(*main.affine_map(W).estimate_bounds())
            own = W[:, :n] @ errors
            own = np.abs(own) + rounded_sum_error(np.abs(W[:, :n]) @ np.abs(errors), n, n)
            radius = abs_times(own, np.ones(own.shape[1]))
            return (start + Interval(-radius, radius) + matrix_times(W, moved)).both(matrix_times(W, box))
        return span

    def _tube(self, states: Interval, control: Interval, length: float) -> Tuple[Interval, Interval]:
        """A box that holds the states for the whole part, and a range of the
        speed over it.

        If start + [0, h] f(box) lies in the box, no trajectory from the start
        leaves the box within the time h.
        """
        def after(box: Interval) -> Tuple[Interval, Interval]:
            arguments = Interval(np.concatenate([box.lo, control.lo]), np.concatenate([box.hi, control.hi]))
            speed = self.dynamics.evaluate(arguments)
            return states + speed * Interval(0.0, length), speed

        box, _ = after(states)
        for _ in range(30):
            require_finite(box.lo, box.hi)
            margin = 0.1 * (box.hi - box.lo) + 1e-12 * (1.0 + box.size())
            box = Interval(box.lo - margin, box.hi + margin)
            image, _ = after(box)
            if np.all(image.lo >= box.lo) and np.all(image.hi <= box.hi):
                # Every state is in the image too, and in the image of that.
                image, _ = after(image)
                return image, after(image)[1]
            # Not the hull of the two: that would widen again the entries that fit already.
            box = image
        require_finite(np.inf)

    def _advanced(self, main: Star, errors: np.ndarray, J: np.ndarray, c: np.ndarray,
                  error: np.ndarray) -> Tuple[Star, np.ndarray]:
        """`main` and `errors` one part later under x' = J (x, u) + c + w with
        |w| <= error."""
        n, m = self.num_states, J.shape[1] - self.num_states
        M = np.zeros((n + m + 1, n + m + 1))
        M[:n, :n + m], M[:n, -1] = J, c
        mid, rad = exponential(M, self.duration, self.substeps)
        # The integral of exp(|A| s) error over the part, as an entry of a larger exponential.
        N = np.zeros((n + 1, n + 1))
        N[:n, :n], N[:n, -1] = np.abs(J[:, :n]), error
        grown, grown_rad = exponential(N, self.duration, self.substeps)
        new = np.maximum(_add_dir(grown[:n, -1], grown_rad[:n, -1], 1.0), 0.0)

        lb, ub = main.estimate_bounds()
        size = np.append(np.maximum(np.abs(lb), np.abs(ub)), 1.0)
        W, offset = np.eye(n + m), np.zeros(n + m)
        W[:n], offset[:n] = mid[:n, :-1], mid[:n, -1]
        radius = np.zeros(n + m)
        radius[:n] = abs_times(rad[:n], size)
        moved = mid[:n, :n] @ errors
        magnitude = np.abs(mid[:n, :n]) @ np.abs(errors)
        slack = rounded_sum_error(magnitude, n, n) + rad[:n, :n] @ np.abs(errors) * (1.0 + 1e-10)
        new = _add_dir(new, slack.sum(axis=1) * (1.0 + 1e-10), 1.0)
        return widen_star(main.affine_map(W, offset), radius), np.hstack([moved, np.diag(new)])
