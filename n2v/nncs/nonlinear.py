"""Plants whose dynamics are a Python function.

One step replaces the dynamics by their linearization at the middle of the
states and bounds what that leaves out, over a box that holds every state
of the step (conservative linearization, Althoff, Stursberg and Buss 2008).
The linear part acts on the star of the pairs (x, u), so the dependence of
the states on the controls is kept. What is left out enters as one new
predicate variable per state and control period.
"""

import abc
import warnings
from typing import Callable, List, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from n2v.nncs._intervals import Interval, PoleError, derivatives, evaluate, simulate
from n2v.nncs._matrix_exponential import exponential
from n2v.nncs.plants import (Plant, Segment, SetGrowthError, positive_integer, positive_time,
                             widen_star)
from n2v.sets import Star
from n2v.sets._rounding import abs_times
from n2v.utils.ns_certificate import _add_dir, _mul_dir, rounded_sum_error


class _NonlinearPlant(Plant):
    """What the two nonlinear plants share: the function and its linearization."""

    def __init__(self, dynamics: Callable, num_states: int, num_inputs: int, C, control_period: float) -> None:
        if not callable(dynamics):
            raise TypeError(f"dynamics must be a function of (x, u), got {type(dynamics).__name__}")
        super().__init__(positive_integer("num_states", num_states),
                         positive_integer("num_inputs", num_inputs), C, control_period)
        self.dynamics = dynamics
        self._sizes = (self.num_states, self.num_inputs)
        zero = np.zeros(sum(self._sizes))
        try:
            entries = derivatives(dynamics, zero, zero, self._sizes)[0].shape[0]
        except PoleError:
            return      # The function may have a pole at 0, which the plant never reaches.
        if entries != self.num_states:
            raise ValueError(f"The dynamics return {entries} entr{'y' if entries == 1 else 'ies'} for a plant "
                             f"with {self.num_states} states")

    def reach_step(self, joint: Star, step: int) -> Tuple[Star, List[Segment]]:
        try:
            return self._reach_step(joint, step)
        except (PoleError, OverflowError) as error:
            raise SetGrowthError(f"The sets reached a point where the next step has no bound: {error}") from error

    @abc.abstractmethod
    def _reach_step(self, joint: Star, step: int) -> Tuple[Star, List[Segment]]:
        """`reach_step` before its errors are translated."""

    def _linearized(self, box: Interval) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Interval]:
        """(J, c, error, slopes) with |f(z) - J z - c| <= error for every z of
        the box, and the ranges of the Jacobian over the box."""
        center = box.center_radius()[0]
        value, slope, _ = derivatives(self.dynamics, center, center, self._sizes)
        _, slopes, bends = derivatives(self.dynamics, box.lo, box.hi, self._sizes)
        offset = box + (-center)

        # f(z) = f(m) + f'(m) d + d^T f''(some point) d / 2 with d = z - m.
        products = offset[:, None] * offset[None, :]
        squares = offset ** 2
        same = np.eye(len(center), dtype=bool)
        products = Interval(np.where(same, squares.lo, products.lo), np.where(same, squares.hi, products.hi))
        bent = (bends * products).sum(2).sum(1) * 0.5

        J, spread = slope.center_radius()
        at_zero = value + (-((Interval(J, J) * center).sum(1)))      # f(m) - J m
        distance = offset.size()
        left = abs_times(spread, distance)
        c, error = (at_zero + bent + Interval(-left, left)).center_radius()
        return J, c, error, slopes

    @staticmethod
    def _checked(*arrays) -> None:
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise SetGrowthError(
                "The states of one step were not enclosed by a bounded set. More substeps, a smaller "
                "initial set or fewer steps can help")


def _with_box(star: Star, radius: np.ndarray) -> Star:
    """The star, widened by [-radius, radius], as one new variable per entry."""
    k, rows = star.dim, star.C.shape[0]
    return Star._trusted(
        np.hstack([star.V, np.diag(radius)]), np.hstack([star.C, np.zeros((rows, k))]), star.d,
        np.vstack([star.predicate_lb, -np.ones((k, 1))]), np.vstack([star.predicate_ub, np.ones((k, 1))]),
        rounding_radius=star.rounding_radius)


class DNonlinearODE(_NonlinearPlant):
    """A discrete-time nonlinear plant.

    x[k+1] = f(x[k], u[k]),   y[k] = C x[k]

    Args:
        dynamics: The function f. It takes the state and the control, two
            vectors, and returns one entry per state. It is written with
            numpy, as for `NonlinearODE`.
        num_states: The number of states.
        num_inputs: The number of control inputs.
        C: (p, n), the output matrix. By default the output is the state.

    Example:
        >>> plant = DNonlinearODE(lambda x, u: [x[0] + 0.1 * x[1], x[1] - np.sin(x[0]) + u[0]], 2, 1)
    """

    def __init__(self, dynamics: Callable, num_states: int, num_inputs: int, C=None) -> None:
        super().__init__(dynamics, num_states, num_inputs, C, control_period=1.0)

    def trajectory(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return simulate(self.dynamics, x, u)[:, None, :]

    def _reach_step(self, joint: Star, step: int) -> Tuple[Star, List[Segment]]:
        box = Interval(*joint.bounds())
        self._checked(box.lo, box.hi)
        J, c, error, _ = self._linearized(box)
        self._checked(J, c, error)
        return _with_box(joint.affine_map(J, c), error), []

    def __repr__(self) -> str:
        return f"DNonlinearODE({self._sizes_text()})"


class NonlinearODE(_NonlinearPlant):
    """A continuous-time nonlinear plant whose control is held over each period.

    x'(t) = f(x(t), u),   y = C x

    Args:
        dynamics: The function f. It takes the state and the control, two
            vectors, and returns one entry per state. It is written with
            numpy: the arithmetic operators, `A @ x`, powers with an integer
            exponent, np.sin, np.cos, np.tan, np.exp, np.log, np.sqrt,
            np.tanh and np.arctan.
            It must not compare its arguments.
        num_states: The number of states.
        num_inputs: The number of control inputs.
        C: (p, n), the output matrix. By default the output is the state.
        control_period: The time for which the controller holds its output.
        substeps: In how many parts a control period is cut. The dynamics
            are linearized once per part, so more parts give tighter sets.

    Example:
        >>> def pendulum(x, u):
        ...     return [x[1], 2 * np.sin(x[0]) + 8 * u[0]]
        >>> plant = NonlinearODE(pendulum, num_states=2, num_inputs=1, control_period=0.05)
    """

    def __init__(self, dynamics: Callable, num_states: int, num_inputs: int, C=None, *,
                 control_period: float, substeps: int = 10) -> None:
        self.substeps = positive_integer("substeps", substeps)
        super().__init__(dynamics, num_states, num_inputs, C, positive_time(control_period))

    def trajectory(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        shape = x.shape
        times = self.control_period * (np.arange(1, self.substeps + 1) / self.substeps)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            run = solve_ivp(lambda t, y: simulate(self.dynamics, y.reshape(shape), u).ravel(), (0.0, self.control_period),
                            x.ravel(), method="DOP853", t_eval=times, rtol=1e-11, atol=1e-13)
        if not run.success or not np.all(np.isfinite(run.y)):
            raise SetGrowthError("A simulated trajectory grew without bound within one control period")
        return np.moveaxis(run.y.T.reshape(self.substeps, *shape), 0, 1)

    def _reach_step(self, joint: Star, step: int) -> Tuple[Star, List[Segment]]:
        n, dim = self.num_states, joint.dim
        # The length of a part, rounded up, and its square over 8.
        length = _mul_dir(self.control_period / self.substeps, 1.0 + 2.0 ** -51, 1.0)
        eighth = _mul_dir(_mul_dir(length, length, 1.0), 0.125, 1.0)
        known = Interval(*joint.bounds())
        self._checked(known.lo, known.hi)
        control = known[n:]

        # The states at the start of a part are a map of `joint` (`main`, still
        # over (x, u)) plus the errors so far, one column of `errors` each.
        main, errors = joint, np.zeros((n, 0))
        states, start, segments = known[:n], joint.affine_map(np.eye(n, dim)), []
        for i in range(self.substeps):
            tube, speed = self._tube(states, control, length)
            box = Interval(np.concatenate([tube.lo, control.lo]), np.concatenate([tube.hi, control.hi]))
            J, c, error, slopes = self._linearized(box)
            # x'' = f_x(x, u) x' over the part.
            bend = (slopes[:, :n] * speed[None, :]).sum(1).size()
            self._checked(J, c, error, bend)

            main, errors = self._advanced(main, errors, J, c, error)
            radius = abs_times(errors, np.ones(errors.shape[1]))
            state = main.affine_map(np.eye(n, dim))
            end = _with_box(state, radius)
            segments.append(Segment(
                start, end, _mul_dir(eighth, bend, 1.0),
                self.control_period * (step + i / self.substeps),
                self.control_period * (step + (i + 1) / self.substeps), step, i))
            start = end
            low, high = state.estimate_bounds()
            states = Interval(np.maximum(_add_dir(low, -radius, -1.0), tube.lo),
                              np.minimum(_add_dir(high, radius, 1.0), tube.hi))
        return start, segments

    def _tube(self, states: Interval, control: Interval, length: float) -> Tuple[Interval, Interval]:
        """A box that holds the states for the whole part, and a range of the
        speed over it.

        If start + [0, h] f(box) lies in the box, no trajectory from the start
        leaves the box within the time h.
        """
        def after(box: Interval) -> Tuple[Interval, Interval]:
            arguments = Interval(np.concatenate([box.lo, control.lo]), np.concatenate([box.hi, control.hi]))
            speed = evaluate(self.dynamics, arguments, self._sizes)
            return states + speed * Interval(0.0, length), speed

        box, _ = after(states)
        for _ in range(30):
            self._checked(box.lo, box.hi)
            margin = 0.1 * (box.hi - box.lo) + 1e-12 * (1.0 + box.size())
            box = Interval(box.lo - margin, box.hi + margin)
            image, _ = after(box)
            if np.all(image.lo >= box.lo) and np.all(image.hi <= box.hi):
                # Every state is in the image too, and in the image of that.
                image, _ = after(image)
                return image, after(image)[1]
            # Not the hull of the two: that would widen again the entries that fit already.
            box = image
        self._checked(np.inf)

    def _advanced(self, main: Star, errors: np.ndarray, J: np.ndarray, c: np.ndarray, error: np.ndarray) -> Tuple[Star, np.ndarray]:
        """`main` and `errors` one part later under x' = J (x, u) + c + w with
        |w| <= error."""
        n, m = self._sizes
        M = np.zeros((n + m + 1, n + m + 1))
        M[:n, :n + m], M[:n, -1] = J, c
        mid, rad = exponential(M, self.control_period, self.substeps)
        # The integral of exp(|A| s) error over the part, as an entry of a larger exponential.
        N = np.zeros((n + 1, n + 1))
        N[:n, :n], N[:n, -1] = np.abs(J[:, :n]), error
        grown, grown_rad = exponential(N, self.control_period, self.substeps)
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

    def __repr__(self) -> str:
        return f"NonlinearODE({self._sizes_text()}, control_period={self.control_period:g}, substeps={self.substeps})"
