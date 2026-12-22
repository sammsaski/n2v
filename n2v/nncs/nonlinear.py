"""Plants whose dynamics are a Python function.

The method is that of `n2v.reachability.ode.flow`. A discrete step
linearizes the function once, a continuous one once per substep.
"""

import warnings
from typing import Callable, List, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from n2v.nncs.plants import Plant, positive_integer, positive_time
from n2v.reachability.ode.dynamics import FunctionDynamics
from n2v.reachability.ode.flow import (NonlinearFlow, Segment, SetGrowthError, require_finite, translated, with_box)
from n2v.reachability.ode.intervals import Interval, PoleError, simulate
from n2v.sets import Star


class _NonlinearPlant(Plant):
    """What the two nonlinear plants share: the function and its linearization."""

    def __init__(self, dynamics: Callable, num_states: int, num_inputs: int, C, control_period: float) -> None:
        if not callable(dynamics):
            raise TypeError(f"dynamics must be a function of (x, u), got {type(dynamics).__name__}")
        super().__init__(positive_integer("num_states", num_states),
                         positive_integer("num_inputs", num_inputs), C, control_period)
        self.dynamics = dynamics
        self._ranges = FunctionDynamics(dynamics, (self.num_states, self.num_inputs))
        zero = np.zeros(self.num_states + self.num_inputs)
        try:
            entries = self._ranges.derivatives(zero, zero)[0].shape[0]
        except PoleError:
            return      # The function may have a pole at 0, which the plant never reaches.
        if entries != self.num_states:
            raise ValueError(f"The dynamics return {entries} entr{'y' if entries == 1 else 'ies'} for a plant "
                             f"with {self.num_states} states")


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

    def reach_step(self, joint: Star, step: int) -> Tuple[Star, List[Segment]]:
        return translated(self._image, joint), []

    def _image(self, joint: Star) -> Star:
        box = Interval(*joint.bounds())
        require_finite(box.lo, box.hi)
        J, c, error = self._ranges.linearized(box)
        require_finite(J, c, error)
        return with_box(joint.affine_map(J, c), error)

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
        super().__init__(dynamics, num_states, num_inputs, C, positive_time("control_period", control_period))
        self._flow = NonlinearFlow(self._ranges, self.num_states, self.control_period, self.substeps)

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

    def reach_step(self, joint: Star, step: int) -> Tuple[Star, List[Segment]]:
        return self._flow.reach(joint, step)

    def __repr__(self) -> str:
        return f"NonlinearODE({self._sizes_text()}, control_period={self.control_period:g}, substeps={self.substeps})"
