"""Plants: the systems that a controller acts on.

A plant has a state x, reads a control u that is held constant over one
control period, and shows the controller an output y = C x. `DLinearODE` is
given by its step from one sample to the next, `LinearODE` by a differential
equation. Both keep the names they have in NNV.
"""

import abc
import math
import numbers
from typing import List, Tuple

import numpy as np

from n2v.reachability.ode.flow import LinearFlow, Segment
from n2v.sets import Star


def _matrix(name: str, value) -> np.ndarray:
    """The value as a float64 array, with an error that names it if an entry is not finite."""
    M = np.array(value, dtype=np.float64)
    if not np.all(np.isfinite(M)):
        raise ValueError(f"{name} holds NaN or an infinite entry")
    return M


def positive_time(name: str, value) -> float:
    if not (isinstance(value, numbers.Real) and 0.0 < value < math.inf):
        raise ValueError(f"{name} must be a positive, finite time, got {value!r}")
    return float(value)


def positive_integer(name: str, value, least: int = 1) -> int:
    if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < least:
        raise ValueError(f"{name} must be an integer of at least {least}, got {value!r}")
    return int(value)


class Plant(abc.ABC):
    """What the closed loop needs from a plant.

    Attributes:
        C: The output matrix, y = C x.
        num_states: The number of states.
        num_inputs: The number of control inputs.
        num_outputs: The number of outputs, the rows of C.
        control_period: The time between two samples. The time of a discrete
            plant counts steps, so its period is 1.
        exact_step: Whether `reach_step` gives the set of next states itself,
            in real arithmetic, and not only one that holds it.
    """

    exact_step = False

    def __init__(self, num_states: int, num_inputs: int, C, control_period: float) -> None:
        self.num_states = num_states
        self.num_inputs = num_inputs
        C = np.eye(num_states) if C is None else np.atleast_2d(_matrix("C", C))
        if C.shape[1] != num_states:
            raise ValueError(f"C must have {num_states} columns, one per state, got the shape {C.shape}")
        self.C = C
        self.num_outputs = C.shape[0]
        self.control_period = control_period

    def step(self, x, u) -> np.ndarray:
        """The state one control period after `x` with the control `u` held,
        for one state or for one per row. Computed in float64, for
        simulation."""
        x, u = np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64)
        return self.trajectory(np.atleast_2d(x), np.atleast_2d(u))[:, -1].reshape(x.shape)

    def _sizes_text(self) -> str:
        """The sizes of the plant, for its text."""
        def count(n: int, what: str) -> str:
            return f"{n} {what}{'' if n == 1 else 's'}"
        return ", ".join([count(self.num_states, "state"), count(self.num_inputs, "input"),
                          count(self.num_outputs, "output")])

    @abc.abstractmethod
    def trajectory(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """The states within one control period, for states and controls
        given one per row: (rows, points, states). The last point is the end
        of the period."""

    @abc.abstractmethod
    def reach_step(self, joint: Star, step: int) -> Tuple[Star, List[Segment]]:
        """The states one control period later, and those in between.

        Args:
            joint: Pairs (x, u), the state above the control in one star.
            step: The number of the control step, for the times of the
                segments.

        Returns:
            (end, segments): `end` holds the states at the next sample over
            predicate variables that start with those of `joint`.
        """


class _LinearPlant(Plant):
    """What the two linear plants share: the matrices and their checks."""

    exact_step = True

    def __init__(self, A, B, c, C, control_period: float) -> None:
        A = np.atleast_2d(_matrix("A", A))
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"A must be square, got the shape {A.shape}")
        n = A.shape[0]
        B = _matrix("B", B)
        if B.ndim < 2:
            B = B.reshape(-1, 1)
        if B.ndim != 2 or B.shape[0] != n:
            raise ValueError(f"B must have {n} rows, one per state, got the shape {B.shape}")
        c = np.zeros(n) if c is None else _matrix("c", c).reshape(-1)
        if c.size != n:
            raise ValueError(f"c must have {n} entries, one per state, got {c.size}")
        super().__init__(n, B.shape[1], C, control_period)
        self.A, self.B, self.c = A, B, c


class DLinearODE(_LinearPlant):
    """A discrete-time linear plant.

    x[k+1] = A x[k] + B u[k] + c,   y[k] = C x[k]

    Args:
        A: (n, n).
        B: (n, m). A flat list is read as one column.
        c: n entries, a constant term; none by default.
        C: (p, n), the output matrix. By default the output is the state.

    Example:
        >>> plant = DLinearODE(A=[[1, 0.1], [0, 1]], B=[[0], [0.1]])
    """

    def __init__(self, A, B, c=None, C=None) -> None:
        super().__init__(A, B, c, C, control_period=1.0)

    def trajectory(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return (x @ self.A.T + u @ self.B.T + self.c)[:, None, :]

    def reach_step(self, joint: Star, step: int) -> Tuple[Star, List[Segment]]:
        return joint.affine_map(np.hstack([self.A, self.B]), self.c), []

    def __repr__(self) -> str:
        return f"DLinearODE({self._sizes_text()})"


class LinearODE(_LinearPlant):
    """A continuous-time linear plant whose control is held over each period.

    x'(t) = A x(t) + B u + c,   y = C x

    The states at the sample times are computed from the matrix exponential
    of the plant. The states between two samples are covered as well: the
    period is cut in `substeps` equal parts, and on each part a trajectory
    leaves the straight line between its two ends by at most h^2 / 8 times
    its largest second derivative, where h is the length of the part.

    Args:
        A: (n, n).
        B: (n, m). A flat list is read as one column.
        c: n entries, a constant term; none by default.
        C: (p, n), the output matrix. By default the output is the state.
        control_period: The time for which the controller holds its output.
        substeps: In how many parts a control period is cut. More parts give
            tighter sets between the samples and change nothing at them.

    Example:
        >>> plant = LinearODE(A=[[0, 1], [0, 0]], B=[[0], [1]], control_period=0.1)
    """

    def __init__(self, A, B, c=None, C=None, *, control_period: float, substeps: int = 10) -> None:
        super().__init__(A, B, c, C, positive_time("control_period", control_period))
        self.substeps = positive_integer("substeps", substeps)
        self._flow = LinearFlow(np.hstack([self.A, self.B, self.c[:, None]]), None, self.control_period, self.substeps)

    def trajectory(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        z = np.hstack([x, u, np.ones((x.shape[0], 1))])
        return np.stack([z @ mid.T for mid, _ in self._flow.maps], axis=1)

    def reach_step(self, joint: Star, step: int) -> Tuple[Star, List[Segment]]:
        return self._flow.reach(joint, step)

    def __repr__(self) -> str:
        return (f"LinearODE({self._sizes_text()}, control_period={self.control_period:g}, "
                f"substeps={self.substeps})")
