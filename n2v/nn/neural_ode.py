"""The layer NeuralODE, whose output is the end of a differential equation."""

import math
import numbers
from typing import List

import torch
import torch.nn as nn
from torch.func import functional_call

from n2v.errors import UnsupportedError
from n2v.utils.model_preprocessing import refuse_changed_forward

# The tableau of Dormand and Prince, order 5 with an error estimate of order 4.
_NODES = ((1 / 5,),
          (3 / 40, 9 / 40),
          (44 / 45, -56 / 15, 32 / 9),
          (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
          (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
          (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
_ERROR = (71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)
_MOST_STEPS = 100_000

#: The default error of the forward per step, and the largest that the reachable sets accept.
DEFAULT_TOLERANCE = 1e-8


def _leaves(module: nn.Module) -> List[nn.Module]:
    """The layers inside a module in order, without containers and identities."""
    if isinstance(module, nn.Sequential):
        return [layer for child in module for layer in _leaves(child)]
    return [] if isinstance(module, nn.Identity) else [module]


class NeuralODE(nn.Module):
    """A layer that follows x'(t) = f(x(t)) from its input to the time `time`.

    f is a small network with as many outputs as inputs. The layer stands in
    a network like any other, and n2v computes its reachable sets for the
    solution of the equation itself, not for the steps of a solver.

    Args:
        dynamics: f, an nn.Linear or an nn.Sequential. The sets need Linear,
            Tanh and Sigmoid layers. With Linear layers only, the sets are
            exact. They read the layers, so they refuse dynamics with a
            forward of their own, such as a subclass of nn.Sequential, or
            with a forward hook. The forward takes both into account.
        time: The time T at which the output is read.
        substeps: In how many parts the time is cut for the sets of nonlinear
            dynamics. More parts give tighter sets and take longer. The
            forward does not use it.
        tolerance: The error that the forward may make in one step for
            nonlinear dynamics, relative to the size of the state. A larger
            one makes training faster. The sets hold the exact solution, and
            the output of a coarser solve can lie outside them, so they
            refuse nonlinear dynamics with a tolerance above the default.
            Set `layer.tolerance = 1e-8` after the training.

    The forward solves the equation in float64, with a matrix exponential
    for linear dynamics and with an adaptive Runge-Kutta method of order 5
    otherwise, and returns the type of its input. It can be trained.

    Example:
        >>> f = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
        >>> net = nn.Sequential(nn.Linear(4, 2), NeuralODE(f, time=1.0), nn.Linear(2, 3))
    """

    def __init__(self, dynamics: nn.Module, time: float = 1.0, *, substeps: int = 50,
                 tolerance: float = DEFAULT_TOLERANCE) -> None:
        super().__init__()
        if not isinstance(dynamics, (nn.Linear, nn.Sequential)):
            raise TypeError(f"dynamics must be a torch module, an nn.Linear or an nn.Sequential, got "
                            f"{type(dynamics).__name__}")
        if not (isinstance(time, numbers.Real) and 0.0 < time < math.inf):
            raise ValueError(f"time must be a positive, finite number, got {time!r}")
        if not isinstance(substeps, numbers.Integral) or isinstance(substeps, bool) or substeps < 1:
            raise ValueError(f"substeps must be an integer of at least 1, got {substeps!r}")
        if not (isinstance(tolerance, numbers.Real) and 0.0 < tolerance < 1.0):
            raise ValueError(f"tolerance must lie between 0 and 1, got {tolerance!r}")
        self.dynamics, self.time, self.substeps = dynamics, float(time), int(substeps)
        self.tolerance = float(tolerance)
        linear = [layer for layer in _leaves(dynamics) if isinstance(layer, nn.Linear)]
        if not linear:
            raise ValueError("dynamics must hold at least one Linear layer")
        if linear[0].in_features != linear[-1].out_features:
            raise ValueError(f"dynamics takes {linear[0].in_features} entries and returns "
                             f"{linear[-1].out_features}; the two must be equal")

    def layers(self) -> List[nn.Module]:
        """The layers of the dynamics in order, without containers and identities.

        Raises:
            UnsupportedError: If the dynamics are not these layers one after
                the other, because a module has a forward of its own or a
                forward hook.
        """
        for module in self.dynamics.modules():
            refuse_changed_forward(module)
        return _leaves(self.dynamics)

    @property
    def is_linear(self) -> bool:
        """Whether the dynamics are Linear layers one after the other, and so affine."""
        try:
            return all(type(layer) is nn.Linear for layer in self.layers())
        except UnsupportedError:
            return False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The state at `time` for each row of x."""
        parameters = {name: value.double() for name, value in self.dynamics.named_parameters()}
        parameters.update((name, value.double() if value.is_floating_point() else value)
                          for name, value in self.dynamics.named_buffers())

        def f(y):
            return functional_call(self.dynamics, parameters, (y,))
        y = x.double()
        if not self.is_linear:
            return self._integrated(f, y).to(x.dtype)
        # The dynamics are A x + b. b is their value at 0, and the images of the unit vectors give A. The flow
        # of (x, 1) is then the exponential of [[A, b], [0, 0]].
        n = y.shape[-1]
        unit = torch.eye(n, dtype=y.dtype, device=y.device)
        offset = f(torch.zeros_like(unit[:1]))
        M = torch.cat([torch.cat([(f(unit) - offset).T, offset.T], dim=1), torch.zeros_like(y.new_empty(1, n + 1))])
        flow = torch.linalg.matrix_exp(M * self.time)
        return (y @ flow[:n, :n].T + flow[:n, n]).to(x.dtype)

    def _integrated(self, f, y: torch.Tensor) -> torch.Tensor:
        """The solution at `time`, with steps chosen by an estimate of their error."""
        t, h = 0.0, self.time / 10
        slope = f(y)
        for _ in range(_MOST_STEPS):
            h = min(h, self.time - t)
            slopes = [slope]
            # The method of Dormand and Prince. `_NODES` holds the weights of its stages, and `_ERROR` the
            # difference between its solutions of order 5 and 4.
            for weights in _NODES:
                stage = y + h * sum(w * k for w, k in zip(weights, slopes) if w)
                slopes.append(f(stage))
            # The last stage is the solution of order 5.
            miss = h * sum(w * k for w, k in zip(_ERROR, slopes) if w)
            size = 1.0 + torch.maximum(y.abs(), stage.abs())
            ratio = float((miss.abs() / size).max().detach()) / self.tolerance if miss.numel() else 0.0
            if ratio <= 1.0:
                t, y, slope = t + h, stage, slopes[-1]
                if t >= self.time * (1.0 - 1e-14):
                    return y
            # The error of a step goes with h^5, so this step size aims at the tolerance, with some margin.
            if not math.isfinite(ratio):
                h *= 0.1
            else:
                h *= min(5.0, max(0.2, 0.9 * max(ratio, 1e-10) ** -0.2))
            if h < 1e-14 * self.time:
                break
        raise ArithmeticError("The equation of a NeuralODE could not be solved: its solution grows without bound "
                              "or changes too fast")

    def extra_repr(self) -> str:
        return f"time={self.time:g}, substeps={self.substeps}"
