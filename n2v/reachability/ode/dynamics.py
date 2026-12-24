"""Where the ranges of the dynamics and of their derivatives come from.

`NonlinearFlow` asks for a range of f over a box, for a linear function near
f with a bound of the error, and for ranges of the Jacobian.
`FunctionDynamics` calls a Python function with interval numbers that carry
derivatives, and bounds the error with the Hessians. `NetworkDynamics`
replaces each activation of a small network by a line, which is tighter for
many states.
"""

from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch.nn as nn

from n2v.errors import UnsupportedError
from n2v.reachability.layers._parameters import float64_params
from n2v.reachability.ode.intervals import Interval, derivatives, evaluate, matrix_times, sigmoid_ranges, tanh_ranges
from n2v.sets._rounding import abs_times
from n2v.utils.ns_certificate import _add_dir, _mul_dir, rounded_sum_error


class FunctionDynamics:
    """The ranges of a Python function of one vector per entry of `sizes`."""

    def __init__(self, function: Callable, sizes: Sequence[int]) -> None:
        self.function, self.sizes = function, tuple(sizes)

    def evaluate(self, box: Interval) -> Interval:
        return evaluate(self.function, box, self.sizes)

    def derivatives(self, lb: np.ndarray, ub: np.ndarray) -> Tuple[Interval, Interval, Interval]:
        return derivatives(self.function, lb, ub, self.sizes)

    def slopes(self, box: Interval) -> Interval:
        return self.derivatives(box.lo, box.hi)[1]

    def linearized(self, box: Interval, span: Optional[Callable] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(J, c, error) with |f(z) - J z - c| <= error for every z of the box."""
        center = box.center_radius()[0]
        value, slope, _ = self.derivatives(center, center)
        _, _, bends = self.derivatives(box.lo, box.hi)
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
        return J, c, error


# The activations that have two derivatives, each with a function that gives
# the ranges of the activation and of the two.
ACTIVATIONS = {nn.Tanh: tanh_ranges, nn.Sigmoid: sigmoid_ranges}


def affine_parts(layers: List[nn.Linear]) -> Tuple[np.ndarray, np.ndarray]:
    """The matrix [A, c] of a chain of Linear layers, x -> A x + c, and how
    far each of its entries may be from the exact one."""
    n = layers[0].in_features
    # The images of the unit vectors without the offset, and of 0 with it.
    slope, offset = Interval(np.eye(n), np.eye(n)), Interval(np.zeros((n, 1)), np.zeros((n, 1)))
    for layer in layers:
        weight, bias = float64_params(layer)
        slope, offset = matrix_times(weight.numpy(), slope), matrix_times(weight.numpy(), offset)
        if bias is not None:
            offset = offset + bias.numpy()[:, None]
    parts = [slope.center_radius(), offset.center_radius()]
    return np.hstack([center for center, _ in parts]), np.hstack([radius for _, radius in parts])


class NetworkDynamics:
    """The ranges of a chain of Linear, Tanh and Sigmoid layers.

    Raises:
        UnsupportedError: A layer of another type.
    """

    def __init__(self, layers: List[nn.Module]) -> None:
        self.steps = []
        for layer in layers:
            if type(layer) is nn.Linear:
                weight, bias = float64_params(layer)
                self.steps.append((weight.numpy(), np.zeros(len(weight)) if bias is None else bias.numpy()))
            elif type(layer) in ACTIVATIONS:
                self.steps.append(ACTIVATIONS[type(layer)])
            else:
                raise UnsupportedError(
                    f"The dynamics of a NeuralODE hold a {type(layer).__name__}. The sets need two derivatives of "
                    f"the dynamics, and n2v has them for Linear, Tanh and Sigmoid")

    def evaluate(self, box: Interval) -> Interval:
        """A range of the network over the box, layer by layer."""
        for step in self.steps:
            box = matrix_times(step[0], box) + step[1] if isinstance(step, tuple) else step(box)[0]
        return box

    def slopes(self, box: Interval) -> Interval:
        """A range of the Jacobian over the box, by the chain rule."""
        slope = Interval(np.eye(len(box.lo)), np.eye(len(box.lo)))
        for step in self.steps:
            if isinstance(step, tuple):
                box, slope = matrix_times(step[0], box) + step[1], matrix_times(step[0], slope)
            else:
                box, first, _ = step(box)
                slope = slope * first[:, None]
        return slope

    def linearized(self, box: Interval, span: Callable) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(J, c, error) with |f(z) - J z - c| <= error for every z of the part.

        The values y of a layer are kept as J z + c plus a combination of the
        columns of G with factors in [-1, 1], plus at most `slack`. An
        activation is replaced by a line over the range that each of its
        inputs takes, and its error becomes a new column of G. The next
        matrix then adds up the errors with their signs.

        Args:
            box: Ranges of the entries of z.
            span: The function W -> range of W z.
        """
        size, value = box.size(), box
        J, c = np.eye(len(size)), np.zeros(len(size))
        G, slack = np.zeros((len(size), 0)), np.zeros(len(size))
        for step in self.steps:
            if isinstance(step, tuple):
                W, b = step
                n = W.shape[1]
                abs_W = np.abs(W)
                value = matrix_times(W, value) + b
                lost = abs_times(rounded_sum_error(abs_W @ np.abs(J), n, n), size)
                lost += rounded_sum_error(abs_W @ np.abs(c) + np.abs(b), n, n + 1)
                lost += rounded_sum_error(abs_W @ np.abs(G), n, n).sum(axis=1)
                slack = _add_dir(abs_times(W, slack), lost * (1.0 + 1e-10), 1.0)
                J, c, G = W @ J, W @ c + b, W @ G
                continue
            radius = _add_dir(abs_times(G, np.ones(G.shape[1])), slack, 1.0)
            value = (span(J) + c + Interval(-radius, radius)).both(value)
            slope, offset, error = _line(step, value)
            value = step(value)[0]
            # slope * J and the other two products, each rounded once.
            lost = abs_times(np.abs(slope[:, None] * J) * 2.0 ** -52 + 2.0 ** -1070, size)
            lost += np.abs(slope * c) * 2.0 ** -51 + np.abs(offset) * 2.0 ** -51 + 2.0 ** -1070
            lost += np.sum(np.abs(slope[:, None] * G) * 2.0 ** -52 + 2.0 ** -1070, axis=1)
            slack = _add_dir(np.abs(slope) * slack * (1.0 + 1e-10), lost * (1.0 + 1e-10), 1.0)
            J, c = slope[:, None] * J, slope * c + offset
            G = np.hstack([slope[:, None] * G, np.diag(error)])
        return J, c, _add_dir(abs_times(G, np.ones(G.shape[1])), slack, 1.0)


def _line(activation: Callable, x: Interval) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, b, error) with |s(y) - a y - b| <= error for every y of x.

    Two lines are tried for each entry, and the one with the smaller error
    is taken. The first is the tangent at the middle, with the error of
    Taylor's theorem. The second has the smallest slope that s has on x,
    which is at one of the two ends for an S-shaped function. s(y) - a y
    then grows with y, so its range is known from the two ends."""
    middle, half = x.center_radius()
    at, slope, _ = activation(Interval(middle, middle))
    tangent, spread = slope.center_radius()
    square = Interval(0.0, _mul_dir(half, half, 1.0))
    left = _mul_dir(spread, half, 1.0)
    rest = at + Interval(-tangent, -tangent) * middle + activation(x)[2] * square * 0.5 + Interval(-left, left)
    offset, error = rest.center_radius()

    low, high = activation(Interval(x.lo, x.lo)), activation(Interval(x.hi, x.hi))
    least = np.maximum(np.minimum(low[1].lo, high[1].lo), 0.0)
    minus = Interval(-least, -least)
    ends = low[0] + minus * x.lo, high[0] + minus * x.hi
    other, other_error = Interval(ends[0].lo, np.maximum(ends[0].lo, ends[1].hi)).center_radius()
    better = other_error < error
    return np.where(better, least, tangent), np.where(better, other, offset), np.where(better, other_error, error)
