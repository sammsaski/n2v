"""
Certified bounds on the value *and* the Jacobian of a network over boxes.

One forward pass carries, per layer, an interval for the activations and an
interval matrix for their derivatives with respect to the input.  The two help
each other: the mean-value form ``f(c) + J (x - c)`` bounds the activations with
an error that shrinks quadratically with the box, and tighter activations give
tighter derivatives.

For piecewise-linear activations the Jacobian bounds hold at every point where
the network is differentiable, which is almost everywhere; they also contain
every limit of nearby gradients from inside the box.
"""

import copy
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from n2v.nn.kan import KANLinear
from n2v.nn.kan_bounds import EdgeFunctions

__all__ = ["NetworkEnclosure", "Enclosure"]

_ROUND = 1e-13
_IGNORED = (nn.Identity, nn.Flatten, nn.Dropout)
#: Interval-product entries evaluated at once.
_CHUNK = 4_000_000


@dataclass
class Enclosure:
    """Bounds over ``B`` boxes: values ``(B, m)`` and Jacobians ``(B, m, n)``."""

    value_lo: np.ndarray
    value_hi: np.ndarray
    jac_lo: np.ndarray
    jac_hi: np.ndarray


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _bump(d: Callable, lo, hi):
    """Range of an even function that decreases away from zero."""
    a, b = np.abs(lo), np.abs(hi)
    inside = (lo <= 0) & (hi >= 0)
    return d(np.maximum(a, b)), d(np.where(inside, 0.0, np.minimum(a, b)))


def _relu(slope):
    def value(lo, hi):
        f = lambda x: np.where(x > 0, x, slope * x)              # noqa: E731
        a, b = f(lo), f(hi)
        low = np.where((lo < 0) & (hi > 0), np.minimum(np.minimum(a, b), 0.0),
                       np.minimum(a, b))
        return low, np.maximum(a, b)

    def derivative(lo, hi):
        left, right = np.where(lo < 0, slope, 1.0), np.where(hi > 0, 1.0, slope)
        return np.minimum(left, right), np.maximum(left, right)
    return value, derivative


def _increasing(f):
    return lambda lo, hi: (f(lo), f(hi))


def _dtanh(x):
    return 1.0 - np.tanh(x) ** 2


def _dsigmoid(x):
    s = _sigmoid(x)
    return s * (1.0 - s)


def _softplus(x):
    return np.logaddexp(0.0, x)


# silu' rises to its maximum at the root of x tanh(x/2) = 2 and is point
# symmetric about (0, 1/2); silu itself has one minimum, where silu' = 0.
_SILU_PEAK = 2.3993572805154677
_SILU_MIN = -1.278464542761074


def _silu(x):
    return x * _sigmoid(x)


def _dsilu(x):
    s = _sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def _silu_value(lo, hi):
    a, b = _silu(lo), _silu(hi)
    low = np.where((lo <= _SILU_MIN) & (hi >= _SILU_MIN),
                   _silu(_SILU_MIN) - 1e-15, np.minimum(a, b))
    return low, np.maximum(a, b)


def _silu_derivative(lo, hi):
    a, b = _dsilu(lo), _dsilu(hi)
    low, high = np.minimum(a, b), np.maximum(a, b)
    p = _SILU_PEAK
    low = np.where((lo <= -p) & (hi >= -p), _dsilu(-p) - 1e-15, low)
    return low, np.where((lo <= p) & (hi >= p), _dsilu(p) + 1e-15, high)


def _activation(m: nn.Module):
    if isinstance(m, nn.ReLU):
        return _relu(0.0)
    if isinstance(m, nn.LeakyReLU):
        return _relu(float(m.negative_slope))
    if isinstance(m, nn.Tanh):
        return _increasing(np.tanh), lambda a, b: _bump(_dtanh, a, b)
    if isinstance(m, nn.Sigmoid):
        return _increasing(_sigmoid), lambda a, b: _bump(_dsigmoid, a, b)
    if isinstance(m, nn.Softplus) and m.beta == 1:
        return _increasing(_softplus), _increasing(_sigmoid)
    if isinstance(m, nn.SiLU):
        return _silu_value, _silu_derivative
    return None


def _flatten(m: nn.Module) -> List[nn.Module]:
    if isinstance(m, nn.Sequential):
        return [x for child in m for x in _flatten(child)]
    return [m]


def _product(alo, ahi, jlo, jhi) -> Tuple[np.ndarray, np.ndarray]:
    """Element-wise interval product."""
    p = (alo * jlo, alo * jhi, ahi * jlo, ahi * jhi)
    return np.minimum.reduce(p), np.maximum.reduce(p)


class NetworkEnclosure:
    """
    Bounds for a feed-forward network over batches of boxes.

    Args:
        net: ``nn.Sequential`` (nesting allowed) of ``nn.Linear``, ``ReLU``,
            ``LeakyReLU``, ``Tanh``, ``Sigmoid``, ``SiLU``, ``Softplus`` and
            ``KANLinear`` layers, or a single such layer. Evaluated in float64.

    Example:
        >>> b = NetworkEnclosure(net).bounds([[-0.1, -0.1]], [[0.1, 0.1]])
        >>> b.value_lo, b.jac_hi
    """

    def __init__(self, net: nn.Module) -> None:
        #: Double-precision copy that the bounds refer to.
        self.net = copy.deepcopy(net).cpu().double().eval()
        self._steps: list = []
        self.n_in = self.n_out = None
        widest = 1
        for m in _flatten(self.net):
            if isinstance(m, _IGNORED):
                continue
            if isinstance(m, nn.Linear):
                W = m.weight.detach().numpy()
                b = np.zeros(len(W)) if m.bias is None else m.bias.detach().numpy()
                step, sizes = ("linear", W, b), W.shape
            elif isinstance(m, KANLinear):
                e = EdgeFunctions(m)
                step, sizes = ("kan", e), (e.n_out, e.n_in)
            else:
                act = _activation(m)
                if act is None:
                    raise NotImplementedError(
                        f"no value and gradient bounds for {type(m).__name__}; "
                        f"supported: Linear, ReLU, LeakyReLU, Tanh, Sigmoid, "
                        f"SiLU, Softplus, KANLinear")
                step, sizes = ("act",) + act, None
            self._steps.append(step)
            if sizes is not None:
                self.n_in = sizes[1] if self.n_in is None else self.n_in
                self.n_out = sizes[0]
                widest = max(widest, sizes[0] * sizes[1])
        if self.n_in is None:
            raise ValueError("the network has no layer with weights")
        self._batch = max(1, _CHUNK // (widest * self.n_in))

    # -------------------------------------------------------------- concrete

    def value_and_jacobian(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Concrete ``f(x)`` of shape ``(B, m)`` and ``J(x)``, ``(B, m, n)``."""
        t = torch.as_tensor(np.atleast_2d(x), dtype=torch.float64).requires_grad_(True)
        y = self.net(t)
        J = [torch.autograd.grad(y[:, k].sum(), t, retain_graph=True)[0]
             for k in range(y.shape[1])]
        return y.detach().numpy(), torch.stack(J, 1).numpy()

    def value(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.net(torch.as_tensor(np.atleast_2d(x), dtype=torch.float64)).numpy()

    # ---------------------------------------------------------------- bounds

    def bounds(self, lo: np.ndarray, hi: np.ndarray, centred: bool = True) -> Enclosure:
        """
        Bound the network over the boxes ``[lo[i], hi[i]]``.

        Args:
            lo, hi: Arrays ``(B, n)``.
            centred: Intersect the interval bounds with the mean-value form after
                every layer. Turning it off is only useful for comparison.
        """
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        if lo.shape != hi.shape or lo.shape[1] != self.n_in:
            raise ValueError(f"expected boxes of shape (B, {self.n_in}), got {lo.shape}")
        parts = [self._bounds(lo[i:i + self._batch], hi[i:i + self._batch], centred)
                 for i in range(0, max(1, len(lo)), self._batch)]
        return Enclosure(*(np.concatenate(p) for p in zip(*parts)))

    def _bounds(self, lo, hi, centred):
        B, n = lo.shape
        c = 0.5 * (lo + hi)
        # radius as seen from the rounded centre
        r = np.maximum(hi - c, c - lo)
        a, b, z = lo, hi, c                       # interval and centre value
        Jlo = Jhi = np.broadcast_to(np.eye(n), (B, n, n))
        for step in self._steps:
            if step[0] == "linear":
                W, bias = step[1], step[2]
                P, N = np.maximum(W, 0), np.minimum(W, 0)
                size = np.maximum(np.abs(a), np.abs(b)) @ np.abs(W).T + np.abs(bias)
                a, b = a @ P.T + b @ N.T + bias, b @ P.T + a @ N.T + bias
                z = z @ W.T + bias
                Jlo, Jhi = P @ Jlo + N @ Jhi, P @ Jhi + N @ Jlo
            elif step[0] == "act":
                dlo, dhi = step[2](a, b)
                z = step[1](z, z)[0]
                a, b = step[1](a, b)
                Jlo, Jhi = _product(dlo[..., None], dhi[..., None], Jlo, Jhi)
                size = np.maximum(np.abs(a), np.abs(b))
            else:
                e = step[1]
                dlo, dhi = e.derivative_range(a, b)                  # (B, Q, P)
                vlo, vhi = e.range(a, b)
                size = np.maximum(np.abs(vlo), np.abs(vhi)).sum(-1)
                a, b, z = vlo.sum(-1), vhi.sum(-1), e.forward(z)
                Jlo, Jhi = _product(dlo[..., None], dhi[..., None],
                                    Jlo[:, None], Jhi[:, None])      # (B, Q, P, n)
                Jlo, Jhi = Jlo.sum(2), Jhi.sum(2)
            pad = _ROUND * (1.0 + size)
            a, b = a - pad, b + pad
            jpad = _ROUND * (1.0 + np.maximum(np.abs(Jlo), np.abs(Jhi)))
            Jlo, Jhi = Jlo - jpad, Jhi + jpad
            if centred:
                dev = (np.maximum(np.abs(Jlo), np.abs(Jhi)) * r[:, None]).sum(-1) + pad
                a, b = np.maximum(a, z - dev), np.minimum(b, z + dev)
        return a, b, Jlo, Jhi
