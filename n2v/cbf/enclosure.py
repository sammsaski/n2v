"""
Certified bounds on the value *and* the Jacobian of a network over boxes.

One forward pass carries, per layer, an interval for the activations and an
interval matrix for their derivatives with respect to the input.  The two help
each other: the mean-value form ``f(c) + J (x - c)`` bounds the activations with
an error that shrinks quadratically with the box, and tighter activations give
tighter derivatives.

For piecewise-linear activations the Jacobian bounds hold at every point where
the network is differentiable, which is almost everywhere; they also contain
every limit of nearby gradients from inside the box, and with ``both_sides`` also
those from outside, which differ where a kink lies on the edge of the box.
"""

import copy
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from n2v.cbf import crown
from n2v.cbf.interval import _dot_error
from n2v.nn.kan import KANLinear, sequential_layers
from n2v.nn.kan_bounds import EdgeFunctions

__all__ = ["NetworkEnclosure", "Enclosure"]

_ROUND = 1e-13
_IGNORED = (nn.Identity, nn.Flatten, nn.Dropout)
#: Interval-product entries evaluated at once.
_CHUNK = 4_000_000


@dataclass
class Enclosure:
    """Bounds over ``B`` boxes: values ``(B, m)``, Jacobians ``(B, m, n)`` and, if
    ``k`` directions were given, derivatives along them ``(B, m, k)``."""

    value_lo: np.ndarray
    value_hi: np.ndarray
    jac_lo: np.ndarray
    jac_hi: np.ndarray
    dir_lo: Optional[np.ndarray] = None
    dir_hi: Optional[np.ndarray] = None


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _bump(d: Callable, lo, hi):
    """Range of an even function that decreases away from zero."""
    a, b = np.abs(lo), np.abs(hi)
    inside = (lo <= 0) & (hi >= 0)
    return d(np.maximum(a, b)), d(np.where(inside, 0.0, np.minimum(a, b)))


def _relu(slope):
    """Ranges of a (leaky) ReLU and of its slope over an interval."""
    def value(lo, hi):
        f = lambda x: np.where(x > 0, x, slope * x)              # noqa: E731
        a, b = f(lo), f(hi)
        # With a negative slope the function falls before the kink, so 0 may be the minimum.
        low = np.where((lo < 0) & (hi > 0), np.minimum(np.minimum(a, b), 0.0),
                       np.minimum(a, b))
        return low, np.maximum(a, b)

    def derivative(lo, hi):
        # A kink at an end counts only with the slope inside the interval. NetworkEnclosure
        # widens the interval first if both sides are needed.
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
    """Range of SiLU: the ends, and its one minimum if that lies between them."""
    a, b = _silu(lo), _silu(hi)
    low = np.where((lo <= _SILU_MIN) & (hi >= _SILU_MIN),
                   _silu(_SILU_MIN) - 1e-15, np.minimum(a, b))
    return low, np.maximum(a, b)


def _silu_derivative(lo, hi):
    """Range of the slope of SiLU: the ends, and its two extremes at ``-p`` and ``p``."""
    a, b = _dsilu(lo), _dsilu(hi)
    low, high = np.minimum(a, b), np.maximum(a, b)
    p = _SILU_PEAK
    low = np.where((lo <= -p) & (hi >= -p), _dsilu(-p) - 1e-15, low)
    return low, np.where((lo <= p) & (hi >= p), _dsilu(p) + 1e-15, high)


def _activation(m: nn.Module):
    """``(value, slope)``, two functions that map an interval to a range, or ``None`` if the
    layer is not supported.
    """
    if isinstance(m, nn.ReLU):
        return _relu(0.0)
    if isinstance(m, nn.LeakyReLU):
        return _relu(float(m.negative_slope))
    if isinstance(m, nn.Tanh):
        return _increasing(np.tanh), lambda a, b: _bump(_dtanh, a, b)
    if isinstance(m, nn.Sigmoid):
        return _increasing(_sigmoid), lambda a, b: _bump(_dsigmoid, a, b)
    if isinstance(m, nn.Softplus) and m.beta == 1 and m.threshold == 20:
        return _increasing(_softplus), _increasing(_sigmoid)
    if isinstance(m, nn.SiLU):
        return _silu_value, _silu_derivative
    return None


def _derivatives(m: nn.Module):
    """A smooth activation, its derivative, and bounds of the magnitude of its
    second and third derivatives."""
    if isinstance(m, nn.Tanh):
        return np.tanh, _dtanh, (0.77, 2.0)
    if isinstance(m, nn.Sigmoid):
        return _sigmoid, _dsigmoid, (0.0963, 0.125)
    if isinstance(m, nn.Softplus):
        return _softplus, _sigmoid, (0.25, 0.0963)
    if isinstance(m, nn.SiLU):
        return _silu, _dsilu, (0.5, 0.52)
    return None, None, None


class _Affine:
    """Derivatives along fixed directions as ``c + G e +- R``, ``|e_i| <= 1``.

    A piecewise-linear unit whose kink lies in the box has an unknown but single
    slope, however many later units read it.  It gets one symbol ``e_i``, so that
    those uses stay correlated.  The uncertainty of smooth units vanishes with
    the box and goes to the independent radius ``R``.

    Shapes: ``c, R: (B, m, k)`` and ``G: (B, m, k, symbols)``.
    """

    def __init__(self, V: np.ndarray) -> None:
        self.c, self.R = V, np.zeros_like(V)
        self.G = np.zeros(V.shape + (0,))

    def size(self) -> np.ndarray:
        return np.abs(self.c) + np.abs(self.G).sum(-1) + self.R

    def linear(self, W: np.ndarray) -> None:
        error = _dot_error(W, self.size())
        self.c, self.R = W @ self.c, np.abs(W) @ self.R + error
        self.G = np.einsum("qp,bpkg->bqkg", W, self.G)

    def scale(self, dlo, dhi, bound, kinks: bool) -> None:
        """Multiply unit ``i`` by its slope in ``[dlo_i, dhi_i]``; ``bound`` is
        another upper bound of the magnitude of the derivative before that."""
        mid, rad = 0.5 * (dlo + dhi)[..., None], 0.5 * (dhi - dlo)[..., None]
        err = rad * np.minimum(self.size(), bound)
        self.c, self.R, self.G = mid * self.c, mid * self.R, mid[..., None] * self.G
        self.R = np.abs(self.R)
        if kinks:
            self._append(err)
        else:
            self.R = self.R + err

    def edges(self, mid, rad, half, shared, bound) -> None:
        """Multiply by the edge slopes of a KAN layer, arrays ``(B, Q, P)``.

        The slope of edge ``(q, p)`` is ``mid + e_p half +- rad``.  Its symbol
        ``e_p`` says on which side of a knot the input ``p`` lies, so all ``Q``
        edges leaving ``p`` have it in common.  ``shared (B, P)`` marks the
        inputs that need one.
        """
        rest = np.abs(self.G).sum(-1) + self.R                 # |z - c|
        size = np.minimum(np.abs(self.c) + rest, bound)
        p = np.nonzero(shared.any(axis=0))[0]
        # e_p half z_p = e_p half c_p, and the rest of z_p is at most |half| rest
        new = half[:, :, p, None] * self.c[:, None, p]                 # (B, Q, p, k)
        radius = np.abs(mid) @ self.R + rad @ size + np.abs(half) @ rest
        self.G = np.concatenate([np.einsum("bqp,bpkg->bqkg", mid, self.G),
                                 np.moveaxis(new, 2, 3)], axis=-1)
        self.c, self.R = mid @ self.c, radius

    def _append(self, err: np.ndarray) -> None:
        """One new symbol per unit with a non-zero error somewhere."""
        i = np.nonzero(err.any(axis=(0, 2)))[0]
        new = np.zeros(err.shape + (len(i),))
        # Symbol number g belongs to unit i[g], with the error of that unit as its
        # coefficient.
        new[:, i, :, np.arange(len(i))] = np.moveaxis(err[:, i], 1, 0)
        self.G = np.concatenate([self.G, new], axis=-1)


def _size(lo, hi) -> np.ndarray:
    return np.maximum(np.abs(lo), np.abs(hi))


def _edge_slopes(e: EdgeFunctions, a, b, dlo, dhi):
    """``(mid, rad, half, shared)`` for :meth:`_Affine.edges`."""
    mid, rad = 0.5 * (dlo + dhi), 0.5 * (dhi - dlo)
    left, right, shared = e.slopes_at_knot(a, b)
    if not shared.any():
        return mid, rad, np.zeros_like(mid), shared
    s, r = 0.5 * (left + right), 0.0
    if e.base is not None:                       # silu' on top of the two slopes
        lo, hi = _silu_derivative(a, b)
        s = s + e.base * 0.5 * (lo + hi)[:, None]
        r = np.abs(e.base) * 0.5 * (hi - lo)[:, None]
    k = shared[:, None]
    return (np.where(k, s, mid), np.where(k, r, rad),
            np.where(k, 0.5 * (right - left), 0.0), shared)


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
            ``Softplus`` stands for ``log(1 + e^x)``. Above 20 torch returns
            ``x`` instead, which is at most 2.1e-9 less.
        both_sides: If a kink lies on the edge of a box, include the gradients on
            both sides of it. Otherwise only the side inside the box counts, so
            that splitting a box at a kink separates the two.

    Example:
        >>> b = NetworkEnclosure(net).bounds([[-0.1, -0.1]], [[0.1, 0.1]])
        >>> b.value_lo, b.jac_hi
    """

    def __init__(self, net: nn.Module, both_sides: bool = False) -> None:
        self.both_sides = both_sides
        #: Double-precision copy that the bounds refer to.
        self.net = copy.deepcopy(net).cpu().double().eval()
        if not all(torch.isfinite(t).all() for t in self.net.state_dict().values()):
            raise ValueError("the network has weights that are not finite")
        self._steps: list = []
        self.n_in = self.n_out = None
        widest = 1
        # One step per layer: ('linear', W, b), ('kan', edges), or ('act', value range,
        # slope range, kinked, smooth derivatives, negative slope).
        for m in sequential_layers(self.net):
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
                if act is None and isinstance(m, nn.Softplus):
                    raise NotImplementedError(
                        f"Softplus is supported with beta=1 and threshold=20, its "
                        f"defaults, got beta={m.beta} and threshold={m.threshold}")
                if act is None:
                    raise NotImplementedError(
                        f"no value and gradient bounds for {type(m).__name__}; "
                        f"supported: Linear, ReLU, LeakyReLU, Tanh, Sigmoid, "
                        f"SiLU, Softplus, KANLinear")
                kinked = isinstance(m, (nn.ReLU, nn.LeakyReLU))
                step = ("act",) + act + (kinked, _derivatives(m),
                                         float(getattr(m, "negative_slope", 0.0)))
                sizes = None
            self._steps.append(step)
            if sizes is not None:
                self.n_in = sizes[1] if self.n_in is None else self.n_in
                self.n_out = sizes[0]
                widest = max(widest, sizes[0] * sizes[1])
        if self.n_in is None:
            raise ValueError("the network has no layer with weights")
        # entries per box: interval Jacobians, and symbols for up to a few directions
        kinks = sum(len(prev[1]) if prev[0] == "linear" else prev[1].n_out
                    for prev, step in zip(self._steps, self._steps[1:])
                    if step[0] == "act" and step[3])
        kinks += sum(st[1].n_in for st in self._steps if st[0] == "kan")
        self._widest = max(len(s[1]) if s[0] == "linear" else s[1].n_out * s[1].n_in
                           for s in self._steps if s[0] != "act")
        self._batch = max(1, _CHUNK // max(widest * self.n_in, 4 * kinks * int(widest ** 0.5 + 1)))

    @property
    def has_kinks(self) -> bool:
        """Whether the gradient jumps somewhere (ReLU, LeakyReLU, order-1 KAN)."""
        return any(s[3] if s[0] == "act" else s[0] == "kan" for s in self._steps)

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

    def bounds(self, lo: np.ndarray, hi: np.ndarray, centred: bool = True,
               directions: Optional[np.ndarray] = None) -> Enclosure:
        """
        Bound the network over the boxes ``[lo[i], hi[i]]``.

        Args:
            lo, hi: Arrays ``(B, n)``.
            centred: Intersect the interval bounds with the mean-value form after
                every layer. Turning it off is only useful for comparison.
            directions: Array ``(B, n, k)`` of fixed vectors per box. Also bounds
                the derivatives ``J(x) v`` along them, which is tighter than
                multiplying the bounds of ``J`` by ``v``. At a kink the
                components of the gradient jump together, and only this form
                sees it.
        """
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        if lo.shape != hi.shape or lo.shape[1] != self.n_in:
            raise ValueError(f"expected boxes of shape (B, {self.n_in}), got {lo.shape}")
        V = None if directions is None else np.asarray(directions, float)
        if V is not None and V.shape[:2] != lo.shape:
            raise ValueError(f"directions must have shape (B, {self.n_in}, k), got {V.shape}")
        parts = []
        for i in range(0, max(1, len(lo)), self._batch):
            j = slice(i, i + self._batch)
            parts.append(self._bounds(lo[j], hi[j], centred, None if V is None else V[j]))
        a, b, Jlo, Jhi = (np.concatenate(p) for p in zip(*parts))
        n = self.n_in
        return Enclosure(a, b, Jlo[..., :n], Jhi[..., :n],
                         None if V is None else Jlo[..., n:],
                         None if V is None else Jhi[..., n:])

    def linear_bounds(self, lo, hi, direction, queries, steps: int = 0):
        """
        Linear lower bounds of the output and its derivative along a direction.

        For every query ``(a, b)`` this returns ``p, q`` with
        ``a h(x) + b J(x) v >= p (x - c) + q`` on the whole box, ``c`` its centre.
        They come from one CROWN pass through the network and its derivative, so
        value, derivative and state stay correlated.

        Args:
            lo, hi: Arrays ``(B, n)``.
            direction: One vector ``v`` per box, ``(B, n)``.
            queries: Array ``(K, 2)`` of pairs ``(a, b)``.
            steps: Gradient steps to optimise the slopes (alpha-CROWN).

        Returns:
            ``p`` of shape ``(B, K, n)`` and ``q`` of shape ``(B, K)``.
        """
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        V = np.asarray(direction, float)[..., None]
        return self._with_lines(lo, hi, V, queries, steps)[1:]

    def _with_lines(self, lo, hi, V, queries, steps=0):
        """:meth:`bounds` along ``V``, and :meth:`linear_bounds` along its last
        column, from one forward pass."""
        if self.n_out != 1:
            raise ValueError("linear bounds need a scalar network")
        n, K, parts = self.n_in, len(queries), []
        size = min(self._batch, max(1, _CHUNK // (17 * K * self._widest)))
        for i in range(0, max(1, len(lo)), size):
            a, b, v = lo[i:i + size], hi[i:i + size], V[i:i + size]
            trace = []
            out = self._bounds(a, b, True, v, trace)
            c = 0.5 * (a + b)
            layers, sizes = self._relaxations(trace, K)
            parts.append(out + crown.backward(
                layers, sizes, c, np.maximum(b - c, c - a), v[..., -1], queries, steps))
        vlo, vhi, Jlo, Jhi, p, q = (np.concatenate(x) for x in zip(*parts))
        return Enclosure(vlo, vhi, Jlo[..., :n], Jhi[..., :n], Jlo[..., n:],
                         Jhi[..., n:]), p, q

    def _relaxations(self, trace, K):
        """The layer relaxations for :func:`crown.backward`, from the bounds that a forward
        pass recorded in ``trace``, and the sizes for its rounding pad.
        """
        layers, sizes = [], []
        for step, (a, b, tl, tu) in zip(self._steps, trace):
            sizes.append((_size(a, b), _size(tl, tu)))
            if step[0] == "linear":
                layers.append(crown._Linear(step[1], step[2]))
            elif step[0] == "act":
                f, df, curvatures = step[4]
                layers.append(crown._Activation(f, df, curvatures, a, b, *step[2](a, b),
                                                tl, tu, step[3], K, step[5]))
            else:
                e = step[1]
                dlo, dhi = e.derivative_range(a, b)
                layers.append(crown._Edges(e, a, b, dlo, dhi,
                                           _edge_slopes(e, a, b, dlo, dhi), tl, tu))
        return layers, sizes

    def _bounds(self, lo, hi, centred, V, trace=None):
        """One forward pass over a chunk of boxes.

        Bounds of the values ``[a, b]`` and of the derivatives ``[Jlo, Jhi]`` go through the
        network together. The columns of the derivatives are the unit vectors, followed by
        the directions ``V``.

        Returns ``(a, b, Jlo, Jhi)``. ``trace``, if given, receives the bounds at the input
        of every step, for the last direction.
        """
        B, n = lo.shape
        c = 0.5 * (lo + hi)
        # radius as seen from the rounded centre
        r = np.maximum(hi - c, c - lo)
        a, b = lo, hi
        zl = zu = c  # Enclose the centre through the entire prefix.
        if self.both_sides:                       # step over a kink on the edge
            a, b = lo - _ROUND * (1.0 + np.abs(lo)), hi + _ROUND * (1.0 + np.abs(hi))
        # derivatives along the unit vectors, then along the given directions
        seed = np.broadcast_to(np.eye(n), (B, n, n))
        if V is not None:
            seed = np.concatenate([seed, V], axis=2)
        Jlo = Jhi = seed
        along = None if V is None else _Affine(V)
        for step in self._steps:
            edge_error = 0.0
            if trace is not None:
                trace.append((a, b, Jlo[..., -1], Jhi[..., -1]))
            if step[0] == "linear":
                W, bias = step[1], step[2]
                P, N = np.maximum(W, 0), np.minimum(W, 0)
                size = np.maximum(np.abs(a), np.abs(b)) @ np.abs(W).T + np.abs(bias)
                a, b = a @ P.T + b @ N.T + bias, b @ P.T + a @ N.T + bias
                if centred:
                    zl, zu = zl @ P.T + zu @ N.T + bias, zu @ P.T + zl @ N.T + bias
                error = _dot_error(W, _size(Jlo, Jhi))
                Jlo, Jhi = P @ Jlo + N @ Jhi - error, P @ Jhi + N @ Jlo + error
                if along is not None:
                    along.linear(W)
            elif step[0] == "act":
                dlo, dhi = step[2](a, b)
                if centred:
                    zl, zu = step[1](zl, zu)
                a, b = step[1](a, b)
                if along is not None:
                    along.scale(dlo, dhi, _size(Jlo, Jhi)[..., n:], kinks=step[3])
                Jlo, Jhi = _product(dlo[..., None], dhi[..., None], Jlo, Jhi)
                size = np.maximum(np.abs(a), np.abs(b))
            else:
                e = step[1]
                dlo, dhi = e.derivative_range(a, b)                  # (B, Q, P)
                if along is not None:
                    along.edges(*_edge_slopes(e, a, b, dlo, dhi),
                                bound=_size(Jlo, Jhi)[..., n:])
                # Near a knot, cancellation can hide the size of the coefficients.
                edge_error = e.allowance(_size(a, b)).sum(-1)
                vlo, vhi = e.range(a, b)
                size = np.maximum(np.abs(vlo), np.abs(vhi)).sum(-1)
                a, b = vlo.sum(-1), vhi.sum(-1)
                if centred:
                    cl, cu = e.range(zl, zu)
                    zl, zu = cl.sum(-1), cu.sum(-1)
                Jlo, Jhi = _product(dlo[..., None], dhi[..., None],
                                    Jlo[:, None], Jhi[:, None])      # (B, Q, P, n)
                Jlo, Jhi = Jlo.sum(2), Jhi.sum(2)
            # Pad every step for rounding, by the size of its terms.
            pad = _ROUND * (1.0 + size) + edge_error
            a, b = a - pad, b + pad
            jpad = _ROUND * (1.0 + _size(Jlo, Jhi))
            Jlo, Jhi = Jlo - jpad, Jhi + jpad
            if along is not None:
                along.R = along.R + _ROUND * (1.0 + along.size())
                # The affine form of the directions is a second bound, so the tighter one
                # counts.
                r_ = along.size() - np.abs(along.c)
                Jlo[..., n:] = np.maximum(Jlo[..., n:], along.c - r_)
                Jhi[..., n:] = np.minimum(Jhi[..., n:], along.c + r_)
            if centred:
                # Mean value form: |h(x) - h(c)| <= sum_i max|dh/dx_i| r_i. It beats the
                # interval bounds on small boxes.
                zl, zu = zl - pad, zu + pad
                dev = (_size(Jlo, Jhi)[..., :n] * r[:, None]).sum(-1)
                a, b = np.maximum(a, zl - dev), np.minimum(b, zu + dev)
        return a, b, Jlo, Jhi
