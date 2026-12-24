"""
Linear bounds for barrier conditions, in the style of alpha,beta-CROWN.

The derivative condition of a barrier ``h`` couples three things over a box: the
value ``h(x)``, the gradient ``J(x)`` and the vector field ``F(x)``.  Bounding
each on its own loses their correlation, and the bound then improves only
linearly as the box shrinks.  Here the whole condition is bounded from below by
one linear function of ``x``:

* :func:`backward` runs CROWN through the network *and* its derivative along a
  fixed direction, so ``a h(x) + b J(x) v >= p (x - c) + q``;
* :class:`Dual` gives the linear part of the vector field, by forward
  differentiation in interval arithmetic of the user's own NumPy function;
* :func:`minimum_on_box` minimises the result over the box, with the constraint
  ``h >= -band`` attached through a Lagrange multiplier.

The slopes of the relaxations are free parameters, the ``alpha`` of alpha-CROWN,
and can be optimised.  The multiplier plays the role of ``beta`` in beta-CROWN
and is solved for exactly.
"""

import numpy as np
import torch

from n2v.cbf.interval import _FUNCTIONS, _RULES, Interval, _iv

__all__ = ["backward", "Dual", "minimum_on_box", "NoDerivativeRule"]

#: Samples per activation. The margin shrinks with their square.
_SAMPLES = 17
_EPS = 64 * np.finfo(np.float64).eps


# ---------------------------------------------------------------------------
# Backward bound propagation
# ---------------------------------------------------------------------------

class _Table:
    """Certified samples of functions on intervals: for every slope ``s``,
    ``min_i (low_i - s X_i) <= f(x) - s x <= max_i (high_i - s X_i)``."""

    def __init__(self, X, low, high, slope_lo, slope_hi=None):
        self.X, self.low, self.high = map(torch.as_tensor, (X, low, high))
        self.slope_lo = torch.as_tensor(slope_lo)
        self.slope_hi = self.slope_lo if slope_hi is None else torch.as_tensor(slope_hi)

    def line(self, L, slopes):
        """``(slope, offset)`` of a lower bound of ``L * f``, ``L: (B, K, m)``."""
        lo, hi = slopes
        P, N = L.clamp(min=0), L.clamp(max=0)
        X = self.X[:, None]
        off_lo = (self.low[:, None] - lo[..., None] * X).amin(-1)
        off_hi = (self.high[:, None] - hi[..., None] * X).amax(-1)
        return P * lo + N * hi, P * off_lo + N * off_hi

    def start(self, K):
        """Initial slopes, one copy per query."""
        return [s[:, None].expand(-1, K, -1).clone()
                for s in (self.slope_lo, self.slope_hi)]


def _chord(f, a, b):
    """Slope between the end points, and 0 on an interval without width."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (f(b) - f(a)) / (b - a)
    return np.where(np.isfinite(s), s, 0.0)


def _smooth_table(f, curvature, a, b):
    """Samples with the margin of linear interpolation, ``max|f''| h^2 / 8``."""
    t = np.linspace(0.0, 1.0, _SAMPLES)
    X = a[..., None] * (1.0 - t) + b[..., None] * t
    y = f(X)
    margin = curvature * ((b - a) / (_SAMPLES - 1)) ** 2 / 8.0
    margin = (margin + _EPS * (1.0 + np.abs(y).max(-1)))[..., None]
    return _Table(X, y - margin, y + margin, _chord(f, a, b))


def _kinked_table(slope, a, b):
    """(Leaky) ReLU: exact with samples at both ends and at the kink."""
    def f(x):
        return np.where(x > 0, x, slope * x)
    X = np.stack([a, np.clip(0.0, a, b), b], -1)
    chord = _chord(f, a, b)
    steep = np.where(b > -a, 1.0, slope)              # the smaller triangle
    return _Table(X, f(X), f(X), np.where((a < 0) & (b > 0) & (slope <= 1), steep, chord),
                  chord)


def _bilinear(gl, gu, tl, tu):
    """``(slope, offset)`` in ``t`` of a lower bound of ``g t`` for all
    ``g in [gl, gu]``: the chord of the concave function ``min(gl t, gu t)``."""
    at_lo, at_hi = torch.minimum(gl * tl, gu * tl), torch.minimum(gl * tu, gu * tu)
    wide = tu - tl > 1e-12 * (1.0 + tl.abs() + tu.abs())
    s = torch.where(wide, (at_hi - at_lo) / torch.where(wide, tu - tl, 1.0), 0.0)
    return s, torch.minimum(at_lo - s * tl, at_hi - s * tu)


class _Linear:
    """``z = W y + b`` and ``s = W t``. Exact, so there is nothing to tune."""
    parameters = ()

    def __init__(self, W, b):
        self.W, self.b = torch.as_tensor(W), torch.as_tensor(b)

    def __call__(self, Lz, Lt, _):
        return Lz @ self.W, Lt @ self.W, (Lz * self.b).sum(-1)


class _Activation:
    """``z = f(y)`` and ``s = f'(y) t``."""

    def __init__(self, f, df, curvatures, a, b, dlo, dhi, tl, tu, kinks, K, slope=0.0):
        self.kinks = kinks
        # The bounds get an axis for the queries, so that they broadcast with (B, K, m).
        self.dl, self.du, self.tl, self.tu = (
            torch.as_tensor(v)[:, None] for v in (dlo, dhi, tl, tu))
        if kinks:
            self.f = _kinked_table(slope, a, b)
            self.parameters = self.f.start(K)
        else:
            self.f = _smooth_table(f, curvatures[0], a, b)
            self.df = _smooth_table(df, curvatures[1], a, b)
            mix = torch.full((len(a), K, a.shape[1]), 0.5, dtype=torch.float64)
            self.parameters = self.f.start(K) + self.df.start(K) + [mix]

    def __call__(self, Lz, Lt, par):
        p, off = self.f.line(Lz, par[:2])
        if self.kinks:
            # The value of a kinked unit is relaxed by a line. Its slope is an unknown
            # number in [dl, du], so the tangent term is bilinear.
            g = torch.stack([Lt * self.dl, Lt * self.du])
            s, o = _bilinear(g.amin(0), g.amax(0), self.tl, self.tu)
            return p, s, (off + o).sum(-1)
        # The two McCormick planes on the relevant side of L s = L f'(y) t,
        # mixed; any mixture in [0, 1] is a valid bound.
        m = par[4].clamp(0.0, 1.0)
        low = Lt >= 0
        t1, t2 = torch.where(low, self.tl, self.tu), torch.where(low, self.tu, self.tl)
        s = m * self.dl + (1 - m) * self.du            # factor of t
        w = m * t1 + (1 - m) * t2                      # factor of f'(y)
        const = -(m * self.dl * t1 + (1 - m) * self.du * t2)
        dp, doff = self.df.line(Lt * w, par[2:4])
        return p + dp, Lt * s, (off + Lt * const + doff).sum(-1)


class _Edges:
    """KAN layer: ``z_q = sum_p phi_qp(y_p)``, ``s_q = sum_p phi_qp'(y_p) t_p``."""

    parameters = ()

    def __init__(self, e, a, b, dlo, dhi, slopes, tl, tu):
        r = e.relax(a, b)
        error = e.allowance(np.maximum(np.abs(a), np.abs(b)), r.slope)
        self.S, self.lo, self.hi = map(torch.as_tensor, (
            r.slope, r.off_lo - error, r.off_hi + error))
        self.tl, self.tu = torch.as_tensor(tl)[:, None], torch.as_tensor(tu)[:, None]
        self.kinks = e.degree == 1
        if self.kinks:
            self.mid, self.rad, self.half = map(torch.as_tensor, slopes[:3])
        else:
            self.mid = torch.as_tensor(0.5 * (dlo + dhi))
            self.rad = torch.as_tensor(0.5 * (dhi - dlo))
            self.dS, self.dlo, self.dhi = map(torch.as_tensor, e.relax_derivative(a, b))

    def __call__(self, Lz, Lt, _):
        def lower(L, lo, hi):
            return L.clamp(min=0) @ lo + L.clamp(max=0) @ hi
        # The values: two parallel lines per edge, the one on the side of the sign counts.
        p, off = Lz @ self.S, lower(Lz, self.lo, self.hi).sum(-1)
        if self.kinks:
            # All edges leaving an input see the same side of its knot.
            g, h = Lt @ self.mid, (Lt @ self.half).abs()
            s, o = _bilinear(g - h, g + h, self.tl, self.tu)
            size = torch.maximum(self.tl.abs(), self.tu.abs())
            return p, s, off + (o - Lt.abs() @ self.rad * size).sum(-1)
        # Smooth edges: phi'(y) t = mid t + (phi'(y) - mid) tm + (phi'(y) - mid) (t - tm).
        # The middle term is linear in phi', which has lines of its own. The last one is at
        # most rad rt.
        tm, rt = 0.5 * (self.tl + self.tu), 0.5 * (self.tu - self.tl)
        s = Lt @ self.mid
        # tm multiplies whole columns, so its sign decides which side is needed
        P, N = Lt.clamp(min=0), Lt.clamp(max=0)
        low, high = P @ self.dlo + N @ self.dhi, P @ self.dhi + N @ self.dlo
        o = torch.where(tm >= 0, tm * low, tm * high)
        o = o - s * tm - Lt.abs() @ self.rad * rt
        return p + (Lt @ self.dS) * tm, s, off + o.sum(-1)


def backward(steps, sizes, c, r, v, queries, iterations=0):
    """
    Linear lower bounds of ``a h(x) + b J(x) v`` on boxes ``c +- r``.

    Args:
        steps: Layer relaxations, input to output.
        sizes: ``(|values|, |tangents|)`` at the input of every step, for the
            rounding pad.
        v: Directions ``(B, n)``.
        queries: Pairs ``(a, b)``, array ``(K, 2)``.
        iterations: Steps of gradient ascent on the slopes. The best bound seen
            is returned, so more steps never loosen it.

    Returns:
        ``(p, q)``, shapes ``(B, K, n)`` and ``(B, K)``: the bound
        ``p (x - c) + q``.
    """
    B, Q = len(c), torch.as_tensor(np.asarray(queries, dtype=np.float64))
    c, r, v = map(torch.as_tensor, (c, r, v))
    sizes = [(torch.as_tensor(z)[:, None], torch.as_tensor(t)[:, None]) for z, t in sizes]
    par = [list(s.parameters) for s in steps]

    def sweep():
        """One backward pass: the slopes ``p`` and the offset ``q``, padded for rounding."""
        # Lz and Lt are the coefficients of the values and of the tangents at the current
        # layer.
        Lz = Q[None, :, :1].expand(B, -1, -1)
        Lt = Q[None, :, 1:].expand(B, -1, -1)
        q = torch.zeros(B, len(Q), dtype=torch.float64)
        mag = q
        for s, w, (z, t) in zip(reversed(steps), reversed(par), reversed(sizes)):
            Lz, Lt, off = s(Lz, Lt, w)
            q = q + off
            mag = mag + off.abs() + (Lz.abs() * z).sum(-1) + (Lt.abs() * t).sum(-1)
        # At the input the tangent is the fixed direction v, and the state is written as
        # c + (x - c).
        q = q + (Lz * c[:, None]).sum(-1) + (Lt * v[:, None]).sum(-1)
        return Lz, q - _EPS * (1.0 + mag)

    def low(p, q):
        """The minimum of the bound over the box, which the ascent raises."""
        return q - (p.abs() * r[:, None]).sum(-1)

    free = [w for ws in par for w in ws]
    if not iterations or not free:
        with torch.no_grad():
            p, q = sweep()
        return p.numpy(), q.numpy()
    for w in free:
        w.requires_grad_()
    opt = torch.optim.Adam(free, lr=0.1)
    best = None
    with torch.enable_grad():
        # Every iterate is a valid bound, so the best one per box and query is kept.
        for i in range(iterations + 1):
            p, q = sweep()
            m = low(p, q)
            if best is None:
                best = [p.detach(), q.detach(), m.detach()]
            else:
                up = m.detach() > best[2]
                best = [torch.where(up[..., None], p.detach(), best[0]),
                        torch.where(up, q.detach(), best[1]),
                        torch.where(up, m.detach(), best[2])]
            if i < iterations:
                opt.zero_grad()
                (-m.sum()).backward()
                opt.step()
    return best[0].numpy(), best[1].numpy()


# ---------------------------------------------------------------------------
# Minimum over a box
# ---------------------------------------------------------------------------

def minimum_on_box(p, q, r, g=None, k=None):
    """
    Lower bound of ``min p y + q`` over ``|y| <= r``, subject to ``g y + k <= 0``.

    For any ``beta >= 0`` the value ``min p y + q + beta (g y + k)`` is a lower
    bound. It is concave and piecewise linear in ``beta``, so its maximum is at
    zero or where a coefficient ``p + beta g`` vanishes; all of these are tried.

    Args:
        p, g: Arrays ``(B, n)``.
        q, k: Arrays ``(B,)``.
        r: Radii ``(B, n)``.

    Returns:
        Array ``(B,)``, ``inf`` where no point of the box meets the constraint.
    """
    low = q - (np.abs(p) * r).sum(1)
    if g is None:
        return low
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        beta = -p / g
    # The candidates for beta. An unusable one becomes 0, which repeats the bound above.
    beta = np.where(np.isfinite(beta) & (beta > 0), beta, 0.0)            # (B, n)
    coef = p[:, None] + beta[..., None] * g[:, None]                      # (B, n, n)
    value = q[:, None] + beta * k[:, None] - (np.abs(coef) * r[:, None]).sum(2)
    size = np.abs(q)[:, None] + beta * np.abs(k)[:, None] + (
        (np.abs(p)[:, None] + beta[..., None] * np.abs(g)[:, None]) * r[:, None]).sum(2)
    low = np.maximum(low, (value - _EPS * size).max(1))
    least = k - (np.abs(g) * r).sum(1)
    empty = least > _EPS * (np.abs(k) + (np.abs(g) * r).sum(1))
    return np.where(empty, np.inf, low)


# ---------------------------------------------------------------------------
# Vector field
# ---------------------------------------------------------------------------

class NoDerivativeRule(TypeError):
    """The dynamics use a function that :class:`Dual` cannot differentiate."""


class Dual(np.lib.mixins.NDArrayOperatorsMixin):
    """
    Interval of a function together with intervals of its partial derivatives.

    ``val`` has some shape ``S`` and ``der`` the shape ``S + (n,)``.  Dynamics
    written for NumPy arrays run on it unchanged.
    """

    def __init__(self, val: Interval, der: Interval) -> None:
        self.val, self.der = val, der

    @classmethod
    def variable(cls, x: Interval) -> "Dual":
        """The state itself, shape ``(n, B)``."""
        n, B = x.shape
        d = np.broadcast_to(np.eye(n)[:, None], (n, B, n))
        return cls(x, Interval(d, d))

    @property
    def shape(self):
        return self.val.shape

    @property
    def ndim(self):
        return self.val.ndim

    def __len__(self):
        return len(self.val)

    def __getitem__(self, key):
        full = key if isinstance(key, tuple) else (key,)
        # An ellipsis would otherwise swallow the last axis of the derivatives.
        if any(k is Ellipsis for k in full):
            full = full + (slice(None),)
        return Dual(self.val[key], self.der[full])

    def __array__(self, dtype=None, copy=None):
        raise TypeError("a Dual is not an array of numbers")

    def __bool__(self):
        raise TypeError("the truth value of a Dual is undefined")

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        rule = _DUAL_RULES.get(ufunc)
        if method != "__call__" or kwargs or rule is None:
            raise NoDerivativeRule(f"np.{ufunc.__name__}")
        return rule(*inputs)

    def __array_function__(self, func, types, args, kwargs):
        rule = _DUAL_FUNCTIONS.get(func)
        if rule is None:
            raise NoDerivativeRule(f"np.{func.__name__}")
        return rule(*args, **kwargs)


def _parts(x, n):
    """Value and derivative of a dual or of a constant."""
    if isinstance(x, Dual):
        return x.val, x.der
    x = _iv(x)
    return x, _iv(np.zeros(x.shape + (n,)))


def _width(*xs):
    """The number of variables that the duals among ``xs`` are differentiated by."""
    return next(x.der.shape[-1] for x in xs if isinstance(x, Dual))


def _d_add(x, y):
    """Sum rule. One of the two may be a constant."""
    n = _width(x, y)
    (a, da), (b, db) = _parts(x, n), _parts(y, n)
    return Dual(a + b, da + db)


def _d_mul(x, y):
    """Product rule. One of the two may be a constant."""
    n = _width(x, y)
    (a, da), (b, db) = _parts(x, n), _parts(y, n)
    return Dual(a * b, a[..., None] * db + b[..., None] * da)


def _chain(f, df):
    """Rule for a function of one variable with derivative ``df``."""
    def rule(x):
        return Dual(f(x.val), df(x.val)[..., None] * x.der)
    return rule


def _d_power(x, k):
    """Power rule for one constant exponent, an integer or 1/2."""
    if isinstance(k, Dual) or np.ndim(k):
        raise NoDerivativeRule("an uncertain exponent")
    if float(k) == 0.5:
        return _DUAL_RULES[np.sqrt](x)
    if float(k) != int(k):
        raise NoDerivativeRule("a fractional exponent")
    k = int(k)
    return Dual(x.val ** k, (float(k) * x.val ** (k - 1))[..., None] * x.der)


def _d_matmul(A, x):
    """A constant matrix times a dual, one partial derivative at a time."""
    if isinstance(A, Dual):
        raise NoDerivativeRule("a state-dependent matrix on the left of @")
    d = [np.matmul(A, x.der[..., j]) for j in range(x.der.shape[-1])]
    return Dual(np.matmul(A, x.val), np.stack(d, axis=-1))


def _d_sum(x, axis=None):
    """``np.sum``. The axis counts from the front, because ``der`` has one axis more than
    ``val``.
    """
    ndim = x.val.ndim
    if axis is None:
        d = [np.sum(x.der[..., j]) for j in range(x.der.shape[-1])]
        return Dual(np.sum(x.val), np.stack(d, axis=-1))
    return Dual(np.sum(x.val, axis=axis), np.sum(x.der, axis=axis % ndim))


def _d_join(f):
    """Rule for ``np.stack`` and ``np.concatenate``. The axis is made positive for the same
    reason as in :func:`_d_sum`.
    """
    def rule(xs, axis=0):
        n = _width(*xs)
        parts = [_parts(x, n) for x in xs]
        if f is np.stack:
            shape = np.broadcast_shapes(*(v.shape for v, _ in parts))
            axis = axis % (len(shape) + 1)
        else:
            axis = axis % parts[0][0].ndim
        return Dual(_FUNCTIONS[f]([v for v, _ in parts], axis=axis),
                    _FUNCTIONS[f]([d for _, d in parts], axis=axis))
    return rule


# What the dynamics may use. A function that is missing here raises NoDerivativeRule, and
# the verifier then bounds the condition with intervals only.
_DUAL_RULES = {
    np.add: _d_add,
    np.negative: lambda x: Dual(-x.val, -x.der),
    np.positive: lambda x: x,
    # A constant becomes an interval first: in an unsigned type, -1 is not a negative number.
    np.subtract: lambda x, y: _d_add(x, -(y if isinstance(y, Dual) else _iv(y))),
    np.multiply: _d_mul,
    np.true_divide: lambda x, y: _d_mul(
        x, _DUAL_RULES[np.reciprocal](y) if isinstance(y, Dual)
        else _RULES[np.reciprocal](_iv(y))),
    np.reciprocal: _chain(_RULES[np.reciprocal],
                          lambda v: -_RULES[np.reciprocal](v ** 2)),
    np.power: _d_power,
    np.float_power: _d_power,
    np.square: lambda x: _d_power(x, 2),
    np.matmul: _d_matmul,
    np.sin: _chain(np.sin, np.cos),
    np.cos: _chain(np.cos, lambda v: -np.sin(v)),
    np.tan: _chain(np.tan, lambda v: 1.0 + np.tan(v) ** 2),
    np.exp: _chain(np.exp, np.exp),
    np.log: _chain(np.log, _RULES[np.reciprocal]),
    np.sqrt: _chain(np.sqrt, lambda v: _RULES[np.reciprocal](2.0 * np.sqrt(v))),
    np.tanh: _chain(np.tanh, lambda v: 1.0 - np.tanh(v) ** 2),
}

_DUAL_FUNCTIONS = {
    np.stack: _d_join(np.stack),
    np.concatenate: _d_join(np.concatenate),
    np.sum: _d_sum,
    np.zeros_like: lambda x: np.zeros(x.shape),
    np.ones_like: lambda x: np.ones(x.shape),
}
