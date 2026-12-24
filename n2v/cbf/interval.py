"""
Interval arithmetic for plant dynamics written in plain NumPy.

``f(x)`` written with ordinary NumPy functions can be called on an
:class:`Interval` as it is, and returns bounds of ``f`` over the whole box.
Anything without an interval rule raises instead of returning a wrong bound.
"""


import numpy as np

__all__ = ["Interval"]

_EPS = 8 * np.finfo(np.float64).eps
_TINY = np.finfo(np.float64).tiny


def _out(lo, hi, *, underflow=False):
    """Widen by a few units in the last place to absorb rounding."""
    with np.errstate(invalid="ignore"):
        # Keep exact zeros on domain boundaries, but enclose values rounded to zero.
        gap = np.finfo(np.float64).smallest_subnormal * underflow
        lo = np.where(lo == 0, -gap, lo - _EPS * np.abs(lo) - _TINY)
        hi = np.where(hi == 0, gap, hi + _EPS * np.abs(hi) + _TINY)
    return Interval(np.where(np.isnan(lo), -np.inf, lo),
                    np.where(np.isnan(hi), np.inf, hi))


def _times(a, b):
    """Endpoint product and whether a nonzero product rounded to zero."""
    with np.errstate(invalid="ignore", over="ignore"):
        c = a * b
    zero = (a == 0) | (b == 0)  # 0 * inf = 0 at an endpoint
    return np.where(zero, 0.0, c), (c == 0) & ~zero


class Interval(np.lib.mixins.NDArrayOperatorsMixin):
    """
    Array of closed intervals ``[lo, hi]``.

    Supports ``+ - * /``, integer powers, ``constant_matrix @ x``, ``sin``,
    ``cos``, ``tan``, ``exp``, ``log``, ``sqrt``, ``tanh``, ``abs``, ``square``,
    ``minimum``, ``maximum``, ``clip``, ``stack``, ``concatenate`` and ``sum``.
    Every occurrence of a variable is treated as independent, so ``x * x`` is
    looser than ``x ** 2``.

    Args:
        lo, hi: Arrays of equal shape with ``lo <= hi``.
    """

    def __init__(self, lo, hi) -> None:
        self.lo, self.hi = np.broadcast_arrays(np.asarray(lo, dtype=np.float64),
                                               np.asarray(hi, dtype=np.float64))
        if not np.all(self.lo <= self.hi):                  # also catches NaN
            raise ValueError("Interval needs lo <= hi")

    # ---------------------------------------------------------------- arrays

    @property
    def shape(self):
        return self.lo.shape

    @property
    def ndim(self):
        return self.lo.ndim

    def __len__(self):
        return len(self.lo)

    def __getitem__(self, key):
        return Interval(self.lo[key], self.hi[key])

    def reshape(self, *shape):
        return Interval(self.lo.reshape(*shape), self.hi.reshape(*shape))

    def __repr__(self):
        return f"Interval(lo={self.lo!r}, hi={self.hi!r})"

    def __array__(self, dtype=None, copy=None):
        raise TypeError("an Interval is not an array of numbers. In dynamics, "
                        "use np.stack([...]) or return a list, not np.array([...])")

    def __bool__(self):
        raise TypeError("the truth value of an Interval is undefined: dynamics "
                        "with data-dependent branches are not supported")

    # -------------------------------------------------------------- dispatch

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        rule = _RULES.get(ufunc)
        if method != "__call__" or kwargs or rule is None:
            raise TypeError(f"no interval rule for np.{ufunc.__name__}"
                            f"{'' if method == '__call__' else '.' + method}; "
                            f"supported: {', '.join(sorted(u.__name__ for u in _RULES))}")
        return rule(*inputs)

    def __array_function__(self, func, types, args, kwargs):
        rule = _FUNCTIONS.get(func)
        if rule is None:
            raise TypeError(f"no interval rule for np.{func.__name__}")
        return rule(*args, **kwargs)


def _iv(x) -> Interval:
    """``x`` as an interval; a number becomes an interval without width."""
    if isinstance(x, Interval):
        return x
    x = np.asarray(x)
    if x.dtype == object:
        raise TypeError("mix of intervals and numbers in one array; use np.stack")
    return Interval(x, x)


# ----------------------------------------------------------------- arithmetic

def _add(x, y):
    x, y = _iv(x), _iv(y)
    return _out(x.lo + y.lo, x.hi + y.hi)


def _neg(x):
    return Interval(-x.hi, -x.lo)


def _mul(x, y):
    """The extremes of a product are among the products of the ends."""
    x, y = _iv(x), _iv(y)
    p, lost = zip(*(_times(a, b) for a in (x.lo, x.hi) for b in (y.lo, y.hi)))
    return _out(np.minimum.reduce(p), np.maximum.reduce(p), underflow=np.any(lost, axis=0))


def _reciprocal(x):
    """``1 / x``, the whole real line where ``x`` may be zero."""
    zero = (x.lo <= 0) & (x.hi >= 0)
    with np.errstate(divide="ignore"):
        lo, hi = 1.0 / x.hi, 1.0 / x.lo
    return _out(np.where(zero, -np.inf, lo), np.where(zero, np.inf, hi))


def _power(x, n):
    """``x ** n`` for one constant exponent, an integer or 1/2. This is tighter than a repeated
    product, which forgets that its factors are equal.
    """
    if isinstance(n, Interval) or not isinstance(x, Interval):
        raise TypeError("no interval rule for an uncertain exponent")
    n = np.asarray(n)
    if n.ndim:
        raise TypeError("interval powers need a single exponent")
    n = float(n)
    if n == 0.5:
        return _sqrt(x)
    if n != int(n):
        raise TypeError(f"interval powers need an integer exponent, got {n}")
    n = int(n)
    if n < 0:
        return _reciprocal(_power(x, -n))
    a, b = x.lo ** n, x.hi ** n
    underflow = ((a == 0) & (x.lo != 0)) | ((b == 0) & (x.hi != 0))
    if n % 2 or n == 0:
        return _out(a, b, underflow=underflow)
    # An even power has its minimum at zero if the interval contains it.
    lo = np.where((x.lo <= 0) & (x.hi >= 0), 0.0, np.minimum(a, b))
    result = _out(lo, np.maximum(a, b), underflow=underflow)
    return Interval(np.maximum(0., result.lo), result.hi)


def _dot_error(A, magnitude):
    """Bound dot product roundoff by the size of the terms before cancellation."""
    n = A.shape[-1]
    return _EPS * n * (np.abs(A) @ magnitude) + n * _TINY


def _matmul(A, x):
    """A constant matrix times an interval vector or batch."""
    if isinstance(A, Interval) or not isinstance(x, Interval):
        raise TypeError("interval rule for @ needs a constant matrix on the left")
    A = np.asarray(A, dtype=np.float64)
    # Positive entries keep the order of the ends, negative ones swap it.
    P, N = np.maximum(A, 0), np.minimum(A, 0)
    lo, hi = P @ x.lo + N @ x.hi, P @ x.hi + N @ x.lo
    pad = _dot_error(A, np.maximum(np.abs(x.lo), np.abs(x.hi)))
    return Interval(lo - pad, hi + pad)


def _sum(x, axis=None):
    """``np.sum``, padded by the size of the terms, since the result may be much smaller."""
    n = x.lo.size if axis is None else x.lo.shape[axis]
    pad = _EPS * n * np.maximum(np.abs(x.lo), np.abs(x.hi)).sum(axis)
    return Interval(x.lo.sum(axis) - pad, x.hi.sum(axis) + pad)


# ------------------------------------------------------------------ functions

def _monotone(f, floor=None):
    """Rule for an increasing function, defined from ``floor`` on."""
    def rule(x):
        if floor is not None and np.any(x.lo < floor):
            raise ValueError(f"np.{f.__name__} of an interval below {floor}; "
                             f"shrink the domain or rewrite the dynamics")
        with np.errstate(divide="ignore", over="ignore"):
            return _out(f(x.lo), f(x.hi), underflow=f is np.exp)
    return rule


_sqrt = _monotone(np.sqrt, floor=0.0)


def _hits(x, start, period):
    """Whether ``start + k * period`` lies in the interval, erring towards yes."""
    pad = 1e-12 * (1.0 + np.maximum(np.abs(x.lo), np.abs(x.hi)))
    with np.errstate(invalid="ignore"):
        # k gives the first such point from the lower end on. The comparison is negated,
        # because it is false for NaN, so that an unbounded interval counts as a hit.
        k = np.ceil((x.lo - pad - start) / period)
        return ~(start + k * period > x.hi + pad)


def _wave(f, top):
    """Rule for sine and cosine, whose maximum lies at ``top`` plus multiples of 2 pi. Between
    two extremes the function is monotone, so the ends give the range.
    """
    def rule(x):
        with np.errstate(invalid="ignore"):
            a, b = f(x.lo), f(x.hi)
        r = _out(np.minimum(a, b), np.maximum(a, b))
        return Interval(np.where(_hits(x, top + np.pi, 2 * np.pi), -1.0, r.lo),
                        np.where(_hits(x, top, 2 * np.pi), 1.0, r.hi))
    return rule


def _tan(x):
    """``tan``, the whole real line if a pole may lie in the interval."""
    pole = _hits(x, np.pi / 2, np.pi)
    # 0 and 1 only stand in for the values next to a pole, which are replaced below.
    r = _out(np.where(pole, 0.0, np.tan(x.lo)), np.where(pole, 1.0, np.tan(x.hi)))
    return Interval(np.where(pole, -np.inf, r.lo), np.where(pole, np.inf, r.hi))


def _abs(x):
    a, b = np.abs(x.lo), np.abs(x.hi)
    return Interval(np.where((x.lo <= 0) & (x.hi >= 0), 0.0, np.minimum(a, b)),
                    np.maximum(a, b))


# Minimum and maximum increase in both arguments and do not round, so the ends are exact.
def _minimum(x, y):
    x, y = _iv(x), _iv(y)
    return Interval(np.minimum(x.lo, y.lo), np.minimum(x.hi, y.hi))


def _maximum(x, y):
    x, y = _iv(x), _iv(y)
    return Interval(np.maximum(x.lo, y.lo), np.maximum(x.hi, y.hi))


# The NumPy functions that the user's dynamics, controllers and regions may use. Every rule
# must contain all values over the interval. Anything else raises an error.
_RULES = {
    np.add: _add,
    np.subtract: lambda x, y: _add(x, _neg(_iv(y))),
    np.negative: _neg,
    np.positive: lambda x: x,
    np.multiply: _mul,
    np.true_divide: lambda x, y: _mul(x, _reciprocal(_iv(y))),
    np.power: _power,
    np.float_power: _power,
    np.square: lambda x: _power(x, 2),
    np.reciprocal: _reciprocal,
    np.matmul: _matmul,
    np.sin: _wave(np.sin, np.pi / 2),
    np.cos: _wave(np.cos, 0.0),
    np.tan: _tan,
    np.exp: _monotone(np.exp),
    np.log: _monotone(np.log, floor=0.0),
    np.sqrt: _sqrt,
    np.tanh: _monotone(np.tanh),
    np.absolute: _abs,
    np.fabs: _abs,
    np.minimum: _minimum,
    np.maximum: _maximum,
}


def _join(f):
    """Rule for ``np.stack`` and ``np.concatenate``."""
    def rule(xs, axis=0):
        xs = [_iv(x) for x in xs]
        if f is np.stack:                       # let constants sit next to batches
            shape = np.broadcast_shapes(*(x.shape for x in xs))
            xs = [Interval(np.broadcast_to(x.lo, shape), np.broadcast_to(x.hi, shape))
                  for x in xs]
        return Interval(f([x.lo for x in xs], axis=axis), f([x.hi for x in xs], axis=axis))
    return rule


_FUNCTIONS = {
    np.stack: _join(np.stack),
    np.concatenate: _join(np.concatenate),
    np.sum: _sum,
    np.zeros_like: lambda x: np.zeros(x.shape),
    np.ones_like: lambda x: np.ones(x.shape),
    np.clip: lambda x, a, b: _minimum(_maximum(x, a), b),
}

