"""Interval arithmetic with first and second derivatives.

The dynamics of a plant are a Python function that computes with numpy.
Called with `Interval` entries, the function gives a range of each of its
outputs over a box. Called with `_Jet` entries, it gives a range of the
value, of the gradient and of the Hessian. A simulation calls it with
`_Numbers` entries. numpy passes `np.sin(x)` on to
`x.sin()` for an object that is no array, so the same function serves the
simulation and the sets.

Every operation rounds outward. An elementary function of numpy is taken to
be within eight units of 2^-53 of the exact value, the accuracy that the
layer rules of n2v assume for exp and tanh.
"""

import math
import numbers
from typing import Callable, Sequence, Tuple

import numpy as np

from n2v.utils.ns_certificate import _add_dir, _div_dir, _mul_dir, rounded_sum_error

_FUNCTION_ERROR = 2.0 ** -50
_TINY = 2.0 ** -1073
_HALF_PI = math.pi / 2

SUPPORTED = ("+, -, *, /, @, a power with an integer exponent, and np.sin, np.cos, np.tan, np.exp, "
             "np.log, np.sqrt, np.tanh, np.arctan and np.square")


class PoleError(ValueError):
    """The box holds a point at which the dynamics have no value."""


def _is_number(value) -> bool:
    return isinstance(value, numbers.Real) or (isinstance(value, np.ndarray) and value.dtype.kind in 'fiub')


def _negative(value):
    """-value. A number is taken out of its NumPy type first, because an unsigned type has no
    negative numbers: -np.uint8(1) is 255."""
    if isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, np.ndarray) and value.dtype.kind in 'iub':
        value = value.astype(np.float64)
    return -value


def _integer(exponent) -> int:
    """The exponent as an int. Other exponents have no rule here."""
    if not isinstance(exponent, numbers.Real) or exponent != int(exponent):
        raise TypeError("no rule for a power whose exponent is not an integer")
    return int(exponent)


class _Arithmetic:
    """What `Interval` and `_Jet` share: every operation that follows from
    the sum, the product, the reciprocal and `_apply`."""

    __hash__ = None

    def _refuse(self, *_):
        raise TypeError("no rule for a comparison")

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __bool__ = _refuse

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __pos__(self):
        return self

    def __sub__(self, other):
        return self + _negative(other)

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):
        if _is_number(other):
            other = self._constant(other)
        elif not isinstance(other, type(self)):
            return NotImplemented
        return self * other.reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal() * other

    def __pow__(self, exponent):
        return self._apply(*_power(_integer(exponent)))

    def square(self):
        return self ** 2

    # Each function passes itself and its first two derivatives to `_apply`. An `Interval` uses the first of
    # them, a `_Jet` all three.
    def sin(self):
        return self._apply(_sin, _cos, lambda x: -_sin(x))

    def cos(self):
        return self._apply(_cos, lambda x: -_sin(x), lambda x: -_cos(x))

    def tan(self):
        return self.sin() / self.cos()

    def exp(self):
        return self._apply(_exp, _exp, _exp)

    def log(self):
        return self._apply(_log, lambda x: x.reciprocal(), lambda x: -(x.reciprocal() ** 2))

    def sqrt(self):
        return self._apply(_sqrt, lambda x: 0.5 * _sqrt(x).reciprocal(),
                           lambda x: -0.25 * (_sqrt(x) * x).reciprocal())

    def tanh(self):
        return self._apply(_tanh, lambda x: 1.0 - _tanh(x) ** 2,
                           lambda x: -2.0 * _tanh(x) * (1.0 - _tanh(x) ** 2))

    def arctan(self):
        return self._apply(_arctan, lambda x: (1.0 + x ** 2).reciprocal(),
                           lambda x: -2.0 * x * (1.0 + x ** 2).reciprocal() ** 2)


class Interval(_Arithmetic):
    """An array of intervals [lo, hi], with the arithmetic entry by entry."""

    def __init__(self, lo, hi) -> None:
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)

    def __repr__(self) -> str:
        return f"Interval({self.lo}, {self.hi})"

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.lo.shape

    def __getitem__(self, key) -> 'Interval':
        return Interval(self.lo[key], self.hi[key])

    @staticmethod
    def _constant(value) -> 'Interval':
        return Interval(value, value)

    def __neg__(self) -> 'Interval':
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        if _is_number(other):
            other = self._constant(other)
        elif not isinstance(other, Interval):
            return NotImplemented
        return Interval(_add_dir(self.lo, other.lo, -1.0), _add_dir(self.hi, other.hi, 1.0))

    def __mul__(self, other):
        if _is_number(other):
            other = self._constant(other)
        elif not isinstance(other, Interval):
            return NotImplemented
        ends = [(self.lo, other.lo), (self.lo, other.hi), (self.hi, other.lo), (self.hi, other.hi)]
        with np.errstate(over='ignore', invalid='ignore'):
            lo = np.min([_mul_dir(a, b, -1.0) for a, b in ends], axis=0)
            hi = np.max([_mul_dir(a, b, 1.0) for a, b in ends], axis=0)
        # 0 times an infinite end: nothing is known about the product.
        return Interval(np.where(np.isnan(lo), -np.inf, lo), np.where(np.isnan(hi), np.inf, hi))

    def reciprocal(self) -> 'Interval':
        if np.any((self.lo <= 0.0) & (self.hi >= 0.0)):
            raise PoleError("The dynamics divide by an interval that holds 0")
        return Interval(_div_dir(1.0, self.hi, -1.0), _div_dir(1.0, self.lo, 1.0))

    def _apply(self, value, *_) -> 'Interval':
        """An interval needs the value only, not the derivatives."""
        return value(self)

    def both(self, other: 'Interval') -> 'Interval':
        """What lies in both, for two ranges of the same numbers."""
        return Interval(np.maximum(self.lo, other.lo), np.minimum(self.hi, other.hi))

    def sum(self, axis: int) -> 'Interval':
        """The sum along an axis, rounded outward at every addition."""
        total = self[(slice(None),) * axis + (0,)]
        for i in range(1, self.shape[axis]):
            total = total + self[(slice(None),) * axis + (i,)]
        return total

    def center_radius(self) -> Tuple[np.ndarray, np.ndarray]:
        """A float64 center and the largest distance from it, rounded up."""
        with np.errstate(over='ignore', invalid='ignore'):
            center = self.lo + (self.hi - self.lo) / 2.0
        return center, np.maximum(np.maximum(_add_dir(self.hi, -center, 1.0),
                                             _add_dir(center, -self.lo, 1.0)), 0.0)

    def size(self) -> np.ndarray:
        """The largest absolute value of each entry."""
        return np.maximum(np.abs(self.lo), np.abs(self.hi))


def matrix_times(W: np.ndarray, x: Interval) -> Interval:
    """W x for a matrix of float64 numbers and an interval array with one row
    per column of W."""
    center, radius = x.center_radius()
    shape = (W.shape[0],) + center.shape[1:]
    center, radius = center.reshape(len(center), -1), radius.reshape(len(radius), -1)
    n, abs_W = W.shape[1], np.abs(W)
    with np.errstate(over='ignore', invalid='ignore'):
        middle, spread = W @ center, abs_W @ radius
        spread = _add_dir(spread, rounded_sum_error(spread, n, n), 1.0)
        spread = _add_dir(spread, rounded_sum_error(abs_W @ np.abs(center), n, n), 1.0)
    spread = np.where(np.isfinite(middle) & np.isfinite(spread), spread, np.inf)
    middle = np.where(np.isfinite(middle), middle, 0.0)
    return Interval(_add_dir(middle, -spread, -1.0).reshape(shape), _add_dir(middle, spread, 1.0).reshape(shape))


def _widened(lo, hi) -> Interval:
    """Values of a numpy function, moved outward by its error."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    return Interval(_add_dir(lo, -(np.abs(lo) * _FUNCTION_ERROR + _TINY), -1.0),
                    _add_dir(hi, np.abs(hi) * _FUNCTION_ERROR + _TINY, 1.0))


def _increasing(function: Callable) -> Callable:
    """The range of an increasing function: its values at the two ends."""
    def value(x: Interval) -> Interval:
        with np.errstate(over='ignore', under='ignore'):
            return _widened(function(x.lo), function(x.hi))
    return value


def _clipped(value: Interval, low: float, high: float) -> Interval:
    """The interval cut to the range that the function is known to have."""
    return Interval(np.maximum(value.lo, low), np.minimum(value.hi, high))


def _exp(x: Interval) -> Interval:
    return _clipped(_increasing(np.exp)(x), 0.0, np.inf)


def _tanh(x: Interval) -> Interval:
    return _clipped(_increasing(np.tanh)(x), -1.0, 1.0)


_arctan = _increasing(np.arctan)


def _positive(x: Interval, what: str) -> None:
    if np.any(x.lo <= 0.0):
        raise PoleError(f"The dynamics take the {what} of an interval that is not above 0")


def _log(x: Interval) -> Interval:
    _positive(x, "logarithm")
    return _increasing(np.log)(x)


def _sqrt(x: Interval) -> Interval:
    _positive(x, "square root")
    return _increasing(np.sqrt)(x)


def _wave(function: Callable, top: float) -> Callable:
    """The range of a sine or cosine, whose maxima are at top + 2 pi k."""
    def holds(x: Interval, where: float) -> np.ndarray:
        # Whether a point where + 2 pi k may lie in x. The slack covers the rounding of the quotients.
        first, last = (x.lo - where) / (2 * math.pi), (x.hi - where) / (2 * math.pi)
        slack = 1e-12 * (1.0 + np.maximum(np.abs(first), np.abs(last)))
        return np.floor(last + slack) >= np.ceil(first - slack)

    def value(x: Interval) -> Interval:
        # Far from 0 the reduction by 2 pi loses its accuracy, so the range is [-1, 1]. The negation also
        # catches NaN.
        far = ~(x.size() < 1e6)
        near = Interval(np.where(far, 0.0, x.lo), np.where(far, 0.0, x.hi))
        ends = function(near.lo), function(near.hi)
        waves = _widened(np.minimum(*ends), np.maximum(*ends))
        return _clipped(Interval(np.where(far | holds(near, top + math.pi), -1.0, waves.lo),
                                 np.where(far | holds(near, top), 1.0, waves.hi)), -1.0, 1.0)
    return value


_sin = _wave(np.sin, _HALF_PI)
_cos = _wave(np.cos, 0.0)


def tanh_ranges(x: Interval) -> Tuple[Interval, Interval, Interval]:
    """Ranges of tanh and of its first two derivatives."""
    y = _tanh(x)
    first = _clipped(1.0 - _integer_power(y, 2), 0.0, 1.0)
    return y, first, -2.0 * y * first


def _logistic(x: np.ndarray) -> np.ndarray:
    # Two forms, each without cancellation on its side.
    e = np.exp(-np.abs(x))
    return np.where(x >= 0.0, 1.0, e) / (1.0 + e)


def sigmoid_ranges(x: Interval) -> Tuple[Interval, Interval, Interval]:
    """Ranges of the logistic function and of its first two derivatives."""
    y = _clipped(_increasing(_logistic)(x), 0.0, 1.0)
    centered = y - 0.5
    first = _clipped(0.25 - _integer_power(centered, 2), 0.0, 0.25)
    return y, first, -2.0 * centered * first


def _integer_power(x: Interval, n: int) -> Interval:
    """x^n. An even power is smallest at 0 if x holds it, and an odd one is increasing."""
    if n < 0:
        return _integer_power(x, -n).reciprocal()
    if n == 0:
        return Interval(np.ones(x.shape), np.ones(x.shape))

    def end(base, direction):
        # The size of base^n, rounded in one direction.
        result = np.abs(base)
        for _ in range(n - 1):
            result = _mul_dir(result, np.abs(base), direction)
        return np.maximum(result, 0.0)

    if n % 2 == 0:
        low = np.where((x.lo <= 0.0) & (x.hi >= 0.0), 0.0, np.minimum(np.abs(x.lo), np.abs(x.hi)))
        return Interval(end(low, -1.0), end(x.size(), 1.0))
    return Interval(np.where(x.lo < 0.0, -end(x.lo, 1.0), end(x.lo, -1.0)),
                    np.where(x.hi < 0.0, -end(x.hi, -1.0), end(x.hi, 1.0)))


def _power(n: int) -> Tuple[Callable, Callable, Callable]:
    """x^n and its first two derivatives."""
    zero = lambda x: Interval(np.zeros(x.shape), np.zeros(x.shape))     # noqa: E731
    return (lambda x: _integer_power(x, n),
            zero if n == 0 else lambda x: float(n) * _integer_power(x, n - 1),
            zero if n in (0, 1) else lambda x: float(n * (n - 1)) * _integer_power(x, n - 2))


def _outer(a: Interval, b: Interval) -> Interval:
    """The outer product of two gradients."""
    return a[:, None] * b[None, :]


class _Jet(_Arithmetic):
    """Ranges of a number, of its gradient and of its Hessian."""

    def __init__(self, value: Interval, gradient: Interval, hessian: Interval) -> None:
        self.value, self.gradient, self.hessian = value, gradient, hessian

    def _constant(self, value) -> '_Jet':
        n = self.gradient.shape[0]
        return _Jet(Interval(value, value), Interval(np.zeros(n), np.zeros(n)),
                    Interval(np.zeros((n, n)), np.zeros((n, n))))

    def __neg__(self) -> '_Jet':
        return _Jet(-self.value, -self.gradient, -self.hessian)

    def __add__(self, other):
        if isinstance(other, numbers.Real):
            return _Jet(self.value + other, self.gradient, self.hessian)
        if not isinstance(other, _Jet):
            return NotImplemented
        return _Jet(self.value + other.value, self.gradient + other.gradient, self.hessian + other.hessian)

    def __mul__(self, other):
        if isinstance(other, numbers.Real):
            return _Jet(self.value * other, self.gradient * other, self.hessian * other)
        if not isinstance(other, _Jet):
            return NotImplemented
        # Product rule for the Hessian: (fg)'' = f'' g + f g'' + f' g'^T + g' f'^T.
        cross = _outer(self.gradient, other.gradient)
        turned = Interval(cross.lo.T, cross.hi.T)
        return _Jet(self.value * other.value,
                    other.gradient * self.value + self.gradient * other.value,
                    other.hessian * self.value + self.hessian * other.value + cross + turned)

    def reciprocal(self) -> '_Jet':
        return self._apply(*_power(-1))

    def _apply(self, value, first, second) -> '_Jet':
        # The value comes first: it names the function whose pole the box holds.
        # Chain rule: (s(f))'' = s''(f) f' f'^T + s'(f) f''.
        at, slope = value(self.value), first(self.value)
        return _Jet(at, self.gradient * slope,
                    _outer(self.gradient, self.gradient) * second(self.value) + self.hessian * slope)


class _Numbers(_Arithmetic):
    """One float64 number per run of a simulation, so that the dynamics see
    a vector of as many entries as the plant has states, as they do for the
    sets, however many runs there are."""

    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def _constant(self, value) -> '_Numbers':
        return _Numbers(np.full(len(self.values), float(value)))

    def __neg__(self):
        return _Numbers(-self.values)

    def __add__(self, other):
        if isinstance(other, _Numbers):
            other = other.values
        elif not isinstance(other, numbers.Real):
            return NotImplemented
        return _Numbers(self.values + other)

    def __mul__(self, other):
        if isinstance(other, _Numbers):
            other = other.values
        elif not isinstance(other, numbers.Real):
            return NotImplemented
        return _Numbers(self.values * other)

    def reciprocal(self):
        return _Numbers(1.0 / self.values)

    def __pow__(self, exponent):
        return _Numbers(self.values ** _integer(exponent))


def _of_numpy(name: str) -> Callable:
    return lambda self: _Numbers(getattr(np, name)(self.values))


for _name in ("sin", "cos", "tan", "exp", "log", "sqrt", "tanh", "arctan"):
    setattr(_Numbers, _name, _of_numpy(_name))


def _called(dynamics: Callable, arguments: Sequence) -> np.ndarray:
    """The outputs of the dynamics for vectors of the given entries, with an error that names the supported
    operations.
    """
    entries = [np.array(list(part), dtype=object) for part in arguments]
    try:
        return np.array(list(dynamics(*entries)), dtype=object).reshape(-1)
    except (TypeError, AttributeError) as error:
        raise TypeError(f"The dynamics use an operation without a rule for sets ({error}). n2v supports "
                        f"{SUPPORTED}. Write the function with numpy, not with math, and without a "
                        f"comparison of the state or the control") from error


def _split(entries, sizes):
    """The entries of all arguments, cut into one list per argument."""
    if sizes is None:
        return [entries]
    ends = np.cumsum((0, *sizes))
    return [entries[a:b] for a, b in zip(ends[:-1], ends[1:])]


def simulate(dynamics: Callable, *arguments: np.ndarray) -> np.ndarray:
    """The dynamics in float64 for one row of each argument per run."""
    runs = len(arguments[0])
    out = _called(dynamics, [[_Numbers(column) for column in part.T] for part in arguments])
    with np.errstate(all='ignore'):
        return np.stack([y.values if isinstance(y, _Numbers) else np.full(runs, float(y)) for y in out], axis=1)


def evaluate(dynamics: Callable, box: Interval, sizes=None) -> Interval:
    """A range of each output of the dynamics over a box.

    Args:
        dynamics: The function. It takes one vector, or one per entry of
            `sizes`.
        box: The box of all arguments, one after the other.
        sizes: The length of each argument, or None for one argument.
    """
    entries = [box[i] for i in range(box.shape[0])]
    out = [y if isinstance(y, Interval) else Interval(float(y), float(y))
           for y in _called(dynamics, _split(entries, sizes))]
    return Interval([y.lo for y in out], [y.hi for y in out])


def derivatives(dynamics: Callable, lb: np.ndarray, ub: np.ndarray,
                sizes=None) -> Tuple[Interval, Interval, Interval]:
    """Ranges of the outputs, of the Jacobian and of the Hessians over the
    box [lb, ub], of the shapes (outputs,), (outputs, n) and (outputs, n, n)."""
    n = len(lb)
    unit, none = np.eye(n), np.zeros((n, n))
    entries = [_Jet(Interval(lb[i], ub[i]), Interval(unit[i], unit[i]), Interval(none, none)) for i in range(n)]
    out = [y if isinstance(y, _Jet) else entries[0]._constant(float(y))
           for y in _called(dynamics, _split(entries, sizes))]

    def stacked(name):
        return Interval(np.stack([getattr(y, name).lo for y in out]), np.stack([getattr(y, name).hi for y in out]))
    return stacked('value'), stacked('gradient'), stacked('hessian')
