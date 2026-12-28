"""Shows that a function of a batch of states computes every value from one state alone.

Dynamics, controllers, class-K functions and regions are evaluated on many boxes at once. A sum
over the whole array instead of ``axis=0``, or an index into the batch, adds up different states,
and every bound that follows is wrong. Comparing values at random states finds this mistake only
if it shows at those states.

The check here does not depend on values. The function runs once on a :class:`StateTracer`, which
holds for every entry the number of the state that it was computed from. An operation that
combines two states raises :class:`MixedStates`. An interval has no truth value, so a function
cannot branch on its argument, and this one run covers all boxes.
"""

import numpy as np

from n2v.cbf.interval import _FUNCTIONS, _RULES, Interval

#: States in the traced batch. A prime that no array of the user has as its length by accident.
_STATES = 1009
#: Origin of an entry that depends on no state.
_CONSTANT = -1


class MixedStates(ValueError):
    """An operation combines different states of a batch."""


class _Unsupported(TypeError):
    """An operation without an interval rule, which the evaluation on boxes refuses as well."""


def _merge(*origins) -> np.ndarray:
    """The origin of an elementwise result: the state of its operands, if they agree."""
    origins = np.broadcast_arrays(*origins)
    merged = np.maximum.reduce(origins)
    if any(np.any((o != _CONSTANT) & (o != merged)) for o in origins):
        raise MixedStates
    return merged


def _reduce(origin: np.ndarray, axis) -> np.ndarray:
    """The origin of a sum along ``axis``, or of everything for ``None``."""
    merged = origin.max(axis=axis, keepdims=True)
    if np.any((origin != _CONSTANT) & (origin != merged)):
        raise MixedStates
    return merged.reshape(()) if axis is None else merged.squeeze(axis)


def _origin(x) -> np.ndarray:
    """The origin of the entries of a tracer or of a constant."""
    if isinstance(x, StateTracer):
        return x.origin
    if isinstance(x, Interval):
        return np.minimum(_origin(x.lo), _origin(x.hi))
    x = np.asarray(x)
    for axis, length in enumerate(x.shape):
        # An array built from the batch size, with another value at every position of the batch.
        if length == _STATES and np.any(x != x.take([0], axis)):
            raise MixedStates
    return np.full(x.shape, _CONSTANT)


class StateTracer(Interval):
    """Stands in for an :class:`Interval` and records which state each entry comes from.

    Args:
        origin: For every entry the number of its state, or -1 for a constant.
    """

    def __init__(self, origin) -> None:
        self.origin = np.asarray(origin)

    @property
    def lo(self):
        raise MixedStates                       # what is done with the plain arrays cannot be traced

    hi = lo

    @property
    def shape(self):
        return self.origin.shape

    @property
    def ndim(self):
        return self.origin.ndim

    def __len__(self):
        return len(self.origin)

    def __getitem__(self, key):
        return StateTracer(self.origin[key])

    def reshape(self, *shape):
        return StateTracer(self.origin.reshape(*shape))

    def __repr__(self):
        return f"StateTracer(shape={self.shape})"

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs or ufunc not in _RULES:
            raise _Unsupported(ufunc.__name__)
        if ufunc is not np.matmul:
            return StateTracer(_merge(*map(_origin, inputs)))
        A, x = inputs
        if isinstance(A, Interval):
            raise _Unsupported("matmul")
        _origin(A)
        # A product with a constant matrix adds up the second to last axis of x.
        column = _reduce(x.origin, -2 if x.ndim > 1 else 0)
        shape = np.matmul(np.zeros(np.shape(A)), np.zeros(x.shape)).shape
        if np.ndim(A) > 1 and x.ndim > 1:
            column = np.expand_dims(column, -2)
        return StateTracer(np.broadcast_to(column, shape))

    def __array_function__(self, func, types, args, kwargs):
        if func not in _FUNCTIONS:
            raise _Unsupported(func.__name__)
        return _TRACED[func](*args, **kwargs)


def _join(f):
    """``np.stack`` or ``np.concatenate``. As for intervals, ``stack`` broadcasts its parts."""
    def rule(xs, axis=0):
        origins = [_origin(x) for x in xs]
        if f is np.stack:
            origins = np.broadcast_arrays(*origins)
        return StateTracer(f(origins, axis=axis))
    return rule


_TRACED = {
    np.stack: _join(np.stack),
    np.concatenate: _join(np.concatenate),
    np.sum: lambda x, axis=None: StateTracer(_reduce(x.origin, axis)),
    np.zeros_like: lambda x: np.zeros(x.shape),
    np.ones_like: lambda x: np.ones(x.shape),
    np.clip: lambda x, a, b: StateTracer(_merge(*map(_origin, (x, a, b)))),
}


def _entries(value):
    """The arrays in nested lists."""
    if isinstance(value, (list, tuple)):
        return [e for v in value for e in _entries(v)]
    return [value]


def check_states_stay_apart(function, dim=None) -> None:
    """Raise :class:`MixedStates` if a value of ``function`` depends on more than its own state.

    Args:
        function: Takes a batch ``(dim, B)`` and returns an array with the batch as its last
            axis, or nested lists of such arrays and constants.
        dim: Number of coordinates of a state, or ``None`` for a function of a batch ``(B,)``.
    """
    states = np.arange(_STATES)
    x = StateTracer(states if dim is None else np.broadcast_to(states, (dim, _STATES)))
    try:
        for entry in _entries(function(x)):
            origin = _origin(entry)
            # Position i of the batch must hold a value of state i.
            own = states if origin.ndim and origin.shape[-1] == _STATES else _CONSTANT
            if np.any((origin != _CONSTANT) & (origin != own)):
                raise MixedStates
    except _Unsupported:
        # The evaluation on boxes stops at the same operation, with a message that names it.
        pass
