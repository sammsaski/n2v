"""Interval arithmetic used to bound plant dynamics written in plain NumPy."""

import numpy as np
import pytest

from n2v.cbf import Interval

UNARY = {
    "neg": (lambda x: -x, (-3, 3)),
    "sin": (np.sin, (-9, 9)),
    "cos": (np.cos, (-9, 9)),
    "tan": (np.tan, (-1.5, 1.5)),
    "exp": (np.exp, (-3, 3)),
    "log": (np.log, (0.1, 5)),
    "sqrt": (np.sqrt, (0, 5)),
    "tanh": (np.tanh, (-3, 3)),
    "abs": (np.abs, (-3, 3)),
    "square": (np.square, (-3, 3)),
    "cube": (lambda x: x ** 3, (-3, 3)),
    "fourth": (lambda x: x ** 4, (-3, 3)),
    "reciprocal": (lambda x: 1.0 / x, (0.2, 4)),
    "shift": (lambda x: 2.0 - 3.0 * x + 1, (-3, 3)),
}
BINARY = {
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "mul": lambda x, y: x * y,
    "div": lambda x, y: x / (y ** 2 + 0.5),
    "min": np.minimum,
    "max": np.maximum,
}


@pytest.mark.parametrize("name", UNARY)
def test_unary_contains_samples_and_is_tight(name):
    f, (a, b) = UNARY[name]
    rng = np.random.default_rng(0)
    lo, hi = np.sort(rng.uniform(a, b, size=(2, 200)), axis=0)
    out = f(Interval(lo, hi))
    # clipped: lo + (hi - lo) * 1 can round to just above hi
    y = f(np.clip(lo + (hi - lo) * np.linspace(0, 1, 2001)[:, None], lo, hi))
    assert np.all(out.lo <= y.min(0)) and np.all(out.hi >= y.max(0))
    # a function of one occurrence of x has no dependency problem
    scale = 1 + np.abs(y).max(0)
    assert np.all(y.min(0) - out.lo <= 1e-3 * scale)
    assert np.all(out.hi - y.max(0) <= 1e-3 * scale)


@pytest.mark.parametrize("name", BINARY)
def test_binary_contains_samples(name):
    f, rng = BINARY[name], np.random.default_rng(1)
    a, b = np.sort(rng.uniform(-3, 3, size=(2, 200)), axis=0)
    c, d = np.sort(rng.uniform(-3, 3, size=(2, 200)), axis=0)
    out = f(Interval(a, b), Interval(c, d))
    for _ in range(300):
        y = f(rng.uniform(a, b), rng.uniform(c, d))
        assert np.all(out.lo <= y) and np.all(y <= out.hi)


def test_numpy_array_on_the_left():
    out = np.array([1.0, -2.0]) * Interval(np.array([1.0, 1.0]), np.array([2.0, 3.0]))
    assert isinstance(out, Interval)
    np.testing.assert_allclose(out.lo, [1, -6])
    np.testing.assert_allclose(out.hi, [2, -2])


def test_division_by_an_interval_containing_zero_is_unbounded():
    out = 1.0 / Interval(np.array([-1.0]), np.array([1.0]))
    assert out.lo[0] == -np.inf and out.hi[0] == np.inf


@pytest.mark.parametrize("f", [np.arctan2, np.floor])
def test_unsupported_functions_raise(f):
    x = Interval(np.zeros(1), np.ones(1))
    with pytest.raises(TypeError):
        f(x, x) if f is np.arctan2 else f(x)


@pytest.mark.parametrize("f", [np.log, np.sqrt])
def test_outside_the_domain_raises(f):
    with pytest.raises(ValueError):
        f(Interval(np.array([-1.0]), np.array([1.0])))


def test_comparison_raises():
    """A data-dependent branch cannot be evaluated on a set; fail loudly."""
    with pytest.raises(TypeError):
        bool(Interval(np.zeros(1), np.ones(1)) > 0.5)


@pytest.mark.parametrize("sign", [-1, 1])
def test_underflow_then_rescale(sign):
    x = Interval(sign, sign)
    small, large = 2.**-600, 2.**600
    y = x * small * small * large * large
    assert y.lo <= sign <= y.hi


def test_underflow_in_matrix_product_power_and_exponential():
    small = 2.**-600
    x = Interval([small], [small])
    assert (np.array([[small]]) @ x).hi.item() > 0
    square = x ** 2
    assert square.lo.item() == 0 < square.hi.item()
    assert np.exp(Interval(-1000, -1000)).hi > 0
