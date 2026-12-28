"""Interval arithmetic with derivatives, checked against mpmath.

The sets of a nonlinear plant rest on these ranges. A range that misses one
value of the function, of its gradient or of its Hessian loses trajectories.
"""

import mpmath
import numpy as np
import pytest

from n2v.reachability.ode.intervals import Interval, derivatives, evaluate

# Each function in the form a user writes it, with numpy, and in mpmath.
FUNCTIONS = {
    "product": (lambda x: x[0] * x[1] - 3 * x[1], lambda a, b: a * b - 3 * b, (-2, 2)),
    "square": (lambda x: x[0] ** 2 * x[1], lambda a, b: a ** 2 * b, (-2, 2)),
    "cube": (lambda x: x[0] ** 3 + x[1] ** 4, lambda a, b: a ** 3 + b ** 4, (-2, 2)),
    "quotient": (lambda x: x[0] / x[1], lambda a, b: a / b, (0.5, 3)),
    "negative power": (lambda x: x[0] ** -2 + 1 / x[1], lambda a, b: a ** -2 + 1 / b, (0.5, 3)),
    "sine": (lambda x: np.sin(x[0]) * np.cos(x[1]), lambda a, b: mpmath.sin(a) * mpmath.cos(b), (-7, 7)),
    "tangent": (lambda x: np.tan(x[0] * x[1]), lambda a, b: mpmath.tan(a * b), (-1, 1)),
    "exponential": (lambda x: np.exp(x[0] - x[1]), lambda a, b: mpmath.exp(a - b), (-3, 3)),
    "logarithm": (lambda x: np.log(x[0]) * np.sqrt(x[1]), lambda a, b: mpmath.log(a) * mpmath.sqrt(b), (0.2, 4)),
    "hyperbolic": (lambda x: np.tanh(x[0] + 2 * x[1]), lambda a, b: mpmath.tanh(a + 2 * b), (-2, 2)),
    "arctangent": (lambda x: np.arctan(x[0] * x[1]), lambda a, b: mpmath.atan(a * b), (-3, 3)),
    "matrix": (lambda x: (np.array([[1.0, 2.0], [3.0, 4.0]]) @ np.tanh(np.array([[1.0, -1.0], [0.5, 2.0]]) @ x))[1],
               lambda a, b: 3 * mpmath.tanh(a - b) + 4 * mpmath.tanh(a / 2 + 2 * b), (-2, 2)),
}


def boxes(low, high, count, seed):
    rng = np.random.default_rng(seed)
    for i in range(count):
        center = rng.uniform(low, high, size=2)
        half = rng.uniform(0, [0.0, 0.01, 0.5, 2.0][i % 4], size=2)
        yield np.maximum(center - half, low), np.minimum(center + half, high)


def holds(interval, value):
    return mpmath.mpf(float(interval.lo)) <= value <= mpmath.mpf(float(interval.hi))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_the_ranges_hold_the_value_the_gradient_and_the_hessian(name):
    f, exact, (low, high) = FUNCTIONS[name]
    rng = np.random.default_rng(1)
    with mpmath.workdps(40):
        for lb, ub in boxes(low, high, 24, seed=2):
            value, gradient, hessian = derivatives(lambda x: [f(x)], lb, ub)
            only, = evaluate(lambda x: [f(x)], Interval(lb, ub))
            for x in (lb, ub, *rng.uniform(lb, ub, size=(3, 2))):
                a, b = mpmath.mpf(float(x[0])), mpmath.mpf(float(x[1]))
                y = exact(a, b)
                assert holds(value[0], y) and holds(only, y), (name, x)
                for i, order in enumerate([(1, 0), (0, 1)]):
                    slope = mpmath.diff(exact, (a, b), order)
                    margin = mpmath.mpf(10) ** -15 * (1 + abs(slope))        # of mpmath's quotient
                    assert gradient[0, i].lo - margin <= slope <= gradient[0, i].hi + margin, (name, x, i)
                for i, j, order in ((0, 0, (2, 0)), (0, 1, (1, 1)), (1, 0, (1, 1)), (1, 1, (0, 2))):
                    bend = mpmath.diff(exact, (a, b), order)
                    margin = mpmath.mpf(10) ** -10 * (1 + abs(bend))
                    assert hessian[0, i, j].lo - margin <= bend <= hessian[0, i, j].hi + margin, (name, x, i, j)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_the_ranges_at_a_point_are_narrow(name):
    f, _, (low, high) = FUNCTIONS[name]
    point = np.array([0.7 * low + 0.3 * high, 0.4 * low + 0.6 * high])
    value, gradient, hessian = derivatives(lambda x: [f(x)], point, point)
    for part in (value, gradient, hessian):
        size = 1.0 + np.maximum(np.abs(part.lo), np.abs(part.hi))
        assert np.all(part.hi - part.lo <= 1e-12 * size)


def test_the_top_of_a_sine_is_not_missed():
    """Between 1 and 2 the sine rises to 1 and falls again; its ends are below 0.91."""
    value, = evaluate(lambda x: [np.sin(x[0])], Interval([1.0], [2.0]))
    assert value.hi >= 1.0 and value.lo > 0.84
    value, = evaluate(lambda x: [np.cos(x[0])], Interval([3.0], [3.5]))
    assert value.lo <= -1.0 and value.hi < -0.9


def test_a_constant_output_is_taken():
    value, gradient, hessian = derivatives(lambda x: [x[0], 0.5], np.zeros(2), np.ones(2))
    assert value[1].lo == value[1].hi == 0.5
    assert not np.any(gradient[1].hi) and not np.any(hessian[1].hi)


@pytest.mark.parametrize("f, message", [
    (lambda x: [1 / x[0]], "divide by an interval that holds 0"),
    (lambda x: [np.log(x[0])], "logarithm"),
    (lambda x: [np.sqrt(x[0])], "square root"),
    (lambda x: [np.tan(2 * x[0])], "holds 0"),
])
def test_a_pole_in_the_box_is_refused(f, message):
    with pytest.raises(ValueError, match=message):
        derivatives(f, np.array([-1.0]), np.array([1.0]))


@pytest.mark.parametrize("f", [
    lambda x: [abs(x[0])], lambda x: [np.maximum(x[0], 0)], lambda x: [x[0] if x[0] > 0 else 0],
    lambda x: [__import__("math").sin(x[0])], lambda x: [np.where(x[0] > 0, 1, 0)], lambda x: [x[0] ** x[0]],
    lambda x: [x[0] == 1.0]])
def test_an_operation_without_a_rule_is_refused(f):
    """A comparison that quietly answers for one point of the box would drop
    the other branch."""
    with pytest.raises(TypeError, match="supports"):
        derivatives(f, np.array([-1.0]), np.array([1.0]))
