"""The pieces below the sets of a neural ODE, each against exact or 40-digit numbers.

In a full run the error terms cover for each other, so a missing one shows only here."""

from fractions import Fraction

import mpmath
import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nn import NeuralODE
from n2v.reachability.ode.dynamics import NetworkDynamics, affine_parts
from n2v.reachability.ode.flow import NonlinearFlow
from n2v.reachability.ode.intervals import Interval, matrix_times
from n2v.reachability.ode.matrix_exponential import exponential


def network(seed, n=3, widths=(5, 4), scale=1.0):
    torch.manual_seed(seed)
    layers, size = [], n
    for width, activation in zip(widths, (nn.Tanh, nn.Sigmoid)):
        layers += [nn.Linear(size, width), activation()]
        size = width
    layers.append(nn.Linear(size, n))
    with torch.no_grad():
        for layer in layers[::2]:
            layer.weight *= scale
    return [layer.double() for layer in layers]


def exact(layers, z):
    z = [mpmath.mpf(float(v)) for v in z]
    for layer in layers:
        if isinstance(layer, nn.Linear):
            z = [mpmath.fdot([mpmath.mpf(float(w)) for w in row], z) + mpmath.mpf(float(b))
                 for row, b in zip(layer.weight.detach(), layer.bias.detach())]
        else:
            z = [mpmath.tanh(v) if isinstance(layer, nn.Tanh) else 1 / (1 + mpmath.exp(-v)) for v in z]
    return z


@pytest.mark.parametrize("half", [0.0, 1e-3, 0.3, 2.0])
@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_the_line_and_its_error_hold_the_network(half, scale):
    """|f(z) - J z - c| <= error, also in two layers of activations. A box of one point checks the rounding."""
    rng = np.random.default_rng(0)
    for seed in range(4):
        layers = network(seed, scale=scale)
        center = rng.normal(size=3)
        box = Interval(center - half, center + half)
        J, c, error = NetworkDynamics(layers).linearized(box, lambda W: matrix_times(W, box))
        with mpmath.workdps(40):
            for _ in range(60 if half else 1):
                z = np.where(rng.random(3) < 0.5, rng.choice([box.lo, box.hi], axis=0), rng.uniform(box.lo, box.hi))
                for value, row, offset, e in zip(exact(layers, z), J, c, error):
                    line = mpmath.fdot([mpmath.mpf(float(v)) for v in row], [mpmath.mpf(float(v)) for v in z])
                    assert abs(value - line - mpmath.mpf(float(offset))) <= mpmath.mpf(float(e))
        if half == 0:
            assert np.all(error < 1e-13)


def test_the_second_activation_sees_the_error_of_the_first():
    """One neuron per layer, so that a point reaches the worst case of every line at once."""
    layers = network(0, n=1, widths=(1, 1))
    with torch.no_grad():
        for layer, weight, bias in zip(layers[::2], (1.0, 3.0, 1.0), (0.0, -3.0, 1e6)):
            layer.weight.fill_(weight), layer.bias.fill_(bias)
    for half in (2.0, 0.0):         # the last bias makes the rounding of a single point visible
        box = Interval(np.array([0.7 - half]), np.array([0.7 + half]))
        J, c, error = NetworkDynamics(layers).linearized(box, lambda W: matrix_times(W, box))
        with mpmath.workdps(40):
            for z in np.linspace(box.lo[0], box.hi[0], 101):
                value, = exact(layers, [z])
                line = mpmath.mpf(float(J[0, 0])) * mpmath.mpf(float(z)) + mpmath.mpf(float(c[0]))
                assert abs(value - line) <= mpmath.mpf(float(error[0]))


def test_the_error_of_the_line_shrinks_with_the_square_of_the_set():
    dynamics, center = NetworkDynamics(network(0)), np.array([0.3, -0.2, 0.5])
    errors = []
    for half in (0.02, 0.01):
        box = Interval(center - half, center + half)
        errors.append(dynamics.linearized(box, lambda W: matrix_times(W, box))[2])
    assert np.all(errors[1] < 0.3 * errors[0])


def test_the_product_of_the_weights_has_an_error_bound():
    layers = [layer for layer in network(1) if isinstance(layer, nn.Linear)]
    mid, rad = affine_parts(layers)
    product, offset = [[Fraction(int(i == j)) for j in range(3)] for i in range(3)], [Fraction(0)] * 3
    for layer in layers:
        W = [[Fraction(float(v)) for v in row] for row in layer.weight.detach()]
        product = [[sum(a * p[j] for a, p in zip(row, product)) for j in range(3)] for row in W]
        offset = [sum(a * o for a, o in zip(row, offset)) + Fraction(float(b))
                  for row, b in zip(W, layer.bias.detach())]
    for i in range(3):
        for j, value in enumerate(product[i] + [offset[i]]):
            assert abs(value - Fraction(mid[i, j])) <= Fraction(rad[i, j]) < Fraction(1, 10 ** 13)


def test_the_exponential_of_an_uncertain_matrix_holds_both_ends():
    M, spread = np.array([[0.3, -1.0], [2.0, 0.1]]), np.array([[1e-3, 2e-3], [0.0, 1e-3]])
    mid, rad = exponential(M, 1.5, spread=spread)
    for sign in np.array(np.meshgrid(*[[-1, 1]] * 4)).reshape(4, -1).T:
        with mpmath.workdps(30):
            E = mpmath.expm(mpmath.matrix((M + spread * sign.reshape(2, 2)).tolist()) * 1.5)
        E = np.array(E.tolist(), dtype=float)
        assert np.all(np.abs(E - mid) <= rad)


def test_weights_whose_product_cancels_are_followed_exactly():
    """The two terms of the product are near 1e14 and cancel, so its float64 value has few digits."""
    first, last = nn.Linear(1, 2, bias=False, dtype=torch.float64), nn.Linear(2, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        first.weight.copy_(torch.tensor([[1e7 / 3], [1e7 / 3 + 2.0 ** -31]], dtype=torch.float64))
        last.weight.copy_(torch.tensor([[1e7 / 7, -1e7 / 7 + 2.0 ** -32]], dtype=torch.float64))
    layer = NeuralODE(nn.Sequential(first, last))
    a = sum(Fraction(float(p)) * Fraction(float(q)) for p, q in zip(last.weight.detach()[0], first.weight.detach()[:, 0]))
    computed = float((last.weight @ first.weight).detach()[0, 0])
    assert abs(float(a) - computed) > 1e-6
    out, = n2v.reach(nn.Sequential(layer).eval(), n2v.Star.from_bounds([1.0], [1.0]), "exact")
    lb, ub = out.bounds()
    with mpmath.workdps(40):
        assert mpmath.mpf(float(lb[0])) <= mpmath.exp(mpmath.mpf(a.numerator) / a.denominator) <= mpmath.mpf(float(ub[0]))


def test_the_ranges_of_a_part_hold_the_errors_so_far():
    """W x for x = a point of the star + errors e + a move: the range has all three."""
    main = n2v.Star.from_bounds([0.0, 1.0], [1.0, 1.5])
    errors, W = np.array([[0.5, 0.1], [-0.4, 0.2]]), np.array([[1.0, 1.0], [2.0, -1.0]])
    big = Interval(np.full(2, -100.0), np.full(2, 100.0))
    span = NonlinearFlow._span(main, errors, big, Interval(np.array([-1.0, 0.0]), np.array([2.0, 3.0])), 0.1)
    found = span(W)
    corners = np.array(np.meshgrid([0, 1], [1, 1.5], [-1, 1], [-1, 1], [-0.1, 0.2], [0, 0.3])).reshape(6, -1)
    values = W @ (corners[:2] + errors @ corners[2:4] + corners[4:])
    np.testing.assert_allclose(found.lo, values.min(1), atol=1e-12)
    np.testing.assert_allclose(found.hi, values.max(1), atol=1e-12)
    assert np.all(found.lo <= values.min(1)) and np.all(found.hi >= values.max(1))


def test_both_is_the_intersection():
    found = Interval(np.array([0.0, 1.0]), np.array([2.0, 3.0])).both(Interval(np.array([1.0, 0.0]), np.array([4.0, 2.0])))
    assert found.lo.tolist() == [1.0, 1.0] and found.hi.tolist() == [2.0, 2.0]


def test_the_bend_between_two_parts_is_covered():
    """A quarter of a circle in four parts: each arc leaves its chord by 0.02, and the dynamics are almost linear, so
    that no other error covers for a missing bound of the curvature."""
    small = 1e-4
    first, last = nn.Linear(2, 2, bias=False, dtype=torch.float64), nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        first.weight.copy_(small * torch.eye(2))
        last.weight.copy_(torch.tensor([[0.0, -1.0], [1.0, 0.0]]) / small)
    block = NeuralODE(nn.Sequential(first, nn.Tanh(), last), time=np.pi / 2, substeps=4)
    times, lb, ub = n2v.nncs.reach_flow(block, n2v.Box([1.0, 0.0], [1.0, 0.0])).segment_bounds()
    W = np.array([[np.cos(a), np.sin(a)] for a in times.mean(axis=1)])
    for (start, end), row, segment in zip(times, W, n2v.nncs.reach_flow(block, n2v.Box([1.0, 0.0], [1.0, 0.0])).segments):
        assert segment.to_star().affine_map(row[None]).bounds()[1][0] >= 1.0 - 1e-6
