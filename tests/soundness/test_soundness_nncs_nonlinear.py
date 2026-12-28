"""Closed loops with a nonlinear plant hold their trajectories.

The oracle is a Taylor-series solution by mpmath with 25 digits, or a map
evaluated in exact fractions. A linearization error that is bounded over the
start of a substep and not over the whole of it, or a remainder without the
mixed derivatives, loses trajectories here.
"""

from fractions import Fraction

import mpmath
import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nncs import DNonlinearODE, NNCS, NonlinearODE

# name: (dynamics for numpy, dynamics for mpmath, center, half width)
PLANTS = {
    "pendulum": (lambda x, u: [x[1], 2.0 * np.sin(x[0]) + 2.0 * u[0]],
                 lambda x, u: [x[1], 2 * mpmath.sin(x[0]) + 2 * u[0]], [0.5, 0.0], [0.2, 0.1]),
    "product": (lambda x, u: [x[1], u[0] * x[1] ** 2 - x[0]],
                lambda x, u: [x[1], u[0] * x[1] ** 2 - x[0]], [0.7, 0.5], [0.1, 0.2]),
    "cubic": (lambda x, u: [x[1] - x[0] ** 3, u[0]],
              lambda x, u: [x[1] - x[0] ** 3, u[0]], [0.7, 0.7], [0.3, 0.3]),
    "quotient": (lambda x, u: [x[1] / (1 + x[0] ** 2), np.exp(-x[1]) * u[0] - np.tanh(x[0])],
                 lambda x, u: [x[1] / (1 + x[0] ** 2), mpmath.exp(-x[1]) * u[0] - mpmath.tanh(x[0])],
                 [0.0, 0.0], [0.2, 0.2]),
}


def network(seed, width=6):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, 1)).double().eval()


def control(net, x):
    with torch.no_grad():
        return net(torch.tensor([[float(v) for v in x]], dtype=torch.float64))[0].numpy()


def inside(x, lb, ub, slack=1e-13):
    return np.all(np.array([float(v) for v in x]) >= lb - slack) and np.all(
        np.array([float(v) for v in x]) <= ub + slack)


@pytest.mark.parametrize("name", PLANTS)
@pytest.mark.parametrize("substeps", [1, 4])
def test_trajectories_stay_in_the_sets_at_every_time(name, substeps):
    f, exact, center, half = PLANTS[name]
    center, half = np.array(center), np.array(half)
    period = 0.2
    net = network(seed=3)
    system = NNCS(net, NonlinearODE(f, 2, 1, control_period=period, substeps=substeps))
    reach = system.reach(n2v.Box(center - half, center + half), steps=3)
    sample_lb, sample_ub = reach.bounds()
    times, lb, ub = reach.segment_bounds()
    skew = np.array([[1.0, -2.0]])
    skew_lb, skew_ub = reach.bounds(skew)
    rng = np.random.default_rng(0)
    corners = center + half * np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    with mpmath.workdps(20):
        for x in (*corners, *rng.uniform(center - half, center + half, size=(4, 2))):
            for k in range(3):
                u = [mpmath.mpf(float(v)) for v in control(net, x)]
                path = mpmath.odefun(lambda t, y: exact(y, u), 0, [mpmath.mpf(v) for v in x], tol=1e-16)
                for i in range(substeps):
                    row = k * substeps + i
                    for share in (0.0, 0.3, 0.5, 0.8, 1.0):
                        y = path(mpmath.mpf(period) * (i + share) / substeps)
                        assert inside(y, lb[row], ub[row]), (name, k, i, share, y, lb[row], ub[row])
                x = path(mpmath.mpf(period))
                assert inside(x, sample_lb[k + 1], sample_ub[k + 1])
                assert skew_lb[k + 1, 0] - 1e-13 <= x[0] - 2 * x[1] <= skew_ub[k + 1, 0] + 1e-13


def test_the_error_shrinks_with_the_substeps():
    """A linearization error of first order would not fall 10 times from 2 to 20 substeps."""
    f, _, center, _ = PLANTS["cubic"]
    net = network(seed=3)
    widths = []
    for substeps in (2, 20):
        plant = NonlinearODE(f, 2, 1, control_period=0.4, substeps=substeps)
        lb, ub = NNCS(net, plant).reach(n2v.Box(center, center), steps=1).bounds()
        widths.append(np.max(ub[1] - lb[1]))
    assert widths[1] < widths[0] / 10


def test_a_discrete_map_holds_its_exact_points():
    """The map x y, x + y^2 / 4 + u in fractions, over 6 steps."""
    net = nn.Linear(2, 1).double().eval()
    with torch.no_grad():
        net.weight.copy_(torch.tensor([[-0.5, 0.25]]))
        net.bias.copy_(torch.tensor([0.125]))
    plant = DNonlinearODE(lambda x, u: [x[0] * x[1], x[0] / 2 - x[1] ** 2 / 4 + u[0]], 2, 1)
    lb, ub = np.array([0.5, 0.25]), np.array([0.75, 0.5])
    reach = NNCS(net, plant).reach(n2v.Box(lb, ub), steps=6)
    low, high = reach.bounds()
    for a in (lb[0], 0.625, ub[0]):
        for b in (lb[1], 0.375, ub[1]):
            x = [Fraction(a), Fraction(b)]
            for k in range(6):
                u = -x[0] / 2 + x[1] / 4 + Fraction(1, 8)
                x = [x[0] * x[1], x[0] / 2 - x[1] ** 2 / 4 + u]
                assert all(Fraction(low[k + 1, i]) <= x[i] <= Fraction(high[k + 1, i]) for i in range(2))
    assert not reach.exact


def test_a_mixed_derivative_is_not_forgotten():
    """x y over [-1, 1]^2 has no second derivative but the mixed one, and takes the values -1 and 1."""
    net = nn.Linear(2, 1).double().eval()
    plant = DNonlinearODE(lambda x, u: [x[0] * x[1], x[1]], 2, 1)
    lb, ub = NNCS(net, plant).reach(n2v.Box([-1.0, -1.0], [1.0, 1.0]), steps=1).bounds()
    assert lb[1, 0] <= -1.0 and ub[1, 0] >= 1.0


def test_an_error_grows_with_an_unstable_plant():
    """x' = 3 x + w with |w| <= 1 from 0 reaches (e^3 - 1) / 3 = 6.36 at time 1. Without the
    growth of the error the radius would be 1."""
    plant = NonlinearODE(lambda x, u: [3 * x[0]], 1, 1, control_period=1.0, substeps=1)
    start = n2v.Star.from_bounds([0.0, 0.0], [0.0, 0.0])
    _, errors = plant._flow._advanced(start, np.zeros((1, 0)), np.array([[3.0, 0.0]]), np.zeros(1), np.ones(1))
    assert (np.exp(3) - 1) / 3 <= errors[0, 0] <= 6.4


def test_a_bend_between_two_samples_is_covered():
    """x'' = u is linear, so nothing but the curvature term covers the parabola below its chord."""
    net = nn.Linear(2, 1).double().eval()
    with torch.no_grad():
        net.weight.zero_()
        net.bias.fill_(8.0)
    plant = NonlinearODE(lambda x, u: [x[1], u[0]], 2, 1, control_period=1.0, substeps=1)
    _, lb, ub = NNCS(net, plant).reach(n2v.Box([0.0, -4.0], [0.0, -4.0]), steps=1).segment_bounds()
    assert -1.1 <= lb[0, 0] <= -1.0          # x(t) = 4 t^2 - 4 t starts and ends at 0


def test_verdicts_agree_with_simulation():
    f = PLANTS["pendulum"][0]
    system = NNCS(network(seed=3), NonlinearODE(f, 2, 1, control_period=0.1))
    start = n2v.Box([0.4, -0.05], [0.5, 0.05])
    runs = system.simulate(np.random.default_rng(1).uniform(*start.bounds(), size=(200, 2)), 8).path_states[..., 0]
    top = runs.max()
    assert system.verify(start, n2v.HalfSpace([[-1.0, 0.0]], [-(top + 0.05)]), 8).verdict == "UNSAT"
    assert system.verify(start, n2v.HalfSpace([[-1.0, 0.0]], [-(top - 0.01)]), 8).verdict == "SAT"
