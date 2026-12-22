"""Soundness of the closed loop of a linear plant and a network.

Oracles: trajectories computed step by step in mpmath or in fractions, never
with the plant's own discretization, and membership decided by the LP of
tests/_oracles/membership on the rows of the returned stars.
"""

from fractions import Fraction

import mpmath
import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nncs import DLinearODE, LinearODE, NNCS
from n2v.nncs._star_tools import marked, settled
from n2v.reachability.ode.flow import widen_star
from tests._oracles.membership import uncovered


def network(sizes, seed, activation=nn.ReLU):
    torch.manual_seed(seed)
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b, dtype=torch.float64), activation()]
    return nn.Sequential(*layers[:-1]).eval()


def evaluate(net, x):
    with torch.no_grad():
        return net(torch.tensor(np.atleast_2d(x), dtype=torch.float64)).numpy()[0]


def corners_and_samples(lb, ub, count, seed=0):
    rng = np.random.default_rng(seed)
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    corners = np.array(np.meshgrid(*zip(lb, ub))).T.reshape(-1, lb.size)
    return np.vstack([corners, rng.uniform(lb, ub, size=(count, lb.size))])


def flow(A, B, c, t, digits=30):
    """The map (x, u) -> x(t) of x' = A x + B u + c under a held u, by mpmath."""
    n, m = np.shape(B)
    with mpmath.workdps(digits):
        M = mpmath.zeros(n + m + 1)
        for i, row in enumerate(np.hstack([A, B, np.reshape(c, (n, 1))])):
            for j, entry in enumerate(row):
                M[i, j] = mpmath.mpf(float(entry))
        E = mpmath.expm(M * mpmath.mpf(t), method="taylor")

        def ends(x, u):
            z = mpmath.matrix([mpmath.mpf(float(v)) for v in (*x, *u)] + [1])
            return np.array([float((E[i, :] * z)[0]) for i in range(n)])
        return ends


def assert_covered(sets, points, what):
    missed = uncovered(list(sets), np.atleast_2d(points))
    assert len(missed) == 0, f"{what}: {len(missed)} states outside the sets"


# --------------------------------------------------------------------------- #
# Discrete plants
# --------------------------------------------------------------------------- #
A2 = np.array([[1.0, 0.1], [-0.2, 0.95]])
B2 = np.array([[0.005], [0.1]])


@pytest.mark.parametrize("method", ["approx", "exact"])
@pytest.mark.parametrize("activation", [nn.ReLU, nn.Tanh, nn.Sigmoid])
def test_every_trajectory_stays_in_the_sets(method, activation):
    if method == "exact" and activation is not nn.ReLU:
        pytest.skip("no exact rule for a smooth activation")
    net = network([2, 6, 6, 1], seed=3, activation=activation)
    lb, ub = [0.5, -0.5], [1.0, 0.5]
    result = NNCS(net, DLinearODE(A2, B2, c=[0.01, 0.0])).reach(n2v.Box(lb, ub), steps=4, method=method)
    states = corners_and_samples(lb, ub, 12)
    for k in range(5):
        assert_covered(result.states[k], states, f"step {k}")
        if k < 4:
            controls = np.array([evaluate(net, x) for x in states])
            assert_covered(result.controls[k], controls, f"control {k}")
            states = states @ A2.T + controls @ B2.T + [0.01, 0.0]


def test_state_and_control_keep_what_ties_them_together():
    """u = -x drives x + u to 0. Adding the two sets as if they were
    independent gives [-1, 1]."""
    net = nn.Sequential(nn.Linear(1, 1, bias=False, dtype=torch.float64))
    with torch.no_grad():
        net[0].weight.fill_(-1.0)
    result = NNCS(net.eval(), DLinearODE([[1.0]], [[1.0]])).reach(n2v.Box([0.0], [1.0]), steps=1)
    lb, ub = result.bounds()
    assert ub[1, 0] - lb[1, 0] < 1e-5


def test_the_exact_method_returns_the_image_itself():
    """Both directions: no trajectory outside, and every vertex of a returned
    star is the end of a trajectory. The vertices are pulled back in fractions
    through the affine piece they belong to."""
    net = network([1, 4, 1], seed=1)
    plant = DLinearODE([[0.9]], [[0.5]])
    result = NNCS(net, plant).reach(n2v.Box([-2.0], [2.0]), steps=3, method="exact")
    assert result.exact
    x = np.linspace(-2.0, 2.0, 20001)
    for _ in range(3):
        with torch.no_grad():
            u = net(torch.tensor(x[:, None])).numpy()[:, 0]
        x = 0.9 * x + 0.5 * u
    assert len(result.states[3]) > 1, "the run has to split for this test to say anything"
    for star in result.states[3]:
        (low,), (high,) = star.bounds()
        # Each end is hit by a trajectory of the fine grid, up to the grid.
        assert np.min(np.abs(x - low)) < 2e-3 and np.min(np.abs(x - high)) < 2e-3
    lb, ub = result.bounds()
    assert lb[3, 0] <= x.min() and x.max() <= ub[3, 0]


def test_the_approximate_method_does_not_claim_to_be_exact():
    net = network([1, 4, 1], seed=1)
    result = NNCS(net, DLinearODE([[0.9]], [[0.5]])).reach(n2v.Box([-2.0], [2.0]), steps=1)
    assert not result.exact


def test_a_reference_set_may_change_at_every_step():
    """x[k+1] = r[k] with r[k] in [-1, 1]: a reference tied to one variable
    for the whole run would say x[1] + x[2] is always 2 r."""
    net = nn.Sequential(nn.Linear(2, 1, bias=False, dtype=torch.float64))
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0, 0.0]]))
    plant = DLinearODE([[0.0, 0.0], [1.0, 0.0]], [[1.0], [0.0]], C=[[1.0, 0.0]])
    result = NNCS(net.eval(), plant).reach(n2v.Box([0.0, 0.0], [0.0, 0.0]), steps=2,
                                           reference=n2v.Box([-1.0], [1.0]))
    corners = [[a, b] for a in (-1.0, 1.0) for b in (-1.0, 1.0)]
    assert_covered(result.states[2], corners, "two different references")


def test_an_operation_that_encodes_its_output_anew_is_joined_as_independent():
    """Softmax returns a star over new variables. Read over the variables of
    the state it would cut off most states."""
    net = nn.Sequential(nn.Linear(2, 2, dtype=torch.float64), nn.Softmax(dim=-1),
                        nn.Linear(2, 1, dtype=torch.float64)).eval()
    lb, ub = [-1.0, -1.0], [1.0, 1.0]
    result = NNCS(net, DLinearODE(A2, B2)).reach(n2v.Box(lb, ub), steps=2)
    states = corners_and_samples(lb, ub, 30)
    for k in range(1, 3):
        controls = np.array([evaluate(net, x) for x in states])
        states = states @ A2.T + controls @ B2.T
        assert_covered(result.states[k], states, f"step {k}")


@pytest.mark.parametrize("limits", [dict(max_variables=4), dict(max_sets=2), dict(max_variables=3, max_sets=1)])
@pytest.mark.parametrize("method", ["approx", "exact"])
def test_a_reduced_run_still_holds_every_trajectory(limits, method):
    net = network([2, 8, 1], seed=5)
    lb, ub = [-1.0, -1.0], [1.0, 1.0]
    result = NNCS(net, DLinearODE(A2, 4 * B2)).reach(n2v.Box(lb, ub), steps=3, method=method, **limits)
    states = corners_and_samples(lb, ub, 10)
    for k in range(4):
        assert_covered(result.states[k], states, f"step {k}")
        states = states @ A2.T + np.array([evaluate(net, x) for x in states]) @ (4 * B2).T


def test_a_reduction_is_not_reported_as_exact():
    net = network([2, 8, 1], seed=5)
    system = NNCS(net, DLinearODE(A2, 4 * B2))
    start = n2v.Box([-1.0, -1.0], [1.0, 1.0])
    full = system.reach(start, steps=2, method="exact")
    assert full.exact and max(len(s) for s in full.states) > 1
    assert not system.reach(start, steps=2, method="exact", max_sets=1).exact
    assert not system.reach(start, steps=2, method="exact", max_variables=1).exact


def test_the_radius_of_a_continuous_step_covers_the_error_of_the_exponential():
    """From a single state the exact end differs from the centre of the star
    by the error of the computed exponential and of the sums. Without the
    radius of the exponential some of 60 random plants fall outside."""
    rng = np.random.default_rng(3)
    for _ in range(60):
        A, B, c = rng.normal(size=(3, 3)), rng.normal(size=(3, 1)), rng.normal(size=3)
        x, u = rng.normal(size=3), rng.normal(size=1)
        plant = LinearODE(A, B, c, control_period=2.0, substeps=1)
        point = np.concatenate([x, u])
        end, _ = plant.reach_step(n2v.Star.from_bounds(point, point), 0)
        with mpmath.workdps(40):
            M = mpmath.zeros(5)
            for i, row in enumerate(np.hstack([A, B, c[:, None]])):
                for j, entry in enumerate(row):
                    M[i, j] = mpmath.mpf(float(entry))
            exact = mpmath.expm(2 * M, method="taylor") * mpmath.matrix([*map(float, point), 1.0])
            lb, ub = end.estimate_bounds()
            for i in range(3):
                assert mpmath.mpf(float(lb[i])) <= exact[i] <= mpmath.mpf(float(ub[i]))


def test_rounding_does_not_grow_with_the_weights_of_the_controller():
    """The two halves of the controller cancel, so the loop is x / 2 + 1 / 2,
    and the absolute values of its weights add up to 200. A rounding radius
    carried through them grows 200 times per step and passes any bound after
    10 steps. No ReLU crosses 0, so nothing else widens the sets."""
    net = nn.Sequential(nn.Linear(1, 2, bias=False, dtype=torch.float64), nn.ReLU(),
                        nn.Linear(2, 1, bias=False, dtype=torch.float64)).eval()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[100.0], [99.7]]))
        net[2].weight.copy_(torch.tensor([[1.0, -1.0]]))
    system = NNCS(net, DLinearODE([[0.2]], [[1.0]], c=[0.5]))
    lb, ub = system.reach(n2v.Box([1.0], [2.0]), steps=60).bounds()
    np.testing.assert_allclose(lb[[10, 60], 0], 1.0, atol=1e-5)
    np.testing.assert_allclose(ub[[10, 60], 0], [1.0 + 2.0 ** -10, 1.0], atol=1e-5)


def test_a_rounding_radius_written_as_variables_keeps_its_points():
    star = widen_star(marked(n2v.Star.from_bounds([1.0, -1.0], [2.0, 1.0])), np.array([0.25, 0.0]))
    new = settled(star)
    assert not np.any(new.rounding_radius)
    assert_covered([new], [[0.75, -1.0], [2.25, 1.0], [2.25, -1.0], [0.75, 1.0]], "corners")
    small = widen_star(star, np.array([0.0, 0.0]))
    small.rounding_radius = np.array([1e-12, 0.0])
    assert settled(small) is small


def test_fractions_confirm_a_long_marginal_run():
    """A rotation keeps its radius for ever, so rounding that is dropped adds
    up over the steps instead of dying out."""
    A = np.array([[0.6, 0.8], [-0.8, 0.6]])
    net = nn.Sequential(nn.Linear(2, 1, dtype=torch.float64)).eval()
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].bias.zero_()
    point = [Fraction(1, 3).__float__(), 0.7]
    result = NNCS(net, DLinearODE(A, np.zeros((2, 1)))).reach(n2v.Box(point, point), steps=60)
    exact = [Fraction(v) for v in point]
    F = [[Fraction(v) for v in row] for row in A]
    for _ in range(60):
        exact = [sum(f * v for f, v in zip(row, exact)) for row in F]
    star, = result.states[60]
    for i in range(2):
        assert abs(exact[i] - Fraction(star.V[i, 0])) <= Fraction(star.rounding_radius[i])


# --------------------------------------------------------------------------- #
# Continuous plants
# --------------------------------------------------------------------------- #
OSCILLATOR = np.array([[0.0, 1.0], [-4.0, -0.1]])
PUSH = np.array([[0.0], [1.0]])


@pytest.mark.parametrize("substeps", [1, 5])
@pytest.mark.parametrize("method", ["approx", "exact"])
def test_states_between_the_samples_are_covered(substeps, method):
    net = network([2, 5, 1], seed=7)
    period, c = 0.4, [0.0, 0.3]
    plant = LinearODE(OSCILLATOR, PUSH, c=c, control_period=period, substeps=substeps)
    lb, ub = [0.5, -0.2], [0.8, 0.2]
    result = NNCS(net, plant).reach(n2v.Box(lb, ub), steps=3, method=method)
    states = corners_and_samples(lb, ub, 4)
    for k in range(3):
        controls = np.array([evaluate(net, x) for x in states])
        for i in range(substeps):
            segments = [s for s in result.segments if s.step == k and s.substep == i]
            assert segments
            for fraction in (0.0, 0.3, 0.5, 0.9, 1.0):
                t = period * (i + fraction) / substeps
                move = flow(OSCILLATOR, PUSH, c, t)
                points = [move(x, u) for x, u in zip(states, controls)]
                assert_covered([s.to_star() for s in segments], points, f"step {k}, t = {t}")
                for p in points:
                    assert any(np.all(s.bounds()[0] <= p) and np.all(p <= s.bounds()[1]) for s in segments)
        move = flow(OSCILLATOR, PUSH, c, period)
        states = np.array([move(x, u) for x, u in zip(states, controls)])
        assert_covered(result.states[k + 1], states, f"sample {k + 1}")


def test_a_peak_between_two_samples_is_not_missed():
    """x = sin t over [0, pi]: both ends are 0 and the peak is 1. Sets at the
    sample times alone (NNV's simReach) prove x < 0.5."""
    net = nn.Sequential(nn.Linear(2, 1, dtype=torch.float64)).eval()
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].bias.zero_()
    plant = LinearODE([[0.0, 1.0], [-1.0, 0.0]], [[0.0], [0.0]], control_period=float(np.pi), substeps=1)
    system = NNCS(net, plant)
    start = n2v.Box([0.0, 1.0], [0.0, 1.0])
    unsafe = n2v.HalfSpace([[-1.0, 0.0]], [-0.5])
    _, ub = system.reach(start, steps=1).bounds()
    assert np.max(ub[:, 0]) < 0.5
    assert system.verify(start, unsafe, steps=1, samples=0).verdict == "UNKNOWN"
    finer = LinearODE(plant.A, plant.B, control_period=float(np.pi), substeps=50)
    assert NNCS(net, finer).verify(start, unsafe, steps=1, samples=1).verdict == "SAT"
    assert NNCS(net, finer).verify(start, n2v.HalfSpace([[-1.0, 0.0]], [-1.01]), steps=1).verdict == "UNSAT"


def test_more_substeps_tighten_the_sets_between_samples():
    """The error between samples falls with the square of the substep."""
    net = network([2, 5, 1], seed=7)
    widths = []
    for substeps in (2, 8):
        plant = LinearODE(OSCILLATOR, PUSH, control_period=0.4, substeps=substeps)
        result = NNCS(net, plant).reach(n2v.Box([0.5, 0.0], [0.5, 0.0]), steps=1)
        widths.append(max(np.max(s.error) for s in result.segments))
    assert widths[1] < widths[0] / 8


def test_an_empty_initial_set_reaches_nothing():
    empty = n2v.Star(np.array([[0.0, 1.0]]), np.array([[1.0], [-1.0]]), np.array([-1.0, -1.0]), [-5.0], [5.0])
    net = nn.Sequential(nn.Linear(1, 4), nn.ReLU(), nn.Linear(4, 1)).eval()
    system = NNCS(net, DLinearODE([[1.0]], [[1.0]]))
    assert system.verify(empty, n2v.HalfSpace([[1.0]], [100.0]), steps=2).verdict == "UNSAT"
