"""The nonlinear plants: simulation, arguments and what they refuse."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nncs import DNonlinearODE, LinearODE, NNCS, NonlinearODE


def pendulum(x, u):
    return [x[1], 2.0 * np.sin(x[0]) + 8.0 * u[0]]


def test_a_simulated_step_solves_the_equation():
    """x' = -x^2 has the solution x / (1 + x t)."""
    plant = NonlinearODE(lambda x, u: [-x[0] ** 2], 1, 1, control_period=0.5)
    np.testing.assert_allclose(plant.step([2.0], [0.0]), [1.0], rtol=1e-9)
    np.testing.assert_allclose(plant.step([[2.0], [1.0]], [[0.0], [0.0]]), [[1.0], [2 / 3]], rtol=1e-9)


def test_the_path_ends_at_the_step_and_starts_after_the_state():
    plant = NonlinearODE(pendulum, 2, 1, control_period=0.05, substeps=5)
    path = plant.trajectory(np.array([[0.5, 0.1]]), np.array([[0.2]]))
    assert path.shape == (1, 5, 2)
    np.testing.assert_allclose(path[0, -1], plant.step([0.5, 0.1], [0.2]), rtol=1e-12)


def test_a_discrete_step_evaluates_the_map():
    plant = DNonlinearODE(lambda x, u: [x[0] * x[1], x[1] + u[0]], 2, 1)
    np.testing.assert_allclose(plant.step([2.0, 3.0], [1.0]), [6.0, 4.0])
    assert plant.control_period == 1


def test_a_constant_entry_works_for_a_batch():
    plant = DNonlinearODE(lambda x, u: [x[0], 0.5], 2, 1)
    np.testing.assert_allclose(plant.step(np.ones((3, 2)), np.ones((3, 1))), [[1.0, 0.5]] * 3)


@pytest.mark.parametrize("make, message", [
    (lambda: NonlinearODE("f", 2, 1, control_period=0.1), "dynamics must be a function"),
    (lambda: NonlinearODE(lambda x, u: [x[0]], 2, 1, control_period=0.1), "1 entry.*2 states"),
    (lambda: NonlinearODE(pendulum, 2, 1, control_period=0.0), "control_period"),
    (lambda: NonlinearODE(pendulum, 2, 1, control_period=0.1, substeps=0), "substeps"),
    (lambda: NonlinearODE(pendulum, 0, 1, control_period=0.1), "num_states"),
    (lambda: DNonlinearODE(pendulum, 2, 1, C=[[1.0]]), "C must have 2 columns"),
])
def test_a_wrong_argument_is_named(make, message):
    with pytest.raises((TypeError, ValueError), match=message):
        make()


def test_an_operation_without_a_rule_is_refused_at_the_start():
    """Not after minutes of a run."""
    with pytest.raises(TypeError, match="supports"):
        NonlinearODE(lambda x, u: [abs(x[0])], 1, 1, control_period=0.1)


def test_a_pole_at_zero_does_not_stop_the_construction():
    plant = NonlinearODE(lambda x, u: [1 / x[0]], 1, 1, control_period=0.1)
    np.testing.assert_allclose(plant.step([1.0], [0.0]), [np.sqrt(1.2)], rtol=1e-9)


def test_a_linear_plant_written_as_a_function_gives_the_same_sets():
    A, B, c = [[0.0, 1.0], [-1.0, -0.5]], [[0.0], [1.0]], [0.1, 0.2]
    net = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1)).double().eval()
    start = n2v.Box([0.5, -0.1], [0.6, 0.1])
    linear = NNCS(net, LinearODE(A, B, c, control_period=0.1)).reach(start, steps=5)
    function = NNCS(net, NonlinearODE(lambda x, u: np.array(A) @ x + np.array(B) @ u + c, 2, 1,
                                      control_period=0.1)).reach(start, steps=5)
    for a, b in zip(linear.bounds(), function.bounds()):
        np.testing.assert_allclose(a, b, atol=1e-9)
    assert not function.exact


def test_an_escape_to_infinity_is_unknown_and_not_a_crash():
    """x' = x^2 from 2 is infinite at time 1/2."""
    system = NNCS(nn.Linear(1, 1).double().eval(), NonlinearODE(lambda x, u: [x[0] ** 2], 1, 1, control_period=1.0))
    unsafe = n2v.HalfSpace([[1.0]], [-1.0])
    with pytest.raises(ArithmeticError, match="substeps"):
        system.reach(n2v.Box([1.9], [2.0]), steps=1)
    result = system.verify(n2v.Box([1.9], [2.0]), unsafe, steps=1, samples=0)
    assert result.verdict == "UNKNOWN" and "substeps" in result.reason


def test_a_simulation_that_escapes_is_said_so_and_verify_answers():
    system = NNCS(nn.Linear(1, 1).double().eval(), NonlinearODE(lambda x, u: [x[0] ** 2], 1, 1, control_period=1.0))
    with pytest.raises(ArithmeticError, match="simulated trajectory grew without bound"):
        system.simulate([2.0], steps=1)
    result = system.verify(n2v.Box([1.9], [2.0]), n2v.HalfSpace([[1.0]], [-1.0]), steps=1)
    assert result.verdict == "UNKNOWN"


def test_the_exact_method_splits_and_does_not_claim_an_exact_set():
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(2, 6), nn.ReLU(), nn.Linear(6, 1)).double().eval()
    system = NNCS(net, NonlinearODE(pendulum, 2, 1, control_period=0.05))
    start = n2v.Box([-0.5, -0.5], [0.5, 0.5])
    split, relaxed = (system.reach(start, steps=4, method=method) for method in ("exact", "approx"))
    assert len(split.states[-1]) > 1 and not split.exact
    assert np.all(np.subtract(*split.bounds()[::-1])[-1] <= np.subtract(*relaxed.bounds()[::-1])[-1] * 1.05)
    states = system.simulate(np.random.default_rng(0).uniform(-0.5, 0.5, size=(200, 2)), 4).states
    lb, ub = split.bounds()
    assert np.all(states >= lb - 1e-9) and np.all(states <= ub + 1e-9)


@pytest.mark.parametrize("dynamics, start, message", [
    (lambda x, u: [1 / x[0] + u[0]], ([-0.1], [0.5]), "divide by an interval that holds 0"),
    (lambda x, u: [1e4 * x[0] + u[0] * 0], ([0.0], [0.5]), "More substeps"),
])
def test_a_set_that_reaches_a_pole_is_unknown(dynamics, start, message):
    """The set may be wider than the states, so this is no error of the user."""
    system = NNCS(nn.Linear(1, 1).double().eval(), NonlinearODE(dynamics, 1, 1, control_period=1.0, substeps=1))
    result = system.verify(n2v.Box(*start), n2v.HalfSpace([[1.0]], [-1e9]), steps=1, samples=0)
    assert result.verdict == "UNKNOWN" and message in result.reason


@pytest.mark.parametrize("batch", [1, 2, 5])
def test_vector_dynamics_mean_the_same_for_a_batch(batch):
    """For a batch of as many states as the plant has, x + c with a whole
    batch as x would add c to the wrong axis without an error."""
    A, c = np.array([[0.0, 1.0], [-2.0, 0.0]]), np.array([1.0, 10.0])
    plant = DNonlinearODE(lambda x, u: A @ np.tanh(x) + c + 1 / (2 + x ** 2) + 0.5 * np.exp(-x) * u[0], 2, 1)
    x, u = np.arange(2.0 * batch).reshape(batch, 2), np.ones((batch, 1))
    expected = [A @ np.tanh(row) + c + 1 / (2 + row ** 2) + 0.5 * np.exp(-row) for row in x]
    np.testing.assert_allclose(plant.step(x, u), expected, rtol=1e-14)


@pytest.mark.parametrize("one", [np.uint8(1), np.uint64(1), np.int8(1), 1])
def test_an_integer_constant_is_subtracted_as_a_number(one):
    """Its negative does not exist in an unsigned type: -np.uint8(1) is 255."""
    plant = n2v.nncs.DNonlinearODE(lambda x, u: [x[0] - one + 0 * u[0]], 1, 1)
    loop = n2v.nncs.NNCS(torch.nn.Identity().eval(), plant)
    assert loop.simulate([0.0], 1).states[-1] == -1
    lb, ub = loop.reach(n2v.Box([0], [0]), 1).states[1][0].bounds()
    assert lb.item() <= -1 <= ub.item() and ub.item() - lb.item() < 1e-6
