"""The linear plants: their steps, their shapes and what they refuse."""

import numpy as np
import pytest

from n2v import Star
from n2v.nncs import DLinearODE, LinearODE


def test_a_discrete_step_is_the_recursion():
    plant = DLinearODE([[1.0, 0.1], [0.0, 1.0]], [[0.0], [0.1]], c=[0.0, -1.0])
    x = plant.step(np.array([1.0, 2.0]), np.array([3.0]))
    np.testing.assert_allclose(x, [1.2, 1.3], rtol=1e-15)


def test_a_continuous_step_is_the_solution_under_a_held_input():
    """Double integrator with a constant pull: x = p + v t + (u + c) t^2 / 2."""
    plant = LinearODE([[0.0, 1.0], [0.0, 0.0]], [[0.0], [1.0]], c=[0.0, -9.81], control_period=0.5)
    x = plant.step(np.array([1.0, 2.0]), np.array([3.0]))
    np.testing.assert_allclose(x, [1.0 + 2.0 * 0.5 + (3.0 - 9.81) * 0.125, 2.0 + (3.0 - 9.81) * 0.5],
                               rtol=1e-13)


def test_sizes_are_read_from_the_matrices():
    plant = LinearODE(np.zeros((3, 3)), np.zeros((3, 2)), C=np.ones((1, 3)), control_period=0.1)
    assert (plant.num_states, plant.num_inputs, plant.num_outputs) == (3, 2, 1)
    assert "3 states" in repr(plant) and "0.1" in repr(plant)


def test_the_state_is_the_output_by_default():
    plant = DLinearODE(np.eye(2), np.zeros((2, 1)))
    assert np.array_equal(plant.C, np.eye(2))


def test_a_vector_is_read_as_the_one_column_of_B():
    """B of a plant with one input is often written as a flat list."""
    plant = DLinearODE(np.eye(3), [1.0, 2.0, 3.0])
    assert plant.B.shape == (3, 1)


def test_a_plant_keeps_copies_of_its_matrices():
    A = np.eye(2)
    plant = DLinearODE(A, np.zeros((2, 1)))
    A[0, 0] = 5.0
    assert plant.A[0, 0] == 1.0


@pytest.mark.parametrize("arguments, message", [
    (dict(A=np.zeros((2, 3)), B=np.zeros((2, 1))), "A must be square"),
    (dict(A=np.eye(2), B=np.zeros((3, 1))), "B must have 2 rows"),
    (dict(A=np.eye(2), B=np.zeros((2, 1)), c=[1.0]), "c must have 2 entries"),
    (dict(A=np.eye(2), B=np.zeros((2, 1)), C=np.ones((1, 3))), "C must have 2 columns"),
    (dict(A=[[np.nan]], B=[[1.0]]), "A holds"),
])
def test_matrices_that_do_not_fit_are_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        DLinearODE(**arguments)


@pytest.mark.parametrize("arguments, message", [
    (dict(control_period=0.0), "control_period"),
    (dict(control_period=float("inf")), "control_period"),
    (dict(control_period=0.1, substeps=0), "substeps"),
    (dict(control_period=0.1, substeps=2.5), "substeps"),
])
def test_a_time_grid_that_makes_no_sense_is_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        LinearODE(np.eye(1), np.ones((1, 1)), **arguments)


def test_the_curve_between_samples_is_covered_when_the_squared_step_underflows():
    """x'' = a^2 u with a = 1e150 and a step of 1e-165, whose square is below the float64 range."""
    plant = LinearODE([[0.0, 1e150], [0.0, 0.0]], [[0.0], [1e150]], control_period=1e-165, substeps=1)
    _, (segment,) = plant.reach_step(Star.from_bounds(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])), 0)
    # Halfway, the parabola lies h^2 / 8 |x''| = 1.25e-31 below the straight line between its ends.
    assert segment.error[0] >= 1.25e-31
