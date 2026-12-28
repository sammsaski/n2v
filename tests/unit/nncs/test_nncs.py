"""The closed loop: how its parts are wired, what it returns, what it refuses."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nncs import DLinearODE, LinearODE, NNCS


def linear(W, b=None):
    W = torch.tensor(W, dtype=torch.float64)
    layer = nn.Linear(W.shape[1], W.shape[0], dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(W)
        layer.bias.copy_(torch.zeros(W.shape[0]) if b is None else torch.tensor(b, dtype=torch.float64))
    return nn.Sequential(layer).eval()


INTEGRATOR = DLinearODE([[1.0]], [[1.0]])


def test_the_controller_reads_the_reference_first_and_then_the_output():
    """Swapping the two parts would still run when their sizes agree."""
    system = NNCS(linear([[10.0, 1.0]]), INTEGRATOR)
    run = system.simulate([1.0], steps=1, reference=[2.0])
    assert run.controls[0, 0] == 21.0
    result = system.reach(n2v.Box([1.0], [1.0]), steps=1, reference=[2.0])
    lb, ub = result.bounds()
    np.testing.assert_allclose([lb[1, 0], ub[1, 0]], [22.0, 22.0], atol=1e-5)


def test_delayed_outputs_are_zero_before_the_start():
    """u[k] = y[k-1]: the controller must see 0 at step 0 and then y[0]."""
    system = NNCS(linear([[0.0, 1.0]]), INTEGRATOR, delays=(0, 1))
    run = system.simulate([3.0], steps=3)
    np.testing.assert_array_equal(run.controls[:, 0], [0.0, 3.0, 3.0])
    np.testing.assert_array_equal(run.states[:, 0], [3.0, 3.0, 6.0, 9.0])
    lb, ub = system.reach(n2v.Box([3.0], [4.0]), steps=3).bounds()
    np.testing.assert_allclose(lb[:, 0], [3.0, 3.0, 6.0, 9.0], atol=1e-5)
    np.testing.assert_allclose(ub[:, 0], [4.0, 4.0, 8.0, 12.0], atol=1e-5)


def test_a_simulation_takes_one_state_or_a_batch():
    system = NNCS(linear([[-0.5]]), INTEGRATOR)
    one = system.simulate([1.0], steps=2)
    many = system.simulate([[1.0], [2.0]], steps=2)
    assert one.states.shape == (3, 1) and one.controls.shape == (2, 1)
    assert many.states.shape == (2, 3, 1) and many.controls.shape == (2, 2, 1)
    np.testing.assert_array_equal(many.states[0], one.states)


def test_the_result_holds_one_list_of_sets_per_sample_time():
    plant = LinearODE([[0.0]], [[1.0]], control_period=0.2, substeps=4)
    result = NNCS(linear([[-1.0]]), plant).reach(n2v.Box([0.0], [1.0]), steps=3)
    np.testing.assert_allclose(result.times, [0.0, 0.2, 0.4, 0.6])
    assert len(result.states) == 4 and len(result.controls) == 3
    assert len(result.segments) == 12
    assert result.segments[0].start_time == 0.0 and result.segments[-1].end_time == result.times[-1]
    assert "3 steps" in repr(result)


def test_a_discrete_plant_has_no_time_between_samples():
    result = NNCS(linear([[-1.0]]), INTEGRATOR).reach(n2v.Box([0.0], [1.0]), steps=2)
    assert result.segments == ()
    np.testing.assert_array_equal(result.times, [0, 1, 2])


def test_bounds_of_a_linear_expression_of_the_state():
    """x1 - x2 is exact on the star, while the two ranges subtracted are not."""
    plant = DLinearODE(np.eye(2), np.zeros((2, 1)), C=[[1.0, 0.0]])
    start = n2v.Star(np.array([[0.0, 1.0], [0.0, 1.0]]), predicate_lb=[-1.0], predicate_ub=[1.0])
    lb, ub = NNCS(linear([[0.0]]), plant).reach(start, steps=1).bounds([[1.0, -1.0]])
    np.testing.assert_allclose([lb[1, 0], ub[1, 0]], [0.0, 0.0], atol=1e-6)


def test_a_module_an_onnx_path_and_a_handle_are_controllers(tmp_path):
    model = linear([[-0.5]]).float()
    path = tmp_path / "controller.onnx"
    torch.onnx.export(model, torch.zeros(1, 1), str(path), dynamo=False)
    for controller in (model, n2v.NeuralNetwork(model), str(path)):
        _, ub = NNCS(controller, INTEGRATOR).reach(n2v.Box([0.0], [1.0]), steps=1).bounds()
        np.testing.assert_allclose(ub[1, 0], 0.5, atol=1e-5)


@pytest.mark.parametrize("call, error, message", [
    (lambda s: s.reach(n2v.Box([0.0, 0.0], [1.0, 1.0]), steps=1), ValueError, "1 state"),
    (lambda s: s.reach(n2v.Box([0.0], [1.0]), steps=0), ValueError, "steps"),
    (lambda s: s.reach([0.0], steps=1), TypeError, "set"),
    (lambda s: s.reach(n2v.Box([0.0], [1.0]), steps=1, reference=[1.0]), ValueError, "controller"),
    (lambda s: s.reach(n2v.Box([0.0], [1.0]), steps=1, method="fast"), ValueError, "method"),
    (lambda s: s.simulate([0.0, 1.0], steps=1), ValueError, "1 state"),
])
def test_calls_that_do_not_fit_the_system_are_refused(call, error, message):
    """The message has to name what does not fit: without a check the numbers
    fail deep inside the network, or broadcast."""
    with pytest.raises(error, match=message):
        call(NNCS(linear([[-1.0]]), INTEGRATOR))


def test_a_controller_with_too_many_outputs_is_refused():
    """One control broadcast over two inputs would run without a word."""
    system = NNCS(linear([[1.0], [1.0]]), INTEGRATOR)
    with pytest.raises(ValueError, match="2 outputs.*1 input"):
        system.reach(n2v.Box([0.0], [1.0]), steps=1)


@pytest.mark.parametrize("delays", [(), (-1,), (0.5,), (0, 0)])
def test_delays_that_make_no_sense_are_refused(delays):
    with pytest.raises(ValueError, match="delays"):
        NNCS(linear([[1.0]]), INTEGRATOR, delays=delays)


def test_the_input_set_is_not_changed():
    start = n2v.Star.from_bounds([0.0], [1.0])
    before = [a.copy() for a in (start.V, start.C, start.d, start.predicate_lb, start.predicate_ub)]
    NNCS(linear([[-1.0]]), INTEGRATOR).reach(start, steps=2)
    for old, new in zip(before, (start.V, start.C, start.d, start.predicate_lb, start.predicate_ub)):
        np.testing.assert_array_equal(old, new)


# --------------------------------------------------------------------------- #
# Verdicts
# --------------------------------------------------------------------------- #
HALVING = NNCS(linear([[-0.5]]), INTEGRATOR)       # x[k+1] = x[k] / 2
START = n2v.Box([1.0], [2.0])


def above(limit):
    """The unsafe set x >= limit."""
    return n2v.HalfSpace([[-1.0]], [-limit])


def test_a_safe_system_is_proved():
    result = HALVING.verify(START, above(2.5), steps=5)
    assert result.verdict == "UNSAT" and result.counterexample is None


def test_an_unsafe_system_comes_with_its_trajectory():
    result = HALVING.verify(n2v.Box([1.0], [2.0]), n2v.HalfSpace([[1.0]], [0.2]), steps=5)
    assert result.verdict == "SAT"
    run = result.counterexample
    replay = HALVING.simulate(run.states[0], steps=5)
    np.testing.assert_array_equal(replay.states, run.states)
    assert np.min(run.states) <= 0.2
    assert result.time == run.times[np.argmax(run.states[:, 0] <= 0.2)]


def test_an_open_question_names_the_time():
    """The unsafe point is in the set and no sample hits it."""
    unsafe = n2v.HalfSpace([[1.0], [-1.0]], [0.7071067, -0.7071066])
    result = HALVING.verify(START, unsafe, steps=3, samples=5)
    assert result.verdict == "UNKNOWN" and result.time == 1.0
    assert "time 1" in result.reason


def test_the_initial_set_is_part_of_the_question():
    assert HALVING.verify(START, above(1.5), steps=1).verdict == "SAT"
    assert HALVING.verify(START, above(1.9999999), steps=1, samples=0).verdict == "UNKNOWN"


def test_an_unsafe_set_over_another_number_of_states_is_refused():
    with pytest.raises(ValueError, match="1 state"):
        HALVING.verify(START, n2v.HalfSpace([[1.0, 0.0]], [0.0]), steps=1)


def test_a_single_layer_is_a_controller():
    system = NNCS(nn.Linear(1, 1), DLinearODE([[1.0]], [[1.0]]))
    assert system.reach(n2v.Box([0.0], [1.0]), steps=2).states[2]


def test_the_default_bounds_every_neuron_by_a_linear_program():
    """The estimates of n2v's default lose the sets of a closed loop within a few steps."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 20), nn.ReLU(), nn.Linear(20, 20), nn.ReLU(), nn.Linear(20, 1)).double().eval()
    system = NNCS(net, DLinearODE([[1.0, 0.3], [-0.3, 1.0]], [[0.0], [1.0]]))
    start = n2v.Box([-0.5, -0.5], [0.5, 0.5])

    def width(**options):
        lb, ub = system.reach(start, steps=8, **options).bounds()
        return np.max(ub[-1] - lb[-1])
    quick, prepass = (n2v.ReachConfig(method="approx", bounds_prepass=way) for way in ("none", "zonotope"))
    assert width() < 0.99 * min(width(config=quick), width(config=prepass))


def test_a_hook_on_the_whole_controller_is_refused():
    """The hook moves the state to 5 near one input that no search finds. The
    sets would not show it, so a verdict without the hook would be a false proof."""
    controller = linear([[0.0]])
    controller.register_forward_hook(
        lambda module, inputs, output: output + 5 * ((inputs[0] - 0.123456).abs() < 1e-7))
    system = NNCS(controller, DLinearODE([[0.0]], [[1.0]]))
    assert system.simulate([0.123456], steps=1).states[-1, 0] == 5.0
    with pytest.raises(n2v.UnsupportedError, match="hook"):
        system.verify(n2v.Box([0.0], [1.0]), n2v.HalfSpace([[-1.0]], [-4.0]), steps=1)
