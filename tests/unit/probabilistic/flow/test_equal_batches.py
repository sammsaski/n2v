"""Every sample goes through the network in batches of the same size.

In floating point, the output for an input depends on the size of the batch it is
computed in: a GPU picks another kernel for another size. The difference is about
1e-5. On a very small input box the outputs themselves vary no more than that. A
threshold calibrated in one batch size then says nothing about outputs computed in
another, and the measured coverage can be 0 where 0.999 is stated.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.probabilistic import FlowReachConfig, flow_reach
from n2v.sets import Box, HalfSpace
from n2v.utils.verify_specification import verify_specification

# The center and the half-width of a very small box, as in the metaroom benchmark.
_CENTER, _RADIUS = np.array([0.5, 0.25, 0.75]), 1e-3


def _config(**overrides):
    settings = dict(m=350, epsilon=0.02, n_train=700, flow_epochs=2, flow_config="base",
                    flow_coupling="none", flow_use_ema=False, infer_steps=2,
                    infer_solver="euler", seed=3)
    settings.update(overrides)
    return FlowReachConfig(**settings)


class _RoundsByBatchSize(nn.Module):
    """A linear map with an error that depends only on the size of the batch,
    like the rounding of a GPU kernel. It is larger than the spread of the
    outputs over the box, and 0 for the 700 training and 350 calibration samples
    if they are computed in one pass each."""

    def __init__(self):
        super().__init__()
        self.sizes = []

    def forward(self, x):
        self.sizes.append(len(x))
        return x[:, :2] + x[:, 1:] + 0.01 * (len(x) % 7)


def _as_callable(module):
    return lambda x: module(torch.as_tensor(x)).numpy()


@pytest.mark.parametrize("wrap", [lambda m: m, _as_callable], ids=["module", "callable"])
@pytest.mark.parametrize("n_test", [500, 1000, 2300])
def test_coverage_holds_when_the_rounding_depends_on_the_batch(wrap, n_test):
    """The share of fresh samples in the set must be near the stated 0.98. The
    bound 0.9 leaves room for the draw of 350 calibration samples: the coverage
    lies below it with probability under 1e-9. With one pass per sample set, the
    test outputs are shifted against the calibration outputs and it is 0."""
    network = _RoundsByBatchSize()
    box = Box(_CENTER - _RADIUS, _CENTER + _RADIUS)
    reach_set = flow_reach(wrap(network), box, _config())
    assert reach_set.estimate_coverage(wrap(network), box, n_test=n_test, seed=8) >= 0.9
    assert len(set(network.sizes)) == 1, f"batches of different sizes: {sorted(set(network.sizes))}"


@pytest.mark.parametrize("n", [1, 999, 1000, 1001, 2500])
@pytest.mark.parametrize("wrap", [lambda m: m, _as_callable], ids=["module", "callable"])
def test_one_output_per_sample_in_the_order_of_the_samples(wrap, n):
    """The rows that fill up the last batch are not returned."""
    from n2v.probabilistic.flow.forward import forward_in_equal_batches

    x = torch.arange(3 * n, dtype=torch.float32).reshape(n, 3)
    y = forward_in_equal_batches(wrap(nn.Flatten()), x)
    assert torch.equal(y, x)


class _RoundsByRow(nn.Module):
    """A linear map with an error that depends on the place of a row in its batch: one
    row in 100 is off by 1e-3, the others by at most 2e-5."""

    def forward(self, x):
        row = torch.arange(len(x))
        error = torch.where(row % 100 == 7, 1e-3, 1e-5 * (row % 3))
        return x[:, :2] + x[:, 1:] + error[:, None]


_POINT = Box(_CENTER, _CENTER)


@pytest.fixture
def no_flow(monkeypatch):
    def train(*args, **kwargs):
        raise AssertionError("a flow is trained for a single point")
    for name in ("_train_flow", "_train_flow_tight"):
        monkeypatch.setattr(f"n2v.probabilistic.flow.reach.{name}", train)


@pytest.mark.parametrize("wrap", [lambda m: m, _as_callable], ids=["module", "callable"])
def test_a_box_that_is_a_single_point_is_evaluated(wrap, no_flow):
    """All outputs are equal there, so there is no distribution to learn. The set holds
    the output and nothing that is visibly away from it."""
    network = _RoundsByBatchSize()
    reach_set = flow_reach(wrap(network), _POINT, _config())
    output = _RoundsByBatchSize()(torch.tensor(_CENTER, dtype=torch.float32).expand(1000, 3))[:1]
    assert reach_set.contains(output).all()
    assert not reach_set.contains(output + torch.tensor([1e-5, 0.0])).any()
    assert not reach_set.contains(output - torch.tensor([0.0, 1e-5])).any()
    assert reach_set.estimate_coverage(wrap(network), _POINT, n_test=300, seed=8) == 1.0
    assert set(network.sizes) == {1000}
    assert (reach_set.m, reach_set.ell, reach_set.epsilon, reach_set.dim) == (350, 349, 0.02, 2)


def test_a_box_that_is_a_single_point_only_in_float32_is_refused():
    """The samples are float32 numbers and would all be the same corner of the box."""
    with pytest.raises(ValueError, match="float32"):
        flow_reach(_RoundsByRow(), Box(_CENTER, _CENTER + 1e-12), _config())


def test_the_set_of_a_point_covers_the_rounding_of_the_model(no_flow):
    """With 1 % of the rows off by 1e-3 and epsilon = 0.1 %, the calibration must see them."""
    reach_set = flow_reach(_RoundsByRow(), _POINT, _config(m=8000, epsilon=1e-3))
    assert reach_set.threshold == pytest.approx(1e-3, rel=1e-3)
    assert reach_set.estimate_coverage(_RoundsByRow(), _POINT, n_test=5000, seed=8) == 1.0


def _unsafe_below(value):
    """The unsafe set y_0 <= value. At the point y_0 is 0.75."""
    return HalfSpace(np.array([[1.0, 0.0]]), np.array([[value]]))


@pytest.mark.parametrize("unsafe, verdict", [
    (_unsafe_below(0.749), "UNSAT"),                                      # next to the set
    (_unsafe_below(0.7499999), "UNKNOWN"),                                # within the rounding of the model
    (_unsafe_below(0.76), "UNKNOWN"),                                     # holds the output
    ([_unsafe_below(0.7), _unsafe_below(0.6)], "UNSAT"),                  # both missed
    ([_unsafe_below(0.7), _unsafe_below(0.8)], "UNKNOWN"),                # the second one is met
    ([{"Hg": _unsafe_below(0.8)}, {"Hg": _unsafe_below(0.7)}], "UNSAT"),  # one of the two is enough
])
def test_a_property_is_checked_exactly_on_the_set_of_a_point(unsafe, verdict, no_flow):
    reach_set = flow_reach(_RoundsByRow(), _POINT, _config(ell=340))
    assert 1e-5 < reach_set.threshold < 9e-4
    result = verify_specification(reach_set, unsafe)
    assert result.verdict == verdict
    assert result.epsilon_total == pytest.approx(reach_set.epsilon, rel=1e-12)
    assert result.delta_total == reach_set.confidence
    assert result.n_samples_used == 0


def test_the_network_method_evaluates_a_point_too(no_flow):
    network = n2v.NeuralNetwork(nn.Linear(3, 2))
    reach_set = network.reach(_POINT, method="flow_matching", config=_config())
    assert reach_set.estimate_coverage(network.model, _POINT, n_test=300) == 1.0


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_point_without_a_finite_output_is_refused(value):
    with pytest.raises(ValueError, match="not finite"):
        flow_reach(lambda x: np.full((len(x), 2), value, dtype=np.float32), _POINT, _config())


def test_a_box_with_one_free_side_is_taken():
    upper = _CENTER.copy()
    upper[1] += _RADIUS
    box = Box(_CENTER, upper)
    network = _RoundsByBatchSize()
    reach_set = flow_reach(network, box, _config())
    assert reach_set.estimate_coverage(network, box, n_test=500, seed=8) >= 0.9


def test_output_scratch_space_does_not_change_previous_rows():
    from n2v.probabilistic.flow.forward import forward_in_equal_batches

    work = np.empty((1000, 1), dtype=np.float32)

    def identity(x):
        np.copyto(work, x)
        return work

    x = torch.arange(2000, dtype=torch.float32)[:, None]
    assert torch.equal(forward_in_equal_batches(identity, x), x)


def test_callable_point_preserves_double_precision(no_flow):
    def model(x):
        return np.full((len(x), 1), 2**25 + 1, dtype=np.float64)

    region = flow_reach(model, Box([0], [0]))
    unsafe = HalfSpace([-1], [-(2**25 + 0.5)])
    assert verify_specification(region, unsafe).verdict == "UNKNOWN"
    assert region.contains(torch.from_numpy(model([[0]]))).all()
    assert region.estimate_coverage(model, Box([0], [0])) == 1.0
