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

from n2v.probabilistic import FlowReachConfig, flow_reach
from n2v.sets import Box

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


def test_a_box_that_is_a_single_point_only_in_float32_is_refused():
    """The samples are float32 numbers and would all be the same corner of the box."""
    with pytest.raises(ValueError, match="float32"):
        flow_reach(_RoundsByBatchSize(), Box(_CENTER, _CENTER + 1e-12), _config())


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
