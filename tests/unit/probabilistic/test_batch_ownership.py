"""Inputs and outputs saved by the sampler must outlive the model call."""
import numpy as np
import pytest
import torch.nn as nn

import n2v


@pytest.mark.parametrize("verify", [n2v.clopper_pearson_verify, n2v.scenario_verify])
def test_reused_output_storage(verify):
    work = np.empty((100, 1), dtype=np.float32)

    def identity(x):
        work[:len(x)] = x
        return work[:len(x)]

    box = n2v.Box([0], [1])
    unsafe = n2v.HalfSpace([1], [1/16])
    expected = verify(np.copy, box, unsafe, seed=2825)
    actual = verify(identity, box, unsafe, seed=2825)
    assert actual.epsilon_total == expected.epsilon_total


@pytest.mark.parametrize("verify", [n2v.clopper_pearson_verify, n2v.scenario_verify])
def test_inplace_witness_is_input(verify):
    box = n2v.Box([-2], [-1])
    model = nn.LeakyReLU(0.5, inplace=True).eval()
    cert = verify(model, box, n2v.HalfSpace([1], [-0.1]), seed=0)
    assert box.contains(cert.counterexample_x)
