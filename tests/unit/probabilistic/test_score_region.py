"""Ball verification must use the score that defines the region."""
import pytest
import torch

from n2v import HalfSpace, ProbabilisticSet
from n2v.probabilistic.flow import FlowODE, FlowScore
from n2v.probabilistic.flow.logdet_scores import LogDetFlowScore
from n2v.utils.verify_specification import ProbVerifyConfig, verify_specification


class Drift(torch.nn.Module):
    def forward(self, t, x):
        return torch.full_like(x, 8.)


def test_matching_end_time():
    score = FlowScore(FlowODE(Drift()), t=.25, method="rk4", n_steps=3)
    region = ProbabilisticSet(score, 1., 1000, 999, .01, 1)
    unsafe = HalfSpace([1], [4])
    assert verify_specification(region, unsafe).verdict == "UNKNOWN"
    with pytest.raises(ValueError, match="time"):
        verify_specification(region, unsafe, config=ProbVerifyConfig(t=.5))


def test_log_density_threshold_is_not_a_radius():
    score = LogDetFlowScore(FlowODE(Drift()))
    region = ProbabilisticSet(score, .5, 1000, 999, .01, 1)
    with pytest.raises(TypeError, match="FlowScore"):
        verify_specification(region, HalfSpace([-1], [-8.625]))
