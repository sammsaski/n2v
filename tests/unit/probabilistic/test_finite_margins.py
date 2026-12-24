"""Failed integrations are not observations of safety."""
import numpy as np
import pytest
import torch

from n2v import HalfSpace, ProbabilisticSet
from n2v.probabilistic.flow import FlowScore
from n2v.probabilistic.flow.scenario_verify import scenario_verify_halfspace, verify_robustness
from n2v.utils.verify_specification import ProbVerifyConfig, verify_specification


class FailedFlow:
    def inverse(self, z, **kwargs):
        return torch.full_like(z, float("nan"))


@pytest.mark.parametrize("method", ["raw_mc_uniform", "amls_bounded", "amls_bounded_union"])
def test_failed_draw_refused(method):
    cfg = ProbVerifyConfig(method=method, n_samples=64,
                           amls_bounded_eps_2_target=.2, amls_max_levels=2)
    region = ProbabilisticSet(FlowScore(FailedFlow()), 1., 1000, 999, .01, 1)
    with pytest.raises(ValueError, match="nonfinite"):
        verify_specification(region, HalfSpace([1], [0]), config=cfg)


def test_scenario_does_not_verify_failed_draws():
    result = scenario_verify_halfspace(FailedFlow(), 1., np.ones(1), 0., 8, .01)
    assert result.outcome == "unknown"
    assert not result.verified


def test_robustness_does_not_verify_failed_draws():
    result = verify_robustness(FailedFlow(), 1., 0, 2, .01, .99, 8, .01)
    assert result.outcome == "unknown"
    assert not result.verified and result.counterexample is None
