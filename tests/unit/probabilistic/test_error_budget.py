"""The confidence holds for the verdict, not for each group alone, and the
coverage is estimated on outputs that the set has not seen."""
import numpy as np
import pytest
import torch

from n2v import Box, HalfSpace, ProbabilisticSet, flow_reach
from n2v.probabilistic.flow import (FlowScore, amls_bounded_certify_spec,
                                    amls_bounded_certify_spec_union, raw_mc_certify_spec)
from n2v.utils.verify_specification import ProbVerifyConfig, verify_specification


class Identity:
    def inverse(self, z, **kwargs):
        return z


FAR = HalfSpace([[1.0, 0.0]], [-50.0])                 # y0 <= -50, never seen in the unit ball
CERTIFY = [(raw_mc_certify_spec, "n_samples"), (amls_bounded_certify_spec, "n_samples_per_level"),
           (amls_bounded_certify_spec_union, "n_samples_per_level")]


@pytest.mark.parametrize("certify,count", CERTIFY)
def test_the_groups_share_the_error(certify, count):
    """A safe verdict needs one of the groups, and each gets its own try. With
    four groups each bound is the one of a quarter of beta."""
    def bounds(groups, beta):
        found = certify(Identity(), groups, q=1.0, eps_2_target=0.5, beta=beta, seed=3, **{count: 200})
        assert found.unsat_certified
        return [r.pi_upper for results in found.per_hs_results for r in results]

    alone, = bounds([[FAR]], 0.01)
    assert bounds([[FAR]] * 4, 0.04) == [alone] * 4
    assert alone > bounds([[FAR]], 0.04)[0]


def test_the_confidence_counts_every_member_of_every_group():
    """Three tests in the first group and one in the second, each with half
    of beta."""
    region = ProbabilisticSet(FlowScore(Identity()), 1.0, 1000, 999, 0.01, 1)
    config = ProbVerifyConfig(method="amls_bounded", n_samples=200, beta=0.01,
                              amls_bounded_eps_2_target=0.5)
    groups = [{"Hg": [FAR] * 3}, {"Hg": [FAR]}]
    result = verify_specification(region, groups, config=config)
    assert result.verdict == "UNSAT"
    assert result.delta_total == pytest.approx(region.confidence * (1 - 4 * 0.005), abs=1e-12)


@pytest.mark.parametrize("seed", [None, 0, 5])
def test_the_coverage_is_estimated_on_new_samples(seed):
    seen = []

    def network(x):
        seen.append(np.array(x))
        return x.astype(np.float32)

    box = Box([0.0, 0.0], [1.0, 1.0])
    region = flow_reach(network, box, n_train=500, flow_epochs=1, infer_steps=2, m=200, epsilon=0.1,
                        seed=seed or 0)
    before = {tuple(row) for batch in seen for row in batch}
    seen.clear()
    region.estimate_coverage(network, box, n_test=500, seed=seed)
    new = [tuple(row) for batch in seen for row in batch]
    assert len(new) >= 500 and not before.intersection(new)
    again = seen.copy()
    seen.clear()
    region.estimate_coverage(network, box, n_test=500, seed=seed)
    np.testing.assert_array_equal(np.concatenate(again), np.concatenate(seen))
