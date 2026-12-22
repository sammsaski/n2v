"""Inputs that must not lead to a certificate whose guarantee does not hold."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v import Box, HalfSpace
from n2v.probabilistic import (
    certify_violations,
    clopper_pearson_reach,
    clopper_pearson_verify,
    max_violations,
    scenario_max_violations,
    scenario_reach,
    scenario_verify,
)
from n2v.sets import ProbabilisticBox

BOX = Box(np.zeros(2), np.ones(2))
UNSAFE = HalfSpace(np.array([[1.0]]), np.array([[-1.0]]))      # y <= -1


def half_nan(x):
    return np.where(x[:, :1] > 0.5, np.nan, x[:, :1])


class TestNaN:
    @pytest.mark.parametrize('spec', [UNSAFE, lambda y: y[:, 0] < -1])
    def test_counts_as_a_violation(self, spec):
        cert = clopper_pearson_verify(half_nan, BOX, spec, seed=0)
        assert 400 < cert.n_violations < 600 and not cert.certified

    def test_infinity_times_zero_is_not_safe(self):
        spec = HalfSpace(np.array([[1.0, 0.0]]), np.array([[-1.0]]))
        cert = clopper_pearson_verify(lambda x: np.stack([x[:, 0], np.full(len(x), np.inf)], 1),
                                      BOX, spec, seed=0)
        assert not cert.certified

    def test_is_outside_a_reach_box(self):
        box = clopper_pearson_reach(half_nan, BOX, seed=0, candidate=Box([0.0], [1.0]))
        assert box.epsilon > 0.5
        with pytest.raises(ValueError):
            clopper_pearson_reach(half_nan, BOX, seed=0)


class TestShapes:
    def test_sampler_must_return_every_draw(self):
        with pytest.raises(ValueError, match='1000'):
            clopper_pearson_verify(lambda x: x, lambda n, rng: rng.uniform(size=(100, 1)), UNSAFE)

    def test_model_must_return_every_output(self):
        with pytest.raises(ValueError, match='one output per input'):
            clopper_pearson_verify(lambda x: x[::2], BOX, lambda y: y[:, 0] > 2)

    @pytest.mark.parametrize('batch_size', [100, 5000])
    def test_scalar_outputs_without_a_second_axis(self, batch_size):
        box = clopper_pearson_reach(lambda x: x[:, 0], BOX, seed=0, batch_size=batch_size)
        assert box.dim == 1

    def test_a_matrix_of_outcomes_is_refused(self):
        with pytest.raises(ValueError, match='vector'):
            certify_violations(np.zeros((1000, 50)))


class TestSeeds:
    def test_a_box_is_not_certified_with_the_draws_that_built_it(self):
        """The bound fails with probability beta at most, also when the box was
        built with the same seed."""
        beta, failures = 0.1, 0
        for seed in range(100):
            kw = dict(seed=seed, n_samples=50, beta=beta, check_oracle=False)
            box = clopper_pearson_reach(lambda x: x, BOX, training_samples=50, **kw)
            true = 1 - np.prod(box.ub - box.lb)
            again = clopper_pearson_reach(lambda x: x, BOX, candidate=Box(box.lb, box.ub), **kw)
            cert = clopper_pearson_verify(
                lambda x: x, BOX, lambda y: np.any((y < box.lb.T) | (y > box.ub.T), axis=1), **kw)
            failures += np.array([true > again.epsilon, true > cert.violation_bound])
        assert np.all(failures <= 20)


class TestTrainMode:
    def test_the_network_is_evaluated_in_eval_mode_and_left_unchanged(self):
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.Dropout(0.5), nn.Linear(4, 1))
        net[2].eval()
        before = {k: v.clone() for k, v in net.state_dict().items()}
        spec = lambda y: y[:, 0] > 0.1                                       # noqa: E731
        cert = clopper_pearson_verify(net, BOX, spec, seed=0)
        clopper_pearson_reach(net, BOX, seed=0)
        assert net.training and net[1].training and not net[2].training
        assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
        assert cert.n_violations == clopper_pearson_verify(net.eval(), BOX, spec, seed=0).n_violations


class TestReporting:
    @pytest.mark.parametrize('n', [1000, 10 ** 6, 10 ** 9])
    def test_the_printed_bound_is_not_below_the_bound(self, n):
        cert = certify_violations(0, n)
        text = cert.get_guarantee_string()
        printed = float(text.split('at most ')[1].split('%')[0]) / 100
        assert cert.violation_bound <= printed <= 1.1 * cert.violation_bound

    def test_the_printed_coverage_is_not_above_the_coverage(self):
        box = ProbabilisticBox([0.0], [1.0], m=10 ** 6, ell=10 ** 6 - 1, epsilon=1.4e-5)
        confidence, coverage = [float(t.split()[-1]) / 100
                                for t in box.get_guarantee_string().split('%')[:2]]
        assert 0.9999 < coverage <= box.coverage and confidence <= box.confidence

    def test_tau_is_a_probability(self):
        with pytest.raises(ValueError, match='tau'):
            certify_violations(900, 1000, tau=5)
        with pytest.raises(ValueError, match='tau'):
            max_violations(1000, 1e-6, 5)


class TestScenario:
    @pytest.mark.parametrize('bad', [np.nan, np.inf])
    @pytest.mark.parametrize('check_oracle', [True, False])
    def test_a_box_needs_finite_outputs(self, bad, check_oracle):
        with pytest.raises(ValueError, match='finite'):
            scenario_reach(lambda x: np.where(x[:, :1] > 0.99, bad, x[:, :1]), BOX, seed=0,
                           check_oracle=check_oracle)

    def test_nan_counts_as_a_violation(self):
        assert not scenario_verify(half_nan, BOX, UNSAFE, seed=0).certified

    def test_a_box_is_not_certified_with_the_draws_that_built_it(self):
        beta, failures = 0.1, 0
        for seed in range(100):
            kw = dict(seed=seed, n_samples=50, beta=beta, check_oracle=False)
            box = scenario_reach(lambda x: x, BOX, **kw)
            again = clopper_pearson_reach(lambda x: x, BOX, candidate=Box(box.lb, box.ub), **kw)
            cert = scenario_verify(
                lambda x: x, BOX, lambda y: np.any((y < box.lb.T) | (y > box.ub.T), axis=1), **kw)
            true = 1 - np.prod(box.ub - box.lb)
            failures += np.array([true > again.epsilon, true > cert.violation_bound])
        assert np.all(failures <= 20)

    def test_scalar_outputs_and_eval_mode(self):
        assert scenario_reach(lambda x: x[:, 0], BOX, seed=0).dim == 1
        net = nn.Sequential(nn.Linear(2, 1), nn.Dropout(0.5))
        scenario_reach(net, BOX, seed=0)
        assert net.training

    def test_tau_is_a_probability(self):
        with pytest.raises(ValueError, match='tau'):
            scenario_max_violations(1000, 1e-6, 5)


class TestSumOfBoxes:
    def test_misses_and_failures_add_up(self):
        """The two outputs can miss their boxes on disjoint events."""
        a = ProbabilisticBox([0.0], [1.0], m=100, ell=98, epsilon=0.05, confidence=0.9)
        b = ProbabilisticBox([0.0], [1.0], m=100, ell=98, epsilon=0.07, confidence=0.95)
        c = a.minkowski_sum(b)
        assert c.epsilon == pytest.approx(0.12) and c.confidence == pytest.approx(0.85)

    def test_also_for_conformal_boxes(self):
        a = ProbabilisticBox([0.0], [1.0], m=8000, ell=7999, epsilon=0.001)
        c = a.minkowski_sum(a)
        assert c.epsilon == pytest.approx(0.002)
        assert c.confidence == pytest.approx(2 * a.confidence - 1)

    def test_nothing_is_claimed_when_the_misses_reach_one(self):
        a = ProbabilisticBox([0.0], [1.0], m=100, ell=50, epsilon=0.6, confidence=0.4)
        c = a.minkowski_sum(a)
        assert c.coverage < 1e-12 and c.confidence == 0
