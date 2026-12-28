"""Scenario-approach (wait-and-judge) bounds, certificates and reach sets."""
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.special import comb

import n2v
from n2v.nn import NeuralNetwork
from n2v.probabilistic import clopper_pearson_upper
from n2v.probabilistic.scenario import (
    ScenarioConfig,
    ScenarioReachConfig,
    scenario_max_violations,
    scenario_min_samples,
    scenario_reach,
    scenario_upper,
    scenario_verify,
)
from n2v.sets import Box, HalfSpace, ProbabilisticBox
from n2v.utils.verify_specification import VerificationResult


class TestUpperBound:
    """The root of the wait-and-judge polynomial."""

    @pytest.mark.parametrize("k,n,beta", [(0, 30, .01), (3, 30, .01), (12, 60, 1e-3), (28, 30, .1)])
    def test_solves_the_scenario_equation(self, k, n, beta):
        t = 1 - scenario_upper(k, n, beta)
        i = np.arange(k, n)
        lhs = beta / n * np.sum(comb(i, k) * t ** (i - k))
        assert lhs == pytest.approx(comb(n, k) * t ** (n - k), rel=1e-7)

    @pytest.mark.parametrize("k,percent", [(0, 1.648), (5, 2.893), (16, 4.863), (17, 5.025),
                                           (30, 7.005)])
    def test_published_values(self, k, percent):
        assert 100 * scenario_upper(k, 1000, 1e-6) == pytest.approx(percent, abs=6e-4)

    def test_never_below_clopper_pearson(self):
        for n in (10, 200, 1000):
            k = np.arange(n + 1)
            assert np.all(scenario_upper(k, n, 1e-6) >= clopper_pearson_upper(k, n, 1e-6) - 1e-12)

    def test_monotone_in_k(self):
        bound = scenario_upper(np.arange(500), 500, 1e-6)
        assert np.all(np.diff(bound) >= 0) and np.all(np.diff(bound[bound < 1]) > 0)

    @pytest.mark.parametrize("n", [2, 10, 40])
    @pytest.mark.parametrize("beta", [0.3, 1e-6, 1e-12])
    def test_never_below_the_root_in_exact_arithmetic(self, n, beta):
        for k in range(n):
            t = 1 - Fraction(scenario_upper(k, n, beta))
            left = Fraction(beta) / n * sum(math.comb(i, k) * t ** (i - k) for i in range(k, n))
            assert left >= math.comb(n, k) * t ** (n - k), k

    @pytest.mark.parametrize("n", [1, 2, 10])
    def test_all_support_is_vacuous(self, n):
        assert scenario_upper(n, n, 1e-3) == 1.0

    @pytest.mark.parametrize("n", [10 ** 5, 10 ** 7])
    def test_large_samples_stay_finite(self, n):
        eps = scenario_upper(np.array([0, 100, n // 2, n - 1]), n, 1e-9)
        assert np.all(np.isfinite(eps)) and np.all(eps[1:3] > np.array([100, n // 2]) / n)

    def test_scalar_in_scalar_out(self):
        assert isinstance(scenario_upper(3, 100, .01), float)

    @pytest.mark.parametrize("args", [(-1, 10, .1), (11, 10, .1), (1.5, 10, .1), (0, 0, .1),
                                      (0, 10, 0.), (0, 10, 1.)])
    def test_rejects_invalid_arguments(self, args):
        with pytest.raises(ValueError):
            scenario_upper(*args)


class TestSampleDesign:
    def test_paper_threshold(self):
        assert scenario_max_violations(1000, 1e-6, .05) == 16

    def test_none_when_nothing_certifies(self):
        assert scenario_max_violations(50, 1e-6, .05) is None

    @pytest.mark.parametrize("k", [0, 4])
    def test_min_samples_is_tight(self, k):
        n = scenario_min_samples(.05, 1e-6, k)
        assert scenario_upper(k, n, 1e-6) <= .05 < scenario_upper(k, n - 1, 1e-6)


class TestVerify:
    box = Box(np.zeros(2), np.ones(2))

    def test_bound_uses_the_scenario_limit(self):
        unsafe = HalfSpace(np.array([[-1., 0.]]), np.array([[-.98]]))     # y1 >= 0.98
        result = scenario_verify(lambda x: x, self.box, unsafe, seed=0)
        assert isinstance(result, VerificationResult) and result.verdict == 'SAT'
        assert result.epsilon_total in scenario_upper(np.arange(1, 60), 1000, 1e-6)
        assert (result.delta_total, result.n_samples_used) == (1 - 1e-6, 1000)
        assert result.counterexample_x[0] >= .98
        np.testing.assert_array_equal(result.counterexample_x, result.counterexample_y)

    def test_a_property_without_a_violation(self):
        result = scenario_verify(lambda x: x, self.box, lambda y: y[:, 0] > 2, tau=0.02, seed=0)
        assert (result.verdict, result.counterexample_x) == ('UNSAT', None)
        assert result.epsilon_total == scenario_upper(0, 1000, 1e-6)
        assert scenario_verify(lambda x: x, self.box, lambda y: y[:, 0] > 2, tau=0.01, seed=0).verdict == 'UNKNOWN'

    def test_same_draws_as_clopper_pearson(self):
        spec = (lambda y: y[:, 0] > .97)
        a = scenario_verify(lambda x: x, self.box, spec, seed=3)
        b = n2v.clopper_pearson_verify(lambda x: x, self.box, spec, seed=3)
        np.testing.assert_array_equal(a.counterexample_x, b.counterexample_x)
        k = np.flatnonzero(clopper_pearson_upper(np.arange(1001), 1000, 1e-6) == b.epsilon_total)
        assert k.size == 1 and a.epsilon_total == scenario_upper(int(k[0]), 1000, 1e-6) > b.epsilon_total

    def test_config_and_kwargs_are_exclusive(self):
        with pytest.raises(TypeError):
            scenario_verify(lambda x: x, self.box, lambda y: y[:, 0] > 2, ScenarioConfig(), seed=1)


class TestReach:
    box = Box(-np.ones(2), np.ones(2))

    def test_smallest_box_around_every_draw(self):
        seen = []

        def model(x):
            y = np.stack([x.sum(1), x[:, 0] * x[:, 1]], 1)
            seen.append(y)
            return y
        out = scenario_reach(model, self.box, n_samples=500, check_oracle=False, seed=0)
        y = np.concatenate(seen)
        assert y.shape == (500, 2)
        np.testing.assert_array_equal(out.lb.ravel(), y.min(0))
        np.testing.assert_array_equal(out.ub.ravel(), y.max(0))

    def test_guarantee_comes_from_the_support(self):
        out = scenario_reach(lambda x: x, self.box, n_samples=2000, beta=1e-6, seed=0)
        assert isinstance(out, ProbabilisticBox)
        assert out.m - out.ell == 4                       # one draw on each of the four faces
        assert out.epsilon == scenario_upper(4, 2000, 1e-6)
        assert out.confidence == 1 - 1e-6

    def test_draw_on_two_faces_counts_once(self):
        out = scenario_reach(lambda x: np.repeat(x[:, :1], 3, 1), self.box, n_samples=300, seed=0)
        assert out.m - out.ell == 2

    def test_constant_output_needs_one_support_draw(self):
        out = scenario_reach(lambda x: np.full((len(x), 5), 2.), self.box, n_samples=300, seed=0)
        assert out.m - out.ell == 1

    def test_dispatch_and_exports(self):
        net = NeuralNetwork(nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2)).eval())
        a = net.reach(self.box, method='scenario', n_samples=400, seed=1)
        b = net.reach(self.box, method='scenario',
                      config=ScenarioReachConfig(n_samples=400, seed=1))
        np.testing.assert_array_equal(a.ub, b.ub)
        assert n2v.scenario_reach is scenario_reach and n2v.scenario_verify is scenario_verify
        with pytest.raises(TypeError):
            net.reach(self.box.to_star(), method='scenario')

    def test_too_many_outputs_for_the_sample(self):
        with pytest.raises(ValueError, match="n_samples"):
            scenario_reach(lambda x: np.random.default_rng(0).normal(size=(len(x), 200)),
                           self.box, n_samples=20, check_oracle=False, seed=0)


class LastBits(nn.Module):
    """A sum whose last bits depend on the size of the batch, as those of a matrix product do."""

    def forward(self, x):
        y = x.sum(dim=1, keepdim=True)
        return y if len(x) == 1 else torch.nextafter(y, torch.full_like(y, torch.inf))


class TestOutputsThatChangeWithTheBatch:
    """The review of sammsaski/n2v#100. The box speaks about single inputs, so their outputs must lie in it."""
    model = LastBits().eval()

    def test_a_single_point_is_refused(self):
        x = np.full(3, 0.3)
        with pytest.raises(RuntimeError, match='batch_size=1'):
            scenario_reach(self.model, Box(x, x), seed=0)

    def test_the_ways_out_that_the_error_names(self):
        x = np.full(3, 0.3)
        alone = float(self.model(torch.full((1, 3), 0.3)))
        box = scenario_reach(self.model, Box(x, x), batch_size=1, seed=0)
        assert box.lb.item() == box.ub.item() == alone
        assert scenario_reach(self.model, Box(x, x), check_oracle=False, seed=0).lb.item() != alone

    @pytest.mark.parametrize('seed', range(20))
    def test_an_ordinary_box_is_not_refused(self, seed):
        """The draws that define the faces lie on them, so their last bits say nothing about a fresh draw.
        With 40 draws nearly every run has such a draw among those that are checked."""
        box = scenario_reach(self.model, Box(np.zeros(3), np.ones(3)), n_samples=40, seed=seed)
        assert box.m - box.ell == 2


class TestStatedConfidence:
    def test_survives_affine_map_and_sum(self):
        """The confidence is the stated one, not the beta formula of a conformal box."""
        box = scenario_reach(lambda x: x, Box(np.zeros(2), np.ones(2)), beta=1e-3, seed=0)
        image = box.affine_map(np.eye(2)).minkowski_sum(Box(np.zeros(2), np.ones(2)))
        for b in (box, image):
            assert b.confidence == 1 - 1e-3 and b.epsilon == box.epsilon
        assert box.minkowski_sum(box).confidence == pytest.approx(1 - 2e-3)
