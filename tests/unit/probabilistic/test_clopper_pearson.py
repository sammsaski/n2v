"""
Unit tests for Clopper-Pearson probabilistic verification.

Reference values follow Wooding & Johnson, "Roger? Probabilistic Certificates
for Safety-Critical ATC Speech Recognition" (TMLR 2026): with N = 1000 draws,
beta = 1e-6 and tolerance tau = 0.05, a certificate survives up to 20 violations.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.stats import binom

import n2v
from n2v.nn import NeuralNetwork
from n2v.probabilistic import (
    ClopperPearsonConfig,
    ClopperPearsonReachConfig,
    audited_violation_bound,
    certify_violations,
    clopper_pearson_lower,
    clopper_pearson_reach,
    clopper_pearson_upper,
    clopper_pearson_verify,
    max_violations,
    min_samples,
    nested_violation_bounds,
)
from n2v.sets import Box, HalfSpace, ProbabilisticBox
from n2v.utils.verify_specification import VerificationResult


def _linear(x):
    return x @ np.array([[1.0, 0.0], [0.0, 1.0]])


UNIT = Box(np.zeros(2), np.ones(2))


def _assert_rate(result, rate, n, tol, beta=1e-6):
    """The bound of the result is the one for a share of violating draws within `tol` of `rate`."""
    low, high = (clopper_pearson_upper(int(np.clip(share * n, 0, n)), n, beta) for share in (rate - tol, rate + tol))
    assert result.n_samples_used == n and low <= result.epsilon_total <= high


class TestUpperLimit:

    @pytest.mark.parametrize("k,n,beta", [(0, 10, .1), (3, 50, .01), (20, 1000, 1e-6),
                                          (49, 50, .05), (500, 1000, 1e-3)])
    def test_solves_the_binomial_tail_equation(self, k, n, beta):
        """CP+ is the p with P[Bin(n, p) <= k] = beta."""
        p = clopper_pearson_upper(k, n, beta)
        assert binom.cdf(k, n, p) == pytest.approx(beta, rel=1e-6)

    def test_zero_violations_closed_form(self):
        assert clopper_pearson_upper(0, 1000, 1e-6) == pytest.approx(
            1 - 1e-6 ** (1 / 1000), rel=1e-10)

    def test_all_violations_is_vacuous(self):
        assert clopper_pearson_upper(7, 7, 0.01) == 1.0

    def test_released_campaign_value(self):
        """Published certificate: k = 997 of N = 1000 at beta = 1e-6."""
        assert clopper_pearson_upper(985, 1000, 1e-6) == pytest.approx(0.996883, abs=1e-6)
        assert clopper_pearson_lower(985, 1000, 1e-6) == pytest.approx(0.957969, abs=1e-6)

    def test_monotone_in_k_n_and_beta(self):
        assert np.all(np.diff(clopper_pearson_upper(np.arange(101), 100, 1e-3)) > 0)
        assert clopper_pearson_upper(2, 200, 1e-3) < clopper_pearson_upper(2, 100, 1e-3)
        assert clopper_pearson_upper(2, 100, 1e-2) < clopper_pearson_upper(2, 100, 1e-3)

    def test_lower_limit_by_symmetry(self):
        assert clopper_pearson_lower(0, 50, 0.01) == 0.0
        assert clopper_pearson_lower(8, 50, 0.01) == pytest.approx(
            1 - clopper_pearson_upper(42, 50, 0.01), rel=1e-10)

    @pytest.mark.parametrize("args", [(-1, 10, .1), (11, 10, .1), (0, 0, .1), (0, 10, 0.),
                                      (0, 10, 1.), (0.5, 10, .1)])
    def test_rejects_invalid_arguments(self, args):
        with pytest.raises(ValueError):
            clopper_pearson_upper(*args)

    def test_scalar_in_scalar_out(self):
        assert isinstance(clopper_pearson_upper(1, 10, 0.1), float)
        assert clopper_pearson_upper([0, 1], 10, 0.1).shape == (2,)


class TestSampleDesign:

    def test_paper_threshold(self):
        assert max_violations(1000, 1e-6, 0.05) == 20

    @pytest.mark.parametrize("n,beta,tau", [(200, 1e-3, .1), (1000, 1e-6, .05), (37, .05, .3)])
    def test_threshold_is_the_last_that_certifies(self, n, beta, tau):
        k = max_violations(n, beta, tau)
        assert clopper_pearson_upper(k, n, beta) <= tau < clopper_pearson_upper(k + 1, n, beta)

    def test_threshold_none_when_even_zero_violations_fail(self):
        assert max_violations(100, 1e-6, 0.05) is None

    @pytest.mark.parametrize("k", [0, 1, 20])
    def test_min_samples_is_tight(self, k):
        n = min_samples(0.05, 1e-6, k)
        assert clopper_pearson_upper(k, n, 1e-6) <= 0.05
        assert n == k + 1 or clopper_pearson_upper(k, n - 1, 1e-6) > 0.05

    def test_min_samples_zero_violations_closed_form(self):
        assert min_samples(0.05, 1e-6) == int(np.ceil(np.log(1e-6) / np.log(0.95)))


class TestCertificate:

    def test_from_indicator_vector(self):
        g = np.zeros(1000, dtype=bool)
        g[:20] = True
        c = certify_violations(g, beta=1e-6, tau=0.05)
        assert (c.n_violations, c.n_samples, c.certified) == (20, 1000, True)
        assert c.empirical_rate == 0.02
        assert c.confidence == 1 - 1e-6
        g[20] = True
        assert not certify_violations(g, beta=1e-6, tau=0.05).certified

    def test_from_counts(self):
        assert certify_violations(3, 100, beta=.01).violation_bound == \
            clopper_pearson_upper(3, 100, .01)

    @pytest.mark.parametrize('n', [100.5, np.nan, np.inf])
    def test_count_of_draws_must_be_whole(self, n):
        with pytest.raises(ValueError, match='n must be'):
            certify_violations(2, n=n, beta=0.1)

    def test_guarantee_string(self):
        s = certify_violations(0, 1000, beta=1e-6, tau=.05).get_guarantee_string()
        assert "0 of 1000" in s and "1.38%" in s

    def test_nested_specifications(self):
        """Theorem 3: k_strict - k_loose is the count for the gap."""
        b = nested_violation_bounds(k_strict=30, k_loose=4, n=1000, beta=1e-6)
        assert b.loose == clopper_pearson_upper(4, 1000, 1e-6)
        assert b.gap == clopper_pearson_upper(26, 1000, 1e-6)
        assert b.confidence == pytest.approx(1 - 2e-6)
        with pytest.raises(ValueError, match="nested"):
            nested_violation_bounds(k_strict=3, k_loose=4, n=10, beta=.1)

    def test_audited_bound(self):
        """Theorem 4: V* <= CP+(k_sem) + rho_FP * CP+(d)."""
        b = nested_violation_bounds(30, 4, 1000, 1e-6)
        assert audited_violation_bound(30, 4, 1000, 1e-6, rho_fp=0.1) == \
            pytest.approx(b.loose + 0.1 * b.gap)
        assert audited_violation_bound(30, 4, 1000, 1e-6, rho_fp=0.0) == b.loose


class TestVerify:

    def test_safe_halfspace(self):
        r = clopper_pearson_verify(_linear, UNIT, HalfSpace([[-1., -1.]], [-3.]), seed=0)
        assert isinstance(r, VerificationResult)
        assert (r.verdict, r.counterexample_x, r.counterexample_y) == ('UNSAT', None, None)
        assert r.epsilon_total == clopper_pearson_upper(0, 1000, 1e-6)
        assert (r.delta_total, r.n_samples_used) == (1 - 1e-6, 1000)
        assert r.total_time_s > 0

    def test_too_few_draws_leave_it_open(self):
        r = clopper_pearson_verify(_linear, UNIT, HalfSpace([[-1., -1.]], [-3.]), n_samples=100, seed=0)
        assert r.verdict == 'UNKNOWN' and r.epsilon_total == clopper_pearson_upper(0, 100, 1e-6) > 0.05

    def test_counterexample_is_a_real_violation(self):
        spec = HalfSpace([[-1., -1.]], [-1.])                # unsafe: y1 + y2 >= 1
        r = clopper_pearson_verify(_linear, UNIT, spec, seed=0)
        assert r.verdict == 'SAT'
        _assert_rate(r, 0.5, 1000, 0.06)
        np.testing.assert_array_equal(r.counterexample_y, _linear(r.counterexample_x[None])[0])
        assert spec.contains(r.counterexample_y)
        assert np.all((r.counterexample_x >= 0) & (r.counterexample_x <= 1))

    def test_a_violation_within_the_tolerance_is_still_a_counterexample(self):
        """The verdict is about the property, and epsilon_total says how rare its violations are."""
        r = clopper_pearson_verify(_linear, UNIT, lambda y: y[:, 0] > 0.99, n_samples=5000, tau=0.05, seed=0)
        assert r.verdict == 'SAT' and r.counterexample_x[0] > 0.99 and r.epsilon_total <= 0.05

    def test_a_border_output_of_a_strict_row_is_no_counterexample(self):
        def rounded(x):
            return np.round(x)
        strict = HalfSpace([[1., 0.]], [0.], strict=[True])
        assert clopper_pearson_verify(rounded, UNIT, strict, seed=0).verdict != 'SAT'
        assert clopper_pearson_verify(rounded, UNIT, HalfSpace([[1., 0.]], [0.]), seed=0).verdict == 'SAT'

    @pytest.mark.parametrize("spec", [HalfSpace([[1., 0.]], [-1.]), lambda y: y[:, 0] <= -1.], ids=["set", "function"])
    def test_a_violation_that_the_input_alone_does_not_show_is_no_counterexample(self, spec):
        """It still counts toward the bound, so the answer is neither SAT nor UNSAT."""
        def shifted(x):
            return x - 5.0 * (len(x) > 1)
        r = clopper_pearson_verify(shifted, UNIT, spec, seed=0, check_oracle=False)
        assert (r.verdict, r.counterexample_x, r.epsilon_total) == ('UNKNOWN', None, 1.0)

    def test_the_search_goes_on_after_a_draw_that_is_not_confirmed(self):
        def shifted(x):
            return np.where((len(x) > 1) & (x < 0.5), x + 5.0, x)
        r = clopper_pearson_verify(shifted, UNIT, lambda y: y[:, 0] > 0.8, seed=0, check_oracle=False)
        assert r.verdict == 'SAT' and r.counterexample_x[0] > 0.8

    def test_an_undefined_output_counts_but_is_no_counterexample(self):
        """NaN lies in no unsafe set, and a function of the outputs decides for itself."""
        def undefined(x):
            return np.full_like(x, np.nan)
        r = clopper_pearson_verify(undefined, UNIT, HalfSpace([[1., 0.]], [-1.]), seed=0)
        assert (r.verdict, r.epsilon_total) == ('UNKNOWN', 1.0)
        r = clopper_pearson_verify(undefined, UNIT, lambda y: np.isnan(y[:, 0]), seed=0)
        assert r.verdict == 'SAT' and np.isnan(r.counterexample_y).all()

    def test_or_and_and_of_groups(self):
        low, high = HalfSpace([[1., 0.]], [.1]), HalfSpace([[-1., 0.]], [-.9])
        n = 4000
        either = clopper_pearson_verify(_linear, UNIT, [low, high], n_samples=n, seed=1)
        _assert_rate(either, .2, n, .03)
        right = HalfSpace([[0., 1.]], [.5])
        both = clopper_pearson_verify(
            _linear, UNIT, [{'Hg': [low, high]}, {'Hg': right}], n_samples=n, seed=1)
        _assert_rate(both, .1, n, .03)

    def test_callable_specification(self):
        """Any indicator of the output works, e.g. 'the predicted label changed'."""
        c = clopper_pearson_verify(_linear, UNIT, lambda y: y.argmax(1) != 0,
                                   n_samples=4000, seed=2)
        _assert_rate(c, .5, 4000, .04)

    def test_custom_sampler(self):
        def sampler(n, rng):
            return rng.normal(0.0, 1e-3, size=(n, 2))
        r = clopper_pearson_verify(_linear, sampler, HalfSpace([[-1., 0.]], [-.5]), seed=0)
        assert r.verdict == 'UNSAT' and r.epsilon_total == clopper_pearson_upper(0, 1000, 1e-6)

    def test_module_is_wrapped_and_seed_reproduces(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
        spec = HalfSpace([[1., -1.]], [0.])
        a = clopper_pearson_verify(model, UNIT, spec, seed=5)
        b = clopper_pearson_verify(model, UNIT, spec, config=ClopperPearsonConfig(seed=5))
        assert a.epsilon_total == b.epsilon_total and a.verdict == b.verdict

    def test_seed_does_not_touch_the_global_rng(self):
        np.random.seed(3)
        expected = np.random.rand()
        np.random.seed(3)
        clopper_pearson_verify(_linear, UNIT, HalfSpace([[1., 0.]], [.1]), seed=5)
        assert np.random.rand() == expected

    def test_batch_dependent_oracle_is_rejected(self):
        """Binomial counts need an oracle that is a function of the draw alone."""
        def leaky(x):
            return x - x.mean(axis=0, keepdims=True)
        with pytest.raises(RuntimeError, match="function of the draw"):
            clopper_pearson_verify(leaky, UNIT, HalfSpace([[1., 0.]], [0.]), seed=0)
        clopper_pearson_verify(leaky, UNIT, HalfSpace([[1., 0.]], [0.]), seed=0,
                               check_oracle=False)

    def test_config_and_kwargs_are_exclusive(self):
        with pytest.raises(TypeError):
            clopper_pearson_verify(_linear, UNIT, HalfSpace([[1., 0.]], [0.]),
                                   config=ClopperPearsonConfig(), n_samples=10)

    @pytest.mark.parametrize("kw", [dict(n_samples=0), dict(beta=0.), dict(tau=1.5),
                                    dict(batch_size=0)])
    def test_config_validation(self, kw):
        with pytest.raises(ValueError):
            ClopperPearsonConfig(**kw)


class TestReach:

    def test_guarantee_is_the_conformal_triple(self):
        """CP+ is the <epsilon, ell, m> guarantee with ell = m - k at confidence 1 - beta."""
        r = clopper_pearson_reach(_linear, UNIT, n_samples=2000, beta=1e-4,
                                  training_samples=50, seed=0)
        assert isinstance(r, ProbabilisticBox)
        k = r.m - r.ell
        assert k > 0
        assert r.epsilon == clopper_pearson_upper(k, 2000, 1e-4)
        assert r.confidence == pytest.approx(1 - 1e-4, abs=1e-9)

    def test_user_supplied_candidate_box(self):
        cand = Box(np.full(2, -1.), np.full(2, 2.))
        r = clopper_pearson_reach(_linear, UNIT, candidate=cand, n_samples=1000,
                                  beta=1e-6, seed=0)
        np.testing.assert_array_equal(r.lb, cand.lb)
        np.testing.assert_array_equal(r.ub, cand.ub)
        assert r.ell == r.m == 1000
        assert r.epsilon == pytest.approx(1 - 1e-6 ** 1e-3)

    def test_vacuous_candidate_raises(self):
        with pytest.raises(ValueError, match="every"):
            clopper_pearson_reach(_linear, UNIT, candidate=Box(np.full(2, 5.), np.full(2, 6.)))

    def test_margin_inflates_the_candidate(self):
        kw = dict(n_samples=200, training_samples=50, seed=0)
        a = clopper_pearson_reach(_linear, UNIT, margin=0.0, **kw)
        b = clopper_pearson_reach(_linear, UNIT, margin=0.1, **kw)
        np.testing.assert_allclose(b.ub - b.lb, 1.2 * (a.ub - a.lb))

    def test_reach_dispatch(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
        net = NeuralNetwork(model)
        a = net.reach(UNIT, method='clopper_pearson', n_samples=500, seed=1)
        b = clopper_pearson_reach(model, UNIT, ClopperPearsonReachConfig(n_samples=500, seed=1))
        np.testing.assert_array_equal(a.lb, b.lb)
        assert (a.ell, a.epsilon) == (b.ell, b.epsilon)
        with pytest.raises(TypeError, match="Box"):
            net.reach(UNIT.to_star(), method='clopper_pearson')

    def test_result_works_with_verify_specification(self):
        from n2v.utils.verify_specification import verify_specification
        r = clopper_pearson_reach(_linear, UNIT, seed=0)
        assert verify_specification([r], HalfSpace([[-1., 0.]], [-3.])).verdict == 'UNSAT'

    def test_top_level_exports(self):
        assert n2v.clopper_pearson_reach is clopper_pearson_reach
        assert n2v.clopper_pearson_verify is clopper_pearson_verify
