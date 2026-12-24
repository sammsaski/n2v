"""
Soundness of the Clopper-Pearson certificates: the stated error rate holds.

Exact checks sum the binomial distribution, so they carry no sampling noise.
"""

import numpy as np
import pytest
from scipy.stats import binom

from n2v.probabilistic import clopper_pearson_reach, clopper_pearson_upper, clopper_pearson_verify
from n2v.sets import Box, HalfSpace


@pytest.mark.parametrize("n", [1, 7, 60, 400])
@pytest.mark.parametrize("beta", [0.2, 0.01, 1e-4])
def test_failure_probability_is_at_most_beta(n, beta):
    """Theorem 1: P[V > CP+(k, N, beta)] <= beta for every violation probability V."""
    k = np.arange(n + 1)
    limits = clopper_pearson_upper(k, n, beta)
    # The limits themselves are the worst cases: the failure probability peaks there.
    grid = np.concatenate([np.linspace(0, 1, 501), limits, np.nextafter(limits, 1)])
    for v in grid[grid <= 1]:
        assert binom.pmf(k, n, v)[limits < v].sum() <= beta * (1 + 1e-6)


def test_nested_gap_failure_probability():
    """Theorem 3: the gap count is Bin(N, D), so its bound has the same validity."""
    rng = np.random.default_rng(0)
    n, beta, v_loose, gap = 200, 0.05, 0.03, 0.10
    u = rng.random((4000, n))
    k_loose, k_strict = (u < v_loose).sum(1), (u < v_loose + gap).sum(1)
    fails = clopper_pearson_upper(k_strict - k_loose, n, beta) < gap
    assert fails.mean() <= beta + 3 * np.sqrt(beta * (1 - beta) / 4000)


def test_verify_bound_covers_the_true_rate():
    """A linear map with a known unsafe volume of 0.08."""
    spec, box = HalfSpace([[1.0]], [0.08]), Box(np.zeros(1), np.ones(1))
    fails = [clopper_pearson_verify(lambda x: x, box, spec, n_samples=200, beta=0.1, tau=0.5,
                                    seed=s).violation_bound < 0.08 for s in range(400)]
    assert np.mean(fails) <= 0.1 + 3 * np.sqrt(0.1 * 0.9 / 400)


def test_reach_set_covers_outputs_at_the_stated_rate():
    """For x uniform on [0, 1] the mass outside [lb, ub] is exact."""
    box = Box(np.zeros(1), np.ones(1))
    fails = []
    for s in range(400):
        r = clopper_pearson_reach(lambda x: x, box, n_samples=200, training_samples=30,
                                  beta=0.1, seed=s)
        fails.append(1 - (r.ub.item() - r.lb.item()) > r.epsilon + 1e-6)
    assert np.mean(fails) <= 0.1 + 3 * np.sqrt(0.1 * 0.9 / 400)
