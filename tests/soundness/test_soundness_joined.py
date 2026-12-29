"""
Soundness of the joined bounds: they contain the true share at the stated rate.

The first check sums the binomial distribution, so it carries no sampling noise.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.stats import binom

import n2v
from n2v.probabilistic import certify_verdicts
from n2v.sets import HalfSpace
from n2v.specs import Spec


@pytest.mark.parametrize("n, beta", [(1, 0.2), (7, 0.01), (60, 0.2), (60, 1e-4)])
def test_both_bounds_together_fail_with_probability_at_most_beta(n, beta):
    """The worst case is a verifier that decides every draw. Undecided draws only widen the range."""
    bounds = [certify_verdicts(['SAT'] * m + ['UNSAT'] * (n - m), beta=beta) for m in range(n + 1)]
    lower, upper = np.array([b.lower for b in bounds]), np.array([b.upper for b in bounds])
    ends = np.concatenate([lower, upper])
    grid = np.concatenate([np.linspace(0, 1, 501), np.nextafter(ends, 0), ends, np.nextafter(ends, 1)])
    for share in grid[(grid >= 0) & (grid <= 1)]:
        missed = (share < lower) | (share > upper)
        assert binom.pmf(np.arange(n + 1), n, share)[missed].sum() <= beta * (1 + 1e-6)


def test_undecided_draws_never_narrow_the_range():
    n = 30
    for m in range(n + 1):
        whole = certify_verdicts(['SAT'] * m + ['UNSAT'] * (n - m))
        for lost_sat in range(0, m + 1, 5):
            for lost_unsat in range(0, n - m + 1, 5):
                part = certify_verdicts(['SAT'] * (m - lost_sat) + ['UNSAT'] * (n - m - lost_unsat)
                                        + ['UNKNOWN'] * (lost_sat + lost_unsat))
                assert part.lower <= whole.lower and whole.upper <= part.upper


def test_the_range_holds_a_share_that_is_known():
    """y = max(x, 0) for x uniform in [0, 1], changed by at most 0.05, is unsafe from 0.75 on: a share of 0.3."""
    net = nn.Sequential(nn.Linear(1, 1), nn.ReLU()).double().eval()
    with torch.no_grad():
        net[0].weight.fill_(1.0)
        net[0].bias.zero_()
    unsafe, runs, missed = HalfSpace([[-1.0]], [-0.75]), 25, 0
    search = n2v.FalsifyConfig(method='random', n_samples=20)
    for seed in range(runs):
        draws = np.random.default_rng(seed).uniform(0, 1, 20)
        result = n2v.verify_samples(draws, lambda x: (net, Spec.from_box([x - 0.05], [x + 0.05], unsafe)),
                                    methods=(search, 'approx'), beta=0.1)
        broken = int((draws >= 0.7).sum())
        assert 0 < result.n_broken <= broken <= result.n_samples - result.n_proved < result.n_samples
        missed += not result.lower <= 0.3 <= result.upper
    assert missed <= binom.ppf(0.999, runs, 0.1)
