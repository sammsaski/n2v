"""The scenario guarantees hold on models whose violation probability is known."""
import numpy as np
import pytest

from n2v.probabilistic import scenario_reach, scenario_upper, scenario_verify
from n2v.sets import Box


@pytest.mark.parametrize("v", [.002, .05, .3])
def test_bound_fails_at_most_beta_of_the_time(v):
    k = np.random.default_rng(0).binomial(200, v, size=20000)
    failures = np.mean(scenario_upper(np.arange(201), 200, .1)[k] < v)
    assert failures <= .1


@pytest.mark.parametrize("d,n", [(1, 60), (3, 200), (8, 400)])
def test_reach_set_risk_with_no_held_out_draws(d, n):
    """Uniform outputs: the mass outside the fitted box is known exactly."""
    box = Box(np.zeros(d), np.ones(d))
    bad = 0
    for seed in range(400):
        out = scenario_reach(lambda x: x, box, n_samples=n, beta=.1, seed=seed, check_oracle=False)
        bad += 1 - np.prod(out.ub - out.lb) > out.epsilon
    assert bad / 400 <= .1


def test_reach_set_risk_with_atoms():
    """Clipped outputs put point masses on the faces of the box."""
    bad = 0
    for seed in range(400):
        out = scenario_reach(lambda x: np.clip(x, .02, .9), Box(np.zeros(2), np.ones(2)),
                             n_samples=150, beta=.1, seed=seed, check_oracle=False)
        inside = 1.
        for lo, hi in zip(out.lb.ravel(), out.ub.ravel()):
            inside *= (1. if hi >= np.float32(.9) else hi) - (0. if lo <= np.float32(.02) else lo)
        bad += 1 - inside > out.epsilon
    assert bad / 400 <= .1


def test_certified_rate_is_above_the_true_rate():
    cert = scenario_verify(lambda x: x, Box(np.zeros(1), np.ones(1)), lambda y: y[:, 0] > .97,
                           n_samples=5000, seed=0)
    assert cert.verdict == "SAT" and .05 > cert.epsilon_total > .03
