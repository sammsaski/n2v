"""Tests for compute_normalization: the scales of Hashemi et al. (NeurIPS 2025, below eq. 6).

τ_k is the largest error in output k over the training samples, at least τ*.
That the scales read no calibration sample is tested in test_conformal_scales.py,
and the coverage of the box in tests/contracts/test_probabilistic_contract.py
(``test_conformal_box_misses_no_more_often_than_it_states``).
"""
import numpy as np
import pytest

from n2v.probabilistic.conformal import (
    compute_normalization,
    compute_nonconformity_scores,
    compute_threshold,
    compute_inflation,
)


def test_tau_respects_tau_star_floor():
    """If every error is zero, τ_k = τ* per dim (no zero-div)."""
    assert compute_normalization(np.zeros((10, 2))).tolist() == [1e-10, 1e-10]


def test_worked_example_2d():
    """Scales, scores, threshold and inflation by hand.

        scale errors [[1, 0.1], [-0.25, 0.05]]              τ = [1, 0.1]
        calibration errors [[1, 0.2], [0.5, 0.05], [0.3, 0.02]]
        scores 2, 0.5, 0.3 (the first is above 1)
        ell = 2: threshold 0.5, inflation [0.5, 0.05], per output
        ell = 3: threshold 2, inflation [2, 0.2]
    """
    tau = compute_normalization(np.array([[1.0, 0.10], [-0.25, 0.05]]))
    np.testing.assert_allclose(tau, [1.0, 0.10], rtol=1e-12)
    scores = compute_nonconformity_scores(np.array([[1.0, 0.20], [0.5, 0.05], [0.3, 0.02]]), tau)
    np.testing.assert_allclose(scores, [2.0, 0.5, 0.3], rtol=1e-12)
    for ell, expected in ((2, [0.5, 0.05]), (3, [2.0, 0.2])):
        inflation = compute_inflation(tau, compute_threshold(scores, ell=ell))
        np.testing.assert_allclose(inflation, expected, rtol=1e-12)


@pytest.mark.parametrize("factor, expected", [
    (0.5, [6.0, 1.015625]),
    (None, [6.0, 0.0625]),
], ids=["factor-binds", "default-factor"])
def test_floor_is_the_factor_times_the_mean_absolute_training_error(
        factor, expected):
    """tau* = tau_star_factor * mean |training error| and tau = max(tau*,
    per-output maxima), by hand: the mean absolute training error is 2.03125,
    so with the factor 0.5 the floor 1.015625 binds in output 1 (whose
    largest error is 0.0625) and not in output 0 (6); with the default factor
    1e-5 it binds nowhere. Dyadic data: exact. Catches a factor that is
    ignored or replaced, a floor taken from the largest instead of the mean
    error, and a floor that is not applied."""
    train_err = np.array([[2.0, -0.0625], [-6.0, 0.0625]])
    options = {} if factor is None else {"tau_star_factor": factor}
    assert compute_normalization(train_err, **options).tolist() == expected
