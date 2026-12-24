"""The scales of the conformal box come from samples apart from the calibration set.

Coverage follows from exchangeable scores: the score of a new output has to be
computed as the calibration scores are. A scale that reads the calibration
errors breaks this, so conformal_reach takes the scales from the training
errors (Hashemi et al., NeurIPS 2025, below equation 6), and for the clipping
block, whose training errors are zero, from a draw of its own.
"""

import numpy as np
import pytest

from n2v.probabilistic import ConformalReachConfig, conformal_reach
from n2v.probabilistic.conformal import compute_normalization, conformal_inference
from n2v.sets import Box


def _recorded(monkeypatch):
    """Every call of conformal_inference made by conformal_reach, as (training errors, calibration errors)."""
    import n2v.probabilistic.conformal_reach  # noqa: F401
    import sys
    module, calls = sys.modules["n2v.probabilistic.conformal_reach"], []

    def record(training_errors, calibration_errors, **options):
        calls.append((training_errors.copy(), calibration_errors.copy()))
        return conformal_inference(training_errors, calibration_errors, **options)

    monkeypatch.setattr(module, "conformal_inference", record)
    return calls


def _drawn(calls_of_model):
    """A model y = (x, 100 x) that notes the number of inputs of each call."""
    def model(x):
        calls_of_model.append(len(x))
        return np.column_stack([x[:, 0], 100.0 * x[:, 0]])
    return model


def test_a_large_calibration_error_does_not_change_the_scales():
    training = np.array([[1.0, -4.0], [-2.0, 0.5]])
    tau = compute_normalization(training)
    assert tau.tolist() == [2.0, 4.0]
    calibration = np.array([[1.0, 1.0], [2.0, 2.0], [6.0, 1.0]])
    # The scores are 1/2, 1 and 3. With the scale 6 of the calibration set, the third would be 1.
    g = conformal_inference(training, calibration, m=3, ell=3, epsilon=0.5)
    assert g.threshold == 3.0
    assert g.inflation.tolist() == [6.0, 12.0]


def test_the_scales_take_no_calibration_errors():
    with pytest.raises(TypeError):
        compute_normalization(np.ones((2, 2)), np.ones((3, 2)))


def test_the_clipping_block_draws_samples_for_its_scales(monkeypatch):
    errors, drawn = _recorded(monkeypatch), []
    conformal_reach(_drawn(drawn), Box(np.zeros(1), np.ones(1)), m=40, training_samples=5, scale_samples=30,
                    epsilon=0.1, batch_size=1000, seed=0)
    assert drawn == [5, 30, 40]
    (scale_errors, calibration_errors), = errors
    assert scale_errors.shape == (30, 2) and calibration_errors.shape == (40, 2)
    # Points past the 5 training outputs have an error, 100 times larger in the second output.
    assert 0 < np.abs(scale_errors[:, 0]).max() < 1
    assert np.abs(scale_errors[:, 1]).max() == pytest.approx(100 * np.abs(scale_errors[:, 0]).max(), rel=1e-4)


def test_the_naive_surrogate_takes_its_scales_from_the_training_samples(monkeypatch):
    errors, drawn = _recorded(monkeypatch), []
    conformal_reach(_drawn(drawn), Box(np.zeros(1), np.ones(1)), m=40, training_samples=5, surrogate="naive",
                    epsilon=0.1, batch_size=1000, seed=0)
    assert drawn == [5, 40]
    assert errors[0][0].shape == (5, 2)


def test_scale_samples_has_a_default_and_a_least_value():
    assert ConformalReachConfig(m=100).scale_samples == 10
    assert ConformalReachConfig(m=2).scale_samples == 1
    with pytest.raises(ValueError, match="scale_samples"):
        ConformalReachConfig(m=100, scale_samples=0)
