"""
Conformal inference primitives for probabilistic verification.

This module implements the core conformal inference computations:
- Nonconformity score calculation
- Threshold selection
- Guarantee computation
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ConformalGuarantee:
    """
    Probabilistic guarantee parameters and values.

    Attributes:
        m: Calibration set size
        ell: Rank parameter
        epsilon: Miscoverage level
        coverage: δ₁ = 1 - ε
        confidence: δ₂ = 1 - betacdf_{1-ε}(ℓ, m+1-ℓ)
        threshold: R_ℓ value used for inflation
        inflation: Per-dimension inflation σ = τ * R_ℓ
    """
    m: int
    ell: int
    epsilon: float
    coverage: float
    confidence: float
    threshold: float
    inflation: np.ndarray


def compute_confidence(m: int, ell: int, epsilon: float) -> float:
    """
    Compute confidence level δ₂ for given parameters.

    δ₂ = 1 - betacdf_{1-ε}(ℓ, m+1-ℓ)

    Args:
        m: Calibration set size
        ell: Rank parameter (1-indexed, typically m-1 or m)
        epsilon: Miscoverage level

    Returns:
        Confidence level δ₂

    Example:
        >>> compute_confidence(m=8000, ell=7999, epsilon=0.001)
        0.9970...
    """
    from scipy.stats import beta  # here, because it takes long to load
    return 1 - beta.cdf(1 - epsilon, ell, m + 1 - ell)


def compute_normalization(
    training_errors: np.ndarray,
    *,
    tau_star_factor: float = 1e-5
) -> np.ndarray:
    """
    Compute per-dimension normalization factors τ.

    As Hashemi et al. (NeurIPS 2025) define them below equation (6)::

        τ[k] = max(τ*, max_{j ∈ train} |err[j, k]|)
        τ* = τ_star_factor * mean(|training_errors|)

    The errors must come from samples apart from the calibration set. The
    confidence of the box rests on the score of a new output being
    exchangeable with the calibration scores. With a scale that reads the
    calibration errors, no calibration score exceeds 1, but the score of a
    new output can.

    Any τ > 0 from such samples gives a valid box. A τ that follows the size
    of the errors in each output gives a tight one, so a surrogate whose
    training errors are zero (the clipping block) needs samples of its own
    for them.

    Args:
        training_errors: Array of shape (t, n) where t is number of
                         samples and n is output dimension
        tau_star_factor: Factor for computing τ* (default: 1e-5)

    Returns:
        Normalization vector τ of shape (n,)
    """
    if training_errors.size == 0:
        raise ValueError("training_errors cannot be empty")

    if training_errors.ndim == 1:
        training_errors = training_errors.reshape(1, -1)

    tau_star = max(tau_star_factor * np.mean(np.abs(training_errors)), 1e-10)
    return np.maximum(tau_star, np.max(np.abs(training_errors), axis=0))


def compute_nonconformity_scores(
    prediction_errors: np.ndarray,
    tau: np.ndarray,
    center: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Compute nonconformity scores for calibration samples.

    `R_i = max_k(|q_i[k] - c[k]| / τ[k])`

    Args:
        prediction_errors: Array of shape (m, n) where m is number of
                          calibration samples and n is output dimension
        tau: Normalization vector of shape (n,)
        center: Center vector of shape (n,). If None, uses zero.

    Returns:
        Nonconformity scores of shape (m,)
    """
    if prediction_errors.ndim == 1:
        prediction_errors = prediction_errors.reshape(1, -1)

    m, n = prediction_errors.shape

    if center is None:
        center = np.zeros(n)

    # Compute |q_i[k] - c[k]| / τ[k] for all i, k
    centered_errors = np.abs(prediction_errors - center)  # Shape: (m, n)
    normalized_errors = centered_errors / tau  # Shape: (m, n)

    # R_i = max over k
    scores = np.max(normalized_errors, axis=1)  # Shape: (m,)

    return scores


def compute_threshold(
    scores: np.ndarray,
    ell: int
) -> float:
    """
    Select the ℓ-th smallest nonconformity score as threshold.

    Args:
        scores: Nonconformity scores of shape (m,)
        ell: Rank parameter (1-indexed). ell=m means largest score.

    Returns:
        R_ℓ threshold value
    """
    sorted_scores = np.sort(scores)
    # ell is 1-indexed, so ell-1 gives the ℓ-th smallest
    return sorted_scores[ell - 1]


def compute_inflation(
    tau: np.ndarray,
    threshold: float
) -> np.ndarray:
    """
    Compute per-dimension inflation.

    σ[k] = τ[k] * R_ℓ

    Args:
        tau: Normalization vector of shape (n,)
        threshold: R_ℓ threshold value

    Returns:
        Inflation vector σ of shape (n,)
    """
    return tau * threshold


def conformal_inference(
    training_errors: np.ndarray,
    calibration_errors: np.ndarray,
    m: int,
    ell: int,
    epsilon: float
) -> ConformalGuarantee:
    """
    Complete conformal inference computation.

    Given training and calibration prediction errors, computes the
    inflation required for the ⟨ε, ℓ, m⟩ guarantee.

    Args:
        training_errors: Prediction errors that give the scales, shape
            (t, n), from samples apart from the calibration set
        calibration_errors: Calibration set prediction errors, shape (m, n)
        m: Calibration set size (should match calibration_errors.shape[0])
        ell: Rank parameter
        epsilon: Miscoverage level

    Returns:
        ConformalGuarantee with all computed values

    Example:
        >>> training_errors = compute_errors(training_outputs, surrogate_predictions)
        >>> calib_errors = compute_errors(calib_outputs, surrogate_predictions)
        >>> guarantee = conformal_inference(
        ...     training_errors, calib_errors,
        ...     m=8000, ell=7999, epsilon=0.001
        ... )
        >>> print(f"Confidence: {guarantee.confidence:.4f}")
        >>> bounds = surrogate_bounds +/- guarantee.inflation
    """
    # Ensure 2D arrays
    if training_errors.ndim == 1:
        training_errors = training_errors.reshape(1, -1)
    if calibration_errors.ndim == 1:
        calibration_errors = calibration_errors.reshape(1, -1)

    # Validate inputs
    if calibration_errors.shape[0] != m:
        raise ValueError(
            f"calibration_errors has {calibration_errors.shape[0]} samples, expected m={m}"
        )
    if ell < 1 or ell > m:
        raise ValueError(f"ell must be in [1, m], got ell={ell}, m={m}")
    if not 0 < epsilon < 1:
        raise ValueError(f"epsilon must be in (0, 1), got {epsilon}")

    # Step 1: Compute normalization, without the calibration errors
    tau = compute_normalization(training_errors)

    # Step 2: Compute nonconformity scores
    scores = compute_nonconformity_scores(calibration_errors, tau)

    # Step 3: Select threshold
    threshold = compute_threshold(scores, ell)

    # Step 4: Compute inflation
    inflation = compute_inflation(tau, threshold)
    # A rounded division may accept even the next representable residual.
    # Only then widen, using the successor of the threshold and an outward
    # product. Otherwise monotonicity already proves the original bound.
    if np.any(np.nextafter(inflation, np.inf) / tau <= threshold):
        inflation = np.nextafter(compute_inflation(tau, np.nextafter(threshold, np.inf)), np.inf)

    # Step 5: Compute guarantee
    coverage = 1 - epsilon
    confidence = compute_confidence(m, ell, epsilon)

    return ConformalGuarantee(
        m=m,
        ell=ell,
        epsilon=epsilon,
        coverage=coverage,
        confidence=confidence,
        threshold=threshold,
        inflation=inflation
    )
