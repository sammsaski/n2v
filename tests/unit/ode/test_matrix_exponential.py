"""The enclosure of a matrix exponential, checked against mpmath.

The entry-wise radius is what makes the sets of a continuous plant hold the
true states. A radius that forgets the truncation of the series, the scaling
or a rounded product lets the exact exponential fall outside.
"""

import mpmath
import numpy as np
import pytest

from n2v.reachability.ode.matrix_exponential import exponential


def _exact(M, numerator, denominator):
    """exp(M * numerator / denominator) with 60 digits."""
    with mpmath.workdps(60):
        t = mpmath.mpf(numerator) / denominator
        return mpmath.expm(mpmath.matrix(M.tolist()) * t, method="taylor")


def _assert_encloses(M, numerator, denominator):
    mid, rad = exponential(M, numerator, denominator)
    exact = _exact(M, numerator, denominator)
    with mpmath.workdps(60):
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                gap = abs(exact[i, j] - mpmath.mpf(float(mid[i, j])))
                assert gap <= mpmath.mpf(float(rad[i, j])), (i, j, float(gap), rad[i, j])
    return mid, rad


CASES = {
    "zero": np.zeros((2, 2)),
    "nilpotent": np.array([[0.0, 1.0], [0.0, 0.0]]),
    "rotation": np.array([[0.0, 1.0], [-1.0, 0.0]]),
    "defective": np.array([[-1.0, 1.0], [0.0, -1.0]]),
    "stiff": np.array([[-1000.0, 1.0], [0.0, -0.1]]),
    "growing": np.array([[3.0, 1.0], [2.0, 4.0]]),
    "random": np.random.default_rng(0).normal(size=(6, 6)),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("numerator, denominator", [(0.1, 1), (0.1, 3), (2.0, 1)])
def test_the_exact_exponential_lies_in_the_enclosure(name, numerator, denominator):
    _assert_encloses(CASES[name], numerator, denominator)


@pytest.mark.parametrize("name", ["rotation", "defective", "random"])
def test_the_radius_is_of_the_size_of_rounding(name):
    """An enclosure with a radius of the size of the sets proves nothing."""
    mid, rad = exponential(CASES[name], 0.1, 1)
    assert np.max(rad) < 1e-13 * max(1.0, np.max(np.abs(mid)))


def test_zero_gives_the_identity_exactly():
    mid, rad = exponential(np.zeros((3, 3)), 1.0, 1)
    assert np.array_equal(mid, np.eye(3))
    assert np.max(rad) < 1e-15


def test_an_overflow_is_refused():
    """exp(1000) is no float64 number: the enclosure must not come out as NaN."""
    with pytest.raises(ValueError, match="overflow"):
        exponential(np.array([[1000.0]]), 1.0, 1)
