"""Whole counts must be independent of their NumPy storage type."""
import numpy as np
import pytest

from n2v.probabilistic import certify_violations


@pytest.mark.parametrize("n", [2051, 65521])
def test_exact_zero_does_not_change_the_sample_size(n):
    expected = certify_violations(0, n, tau=0.006711)
    actual = certify_violations(np.float16(0), n, tau=0.006711)
    assert actual.violation_bound == expected.violation_bound
    assert actual.certified == expected.certified
