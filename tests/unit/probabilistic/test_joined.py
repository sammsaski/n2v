"""Unit tests of `certify_verdicts`: the bounds from a list of verdicts."""

import numpy as np
import pytest

from n2v.probabilistic import certify_verdicts, clopper_pearson_lower, clopper_pearson_upper


def _verdicts(proved, broken, undecided):
    return ['UNSAT'] * proved + ['SAT'] * broken + ['UNKNOWN'] * undecided


def test_each_bound_gets_half_of_the_failure_probability():
    """240 draws, 219 with a proof and 7 with a counterexample: 0.567 % to 16.290 %."""
    c = certify_verdicts(_verdicts(219, 7, 14), beta=0.001)
    assert (c.n_samples, c.n_proved, c.n_broken, c.n_open) == (240, 219, 7, 14)
    assert c.lower == clopper_pearson_lower(7, 240, 0.0005) == pytest.approx(0.00567, abs=5e-6)
    assert c.upper == clopper_pearson_upper(21, 240, 0.0005) == pytest.approx(0.16290, abs=5e-6)
    assert c.confidence == 0.999


def test_the_order_of_the_verdicts_does_not_matter():
    verdicts = _verdicts(30, 2, 5)
    shuffled = np.random.default_rng(0).permutation(verdicts)
    assert certify_verdicts(shuffled) == certify_verdicts(verdicts)


@pytest.mark.parametrize("verdicts, lower, upper", [
    (_verdicts(0, 0, 50), 0.0, 1.0),        # nothing decided, nothing claimed
    (_verdicts(0, 50, 0), None, 1.0),
    (_verdicts(50, 0, 0), 0.0, None),
])
def test_the_ends_of_the_range(verdicts, lower, upper):
    c = certify_verdicts(verdicts, beta=0.01)
    assert 0.0 <= c.lower < c.upper <= 1.0
    assert lower is None or c.lower == lower
    assert upper is None or c.upper == upper


def test_the_sentence_never_states_more_than_was_shown():
    text = str(certify_verdicts(_verdicts(219, 7, 14), beta=0.001))
    # 0.56701 % is rounded down and 16.28990 % is rounded up.
    assert "between 0.56% and 16.29%" in text and "1 - 0.001" in text
    assert "219 of 240" in text and "7" in text and "14" in text


@pytest.mark.parametrize("verdicts", [[], ['UNSAT', 'timeout'], ['UNSAT', 'unsat'], ['UNSAT', None], 'UNSAT'])
def test_a_list_that_is_no_list_of_verdicts_is_refused(verdicts):
    with pytest.raises(ValueError, match="verdict"):
        certify_verdicts(verdicts)


@pytest.mark.parametrize("beta", [0.0, 1.0, -0.1, float('nan')])
def test_a_failure_probability_outside_0_1_is_refused(beta):
    with pytest.raises(ValueError, match="beta"):
        certify_verdicts(['UNSAT'], beta=beta)
