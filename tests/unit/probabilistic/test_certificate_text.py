"""Take the decimal confidence and risk literally."""
import re
from decimal import Decimal

from n2v.probabilistic import certify_violations


def test_printed_claim_does_not_strengthen_either_limit():
    cert = certify_violations(0, 10, .3486784400999)
    text = cert.get_guarantee_string()
    beta, risk = re.search(r"1 - ([^,]+),.*at most ([^%]+)%", text).groups()
    assert float(beta) == cert.beta
    assert Decimal(risk) / 100 >= Decimal(cert.violation_bound)


def test_the_confidence_stays_readable():
    assert certify_violations(25, 5000, 1e-6).get_guarantee_string() == (
        "With confidence 1 - 1e-06, the violation probability is at most 1.16% (25 of 5000 draws violated)")
