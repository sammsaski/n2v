"""Take the decimal confidence and risk literally."""
import re
from decimal import Decimal

from n2v.probabilistic import certify_violations


def test_printed_claim_does_not_strengthen_either_limit():
    cert = certify_violations(0, 10, .3486784400999)
    text = cert.get_guarantee_string()
    beta, risk = re.search(r"1 - ([^,]+),.*at most ([^%]+)%", text).groups()
    assert Decimal(beta) >= Decimal(cert.beta)
    assert Decimal(risk) / 100 >= Decimal(cert.violation_bound)
