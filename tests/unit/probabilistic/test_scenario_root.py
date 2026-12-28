"""The zero-complexity root is a geometric sum."""
from decimal import Decimal, localcontext

from n2v.probabilistic import scenario_min_samples, scenario_upper


def test_small_risk_is_on_the_safe_side():
    n, beta = 10**6, 1e-6
    with localcontext() as ctx:
        ctx.prec = 60
        p = Decimal(scenario_upper(0, n, beta))
        assert Decimal(beta) * ((1 - p) ** (-n) - 1) >= n * p
    assert scenario_min_samples(1.662636190053769e-05, beta) == n + 1


def test_root_below_old_bracket():
    assert scenario_upper(0, 1, .99999999) >= 1 - .99999999
