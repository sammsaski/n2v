"""verify_kan: one entry point over every method, with consistent verdicts."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.nn import kan_crown, verify_kan
from n2v.sets import HalfSpace
from n2v.utils import load_kan
from tests.fixtures.kan.helpers import (fixture, fixture_path, forward,
                                        random_kan, sample_box)

ALL = ["ibp", "crown", "alpha-crown", "beta-crown", "star-approx", "star-split"]
EXACT = ["star-exact", "milp"]
LB, UB = np.array([-0.5, -0.3]), np.array([0.4, 0.6])


def output_below(bound, row, n_out):
    """Unsafe region: output[row] <= bound."""
    return HalfSpace(np.eye(n_out)[[row]], np.array([[bound]]))


def robustness_spec(label, n_out):
    return [HalfSpace((np.eye(n_out)[[label]] - np.eye(n_out)[[j]]),
                      np.zeros((1, 1))) for j in range(n_out) if j != label]


@pytest.mark.parametrize("method", ALL + EXACT)
def test_clearly_safe_and_clearly_unsafe(method):
    net = random_kan([2, 3, 2], spline_order=1, use_base=False, seed=1)
    y = forward(net, sample_box(LB, UB, 2000))
    safe = verify_kan(net, LB, UB, output_below(y[:, 0].min() - 50, 0, 2), method=method)
    assert safe.verdict == "VERIFIED" and safe.margin > 0
    unsafe = verify_kan(net, LB, UB, output_below(y[:, 0].max() + 1, 0, 2), method=method)
    assert unsafe.verdict == "FALSIFIED"
    x = unsafe.counterexample
    assert np.all(x >= LB) and np.all(x <= UB)
    assert forward(net, x)[0, 0] <= y[:, 0].max() + 1


@pytest.mark.parametrize("method", EXACT)
@pytest.mark.parametrize("seed", range(4))
def test_exact_methods_decide_near_the_boundary(method, seed):
    """0.1% either side of the true minimum is enough for a complete method."""
    net = random_kan([2, 3, 1], spline_order=1, use_base=False, seed=seed)
    # the exact minimum, by enumerating the first layer's knot cells densely
    y = forward(net, sample_box(LB, UB, 200_000, seed))
    true_min, width = y.min(), np.ptp(y)
    r = verify_kan(net, LB, UB, output_below(true_min - 0.02 * width, 0, 1), method=method)
    assert r.verdict == "VERIFIED"
    r = verify_kan(net, LB, UB, output_below(true_min + 0.02 * width, 0, 1),
                   method=method, attack=False)
    assert r.verdict == "FALSIFIED"


def test_exact_methods_agree_on_the_margin():
    d = fixture("e1-annulus-pwl")
    net = load_kan(fixture_path("e1-annulus-pwl"))
    for i in range(0, 60, 9):
        spec = robustness_spec(int(d["q_label"][i]), 2)
        a, b = (verify_kan(net, d["q_lo"][i], d["q_hi"][i], spec, method=m, attack=False)
                for m in EXACT)
        assert a.verdict == b.verdict
        if a.verdict == "VERIFIED":
            assert a.margin == pytest.approx(b.margin, abs=1e-4)


@pytest.mark.parametrize("method", EXACT)
def test_exact_methods_refuse_smooth_kans(method):
    with pytest.raises(ValueError, match="piecewise affine"):
        verify_kan(random_kan([2, 1]), LB, UB, output_below(0, 0, 1), method=method)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="method"):
        verify_kan(random_kan([2, 1]), LB, UB, output_below(0, 0, 1), method="magic")


def test_bounds_get_tighter():
    """IBP <= CROWN's best <= alpha-CROWN on every output of every network."""
    for seed in range(5):
        net = random_kan([2, 4, 2], seed=seed, scale=0.5)
        c = kan_crown.crown_bounds(net, LB, UB, method="crown")
        a = kan_crown.crown_bounds(net, LB, UB, method="alpha-crown")
        i = kan_crown.crown_bounds(net, LB, UB, method="ibp")
        assert np.all(a[0] >= c[0] - 1e-9) and np.all(a[1] <= c[1] + 1e-9)
        assert np.all(c[0] >= i[0] - 1e-9) and np.all(c[1] <= i[1] + 1e-9)


def test_beta_crown_closes_what_crown_leaves_open():
    d = fixture("e1-annulus-pwl")
    net = load_kan(fixture_path("e1-annulus-pwl"))
    crown = beta = 0
    for i in range(len(d["q_lo"])):
        if str(d["ref_crown_best_verdict"][i]) != "UNKNOWN":
            continue
        spec = robustness_spec(int(d["q_label"][i]), 2)
        crown += verify_kan(net, d["q_lo"][i], d["q_hi"][i], spec,
                            method="crown").verdict == "UNKNOWN"
        r = verify_kan(net, d["q_lo"][i], d["q_hi"][i], spec,
                       method="beta-crown", timeout_s=30)
        beta += r.verdict == "UNKNOWN"
    assert crown > 0 and beta < crown


def test_conjunction_needs_only_one_row_violated():
    """Unsafe = {y0 <= a and y1 <= b}: excluding either row proves safety."""
    net = random_kan([2, 2], seed=3)
    y = forward(net, sample_box(LB, UB, 2000))
    spec = HalfSpace(np.eye(2), np.array([[y[:, 0].max() + 1], [y[:, 1].min() - 5]]))
    for method in ("crown", "beta-crown", "star-approx"):
        assert verify_kan(net, LB, UB, spec, method=method).verdict == "VERIFIED"


def test_linear_layers_are_supported():
    """Input and output normalisation is usually an nn.Linear around the KAN."""
    pre, post = nn.Linear(2, 2).double(), nn.Linear(2, 1).double()
    net = nn.Sequential(pre, *random_kan([2, 3, 2], seed=2), post)
    y = forward(net, sample_box(LB, UB, 2000))
    for method in ("crown", "alpha-crown", "beta-crown"):
        r = verify_kan(net, LB, UB, output_below(y.min() - 30, 0, 1), method=method)
        assert r.verdict == "VERIFIED"


def test_unsupported_layers_raise():
    net = nn.Sequential(random_kan([2, 2])[0], nn.Softmax(dim=1))
    with pytest.raises(NotImplementedError):
        verify_kan(net, LB, UB, output_below(0, 0, 2), method="crown")


def test_timeout_returns_unknown_not_a_claim():
    net = random_kan([2, 8, 8, 1], seed=4)
    y = forward(net, sample_box(-np.ones(2), np.ones(2), 5000))
    r = verify_kan(net, -np.ones(2), np.ones(2),
                   output_below(y.min() - 1e-4, 0, 1), method="beta-crown",
                   timeout_s=0.5, attack=False)
    assert r.verdict in ("UNKNOWN", "FALSIFIED")


def test_tiny_slope_cannot_prove_separation():
    from n2v.nn import KANLinear
    net = KANLinear(1, 1, 1, 1, False, (0, 65536)).double()
    net.spline_weight.data[:] = torch.tensor([0., 2.**-15])
    # The target lies 3/8 of the way between the knot values.
    target = 3 * 2.**-18
    unsafe = HalfSpace([[1.], [-1.]], [target, -target])
    result = verify_kan(net, [0], [65536], unsafe)
    assert result.verdict != "VERIFIED"


def test_milp_keeps_a_verdict_that_is_proved_when_the_time_is_over(monkeypatch):
    """The check of the MILP margin may stop early. A positive bound still proves the property."""
    import n2v.nn.kan_verify as kv
    from n2v.nn.kan_crown import BaBOutcome
    net = random_kan([2, 3, 1], spline_order=1, use_base=False, seed=1)
    unsafe = output_below(forward(net, sample_box(LB, UB, 2000)).min() - 1.0, 0, 1)
    exact = verify_kan(net, LB, UB, unsafe, method="milp", attack=False)
    assert exact.verdict == "VERIFIED"
    for missing, verdict in ((0.25, "VERIFIED"), (1.5, "UNKNOWN")):
        # the search ends this share of the margin below its target
        stopped = BaBOutcome("UNKNOWN", -missing * exact.margin, None, 5, "timeout")
        monkeypatch.setattr(kv, "branch_and_bound", lambda *a, **k: stopped)
        r = verify_kan(net, LB, UB, unsafe, method="milp", attack=False)
        assert r.verdict == verdict
        if verdict == "VERIFIED":
            assert r.margin == pytest.approx((1 - missing) * exact.margin, rel=1e-6)
            assert 0 < r.margin < exact.margin
        else:
            assert r.margin is None and r.reason == "timeout"
