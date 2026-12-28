"""Unit tests for the violation LP, witness feasibility, and infidelity score."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.sets.star import Star
from n2v.utils.lpsolver import LPFailure
from n2v.refine.reach_relaxed import extract_layers, relaxed_reach
from n2v.refine.types import LinearSpec
from n2v.refine.witness import (
    binding_row,
    certified_prune_wave,
    clip_to_raw_box,
    epsilon_vector,
    is_true_counterexample,
    score_vector,
    violation_lp,
)
from tests.unit.refine.conftest import seq_net


_FAILURE_STATUSES = ["unbounded", "failed: iteration limit", "error: numerical"]


def _input_star():
    return Star.from_bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))


# A spec every output satisfies: the whole reach is "unsafe".
_EVERYTHING = LinearSpec(G=np.array([[1.0, 0.0]]), g=np.array([1e9]))


def test_binding_row_is_argmax_not_argmin():
    """The active spec row at the epigraph optimum is argmax of the margins."""
    # y = alpha in [-1,1]^2; two spec rows with clearly different margins at a point.
    V = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    S = Star(V, np.zeros((0, 2)), np.zeros((0, 1)),
             np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    # row0: y0 - 5  (margin small/negative); row1: y0 + y1 - 0 (larger)
    spec = LinearSpec(G=np.array([[1.0, 0.0], [1.0, 1.0]]), g=np.array([5.0, 0.0]))
    alpha = np.array([0.5, 0.5])
    # margins: row0 = 0.5-5 = -4.5 ; row1 = 1.0-0 = 1.0  -> argmax = row1
    assert binding_row(S, spec, alpha) == 1


def test_faithful_witness_is_feasible_in_P():
    """The faithful witness must satisfy C/d and the box (lies in P)."""
    # y = alpha, alpha in [-1,1]^2, with split constraint alpha0 + alpha1 >= 0.5.
    V = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    C = np.array([[-1.0, -1.0]])
    d = np.array([[-0.5]])
    S = Star(V, C, d, np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    spec = LinearSpec(G=np.array([[1.0, 1.0]]), g=np.array([-0.3]))

    alpha, t = violation_lp(S, spec, include_Cd=True)
    y = S.V[:, 0] + S.V[:, 1:] @ alpha
    assert S.contains(y), "faithful witness fell outside P"
    # min (a0+a1) over P is 0.5, so worst margin t = 0.5 + 0.3 = 0.8 > 0 -> safe.
    assert t == pytest.approx(0.8, abs=1e-6)


def test_box_corner_witness_can_leave_P_and_misjudges_safety():
    """
    The box-corner witness ignores C/d and can fall outside P; here it also
    flips the verdict (box says 'unsafe', P says 'safe'). This is the DRG-BaB
    flaw the constraint-faithful witness fixes (Prop. 2: Delta > 0).
    """
    V = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    C = np.array([[-1.0, -1.0]])  # alpha0 + alpha1 >= 0.5
    d = np.array([[-0.5]])
    S = Star(V, C, d, np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    spec = LinearSpec(G=np.array([[1.0, 1.0]]), g=np.array([-0.3]))

    alpha_f, t_f = violation_lp(S, spec, include_Cd=True)
    alpha_b, t_b = violation_lp(S, spec, include_Cd=False)

    # Box corner minimizes the sum freely -> (-1, -1), which violates C.
    y_b = S.V[:, 0] + S.V[:, 1:] @ alpha_b
    assert not S.contains(y_b), "box corner unexpectedly inside P"
    assert np.any(S.C @ alpha_b > S.d.flatten() + 1e-9)

    # Divergence Delta = t_faithful - t_box >= 0, and strictly positive here.
    delta = t_f - t_b
    assert delta > 1e-6
    # And the verdicts genuinely differ: box thinks unsafe (t_b <= 0), P safe (t_f > 0).
    assert t_b <= 0 < t_f


def test_violation_lp_returns_none_when_predicate_empty():
    """An infeasible predicate polytope (empty set) returns None (vacuously safe)."""
    V = np.array([[0.0, 1.0]])
    # alpha <= -1 AND alpha >= 1 is infeasible.
    C = np.array([[1.0], [-1.0]])
    d = np.array([[-1.0], [-1.0]])
    S = Star(V, C, d, np.array([-5.0]), np.array([5.0]))
    spec = LinearSpec(G=np.array([[1.0]]), g=np.array([0.0]))
    assert violation_lp(S, spec, include_Cd=True) is None


def test_epsilon_nonnegative_and_correct():
    """eps_j >= 0 always, and matches a hand computation on a 1-neuron net."""
    net = nn.Sequential(nn.Linear(1, 1), nn.ReLU(), nn.Linear(1, 1)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0]], dtype=torch.float64))
        net[0].bias.zero_()
        net[2].weight.copy_(torch.tensor([[1.0]], dtype=torch.float64))
        net[2].bias.zero_()
    layers = extract_layers(net)
    S_in = Star.from_bounds(np.array([-1.0]), np.array([1.0]))
    S_out, meta = relaxed_reach(S_in, layers)

    # Pick alpha = [input=0.5, relaxed_var=0.9]. x_hat = 0.5, max(0,0.5)=0.5,
    # so eps = 0.9 - 0.5 = 0.4.
    alpha = np.array([0.5, 0.9])
    eps = epsilon_vector(alpha, meta)
    assert eps.shape == (1,)
    assert eps[0] == pytest.approx(0.4, abs=1e-9)

    # On many random feasible alphas, eps stays non-negative.
    rng = np.random.default_rng(0)
    for _ in range(200):
        a_in = rng.uniform(-1, 1)
        x_hat = a_in
        # relaxed var must satisfy alpha_r >= max(0, x_hat) by the triangle; sample above it.
        a_r = max(0.0, x_hat) + rng.uniform(0, 0.5)
        assert epsilon_vector(np.array([a_in, a_r]), meta)[0] >= -1e-12


def test_score_uses_influence():
    """score = eps * |h . V_out[:, p(j)]|; zero influence -> zero score."""
    net = nn.Sequential(nn.Linear(1, 1), nn.ReLU(), nn.Linear(1, 1)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0]], dtype=torch.float64))
        net[0].bias.zero_()
        net[2].weight.copy_(torch.tensor([[2.0]], dtype=torch.float64))
        net[2].bias.zero_()
    layers = extract_layers(net)
    S_in = Star.from_bounds(np.array([-1.0]), np.array([1.0]))
    S_out, meta = relaxed_reach(S_in, layers)
    alpha = np.array([0.5, 0.9])  # eps = 0.4
    h = np.array([1.0])           # spec direction
    sc, eps = score_vector(alpha, meta, S_out, h)
    # V_out[:, pred_col] is the output coefficient of the relaxed var = 2.0.
    assert sc[0] == pytest.approx(0.4 * 2.0, abs=1e-9)


def test_true_counterexample_detection():
    """A concrete unsafe output is detected as a real CE; a safe one is not."""
    # Identity-ish net: y = relu(x); over x in [-1,1].
    net = nn.Sequential(nn.Linear(1, 1), nn.ReLU(), nn.Linear(1, 1)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0]], dtype=torch.float64))
        net[0].bias.zero_()
        net[2].weight.copy_(torch.tensor([[1.0]], dtype=torch.float64))
        net[2].bias.zero_()
    layers = extract_layers(net)
    S_in = Star.from_bounds(np.array([-1.0]), np.array([1.0]))
    S_out, meta = relaxed_reach(S_in, layers)
    # unsafe = {y <= -0.5}.  y = relu(x) >= 0, so it's actually UNSAT, but a
    # witness claiming x_in mapping to y < -0.5 must be rejected by the exact pass.
    spec = LinearSpec(G=np.array([[1.0]]), g=np.array([-0.5]))
    # alpha input = 0.8 -> x_in = 0.8 -> y = 0.8, not <= -0.5 -> not a CE.
    is_ce, x_in, y = is_true_counterexample(np.array([0.8, 0.8]), S_in, net, spec)
    assert not is_ce
    assert y[0] == pytest.approx(0.8, abs=1e-9)

    # A genuinely unsafe spec {y <= 1.0} with x_in=0.3 -> y=0.3 <= 1.0 -> real CE.
    spec2 = LinearSpec(G=np.array([[1.0]]), g=np.array([1.0]))
    is_ce2, _, _ = is_true_counterexample(np.array([0.3, 0.3]), S_in, net, spec2)
    assert is_ce2


def test_ce_requires_point_inside_unsafe_region():
    """A point just OUTSIDE the unsafe region is not a counterexample (tol=0)."""
    net = nn.Sequential(nn.Linear(1, 1), nn.ReLU(), nn.Linear(1, 1)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0]], dtype=torch.float64))
        net[0].bias.zero_()
        net[2].weight.copy_(torch.tensor([[1.0]], dtype=torch.float64))
        net[2].bias.zero_()
    S_in = Star.from_bounds(np.array([-1.0]), np.array([1.0]))
    # x_in = 0.5 -> y = 0.5. unsafe = { y <= 0.5 - 1e-9 } excludes 0.5 by a hair.
    spec = LinearSpec(G=np.array([[1.0]]), g=np.array([0.5 - 1e-9]))
    is_ce, _, y = is_true_counterexample(np.array([0.5, 0.5]), S_in, net, spec)
    assert y[0] == pytest.approx(0.5, abs=1e-12)
    assert not is_ce, "a point outside the unsafe region was accepted as a CE"
    # Move the boundary to include 0.5 exactly -> it IS a CE (closed region).
    spec_in = LinearSpec(G=np.array([[1.0]]), g=np.array([0.5]))
    is_ce2, _, _ = is_true_counterexample(np.array([0.5, 0.5]), S_in, net, spec_in)
    assert is_ce2


# ---------------------------------------------------------------------------
# Corner witnesses inside the user's float64 box
# ---------------------------------------------------------------------------

def test_box_star_corners_clip_inside_raw_box():
    rng = np.random.default_rng(3)
    lb = rng.uniform(-1, 1, 5) * 0.37
    ub = lb + rng.uniform(0.01, 0.3, 5) * 0.91
    S = Star.from_bounds(lb.reshape(-1, 1), ub.reshape(-1, 1))
    for signs in ([1] * 5, [-1] * 5, [1, -1, 1, -1, 1]):
        a = np.array(signs, dtype=np.float64)
        x = S.V[:, 0] + S.V[:, 1:] @ a
        x = clip_to_raw_box(x, S)
        assert np.all(x >= lb) and np.all(x <= ub)


def test_is_true_counterexample_returns_witness_inside_box():
    torch.manual_seed(4)
    net = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).double()
    lb = np.array([0.1, -0.3, 0.7]) / 3.0
    ub = lb + np.array([0.2, 0.5, 0.1]) / 7.0
    S = Star.from_bounds(lb.reshape(-1, 1), ub.reshape(-1, 1))
    spec = LinearSpec(np.array([[1.0, 0.0]]), np.array([1e9]))   # always unsafe
    for signs in ([1, 1, 1], [-1, -1, -1], [1, -1, 1]):
        a = np.array(signs, dtype=np.float64)
        ok, x, y = is_true_counterexample(a, S, net, spec)
        assert ok
        assert np.all(x >= lb) and np.all(x <= ub)


def test_clip_to_raw_box_is_a_noop_without_raw_bounds_or_with_extra_rows():
    V = np.array([[0.0, 1.0], [0.0, 1.0]])
    S = Star(V, np.array([[1.0]]), np.array([[0.5]]),
             -np.ones((1, 1)), np.ones((1, 1)))
    x = np.array([0.3, 0.3])
    assert np.array_equal(clip_to_raw_box(x, S), x)          # no raw bounds
    S = Star(V, np.array([[1.0], [1.0], [1.0]]), np.array([[0.5], [0.5], [0.5]]),
             -np.ones((1, 1)), np.ones((1, 1)))
    S._raw_lb, S._raw_ub = np.zeros(1), np.zeros(1)
    assert np.array_equal(clip_to_raw_box(x, S), x)          # more rows than a box


# ---------------------------------------------------------------------------
# LP failure is not a certificate of emptiness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", _FAILURE_STATUSES)
def test_violation_lp_raises_instead_of_reporting_empty(status, monkeypatch):
    import n2v.refine.witness as wmod

    net, S_in = seq_net(2, 6, 6, 2, seed=4), _input_star()
    out, _ = relaxed_reach(S_in, extract_layers(net), {}, bound_mode="box")
    monkeypatch.setattr(wmod, "solve_lp",
                        lambda **k: (None, None, status, None))
    with pytest.raises(LPFailure):
        wmod.violation_lp(out, _EVERYTHING, include_Cd=True)


def test_violation_lp_still_reports_genuine_emptiness(monkeypatch):
    import n2v.refine.witness as wmod

    net, S_in = seq_net(2, 6, 6, 2, seed=4), _input_star()
    out, _ = relaxed_reach(S_in, extract_layers(net), {}, bound_mode="box")
    # make the polytope GENUINELY empty: alpha_0 <= -1 and alpha_0 >= 1
    e0 = np.zeros((1, out.num_generators)); e0[0, 0] = 1.0
    out.C = np.vstack([out.C, e0, -e0])
    out.d = np.concatenate([out.d.reshape(-1), [-1.0, -1.0]]).reshape(-1, 1)
    assert wmod.violation_lp(out, _EVERYTHING, include_Cd=True) is None
    monkeypatch.setattr(wmod, "solve_lp",
                        lambda **k: (None, None, "infeasible", None))
    assert wmod.violation_lp(out, _EVERYTHING, include_Cd=True) is None


def test_violation_lp_does_not_trust_an_unconfirmed_infeasible(monkeypatch):
    """The default solve says 'infeasible' but ``confirm_infeasible`` does not
    certify it. A presolve-off 'infeasible' is not a certificate either, so
    the violation LP raises (the caller degrades to UNKNOWN) instead of
    reporting the node empty. The statuses are forced: alpha <= 1000 - 5e-5
    over [1000, 2000] is genuinely empty, and the Farkas/NS certificate now
    proves it (a flat 1e-7 * (1 + |b|) row slack used to hide that)."""
    import n2v.refine.witness as wmod

    S = Star(np.array([[0.0, 1.0]]), np.array([[1.0]]),
             np.array([[1000 - 5e-5]]), np.array([[1000.0]]),
             np.array([[2000.0]]))
    spec = LinearSpec(G=np.array([[1.0]]), g=np.array([0.0]))
    infeasible = lambda *a, **k: (None, None, "infeasible", None)  # noqa: E731
    monkeypatch.setattr(wmod, "solve_lp", infeasible)
    monkeypatch.setattr(wmod, "_solve_lp_careful", infeasible)
    monkeypatch.setattr(wmod, "confirm_infeasible", lambda *a, **k: False)
    with pytest.raises(LPFailure):
        violation_lp(S, spec, include_Cd=True)


def test_violation_lp_careful_resolve_works_without_highspy(monkeypatch):
    """After an unconfirmed 'infeasible', the presolve-off re-solve falls
    back to scipy's HiGHS when highspy is absent, and its optimum is the
    witness. It used to call a highspy-only solve, so without highspy every
    such node raised and the run degraded to UNKNOWN."""
    import n2v.refine.witness as wmod
    import n2v.utils.lpsolver as lpmod

    S = Star(np.array([[0.0, 1.0]]), np.zeros((0, 1)), np.zeros((0, 1)),
             np.array([[-1.0]]), np.array([[1.0]]))
    spec = LinearSpec(G=np.array([[1.0]]), g=np.array([0.0]))    # y <= 0
    monkeypatch.setattr(lpmod, "_HAS_HIGHSPY", False)
    monkeypatch.setattr(wmod, "solve_lp",
                        lambda **k: (None, None, "infeasible", None))
    monkeypatch.setattr(wmod, "confirm_infeasible", lambda *a, **k: False)
    alpha, t = violation_lp(S, spec, include_Cd=True)
    # min over alpha in [-1, 1] of the margin alpha - 0 is -1, at alpha = -1
    assert t == pytest.approx(-1.0, abs=1e-9)
    assert alpha[0] == pytest.approx(-1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Rounding-safe certified prune of a point star
# ---------------------------------------------------------------------------

def test_point_star_prune_keeps_a_touching_point():
    """Exactly, G c = 2**53 + 3 - 2**53 = 3 = g: the point touches the unsafe
    region, so it must not be pruned; float G @ c rounds to 4 > g."""
    G = np.array([[1.0, 1.0, -1.0]])
    c = np.array([2.0 ** 53, 3.0, 2.0 ** 53])
    g = np.array([3.0])
    # Exact arithmetic says "not pruned" whatever the BLAS summation order does,
    # so the assertion holds unconditionally; the rounding only makes it bite.
    P = Star(c.reshape(-1, 1), np.zeros((0, 0)), np.zeros((0, 1)))
    assert certified_prune_wave([P], LinearSpec(G, g))[0] is False


def test_is_unsafe_defaults_to_zero_tolerance():
    s = LinearSpec(np.array([[1.0]]), np.array([0.0]))
    assert s.is_unsafe([0.0]) is True
    assert s.is_unsafe([1e-12]) is False


# ---------------------------------------------------------------------------
# Branching guidance read against the network itself
# ---------------------------------------------------------------------------

from fractions import Fraction  # noqa: E402

from n2v.refine.types import Witness  # noqa: E402
from n2v.refine.witness import (  # noqa: E402
    make_witness,
    preactivation,
    violation_witness_wave,
)
from tests.known_bugs import known_bug  # noqa: E402

_GW1 = [[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]
_GB1 = [0.25, -0.125, 2.0]
_GW2 = [[1.0, -1.0, 0.5], [-0.75, 0.5, 0.25]]
_GB2 = [-0.5, 0.375]
_GW3 = [[1.0, -2.0]]
# A predicate point of the output star: input prefix, then the fresh
# variables of the three relaxed neurons of ReLU layer 0 and the two of layer 1.
_GALPHA = [-1.0, 0.5, 0.0, 1.25, 0.5, 0.375, 1.5]


def _guidance_net():
    """2-3-2-1 ReLU net with dyadic weights and nonzero biases on the box
    [-1, 1/2] x [-1/2, 1]: every neuron of both ReLU layers is relaxed (the
    third one of layer 0 only by the outward pad of its range [0, 3])."""
    net = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2), nn.ReLU(),
                        nn.Linear(2, 1)).double()
    with torch.no_grad():
        for mod, W, b in ((net[0], _GW1, _GB1), (net[2], _GW2, _GB2),
                          (net[4], _GW3, [0.0])):
            mod.weight.copy_(torch.tensor(W, dtype=torch.float64))
            mod.bias.copy_(torch.tensor(b, dtype=torch.float64))
    S_in = Star.from_bounds(np.array([[-1.0], [-0.5]]), np.array([[0.5], [1.0]]))
    S_out, meta = relaxed_reach(S_in, extract_layers(net))
    if [(m.key.layer, m.key.neuron, m.pred_col) for m in meta] != \
            [(0, 0, 2), (0, 1, 3), (0, 2, 4), (1, 0, 5), (1, 1, 6)]:
        pytest.fail("instance builder: unexpected relaxed neurons")
    return S_in, S_out, meta


def _true_preactivations(S_in, alpha):
    """Pre-activations from the network weights, in Fractions: layer 0 from
    the input x = c + V alpha[:2], layer 1 from the relaxed outputs of layer 0,
    which are the fresh variables alpha[2:5]."""
    a = [Fraction(v) for v in alpha]
    x = [Fraction(float(S_in.V[i, 0])) + sum(Fraction(float(S_in.V[i, 1 + j])) * a[j]
                                             for j in range(2))
         for i in range(2)]
    pre0 = [sum(Fraction(w) * xi for w, xi in zip(row, x)) + Fraction(b)
            for row, b in zip(_GW1, _GB1)]
    pre1 = [sum(Fraction(w) * hi for w, hi in zip(row, a[2:5])) + Fraction(b)
            for row, b in zip(_GW2, _GB2)]
    return pre0 + pre1


def test_preactivation_is_the_network_preactivation_at_the_witness():
    """The pre-activation read of every relaxed neuron, on both ReLU layers,
    equals the pre-activation the network computes from the witness: center
    plus generators over the prefix of the neuron's own layer. Catches a read
    that drops the center (bias and off-center box make it nonzero) and a read
    over the wrong slice of alpha."""
    S_in, _, meta = _guidance_net()
    alpha = np.array(_GALPHA)
    want = _true_preactivations(S_in, alpha)
    got = [preactivation(nm, alpha) for nm in meta]
    for k, (g, w) in enumerate(zip(got, want)):
        assert abs(g - float(w)) <= 1e-12, f"neuron {k}: {g} != {float(w)}"


def test_epsilon_vector_is_the_gap_above_the_relu_of_the_preactivation():
    """eps_j = alpha_r - max(0, x_hat_j), with x_hat_j the network's
    pre-activation at the witness: two of the five pre-activations are
    negative (-7/16 and -3/2), so a formula that drops the max(0, .) inflates
    them by |x_hat_j|."""
    S_in, _, meta = _guidance_net()
    alpha = np.array(_GALPHA)
    pre = _true_preactivations(S_in, alpha)
    if sum(1 for p in pre if p < 0) != 2:
        pytest.fail("instance builder: two negative pre-activations expected")
    want = [Fraction(alpha[nm.pred_col]) - max(Fraction(0), p)
            for nm, p in zip(meta, pre)]
    eps = epsilon_vector(alpha, meta)
    assert eps.shape == (len(meta),)
    for k, (e, w) in enumerate(zip(eps, want)):
        assert abs(e - float(w)) <= 1e-12, f"neuron {k}: {e} != {float(w)}"


def test_score_vector_weights_eps_by_the_magnitude_of_the_influence():
    """score_j = eps_j * |h . V_out[:, p(j)]|: the output is y = W3 (fresh
    variables of layer 1), so the influence of layer-1 neuron j is W3[:, j]
    (1 and -2) and that of a layer-0 neuron is 0. With h = (1,) the second
    influence is negative: a score without the absolute value is negative
    there and the selector never splits that neuron."""
    S_in, S_out, meta = _guidance_net()
    alpha = np.array(_GALPHA)
    pre = _true_preactivations(S_in, alpha)
    eps_want = [Fraction(alpha[nm.pred_col]) - max(Fraction(0), p)
                for nm, p in zip(meta, pre)]
    influence = [0, 0, 0, 1, 2]
    sc, eps = score_vector(alpha, meta, S_out, np.array([1.0]))
    for k in range(len(meta)):
        assert abs(eps[k] - float(eps_want[k])) <= 1e-12
        assert abs(sc[k] - float(eps_want[k] * influence[k])) <= 1e-12, \
            f"neuron {k}: score {sc[k]}"
    assert sc[4] > 0


def test_make_witness_records_the_solution_and_its_binding_row():
    """``make_witness`` wraps ``(alpha, t)`` with the given mode and the
    binding row, the spec row with the largest margin at alpha (here row 2 of
    three: margins -1, 1/4 and 3/4 at y = (1/2, -1/4))."""
    S = Star(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), np.zeros((0, 2)),
             np.zeros((0, 1)), np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    spec = LinearSpec(G=np.array([[1.0, 0.0], [0.0, -1.0], [1.0, -1.0]]),
                      g=np.array([1.5, 0.0, 0.0]))
    alpha = np.array([0.5, -0.25])
    w = make_witness(S, spec, alpha, -0.125, "box")
    assert isinstance(w, Witness)
    assert np.array_equal(w.alpha, alpha) and w.t == -0.125 and w.mode == "box"
    assert w.binding_row == 2


def test_binding_row_of_a_point_star_reads_its_center():
    """A point star (no predicate variable): the binding row is the largest
    margin at its center (row 1: margins -1/4 and 1/2)."""
    P = Star(np.array([[0.75], [-1.25]]), np.zeros((0, 0)), np.zeros((0, 1)))
    spec = LinearSpec(G=np.array([[1.0, 0.0], [0.0, -1.0]]),
                      g=np.array([1.0, 0.75]))
    assert binding_row(P, spec, np.zeros(0)) == 1


@pytest.mark.parametrize("g,want", [((1.0, 0.75), 0.5), ((1.0, 2.0), -0.25)],
                         ids=["one row violated", "inside"])
def test_violation_lp_of_a_point_star_is_its_worst_row_margin(g, want):
    """A point star is decided by its worst row margin: the point (3/4, -5/4)
    satisfies y0 <= 1 (margin -1/4) and violates -y1 <= 3/4 by 1/2, so t =
    1/2 > 0 (it does not reach the region); with -y1 <= 2 it is inside, with
    margins -1/4 and -3/4, and t = -1/4. The smallest margin would read the
    first point as reaching the region and misstate the depth of the second."""
    P = Star(np.array([[0.75], [-1.25]]), np.zeros((0, 0)), np.zeros((0, 1)))
    spec = LinearSpec(G=np.array([[1.0, 0.0], [0.0, -1.0]]), g=np.array(g))
    alpha, t = violation_lp(P, spec, include_Cd=True)
    assert alpha.shape == (0,)
    assert t == want


def test_violation_lp_hands_the_solver_choice_to_the_solver(monkeypatch):
    """The ``lp_solver`` argument reaches ``solve_lp`` (a spy around the real
    solver), and the answer with it is still the exact optimum (-1)."""
    import n2v.refine.witness as wmod

    seen = []
    real = wmod.solve_lp

    def spy(**kw):
        seen.append(kw.get("lp_solver"))
        return real(**kw)

    monkeypatch.setattr(wmod, "solve_lp", spy)
    S = Star(np.array([[0.0, 1.0]]), np.zeros((0, 1)), np.zeros((0, 1)),
             np.array([[-1.0]]), np.array([[1.0]]))
    spec = LinearSpec(G=np.array([[1.0]]), g=np.array([0.0]))
    for solver in ("highs-ds", "highs"):
        _, t = violation_lp(S, spec, include_Cd=True, lp_solver=solver)
        assert t == pytest.approx(-1.0, abs=1e-9)
    assert seen == ["highs-ds", "highs"]


# ---------------------------------------------------------------------------
# The wave witness (population solve on CPU torch)
# ---------------------------------------------------------------------------

def _wave_stars():
    """Two stars of different shapes (2 and 3 predicate variables, 1 and 2
    rows) and two point stars, in an order where each kind follows another."""
    SA = Star(np.array([[0.25, 1.0, 0.5], [-0.5, -0.25, 1.0]]),
              np.array([[1.0, 1.0]]), np.array([[0.5]]),
              np.array([[-1.0], [-0.5]]), np.array([[0.5], [1.0]]))
    SB = Star(np.array([[0.5, 1.0, -0.5, 0.25], [0.25, 0.5, 1.0, -1.0]]),
              np.array([[1.0, 1.0, 1.0], [-1.0, 0.0, 0.5]]),
              np.array([[1.0], [0.75]]),
              np.array([[-1.0], [-2.0], [0.0]]), np.array([[1.0], [0.5], [3.0]]))
    P1 = Star(np.array([[0.75], [-1.25]]), np.zeros((0, 0)), np.zeros((0, 1)))
    P2 = Star(np.array([[-0.5], [0.25]]), np.zeros((0, 0)), np.zeros((0, 1)))
    return [P1, SA, SB, P2]


# unsafe: y0 >= 1/4 and y1 <= 1/8
_WAVE_SPEC = LinearSpec(G=np.array([[-1.0, 0.0], [0.0, 1.0]]),
                        g=np.array([-0.25, 0.125]))


def test_witness_wave_t_is_the_worst_margin_at_each_stars_own_alpha():
    """For every star of a mixed wave, the returned t is the largest row
    margin at the returned alpha (computed again in Fractions), alpha has the
    star's own number of predicate variables, and a point star gets its own
    worst margin through the exact fallback. Catches the smallest margin in
    place of the largest and results written to the wrong position."""
    stars = _wave_stars()
    res = violation_witness_wave(stars, _WAVE_SPEC, device="cpu")
    assert len(res) == len(stars)
    G = [[Fraction(v) for v in row] for row in _WAVE_SPEC.G]
    g = [Fraction(v) for v in _WAVE_SPEC.g]
    for k, (S, r) in enumerate(zip(stars, res)):
        alpha, t = r
        assert np.asarray(alpha).shape == (S.num_generators,), f"star {k}"
        a = [Fraction(float(v)) for v in alpha]
        y = [Fraction(float(S.V[i, 0])) + sum(Fraction(float(S.V[i, 1 + j])) * a[j]
                                              for j in range(S.num_generators))
             for i in range(S.dim)]
        want = max(sum(gi * yi for gi, yi in zip(row, y)) - gr
                   for row, gr in zip(G, g))
        assert abs(t - float(want)) <= 1e-12, f"star {k}: t {t} != {float(want)}"


def test_witness_wave_alpha_of_a_float32_exact_box_lies_in_the_box():
    """Neighbour of the marked case below: with box bounds that float32 holds
    exactly, the population iterate stays in the predicate box."""
    S = Star(np.array([[0.0, 1.0]]), np.zeros((0, 1)), np.zeros((0, 1)),
             np.array([[-0.375]]), np.array([[0.125]]))
    spec = LinearSpec(G=np.array([[-1.0]]), g=np.array([-1.0]))     # y >= 1
    (alpha, t), = violation_witness_wave([S], spec, device="cpu")
    assert -0.375 <= alpha[0] <= 0.125


@known_bug(19, "violation_witness_wave returns the float32 population iterate "
           "as alpha, so a predicate box bound that float32 does not hold "
           "exactly (0.1) is overshot by the float32 rounding although the "
           "docstring promises a box-feasible alpha; the counterexample check "
           "then rejects that candidate")
def test_witness_wave_alpha_lies_in_the_float64_predicate_box():
    """y = alpha over [-0.3, 0.1], unsafe y >= 1: the minimizer of the worst
    margin is the upper bound 0.1; the returned alpha must lie in the float64
    box, as the docstring promises ("box-feasible by construction")."""
    S = Star(np.array([[0.0, 1.0]]), np.zeros((0, 1)), np.zeros((0, 1)),
             np.array([[-0.3]]), np.array([[0.1]]))
    spec = LinearSpec(G=np.array([[-1.0]]), g=np.array([-1.0]))
    (alpha, t), = violation_witness_wave([S], spec, device="cpu")
    assert -0.3 <= alpha[0] <= 0.1, f"alpha {alpha[0]!r} outside [-0.3, 0.1]"


_ROWS_ONLY = (np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
              np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]),
              np.ones((4, 1)))


@known_bug(19, "violation_witness_wave promises to fall back to the exact LP "
           "for a star without a predicate box, but violation_lp reads the box "
           "to build its bound on t and fails on None", raises=AttributeError)
def test_witness_wave_falls_back_for_a_star_without_a_box():
    """A star bounded by its rows alone ([-1, 1]**2, no predicate box), unsafe
    y0 <= 0: the exact fallback's optimum is t = -1."""
    S = Star(*_ROWS_ONLY)
    spec = LinearSpec(G=np.array([[1.0, 0.0]]), g=np.array([0.0]))
    (alpha, t), = violation_witness_wave([S], spec, device="cpu")
    assert t == pytest.approx(-1.0, abs=1e-9)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@known_bug(19, "violation_witness_wave sends a star with an infinite predicate "
           "box to the population solve instead of the exact fallback its "
           "docstring promises, and returns a NaN witness")
def test_witness_wave_falls_back_for_a_star_with_an_infinite_box():
    """The same star with an infinite predicate box: a finite witness of the
    polytope with t = -1, not NaN."""
    V, C, d = _ROWS_ONLY
    S = Star(V, C, d, np.full((2, 1), -np.inf), np.full((2, 1), np.inf))
    spec = LinearSpec(G=np.array([[1.0, 0.0]]), g=np.array([0.0]))
    (alpha, t), = violation_witness_wave([S], spec, device="cpu")
    assert np.all(np.isfinite(alpha)) and np.all(np.abs(alpha) <= 1.0 + 1e-9)
    assert t == pytest.approx(-1.0, abs=1e-9)


def test_dual_prune_includes_rounding_for_points_and_segments():
    # x*x rounds down by 1. Both images include y = 1 at the center.
    x = 2**27 + 1
    stars = [Star.from_bounds(np.array([x, -r]), np.array([x, r]))
             for r in (0., 1.)]
    images = [s.affine_map([[x, 0.25]], [1 - x*x]) for s in stars]
    touching = LinearSpec([[-8.]], [-8.])
    assert certified_prune_wave(images, touching, device="cpu") == [False, False]
    disjoint = LinearSpec([[-1.]], [-100.])
    assert certified_prune_wave(images, disjoint, device="cpu") == [True, True]
