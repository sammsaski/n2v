"""Linear (CROWN-style) bounds of a barrier and of its derivative along the flow."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v import Box
from n2v.cbf import ControlAffineSystem, Interval, NetworkEnclosure, verify_cbf
from n2v.cbf.crown import Dual, minimum_on_box
from tests.unit.cbf.test_enclosure import NETS, boxes

QUERIES = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.7, 1.0]])


def scalar(name):
    """The first output of one of the test networks."""
    net = NETS[name]().eval()
    head = nn.Linear(2, 1, bias=False).double()
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, -0.5]]))
    return nn.Sequential(net, head)


def exact(net, X, V):
    x = torch.as_tensor(X, dtype=torch.float64).requires_grad_()
    y = net(x)[:, 0]
    g, = torch.autograd.grad(y.sum(), x)
    return y.detach().numpy(), (g.numpy() * V).sum(1)


@pytest.mark.parametrize("steps", [0, 5])
@pytest.mark.parametrize("name", NETS)
@pytest.mark.parametrize("width", [1.0, 0.05])
def test_linear_bounds_hold_at_samples(name, width, steps):
    net = scalar(name)
    lo, hi = boxes(40, width)
    V = np.random.default_rng(3).normal(size=lo.shape)
    p, q = NetworkEnclosure(net).linear_bounds(lo, hi, V, QUERIES, steps=steps)
    assert p.shape == (40, 5, 2) and q.shape == (40, 5)
    c, rng = 0.5 * (lo + hi), np.random.default_rng(4)
    corners = [np.where([a, b], hi, lo) for a in (0, 1) for b in (0, 1)]
    for X in corners + [rng.uniform(lo, hi) for _ in range(40)]:
        h, d = exact(net, X, V)
        true = QUERIES[:, 0] * h[:, None] + QUERIES[:, 1] * d[:, None]
        line = np.einsum("bkn,bn->bk", p, X - c) + q
        assert np.all(line <= true + 1e-9)


@pytest.mark.parametrize("name", ["tanh", "sigmoid", "silu", "kan-cubic", "mixed"])
def test_the_error_is_quadratic_in_the_box(name):
    """Halving the box divides the gap to the true minimum by about four."""
    net = scalar(name)
    c = np.random.default_rng(5).uniform(-1, 1, size=(20, 2))
    V = np.random.default_rng(6).normal(size=c.shape)
    gap = []
    for r in (0.02, 0.01):
        p, q = NetworkEnclosure(net).linear_bounds(c - r, c + r, V, QUERIES[2:3])
        _, d = exact(net, c, V)
        gap.append(np.mean(d - q[:, 0]))            # the line at the centre
    assert 0 < gap[1] < gap[0] / 3


def test_optimising_the_slopes_never_loosens_the_bound():
    net = scalar("tanh")
    lo, hi = boxes(30, 1.0)
    V = np.ones_like(lo)
    e, r = NetworkEnclosure(net), 0.5 * (hi - lo)
    low = []
    for steps in (0, 20):
        p, q = e.linear_bounds(lo, hi, V, QUERIES, steps=steps)
        low.append(q - np.einsum("bkn,bn->bk", np.abs(p), r))
    assert np.all(low[1] >= low[0] - 1e-9)
    assert np.mean(low[1] - low[0]) > 1e-3


def test_minimum_with_a_linear_constraint_matches_an_lp():
    """Weak duality with one multiplier is exact for one constraint."""
    from scipy.optimize import linprog
    rng = np.random.default_rng(0)
    p, g = rng.normal(size=(2, 200, 4))
    q, k = rng.normal(size=(2, 200))
    r = rng.uniform(0.1, 1.0, size=(200, 4))
    got = minimum_on_box(p, q, r, g, k)              # subject to g y + k <= 0
    for i in range(200):
        s = linprog(p[i], A_ub=g[i:i + 1], b_ub=[-k[i]],
                    bounds=np.stack([-r[i], r[i]], 1))
        if s.status == 2:
            assert got[i] == np.inf
        else:
            assert got[i] == pytest.approx(s.fun + q[i], abs=1e-7)


@pytest.mark.parametrize("f", [
    lambda x: x[0] * x[1] - x[1] ** 3,
    lambda x: np.sin(x[0]) * np.cos(x[1]) / (2.0 + x[0] ** 2),
    lambda x: np.exp(-x[0]) + np.tanh(x[1]) - 3.0 * x[0],
    lambda x: np.sqrt(4.0 + x[0]) * np.log(4.0 + x[1]),
    lambda x: np.sum(np.array([[1.0, 2.0], [0.5, -1.0]]) @ np.stack([x[1], x[0]]), axis=0),
    lambda x: np.square(x[0] - 1.0) + 1.0 / (3.0 - x[1]),
    lambda x: np.tan(0.5 * x[0]) - (-x[1]),
], ids=["poly", "rational", "exp", "sqrt-log", "matmul", "square", "tan"])
def test_dual_encloses_the_gradient(f):
    lo, hi = boxes(50, 0.3)
    lo, hi = np.maximum(lo, -2.5), np.minimum(hi, 2.5)
    y = f(Dual.variable(Interval(lo.T, hi.T)))
    X = np.random.default_rng(0).uniform(lo, hi)
    e = 1e-6
    for j in range(2):
        d = np.eye(2)[j] * e
        slope = (f((X + d).T) - f((X - d).T)) / (2 * e)
        assert np.all(slope >= y.der.lo[:, j] - 1e-6)
        assert np.all(slope <= y.der.hi[:, j] + 1e-6)
    v = f(X.T)
    assert np.all((v >= y.val.lo - 1e-12) & (v <= y.val.hi + 1e-12))


class TestVerifier:
    """The two kinds of bounds answer the same question."""

    @staticmethod
    def problem(n=2):
        torch.manual_seed(0)
        h = nn.Sequential(nn.Linear(n, 12), nn.Tanh(), nn.Linear(12, 1)).double()
        x = torch.rand(4000, n, dtype=torch.float64) * 2 - 1
        opt = torch.optim.Adam(h.parameters(), 1e-2)
        for _ in range(800):
            opt.zero_grad()
            ((h(x)[:, 0] - (0.6 - (x ** 2).sum(1))) ** 2).mean().backward()
            opt.step()
        system = ControlAffineSystem(
            f=lambda x: [-x[i] + 0.3 * np.sin(x[(i + 1) % n]) for i in range(n)],
            lb=[-1.0] * n, ub=[1.0] * n)
        return h, system

    def test_same_verdict_with_fewer_boxes(self):
        h, system = self.problem()
        r = {b: verify_cbf(h, system, initial=Box([-.2] * 2, [.2] * 2), bounds=b)
             for b in ("crown", "interval")}
        assert r["crown"].verdict == r["interval"].verdict == "VERIFIED"
        assert (r["crown"].conditions["derivative"].boxes
                < r["interval"].conditions["derivative"].boxes)

    def test_counterexamples_are_still_found(self):
        h, system = self.problem()
        away = ControlAffineSystem(f=lambda x: [x[0], x[1]], lb=system.lb, ub=system.ub)
        r = verify_cbf(h, away, conditions=["derivative"])
        assert r.verdict == "FALSIFIED"

    @pytest.mark.parametrize("alpha", [1.0, None, lambda h: 2.0 * h])
    def test_every_form_of_alpha(self, alpha):
        h, system = self.problem()
        r = verify_cbf(h, system, alpha=alpha, conditions=["derivative"])
        assert r.verdict == "VERIFIED"

    def test_dynamics_without_a_derivative_rule_still_work(self):
        h, _ = self.problem()
        system = ControlAffineSystem(
            f=lambda x: [-x[0] - 0.1 * np.abs(x[0]), -x[1]], lb=[-1, -1], ub=[1, 1])
        assert verify_cbf(h, system, conditions=["derivative"]).verdict == "VERIFIED"

    def test_optimised_slopes_need_no_more_boxes(self):
        h, system = self.problem(3)
        n = [verify_cbf(h, system, conditions=["derivative"], slope_steps=s)
             .conditions["derivative"].boxes for s in (0, 10)]
        assert n[1] <= n[0]

    def test_unknown_option(self):
        h, system = self.problem()
        with pytest.raises(ValueError, match="bounds"):
            verify_cbf(h, system, bounds="exact")


@pytest.mark.parametrize('one', [np.uint8(1), np.uint64(1), np.array([1], dtype=np.uint8), np.int8(1), 1])
def test_an_integer_constant_is_subtracted_as_a_number(one):
    """Its negative does not exist in an unsigned type: -np.uint8(1) is 255."""
    x = Dual.variable(Interval(np.array([[2.0]]), np.array([[2.0]])))
    y = (x[0] - one) * x[0]                              # x^2 - x, with the derivative 3 at 2
    assert y.val.lo.item() <= 2 <= y.val.hi.item() and y.val.hi.item() - y.val.lo.item() < 1e-9
    assert y.der.lo.item() <= 3 <= y.der.hi.item() and y.der.hi.item() - y.der.lo.item() < 1e-9
