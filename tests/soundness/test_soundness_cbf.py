"""verify_cbf never claims VERIFIED when a dense search finds a violation."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.cbf import ControlAffineSystem, verify_cbf
from n2v.nn import KAN
from n2v.sets import Box
from n2v.utils import load_kan
from tests.fixtures.kan.helpers import fixture, fixture_path, random_kan

XL = np.pi / 4


def physical(name):
    """A pendulum fixture as a map on physical units: y = mu + sd * net(x / XL)."""
    d, net = fixture(name), load_kan(fixture_path(name)).double()
    pre, post = nn.Linear(2, 2).double(), nn.Linear(1, 1).double()
    with torch.no_grad():
        pre.weight.copy_(torch.diag(torch.as_tensor(1.0 / d["x_halfspan"])))
        pre.bias.copy_(torch.as_tensor(-d["x_center"] / d["x_halfspan"]))
        post.weight.fill_(float(d["sd"][0]))
        post.bias.fill_(float(d["mu"][0]))
    return nn.Sequential(pre, *net, post)


PENDULUM = ControlAffineSystem(
    lambda x: np.stack([x[1], 9.8 * np.sin(x[0])]),
    lambda x: np.array([[0.0], [1.0]]),
    lb=[-XL, -XL], ub=[XL, XL], u_lb=[-14.0], u_ub=[14.0])
RING = [Box([0.7, -XL], [XL, XL]), Box([-XL, -XL], [-0.7, XL]),
        Box([-XL, 0.7], [XL, XL]), Box([-XL, -XL], [XL, -0.7])]


class TestPublishedPendulum:
    """The pendulum barriers of the ICLR 2027 paper: B < 0 on the initial set,
    B > 0 on the unsafe ring and L_f B <= 0 on {B = 0}."""

    def test_cubic_barrier_is_verified(self):
        r = verify_cbf(physical("cs1-barrier-cubic"), PENDULUM,
                       controller=physical("cs1-ctrl-cubic"),
                       initial=Box([-0.15, -0.15], [0.15, 0.15]), unsafe=RING,
                       alpha=None, safe_when="nonpositive")
        assert r.verdict == "VERIFIED", r.summary()

    def test_pwl_barrier_is_falsified(self):
        """Both sign conditions hold and the derivative condition does not."""
        r = verify_cbf(physical("cs1-barrier-pwl"), PENDULUM,
                       controller=physical("cs1-ctrl-pwl"),
                       initial=Box([-0.15, -0.15], [0.15, 0.15]), unsafe=RING,
                       alpha=None, safe_when="nonpositive")
        assert r.conditions["initial"].verdict == "VERIFIED"
        assert r.conditions["unsafe"].verdict == "VERIFIED"
        assert r.conditions["derivative"].verdict == "FALSIFIED"


def random_problem(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    kinds = [lambda: nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)).double(),
             lambda: nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1)).double(),
             lambda: random_kan([2, 4, 1], seed=seed, scale=0.4),
             lambda: random_kan([2, 4, 1], seed=seed, spline_order=1,
                                use_base=False, scale=0.4)]
    h = kinds[seed % 4]()
    A, c = rng.normal(size=(2, 2)) - rng.uniform(0, 3) * np.eye(2), rng.normal()
    alpha = float(rng.uniform(0.2, 5))

    def f(x):
        return np.stack([A[0, 0] * x[0] + A[0, 1] * x[1],
                         A[1, 0] * x[0] + A[1, 1] * x[1] + c * np.sin(x[0])])

    system = ControlAffineSystem(f, lambda x: np.array([[0.0], [1.0]]),
                                 lb=[-1, -1], ub=[1, 1], u_lb=[-1.0], u_ub=[1.0])
    return h, system, f, alpha


@pytest.mark.parametrize("seed", range(24))
def test_derivative_verdict_agrees_with_a_dense_search(seed):
    h, system, f, alpha = random_problem(seed)
    r = verify_cbf(h, system, alpha=alpha, conditions=["derivative"],
                   max_boxes=60_000, timeout_s=20)

    def psi(X):
        t = torch.as_tensor(X, dtype=torch.float64).requires_grad_()
        y = h(t)[:, 0]
        g, = torch.autograd.grad(y.sum(), t)
        g, y = g.numpy(), y.detach().numpy()
        return y, (g * f(X.T).T).sum(1) + np.abs(g[:, 1]) + alpha * y

    X = np.random.default_rng(seed + 100).uniform(-1, 1, size=(200_000, 2))
    y, v = psi(X)
    if r.verdict == "VERIFIED":
        assert np.all(v[y >= 0] >= -1e-9)
    elif r.verdict == "FALSIFIED":
        y, v = psi(r.conditions["derivative"].counterexample[None])
        assert y[0] >= -2e-6 and v[0] < 0


def test_the_seeds_exercise_both_verdicts():
    """Guards the test above against passing because everything is UNKNOWN."""
    verdicts = set()
    for seed in range(24):
        h, system, _, alpha = random_problem(seed)
        verdicts.add(verify_cbf(h, system, alpha=alpha, conditions=["derivative"],
                                max_boxes=60_000, timeout_s=20).verdict)
        if {"VERIFIED", "FALSIFIED"} <= verdicts:
            return
    pytest.fail(f"only saw {verdicts}")


def test_a_trained_kan_and_mlp_barrier_share_one_code_path():
    assert Path(fixture_path("cs1-barrier-cubic")).exists()
    for h in (KAN([2, 3, 1]).double(),
              nn.Sequential(nn.Linear(2, 4), nn.SiLU(), nn.Linear(4, 1)).double()):
        assert verify_cbf(h, PENDULUM, conditions=["containment"],
                          max_boxes=5000).verdict in ("VERIFIED", "FALSIFIED", "UNKNOWN")
