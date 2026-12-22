"""Plants and quadratic barrier targets for the neural CBF examples."""

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov

from n2v import Box
from n2v.cbf import ControlAffineSystem
from n2v.nn import KAN


def _lqr(A, B, Q, R):
    P = solve_continuous_are(A, B, Q, R)
    return P, np.linalg.solve(R, B.T @ P)


def pendulum():
    """Inverted pendulum ``x1' = x2, x2' = 9.8 sin(x1) + u``, ``|u| <= 14``."""
    b = 0.8
    system = ControlAffineSystem(
        lambda x: [x[1], 9.8 * np.sin(x[0])], lambda x: [[0.0], [1.0]],
        lb=[-b, -b], ub=[b, b], u_lb=[-14.0], u_ub=[14.0])
    P, K = _lqr(np.array([[0, 1], [9.8, 0]]), np.array([[0.0], [1.0]]),
                np.diag([10.0, 10.0]), np.eye(1))
    return system, P, K


def van_der_pol():
    """Time-reversed Van der Pol oscillator: stable origin, no input."""
    b = 1.5
    system = ControlAffineSystem(
        lambda x: [-x[1], x[0] + (x[0] ** 2 - 1.0) * x[1]], lb=[-b, -b], ub=[b, b])
    A = np.array([[0.0, -1.0], [1.0, -1.0]])
    return system, solve_continuous_lyapunov(A.T, -np.eye(2)), None


def rigid_body():
    """Body rates of a rigid body with three torques, ``|u_i| <= 2``."""
    b, J = 1.0, np.array([1.0, 1.5, 2.0])
    system = ControlAffineSystem(
        lambda x: [(J[1] - J[2]) / J[0] * x[1] * x[2],
                   (J[2] - J[0]) / J[1] * x[2] * x[0],
                   (J[0] - J[1]) / J[2] * x[0] * x[1]],
        lambda x: np.diag(1.0 / J), lb=[-b] * 3, ub=[b] * 3,
        u_lb=[-2.0] * 3, u_ub=[2.0] * 3)
    return system, np.diag(J) / 2, np.eye(3)


def double_pendulum():
    """Two torque-driven pendulums joined by a spring, ``|u_i| <= 14``."""
    b = 0.6
    system = ControlAffineSystem(
        lambda x: [x[1], 9.8 * np.sin(x[0]) + 2.0 * (x[2] - x[0]),
                   x[3], 9.8 * np.sin(x[2]) + 2.0 * (x[0] - x[2])],
        lambda x: [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]],
        lb=[-b] * 4, ub=[b] * 4, u_lb=[-14.0] * 2, u_ub=[14.0] * 2)
    A = np.array([[0, 1, 0, 0], [7.8, 0, 2, 0], [0, 0, 0, 1], [2, 0, 7.8, 0]], float)
    B = np.array([[0, 0], [1, 0], [0, 0], [0, 1]], float)
    P, K = _lqr(A, B, 10 * np.eye(4), np.eye(2))
    return system, P, K


SYSTEMS = {"pendulum": pendulum, "van-der-pol": van_der_pol, "rigid-body": rigid_body,
           "double-pendulum": double_pendulum}


def architectures(n, seed=0):
    """Barrier networks to compare, all behind the same ``verify_cbf`` call."""
    torch.manual_seed(seed)

    def mlp(act):
        return nn.Sequential(nn.Linear(n, 16), act, nn.Linear(16, 16), act,
                             nn.Linear(16, 1))
    return {"tanh": mlp(nn.Tanh()), "silu": mlp(nn.SiLU()), "relu": mlp(nn.ReLU()),
            "kan-cubic": KAN([n, 4, 1], grid_size=5, grid_range=(-2, 2)),
            "kan-pwl": KAN([n, 4, 1], grid_size=8, grid_range=(-2, 2),
                           spline_order=1, use_base=False)}


def controller(K):
    """Linear feedback ``u = -K x`` as a network."""
    net = nn.Linear(K.shape[1], K.shape[0], bias=False).double()
    with torch.no_grad():
        net.weight.copy_(torch.as_tensor(-K))
    return net


def level(system, P):
    """``c`` such that ``x'Px <= c`` is the largest ellipsoid inside 80 % of the
    domain."""
    return np.min((0.8 * system.ub) ** 2 / np.diag(np.linalg.inv(P)))


def regions(system, P):
    """An initial box inside the ellipsoid, and the outer shell as unsafe set."""
    n = system.dim
    signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1)
    worst = np.max(np.einsum("ik,ij,jk->k", signs, P, signs))
    r = np.sqrt(0.6 * level(system, P) / worst)
    shell = []
    for i in range(n):
        lo, hi = system.lb.copy(), system.ub.copy()
        lo[i] = 0.9 * hi[i]
        shell.append(Box(lo, hi))
        lo, hi = system.lb.copy(), system.ub.copy()
        hi[i] = 0.9 * lo[i]
        shell.append(Box(lo, hi))
    return Box(np.full(n, -r), np.full(n, r)), shell


def fit_barrier(net, system, P, steps=1500, seed=0):
    """Fit ``h(x) = 1 - x'Px / c`` with ``{h >= 0}`` well inside the domain.

    This is ordinary regression and proves nothing.  Whether the *network* is a
    barrier function is what the verifier decides.
    """
    torch.manual_seed(seed)
    P = torch.as_tensor(P / level(system, P))
    net = net.double()
    lb, ub = torch.as_tensor(system.lb), torch.as_tensor(system.ub)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x = (lb + (ub - lb) * torch.rand(512, len(lb), dtype=torch.float64)).requires_grad_()
        y = net(x)[:, 0]
        g, = torch.autograd.grad(y.sum(), x, create_graph=True)
        target = 1.0 - ((x @ P) * x).sum(1)
        # far outside the safe set only the sign of h matters
        w = 1.0 / (1.0 + target.clamp(max=0.0) ** 2)
        loss = (w * (y - target) ** 2).mean() + 0.1 * (
            w[:, None] * (g + 2 * x @ P) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()
