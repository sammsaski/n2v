"""Shared helpers for the KAN tests: fixtures and an independent evaluator."""

from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline

HERE = Path(__file__).resolve().parent


def fixture_path(name):
    return HERE / f"{name}.npz"


def fixture(name):
    with np.load(fixture_path(name), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def scipy_forward(layer, x):
    """Evaluate a KANLinear with SciPy's B-splines, sharing no code with n2v."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    grid = layer.grid.detach().cpu().double().numpy()
    coef = layer.spline_weight.detach().cpu().double().numpy()
    out = np.zeros((x.shape[0], layer.out_features))
    for p in range(layer.in_features):
        knots = grid[p]
        inside = (x[:, p] >= knots[0]) & (x[:, p] <= knots[-1])
        for q in range(layer.out_features):
            # one basis function at a time: outside the partition-of-unity
            # interval SciPy's BSpline(t, c, k) extrapolates the wrong piece
            for i in range(coef.shape[-1]):
                b = BSpline.basis_element(knots[i:i + layer.spline_order + 2],
                                          extrapolate=False)
                v = np.nan_to_num(b(x[:, p]))
                out[:, q] += np.where(inside, coef[q, p, i] * v, 0.0)
            if layer.base_weight is not None:
                w = float(layer.base_weight.detach()[q, p])
                out[:, q] += w * x[:, p] / (1.0 + np.exp(-x[:, p]))
    return out


def random_kan(widths, *, grid_size=4, spline_order=3, use_base=True, seed=0,
               grid_range=(-1.0, 1.0), scale=1.0):
    from n2v.nn import KAN
    torch.manual_seed(seed)
    net = KAN(widths, grid_size=grid_size, spline_order=spline_order,
              use_base=use_base, grid_range=grid_range).double()
    with torch.no_grad():
        for layer in net:
            layer.spline_weight.copy_(scale * torch.randn_like(layer.spline_weight))
            if layer.base_weight is not None:
                layer.base_weight.copy_(scale * torch.randn_like(layer.base_weight))
    return net.eval()


def sample_box(lb, ub, n, seed=0, corners=True):
    """Uniform samples of a box, plus its corners when there are few of them."""
    lb, ub = np.asarray(lb, float).ravel(), np.asarray(ub, float).ravel()
    pts = np.random.default_rng(seed).uniform(lb, ub, size=(n, lb.size))
    if corners and lb.size <= 8:
        bits = np.array(np.meshgrid(*[[0, 1]] * lb.size)).reshape(lb.size, -1).T
        pts = np.vstack([pts, lb + bits * (ub - lb)])
    return pts


def forward(net, x):
    with torch.no_grad():
        return net(torch.as_tensor(np.atleast_2d(x), dtype=torch.float64)).numpy()


def in_union(sets, y, tol=1e-6):
    """Is ``y`` in some star of the list?  Membership, not an interval hull."""
    from scipy.optimize import linprog
    y = np.asarray(y, float).ravel()
    for s in sets:
        m = s.num_generators
        if m == 0:
            if np.allclose(s.V[:, 0], y, atol=tol):
                return True
            continue
        # min t  s.t.  |c + V a - y| <= t,  C a <= d,  lb <= a <= ub
        c = np.zeros(m + 1)
        c[-1] = 1.0
        G, one = s.V[:, 1:], np.ones((s.dim, 1))
        r = y - s.V[:, 0]
        A = [np.hstack([G, -one]), np.hstack([-G, -one])]
        b = [r, -r]
        if s.C.size:
            A.append(np.hstack([s.C, np.zeros((s.C.shape[0], 1))]))
            b.append(s.d.ravel())
        lo = [None] * m if s.predicate_lb is None else list(s.predicate_lb.ravel())
        hi = [None] * m if s.predicate_ub is None else list(s.predicate_ub.ravel())
        res = linprog(c, A_ub=np.vstack(A), b_ub=np.concatenate(b),
                      bounds=list(zip(lo, hi)) + [(0, None)], method="highs")
        if res.status == 0 and res.fun <= tol:
            return True
    return False
