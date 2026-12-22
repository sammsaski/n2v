"""The sets of a NeuralODE hold the exact flow, computed by mpmath with 30 digits."""

import mpmath
import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nn import NeuralODE
from n2v.nn.layer_ops.dispatcher import reach_layer

ACTIVATIONS = {nn.Tanh: mpmath.tanh, nn.Sigmoid: lambda v: 1 / (1 + mpmath.exp(-v)), None: lambda v: v}


def block(activation, seed, n, time, dtype=torch.float64, width=5):
    torch.manual_seed(seed)
    layers = [nn.Linear(n, width), nn.Linear(width, n)]
    if activation is not None:
        layers.insert(1, activation())
    return NeuralODE(nn.Sequential(*layers).to(dtype), time=time, substeps=10)


def exact_flow(layer, x):
    """x(time) for the dynamics W2 s(W1 x + b1) + b2 in 30 digits."""
    first, *middle, last = layer.dynamics
    s = ACTIVATIONS[type(middle[0]) if middle else None]
    (W1, b1), (W2, b2) = (([[mpmath.mpf(float(v)) for v in row] for row in part.weight.detach()],
                           [mpmath.mpf(float(v)) for v in part.bias.detach()]) for part in (first, last))

    def f(t, y):
        h = [s(mpmath.fdot(row, y) + b) for row, b in zip(W1, b1)]
        return [mpmath.fdot(row, h) + b for row, b in zip(W2, b2)]
    return mpmath.odefun(f, 0, [mpmath.mpf(float(v)) for v in x], tol=mpmath.mpf(10) ** -22)(mpmath.mpf(layer.time))


def make(kind, lb, ub):
    box = n2v.Box(lb, ub)
    return {"Star": box.to_star, "Zono": box.to_zono, "Box": lambda: box}[kind]()


@pytest.mark.parametrize("kind", ["Star", "Zono", "Box"])
@pytest.mark.parametrize("activation", [None, nn.Tanh, nn.Sigmoid], ids=["linear", "tanh", "sigmoid"])
@pytest.mark.parametrize("half", [0.0, 0.2])
def test_the_set_holds_the_exact_flow(kind, activation, half):
    """Points without width catch a rounding error that is not covered."""
    n = 2
    for seed in range(2):
        layer = block(activation, seed, n, time=[1.0, 0.7][seed], dtype=[torch.float64, torch.float32][seed])
        center = np.array([0.4, -0.3])
        lb, ub = center - half, center + half
        out, = reach_layer(layer, [make(kind, lb, ub)], "approx")
        W = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -2.0]])
        low, high = out.affine_map(W).bounds()
        points = [lb] if half == 0 else [lb, ub, [lb[0], ub[1]], center, [0.35, -0.12]]
        with mpmath.workdps(30):
            for x in points:
                y = exact_flow(layer, x)
                for row, a, b in zip(W, low, high):
                    value = mpmath.fdot([mpmath.mpf(float(v)) for v in row], y)
                    assert mpmath.mpf(float(a)) <= value <= mpmath.mpf(float(b)), (kind, seed, x)


def test_a_linear_block_loses_nothing():
    """The exact rule: every corner of the image is attained, up to rounding."""
    layer = block(None, 3, 2, 2.0)
    out, = reach_layer(layer, [n2v.Star.from_bounds([-1.0, 0.0], [1.0, 0.5])], "exact")
    corners = layer(torch.tensor([[a, b] for a in (-1.0, 1.0) for b in (0.0, 0.5)], dtype=torch.float64))
    W = np.array([[1.0, 0.3], [-0.2, 1.0]])
    lb, ub = out.affine_map(W).bounds()
    values = corners.detach().numpy() @ W.T
    np.testing.assert_allclose(lb, values.min(0), atol=1e-7)
    np.testing.assert_allclose(ub, values.max(0), atol=1e-7)


def test_constraints_of_a_star_are_kept():
    """A star that is cut by a constraint stays cut behind the block."""
    star = n2v.Star.from_bounds([-1.0, -1.0], [1.0, 1.0]).intersect_half_space(np.array([[1.0, 1.0]]), np.array([[0.0]]))
    layer = block(nn.Tanh, 1, 2, 0.05)
    cut, = reach_layer(layer, [star], "approx")
    whole, = reach_layer(layer, [n2v.Star.from_bounds([-1.0, -1.0], [1.0, 1.0])], "approx")
    W = np.array([[1.0, 1.0]])
    assert cut.affine_map(W).bounds()[1][0] < whole.affine_map(W).bounds()[1][0] - 1.0
