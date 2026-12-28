"""Soundness of every KAN reach path: attainable outputs are never excluded.

Star results are checked by *membership in the union*, sample by sample.  An
interval-hull check would miss a dropped star whose neighbours cover its range.
"""

from fractions import Fraction

import mpmath
import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v import NeuralNetwork
from n2v.nn import KAN, KANLinear, kan_crown, verify_kan
from n2v.nn.kan_bounds import EdgeFunctions
from n2v.nn.kan_crown import crown_bounds
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.rule import RuleOptions
from n2v.sets import Box, HalfSpace, Star, Zono
from tests.fixtures.kan.helpers import (forward, in_union, random_kan,
                                        sample_box)

REGIMES = {
    "inside": (-0.7, 0.9),
    "one-cell": (0.05, 0.2),
    "on-knots": (-0.5, 0.5),
    "off-grid": (0.3, 4.0),
    "all-tail": (3.0, 7.0),
    "point": (0.25, 0.25),
}
FAMILIES = {
    "pwl": dict(spline_order=1, use_base=False),
    "pwl+base": dict(spline_order=1, use_base=True),
    "quadratic": dict(spline_order=2, use_base=False),
    "cubic+base": dict(spline_order=3, use_base=True),
}
TOL = 1e-6


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", range(3))
def test_every_set_type_and_mode(regime, family, seed):
    net = random_kan([2, 3, 2], seed=seed, **FAMILIES[family])
    lb, ub = np.full(2, REGIMES[regime][0]), np.full(2, REGIMES[regime][1])
    ub[1] = lb[1] + 0.6 * (ub[1] - lb[1])
    X = sample_box(lb, ub, 60, seed)
    Y = forward(net, X)
    wrapped = NeuralNetwork(net)

    for kw in (dict(kan_split=False), dict(kan_split=False, kan_tighten=False),
               dict(kan_split=True, kan_max_stars=200)):
        stars = wrapped.reach(Star.from_bounds(lb, ub), method="approx", **kw)
        for y in Y[::4]:
            assert in_union(stars, y), (family, regime, kw)
    if family == "pwl":
        stars = wrapped.reach(Star.from_bounds(lb, ub), method="exact")
        assert all(in_union(stars, y) for y in Y[::4])
    for s in (Box(lb, ub), Zono.from_bounds(lb, ub)):
        lo, hi = wrapped.reach(s, method="approx")[0].bounds()
        assert np.all(Y >= lo.ravel() - TOL) and np.all(Y <= hi.ravel() + TOL)
    for method in ("crown", "alpha-crown"):
        lo, hi = kan_crown.crown_bounds(net, lb, ub, method=method, iters=10)
        assert np.all(Y >= lo - TOL) and np.all(Y <= hi + TOL), method


def test_exact_star_does_not_exceed_the_image():
    """Completeness side of exactness: every vertex-ish point is attained."""
    net = random_kan([2, 2], seed=1, **FAMILIES["pwl"])
    lb, ub = np.array([-0.8, -0.6]), np.array([0.7, 0.9])
    for s in NeuralNetwork(net).reach(Star.from_bounds(lb, ub), method="exact"):
        for d in np.eye(2):
            # the predicate variables of a box star are the inputs themselves
            from scipy.optimize import linprog
            r = linprog(d @ s.V[:, 1:], A_ub=s.C, b_ub=s.d.ravel(),
                        bounds=list(zip(s.predicate_lb.ravel(),
                                        s.predicate_ub.ravel())))
            assert r.status == 0
            x = 0.5 * (lb + ub) + 0.5 * (ub - lb) * r.x
            y = s.V[:, 0] + s.V[:, 1:] @ r.x
            np.testing.assert_allclose(forward(net, x)[0], y, atol=1e-6)


def test_non_uniform_knots():
    net = random_kan([2, 2], seed=2)
    with torch.no_grad():
        net[0].grid += 0.05 * torch.sin(37.0 * net[0].grid)
    lb, ub = np.array([-0.9, -0.9]), np.array([1.4, 0.3])
    stars = NeuralNetwork(net).reach(Star.from_bounds(lb, ub), method="approx",
                                     kan_split=True)
    assert all(in_union(stars, y) for y in forward(net, sample_box(lb, ub, 40)))


@pytest.mark.parametrize("family", FAMILIES)
def test_edge_relaxation_on_random_intervals(family):
    """slope*x + off_lo <= phi(x) <= slope*x + off_hi, edge by edge, densely."""
    layer = random_kan([3, 4], seed=9, **FAMILIES[family])[0]
    edges = EdgeFunctions(layer)
    rng = np.random.default_rng(0)
    for _ in range(40):
        a, b = np.sort(rng.uniform(-3.0, 3.0, size=(2, 3)), axis=0)
        r = edges.relax(a, b)
        X = a + (b - a) * np.linspace(0, 1, 2001)[:, None]
        phi = edges.evaluate(X)                              # (N, n_out, n_in)
        line = r.slope[None] * X[:, None, :]
        assert np.all(phi >= line + r.off_lo - 1e-9)
        assert np.all(phi <= line + r.off_hi + 1e-9)
        assert np.all(phi >= r.lo - 1e-9) and np.all(phi <= r.hi + 1e-9)


@pytest.mark.parametrize("family", FAMILIES)
def test_edge_derivative_range(family):
    layer = random_kan([3, 4], seed=10, **FAMILIES[family])[0]
    edges = EdgeFunctions(layer)
    rng = np.random.default_rng(1)
    for _ in range(40):
        a, b = np.sort(rng.uniform(-3.0, 3.0, size=(2, 3)), axis=0)
        dlo, dhi = edges.derivative_range(a, b)
        X = a + (b - a) * np.linspace(0, 1, 2001)[:, None]
        slope = np.diff(edges.evaluate(X), axis=0) / np.diff(X, axis=0)[:, None, :]
        # a secant slope lies in the derivative's range (mean value theorem)
        assert np.all(slope >= dlo - 1e-6) and np.all(slope <= dhi + 1e-6)


def test_edge_derivative_range_at_a_knot():
    """A point on a knot has the slopes of both sides, as its neighbours do."""
    layer = random_kan([3, 4], seed=10, spline_order=1, use_base=False)[0]
    edges = EdgeFunctions(layer)
    for x in edges.knots.T:
        left, right, _ = edges.slopes_at_knot(x - 1e-3, x + 1e-3)
        dlo, dhi = edges.derivative_range(x, x)
        np.testing.assert_allclose(dlo, np.minimum(left, right)[0], atol=1e-12)
        np.testing.assert_allclose(dhi, np.maximum(left, right)[0], atol=1e-12)
        slope, off_lo, off_hi = edges.relax_derivative(x[None], x[None])
        assert np.all(slope * x + off_lo <= dlo + 1e-9)
        assert np.all(slope * x + off_hi >= dhi - 1e-9)


def test_silu_curvature_constant():
    """sup |silu''| is 1/2, attained at zero; 0.26 would be unsound."""
    from n2v.nn.kan_bounds import silu_curvature_bound
    x = np.linspace(-30, 30, 200001)
    s = 1 / (1 + np.exp(-x))
    d2 = 2 * s * (1 - s) + x * s * (1 - s) * (1 - 2 * s)
    assert np.all(np.abs(d2) <= silu_curvature_bound(np.abs(x)) + 1e-12)
    assert silu_curvature_bound(0.0) == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("smooth", [True, False], ids=["cubic", "pwl"])
def test_no_certified_margin_exceeds_the_sampled_one(seed, smooth):
    """The margin of every method is a lower bound of the true one.

    The unsafe set sits at the edge of the sampled outputs, where a slightly
    wrong bound changes the verdict.  ``branch='node'`` forces the hidden splits
    and their multipliers, which ``'auto'`` skips for so few inputs.
    """
    from n2v.nn import verify_kan
    kw = {} if smooth else {"spline_order": 1, "use_base": False}
    net = random_kan([2, 3, 3, 2], seed=seed, scale=0.5, **kw)
    lb, ub = np.array([-0.4, -0.3]), np.array([0.3, 0.5])
    y = forward(net, sample_box(lb, ub, 20_000, seed=seed))
    C = np.random.default_rng(seed).normal(size=(1, 2))
    v = (y @ C.T).ravel()
    spec = HalfSpace(C, np.array([[v.min() - 0.02 * np.ptp(v)]]))
    truth = 0.02 * np.ptp(v)
    runs = [("ibp", {}), ("crown", {}), ("alpha-crown", {}), ("star-approx", {}),
            ("beta-crown", {"branch": "input"}), ("beta-crown", {"branch": "node"})]
    if not smooth:
        runs += [("star-exact", {}), ("milp", {})]
    for method, extra in runs:
        r = verify_kan(net, lb, ub, spec, method=method, attack=False,
                       timeout_s=4, **extra)
        assert r.verdict == "FALSIFIED" or r.margin <= truth + 1e-9, (method, extra)


# ------------------------------------------------- against exact arithmetic

def _basis(t, i, k, x):
    """B_{i,k}(x) by the recursion of Cox and de Boor, in rational numbers."""
    if k == 0:
        closed = i == len(t) - 2 and x == t[-1]
        return Fraction(int(t[i] <= x < t[i + 1] or closed))
    return ((x - t[i]) / (t[i + k] - t[i]) * _basis(t, i, k - 1, x)
            + (t[i + k + 1] - x) / (t[i + k + 1] - t[i + 1]) * _basis(t, i + 1, k - 1, x))


def _exact_forward(layer, x):
    """The outputs of a KANLinear at x: rational splines, a 50-digit silu."""
    grid = layer.grid.detach().double().numpy()
    weights = layer.spline_weight.detach().double().numpy()
    base = None if layer.base_weight is None else layer.base_weight.detach().double().numpy()
    out = [mpmath.mpf(0)] * layer.out_features
    for p, value in enumerate(x):
        knots, value = [Fraction(float(t)) for t in grid[p]], Fraction(float(value))
        basis = [_basis(knots, i, layer.spline_order, value) for i in range(weights.shape[2])]
        v = mpmath.mpf(value.numerator) / value.denominator
        for q in range(layer.out_features):
            phi = sum((Fraction(float(c)) * b for c, b in zip(weights[q, p], basis)), Fraction(0))
            out[q] += mpmath.mpf(phi.numerator) / phi.denominator
            if base is not None:
                out[q] += mpmath.mpf(float(base[q, p])) * v / (1 + mpmath.exp(-v))
    return out


@pytest.mark.parametrize("seed", range(24))
def test_no_rounding_error_leaves_the_set(seed):
    """Points and very small boxes, where nothing but the allowance for
    rounding separates the bounds from the exact output. No tolerance."""
    rng = np.random.default_rng(seed)
    radius = 10.0 ** rng.integers(-3, 4)
    shift = radius * rng.choice([0.0, 0.0, 1e3])
    order, use_base = int(rng.integers(1, 4)), bool(rng.integers(2))
    layer = random_kan([2, 2], seed=seed, grid_size=int(rng.integers(1, 6)), spline_order=order,
                       use_base=use_base, grid_range=(shift - radius, shift + radius),
                       scale=10.0 ** float(rng.integers(-5, 6)))[0]
    knots = layer.grid.detach().numpy()
    x = np.array([rng.choice(knots[p]) if rng.random() < 0.4 else shift + radius * rng.uniform(-1.5, 1.5)
                  for p in range(2)])
    with mpmath.workdps(50):
        for width in (0.0, 1e-15 * radius, 1e-3 * radius):
            lb, ub = x - width * rng.random(2), x + width * rng.random(2)
            star = Star.from_bounds(lb, ub)
            runs = [(Box(lb, ub), "approx", {}), (Zono.from_bounds(lb, ub), "approx", {}),
                    (star, "approx", {}), (star, "approx", dict(kan_split=True)),
                    (star, "approx", dict(kan_tighten=False))]
            if layer.is_piecewise_affine:
                runs.append((star, "exact", {}))
            exact = [_exact_forward(layer, point) for point in (lb, ub)]
            for s, method, options in runs:
                out = reach_layer(layer, [s], method, options=RuleOptions(**options))
                bounds = [o.bounds() if isinstance(o, Box) else o.estimate_bounds() for o in out]
                low = np.min([b[0].reshape(-1) for b in bounds], axis=0)
                high = np.max([b[1].reshape(-1) for b in bounds], axis=0)
                for y in exact:
                    assert all(float(a) <= v <= float(b) for a, v, b in zip(low, y, high)), \
                        (type(s).__name__, method, options, width)


# ---- the linear bounds against exact fractions ----------------------------------------------------------------------

def _exact_layer(layer, x):
    """The outputs of a KANLinear without base branch or of a Linear at `x`, in fractions."""
    if isinstance(layer, nn.Linear):
        W, b = layer.weight.tolist(), layer.bias.tolist()
        return [sum((Fraction(w) * v for w, v in zip(row, x)), Fraction(c)) for row, c in zip(W, b)]
    y = [Fraction(0)] * layer.out_features
    for p, v in enumerate(x):
        t = [Fraction(u) for u in layer.grid[p].tolist()]
        basis = [Fraction(int(a <= v < b)) for a, b in zip(t, t[1:])]
        for k in range(1, layer.spline_order + 1):
            basis = [(v - t[i]) / (t[i + k] - t[i]) * basis[i]
                     + (t[i + k + 1] - v) / (t[i + k + 1] - t[i + 1]) * basis[i + 1] for i in range(len(basis) - 1)]
        for q in range(layer.out_features):
            y[q] += sum(Fraction(w) * b for w, b in zip(layer.spline_weight[q, p].tolist(), basis))
    return y


def _exact(net, x):
    x = [Fraction(float(v)) for v in x]
    for layer in net:
        x = _exact_layer(layer, x)
    return x


def _spline_net(order, scale, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 3), KANLinear(3, 3, spline_order=order, use_base=False),
                        KANLinear(3, 2, spline_order=order, use_base=False), nn.Linear(2, 2)).double().eval()
    with torch.no_grad():
        for layer in net:
            if isinstance(layer, KANLinear):
                layer.spline_weight.copy_(scale * torch.randn_like(layer.spline_weight))
        net[2].grid.mul_(3 * scale)
    return net


@pytest.mark.parametrize("method", ["ibp", "crown", "alpha-crown"])
@pytest.mark.parametrize("scale", [1.0, 300.0, 1e5])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_linear_bounds_hold_in_exact_arithmetic(order, scale, method):
    """At a single point a bound has no slack but its allowance for rounding."""
    rng = np.random.default_rng(order)
    for seed in range(6):
        net = _spline_net(order, scale, seed)
        for width in (0.0, 0.0, 1e-12, 1e-3):
            lo = rng.uniform(-0.8, 0.7, 2)
            hi = lo + width
            low, high = crown_bounds(net, lo, hi, method=method, iters=3)
            for x in (lo, hi, np.clip(rng.uniform(lo, hi), lo, hi)):
                y = _exact(net, x)
                assert all(Fraction(a) <= v <= Fraction(b) for a, v, b in zip(low.tolist(), y, high.tolist()))
            if width == 0.0:
                size = max(1.0, float(max(abs(v) for v in y)), scale)
                assert np.all(high - low <= 1e-7 * size)               # the allowance stays small


@pytest.mark.parametrize("scale", [1.0, 300.0, 1e5])
def test_bounds_of_a_split_domain_hold_in_exact_arithmetic(scale):
    """The multipliers of hidden splits enter the bound, so they enter its allowance too."""
    rng = np.random.default_rng(11)
    for seed in range(8):
        net = _spline_net(1 + seed % 3, scale, seed)
        x = rng.uniform(-0.8, 0.7, 2)
        splits = {}
        for i in (1, 2):
            z = net[:i](torch.as_tensor(x)[None]).detach().numpy()[0]
            splits[i] = (np.where(rng.random(3) < 0.5, z - 1e-9 * scale, -np.inf),
                         np.where(rng.random(3) < 0.5, z + 1e-9 * scale, np.inf))
        C, d = rng.normal(size=(3, 2)), rng.normal(size=3)
        for width in (0.0, 1e-3, 0.3):
            r = kan_crown.KANBounder(net).lower_bounds(x - width, x + width, C, d, "alpha-crown", 5, splits)
            assert not r.infeasible
            y = _exact(net, x)
            for row, c, low in zip(C.tolist(), d.tolist(), r.lb.tolist()):
                assert Fraction(low) <= sum(Fraction(w) * v for w, v in zip(row, y)) + Fraction(c)


@pytest.mark.parametrize("method", ["auto", "ibp", "crown", "alpha-crown", "beta-crown"])
def test_no_proof_from_rounding(method):
    """The weights add up to less than 1.7, and to more in float64."""
    net = KAN([3, 1], spline_order=1, use_base=False, grid_size=2).double()
    weights = [0.5, 0.6, 0.6]
    with torch.no_grad():
        net[0].spline_weight.zero_()
        net[0].spline_weight[0, :, 1] = torch.tensor(weights, dtype=torch.float64)
    assert sum(map(Fraction, weights)) <= Fraction(1.7)
    for attack in (True, False):
        answer = verify_kan(net, np.zeros(3), np.zeros(3), HalfSpace(np.array([[1.0]]), np.array([1.7])),
                            method=method, attack=attack, timeout_s=5)
        assert answer.verdict != "VERIFIED"


@pytest.mark.parametrize("method", ["ibp", "crown", "alpha-crown", "beta-crown"])
def test_no_proof_where_the_unsafe_set_touches_the_minimum(method):
    """The minimum of a piecewise linear layer is at knots and ends of the box, so it is known exactly."""
    rng = np.random.default_rng(5)
    for scale in (1.0, 300.0, 1e5):
        for _ in range(15):
            net = KAN([3, 1], spline_order=1, use_base=False, grid_size=4).double()
            with torch.no_grad():
                net[0].spline_weight.copy_(scale * torch.as_tensor(rng.normal(size=net[0].spline_weight.shape)))
            lo = rng.uniform(-1, 0.5, 3)
            hi = lo + rng.uniform(0, 0.5, 3)
            least = Fraction(0)
            for p in range(3):
                points = [lo[p], hi[p], *(t for t in net[0].grid[p].tolist() if lo[p] < t < hi[p])]
                line = KANLinear(1, 1, spline_order=1, use_base=False, grid_size=4).double()
                with torch.no_grad():
                    line.grid.copy_(net[0].grid[p:p + 1])
                    line.spline_weight.copy_(net[0].spline_weight[:, p:p + 1])
                least += min(_exact_layer(line, [Fraction(float(t))])[0] for t in points)
            limit = float(least)
            if Fraction(limit) < least:
                limit = float(np.nextafter(limit, np.inf))
            answer = verify_kan(net, lo, hi, HalfSpace(np.array([[1.0]]), np.array([limit])), method=method,
                                attack=False, timeout_s=0.5, **({"max_nodes": 50} if method == "beta-crown" else {}))
            assert answer.verdict != "VERIFIED"
