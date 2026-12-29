"""Soundness of lines of one's own choice in the backward pass
(`n2v/sets/free_lines.py`, `implicit_star.bounds_with_lines`).

Each relaxation is tested alone, at the points where it is weakest: for fixed
lines a curve and a square are a sum over entries, so the worst x of every entry
is searched on its own, and a product is bilinear, so its worst points are
corners. The bound must hold there, and must be close to the worst value: a
bound that is right only because it is loose would hide a wrong term.

Then the whole pass: with 60 digits or fractions for single layers, where linear
functions of input and output together must keep their bounds for random lines,
and against samples and the plain pass for a transformer.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import n2v.sets.implicit_star as implicit
from n2v.reachability.layers._implicit import _RELU
from n2v.reachability.layers.erf import ERF
from n2v.reachability.layers.gelu import GELU, GELU_TANH
from n2v.reachability.layers.layer_norm import _INVERSE_ROOT
from n2v.reachability.layers.silu import SILU
from n2v.sets import ImplicitStar
from n2v.sets.free_lines import CurveRest, ProductRest, SquareRest
from n2v.sets.implicit_star import bounds_with_lines, product_rest
from n2v.sets.structured_maps import GroupedMap, identity
from tests.cell_support import replay_onnx
from tests.soundness.test_soundness_implicit_star import (_BOXES, _DIGITS, _OPS, _exact_values, _exact_y, _fractions, _reached,
                                                          _signs, _with_ranges, transformer)  # noqa: F401 (a fixture)

_CURVES = {"GELU": GELU, "GELU tanh": GELU_TANH, "SiLU": SILU, "Erf": ERF, "ReLU": _RELU, "1/sqrt": _INVERSE_ROOT}


@pytest.fixture
def keep_rests(monkeypatch):
    """The steps keep what lines need. The bounds stay those of the pass."""
    monkeypatch.setattr(implicit, "_IMPROVE", lambda *a: None)


def _bound(part):
    return part.value - part.cost


# --------------------------------------------------------------------------- #
# The relaxations alone                                                         #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("width", [1e-6, 1e-2, 1.0, 12.0])
@pytest.mark.parametrize("name", list(_CURVES))
def test_a_curve_with_any_slope(name, width):
    """The worst x of every entry on a fine grid, for slopes inside and far
    outside those of f, and for coefficients of both signs."""
    f, rng = _CURVES[name], np.random.default_rng(1)
    low = rng.uniform(0.05, 3.0, 24) if name == "1/sqrt" else rng.uniform(-4.0, 2.0, 24)
    high = low + width * rng.uniform(0.1, 1.0, 24)
    source = ImplicitStar.from_box(low, high)._step
    at, a = rng.permutation(24)[:17], rng.normal(size=(9, 24)) * (rng.random((9, 24)) < 0.9)
    chord = (f.value(high) - f.value(low)) / (high - low)
    t = chord[at] * rng.uniform(-1.0, 3.0, (9, 17)) + rng.normal(size=(9, 17)) * (rng.random((9, 17)) < 0.3)
    part = CurveRest(source, f.support, low, high).instead(a, at, t)
    assert np.array_equal(part.taken[:, at], a[:, at] != 0.0) and part.taken.sum() == (a[:, at] != 0.0).sum()
    ((_, p),) = part.parts
    x = low + (high - low) * np.linspace(0.0, 1.0, 4001)[:, None]
    y = f.value(x)
    worst = np.zeros(9)
    for r in range(9):
        worst[r] = np.min(a[r, at] * y[:, at] - p[r, at] * x[:, at], axis=0).sum()
    size = 1.0 + np.abs(a[:, at]) @ (np.abs(y[:, at]).max(axis=0) + np.abs(t).max(axis=0) * np.abs(x[:, at]).max(axis=0))
    assert np.all(_bound(part) <= worst + 1e-13 * size)
    # 65 knots: what f bends between two of them is all that may be lost.
    assert np.all(_bound(part) >= worst - 1e-12 * size - 3e-3 * width ** 2 * np.abs(a[:, at]).sum(axis=1) * (10.0 if name == "1/sqrt" else 1.0))


@pytest.mark.parametrize("n", [1, 3, 8])
def test_a_mean_of_squares_with_any_point(n):
    """The worst x_i is the point v_i itself where it is in the range, so there the bound is met."""
    rng = np.random.default_rng(n)
    c, h, eps = rng.normal(size=5 * n), rng.uniform(0.0, 1.0, 5 * n), 2.0 ** -20
    source = ImplicitStar.from_box(c - h, c + h)._step
    reads, at = rng.permutation(5 * n).reshape(5, n), np.array([3, 0, 4])
    a, t = rng.normal(size=(12, 5)), rng.uniform(-1.0, 1.0, (12, 3, n))
    part = SquareRest(source, reads, c, h, eps).instead(a, at, t)
    assert np.array_equal(part.taken[:, at], a[:, at] > 0.0) and not part.taken[:, [1, 2]].any()
    ((_, p),) = part.parts
    for r in range(12):
        for v in [None] * 20 + [t[r]]:
            x = c + h * rng.uniform(-1.0, 1.0, 5 * n)
            if v is not None:
                x[reads[at]] = c[reads[at]] + v * h[reads[at]]
            X, A, P = _fractions(x), _fractions(np.where(part.taken[r], a[r], 0.0)), _fractions(p[r])
            exact = sum(A[b] * (sum(X[i] ** 2 for i in reads[b]) / n + Fraction(eps)) for b in range(5)) - P @ X
            assert exact >= Fraction(part.value[r]) - Fraction(part.cost[r])
        assert float(exact) <= _bound(part)[r] + 1e-13 * (1.0 + np.abs(a[r]).sum() * 4.0)                # met at the points v


def _product(rng, I, J, K, half, off=0.0, joint=True):
    """Two sets with common errors, their product of sums as a rest, and the entries that it reads."""
    center = rng.normal(size=6)
    box = ImplicitStar.from_box(center - half, center + half)
    a, b = (box.affine_map(rng.normal(size=(12, 6)), rng.normal(size=12)) for _ in range(2))
    if joint:
        b = b.plus(a)
    (q, r), (k, s) = _with_ranges(a, off * rng.normal(size=12)), _with_ranges(b, off * rng.normal(size=12))
    L, R = rng.integers(0, 12, (3, I, K)), rng.integers(0, 12, (3, J, K))
    each = []
    low, high = product_rest(a, q, r, b, k, s, L, R, each)
    middle = np.einsum('cik,cjk->cij', q[L], k[R])
    room = 1e-14 * (1.0 + np.einsum('cik,cjk->cij', np.abs(q[L]), np.abs(k[R])))
    rest = ProductRest(a._step, b._step, L, R, q[L], r[L], k[R], s[R], *each, low, high, [middle - room, middle + room])
    return a, b, rest, (q, k)


def _lines(rng, rows, at, J, K):
    """Weights at the ends, inside, and beyond the ends."""
    t = rng.choice([-1.0, 0.0, 1.0, 2.0], (rows, at.size, J, K)) * rng.choice([1.0, 0.37], (rows, at.size, J, K))
    return t, rng.choice([0.0, 0.4, 1.0], (rows, at.size, J))


@pytest.mark.parametrize("off", [0.0, 0.01])
@pytest.mark.parametrize("half", [0.0, 1e-9, 1e-3, 1.0])
@pytest.mark.parametrize("I, J, K", [(1, 1, 1), (2, 3, 2), (2, 1, 10)])
def test_a_sum_of_products_with_any_weights(I, J, K, half, off):
    """Exact values of both factors with fractions, at the ends of all errors and between them."""
    for seed in range(4):
        rng = np.random.default_rng([seed, K])
        a, b, rest, (q, k) = _product(rng, I, J, K, half, off)
        at = rng.permutation(3 * I)[:2 * I]
        h = rng.normal(size=(6, 3 * I * J)) * (rng.random((6, 3 * I * J)) < 0.8)
        part = rest.instead(h, at, *_lines(rng, 6, at, J, K))
        (_, p), (_, o) = part.parts
        H, P, O = _fractions(np.where(part.taken, h, 0.0)), _fractions(p), _fractions(o)
        lower = _fractions(part.value) - _fractions(part.cost)
        for _ in range(12):
            e, known = _signs(rng), {}
            x, y = _exact_values(a, e, known), _exact_values(b, e, known)
            # What is left of x y without the terms that the maps of the step hold.
            exact = np.einsum('cik,cjk->cij', x[rest.L], y[rest.R]) - np.einsum(
                'cik,cjk->cij', x[rest.L], _fractions(k)[rest.R]) - np.einsum('cik,cjk->cij', _fractions(q)[rest.L], y[rest.R])
            assert np.all(H @ exact.reshape(-1) - P @ x - O @ y >= lower)


@pytest.mark.parametrize("K", [1, 3])
def test_a_sum_of_products_reaches_its_bound(K):
    """Factors without common errors, all weights 1 or -1: McCormick's planes meet the product at two corners."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        box = ImplicitStar.from_box(-np.ones(2 * K), np.ones(2 * K))
        x, y = box.selected(np.arange(K)), box.selected(np.arange(K, 2 * K))
        q, r, k, s = np.zeros(K), np.ones(K), np.zeros(K), np.ones(K)
        L = R = np.arange(K).reshape(1, 1, K)
        each = []
        low, high = product_rest(x, q, r, y, k, s, L, R, each)
        rest = ProductRest(x._step, y._step, L, R, q[L], r[L], k[R], s[R], *each, low, high, [np.zeros((1, 1, 1))] * 2)
        h, t = np.array([[rng.choice([-1.5, 1.5])]]), rng.choice([-1.0, 1.0], (1, 1, 1, K))
        part = rest.instead(h, np.array([0]), t, np.ones((1, 1, 1)))
        (_, p), (_, o) = part.parts
        corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * (2 * K))).reshape(2 * K, -1)
        X, Y = corners[:K], corners[K:]
        worst = np.min(h[0, 0] * np.sum(X * Y, axis=0) - p[0] @ X - o[0] @ Y)
        assert worst - 1e-12 <= _bound(part)[0] <= worst


# In the next three tests every other slack is 0 or far smaller, so what is left is the rounding of one term.
class _Exact:
    """Stands for bounds of f(x) - t x that are exact numbers."""

    def __init__(self, c):
        self.c = c

    def least(self, t):
        return np.broadcast_to(self.c, t.shape)
    largest = least


@pytest.mark.parametrize("which", ["slope", "constant"])
def test_the_rounding_of_a_curve(which):
    """With f(x) = t x only the coefficient a t rounds, with t = 0 only the sum of the a f(x)."""
    rng = np.random.default_rng(0)
    A, rows = (1 if which == "slope" else 40), 400
    x, short = rng.normal(size=A) * 1e3, rng.integers(1, 1 << 20, (rows, A)) / 1024.0
    source, a = ImplicitStar.from_box(x, x)._step, rng.normal(size=(rows, A))
    t, c = (short, np.zeros(A)) if which == "slope" else (0.0 * short, rng.normal(size=A))
    part = CurveRest(source, lambda low, high: _Exact(c), x, x).instead(a, np.arange(A), t)
    ((_, p),) = part.parts
    y = _fractions(t) * _fractions(x) + _fractions(c)
    exact = np.sum(_fractions(a) * y, axis=1) - _fractions(p) @ _fractions(x)
    assert np.all(exact >= _fractions(part.value) - _fractions(part.cost))
    assert np.any(exact < _fractions(part.value))                           # so the cost is needed


@pytest.mark.parametrize("which", ["plane", "square"])
def test_the_rounding_of_a_square(which):
    """x^2 at the point v = x of its line, so the bound is met: far from 0 all terms round."""
    rng = np.random.default_rng(0)
    n, rows = (1, 400) if which == "plane" else (30, 100)
    x = rng.normal(size=n) * 1e3
    source, a = ImplicitStar.from_box(x, x)._step, np.abs(rng.normal(size=(rows, 1)))
    part = SquareRest(source, np.arange(n)[None], x, np.zeros(n), 0.0).instead(a, np.array([0]), np.zeros((rows, 1, n)))
    ((_, p),) = part.parts
    exact = _fractions(a)[:, 0] * sum(v * v for v in _fractions(x)) / n - _fractions(p) @ _fractions(x)
    assert np.all(exact >= _fractions(part.value) - _fractions(part.cost))
    assert np.any(exact < _fractions(part.value))


def test_the_rounding_of_a_square_with_a_coefficient_below_the_normal_numbers():
    """Soundness test. a / n is then off by a fixed amount and not by a share of itself, and the squares of entries
    near 1e140 multiply it. The line touches at v = x, where the bound is met. Catches a cost without that amount."""
    rng = np.random.default_rng(0)
    n, rows = 3, 300
    x = rng.uniform(1.0, 9.0, n) * 1e140
    source, a = ImplicitStar.from_box(x, x)._step, rng.integers(1, 100000, (rows, 1)) * 5e-324
    part = SquareRest(source, np.arange(n)[None], x, np.zeros(n), 0.0).instead(a, np.array([0]), np.zeros((rows, 1, n)))
    ((_, p),) = part.parts
    exact = _fractions(a)[:, 0] * sum(v * v for v in _fractions(x)) / n - _fractions(p) @ _fractions(x)
    assert np.all(exact >= _fractions(part.value) - _fractions(part.cost))


@pytest.mark.parametrize("K", [1, 4])
def test_the_rounding_of_a_product(K):
    """Numbers of few digits, so that q k and r s are exact, small r and s beside q and k, and x and y at a corner that
    McCormick's plane meets. Then the coefficients and their products with q and k are all that rounds."""
    rng, needed = np.random.default_rng(0), False
    for _ in range(60):
        q, k = (rng.integers(-4000, 4000, K) / 4.0 for _ in range(2))
        r, s = (rng.integers(1, 8, K) * 2.0 ** -20 for _ in range(2))
        a, sign, t = rng.normal(), rng.choice([-1.0, 1.0], K), rng.choice([-1.0, 1.0], K)
        left, right = (ImplicitStar.from_box(m - w, m + w) for m, w in ((q, r), (k, s)))
        L = R = np.arange(K).reshape(1, 1, K)
        box, zero = (r * s).reshape(1, 1, 1, K), np.zeros((1, 1, 1))
        rest = ProductRest(left._step, right._step, L, R, q[L], r[L], k[R], s[R], box, box, box, -box.sum(3), box.sum(3),
                           [np.sum(q * k) + zero] * 2)
        part = rest.instead(np.array([[a]]), np.array([0]), t.reshape(1, 1, 1, K), np.ones((1, 1, 1)))
        (_, p), (_, o) = part.parts
        # The plane with the weight t touches X Y (a > 0) or -X Y (a < 0) along X = -t r, and along Y = -+t s.
        x, y = _fractions(q) - _fractions(t * r), _fractions(k) + _fractions(sign * s)
        Q, P = _fractions(q), _fractions(k)
        exact = Fraction(a) * np.sum((x - Q) * (y - P) - Q * P) - _fractions(p)[0] @ x - _fractions(o)[0] @ y
        assert exact >= Fraction(part.value[0]) - Fraction(part.cost[0])
        assert exact <= Fraction(part.value[0]) + Fraction(1, 10 ** 9)
        needed |= exact < Fraction(part.value[0]) - Fraction(float(abs(a) * box.sum())) * (1 + Fraction(1, 10 ** 12))
    assert needed


def test_numbers_that_are_none_leave_the_entry_to_the_rule():
    rng = np.random.default_rng(0)
    source = ImplicitStar.from_box(-np.ones(4), np.ones(4))._step
    a, t = np.ones((3, 4)), np.array([[0.1, np.nan, np.inf, -np.inf]] * 3)
    part = CurveRest(source, GELU.support, -np.ones(4), np.ones(4)).instead(a, np.arange(4), t)
    assert np.array_equal(part.taken, [[True, False, False, False]] * 3) and np.all(np.isfinite(_bound(part)))
    v = np.array([[[0.0, np.nan], [0.0, 0.5]]] * 3)
    part = SquareRest(source, np.arange(4).reshape(2, 2), np.zeros(4), np.ones(4), 1.0).instead(np.ones((3, 2)), np.arange(2), v)
    assert np.array_equal(part.taken, [[False, True]] * 3) and np.all(np.isfinite(_bound(part)))
    *_, rest, _ = _product(rng, 1, 2, 2, 0.1)
    t, m = np.zeros((3, 3, 2, 2)), np.ones((3, 3, 2))
    t[0, 1, 0, 1], m[1, 2, 1] = np.nan, np.inf
    part = rest.instead(np.ones((3, 6)), np.arange(3), t, m)
    expected = np.ones((3, 6), dtype=bool)
    expected[0, 2] = expected[1, 5] = False
    assert np.array_equal(part.taken, expected) and np.all(np.isfinite(_bound(part)))


# --------------------------------------------------------------------------- #
# The whole pass                                                                #
# --------------------------------------------------------------------------- #
def _random_lines(rng, plain=False):
    """Lines for every step that takes them, on random entries. With `plain`
    those that the rules use: the bound is then that of the plain pass."""
    seen = []

    def lines(step, h):
        rest = step.rest
        if rest is None:
            return None
        rows = len(h)
        if isinstance(rest, CurveRest):
            at = np.arange(step.dim) if plain else np.flatnonzero(rng.random(step.dim) < 0.8)
            slope = step.terms[0][1].d[at] if step.terms else np.zeros(at.size)
            t = np.repeat(slope[None], rows, 0)
            found = rest.instead(h, at, t if plain else t * rng.uniform(0.0, 2.0, t.shape))
        elif isinstance(rest, SquareRest):
            at = np.arange(step.dim)
            shape = (rows,) + rest.reads.shape
            found = rest.instead(h, at, np.zeros(shape) if plain else rng.uniform(-1.5, 1.5, shape))
        else:
            C, I, J, K = rest.box.shape
            at = np.arange(C * I) if plain else np.flatnonzero(rng.random(C * I) < 0.8)
            t, m = _lines(rng, rows, at, J, K)
            found = rest.instead(h, at, 0.0 * t if plain else t, 0.0 * m if plain else m)
        seen.append((type(rest).__name__, int(found.taken.sum())))
        return found
    lines.seen = seen
    return lines


@pytest.mark.parametrize("given", _BOXES)
@pytest.mark.parametrize("op", [op for op in _OPS if op != "Softmax"])
def test_a_layer_holds_every_input_with_its_output_for_any_lines(op, given, keep_rests):
    """As the test of this name for the plain pass, with random lines."""
    box, out, l, u = _reached(op, given)
    rng = np.random.default_rng(0)
    C = np.vstack([np.eye(6 + out.dim)[6:], rng.normal(size=(30, 6 + out.dim))])
    C = np.vstack([C, -C])
    pair = ImplicitStar.stacked([box, out])._step
    many = [_random_lines(np.random.default_rng(seed)) for seed in range(4)]
    low = np.array([bounds_with_lines(pair, C, lines) for lines in many])
    assert np.all(np.isfinite(low)) and all(lines.seen for lines in many)
    # Where a rule gives an interval that no line of the input improves, there is nothing to replace.
    free = [("LayerNorm", "8"), ("LayerNorm", "around 0"), ("RMSNorm", "8"), ("RMSNorm", "around 0"), ("Clip", "far")]
    if given != "a point":
        assert (sum(n for lines in many for _, n in lines.seen) > 0) == ((op, given) not in free)
    T = np.vstack([np.zeros((1, 6)), np.ones((1, 6)), rng.integers(0, 2, (25, 6)), rng.integers(0, 9, (15, 6)) / 8.0])
    exact = []
    for t in T:
        x = [Fraction(a) + Fraction(w) * (Fraction(b) - Fraction(a)) for a, b, w in zip(l, u, t)]
        exact.append(_fractions(C) @ np.array(x + _exact_y(_OPS[op][1], x), dtype=object))
    least = np.min(np.array(exact, dtype=object), axis=0)
    assert all(Fraction(v) - _DIGITS <= y for row in low for v, y in zip(row, least)), (op, given)


@pytest.mark.parametrize("given", [name for name in _BOXES if name not in ("a point", "2^-40")])
@pytest.mark.parametrize("op", [op for op in _OPS if op != "Softmax"])
def test_the_lines_of_the_rules_give_the_plain_pass(op, given, keep_rests):
    """Every term that a line replaces is there once: no more and no less."""
    box, out, _, _ = _reached(op, given)
    C = np.random.default_rng(0).normal(size=(20, 6 + out.dim))
    pair = ImplicitStar.stacked([box, out])._step
    plain, _ = implicit._bounds_back(pair, C)
    lines = _random_lines(np.random.default_rng(0), plain=True)
    same = bounds_with_lines(pair, C, lines)
    size = 1.0 + np.abs(C) @ pair.size
    assert lines.seen and np.all(same >= plain - 1e-11 * size)
    # A mean of squares is met from below only, so its constant differs from the middle of a band; a curve keeps its own side.
    assert np.all(same <= plain + 1e-11 * size) or op in ("LayerNorm", "RMSNorm")


def _plain_transformer(net, l, u, improve, monkeypatch):
    monkeypatch.setattr(implicit, "_IMPROVE", improve)
    return net.reach(ImplicitStar.from_box(l, u), method='approx')[0]


@pytest.mark.parametrize("eps", [1e-3, 1e-2, 0.05])
def test_a_transformer_with_random_lines(transformer, eps, monkeypatch):  # noqa: F811
    """Ranges before the last one may be improved by any lines too. All stay right, checked by samples."""
    net, path, c = transformer
    l, u, rng = c - eps, c + eps, np.random.default_rng(0)
    used = []

    def improve(step, G, low, high):
        lines = _random_lines(rng)
        both = bounds_with_lines(step, np.vstack([G, -G]), lines)
        used.append(sum(n for _, n in lines.seen))
        return both[:len(G)], -both[len(G):]
    found = _plain_transformer(net, l, u, improve, monkeypatch)
    low, high = found.ranges()
    assert sum(used) > 1000
    C = rng.normal(size=(40, c.size))
    lines = _random_lines(rng)
    below = bounds_with_lines(found._step, C, lines)
    points = np.vstack([l, u, c, np.where(rng.random((300, c.size)) < 0.5, l, u), rng.uniform(l, u, (50, c.size))])
    y = np.asarray(replay_onnx(path, points, (1, 3, 8))).reshape(len(points), -1).astype(np.float64)
    assert np.all(y >= low - 2e-5) and np.all(y <= high + 2e-5)
    assert np.all(y @ C.T >= below - 2e-5 * np.abs(C).sum(axis=1))


def test_without_a_search_nothing_is_kept_and_nothing_changes(transformer, monkeypatch):  # noqa: F811
    net, _, c = transformer
    plain = _plain_transformer(net, c - 0.01, c + 0.01, None, monkeypatch)
    kept = _plain_transformer(net, c - 0.01, c + 0.01, lambda *a: None, monkeypatch)

    def rests(step, seen):
        if step.number not in seen:
            seen[step.number] = step.rest
            for source, _ in step.terms:
                rests(source, seen)
        return [r for r in seen.values() if r is not None]
    assert not rests(plain._step, {}) and len(rests(kept._step, {})) >= 10
    assert all(np.array_equal(a, b) for a, b in zip(plain.ranges(), kept.ranges()))


def test_the_rounding_of_the_maps_of_a_product_with_lines():
    """X Y' = 0 in whole numbers, and rows G with G Y and G' X near 0. All large terms of the pass cancel, so what the
    coefficients of the maps are off is all that is left, and no other cost covers it."""
    rng, needed = np.random.default_rng(0), 0
    for _ in range(60):
        (u, w), (v1, v2) = rng.integers(1, 4000, (2, 2)).astype(float), rng.integers(1, 4000, 2).astype(float)
        X, Y = np.outer(u, [v1, v2]), np.outer(w, [-v2, v1])
        G = rng.normal() * np.outer([-u[1] / u[0], 1.0], [-w[1] / w[0], 1.0])
        assert not np.any(X @ Y.T)
        point = np.concatenate([X.reshape(-1), Y.reshape(-1)])
        box, at = ImplicitStar.from_box(point, point), np.arange(4).reshape(1, 2, 2)
        x, y = box.selected(np.arange(4)), box.selected(np.arange(4, 8))
        out = np.arange(4).reshape(1, 2, 2)
        star = ImplicitStar.combined([(x, GroupedMap(Y[None], out, at, shape=(4, 4))),
                                      (y, GroupedMap(X[None], out.swapaxes(1, 2), at, shape=(4, 4)))], np.zeros(4))
        zero, none = np.zeros((1, 2, 2)), np.zeros((1, 2, 2, 2))
        star._step.rest = ProductRest(x._step, y._step, at, at, X[None], zero, Y[None], zero, none, none, none, zero, zero, [zero, zero])
        lost = []

        def lines(step, g):
            if step.rest is None:
                return None
            lost.append(np.abs(g) @ step.lost)
            return step.rest.instead(g, np.arange(2), np.zeros((1, 2, 2, 2)), np.ones((1, 2, 2)))
        below = bounds_with_lines(star._step, G.reshape(1, 4), lines)
        assert below[0] <= 0.0
        needed += below[0] + lost[0][0] > 0.0
    assert needed > 5


def test_the_rounding_of_a_pass_with_lines():
    """No width at all: only rounding is left, against fractions."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        x = rng.normal(size=6) * 10.0 ** rng.integers(-3, 4, 6)
        box = ImplicitStar.from_box(x, x)
        s = box.affine_map(rng.normal(size=(6, 6)), rng.normal(size=6))
        low, high = s.ranges()
        c, h = 0.5 * (low + high), high - low
        value = _exact_values(s, lambda step: np.zeros(step.dim))
        mean = ImplicitStar.combined([(s, identity(6))], np.zeros(6))
        mean._step.rest = SquareRest(s._step, np.arange(6).reshape(6, 1), c, h, 0.0)        # y_i = x_i^2: a step whose maps are not read
        G = np.abs(rng.normal(size=(5, 6)))
        t = rng.uniform(-1.0, 1.0, (5, 6, 1))
        below = bounds_with_lines(mean._step, G, lambda step, g: None if step.rest is None else step.rest.instead(g, np.arange(6), t))
        exact = _fractions(G) @ (value * value)
        assert all(Fraction(a) <= b for a, b in zip(below, exact))
        assert np.all(below >= np.array([float(v) for v in exact]) * (1 - 1e-12) - 1e-12)
