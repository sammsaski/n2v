"""Regressions for rounding in the set conversions and the directed-rounding
helpers (n2v/sets/star.py, n2v/sets/box.py, n2v/utils/ns_certificate.py).

- ``Star._stored_estimate(s)`` on a star with no predicate box took raw LP
  optima from the configured default solver with no outward pad, so under
  SCS the "over-approximate" range left out feasible points. An LP with no
  optimum (infeasible or unbounded) came back as ``None`` / NaN.
- ``Box.to_zono`` (and so ``Box.to_star`` / ``Star.from_bounds``) used the
  round-to-nearest midpoint and half-width, so the zonotope missed an
  endpoint of the box by an ulp in about half of all boxes.
- ``_mul_dir`` gave NaN for ``0 * inf``, so a Box with an infinite endpoint
  times a zero (constant or endpoint) got NaN bounds. ``_add_dir`` and
  ``_div_dir`` gave NaN for ``inf - inf`` / ``inf / inf``, and ``_div_dir``
  a decided infinite bound for a zero divisor.
- The LP bounds for a star with no predicate box were box-free LPs, which
  get no NS certificate: HiGHS reported a finite optimum for an unbounded
  direction of slope 1e-9, and a pad sized by ``optimum + center`` was far
  below the optimum's own error when the center cancelled it.
- ``Box.single_partition`` ended its last piece an ulp below ``ub``, and
  ``Star.convex_hull`` rounded its center and half-difference to nearest
  and, for an operand whose predicate excludes 0, did not contain the other
  operand at all.

Every check is against exact rationals. Convention: SAT = unsafe (the
unsafe region is ``G y <= g``), UNSAT = safe.
"""

from fractions import Fraction

import numpy as np
import pytest

from n2v.config import config_context
from n2v.reachability.layers._elementwise import scale_sets as _mul_sets_by_constant
from n2v.reachability.layers.mul import product_of_boxes as _mul_boxes
from n2v.sets import Box, Star
from n2v.utils.lpsolver import solve_lp
from n2v.utils.ns_certificate import _add_dir, _div_dir, _mul_dir


def _dot(row, x):
    return sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(row, x))


# ---------------------------------------------------------------------------
# Star._stored_estimate(s) with no predicate box
# ---------------------------------------------------------------------------

@pytest.fixture
def scs_default():
    import cvxpy as cp
    if "SCS" not in cp.installed_solvers():
        pytest.skip("SCS not installed")
    with config_context(lp_solver="SCS"):
        yield


def test_stored_estimate_without_predicate_box_contain_feasible_points(scs_default):
    """``_stored_estimate`` and ``_stored_estimate`` of Stars with no predicate
    box, with SCS as the configured default solver: the value at every LP
    solution point that is exactly feasible (rationals) must lie inside the
    returned range. Catches the interval LPs run on the configured solver
    instead of HiGHS, an optimum taken with no outward pad, and a centre or
    a row read wrongly on this path."""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(10):
        n = 4
        C = np.vstack([np.eye(n), -np.eye(n), rng.normal(size=(4, n))])
        d = np.vstack([np.ones((2 * n, 1)), rng.uniform(0.2, 1.0, (4, 1))])
        V = np.hstack([rng.normal(size=(3, 1)), rng.normal(size=(3, n))])
        S = Star(V, C, d)
        assert S.predicate_lb is None
        lo, hi = S._stored_estimate()
        for i in range(S.dim):
            lo_i, hi_i = tuple(float(b[0]) for b in S._stored_estimate([i]))
            for minimize in (True, False):
                x, _, status, _ = solve_lp(V[i, 1:], A=C, b=d,
                                           lp_solver="highs", minimize=minimize)
                if status != "optimal":
                    continue
                x = np.asarray(x).ravel()
                if any(_dot(r, x) > Fraction(float(di))
                       for r, di in zip(C, d.ravel())):
                    continue    # not exactly feasible: not a witness
                val = Fraction(float(V[i, 0])) + _dot(V[i, 1:], x)
                assert Fraction(float(lo[i])) <= val <= Fraction(float(hi[i]))
                assert Fraction(lo_i) <= val <= Fraction(hi_i)
                checked += 1
    assert checked >= 20


def test_stored_estimate_without_predicate_box_is_never_undecided_or_nan():
    """An infeasible Star and a Star unbounded below, both with no predicate
    box: the interval queries return infinite bounds, never None, NaN or a
    decided finite value, and ``_stored_ranges`` of the infeasible Star falls
    back to them without NaN. Catches an LP with no optimum read as a
    number."""
    # x <= -1 and x >= 1: infeasible, no predicate box.
    S = Star(np.array([[0.0, 1.0]]), np.array([[1.0], [-1.0]]),
             np.array([[-1.0], [-1.0]]))
    assert tuple(float(b[0]) for b in S._stored_estimate([0])) == (-np.inf, np.inf)
    lo, hi = S._stored_estimate()
    assert lo[0] == -np.inf and hi[0] == np.inf
    # The LP range falls back to _stored_estimate when its LP fails.
    lo, hi = S._stored_ranges()
    assert not np.isnan(lo).any() and not np.isnan(hi).any()

    # x <= 1 only: unbounded below. The predicate variable has no finite
    # box, so the max is not trusted either.
    S = Star(np.array([[0.0, 1.0]]), np.array([[1.0]]), np.array([[1.0]]))
    lo_i, hi_i = tuple(float(b[0]) for b in S._stored_estimate([0]))
    assert lo_i == -np.inf and hi_i > 1.0


@pytest.mark.parametrize("eps", [1e-8, 1e-10, 1e-12])
def test_stored_estimate_without_predicate_box_is_unbounded_along_a_small_slope(eps):
    """x = a1 + eps a2 over a2 >= 0 is unbounded above along a slope at or
    below HiGHS's dual tolerance: the upper bound must hold the values at
    a2 = 1e12 and 1e100. Catches a finite optimum of an unbounded LP taken
    as a bound."""
    # x = a1 + eps * a2, a1 in [-1, 1], a2 >= 0: unbounded above, along a
    # slope below HiGHS's dual feasibility tolerance.
    S = Star(np.array([[0.0, 1.0, eps]]),
             np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]]),
             np.array([[1.0], [1.0], [0.0]]))
    lo, hi = S._stored_estimate()
    lo_i, hi_i = tuple(float(b[0]) for b in S._stored_estimate([0]))
    for a2 in (1e12, 1e100):                       # (1, a2) is feasible
        val = Fraction(1) + Fraction(eps) * Fraction(a2)
        # (a Fraction compares exactly with a float, infinities included)
        assert val <= float(hi[0]) and val <= hi_i
    assert lo[0] <= -1.0 and lo_i <= -1.0


def test_stored_estimate_without_predicate_box_survives_center_cancellation():
    """A centre that nearly cancels an LP optimum of about 1e11: the exact
    values at the largest feasible float points must lie inside the range.
    Catches a pad sized by the sum instead of by the optimum, and a centre
    added to nearest."""
    # x = c + f a with q |a| <= 1 and c = -f / q rounded: the maximum is
    # about 0 while the LP optimum is about 1e11.
    rng = np.random.default_rng(0)
    for _ in range(60):
        q = float(rng.choice([3.0, 7.0, 11.0, 0.3, 0.7]))
        f = float(rng.uniform(1e9, 1e11))
        c = -float(Fraction(f) / Fraction(q))
        S = Star(np.array([[c, f]]), np.array([[q], [-q]]),
                 np.array([[1.0], [1.0]]))
        lo_i, hi_i = tuple(float(b[0]) for b in S._stored_estimate([0]))
        lo, hi = S._stored_estimate()
        a = 1.0 / q
        while Fraction(q) * Fraction(a) > 1:       # largest feasible float
            a = np.nextafter(a, -np.inf)
        for alpha in (a, -a):
            val = Fraction(c) + Fraction(f) * Fraction(alpha)
            assert lo_i <= val <= hi_i
            assert float(lo[0]) <= val <= float(hi[0])


def test_stored_estimate_without_predicate_box_keep_constant_rows_exact():
    """A row with no generator is the constant 0.3 exactly, also with no
    predicate box. Catches a constant row padded or replaced by an LP
    bound (the kernels read an exact constant as a constant neuron)."""
    S = Star(np.array([[0.3, 0.0], [0.1, 1.0]]), np.array([[1.0], [-1.0]]),
             np.array([[1.0], [1.0]]))
    lo, hi = S._stored_estimate()
    assert lo[0] == hi[0] == 0.3


# ---------------------------------------------------------------------------
# Box.to_zono
# ---------------------------------------------------------------------------

def _covers(box, c, G):
    """The exact set ``c + G alpha``, ``alpha in [-1, 1]``, contains ``box``."""
    c = np.asarray(c).ravel()
    for i in range(box.dim):
        r = sum(abs(Fraction(float(v))) for v in G[i])
        ci = Fraction(float(c[i]))
        if not (ci - r <= Fraction(float(box.lb[i, 0]))
                and ci + r >= Fraction(float(box.ub[i, 0]))):
            return False
    return True


def test_box_to_zono_contains_the_box_exactly():
    """600 boxes with non-dyadic ends, some straddling 0: the zonotope and
    the Star of each must hold both ends of every coordinate, in rationals.
    Catches a centre and half-width rounded to nearest (an end left out by
    one unit in the last place)."""
    rng = np.random.default_rng(0)
    for t in range(600):
        if t % 2:
            lb = rng.uniform(-10, 10, size=4)
            ub = lb + rng.uniform(0, 1, size=4) * 10.0 ** rng.integers(-15, 1, size=4)
        else:
            # zero-straddling, with independent magnitudes on each side
            lb = -rng.uniform(0, 1, size=4) * 10.0 ** rng.integers(-8, 2, size=4)
            ub = rng.uniform(0, 1, size=4) * 10.0 ** rng.integers(-8, 2, size=4)
        box = Box(lb, ub)
        Z = box.to_zono()
        assert _covers(box, Z.center.reshape(-1, 1), Z.generators)
        S = box.to_star()
        assert _covers(box, S.V[:, 0], S.V[:, 1:])


def test_box_to_zono_edge_cases():
    """An exact midpoint and half-width stay exact, a midpoint whose sum
    overflows stays finite and covers the box, and an infinite end gives
    either a refusal or the form ``outward_center_radius`` documents (the
    centre 0 and an infinite radius), never an infinite or NaN centre.
    Catches an overflow to inf or NaN and a widening of exact boxes. A
    zonotope has no unbounded form, so a refusal (``ValueError`` or
    ``NotImplementedError``, the fix the registry row SET-35 asks of the
    Star built from such a box) keeps the promise too."""
    # Exact midpoint and half-width: unchanged.
    Z = Box([0.0, 0.0, 3.0], [1.0, 2.0, 3.0]).to_zono()
    assert np.array_equal(Z.center, [0.5, 1.0, 3.0])
    assert np.array_equal(Z.generators, [[0.5, 0.0], [0.0, 1.0], [0.0, 0.0]])
    # A midpoint whose sum overflows, and a width near the largest double.
    for lb, ub in (([1e308], [1.7e308]), ([-1.7e308], [1.79e308])):
        box = Box(lb, ub)
        Z = box.to_zono()
        assert np.isfinite(Z.center.reshape(-1, 1)).all() and _covers(box, Z.center.reshape(-1, 1), Z.generators)
    # Unbounded coordinates: a refusal, or a finite center (0, as
    # documented) and an infinite radius.
    try:
        Z = Box([0.0, -np.inf], [np.inf, np.inf]).to_zono()
    except (ValueError, NotImplementedError):
        return
    assert np.array_equal(Z.center, [0.0, 0.0])
    assert np.all(np.abs(Z.generators).sum(axis=1) == np.inf)


def test_box_single_partition_covers_the_box():
    """The pieces of ``single_partition`` start at lb, end at ub exactly and
    share their cut points. Catches a last piece that ends an ulp below ub
    (lb + k * width rounded) and a gap between pieces."""
    rng = np.random.default_rng(0)
    for _ in range(500):
        lb = rng.uniform(-5, 5)
        ub = lb + rng.uniform(0, 3)
        k = int(rng.integers(2, 9))
        parts = Box([lb, 0.0], [ub, 1.0]).single_partition(0, k)
        assert parts[0].lb[0, 0] == lb and parts[-1].ub[0, 0] == ub
        for p, q in zip(parts, parts[1:]):
            assert p.ub[0, 0] == q.lb[0, 0]


def _hull_point(H, S1, S2, a1, a2, lam):
    """``H``'s predicate point (exact rationals) for ``lam`` times the point
    of ``S1`` at ``a1`` plus ``1 - lam`` times that of ``S2`` at ``a2``:
    ``[lam a1, (1 - lam) a2, lam, lam s]``, the slack ``s`` solving each
    inexact center difference exactly."""
    k = H.num_generators - S1.num_generators - S2.num_generators - 1
    s = []
    for j in range(k):
        i = int(np.flatnonzero(H.V[:, -k + j])[0])
        r = (Fraction(float(S1.V[i, 0])) - Fraction(float(S2.V[i, 0]))
             - Fraction(float(H.V[i, S1.num_generators + S2.num_generators + 1])))
        s.append(r / Fraction(float(H.V[i, -k + j])))
    return ([lam * a for a in a1] + [(1 - lam) * a for a in a2] + [lam]
            + [lam * v for v in s])


def _in_star_exactly(H, z, y):
    """``z`` satisfies ``H``'s constraints and maps to ``y``, exactly."""
    for row, di in zip(H.C, H.d.ravel()):
        if _dot_frac(row, z) > Fraction(float(di)):
            return False
    if H.predicate_lb is not None:
        for zi, l, u in zip(z, H.predicate_lb.ravel(), H.predicate_ub.ravel()):
            if not Fraction(float(l)) <= zi <= Fraction(float(u)):
                return False
    return all(Fraction(float(H.V[i, 0])) + _dot_frac(H.V[i, 1:], z) == y[i]
               for i in range(H.dim))


def _dot_frac(row, z):
    return sum(Fraction(float(a)) * zi for a, zi in zip(row, z))


def test_star_convex_hull_contains_both_operands_exactly():
    """Every operand point at a predicate corner is in the convex hull,
    decided exactly with the hull's own predicate point (the slack variable
    solving the rounded centre difference). Catches a centre difference
    rounded with no slack, and a hull that needs 0 to be a feasible
    predicate point of an operand."""
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(40):
        c1, c2 = rng.uniform(-5, 5, 3), rng.uniform(-5, 5, 3)
        # point stars, and box stars
        cases.append((Star(c1.reshape(-1, 1)), Star(c2.reshape(-1, 1))))
        cases.append((Star.from_bounds(c1, c1 + 1e-3),
                      Star.from_bounds(c2, c2 + rng.uniform(0, 1, 3))))
    # A predicate that excludes 0: {10 + a, a in [0.5, 1]} with the point 0.
    far = Star(np.array([[10.0, 1.0]]), np.array([[1.0], [-1.0]]),
               np.array([[1.0], [-0.5]]))
    cases.append((Star(np.array([[0.0]])), far))
    cases.append((far, Star(np.array([[0.0]]))))
    for S1, S2 in cases:
        H = S1.convex_hull(S2)
        for S, which in ((S1, 1), (S2, 0)):
            # the operand's predicate points at the corners of a box that
            # contains its predicate polytope, kept when feasible exactly
            lo, hi = (S.predicate_lb, S.predicate_ub) if S.predicate_lb is not None \
                else (np.full((S.num_generators, 1), 0.5), np.full((S.num_generators, 1), 1.0))
            for corner in (lo, hi):
                a = [Fraction(float(v)) for v in corner.ravel()]
                if any(_dot_frac(r, a) > Fraction(float(di))
                       for r, di in zip(S.C, S.d.ravel())):
                    continue
                y = [Fraction(float(S.V[i, 0])) + _dot_frac(S.V[i, 1:], a)
                     for i in range(S.dim)]
                zeros1 = [Fraction(0)] * S1.num_generators
                zeros2 = [Fraction(0)] * S2.num_generators
                z = (_hull_point(H, S1, S2, a, zeros2, Fraction(1)) if which
                     else _hull_point(H, S1, S2, zeros1, a, Fraction(0)))
                assert _in_star_exactly(H, z, y)


# ---------------------------------------------------------------------------
# Directed-rounding helpers
# ---------------------------------------------------------------------------

_INF = np.inf
_SPECIAL = [0.0, -0.0, 1.0, -1.0, _INF, -_INF, 5e-324, -5e-324, 2.2e-308,
            1.7976931348623157e308, -1.7976931348623157e308, 1e200, -1e200,
            1e-200, 0.1, -0.3, 3.0]


def _exact(op, a, b):
    """``('num', Fraction)``, ``('inf', sign)`` or ``('none',)`` (no value),
    with ``0 * inf = 0``."""
    ia, ib = np.isinf(a), np.isinf(b)
    sa, sb = np.sign(a), np.sign(b)
    if op == "add":
        if not ia and not ib:
            return ("num", Fraction(a) + Fraction(b))
        if ia and ib and sa != sb:
            return ("none",)
        return ("inf", sa if ia else sb)
    if op == "mul":
        if a == 0.0 or b == 0.0:
            return ("num", Fraction(0))
        if not ia and not ib:
            return ("num", Fraction(a) * Fraction(b))
        return ("inf", sa * sb)
    if b == 0.0 or (ia and ib):
        return ("none",)
    if ib:
        return ("num", Fraction(0))
    if ia:
        return ("inf", sa * sb)
    return ("num", Fraction(a) / Fraction(b))


def _is_bound(r, e, d):
    if np.isnan(r):
        return False
    if e[0] == "none":
        return r == d * _INF
    if e[0] == "inf":
        return r == e[1] * _INF if d == e[1] else True
    if np.isinf(r):
        return np.sign(r) == d
    return Fraction(r) <= e[1] if d < 0 else Fraction(r) >= e[1]


@pytest.mark.parametrize("op, fn", [("add", _add_dir), ("mul", _mul_dir),
                                    ("div", _div_dir)])
def test_directed_rounding_is_a_bound_of_the_exact_value(op, fn):
    """``_add_dir``, ``_mul_dir`` and ``_div_dir`` on every pair of special
    values (zeros, infinities, subnormals, the largest floats) and random
    magnitudes from 1e-30 to 1e30, in both directions: each result must be
    on its side of the exact value in rationals (infinite where none
    exists). Catches a direction flipped, an exact case moved, and NaN."""
    rng = np.random.default_rng(1)
    vals = _SPECIAL + list(rng.normal(size=60) * 10.0 ** rng.integers(-30, 30, 60))
    A = np.repeat(vals, len(vals))
    B = np.tile(vals, len(vals))
    for d in (-1.0, 1.0):
        R = fn(A, B, d)
        bad = [(a, b, r) for a, b, r in zip(A, B, R)
               if not _is_bound(float(r), _exact(op, float(a), float(b)), d)]
        assert not bad, bad[:5]


@pytest.mark.parametrize("zero", [0.0, -0.0])
@pytest.mark.parametrize("inf", [np.inf, -np.inf])
def test_zero_times_infinity_is_zero(zero, inf):
    """0 times an infinite end is exactly 0 in both directions and both
    orders, for both signed zeros and infinities. Catches NaN (which holds
    no point) and a nonzero bound."""
    for d in (-1.0, 1.0):
        assert _mul_dir(np.array([zero]), np.array([inf]), d)[0] == 0.0
        assert _mul_dir(np.array([inf]), np.array([zero]), d)[0] == 0.0


def test_box_times_zero_with_infinite_endpoint_has_no_nan_bounds():
    """A Box with an infinite end times a zero constant, and Box products
    with infinite ends: the bounds are exact (0, or the infinite end) with
    no NaN. Catches 0 * inf computed as NaN in the Box product helpers of
    the graph walk."""
    out = _mul_sets_by_constant([Box([0.0, 1.0], [np.inf, 2.0])],
                                np.array([0.0, 1.0]))[0]
    assert np.array_equal(out.lb.ravel(), [0.0, 1.0])
    assert np.array_equal(out.ub.ravel(), [0.0, 2.0])
    out = _mul_boxes(Box([0.0], [1.0]), Box([1.0], [np.inf]))
    assert out.lb[0, 0] == 0.0 and out.ub[0, 0] == np.inf
    out = _mul_boxes(Box([0.0], [0.0]), Box([-np.inf], [np.inf]))
    assert out.lb[0, 0] == 0.0 and out.ub[0, 0] == 0.0
