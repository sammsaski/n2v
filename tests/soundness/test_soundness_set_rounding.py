"""The rounding of the set operations on float64 data: the affine map, the
Minkowski sum and the half-space cut of a Star, a Zono, an ImageStar and an
ImageZono.

An operation computes the arrays of its result in float64, so the stored
arrays can miss points of the exact result. A set carries a rounding radius
for that, and bounds() and contains() read it. The cells here hold the
operations to what a caller sees: the exact image of a point of the input,
computed in rationals, lies inside bounds() and is accepted by contains().
No reference comes from n2v.

The data makes the rounding large. A first map adds a bias near 1e8 and a
second map takes the same bias away. The exact image is the first map
without its bias, at a size near 1. The stored result is off by about 1e-8
there, where the outward rounding of a bound moves it by 1e-16. A result
whose bounds or membership ignored the rounding of the maps fails these
cells by eight orders of magnitude, on one side of every entry. A third map
only moves the entries around (or multiplies each by 1), which rounds
nothing: what the result knows about its rounding it must have kept from
the two maps before.

The cut is asked with a bias near 1e11, which puts the stored set about 1e-5
from the exact one. An LP solver calls a system feasible that is violated by
less than about 1e-7, so at 1e-8 a cut that has lost every point would still
be answered as if it had one.

Membership is asked for the float nearest to an exact point, which lies half
a unit in the last place from it, with a tolerance of two such units.

The last cell holds the rule for a linear map that a layer applies without
writing it as a matrix (radius_after_linear_map) to the same promise, on
sums of products added in two orders.
"""

import itertools
from fractions import Fraction

import numpy as np
import pytest

from n2v.sets import ImageStar, ImageZono, Star, Zono
from n2v.sets._rounding import radius_after_linear_map
from tests._oracles import rational as R

_SHAPE = (2, 2, 1)
_DIM = 4
_KINDS = ["Star", "Zono", "ImageStar", "ImageZono"]


def _frac(values):
    return [Fraction(float(v)) for v in np.asarray(values, dtype=np.float64).reshape(-1)]


def _data(kind, size):
    """A box, the weight of the first map and its bias near size. An
    ImageStar is mapped entry by entry, so its weight is one factor per
    entry; the other kinds take a full matrix."""
    rng = np.random.default_rng(20261208 + _KINDS.index(kind))
    lb, ub = rng.uniform(-1.5, -0.5, _DIM), rng.uniform(0.5, 1.5, _DIM)
    factor = rng.uniform(0.5, 1.5, _DIM)
    W = np.diag(factor)
    if kind != "ImageStar":
        W = W + rng.uniform(-0.25, 0.25, (_DIM, _DIM))
    return lb, ub, W, rng.uniform(0.5 * size, 1.5 * size, _DIM)


def _box_set(kind, lb, ub):
    if kind == "Star":
        return Star.from_bounds(lb.reshape(-1, 1), ub.reshape(-1, 1))
    if kind == "Zono":
        return Zono.from_bounds(lb.reshape(-1, 1), ub.reshape(-1, 1))
    cls = ImageStar if kind == "ImageStar" else ImageZono
    return cls.from_bounds(lb.reshape(_SHAPE), ub.reshape(_SHAPE), shape=_SHAPE)


def _cancelled(kind, size=1e8):
    """The set of the box mapped by x -> W x + bias with a bias near size,
    then by x -> x - bias, then by a map that rounds nothing: the entries in
    reverse order, or for an ImageStar each entry times 1. With it, the exact
    image of every vertex of the box."""
    lb, ub, W, bias = _data(kind, size)
    start = _box_set(kind, lb, ub)
    rows = [_frac(row) for row in W]
    if kind == "ImageStar":
        result = start.affine_map(np.diag(W).copy(), bias.reshape(_SHAPE)).affine_map(np.ones(_DIM), -bias)
        result = result.affine_map(np.ones(_DIM))
    else:
        # an ImageZono maps to a flat Zono
        result = start.affine_map(W, bias).affine_map(np.eye(_DIM), -bias)
        result = result.affine_map(np.eye(_DIM)[::-1].copy())
        rows = rows[::-1]
    images = [[sum(w * x for w, x in zip(row, vertex)) for row in rows]
              for vertex in itertools.product(*zip(_frac(lb), _frac(ub)))]
    return result, images


def _assert_holds(computed, points, what):
    """Every rational point lies inside bounds() and its nearest float is a
    member."""
    lo, hi = computed.bounds()
    shape = np.shape(lo)
    lo, hi = _frac(lo), _frac(hi)
    for point in points:
        outside = [i for i, (v, a, b) in enumerate(zip(point, lo, hi)) if not a <= v <= b]
        assert not outside, (
            f"{what}: bounds() leave out an exact point in entry {outside[0]}: {float(point[outside[0]])!r} is "
            f"outside [{float(lo[outside[0]])!r}, {float(hi[outside[0]])!r}]")
        nearest = np.array([float(v) for v in point])
        tol = 2.0 * float(np.max(np.spacing(np.abs(nearest))))
        assert bool(computed.contains(nearest.reshape(shape), tol=tol)), (
            f"{what}: contains() rejects the float nearest to an exact point, {nearest.tolist()}")


@pytest.mark.parametrize("kind", _KINDS)
def test_maps_whose_biases_cancel_hold_the_exact_image(kind):
    """The exact image of every vertex of the box lies inside bounds() of the
    mapped set and is a member of it. Catches an affine map that does not
    account for its rounding, a map that forgets the rounding of the maps
    before it, and bounds or a membership test that do not read it."""
    result, images = _cancelled(kind)
    _assert_holds(result, images, f"{kind}, maps")


@pytest.mark.parametrize("kind", _KINDS)
def test_a_sum_with_a_rounded_set_holds_every_exact_sum(kind):
    """The Minkowski sum of an exact set and the mapped set holds the sum of
    a vertex of each. Catches a sum that drops the rounding of an operand."""
    result, images = _cancelled(kind)
    low, high = np.full(_DIM, -0.25), np.full(_DIM, 0.5)
    other = _box_set("Zono" if kind == "ImageZono" else kind, low, high)
    total = other.minkowski_sum(result)
    sums = [[a + b for a, b in zip(corner, image)]
            for corner in (_frac(low), _frac(high)) for image in images]
    _assert_holds(total, sums, f"{kind}, sum")


@pytest.mark.parametrize("kind", ["Star", "ImageStar"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_cut_of_a_rounded_set_keeps_the_exact_points_of_the_half_space(kind, sign):
    """A half-space that the exact image only touches, at the vertex where
    the first entry is smallest (or largest, for the other sign): the cut is
    not empty and holds the image of that vertex. The stored set lies about
    1e-5 to one side of the exact one, so for one of the two signs no stored
    point satisfies the row as it is given. Catches a cut that is not widened
    by the rounding, which calls a set empty that has a point."""
    result, images = _cancelled(kind, size=1e11)
    image = min(images, key=lambda y: Fraction(sign) * y[0])
    value = Fraction(sign) * image[0]
    g = float(value)
    if Fraction(g) < value:
        g = float(np.nextafter(g, np.inf))
    H = np.zeros((1, _DIM))
    H[0, 0] = sign
    cut = result.intersect_half_space(H, np.array([[g]]))
    assert not cut.is_empty(), f"{kind}, cut with sign {sign}: the cut is called empty and holds the image of a vertex"
    _assert_holds(cut, [image], f"{kind}, cut with sign {sign}")


_ETA = 2.0 ** -1074


def _rounded_sum(weights, x, bias, order):
    """sum_j w_j x_j + bias in float64, one rounding per product and per
    addition. "forward" starts from the bias and adds the products in their
    order; "reverse" adds them from the last and the bias at the end."""
    products = [float(w) * float(v) for w, v in zip(weights, x)]
    if order == "forward":
        total = float(bias)
        for p in products:
            total += p
        return total
    total = 0.0
    for p in reversed(products):
        total += p
    return total + float(bias)


def _upward(value):
    """The smallest float at or above a rational."""
    f = float(value)
    return f if Fraction(f) >= value else float(np.nextafter(f, np.inf))


def _linear_case(case):
    """A small linear map with a bias, and a set c + V a, lb <= a <= ub, with
    a rounding radius r that is not 0. "mixed": weights that are 0, 1 or -1
    at random places, row 0 a single 1 and row 1 a single -1, each with a
    bias. "long-row": 64 weights per row. "subnormal": center, generators,
    radius and bias in the subnormal range, where products lose to
    underflow. "unit-row": a center and generators of 0 under one row of
    two 1s, with the radius entries 1 and 2^-60, whose sum no float64
    holds."""
    rng = np.random.default_rng(["mixed", "long-row", "subnormal", "unit-row"].index(case) + 7)
    k = 2
    lb, ub = rng.uniform(-1.5, -0.5, k), rng.uniform(0.5, 1.5, k)
    if case == "unit-row":
        return (np.ones((1, 2)), np.zeros(1), np.zeros(2), np.zeros((2, k)), lb, ub,
                np.array([1.0, 2.0 ** -60]))
    if case == "subnormal":
        m, n = 5, 6
        c = rng.integers(-40, 41, n) * _ETA
        V = rng.integers(-40, 41, (n, k)) * _ETA
        r = rng.integers(1, 9, n) * _ETA
        W = rng.uniform(0.05, 0.95, (m, n)) * rng.choice([-1.0, 1.0], (m, n))
        b = rng.integers(-40, 41, m) * _ETA
        b[0] = 0.0
        return W, b, c, V, lb, ub, r
    m, n = (4, 64) if case == "long-row" else (6, 5)
    c = rng.uniform(-2.0, 2.0, n) * 10.0 ** rng.integers(-3, 4, n)
    V = rng.uniform(-1.0, 1.0, (n, k))
    r = rng.uniform(0.0, 1e-9, n)
    W = rng.uniform(-1.0, 1.0, (m, n))
    b = rng.uniform(-1e3, 1e3, m)
    b[-1] = 0.0
    if case == "mixed":
        choice = rng.random((m, n))
        W = np.where(choice < 0.2, 0.0, np.where(choice < 0.35, 1.0, np.where(choice < 0.5, -1.0, W)))
        W[0], W[1] = 0.0, 0.0
        W[0, 1], W[1, 3] = 1.0, -1.0
    return W, b, c, V, lb, ub, r


@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("case", ["mixed", "long-row", "subnormal", "unit-row"])
def test_a_linear_map_without_its_matrix_stays_within_its_radius(case, order):
    """Soundness test of radius_after_linear_map. A linear map with a bias is
    applied to the center and the generators of a set as float64 sums of
    products, in one of two orders, and its radius is asked with the counts
    of the weights and the sums scale and spread computed the same way. For
    every vertex a of the predicate box and every entry, the exact image of
    the stored point c + V a, computed in rationals, plus |W| r for the
    input radius, lies within the returned radius of the stored point
    c' + V' a of the result. The image of a is affine in a, so the vertices
    decide for the whole box.

    Catches a rule that drops the radius of the input, one that ignores the
    bias in its count of terms (a single 1 or -1 with a bias rounds once),
    one that does not count the products lost to underflow, and one that
    takes the rounded sum of the input radii as it is (it can lie below
    the true sum)."""
    W, b, c, V, lb, ub, r = _linear_case(case)
    reach = np.maximum(np.abs(lb), np.abs(ub))
    Wq, bq, cq, Vq, rq = R.matrix(W), R.vector(b), R.vector(c), R.matrix(V), R.vector(r)
    reach_q = R.vector(reach)
    magnitude = [_upward(abs(cj) + R.dot([abs(v) for v in row], reach_q)) for cj, row in zip(cq, Vq)]
    weight = _upward(1 + sum(reach_q))

    center = np.array([_rounded_sum(row, c, bi, order) for row, bi in zip(W, b)])
    generators = np.array([[_rounded_sum(row, V[:, j], 0.0, order) for j in range(V.shape[1])]
                           for row in W])
    scale = np.array([_rounded_sum(np.abs(row), magnitude, abs(bi), order) for row, bi in zip(W, b)])
    spread = np.array([_rounded_sum(np.abs(row), r, 0.0, order) for row in W])
    terms = np.count_nonzero(W, axis=1)
    products = terms - np.count_nonzero(np.abs(W) == 1.0, axis=1)
    radius = radius_after_linear_map(scale, spread, terms, products, weight, b != 0.0)

    carried = [R.dot([abs(w) for w in row], rq) for row in Wq]
    for a in itertools.product(*zip(R.vector(lb), R.vector(ub))):
        point = [cj + R.dot(row, a) for cj, row in zip(cq, Vq)]
        for i, row in enumerate(Wq):
            exact = R.dot(row, point) + bq[i]
            stored = R.frac(center[i]) + R.dot(R.vector(generators[i]), a)
            off = abs(exact - stored) + carried[i]
            assert off <= R.frac(radius[i]), (
                f"{case}, {order} sum: entry {i} at the predicate point {[float(v) for v in a]} is "
                f"{float(off)!r} from the stored point, beyond the radius {radius[i]!r}")
