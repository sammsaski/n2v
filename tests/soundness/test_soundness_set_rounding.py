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
"""

import itertools
from fractions import Fraction

import numpy as np
import pytest

from n2v.sets import ImageStar, ImageZono, Star, Zono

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
    return cls.from_bounds(lb.reshape(_SHAPE), ub.reshape(_SHAPE), *_SHAPE)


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
