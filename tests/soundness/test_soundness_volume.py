"""Volume of stars and of unions of sets (``n2v/sets/volume.py``), checked
against volumes known in closed form.

Components: ``star_volume`` (``method='exact'`` and ``method='mc'``),
``union_volume`` (its estimate from one process and from a process pool, and
its two bounds) and ``union_bbox``, each also reached from the exact reach
set of a small ReLU network.

The promise: a volume documented as exact is the volume of the set in output
space, in both directions, whatever the number of predicate variables; a set
that is flat in output space has volume 0; a lower bound is never above the
true volume and an upper bound never below it; a Monte Carlo estimate comes
with an interval that holds the true volume and is at least as wide as the
Hoeffding bound for the requested confidence, the number of samples and the
range of one draw; a union box holds every point of every member.

The oracle is never n2v: volumes of cut parallelograms, simplex corners,
rotated squares and unions (inclusion and exclusion) in
``fractions.Fraction``, polygon vertices from ``tests/_oracles/rational.py``.
Monte Carlo cases fix their seed and request confidence ``1 - 1e-7``, so the
probability that a correct implementation fails one interval check is at most
1e-7 (Hoeffding); a case that rests on another bound states its own figure.
"""

import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy.spatial import QhullError

from n2v.sets import Star
import n2v.sets.volume as volume_module
from n2v.sets.volume import star_volume, union_bbox, union_volume
from n2v.utils.lpsolver import LPFailure
from tests._oracles import rational
from tests.cell_support import reach_model

_CONFIDENCE = 1 - 1e-7


# --------------------------------------------------------------------------- #
# Oracle helpers (no n2v)                                                       #
# --------------------------------------------------------------------------- #
def _hoeffding(scale, n, confidence):
    """Half-width of the two-sided Hoeffding interval of a mean of ``n``
    draws in [0, scale]: 2 exp(-2 n h^2 / scale^2) = 1 - confidence."""
    return float(scale) * math.sqrt(math.log(2 / (1 - confidence)) / (2 * n))


def _assert_interval(estimate, true_volume, scale, n, confidence=_CONFIDENCE):
    """The interval holds the true volume, and on each side it is at least
    the Hoeffding half-width for the requested confidence (``ci_low`` may be
    clipped at 0). ``scale`` is a lower bound on the range of one draw, so
    the check is one-sided: a wider interval is loose, a narrower one is not
    backed by the bound."""
    half = _hoeffding(scale, n, confidence)
    assert estimate.n_samples == n, estimate
    assert (Fraction(float(estimate.ci_low)) <= Fraction(true_volume)
            <= Fraction(float(estimate.ci_high))), (
        f"true volume {float(true_volume)} outside "
        f"[{estimate.ci_low}, {estimate.ci_high}]")
    assert estimate.ci_high - estimate.mean >= half * (1 - 1e-12), (
        f"upper half-width {estimate.ci_high - estimate.mean} below the "
        f"Hoeffding half-width {half}")
    if estimate.mean - half > 0:
        assert estimate.mean - estimate.ci_low >= half * (1 - 1e-12), (
            f"lower half-width {estimate.mean - estimate.ci_low} below the "
            f"Hoeffding half-width {half}")


def _polygon_area(A, b):
    """Area of the bounded polygon ``{x : A x <= b}`` in fractions: vertices
    by exact enumeration, ordered around their centroid, shoelace."""
    verts = rational.vertices(rational.matrix(A), rational.vector(b))
    cx = sum(v[0] for v in verts) / len(verts)
    cy = sum(v[1] for v in verts) / len(verts)
    verts.sort(key=lambda v: math.atan2(float(v[1] - cy), float(v[0] - cx)))
    twice = sum(p[0] * q[1] - q[0] * p[1]
                for p, q in zip(verts, verts[1:] + verts[:1]))
    return abs(twice) / 2


def _box_rows(plb, pub):
    n = len(plb)
    eye = np.eye(n)
    return np.vstack([eye, -eye]), np.concatenate([pub, -np.asarray(plb)])


def _det(B):
    """Determinant in fractions (Laplace expansion; at most 4 x 4 here)."""
    B = [[rational.frac(x) for x in row] for row in B]
    if len(B) == 1:
        return B[0][0]
    return sum((-1) ** j * B[0][j] * _det([row[:j] + row[j + 1:]
                                           for row in B[1:]])
               for j in range(len(B)))


# --------------------------------------------------------------------------- #
# Shapes whose volume is known in closed form                                   #
# --------------------------------------------------------------------------- #
def _cut_parallelogram():
    """x = (5, -7) + [[2, 3], [1, -1]] a, determinant -5 (the basis
    reflects), a in [0.5, 2] x [1, 3] (a predicate box away from [-1, 1]),
    cut by a0 + a1 <= 3.5 and a0 - a1 <= 0.5 (rows with offsets, neither a
    box row). The predicate polygon has vertices (0.5, 1), (1.5, 1),
    (2, 1.5), (0.5, 3), area 7/4, so the volume is 35/4. Its image has the
    vertices (9, -7.5), (11, -6.5), (13.5, -6.5), (15, -9.5): the box
    around the star is [9, 15] x [-9.5, -6.5], area 18."""
    V = np.array([[5.0, 2.0, 3.0], [-7.0, 1.0, -1.0]])
    C = np.array([[1.0, 1.0], [1.0, -1.0]])
    d = np.array([3.5, 0.5])
    plb, pub = np.array([0.5, 1.0]), np.array([2.0, 3.0])
    A, b = _box_rows(plb, pub)
    area = _polygon_area(np.vstack([A, C]), np.concatenate([b, d]))
    true = abs(_det(V[:, 1:])) * area
    if true != Fraction(35, 4):
        pytest.fail(f"the oracle gives {true}, the docstring 35/4")
    return Star(V, C, d, plb, pub), true, Fraction(18)


def _simplex_corner_3d():
    """Basis [[1, 1, 0], [0, 2, 0], [0, 0, -1]] (determinant -2), predicate
    box [1, 2] x [-3, -2] x [0.5, 1.5], cut by a0 - a1 + a2 <= 4.5: the
    corner simplex at (1, -2, 0.5) with three legs of length 1, volume 1/6
    in predicate space, 1/3 in output space. The second row a2 <= 1.5 is
    the box row again. The corner and its three neighbours map to
    (2, -6, -0.5), (3, -6, -0.5), (1, -8, -0.5), (2, -6, -1.5): the box
    around the star has the sides 2, 2 and 1."""
    V = np.array([[3.0, 1.0, 1.0, 0.0], [-2.0, 0.0, 2.0, 0.0],
                  [1.0, 0.0, 0.0, -1.0]])
    C = np.array([[1.0, -1.0, 1.0], [0.0, 0.0, 1.0]])
    d = np.array([4.5, 1.5])
    plb, pub = np.array([1.0, -3.0, 0.5]), np.array([2.0, -2.0, 1.5])
    return Star(V, C, d, plb, pub), Fraction(1, 3), Fraction(4)


def _simplex_corner_4d():
    """Basis [[2, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.5]]
    (determinant 3), predicate box [-1, 0] x [0, 1] x [2, 3] x [0, 1], cut by
    a0 + a1 + a2 + a3 <= 2: the corner simplex with four legs of length 1,
    volume 1/24 in predicate space, 1/8 in output space. The second row
    a0 <= 0 is the box row again. The box around the star has the sides 2,
    1, 1 and 3/2."""
    V = np.array([[0.0, 2.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0, 1.5]])
    C = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    d = np.array([2.0, 0.0])
    plb, pub = np.array([-1.0, 0.0, 2.0, 0.0]), np.array([0.0, 1.0, 3.0, 1.0])
    return Star(V, C, d, plb, pub), Fraction(1, 8), Fraction(3)


_SHAPES = {
    "2d-cut-parallelogram": _cut_parallelogram,
    "3d-simplex-corner": _simplex_corner_3d,
    "4d-simplex-corner": _simplex_corner_4d,
}


def _diamond():
    """|x| + |y| <= 1: x = [[0.5, 0.5], [0.5, -0.5]] a, a in [-1, 1]^2;
    area 2, bounding box [-1, 1]^2 of area 4."""
    V = np.array([[0.0, 0.5, 0.5], [0.0, 0.5, -0.5]])
    return Star(V, None, None, -np.ones(2), np.ones(2))


def _bar():
    """The box [0, 2] x [-0.5, 0.5], area 2. It meets the diamond in
    {0 <= x, |y| <= 0.5, |x| + |y| <= 1}, area 1/2 + 1/4."""
    return Star.from_bounds(np.array([[0.0], [-0.5]]), np.array([[2.0], [0.5]]))


_DIAMOND_BAR_UNION = Fraction(2) + 2 - Fraction(3, 4)      # 13/4
_DIAMOND_BAR_BOX = (np.array([-1.0, -1.0]), np.array([2.0, 1.0]))   # area 6


# --------------------------------------------------------------------------- #
# star_volume                                                                   #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shape", list(_SHAPES))
def test_exact_volume_is_the_closed_form_volume(shape):
    """``method='exact'`` claims the volume: compared both ways with the
    closed form (relative 1e-9 for the rounding of vertex enumeration and
    triangulation). Catches a cut row whose offset changes sign, a lower
    predicate bound read with the wrong sign, a reflecting basis that gives a
    negative volume, a simplex volume divided by 2 instead of d! (the 3-D and
    4-D shapes), and an unused-variable test that drops or keeps the wrong
    variables."""
    star, true, _ = _SHAPES[shape]()
    estimate = star_volume(star, method="exact")
    assert estimate.mean == pytest.approx(float(true), rel=1e-9), estimate
    assert estimate.ci_low == estimate.mean == estimate.ci_high


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_mc_interval_holds_the_closed_form_volume(shape):
    """``method='mc'``: the interval holds the closed form and is no
    narrower than the Hoeffding half-width whose range is the volume of the
    box around the star in output space (a draw is 0 or that volume).
    Catches a membership test that keeps a point meeting any row instead of
    every row, a box volume summed instead of multiplied, a half-width
    without the volume of the box or without the factor 2 of the two-sided
    bound. 20000 draws, one membership call."""
    star, true, scale = _SHAPES[shape]()
    estimate = star_volume(star, method="mc", n_samples=20_000, seed=3,
                           confidence=_CONFIDENCE)
    _assert_interval(estimate, true, scale, 20_000)


@pytest.mark.parametrize("method", ["exact", "mc"])
def test_volume_of_a_star_whose_predicate_box_is_empty_in_one_coordinate(
        method):
    """a1 in [2, 1.5] is empty while a0 in [-1, 1] is not, so the star is
    empty. Catches an emptiness test of the predicate box that requires the
    order in any coordinate instead of in all of them (the Monte Carlo branch
    then samples the inverted interval and returns a negative volume)."""
    star = Star(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), None, None,
                np.array([-1.0, 2.0]), np.array([1.0, 1.5]))
    estimate = star_volume(star, method=method, n_samples=1_000)
    assert estimate.mean == 0.0, estimate
    assert estimate.ci_low <= 0.0 <= estimate.ci_high, estimate


@pytest.mark.parametrize("rows, method", [
    pytest.param("empty", "exact", id="empty-exact"),
    pytest.param("empty", "mc", id="empty-mc"),
    pytest.param("flat", "exact", id="flat-exact"),
])
def test_volume_of_a_star_emptied_or_flattened_by_its_rows_is_zero(rows,
                                                                   method):
    """Rows a0 <= -1/2 and -a0 <= -1/2 leave no point of [-1, 1]^2; rows
    a0 <= 0 and -a0 <= 0 leave the segment a0 = 0, of area 0 under a square
    basis. Catches the offsets of the cut rows read with the wrong sign (the
    rows then keep |a0| <= 1/2), a rejection step that keeps a sample meeting
    any row, and an emptiness check of the vertex enumeration that reads the
    LP's point without looking at its status."""
    offset = -0.5 if rows == "empty" else 0.0
    star = Star(np.array([[1.0, 2.0, 1.0], [-1.0, 0.0, 3.0]]),
                np.array([[1.0, 0.0], [-1.0, 0.0]]),
                np.array([offset, offset]), -np.ones(2), np.ones(2))
    estimate = star_volume(star, method=method, n_samples=2_000,
                           confidence=_CONFIDENCE)
    assert estimate.mean == 0.0, estimate
    assert estimate.ci_low <= 0.0 <= estimate.ci_high, estimate


@pytest.mark.parametrize("method", ["exact", "mc"])
def test_volume_of_a_one_dimensional_star_is_its_length(method):
    """x = 3 - 1.5 a with a in [1, 2.5]: the segment [-0.75, 1.5], length
    9/4. Dimension 1 is a legal input (the reach set of a network with one
    output). Catches a corner list that needs two predicate variables and
    reads its failure as volume 0."""
    star = Star(np.array([[3.0, -1.5]]), None, None, np.array([1.0]),
                np.array([2.5]))
    true = Fraction(9, 4)
    if method == "exact":
        assert star_volume(star, method="exact").mean == pytest.approx(
            float(true), rel=1e-9)
    else:
        estimate = star_volume(star, method="mc", n_samples=2_000,
                               confidence=_CONFIDENCE)
        _assert_interval(estimate, true, Fraction(9, 4), 2_000)


@pytest.mark.parametrize("method, half_width", [
    pytest.param("exact", np.inf, id="exact"),
    pytest.param("mc", np.inf, id="mc"),
    pytest.param("exact", 3.0, id="exact-finite-box"),
    pytest.param("mc", 3.0, id="mc-finite-box"),
])
def test_volume_of_a_star_with_infinite_predicate_bounds(method, half_width):
    """x = [[1, 0.5], [0, 2]] a with |a_i| <= 3 stated by rows and the
    predicate box (-inf, inf)^2, the form the reach of Mul, Pow and the
    set-by-set operations gives a star without a predicate box: the
    parallelogram of area 36 x 2. The volume is due: the predicate box is
    computed from the rows. The same set with the finite predicate box
    [-3, 3]^2 has the same volume."""
    rows = np.vstack([np.eye(2), -np.eye(2)])
    star = Star(np.array([[0.0, 1.0, 0.5], [0.0, 0.0, 2.0]]), rows,
                3.0 * np.ones(4), -half_width * np.ones(2),
                half_width * np.ones(2))
    estimate = star_volume(star, method=method, n_samples=2_000,
                           confidence=_CONFIDENCE)
    if method == "exact":
        assert estimate.mean == pytest.approx(72.0, rel=1e-9)
    else:
        assert estimate.ci_low <= 72.0 <= estimate.ci_high, estimate


@pytest.mark.parametrize("method", ["exact", "mc"])
def test_volume_of_the_reach_set_of_a_layer_with_more_outputs_than_inputs(
        method):
    """A Linear layer from 2 to 3 with weight columns u = (2, 0, 0) and
    v = (1, 3, 4) maps the box [-1, 1] x [0, 2] onto a parallelogram in a
    plane of R^3. Its volume in R^3 is 0, by both methods and from the
    union function. Catches the area of the parallelogram in its own plane
    (40) given as a volume. Reached through ``reach_pytorch_model``, the
    route a user takes."""
    W = [[2, 1], [0, 3], [0, 4]]
    layer = torch.nn.Linear(2, 3)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(W, dtype=torch.float32))
        layer.bias.copy_(torch.tensor([1.0, -1.0, 0.5]))
    sets = reach_model(torch.nn.Sequential(layer),
                       Star.from_bounds(np.array([[-1.0], [0.0]]),
                                        np.array([[1.0], [2.0]])),
                       "approx", "Linear 2 -> 3")
    if len(sets) != 1 or sets[0].dim != 3:
        pytest.fail(f"expected one star of dimension 3, got {sets}")
    estimate = star_volume(sets[0], method=method, n_samples=500)
    assert estimate.mean == 0.0 and estimate.ci_high == 0.0, estimate
    union = union_volume(sets, n_samples=500)
    assert union.mean == 0.0 and union.ci_high == 0.0, union
    assert union.upper == 0.0, union


def _three_generators():
    """x = a0 + a2, y = a1 + a2 with a in [0, 1]^3: the hexagon with the
    corners (0, 0), (1, 0), (2, 1), (2, 2), (1, 2), (0, 1), which is the
    square [0, 2]^2 without two corner triangles of area 1/2: area 3."""
    V = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    return Star(V, None, None, np.zeros(3), np.ones(3)), Fraction(3)


def _third_variable_fixed_by_rows():
    """x = a0 + a2, y = a1 with a in [0, 1]^3 and a2 = 1/2 stated by two
    rows: the square [1/2, 3/2] x [0, 1], area 1. The predicate polytope
    is flat (it lies in the plane a2 = 1/2); the star is not."""
    V = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    C = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    return Star(V, C, np.array([0.5, -0.5]), np.zeros(3), np.ones(3)), Fraction(1)


_WIDE_SHAPES = {
    "three-generators": _three_generators,
    "third-variable-fixed-by-rows": _third_variable_fixed_by_rows,
}


@pytest.mark.parametrize("method", ["exact", "mc"])
@pytest.mark.parametrize("shape", list(_WIDE_SHAPES))
def test_volume_of_a_star_with_more_variables_than_outputs(shape, method):
    """Soundness of the number: the stars that reach returns have more
    predicate variables than outputs, and many predicate points land on one
    output point. The volume is that of the image. Catches the volume of
    the predicate polytope times one scale factor (1.41 for the rectangle
    [0, 2] x [0, 1] written with three variables) and a flat predicate
    polytope read as a flat star. 1500 draws: membership is one LP per
    point."""
    star, true = _WIDE_SHAPES[shape]()
    estimate = star_volume(star, method=method, n_samples=1_500, seed=4,
                           confidence=_CONFIDENCE)
    if method == "exact":
        assert estimate.mean == pytest.approx(float(true), rel=1e-9), estimate
        assert Fraction(estimate.lower) <= true <= Fraction(estimate.upper)
    else:
        assert estimate.method == "mc", estimate
        assert (Fraction(estimate.ci_low) <= true
                <= Fraction(estimate.ci_high)), estimate


_HEXAGON = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
_EMPTY = {
    "inverted-box": lambda: Star(
        _HEXAGON, None, None, np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 0.5])),
    "row-without-a-variable": lambda: Star(
        _HEXAGON, np.array([[0.0, 0.0, 0.0]]), np.array([-1.0]),
        np.zeros(3), np.ones(3)),
    "rows-that-contradict": lambda: Star(
        _HEXAGON, np.array([[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]]),
        np.array([0.5, -1.0]), np.zeros(3), np.ones(3)),
}


@pytest.mark.parametrize("shape", list(_EMPTY))
def test_an_empty_star_has_volume_zero_by_both_methods(shape):
    """Soundness of the number: the hexagon of ``_three_generators``
    (area 3), emptied in three ways: the box of its third variable is
    inverted; a row 0 <= -1 that no variable enters; the rows
    a0 + a1 <= 1/2 and a0 + a1 >= 1. Each has volume 0 with no interval by
    both methods, and gives a union no volume. Catches an inverted box read
    backwards (area 2), a row without a variable dropped (area 3), and an
    empty star that is sampled and comes back with an interval above
    0."""
    star = _EMPTY[shape]()
    for method in ("exact", "mc"):
        estimate = star_volume(star, method=method, n_samples=300)
        assert estimate.mean == 0.0 and estimate.ci_high == 0.0, (
            method, estimate)
        assert estimate.upper == 0.0, (method, estimate)
    union = union_volume([star], n_samples=300)
    assert union.mean == 0.0 and union.upper == 0.0, union


@pytest.mark.parametrize("step", ["lp", "hull"])
def test_a_failed_step_of_the_exact_method_is_an_error_not_a_volume(
        step, monkeypatch):
    """Soundness of the number: an LP of the corner placement that gives
    no answer, or a hull that cannot be measured, ends the exact method
    with an error that says so. Catches a failure read as an empty polytope
    and reported as volume 0 (how a star with one predicate variable got
    volume 0), and a failed LP whose point is used."""
    star, _, _ = _cut_parallelogram()
    if step == "lp":
        monkeypatch.setattr(
            volume_module, "solve_lp",
            lambda *args, **kwargs: (None, None, "failed",
                                     {"detail": "planted"}))
        error, word = LPFailure, "failed"
    else:
        def no_hull(points):
            raise QhullError("planted")
        monkeypatch.setattr(volume_module, "ConvexHull", no_hull)
        error, word = RuntimeError, "method='mc'"
    with pytest.raises(error, match=word):
        star_volume(star, method="exact")


# --------------------------------------------------------------------------- #
# union_volume: the bounds that do not rest on the sample                       #
# --------------------------------------------------------------------------- #
def test_sound_lower_volume_is_the_largest_members_exact_volume():
    """The documented value is the largest member's exact volume, moved
    down by the rounding margin: the cut parallelogram (35/4), listed
    first, then a box of area 6 inside the parallelogram's plane but
    disjoint from it. Compared both ways (relative 1e-9) and named by
    ``meta['largest_member']``. Catches member volumes taken by Monte Carlo
    instead of ``method='exact'`` (sampling error on a cut star) and a
    largest member that names the last member."""
    big, true, _ = _cut_parallelogram()
    small = Star.from_bounds(np.array([[0.0], [0.0]]), np.array([[2.0], [3.0]]))
    estimate = union_volume([big, small], n_samples=100)
    assert estimate.lower == pytest.approx(float(true), rel=1e-9), estimate
    assert estimate.meta["largest_member"] == 0, estimate.meta


_FLAT = Star.from_bounds(np.array([[0.0], [2.0], [0.0]]),
                         np.array([[1.0], [2.0], [3.0]]))


@pytest.mark.parametrize("members, true", [
    pytest.param("two-boxes", Fraction(3, 16), id="two-boxes"),
    pytest.param("flat-and-box", Fraction(1, 8), id="flat-and-box"),
])
def test_sound_lower_volume_is_not_above_the_union_volume(members, true):
    """A lower bound may be loose, never above the volume of the union.
    ``two-boxes``: [0, 1/2]^3 and [0, 1/4] x [0, 1] x [0, 1/2], volume
    1/8 + 1/8 - 1/16 by inclusion and exclusion.
    ``flat-and-box``: the box [0, 1] x {2} x [0, 3], which has volume 0 in
    R^3, and [0, 1/2]^3: the union's volume in R^3 is 1/8. Catches a bound
    that takes the maximum over member volumes of different dimensions (the
    flat member's area 3)."""
    cube = Star.from_bounds(np.zeros((3, 1)), 0.5 * np.ones((3, 1)))
    other = (_FLAT if members == "flat-and-box" else
             Star.from_bounds(np.zeros((3, 1)),
                              np.array([[0.25], [1.0], [0.5]])))
    lower = union_volume([other, cube], n_samples=100).lower
    assert Fraction(lower) <= true, (
        f"lower bound {lower} on a volume of {float(true)}")


@pytest.mark.parametrize("hi", [
    pytest.param((0.5, 0.75), id="dyadic"),
    pytest.param((0.1, 0.3), id="non-dyadic"),
    pytest.param((0.1, 0.2), id="non-dyadic-value-above"),
])
def test_sound_lower_volume_is_not_above_the_exact_volume_of_the_stored_set(
        hi):
    """The exact volume of the set the star stores, |det| of its basis times
    its predicate box volume, in fractions from the stored floats, and the
    bound compared with zero slack. Catches a member volume rounded to
    nearest and used as the bound: 0.030000000000000016 for the box
    [0, 0.1] x [0, 0.3], whose stored set has volume 0.02999999999999999889
    in fractions, when the volume is the determinant times the box; and
    0.020000000000000004 for the box [0, 0.1] x [0, 0.2], which is the
    value of the hull of the corners and lies above the volume of the
    stored set."""
    star = Star.from_bounds(np.zeros((2, 1)), np.array(hi).reshape(2, 1))
    if star.C.shape[0] != 4:
        pytest.fail("from_bounds no longer gives the four box rows alone")
    box = Fraction(1)
    for lo_k, hi_k in zip(star.predicate_lb.ravel(), star.predicate_ub.ravel()):
        box *= Fraction(hi_k) - Fraction(lo_k)
    exact = abs(_det(star.V[:, 1:])) * box
    lower = union_volume([star], n_samples=100).lower
    assert Fraction(lower) <= exact, (
        f"lower bound {lower!r} above the exact volume {float(exact)!r}")


@pytest.mark.parametrize("case", ["diamond-and-bar", "two-copies",
                                  "two-apart", "two-boxes-3d",
                                  "one-member-not-listed"])
def test_union_bounds_hold_the_union_volume(case):
    """Soundness of the two bounds: lower <= volume of the union <= upper,
    in fractions, and the upper bound is not above the smaller of the sum
    of the members and the box around the union (relative 1e-9 for the
    rounding margins). ``two-copies`` is the case where the members' sum
    (2) is twice the volume (1) and the box (1) decides; ``two-apart`` the
    one where the box (36) is loose and the sum (2) decides. In
    ``one-member-not-listed`` the box [0, 1] x [0, 5] is written with
    eleven predicate variables, so its exact volume is not computed for a
    union: the members have no sum, and the box around the union (85/2)
    is the upper bound. Catches the sum of the members given as the volume
    or as the only upper bound, a lower bound that adds members up, an
    upper bound taken from the largest member, and a member that was not
    measured counted as 0 in the sum (upper bound 1/4 for a union of
    volume 21/4)."""
    unit = lambda x, y: Star.from_bounds(                     # noqa: E731
        np.array([[x], [y]], dtype=float), np.array([[x + 1.0], [y + 1.0]]))
    eleven = np.hstack([np.zeros((2, 1)), [[1.0] + [0.0] * 10,
                                           [0.0] + [0.5] * 10]])
    members, true, total, box = {
        "one-member-not-listed": (
            [Star(eleven, None, None, np.zeros(11), np.ones(11)),
             Star.from_bounds(np.array([[8.0], [0.0]]),
                              np.array([[8.5], [0.5]]))],
            Fraction(21, 4), None, Fraction(85, 2)),
        "diamond-and-bar": ([_diamond(), _bar()], _DIAMOND_BAR_UNION,
                            Fraction(4), Fraction(6)),
        "two-copies": ([unit(0, 0), unit(0, 0)], Fraction(1), Fraction(2),
                       Fraction(1)),
        "two-apart": ([unit(0, 0), unit(5, 5)], Fraction(2), Fraction(2),
                      Fraction(36)),
        "two-boxes-3d": (
            [Star.from_bounds(np.zeros((3, 1)), 0.5 * np.ones((3, 1))),
             Star.from_bounds(np.zeros((3, 1)),
                              np.array([[0.25], [1.0], [0.5]]))],
            Fraction(3, 16), Fraction(1, 4), Fraction(1, 4)),
    }[case]
    estimate = union_volume(members, n_samples=200, seed=0)
    assert Fraction(estimate.lower) <= true <= Fraction(estimate.upper), (
        f"{estimate.lower} <= {float(true)} <= {estimate.upper} fails")
    tightest = box if total is None else min(total, box)
    assert Fraction(estimate.upper) <= tightest * (1 + Fraction(1, 10**9)), (
        f"upper bound {estimate.upper}: the members add up to {total}, the "
        f"box around the union has {float(box)}")


# --------------------------------------------------------------------------- #
# union_volume: the estimate; union_bbox                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bbox", [
    pytest.param(None, id="union-box"),
    pytest.param((np.array([-2.0, -1.5]), np.array([2.5, 1.5])),
                 id="given-box"),
])
def test_union_mc_interval_holds_the_union_volume(bbox):
    """The diamond and the bar overlap (union 13/4 by inclusion and
    exclusion); the diamond fills half of its own bounding box, so the
    pre-filter box is not the set. The interval must hold 13/4 and be no
    narrower than Hoeffding with the volume of the sampling box as range
    (the exact union box, area 6, or the given box, area 13.5). Catches a
    containment test that is skipped (every pre-filter candidate counted),
    a sample in the overlap counted twice, a given box read as (hi, lo), a
    half-width without the box volume or at the default confidence instead
    of the requested one."""
    estimate = union_volume(
        [_diamond(), _bar()], bbox=bbox, n_samples=3_000, batch_size=1_000,
        seed=1, confidence=_CONFIDENCE)
    scale = Fraction(6) if bbox is None else Fraction(27, 2)
    _assert_interval(estimate, _DIAMOND_BAR_UNION, scale, 3_000)


def test_union_mc_in_worker_processes_holds_the_union_volume():
    """The process-pool path (``n_workers=2``, two chunks of 1500 draws):
    the same promise as the serial path. Catches a worker that counts a
    sample once per containing star, a star rebuilt in the worker with its
    predicate upper bound taken from the lower one, and a pool loop that
    keeps one chunk's count instead of the sum. Spawning two interpreters
    costs about 5 s; there is no cheaper route into the workers."""
    estimate = union_volume(
        [_diamond(), _bar()], n_samples=3_000, batch_size=1_500, seed=2,
        confidence=_CONFIDENCE, n_workers=2)
    assert estimate.meta["n_workers"] == 2, estimate.meta
    _assert_interval(estimate, _DIAMOND_BAR_UNION, Fraction(6), 3_000)


def test_union_mc_holds_the_union_volume_with_a_flat_member():
    """A union of the diamond and a flat star (the diagonal segment from
    (-1, -1) to (1, 1), whose bounding box has area 4) has volume 2, and
    the interval must hold it. Catches a membership test that calls the
    points beside the segment members."""
    segment = Star(np.array([[0.0, 1.0], [0.0, 1.0]]), None, None,
                   -np.ones(1), np.ones(1))
    estimate = union_volume(
        [_diamond(), segment], n_samples=300, batch_size=300, seed=0,
        confidence=_CONFIDENCE)
    assert estimate.ci_low <= 2.0 <= estimate.ci_high, estimate


def test_union_bbox_holds_every_vertex_of_every_member():
    """Members that are not boxes, in an order where the last member is
    extreme in no direction: the cut parallelogram (x in [9, 15], y in
    [-9.5, -6.5]), the diamond and the bar. Every vertex, in fractions,
    lies in the returned box with zero slack. Catches a lower corner
    overwritten by each member instead of merged by minimum, and an upper
    corner merged from the members' lower bounds."""
    para, _, _ = _cut_parallelogram()
    lo, hi = union_bbox([para, _diamond(), _bar()])
    A, b = _box_rows(np.array([0.5, 1.0]), np.array([2.0, 3.0]))
    alphas = rational.vertices(
        rational.matrix(np.vstack([A, para.C])),
        rational.vector(np.concatenate([b, para.d.ravel()])))
    points = [tuple(rational.frac(para.V[i, 0])
                    + rational.dot(rational.vector(para.V[i, 1:]), a)
                    for i in range(2)) for a in alphas]
    points += [(1, 0), (-1, 0), (0, 1), (0, -1),              # diamond
               (0, Fraction(-1, 2)), (2, Fraction(1, 2))]      # bar
    for p in points:
        for k in range(2):
            assert Fraction(lo[k]) <= p[k] <= Fraction(hi[k]), (
                f"vertex {tuple(map(float, p))} outside [{lo}, {hi}]")


# --------------------------------------------------------------------------- #
# The public route: the exact reach set of a ReLU network                       #
# --------------------------------------------------------------------------- #
def test_volume_of_the_exact_reach_set_of_a_relu_network():
    """y = W2 relu(W1 x + b1) + b2 on the box [-1, 2] x [-1.5, 1], reached
    with ``method='exact'``. Pieces with an inactive neuron map onto
    segments (volume 0), so the image has area |det W2| |det W1| times the
    area of {x in the box : W1 x + b1 >= 0}, a polygon whose area the oracle
    computes in fractions. The exact volumes of the pieces sum to it (the
    pieces partition the box), the two bounds of the union hold it, and
    the Monte Carlo interval on the union holds it. Catches any volume
    function wrong on the stars a reach returns: rows with offsets, flat
    pieces, several members."""
    W1, b1 = [[1.0, 0.5], [-0.5, 1.0]], [0.25, -0.5]
    W2, b2 = [[2.0, -1.0], [0.5, 1.0]], [1.0, -3.0]
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.ReLU(),
                                torch.nn.Linear(2, 2))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor(W1))
        model[0].bias.copy_(torch.tensor(b1))
        model[2].weight.copy_(torch.tensor(W2))
        model[2].bias.copy_(torch.tensor(b2))
    lo, hi = np.array([-1.0, -1.5]), np.array([2.0, 1.0])
    stars = reach_model(model, Star.from_bounds(lo.reshape(2, 1),
                                                hi.reshape(2, 1)),
                        "exact", "affine-ReLU-affine")
    A, b = _box_rows(lo, hi)
    active = _polygon_area(np.vstack([A, -np.array(W1)]),
                           np.concatenate([b, b1]))
    true = abs(_det(W2)) * abs(_det(W1)) * active
    total = sum(star_volume(s, method="exact").mean for s in stars)
    assert total == pytest.approx(float(true), rel=1e-9), (total, true)
    estimate = union_volume(stars, n_samples=1_500, batch_size=1_500,
                            seed=0, confidence=_CONFIDENCE)
    assert Fraction(estimate.lower) <= true <= Fraction(estimate.upper), (
        estimate, true)
    assert estimate.ci_low <= true <= estimate.ci_high, (estimate, true)
