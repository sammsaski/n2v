"""Tests for n2v.sets.volume."""

import numpy as np
import pytest

from n2v.sets import (Box, GraphStar, Hexatope, ImageStar, ImageZono, Octatope,
                      ProbabilisticBox, Zono)
from n2v.sets.star import Star
from n2v.sets.volume import (
    VolumeEstimate,
    star_volume,
    union_bbox,
    union_volume,
)


def _axis_aligned_star(lo, hi):
    """Identity-basis Star whose image is the axis-aligned box [lo, hi]."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    dim = lo.shape[0]
    V = np.zeros((dim, dim + 1))
    V[:, 0] = 0.5 * (lo + hi)  # offset at center
    V[:, 1:] = np.diag(0.5 * (hi - lo))  # basis scales alpha in [-1, 1]
    plb = -np.ones(dim)
    pub = np.ones(dim)
    return Star(V=V, C=None, d=None, predicate_lb=plb, predicate_ub=pub)


class TestVolumeEstimateDataclass:
    def test_construct_with_required_fields(self):
        v = VolumeEstimate(
            mean=1.0, se=0.1, ci_low=0.8, ci_high=1.2,
            method='mc', n_samples=100,
        )
        assert v.mean == 1.0
        assert v.method == 'mc'
        assert v.meta == {}

    def test_construct_deterministic(self):
        v = VolumeEstimate(
            mean=1.0, se=None, ci_low=1.0, ci_high=1.0,
            method='exact', n_samples=None,
            meta={'notes': 'rank-deficient'},
        )
        assert v.se is None
        assert v.n_samples is None
        assert v.meta['notes'] == 'rank-deficient'


class TestUnionBbox:
    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            union_bbox([])

    def test_single_star_matches_star_box(self):
        s = _axis_aligned_star([-1.0, -2.0], [3.0, 4.0])
        lo, hi = union_bbox([s])
        np.testing.assert_allclose(lo, [-1.0, -2.0], atol=1e-8)
        np.testing.assert_allclose(hi, [3.0, 4.0], atol=1e-8)

    def test_two_disjoint_boxes(self):
        a = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        b = _axis_aligned_star([3.0, 3.0], [5.0, 5.0])
        lo, hi = union_bbox([a, b])
        np.testing.assert_allclose(lo, [0.0, 0.0], atol=1e-8)
        np.testing.assert_allclose(hi, [5.0, 5.0], atol=1e-8)

    def test_nested_boxes(self):
        outer = _axis_aligned_star([-2.0, -2.0], [2.0, 2.0])
        inner = _axis_aligned_star([-0.5, -0.5], [0.5, 0.5])
        lo, hi = union_bbox([outer, inner])
        np.testing.assert_allclose(lo, [-2.0, -2.0], atol=1e-8)
        np.testing.assert_allclose(hi, [2.0, 2.0], atol=1e-8)

    def test_inconsistent_dims_raises(self):
        a = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        b = _axis_aligned_star([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        with pytest.raises(ValueError):
            union_bbox([a, b])


class TestStarVolumeMC:
    def test_identity_unit_box_2d(self):
        s = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        v = star_volume(s, method='mc', n_samples=50_000, seed=0)
        assert v.method == 'mc'
        assert v.n_samples == 50_000
        assert v.ci_low <= 1.0 <= v.ci_high

    def test_identity_unit_box_3d(self):
        s = _axis_aligned_star([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        v = star_volume(s, method='mc', n_samples=100_000, seed=0)
        assert v.ci_low <= 1.0 <= v.ci_high

    def test_determinant_scaling(self):
        # Star whose image is [0,2] x [0,3] x [0,5]; vol = 30.
        s = _axis_aligned_star([0.0, 0.0, 0.0], [2.0, 3.0, 5.0])
        v = star_volume(s, method='mc', n_samples=200_000, seed=0)
        assert v.ci_low <= 30.0 <= v.ci_high

    def test_half_box_via_cd(self):
        # [-1,1]^2 cut by alpha[0] >= 0 -> upper half, box_vol = 4, vol = 2.
        dim = 2
        V = np.zeros((dim, dim + 1))
        V[:, 1:] = np.eye(dim)
        plb = -np.ones(dim)
        pub = np.ones(dim)
        # alpha[0] >= 0 <=> -alpha[0] <= 0 <=> C=[[-1, 0]], d=[0].
        C = np.array([[-1.0, 0.0]])
        d = np.array([0.0])
        s = Star(V=V, C=C, d=d, predicate_lb=plb, predicate_ub=pub)
        v = star_volume(s, method='mc', n_samples=100_000, seed=0)
        assert v.ci_low <= 2.0 <= v.ci_high

    def test_empty_predicate_box(self):
        dim = 2
        V = np.zeros((dim, dim + 1))
        V[:, 1:] = np.eye(dim)
        plb = np.array([1.0, 1.0])
        pub = np.array([-1.0, -1.0])
        s = Star(V=V, C=None, d=None, predicate_lb=plb, predicate_ub=pub)
        v = star_volume(s, method='mc', n_samples=1_000, seed=0)
        assert v.mean == 0.0

    def test_rank_deficient_returns_zero(self):
        # 2D output with a 2x2 rank-1 basis. Image is a line, measure 0.
        V = np.zeros((2, 3))
        V[:, 1:] = np.array([[1.0, 0.0], [1.0, 0.0]])  # rank 1
        s = Star(V=V, C=None, d=None, predicate_lb=-np.ones(2), predicate_ub=np.ones(2))
        v = star_volume(s, method='mc', n_samples=1_000, seed=0)
        assert v.mean == 0.0
        assert 'rank-deficient' in v.meta.get('notes', '')

    def test_invalid_method_raises(self):
        s = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        with pytest.raises(ValueError):
            star_volume(s, method='bogus')


class TestStarVolumeExact:
    def test_identity_unit_box_2d(self):
        s = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        v = star_volume(s, method='exact')
        assert v.method == 'exact'
        assert v.se is None
        np.testing.assert_allclose(v.mean, 1.0, atol=1e-6)

    def test_identity_unit_box_3d(self):
        s = _axis_aligned_star([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        v = star_volume(s, method='exact')
        np.testing.assert_allclose(v.mean, 1.0, atol=1e-6)

    def test_determinant_scaling_3d(self):
        s = _axis_aligned_star([0.0, 0.0, 0.0], [2.0, 3.0, 5.0])
        v = star_volume(s, method='exact')
        np.testing.assert_allclose(v.mean, 30.0, atol=1e-6)

    def test_half_box_via_cd_2d(self):
        dim = 2
        V = np.zeros((dim, dim + 1))
        V[:, 1:] = np.eye(dim)
        C = np.array([[-1.0, 0.0]])
        d = np.array([0.0])
        s = Star(V=V, C=C, d=d, predicate_lb=-np.ones(dim), predicate_ub=np.ones(dim))
        v = star_volume(s, method='exact')
        np.testing.assert_allclose(v.mean, 2.0, atol=1e-6)

    def test_empty_predicate_returns_zero(self):
        dim = 2
        V = np.zeros((dim, dim + 1))
        V[:, 1:] = np.eye(dim)
        s = Star(
            V=V, C=None, d=None,
            predicate_lb=np.array([1.0, 1.0]),
            predicate_ub=np.array([-1.0, -1.0]),
        )
        v = star_volume(s, method='exact')
        assert v.mean == 0.0

    def test_rank_deficient_returns_zero(self):
        V = np.zeros((2, 3))
        V[:, 1:] = np.array([[1.0, 0.0], [1.0, 0.0]])
        s = Star(V=V, C=None, d=None, predicate_lb=-np.ones(2), predicate_ub=np.ones(2))
        v = star_volume(s, method='exact')
        assert v.mean == 0.0


class TestStarVolumeUnusedPredicates:
    """A predicate variable that no basis vector and no constraint row uses
    leaves the set unchanged, so its box must not scale the volume.
    Star.fresh_from_bounds leads with such a variable (box [0, t], t in
    (1, 2)), which made the volume t times too large."""

    @pytest.mark.parametrize('method', ['mc', 'exact'])
    def test_fresh_from_bounds_matches_from_bounds(self, method):
        lb, ub = np.zeros(2), np.array([1.0, 2.0])
        s = Star.fresh_from_bounds(lb, ub)
        assert float(s.predicate_ub[0, 0]) > 1.0
        v = star_volume(s, method=method, n_samples=2_000, seed=0)
        np.testing.assert_allclose(v.mean, 2.0, rtol=1e-9)

    @pytest.mark.parametrize('method', ['mc', 'exact'])
    def test_zero_width_unused_variable(self, method):
        s = _axis_aligned_star([0.0, 0.0], [1.0, 2.0])
        V = np.hstack([s.V, np.zeros((2, 1))])
        s = Star(V=V, C=None, d=None, predicate_lb=np.array([-1.0, -1.0, 3.0]),
                 predicate_ub=np.array([1.0, 1.0, 3.0]))
        v = star_volume(s, method=method, n_samples=2_000, seed=0)
        np.testing.assert_allclose(v.mean, 2.0, rtol=1e-9)


class TestStarVolumeMCExactAgreement:
    def test_ci_contains_exact_across_random_stars(self):
        """20 random full-rank 3D Stars: MC 99% CI should contain exact
        for at least 18/20 (with some slack for 1% tail events)."""
        rng = np.random.default_rng(123)
        dim = 3
        covered = 0
        for _ in range(20):
            basis = rng.normal(size=(dim, dim))
            while abs(np.linalg.det(basis)) < 0.2:
                basis = rng.normal(size=(dim, dim))
            V = np.zeros((dim, dim + 1))
            V[:, 0] = rng.uniform(-1, 1, size=dim)
            V[:, 1:] = basis
            plb = rng.uniform(-1.0, 0.0, size=dim)
            pub = rng.uniform(0.0, 1.0, size=dim)
            # Optional C/d that is feasible at alpha=0.
            s = Star(V=V, C=None, d=None, predicate_lb=plb, predicate_ub=pub)
            ex = star_volume(s, method='exact').mean
            mc = star_volume(s, method='mc', n_samples=50_000, seed=0)
            if mc.ci_low <= ex <= mc.ci_high:
                covered += 1
        assert covered >= 18, f"CI coverage {covered}/20 too low"


class TestUnionVolume:
    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            union_volume([])

    # 3000 samples: the Hoeffding 99 % half-width is 0.030 in fraction, 0.067
    # in volume for the half-overlap case, so 1.5, 1.75 and 2.0 stay separated
    # at a tenth of the LP count of the original 30k-40k samples.
    def test_single_star_matches_star_volume(self):
        s = _axis_aligned_star([0.0, 0.0], [2.0, 3.0])
        v_single = star_volume(s, method='exact').mean
        v_union = union_volume(
            [s], n_samples=3_000, batch_size=1_000, seed=0,
        )
        assert v_union.method == 'mc'
        assert v_union.ci_low <= v_single <= v_union.ci_high

    def test_two_disjoint_boxes_equals_sum(self):
        a = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])  # vol 1
        b = _axis_aligned_star([5.0, 5.0], [6.0, 6.0])  # vol 1
        v = union_volume([a, b], n_samples=3_000, batch_size=1_000, seed=0)
        assert v.ci_low <= 2.0 <= v.ci_high

    def test_two_identical_equals_one(self):
        a = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        b = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        v = union_volume([a, b], n_samples=3_000, batch_size=1_000, seed=0)
        assert v.ci_low <= 1.0 <= v.ci_high

    def test_two_half_overlap(self):
        # Squares [0,1]^2 and [0.5, 1.5]^2. Union = 2 - 0.25 = 1.75.
        a = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        b = _axis_aligned_star([0.5, 0.5], [1.5, 1.5])
        v = union_volume([a, b], n_samples=3_000, batch_size=1_000, seed=0)
        assert v.ci_low <= 1.75 <= v.ci_high

    def test_honors_provided_bbox(self):
        # Provide a bbox that's bigger than the union; volume should still
        # come back as ~1 (frac shrinks, bbox_vol grows -> product same).
        s = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        lo = np.array([-5.0, -5.0])
        hi = np.array([6.0, 6.0])
        v = union_volume(
            [s], bbox=(lo, hi), n_samples=40_000, batch_size=5_000, seed=0,
        )
        assert v.ci_low <= 1.0 <= v.ci_high


class TestUnionLowerBound:
    """``lower`` of a union: the largest exact volume of a member. A few
    draws are enough here, since the bound does not rest on them."""

    def test_single_star_matches_star_exact_volume(self):
        s = _axis_aligned_star([0.0, 0.0], [2.0, 3.0])
        exact = star_volume(s, method='exact').mean
        lower = union_volume([s], n_samples=100).lower
        np.testing.assert_allclose(lower, exact, atol=1e-6)

    def test_two_identical_equals_one(self):
        a = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        b = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        v = union_volume([a, b], n_samples=100).lower
        np.testing.assert_allclose(v, 1.0, atol=1e-6)

    def test_max_star_picks_larger(self):
        a = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])  # vol 1
        b = _axis_aligned_star([0.0, 0.0], [2.0, 3.0])  # vol 6
        v = union_volume([a, b], n_samples=100)
        np.testing.assert_allclose(v.lower, 6.0, atol=1e-6)
        assert v.meta['largest_member'] == 1

    def test_lower_bound_below_mc_for_disjoint_union(self):
        a = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])  # vol 1
        b = _axis_aligned_star([5.0, 5.0], [6.0, 6.0])  # vol 1
        v = union_volume(
            [a, b], n_samples=20_000, batch_size=5_000, seed=0,
        )
        assert v.lower <= v.ci_high


def _cut_parallelogram():
    """x = (5, -7) + [[2, 3], [1, -1]] a, a in [0.5, 2] x [1, 3], cut by
    a0 + a1 <= 3.5 and a0 - a1 <= 0.5: area 35/4 in the box
    [9, 15] x [-9.5, -6.5] around it, so about 49 % of that box, and one
    Monte Carlo draw is 0 or the area 18 of the box."""
    return Star(V=np.array([[5.0, 2.0, 3.0], [-7.0, 1.0, -1.0]]),
                C=np.array([[1.0, 1.0], [1.0, -1.0]]), d=np.array([3.5, 0.5]),
                predicate_lb=np.array([0.5, 1.0]), predicate_ub=np.array([2.0, 3.0]))


def _diamond_and_bar():
    """|x| + |y| <= 1 and the box [0, 2] x [-0.5, 0.5]."""
    diamond = Star(V=np.array([[0.0, 0.5, 0.5], [0.0, 0.5, -0.5]]), C=None,
                   d=None, predicate_lb=-np.ones(2), predicate_ub=np.ones(2))
    return [diamond, _axis_aligned_star([0.0, -0.5], [2.0, 0.5])]


class TestMonteCarloUnitValues:
    """Values of the Monte Carlo estimates that do not decide whether the
    interval holds the volume, computed by hand: the standard error, the
    number of draws, the seed."""

    def test_star_volume_standard_error_is_the_binomial_error_of_the_volume(self):
        """se = sqrt(f (1 - f) / n) times the range of one draw, with f the
        inside fraction. The range is the area of the sampled box, which is
        the box [9, 15] x [-9.5, -6.5] around the star (area 18) moved
        outward by the margin of the star's bounds. Catches the standard
        error of the inside fraction reported as that of the volume, and a
        sampled box that is not the box around the star."""
        v = star_volume(_cut_parallelogram(), method='mc', n_samples=4_000,
                        seed=0)
        lo, hi = v.meta['bbox']
        scale = float(np.prod(np.subtract(hi, lo)))
        assert scale == pytest.approx(18.0, rel=1e-5)
        frac = v.mean / scale
        if not 0.0 < frac < 1.0:
            pytest.fail(f"inside fraction {frac}: the case needs one in (0, 1)")
        assert v.se == pytest.approx(
            np.sqrt(frac * (1 - frac) / 4_000) * scale, rel=1e-9)

    def test_union_standard_error_is_the_binomial_error_of_the_volume(self):
        """With the sampling box [-1, 2] x [-1, 1] (area 6) given: se =
        sqrt(f (1 - f) / n) times 6. Catches the standard error of the
        inside fraction reported as that of the volume."""
        v = union_volume(
            _diamond_and_bar(), bbox=(np.array([-1.0, -1.0]),
                                      np.array([2.0, 1.0])),
            n_samples=2_000, batch_size=2_000, seed=0)
        frac = v.mean / 6.0
        if not 0.0 < frac < 1.0:
            pytest.fail(f"inside fraction {frac}: the case needs one in (0, 1)")
        assert v.se == pytest.approx(
            np.sqrt(frac * (1 - frac) / 2_000) * 6.0, rel=1e-9)

    def test_last_partial_batch_draws_only_the_remaining_samples(self):
        """1100 draws in batches of 500: two full batches and one of 100.
        Catches a last batch that draws a full batch (1500 reported, and an
        interval computed for draws that were not asked for)."""
        v = union_volume(_diamond_and_bar(), n_samples=1_100,
                         batch_size=500, seed=0)
        assert v.n_samples == 1_100

    def test_seed_selects_the_draws(self):
        """Ten seeds give ten independent estimates of an inside fraction
        near 0.58 from 1000 draws: the chance that all ten agree is below
        0.026^9 < 1e-14. Eight seeds of the union estimate (fraction near
        0.54 from 300 draws) all agree with chance below 0.047^7 < 1e-9. The
        same seed gives the same estimate. Catches a sampler of either
        function seeded with a constant instead of ``seed``."""
        star = _cut_parallelogram()
        means = [star_volume(star, method='mc', n_samples=1_000, seed=k).mean
                 for k in range(10)]
        assert len(set(means)) > 1, means
        assert star_volume(star, method='mc', n_samples=1_000,
                           seed=4).mean == means[4]
        union = [union_volume(_diamond_and_bar(), n_samples=300,
                              batch_size=300, seed=k).mean
                 for k in range(8)]
        assert len(set(union)) > 1, union

    @pytest.mark.parametrize('function, n_samples, confidence', [
        pytest.param('star', 1, 0.99, id='star-one-draw'),
        pytest.param('star', 0, 0.99, id='star-no-draws'),
        pytest.param('star', 100, 1.0, id='star-confidence-one'),
        pytest.param('union', 1, 0.99, id='union-one-draw'),
        pytest.param('union', 0, 0.99, id='union-no-draws'),
    ])
    def test_a_request_without_a_finite_interval_is_refused_or_unbounded(
            self, function, n_samples, confidence):
        """No draws, or confidence 1, admit no finite Hoeffding interval.
        The call must refuse with ``ValueError`` or return an
        interval that holds the area 6 of [0, 2] x [0, 3]. One draw at 99 %
        is the passing neighbour: its half-width 6 sqrt(ln(200) / 2) = 9.8
        exceeds the range of a draw, so its interval holds 6 whatever the
        draw. Catches a zero option value read as a division by zero."""
        box = Star.from_bounds(np.zeros((2, 1)), np.array([[2.0], [3.0]]))
        try:
            if function == 'star':
                v = star_volume(box, method='mc', n_samples=n_samples,
                                confidence=confidence)
            else:
                v = union_volume([box], n_samples=n_samples,
                                 batch_size=10, confidence=confidence)
        except ValueError:
            return
        assert v.ci_low <= 6.0 <= v.ci_high, v

    @pytest.mark.parametrize('method', ['exact', 'mc'])
    def test_empty_star_has_volume_zero(self, method):
        """A star whose rows ask a_1 <= -1 and a_1 >= 1 holds no point,
        although its V is an ordinary 2 x 3 matrix and its predicate box is
        finite. Catches an empty-star test that looks only at V."""
        star = Star(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                    np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([[-1.0], [-1.0]]),
                    -2.0 * np.ones((2, 1)), 2.0 * np.ones((2, 1)))
        v = star_volume(star, method=method, n_samples=100)
        assert v.mean == 0.0 and v.ci_high == 0.0, v

    @pytest.mark.parametrize('method', ['exact', 'mc'])
    def test_star_of_dimension_zero_has_volume_zero(self, method):
        """Unit test of star_volume: a star with no entry (V is 0 x 1) has
        volume 0. Catches a volume that reads the first entry of a star
        that has none."""
        v = star_volume(Star(np.zeros((0, 1))), method=method, n_samples=100)
        assert v.mean == 0.0 and v.ci_high == 0.0, v


class TestUnionLargestMember:
    def test_max_star_names_the_largest_member_when_it_comes_first(self):
        """[[0, 2] x [0, 3], [0, 1]^2]: the bound is 6 and names member 0.
        Catches a largest member that is updated for every member, not only
        for a larger one, and so names the last member."""
        big = _axis_aligned_star([0.0, 0.0], [2.0, 3.0])
        small = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
        v = union_volume([big, small], n_samples=100)
        assert v.meta['largest_member'] == 0, v.meta
        assert v.lower == pytest.approx(6.0, rel=1e-9)


class TestVolumeZeroRegimes:
    def test_sound_lower_of_members_of_volume_zero_is_zero(self):
        """A star emptied by its predicate box and the diagonal segment of a
        rank-deficient square basis: no member has volume, so the bound is 0
        and names no member. Catches a largest member that is named
        anyway."""
        empty = Star(V=np.hstack([np.zeros((2, 1)), np.eye(2)]), C=None,
                     d=None, predicate_lb=np.array([-1.0, 2.0]),
                     predicate_ub=np.array([1.0, 1.5]))
        flat = Star(V=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]), C=None,
                    d=None, predicate_lb=-np.ones(2), predicate_ub=np.ones(2))
        v = union_volume([empty, flat], n_samples=100)
        assert v.mean == 0.0 and v.lower == 0.0 and v.upper == 0.0, v
        assert v.meta['largest_member'] is None, v.meta

    def test_union_of_a_star_with_a_zero_width_coordinate_has_volume_zero(self):
        """[0, 1] x {2} x [0, 3]: the union box has volume 0, so the union
        has volume 0 with an interval [0, 0]. Catches a box volume that is
        not the product of the widths (a sum gives 4, and every draw of the
        flat box lies in the flat star)."""
        flat = Star.from_bounds(np.array([[0.0], [2.0], [0.0]]),
                                np.array([[1.0], [2.0], [3.0]]))
        v = union_volume([flat], n_samples=200, batch_size=200)
        assert v.mean == 0.0 and v.ci_high == 0.0, v


# --------------------------------------------------------------------------- #
# API: volume() of every set type, and what the functions refuse                #
# --------------------------------------------------------------------------- #
_LB, _UB = np.array([-1.0, 0.5]), np.array([2.0, 1.75])     # area 3.75


def _column(values):
    return np.asarray(values, dtype=float).reshape(-1, 1)


_SETS = {
    'Box': lambda: Box(_LB, _UB),
    'Star': lambda: Star.from_bounds(_column(_LB), _column(_UB)),
    'Zono': lambda: Zono.from_bounds(_column(_LB), _column(_UB)),
    'Hexatope': lambda: Hexatope.from_bounds(_column(_LB), _column(_UB)),
    'Octatope': lambda: Octatope.from_bounds(_column(_LB), _column(_UB)),
    'ImageStar': lambda: ImageStar.from_bounds(
        _LB.reshape(1, 2, 1), _UB.reshape(1, 2, 1), shape=(1, 2, 1)),
    'ImageZono': lambda: ImageZono.from_bounds(
        _LB.reshape(1, 2, 1), _UB.reshape(1, 2, 1), shape=(1, 2, 1)),
    'GraphStar': lambda: GraphStar.from_bounds(_LB.reshape(1, 2), _UB.reshape(1, 2)),
}


class TestVolumeOfEverySetType:
    """API: every sound set type answers ``volume()`` with the same
    result type."""

    @pytest.mark.parametrize('kind', list(_SETS))
    def test_volume_of_the_same_box_as_each_set_type(self, kind):
        v = _SETS[kind]().volume()
        assert isinstance(v, VolumeEstimate)
        assert v.method == 'exact' and v.se is None and v.n_samples is None
        assert v.mean == pytest.approx(3.75, rel=1e-9)
        assert v.lower <= 3.75 <= v.upper
        assert v.upper - v.lower <= 1e-9

    @pytest.mark.parametrize('kind', list(_SETS))
    def test_sampled_volume_of_each_set_type(self, kind):
        v = _SETS[kind]().volume(method='mc', n_samples=500, seed=1)
        assert v.method == 'mc' and v.n_samples == 500
        assert v.ci_low <= 3.75 <= v.ci_high

    def test_flat_and_unbounded_boxes(self):
        """A box with an entry of width 0 has volume 0, also where another
        entry is unbounded; any other unbounded box has an infinite
        volume."""
        assert Box(np.array([0.0, 1.0]), np.array([2.0, 1.0])).volume().mean == 0.0
        assert Box(np.array([0.0, 1.0]), np.array([np.inf, 1.0])).volume().mean == 0.0
        assert Box(np.array([0.0, 1.0]), np.array([np.inf, 2.0])).volume().mean == np.inf

    def test_with_no_method_named_the_size_of_the_star_chooses(self):
        """Ten predicate variables that move the points: the corners are
        listed. Eleven: the volume is sampled. Eleven of which one is fixed
        by its box: listed."""
        basis = np.ones((2, 11)) + np.eye(2, 11)
        ten = Star(np.hstack([np.zeros((2, 1)), basis[:, :10]]), None, None,
                   np.zeros(10), np.ones(10))
        eleven = Star(np.hstack([np.zeros((2, 1)), basis]), None, None,
                      np.zeros(11), np.ones(11))
        fixed = Star(eleven.V, None, None, np.zeros(11),
                     np.concatenate([np.ones(10), [0.0]]))
        assert ten.volume().method == 'exact'
        assert eleven.volume(n_samples=50).method == 'mc'
        assert fixed.volume().method == 'exact'
        assert fixed.volume().mean == pytest.approx(ten.volume().mean, rel=1e-9)


_SQUARE = _axis_aligned_star([0.0, 0.0], [1.0, 1.0])
_CUBE = _axis_aligned_star([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
# x <= 3 and nothing else: not bounded.
_HALF_PLANE = Star(np.hstack([np.zeros((2, 1)), np.eye(2)]),
                   np.array([[1.0, 0.0]]), np.array([[3.0]]))


class TestRefusals:
    """API: an argument that a volume function cannot use is refused with
    ``ValueError`` or ``TypeError`` and a message that names it. The word
    is asked for so that an error from deeper in the computation, which
    can have the same type, is not taken for the refusal."""

    @pytest.mark.parametrize('call, word', [
        pytest.param(lambda: star_volume(_SQUARE, method='mc', confidence=1.5),
                     'confidence', id='confidence-above-one'),
        pytest.param(lambda: star_volume(_SQUARE, method='mc', n_samples=-5),
                     'n_samples', id='negative-draws'),
        pytest.param(lambda: star_volume(_HALF_PLANE, method='exact'),
                     'unbounded', id='unbounded-star-exact'),
        pytest.param(lambda: star_volume(_HALF_PLANE, method='mc'),
                     'not bounded', id='unbounded-star-sampled'),
        pytest.param(lambda: union_volume([_HALF_PLANE], n_samples=10),
                     'unbounded', id='unbounded-union'),
        pytest.param(lambda: union_volume([_SQUARE, _CUBE]),
                     'one dimension', id='two-dimensions'),
        pytest.param(lambda: union_volume([_SQUARE], batch_size=0),
                     'batch_size', id='batch-of-no-points'),
        pytest.param(lambda: union_volume([_SQUARE], n_workers=0),
                     'n_workers', id='no-worker'),
        pytest.param(lambda: union_volume(
            [_SQUARE], bbox=(np.ones(2), np.zeros(2))), 'bbox',
            id='bbox-inverted'),
        pytest.param(lambda: union_volume(
            [_SQUARE], bbox=(np.zeros(3), np.ones(3))), 'bbox',
            id='bbox-of-three'),
        pytest.param(lambda: Box(_LB, _UB).volume(method='bogus'),
                     'method', id='box-unknown-method'),
    ])
    def test_value_that_cannot_be_used(self, call, word):
        with pytest.raises(ValueError, match=word):
            call()

    @pytest.mark.parametrize('call, word', [
        pytest.param(lambda: union_volume(
            [_SQUARE, ProbabilisticBox(np.zeros(2), np.ones(2), 100, 99, 0.1)]),
            'sound sets', id='probabilistic-member'),
        pytest.param(lambda: union_volume([_SQUARE, np.zeros(2)]),
                     'sound sets', id='member-that-is-no-set'),
        pytest.param(lambda: star_volume(_SQUARE, method='mc', n_samples='many'),
                     'n_samples', id='draws-not-a-number'),
    ])
    def test_type_that_cannot_be_used(self, call, word):
        with pytest.raises(TypeError, match=word):
            call()
