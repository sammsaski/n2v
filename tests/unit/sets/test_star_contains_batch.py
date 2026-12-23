"""Tests for Star.contains on one point and on a batch of points."""

from fractions import Fraction

import numpy as np
import pytest

from n2v.sets.star import Star
from tests._oracles import rational


def _identity_star(dim, lb=-1.0, ub=1.0, C=None, d=None):
    """Star whose image is the hyperbox [lb, ub]^dim (identity basis)."""
    V = np.zeros((dim, dim + 1))
    V[:, 1:] = np.eye(dim)
    plb = np.full(dim, lb)
    pub = np.full(dim, ub)
    return Star(V=V, C=C, d=d, predicate_lb=plb, predicate_ub=pub)


class TestSinglePoint:
    def test_interior_point_is_contained(self):
        s = _identity_star(2)
        assert s.contains(np.array([0.0, 0.0])) is True

    def test_boundary_point_is_contained(self):
        s = _identity_star(2)
        assert s.contains(np.array([1.0, 0.0])) is True

    def test_faraway_point_is_not_contained(self):
        s = _identity_star(2)
        assert s.contains(np.array([5.0, 0.0])) is False

    def test_column_point_shape_accepted(self):
        s = _identity_star(2)
        assert s.contains(np.array([[0.0], [0.0]])) is True

    @pytest.mark.parametrize("point", ["finite-far", "non-finite"])
    def test_point_far_outside_or_not_finite_is_not_contained(self, point):
        """A point far outside the box [-1, 3] x [2, 5], and points with a NaN or an infinite entry, are not members of a bounded set: ``contains`` answers False, or refuses a point that is not finite with ``ValueError``. The finite point is the passing neighbour. Catches a membership test that a NaN passes."""
        s = Star.from_bounds(np.array([-1.0, 2.0]), np.array([3.0, 5.0]))
        points = ([[100.0, 3.0]] if point == "finite-far"
                  else [[np.nan, 3.0], [1.0, np.nan], [np.inf, 3.0], [-np.inf, 3.0]])
        for p in points:
            try:
                answer = s.contains(np.array(p))
            except ValueError:
                assert point == "non-finite", "a finite point was refused"
                continue
            assert not answer, f"Star.contains({p}) is True"


class TestBatch:
    def test_batch_shape_output(self):
        s = _identity_star(3)
        X = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        r = s.contains(X)
        assert isinstance(r, np.ndarray)
        assert r.dtype == bool
        assert r.shape == (3,)
        np.testing.assert_array_equal(r, np.array([True, False, True]))

    def test_batch_vs_single_on_identity(self):
        rng = np.random.default_rng(0)
        s = _identity_star(3)
        X = rng.uniform(-1.5, 1.5, size=(200, 3))
        single = np.array([s.contains(X[i]) for i in range(X.shape[0])])
        batch = s.contains(X)
        np.testing.assert_array_equal(single, batch)
        # Independent truth: the star is the box [-1, 1]^3.
        np.testing.assert_array_equal(batch, np.all(np.abs(X) <= 1, axis=1))

    def test_batch_vs_single_on_cd_star(self):
        """Predicate [-1,1]^3 intersected with {alpha[0] + alpha[1] <= 0.5}."""
        rng = np.random.default_rng(1)
        s = _identity_star(3)
        s.C = np.array([[1.0, 1.0, 0.0]])
        s.d = np.array([0.5])
        X = rng.uniform(-1.5, 1.5, size=(200, 3))
        single = np.array([s.contains(X[i]) for i in range(X.shape[0])])
        batch = s.contains(X)
        np.testing.assert_array_equal(single, batch)
        # Independent truth: the box [-1, 1]^3 with x0 + x1 <= 1/2, decided
        # in rationals (the random points are never within rounding of the
        # boundary).
        truth = [all(abs(Fraction(v)) <= 1 for v in x)
                 and Fraction(x[0]) + Fraction(x[1]) <= Fraction(1, 2)
                 for x in X]
        np.testing.assert_array_equal(batch, truth)

    def test_batch_wrong_second_dim_raises(self):
        s = _identity_star(2)
        with pytest.raises(ValueError):
            s.contains(np.array([[0.0, 0.0, 0.0]]))

    def test_input_of_rank_three_raises(self):
        """A point array of three axes cannot be read as a point or a batch:
        ``ValueError``, not a guess."""
        s = _identity_star(2)
        with pytest.raises(ValueError):
            s.contains(np.zeros((1, 2, 1)))

class TestAgainstExactMembership:
    def test_contains_matches_exact_membership_on_random_square_stars(self):
        """Stars with a random square basis of full rank, random rows and a
        random box: `contains` agrees with exact membership in rationals of
        the same arrays (no n2v code) on random points, which are never
        within rounding of the boundary."""
        rng = np.random.default_rng(42)
        dim = 3
        for trial in range(10):
            basis = rng.normal(size=(dim, dim))
            # guarantee full rank
            while abs(np.linalg.det(basis)) < 0.1:
                basis = rng.normal(size=(dim, dim))
            V = np.zeros((dim, dim + 1))
            V[:, 0] = rng.normal(size=dim)
            V[:, 1:] = basis
            plb = rng.uniform(-1.0, 0.0, size=dim)
            pub = rng.uniform(0.0, 1.0, size=dim)
            # Random C/d that is satisfiable at alpha=0.
            nC = rng.integers(0, 3)
            if nC > 0:
                C = rng.normal(size=(nC, dim))
                d = np.abs(rng.normal(size=nC)) + 0.5  # keep alpha=0 feasible
            else:
                C = None; d = None
            s = Star(V=V, C=C, d=d, predicate_lb=plb, predicate_ub=pub)
            X = rng.uniform(-3.0, 3.0, size=(50, dim))
            member = rational.Membership(rational.star(s))
            truth = np.array([member(x) for x in X])
            np.testing.assert_array_equal(
                s.contains(X), truth, err_msg=f'trial={trial}')

    def test_wide_basis_is_answered(self):
        """More predicate variables than entries (three generators in the
        plane): the center and the corner (1.5, 1.5) are members; (1.5, -1.5)
        is a corner of the bounding box and no member, and (1.5625, 0.5)
        lies 1/16 beyond the side x <= 1.5, which is no side of the image of
        the predicate box under the pseudoinverse."""
        V = np.zeros((2, 4))
        V[:, 1:] = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]])
        s = Star(V=V, C=None, d=None, predicate_lb=-np.ones(3), predicate_ub=np.ones(3))
        X = np.array([[0.0, 0.0], [1.5, 1.5], [1.5, -1.5], [1.5625, 0.5]])
        np.testing.assert_array_equal(s.contains(X), [True, True, False, False])

    def test_dependent_generators_are_answered(self):
        """Two parallel generators (a segment in space, and a segment in the
        plane): a point of the segment is a member; a point beside it and a
        point beyond its end are not."""
        V = np.zeros((3, 3))
        V[:, 1] = [1.0, 2.0, 0.5]
        V[:, 2] = [2.0, 4.0, 1.0]
        tall = Star(V=V, C=None, d=None, predicate_lb=-np.ones(2), predicate_ub=np.ones(2))
        np.testing.assert_array_equal(
            tall.contains(np.array([[3.0, 6.0, 1.5], [3.0, 6.0, 1.75], [3.5, 7.0, 1.75]])),
            [True, False, False])
        W = np.array([[0.0, 1.0, 2.0], [0.0, 0.5, 1.0]])
        square = Star(V=W, C=None, d=None, predicate_lb=-np.ones(2), predicate_ub=np.ones(2))
        np.testing.assert_array_equal(
            square.contains(np.array([[1.0, 0.5], [1.0, 0.75], [4.0, 2.0]])),
            [True, False, False])


class TestTolerance:
    def test_tol_accepts_a_point_no_farther_outside_than_tol(self):
        """The box [-1, 3] x [2, 5]: (3.1, 3) is 0.1 outside above, and
        (-1.1, 3) is 0.1 outside below. Each is rejected with the default
        tolerance 0 and with 0.05, and accepted with 0.2."""
        s = Star.from_bounds(np.array([-1.0, 2.0]), np.array([3.0, 5.0]))
        for p in (np.array([3.1, 3.0]), np.array([-1.1, 3.0])):
            assert s.contains(p) is False
            assert s.contains(p, tol=0.05) is False
            assert s.contains(p, tol=0.2) is True

    @pytest.mark.parametrize("tol", [-1e-9, np.inf, np.nan])
    def test_tol_that_is_no_distance_is_refused(self, tol):
        s = _identity_star(2)
        with pytest.raises(ValueError, match="tol"):
            s.contains(np.zeros(2), tol=tol)


class TestEmptyStar:
    def test_infeasible_predicate_rejects_all(self):
        """plb > pub -> empty feasible set -> contains False for every point."""
        dim = 2
        V = np.zeros((dim, dim + 1))
        V[:, 1:] = np.eye(dim)
        # infeasible: lb above ub
        plb = np.array([1.0, 1.0])
        pub = np.array([-1.0, -1.0])
        s = Star(V=V, C=None, d=None, predicate_lb=plb, predicate_ub=pub)
        X = np.array([[0.0, 0.0], [0.5, 0.5]])
        r = s.contains(X)
        assert not r.any()
