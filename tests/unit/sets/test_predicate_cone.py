"""Cone LPs: a query only needs the predicates it depends on.

Every test compares with the LP over the full constraint system."""
import pickle

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nn import NeuralNetwork
from n2v.nn.layer_ops.relu_reach import relu_star_approx
from n2v.nn.reach import _with_tag_variable
from n2v.reachability.layers._join import shared_system
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import GraphStar, ImageStar, Star
from n2v.sets.star import fresh_predicate_tag
from n2v.utils import lpsolver
from n2v.utils import predicate_cone as pc
from n2v.utils.lpsolver import solve_lp_batch
from n2v.utils.predicate_cone import ConstraintMatrix, append_rows, stack_after_start, stack_blocks

TOL = 1e-6


def full_ranges(star):
    """Ranges from the complete LP, as before this module existed."""
    V = star.V.reshape(-1, star.V.shape[-1])
    f = [v for v in V[:, 1:] for _ in range(2)]
    r = solve_lp_batch(f, np.asarray(star.C), star.d, star.predicate_lb, star.predicate_ub,
                       [True, False] * len(V))
    r = np.array(r, dtype=float).reshape(-1, 2) + V[:, :1]
    return r[:, 0], r[:, 1]


def assert_same_ranges(star):
    assert isinstance(star.C, ConstraintMatrix) and star.C.owner is not None, "owners were lost"
    lb, ub = star.bounds()
    fl, fu = full_ranges(star)
    scale = 1 + np.abs(fl).max() + np.abs(fu).max()
    np.testing.assert_allclose(lb.ravel(), fl, atol=TOL * scale)
    np.testing.assert_allclose(ub.ravel(), fu, atol=TOL * scale)


def reach(model, x, method='approx', **kw):
    return NeuralNetwork(model.eval()).reach(x, method=method, **kw)


def relax(rule, layer, star, **node):
    """The approximate rule of a layer, applied to one star."""
    return rule(layer, [star], NodeInputs(**node), RuleOptions())[0]


class TestConstraintMatrix:
    def test_new_rows_belong_to_their_new_column(self):
        old = ConstraintMatrix(np.eye(2), [0, 1])
        new = np.array([[1., 0, 0, 0], [0, 1, 0, 0], [3, 0, -1, 0], [0, 2, 0, -1], [1, 1, 0, 0]])
        assert append_rows(new, old).owner.tolist() == [0, 1, 2, 3, -1]

    def test_rows_that_tie_two_new_columns_are_shared(self):
        old = ConstraintMatrix(np.eye(1), [0])
        assert append_rows(np.array([[1., 0, 0], [0, 1, 1]]), old).owner.tolist() == [0, -1]

    def test_untagged_rows_stay_shared(self):
        assert append_rows(np.eye(3), np.eye(3)[:2, :2]).owner.tolist() == [-1, -1, 2]

    def test_not_local_marks_new_rows_shared(self):
        old = ConstraintMatrix(np.eye(1), [0])
        assert append_rows(np.eye(2), old, local=False).owner.tolist() == [0, -1]

    def test_blocks(self):
        a, b = ConstraintMatrix(np.eye(2), [0, 1]), ConstraintMatrix(np.ones((1, 3)), [2])
        C = np.zeros((3, 5))
        C[:2, :2], C[2:, 2:] = a, b
        assert stack_blocks(C, [(a, 0), (b, 2)]).owner.tolist() == [0, 1, 4]

    def test_two_systems_with_the_same_start(self):
        """Rows of the start appear once, and the own variables of the second system move behind those of the first."""
        first = ConstraintMatrix(np.eye(4), [0, 1, 2, 3])
        second = ConstraintMatrix(np.array([[1., 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1], [0, 0, 1, 1]]),
                                  [0, 1, 2, 3, -1])
        own = np.any(np.asarray(second)[:, 2:], axis=1)
        C = np.zeros((7, 6))
        C[:4, :4], C[4:, :2], C[4:, 4:] = first, second[own, :2], second[own, 2:]
        assert stack_after_start(C, first, second, own, 2).owner.tolist() == [0, 1, 2, 3, 4, 5, -1]

    def test_two_systems_of_which_one_has_no_owners(self):
        first, second = ConstraintMatrix(np.eye(3), [0, 1, 2]), np.eye(3)
        own = np.array([False, False, True])
        C = np.eye(4)
        assert stack_after_start(C, first, second, own, 2).owner.tolist() == [0, 1, 2, -1]

    def test_any_other_operation_drops_the_owners(self):
        C = ConstraintMatrix(np.eye(3), [0, 1, 2])
        for D in (C[:2], C.copy(), np.vstack([C, C]), C * 2, pickle.loads(pickle.dumps(C))):
            assert getattr(D, 'owner', None) is None

    def test_owner_length_is_checked(self):
        with pytest.raises(ValueError):
            ConstraintMatrix(np.eye(3), [0, 1])


class TestExactness:
    """Relaxations of every layer type, against the full LP."""

    def test_dense_relu(self):
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(20, 30), nn.ReLU(), nn.Linear(30, 20), nn.ReLU(),
                          nn.Linear(20, 4))
        assert_same_ranges(reach(m, Star.from_bounds(-np.ones(20), np.ones(20)))[0])

    @pytest.mark.parametrize("act", [nn.ReLU(), nn.LeakyReLU(.1), nn.Sigmoid(), nn.Tanh()])
    def test_convolutional(self, act):
        torch.manual_seed(1)
        m = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), act, nn.Conv2d(2, 2, 3, padding=1), act)
        x = ImageStar.from_bounds(-np.ones((7, 7, 1)), np.ones((7, 7, 1)))
        assert_same_ranges(reach(m, x)[0])

    def test_max_pool(self):
        torch.manual_seed(2)
        m = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(2, 1, 3, padding=1), nn.ReLU())
        x = ImageStar.from_bounds(-np.ones((8, 8, 1)), np.ones((8, 8, 1)))
        assert_same_ranges(reach(m, x)[0])

    @pytest.mark.parametrize("relax", ["range", "area", "bound"])
    @pytest.mark.parametrize("prepass", ["none", "interval"])
    def test_relax_methods(self, relax, prepass):
        torch.manual_seed(3)
        m = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(),
                          nn.Conv2d(2, 2, 3, padding=1), nn.ReLU())
        x = ImageStar.from_bounds(-np.ones((6, 6, 1)), np.ones((6, 6, 1)))
        assert_same_ranges(reach(m, x, relax_factor=.5, relax_method=relax,
                                 bounds_prepass=prepass)[0])

    def test_half_space_constraints_are_kept(self):
        torch.manual_seed(4)
        m = nn.Sequential(nn.Linear(20, 20), nn.ReLU())
        with torch.no_grad():                               # neuron i sees inputs i, i+1
            m[0].weight.copy_(torch.eye(20) + torch.eye(20).roll(1, 1))
            m[0].bias.zero_()
        x = Star.from_bounds(-np.ones(20), np.ones(20))
        x = x.intersect_half_space(np.eye(20)[:1] + np.eye(20)[1:2], np.array([-1.]))
        out = reach(m, x)[0]
        assert_same_ranges(out)
        cut = out.intersect_half_space(-np.eye(20)[5:6], np.array([-1.5]))
        assert_same_ranges(cut)
        assert cut.bounds()[0][5] >= 1.5 - TOL

    def test_exact_splitting(self):
        torch.manual_seed(5)
        m = nn.Sequential(nn.Linear(24, 3), nn.ReLU(), nn.Linear(3, 3), nn.ReLU(), nn.Linear(3, 2))
        for s in reach(m, Star.from_bounds(-np.ones(24), np.ones(24)), 'exact'):
            assert_same_ranges(s)

    def test_minkowski_sum(self):
        torch.manual_seed(6)
        m = nn.Sequential(nn.Linear(20, 20), nn.ReLU(), nn.Linear(20, 3))
        a = reach(m, Star.from_bounds(-np.ones(20), np.ones(20)))[0]
        b = reach(m, Star.from_bounds(np.zeros(20), np.ones(20)))[0]
        assert_same_ranges(a.minkowski_sum(b))

    def test_box_outside_the_unit_cube(self):
        s = Star.from_bounds(np.arange(20.), np.arange(20.) + 2)
        lb, ub = s.bounds()
        np.testing.assert_allclose(lb.ravel(), np.arange(20))
        np.testing.assert_allclose(ub.ravel(), np.arange(20) + 2)


def banded_star(seed, shift=0., n=40):
    """A relaxed star whose dimensions each depend on two inputs."""
    rng = np.random.default_rng(seed)
    W = np.diag(rng.normal(size=n)) + np.roll(np.eye(n), 1, 1) * rng.normal(size=(n, n))
    s = relax(relu_star_approx, nn.ReLU(), Star.from_bounds(-np.ones(n), np.ones(n)).affine_map(W))
    return s.affine_map(np.eye(n), np.full((n, 1), shift))


class TestOtherRelaxations:
    """Two layers of each, so that cones reach through the relaxation under test."""

    def check(self, layer):
        s = layer(banded_star(0, -.3))
        W = np.eye(s.dim) + np.roll(np.eye(s.dim), 1, 1)
        s = layer(s.affine_map(W, np.full((s.dim, 1), -.1)))
        assert_same_ranges(s)
        index = pc.cones_of(s.C)
        assert index.cone(np.flatnonzero(s.V[5, 1:])).size < s.num_generators / 4

    def test_sign(self):
        from n2v.nn.layer_ops.sign_reach import sign_star_approx
        self.check(lambda s: relax(sign_star_approx, None, s))

    @pytest.mark.parametrize("name", ["sin", "cos"])
    def test_trigonometric(self, name):
        from n2v.reachability.layers import _trig
        self.check(lambda s: _trig.reach_stars(getattr(_trig, name.upper()), [s], None)[0])

    @pytest.mark.parametrize("p", [2, 3])
    def test_power(self, p):
        from n2v.nn.layer_ops.pow_reach import pow_star_approx
        self.check(lambda s: relax(pow_star_approx, None, s, constants={'exponent': p}))

    def test_rounding(self):
        from n2v.reachability.layers._round_to_integer import star_relaxation
        self.check(lambda s: star_relaxation([s], np.floor, (-1.0, 0.0), None)[0])

    def test_product_with_itself_and_with_another_star(self):
        from n2v.reachability.layers._mccormick import mccormick_product
        self.check(lambda s: mccormick_product(s, s))
        assert_same_ranges(mccormick_product(banded_star(1), banded_star(2)))


class TestEmptiness:
    def relu_star(self):
        torch.manual_seed(7)
        m = nn.Sequential(nn.Linear(20, 25), nn.ReLU(), nn.Linear(25, 5))
        return reach(m, Star.from_bounds(-np.ones(20), np.ones(20)))[0]

    def test_relaxed_star_is_not_empty(self):
        assert not self.relu_star().is_empty()

    @pytest.mark.parametrize("shift,empty", [(-.01, False), (.01, True)])
    def test_cut_just_inside_and_outside(self, shift, empty):
        s = self.relu_star()
        _, ub = full_ranges(s)
        cut = s.intersect_half_space(-np.eye(5)[2:3], np.array([-(ub[2] + shift)]))
        assert cut.is_empty() == empty

    def test_contradicting_cuts(self):
        s = self.relu_star()
        c = s.V[0, 0]
        s = s.intersect_half_space(np.eye(5)[:1], np.array([c]))
        assert not s.is_empty()
        assert s.intersect_half_space(-np.eye(5)[:1], np.array([-c - .1])).is_empty()


class TestGraph:
    def test_gcn_ranges_and_cone_size(self):
        rng = np.random.default_rng(0)
        N, F = 40, 3
        A = np.eye(N) + np.eye(N, k=1) + np.eye(N, k=-1)      # a path graph
        A /= A.sum(1, keepdims=True)
        X = rng.normal(size=(N, F))
        g = GraphStar.from_bounds(X - .2, X + .2)
        for _ in range(2):
            g = g.affine_map_left(A).affine_map_right(rng.normal(size=(F, F)))
            g = GraphStar._from_star(relax(relu_star_approx, nn.ReLU(), g.to_star()), N, F)
        assert_same_ranges(g.to_star())
        s = g.to_star()
        idx = pc.cones_of(s.C)
        mid = idx.cone(np.flatnonzero(s.V[20 * F, 1:]))
        assert mid.size <= 6 * F * 2 < s.num_generators / 3, "two hops must not reach the whole graph"


class TestSolverUse:
    def test_no_lp_for_a_box(self, monkeypatch):
        monkeypatch.setattr(lpsolver, 'lp_bounds', lambda *a, **k: pytest.fail("LP was solved"))
        Star.from_bounds(-np.ones(30), np.ones(30)).affine_map(np.ones((4, 30))).bounds()

    def test_dense_queries_share_one_model(self, monkeypatch):
        calls = []
        real = lpsolver.lp_bounds
        monkeypatch.setattr(lpsolver, 'lp_bounds', lambda f, *a: calls.append(len(f)) or real(f, *a))
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(20, 30), nn.ReLU(), nn.Linear(30, 10))
        with n2v.config_context(auto_parallel=False):
            reach(m, Star.from_bounds(-np.ones(20), np.ones(20)))[0].bounds()
        assert calls == [20]

    def test_threads_give_the_same_bounds(self):
        torch.manual_seed(2)
        m = nn.Sequential(nn.Conv2d(1, 2, 3), nn.ReLU(), nn.Conv2d(2, 1, 3), nn.ReLU())
        x = ImageStar.from_bounds(-np.ones((8, 8, 1)), np.ones((8, 8, 1)))
        s = reach(m, x)[0]
        with n2v.config_context(parallel_lp=True, n_workers=3):
            threads = s.bounds()
        with n2v.config_context(parallel_lp=False, auto_parallel=False):
            np.testing.assert_allclose(threads, s.bounds(), atol=TOL)

    @pytest.mark.parametrize("name", ["highs-ds", "CLARABEL"])
    def test_other_solvers(self, name):
        torch.manual_seed(1)
        m = nn.Sequential(nn.Conv2d(1, 1, 3), nn.ReLU(), nn.Conv2d(1, 1, 3))
        x = ImageStar.from_bounds(-np.ones((7, 7, 1)), np.ones((7, 7, 1)))
        s = reach(m, x)[0]
        fl, fu = full_ranges(s)
        lb, ub = s.bounds(lp_solver=name)
        np.testing.assert_allclose(lb.ravel(), fl, atol=1e-5)
        np.testing.assert_allclose(ub.ravel(), fu, atol=1e-5)

    def test_whole_lps(self):
        s = banded_star(3)
        cone = s.bounds()
        with pc.whole_lps():
            assert pc._usable(s.C, s.d, s.predicate_lb, s.predicate_ub) is None
            np.testing.assert_allclose(cone, s.bounds(), atol=TOL)
        assert pc._usable(s.C, s.d, s.predicate_lb, s.predicate_ub) is not None


class TestTwoBranches:
    """Two stars that start from one star and add ReLUs of their own keep the owners of their rows when a join puts
    them over one system."""

    @pytest.mark.parametrize("seed", range(3))
    def test_ranges_over_the_joint_system(self, seed):
        rng, n = np.random.default_rng(seed), 40

        def layer(star):                                      # what a node of a graph with joins gives
            W = rng.normal(size=(n, n)) * (np.eye(n) + np.roll(np.eye(n), 1, 1))
            return _with_tag_variable(relax(relu_star_approx, nn.ReLU(), star.affine_map(W)), fresh_predicate_tag())
        start = layer(Star.from_bounds(-np.ones(n), np.ones(n)))
        a, b = shared_system(layer(start), layer(start))
        assert a.num_generators < 5 * n, "the common variables are there twice"
        for V in (a.V + b.V, a.V - b.V, np.vstack([a.V, b.V])):
            star = Star(V, a.C, a.d, a.predicate_lb, a.predicate_ub)
            assert_same_ranges(star)
            assert pc.cones_of(star.C).cone(np.flatnonzero(V[0, 1:])).size < star.num_generators / 2


class TestSoundness:
    """What a cone LP answers holds for the star, whatever the owners say."""

    def test_wrong_owners_only_widen(self):
        rng = np.random.default_rng(0)
        for seed in range(10):
            s = banded_star(seed)
            lb, ub = full_ranges(s)
            s.C = ConstraintMatrix(np.asarray(s.C), rng.integers(0, s.num_generators, s.C.shape[0]))
            wide_lb, wide_ub = s.bounds()
            assert (wide_lb <= lb + 1e-9).all() and (wide_ub >= ub - 1e-9).all()

    def test_every_attained_value_is_inside(self):
        rng = np.random.default_rng(1)
        for seed in range(10):
            n = 40
            W = rng.normal(size=(n, n)) * (np.eye(n) + np.roll(np.eye(n), 1, 1))
            s = relax(relu_star_approx, nn.ReLU(), Star.from_bounds(-np.ones(n), np.ones(n)).affine_map(W))
            lb, ub = s.affine_map(W).bounds()
            x = rng.choice([-1.0, 1.0], size=(500, n))
            y = np.maximum(x @ W.T, 0) @ W.T
            assert (y >= lb).all() and (y <= ub).all()

    def test_a_bound_from_an_owned_row_is_rounded_outward(self):
        """0.1 a <= 0.3 has the largest solution 2.999..., above the quotient
        that float64 gives."""
        from fractions import Fraction
        rng = np.random.default_rng(2)
        k, r = rng.uniform(.01, 1, 400), rng.uniform(.01, 1, 400)
        C = ConstraintMatrix(np.vstack([np.diag(k), -np.diag(k)]), np.tile(np.arange(400), 2))
        low, high = pc.cones_of(C).box(np.concatenate([r, r]), np.full(400, -1e3), np.full(400, 1e3))
        for a, b, l, u in zip(k, r, low, high):
            exact = Fraction(b) / Fraction(a)
            assert Fraction(u) >= exact and Fraction(l) <= -exact

    def test_an_empty_star_is_never_claimed_wrongly(self):
        for seed in range(10):
            s = banded_star(seed)
            _, ub = full_ranges(s)
            i = int(np.argmax(ub))
            cut = s.intersect_half_space(-np.eye(s.dim)[i:i + 1], np.array([-ub[i] + 1e-9]))
            assert not cut.is_empty()


class TestCutsOnOnePredicate:
    """A cut with a single coefficient must not be divided by it: that magnifies
    rounding errors, and the solver's tolerance applies to the row as it is."""

    @staticmethod
    def both(query):
        cone = query()
        with pc.whole_lps():
            return cone, query()

    def test_rounding_noise_does_not_cut_the_star(self):
        """The first output is exactly 0 for every input, but its computed row is
        noise. The unsafe region {y0 <= 0, y1 >= 0.5} is reached at x0 = 0.75."""
        for seed in range(20):
            a, b, c = np.float32(np.random.default_rng(seed).uniform(0.1, 1, 3)).astype(float)
            star = Star.from_bounds(-np.ones(20), np.ones(20))
            W = np.zeros((3, 20))
            W[:, 0] = a, b, 1
            for M in (W, np.diag([b, c, 1.0]), np.array([[c, -a, 0], [0, 0, 1.0]])):
                star = star.affine_map(M)
            unsafe = star.intersect_half_space(np.array([[1.0, 0], [0, -1]]), np.array([0, -0.5]))
            assert not unsafe.is_empty()

    def test_a_reachable_corner_of_a_narrow_box_is_not_lost(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            centre, w, b = 1000 * (1 + rng.random()), rng.normal(), rng.normal()
            lo, hi = np.full(20, centre - 1e-6), np.full(20, centre + 1e-6)
            W = np.zeros((2, 20))
            W[0, 0], W[1, 1] = w, 1
            star = Star.from_bounds(lo, hi).affine_map(W, np.array([b, 0]))
            top = w * (hi[0] if w > 0 else lo[0]) + b
            cone, full = self.both(lambda: star.intersect_half_space(
                np.array([[-1.0, 0]]), np.array([-top])).is_empty())
            assert cone == full

    def test_half_space_as_a_vector(self):
        star = Star.from_bounds(-np.ones(3), np.ones(3)).intersect_half_space(
            np.ones(3), np.array([-1.0]))
        assert star.num_generators == 3 and star.C.shape[0] == star.d.shape[0]

    def test_an_edited_constraint_matrix_is_read_again(self):
        star = Star.from_bounds(-np.ones(20), np.ones(20)).intersect_half_space(
            np.eye(20)[:1] + np.eye(20)[1:2], np.array([-1.5]))
        assert star.bounds()[1][0] == pytest.approx(-0.5)
        star.C[-1] = np.eye(20)[2] + np.eye(20)[3]
        assert star.bounds()[1][0] == pytest.approx(1)

    def test_an_edit_through_a_view_is_refused(self):
        star = Star.from_bounds(-np.ones(20), np.ones(20))
        with pytest.raises(ValueError, match="read-only"):
            star.C[0][3] = 1.0
        with pytest.raises(ValueError, match="read-only"):
            np.asarray(star.C)[0, 3] = 1.0
        star.C.copy()[0, 3] = 1.0
