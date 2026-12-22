"""Cone LPs: a query only needs the predicates it depends on.

Every test compares with the LP over the full constraint system."""
import pickle

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nn import NeuralNetwork
from n2v.sets import Box, GraphStar, ImageStar, Star
from n2v.utils import predicate_cone as pc
from n2v.utils.lpsolver import solve_lp_batch
from n2v.utils.predicate_cone import ConstraintMatrix, append_rows, stack_blocks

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
    lb, ub = star.get_ranges()
    fl, fu = full_ranges(star)
    scale = 1 + np.abs(fl).max() + np.abs(fu).max()
    np.testing.assert_allclose(lb.ravel(), fl, atol=TOL * scale)
    np.testing.assert_allclose(ub.ravel(), fu, atol=TOL * scale)


def reach(model, x, method='approx', **kw):
    out = NeuralNetwork(model.eval()).reach(x, method=method, **kw)
    return out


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
        x = ImageStar.from_bounds(-np.ones((7, 7, 1)), np.ones((7, 7, 1)), 7, 7, 1)
        assert_same_ranges(reach(m, x)[0])

    def test_max_pool(self):
        torch.manual_seed(2)
        m = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(2, 1, 3, padding=1), nn.ReLU())
        x = ImageStar.from_bounds(-np.ones((8, 8, 1)), np.ones((8, 8, 1)), 8, 8, 1)
        assert_same_ranges(reach(m, x)[0])

    @pytest.mark.parametrize("relax", ["range", "area", "bound"])
    @pytest.mark.parametrize("precompute", [False, True])
    def test_relax_methods(self, relax, precompute):
        torch.manual_seed(3)
        m = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(),
                          nn.Conv2d(2, 2, 3, padding=1), nn.ReLU())
        x = ImageStar.from_bounds(-np.ones((6, 6, 1)), np.ones((6, 6, 1)), 6, 6, 1)
        assert_same_ranges(reach(m, x, relax_factor=.5, relax_method=relax,
                                 precompute_bounds=precompute)[0])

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
        assert cut.get_ranges()[0][5] >= 1.5 - TOL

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
        lb, ub = s.get_ranges()
        np.testing.assert_allclose(lb.ravel(), np.arange(20))
        np.testing.assert_allclose(ub.ravel(), np.arange(20) + 2)


def banded_star(seed, shift=0., n=40):
    """A relaxed star whose dimensions each depend on two inputs."""
    from n2v.nn.layer_ops.relu_reach import relu_star_approx
    rng = np.random.default_rng(seed)
    W = np.diag(rng.normal(size=n)) + np.roll(np.eye(n), 1, 1) * rng.normal(size=(n, n))
    s = relu_star_approx([Star.from_bounds(-np.ones(n), np.ones(n)).affine_map(W)])[0]
    return s.affine_map(np.eye(n), np.full((n, 1), shift))


class TestOtherRelaxations:
    """Two layers of each, so that cones reach through the relaxation under test."""

    def check(self, layer):
        s = layer(banded_star(0, -.3))
        W = np.eye(s.dim) + np.roll(np.eye(s.dim), 1, 1)
        s = layer(s.affine_map(W, np.full((s.dim, 1), -.1)))
        assert_same_ranges(s)
        index = pc.cone_index(s.C)
        assert index.cone(np.flatnonzero(s.V[5, 1:])).size < s.nVar / 4

    def test_sign(self):
        from n2v.nn.layer_ops.sign_reach import sign_star
        self.check(lambda s: sign_star(nn.Module(), [s], method='approx')[0])

    @pytest.mark.parametrize("kind", ["sin", "cos"])
    def test_trigonometric(self, kind):
        from n2v.nn.layer_ops.trig_reach import trig_star
        self.check(lambda s: trig_star([s], kind)[0])

    @pytest.mark.parametrize("p", [2, 3])
    def test_power(self, p):
        from n2v.nn.layer_ops.pow_reach import pow_star
        self.check(lambda s: pow_star([s], p)[0])

    def test_product_with_itself_and_with_another_star(self):
        from n2v.nn.reach import _mul_sets
        self.check(lambda s: _mul_sets([s], [s])[0])
        assert_same_ranges(_mul_sets([banded_star(1)], [banded_star(2)])[0])


class TestEmptiness:
    def relu_star(self):
        torch.manual_seed(7)
        m = nn.Sequential(nn.Linear(20, 25), nn.ReLU(), nn.Linear(25, 5))
        return reach(m, Star.from_bounds(-np.ones(20), np.ones(20)))[0]

    def test_relaxed_star_is_not_empty(self):
        assert not self.relu_star().is_empty_set()

    @pytest.mark.parametrize("shift,empty", [(-.01, False), (.01, True)])
    def test_cut_just_inside_and_outside(self, shift, empty):
        s = self.relu_star()
        _, ub = full_ranges(s)
        cut = s.intersect_half_space(-np.eye(5)[2:3], np.array([-(ub[2] + shift)]))
        assert cut.is_empty_set() == empty

    def test_contradicting_cuts(self):
        s = self.relu_star()
        c = s.V[0, 0]
        s = s.intersect_half_space(np.eye(5)[:1], np.array([c]))
        assert not s.is_empty_set()
        assert s.intersect_half_space(-np.eye(5)[:1], np.array([-c - .1])).is_empty_set()


class TestGraph:
    def test_gcn_ranges_and_cone_size(self):
        from n2v.nn.layer_ops.relu_reach import relu_star_approx
        rng = np.random.default_rng(0)
        N, F = 40, 3
        A = np.eye(N) + np.eye(N, k=1) + np.eye(N, k=-1)      # a path graph
        A /= A.sum(1, keepdims=True)
        X = rng.normal(size=(N, F))
        g = GraphStar.from_bounds(X - .2, X + .2)
        for _ in range(2):
            g = g.affine_map_left(A).affine_map_right(rng.normal(size=(F, F)))
            g = GraphStar.from_star(relu_star_approx([g.to_star()])[0], N, F)
        assert_same_ranges(g.to_star())
        s = g.to_star()
        idx = pc.cone_index(s.C)
        mid = idx.cone(np.flatnonzero(s.V[20 * F, 1:]))
        assert mid.size <= 6 * F * 2 < s.nVar / 3, "two hops must not reach the whole graph"


class TestSolverUse:
    def test_no_lp_for_a_box(self, monkeypatch):
        monkeypatch.setattr(pc, 'solve_lp_batch', lambda *a, **k: pytest.fail("LP was solved"))
        Star.from_bounds(-np.ones(30), np.ones(30)).affine_map(np.ones((4, 30))).get_ranges()

    def test_dense_queries_share_one_model(self, monkeypatch):
        calls = []
        real = pc.solve_lp_batch
        monkeypatch.setattr(pc, 'solve_lp_batch', lambda f, **k: calls.append(len(f)) or real(f, **k))
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(20, 30), nn.ReLU(), nn.Linear(30, 10))
        reach(m, Star.from_bounds(-np.ones(20), np.ones(20)))[0].get_ranges(parallel=False)
        assert calls[-1] == 20

    def test_threads_give_the_same_ranges(self):
        torch.manual_seed(2)
        m = nn.Sequential(nn.Conv2d(1, 2, 3), nn.ReLU(), nn.Conv2d(2, 1, 3), nn.ReLU())
        x = ImageStar.from_bounds(-np.ones((8, 8, 1)), np.ones((8, 8, 1)), 8, 8, 1)
        s = reach(m, x)[0]
        np.testing.assert_allclose(s.get_ranges(parallel=True, n_workers=3),
                                   s.get_ranges(parallel=False), atol=TOL)

    @pytest.mark.parametrize("solver", ["linprog", "CLARABEL"])
    def test_other_solvers(self, solver):
        torch.manual_seed(1)
        m = nn.Sequential(nn.Conv2d(1, 1, 3), nn.ReLU(), nn.Conv2d(1, 1, 3))
        x = ImageStar.from_bounds(-np.ones((7, 7, 1)), np.ones((7, 7, 1)), 7, 7, 1)
        s = reach(m, x)[0]
        fl, fu = full_ranges(s)
        lb, ub = s.get_ranges(lp_solver=solver)
        np.testing.assert_allclose(lb.ravel(), fl, atol=1e-5)
        np.testing.assert_allclose(ub.ravel(), fu, atol=1e-5)

    def test_infeasible_star_reports_no_range(self):
        s = Star.from_bounds(-np.ones(20), np.ones(20))
        s = s.intersect_half_space(np.eye(20)[:1], np.array([-2.]))
        assert s.is_empty_set() and s._solve_lp(np.eye(20)[3]) is None


class TestBatchedQueries:
    def star(self):
        torch.manual_seed(8)
        m = nn.Sequential(nn.Linear(20, 20), nn.ReLU(), nn.Linear(20, 6))
        return reach(m, Star.from_bounds(-np.ones(20), np.ones(20)))[0]

    def test_match_single_queries(self):
        s = self.star()
        np.testing.assert_allclose(s.get_mins([4, 1]), [s.get_min(4), s.get_min(1)], atol=TOL)
        np.testing.assert_allclose(s.get_maxs([4, 1]), [s.get_max(4), s.get_max(1)], atol=TOL)
        lb, ub = s.get_exact_ranges()
        np.testing.assert_allclose(s.get_ranges(), [lb[:, None], ub[:, None]], atol=TOL)

    def test_infeasible(self):
        s = self.star().intersect_half_space(np.eye(6)[:1], np.array([-1e3]))
        assert np.isnan(s.get_mins([0, 1])).all()
        with pytest.raises(ValueError, match="dimension 0 of my star"):
            s.get_exact_ranges(name="my star")

    def test_empty_index_list(self):
        assert self.star().get_mins([]).shape == (0,)

    def test_relu_survives_a_failing_solver(self, monkeypatch):
        """A failed LP must widen the bound, not mark the neuron as inactive."""
        from n2v.nn.layer_ops.relu_reach import relu_star_approx
        s = self.star()
        lb, ub = s.get_exact_ranges()
        assert (ub > 0).all()
        with monkeypatch.context() as m:
            m.setattr(Star, '_solve_lp_batch', lambda self, f, *a, **k: [None] * len(f))
            out = relu_star_approx([s])[0]
        assert (out.get_exact_ranges()[1] >= ub - TOL).all()


class TestSpecification:
    def test_interval_bound_decides_without_an_lp(self, monkeypatch):
        from n2v.sets import HalfSpace
        from n2v.utils.verify_specification import verify_specification
        monkeypatch.setattr(Star, 'is_empty_set', lambda *a, **k: pytest.fail("LP was solved"))
        s = Star.from_bounds(np.zeros(20), np.ones(20))
        assert verify_specification([s], HalfSpace(-np.eye(20)[:1], np.array([-1.5]))).verdict == 'UNSAT'

    def test_joint_rows_still_use_the_lp(self):
        from n2v.sets import HalfSpace
        from n2v.utils.verify_specification import verify_specification
        # x0 <= .2 and -x0 <= -.8: each is possible, both are not
        s = Star.from_bounds(np.zeros(20), np.ones(20))
        G = np.vstack([np.eye(20)[:1], -np.eye(20)[:1]])
        assert verify_specification([s], HalfSpace(G, np.array([.2, -.8]))).verdict == 'UNSAT'
        assert verify_specification([s], HalfSpace(G, np.array([.8, -.2]))).verdict == 'UNKNOWN'


def test_can_be_switched_off():
    n2v.config.cone_lp = False
    try:
        torch.manual_seed(0)
        m = nn.Sequential(nn.Conv2d(1, 1, 3), nn.ReLU(), nn.Conv2d(1, 1, 3))
        x = ImageStar.from_bounds(-np.ones((7, 7, 1)), np.ones((7, 7, 1)), 7, 7, 1)
        off = reach(m, x)[0].get_ranges()
        n2v.config.cone_lp = True
        on = reach(m, x)[0].get_ranges()
        np.testing.assert_allclose(off, on, atol=TOL)
    finally:
        n2v.config.cone_lp = True


class TestCutsOnOnePredicate:
    """A cut with a single coefficient must not be divided by it: that magnifies
    rounding errors, and the solver's tolerance applies to the row as it is."""

    @staticmethod
    def both(query):
        from n2v.config import config
        out = []
        for config.cone_lp in (True, False):
            out.append(query())
        config.cone_lp = True
        return out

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
            assert not unsafe.is_empty_set()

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
                np.array([[-1.0, 0]]), np.array([-top])).is_empty_set())
            assert cone == full

    def test_ranges_after_a_cut_made_of_noise(self):
        H = np.zeros((1, 20))
        star = Star.from_bounds(-np.ones(20), np.ones(20))
        star = star.affine_map(np.vstack([np.eye(20), 0.1 * np.eye(20)[0] + 0.2 * np.eye(20)[0]
                                          - 0.3 * np.eye(20)[0]]))
        H = np.zeros((1, 21))
        H[0, -1] = 1
        lb, ub = star.intersect_half_space(H, np.zeros(1)).get_range(0)
        assert lb == pytest.approx(-1) and ub == pytest.approx(1)

    def test_half_space_as_a_vector(self):
        star = Star.from_bounds(-np.ones(3), np.ones(3)).intersect_half_space(
            np.ones(3), np.array([-1.0]))
        assert star.nVar == 3 and star.C.shape[0] == star.d.shape[0]

    def test_an_edited_constraint_matrix_is_read_again(self):
        star = Star.from_bounds(-np.ones(20), np.ones(20)).intersect_half_space(
            np.eye(20)[:1] + np.eye(20)[1:2], np.array([-1.5]))
        assert star.get_range(0)[1] == pytest.approx(-0.5)
        star.C[-1] = np.eye(20)[2] + np.eye(20)[3]
        assert star.get_range(0)[1] == pytest.approx(1)
