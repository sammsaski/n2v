"""
Soundness tests for the GCN(+ReLU) reachability pipeline.

These tests assert the over-approximation property: every output produced
by the deterministic forward pass on a perturbed input must lie inside the
reach output's box.  Two scales are covered:

  * Synthetic small graphs with hand-controlled weights (fast).
  * The IEEE-24 power-flow checkpoint bundled in tests/fixtures/gnn.

NNV's MATLAB GNN soundness check uses the same sample-and-contain
methodology; we replicate it with a tighter sample budget where speed allows.
"""

import numpy as np
import pytest

from n2v.sets import GraphStar
from n2v.nn import GraphNeuralNetwork
from n2v.nn.layer_ops.gcn_reach import (
    gcn_evaluate,
    gcn_stack_evaluate,
    gcn_star_exact,
)
from n2v.nn.layer_ops.global_add_pool_reach import global_add_pool_star_exact, sum_pool_evaluate
from n2v.nn.layer_ops.global_mean_pool_reach import global_mean_pool_star_exact, mean_pool_evaluate
from n2v.nn.layer_ops.relu_reach import relu_star_approx
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.utils import GCNLayerSpec, GlobalAddPoolSpec, GlobalMeanPoolSpec, load_gnn_mat
from tests.fixtures.gnn import checkpoint


IEEE24_GCN_PF = checkpoint("gcn")
NEEDS_IEEE24_GCN_PF = pytest.mark.skipif(
    not IEEE24_GCN_PF.exists(),
    reason=f"requires {IEEE24_GCN_PF}",
)


def _gcn(gs, W, b):
    """One GCN layer on one graph star, by its rule (the adjacency of the set)."""
    [out] = gcn_star_exact(GCNLayerSpec(W, b), [gs], NodeInputs(), RuleOptions())
    return out


def _sample_perturbations(rng, X, eps, k):
    """Yield k uniform samples drawn from the L_inf box around X."""
    for _ in range(k):
        yield X + rng.uniform(-eps, eps, size=X.shape)


# ============================================================ Single GCN layer


class TestSingleGCNLayerSoundness:
    """A single A_norm @ X @ W + b layer should bound every sampled output."""

    def test_random_small_graph(self):
        rng = np.random.default_rng(0)
        N, F_in, F_out = 4, 3, 5
        A = rng.normal(size=(N, N)) * 0.4
        X = rng.normal(size=(N, F_in))
        W = rng.normal(size=(F_in, F_out))
        b = rng.normal(size=(F_out,))
        eps = 0.1

        gs = GraphStar.from_bounds(X - eps, X + eps, adjacency=A)
        out = _gcn(gs, W, b)
        lb, ub = out.bounds()

        for sample in _sample_perturbations(rng, X, eps, 200):
            Y = gcn_evaluate(sample, A, W, b)
            assert np.all(Y >= lb - 1e-9)
            assert np.all(Y <= ub + 1e-9)

    def test_disconnected_graph(self):
        """Identity adjacency: every node decoupled, bounds should be tight per node."""
        rng = np.random.default_rng(1)
        N, F_in, F_out = 3, 2, 4
        A = np.eye(N)
        X = rng.normal(size=(N, F_in))
        W = rng.normal(size=(F_in, F_out))
        b = rng.normal(size=(F_out,))
        eps = 0.05

        gs = GraphStar.from_bounds(X - eps, X + eps, adjacency=A)
        out = _gcn(gs, W, b)
        lb, ub = out.bounds()

        # With identity adjacency, each output row is independent.  For each row,
        # the per-feature bound is sum_j |W[j, k]| * eps, centered at X[i] @ W + b.
        center = X @ W + b
        per_node_radius = np.abs(W).sum(axis=0) * eps
        np.testing.assert_allclose(lb, center - per_node_radius, atol=1e-9)
        np.testing.assert_allclose(ub, center + per_node_radius, atol=1e-9)


# ====================================================== GCN + ReLU composition


class TestReluOnGCNSoundness:
    """ReLU after a GCN layer must keep all sampled outputs in the reach box."""

    @pytest.mark.parametrize("eps", [0.01, 0.1, 0.5])
    def test_random_eps(self, eps):
        rng = np.random.default_rng(2)
        N, F_in, F_out = 4, 3, 6
        A = rng.normal(size=(N, N)) * 0.3
        X = rng.normal(size=(N, F_in))
        W = rng.normal(size=(F_in, F_out))
        b = rng.normal(size=(F_out,))

        gs = GraphStar.from_bounds(X - eps, X + eps, adjacency=A)
        post_gcn = _gcn(gs, W, b)
        post_relu = relu_star_approx(None, [post_gcn], NodeInputs(), RuleOptions())
        assert len(post_relu) == 1
        lb, ub = post_relu[0].bounds()

        for sample in _sample_perturbations(rng, X, eps, 100):
            Y = np.maximum(gcn_evaluate(sample, A, W, b), 0.0)
            assert np.all(Y >= lb - 1e-9)
            assert np.all(Y <= ub + 1e-9)


# ============================================================ Pooling soundness


class TestPoolSoundness:
    """Sum and mean pool are linear; reach bounds are exact up to LP tolerance."""

    def test_sum_pool_after_gcn(self):
        rng = np.random.default_rng(3)
        N, F_in, F_out = 5, 3, 4
        A = rng.normal(size=(N, N)) * 0.3
        X = rng.normal(size=(N, F_in))
        W = rng.normal(size=(F_in, F_out))
        b = rng.normal(size=(F_out,))
        eps = 0.05

        gs = GraphStar.from_bounds(X - eps, X + eps, adjacency=A)
        [out] = global_add_pool_star_exact(GlobalAddPoolSpec(), [_gcn(gs, W, b)], NodeInputs(),
                                           RuleOptions())
        lb, ub = out.bounds()

        for sample in _sample_perturbations(rng, X, eps, 100):
            Y = sum_pool_evaluate(gcn_evaluate(sample, A, W, b))
            assert np.all(Y >= lb - 1e-9)
            assert np.all(Y <= ub + 1e-9)

    def test_mean_pool_after_gcn(self):
        rng = np.random.default_rng(4)
        N, F_in, F_out = 6, 3, 4
        A = rng.normal(size=(N, N)) * 0.3
        X = rng.normal(size=(N, F_in))
        W = rng.normal(size=(F_in, F_out))
        b = rng.normal(size=(F_out,))
        eps = 0.05

        gs = GraphStar.from_bounds(X - eps, X + eps, adjacency=A)
        [out] = global_mean_pool_star_exact(GlobalMeanPoolSpec(), [_gcn(gs, W, b)], NodeInputs(),
                                            RuleOptions())
        lb, ub = out.bounds()

        for sample in _sample_perturbations(rng, X, eps, 100):
            Y = mean_pool_evaluate(gcn_evaluate(sample, A, W, b))
            assert np.all(Y >= lb - 1e-9)
            assert np.all(Y <= ub + 1e-9)


# ================================================== Multi-layer GCN+ReLU stack


class TestStackSoundness:
    """A small synthetic 3-layer GCN+ReLU stack should be sound."""

    @pytest.mark.parametrize("eps", [0.01, 0.05, 0.1])
    def test_stack(self, eps):
        rng = np.random.default_rng(5)
        N = 5
        sizes = [4, 8, 8, 4]  # 4 -> 8 -> 8 -> 4
        A = rng.normal(size=(N, N)) * 0.3
        X = rng.normal(size=(N, sizes[0]))
        layers = [
            GCNLayerSpec(W=rng.normal(size=(sizes[i], sizes[i + 1])),
                         b=rng.normal(size=(sizes[i + 1],)))
            for i in range(3)
        ]

        gs = GraphStar.from_bounds(X - eps, X + eps, adjacency=A)
        outs = GraphNeuralNetwork(layers, adjacency=A, has_relu=True).reach(gs)
        assert len(outs) == 1
        lb, ub = outs[0].bounds()

        for sample in _sample_perturbations(rng, X, eps, 50):
            Y = gcn_stack_evaluate(sample, A, layers, has_relu=True)
            assert np.all(Y >= lb - 1e-9)
            assert np.all(Y <= ub + 1e-9)


# ==================================================== IEEE-24 power-flow checkpoint


@NEEDS_IEEE24_GCN_PF
class TestIEEE24Soundness:
    """Real-world soundness check on the trained IEEE-24 PF GCN."""

    @pytest.mark.parametrize("eps", [0.001, 0.01, 0.05])
    def test_first_test_instance(self, eps):
        model = load_gnn_mat(IEEE24_GCN_PF)
        X = model.X_test[0]
        gs = GraphStar.from_bounds(X - eps, X + eps, adjacency=model.A_norm)
        net = GraphNeuralNetwork(model.gcn_layers, adjacency=model.A_norm, has_relu=model.has_relu)
        outs = net.reach(gs)
        assert len(outs) == 1
        lb, ub = outs[0].bounds()

        rng = np.random.default_rng(eps_to_seed(eps))
        for sample in _sample_perturbations(rng, X, eps, 32):
            Y = gcn_stack_evaluate(sample, model.A_norm, model.gcn_layers,
                                   has_relu=model.has_relu)
            # Tolerance accounts for float32 PyTorch reference + LP solver noise.
            assert np.all(Y >= lb - 1e-5)
            assert np.all(Y <= ub + 1e-5)


def eps_to_seed(eps):
    return int(round(eps * 1e6))
