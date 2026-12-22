"""Unit tests for graph-level sum/mean pooling on GraphStar."""

from fractions import Fraction

import numpy as np
import pytest

from n2v.sets import GraphStar, Star
from n2v.nn.layer_ops.global_add_pool_reach import global_add_pool_star_exact, sum_pool_evaluate
from n2v.nn.layer_ops.global_mean_pool_reach import global_mean_pool_star_exact, mean_pool_evaluate
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.utils import GlobalAddPoolSpec, GlobalMeanPoolSpec
from tests._oracles.rational import affine, box, escapes, matrix, star, vector


def sum_pool(gs):
    """The global add pool of one graph star, by its rule."""
    [out] = global_add_pool_star_exact(GlobalAddPoolSpec(), [gs], NodeInputs(), RuleOptions())
    return out


def mean_pool(gs):
    """The global mean pool of one graph star, by its rule."""
    [out] = global_mean_pool_star_exact(GlobalMeanPoolSpec(), [gs], NodeInputs(), RuleOptions())
    return out


# ===================================================================== Forward eval


def test_sum_pool_evaluate_known_value():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_allclose(sum_pool_evaluate(X), np.array([[9.0, 12.0]]))


def test_mean_pool_evaluate_known_value():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_allclose(mean_pool_evaluate(X), np.array([[3.0, 4.0]]))


def test_pool_evaluate_rejects_1d():
    with pytest.raises(ValueError):
        sum_pool_evaluate(np.array([1.0, 2.0]))


# ============================================================ Reachability shape


def test_sum_pool_collapses_node_axis():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 3))
    gs = GraphStar.from_bounds(X - 0.1, X + 0.1)
    out = sum_pool(gs)
    assert out.num_nodes == 1
    assert out.num_features == 3
    assert out.V.shape == (1, 3, gs.num_generators + 1)


def test_mean_pool_collapses_node_axis():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4, 6))
    gs = GraphStar.from_bounds(X - 0.05, X + 0.05)
    out = mean_pool(gs)
    assert out.num_nodes == 1
    assert out.num_features == 6


# ================================================== Center matches forward pass


def test_sum_pool_center_matches_evaluate():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(4, 3))
    gs = GraphStar.from_bounds(X - 0.05, X + 0.05)
    out = sum_pool(gs)
    np.testing.assert_allclose(out.center, sum_pool_evaluate(X))


def test_mean_pool_center_matches_evaluate():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(7, 2))
    gs = GraphStar.from_bounds(X - 0.05, X + 0.05)
    out = mean_pool(gs)
    np.testing.assert_allclose(out.center, mean_pool_evaluate(X))


# ==================================== Pooling preserves predicate constraints


def test_pool_preserves_predicate_count(simple_graph_star):
    out_sum = sum_pool(simple_graph_star)
    out_mean = mean_pool(simple_graph_star)
    assert out_sum.num_generators == simple_graph_star.num_generators
    assert out_mean.num_generators == simple_graph_star.num_generators
    np.testing.assert_array_equal(out_sum.C, simple_graph_star.C)
    np.testing.assert_array_equal(out_sum.d, simple_graph_star.d)


# ====================================================== Soundness vs sampling


def test_sum_pool_is_exact_under_sampling():
    """Sum pool on a box-derived GraphStar gives exact bounds: lb_pool = sum(lb)."""
    rng = np.random.default_rng(4)
    N, F = 5, 3
    eps = 0.1
    X = rng.normal(size=(N, F))
    gs = GraphStar.from_bounds(X - eps, X + eps)

    out = sum_pool(gs)
    lb, ub = out.bounds()
    expected_lb = (X - eps).sum(axis=0, keepdims=True)
    expected_ub = (X + eps).sum(axis=0, keepdims=True)
    np.testing.assert_allclose(lb, expected_lb, atol=1e-9)
    np.testing.assert_allclose(ub, expected_ub, atol=1e-9)


def test_mean_pool_is_exact_under_sampling():
    """Mean pool: bounds equal mean of element-wise input bounds."""
    rng = np.random.default_rng(5)
    N, F = 6, 4
    eps = 0.05
    X = rng.normal(size=(N, F))
    gs = GraphStar.from_bounds(X - eps, X + eps)

    out = mean_pool(gs)
    lb, ub = out.bounds()
    expected_lb = (X - eps).mean(axis=0, keepdims=True)
    expected_ub = (X + eps).mean(axis=0, keepdims=True)
    np.testing.assert_allclose(lb, expected_lb, atol=1e-9)
    np.testing.assert_allclose(ub, expected_ub, atol=1e-9)


def test_sum_pool_contains_all_samples():
    rng = np.random.default_rng(6)
    N, F = 4, 3
    eps = 0.1
    X = rng.normal(size=(N, F))
    gs = GraphStar.from_bounds(X - eps, X + eps)
    out = sum_pool(gs)
    lb, ub = out.bounds()

    for _ in range(64):
        delta = rng.uniform(-eps, eps, size=X.shape)
        Y = sum_pool_evaluate(X + delta)
        assert np.all(Y >= lb - 1e-9)
        assert np.all(Y <= ub + 1e-9)


# ===================================================== Rounding radius


@pytest.mark.parametrize("pool", ["sum", "mean"])
def test_pool_holds_the_exact_image_within_its_rounding_radius(pool):
    """Soundness test for a repaired wrong answer: a pooled set was built
    without a rounding radius, so it could miss the exact sum or mean of a
    point of its input by a few units in the last place. Every vertex of the
    exact image of the input box, in rational arithmetic, lies in the pooled
    set widened by its rounding radius."""
    rng = np.random.default_rng(17)
    nodes, features = 3, 2
    # Bounds of eighths: the box star of them is the box itself, exactly.
    lb = rng.integers(-8, 8, size=(nodes, features)) / 8.0
    ub = lb + 0.25
    W, b = rng.normal(size=(features, features)), rng.normal(size=features)
    mapped = GraphStar.from_bounds(lb, ub).affine_map_right(W, b)
    pooled = sum_pool(mapped) if pool == "sum" else mean_pool(mapped)

    # The exact map on the flat view, node by node: every node by W^T and b,
    # then the sum over the nodes, or their mean.
    share = Fraction(1) if pool == "sum" else Fraction(1, nodes)
    weights = matrix(W.T)
    M = [[share * weights[f][g] for _ in range(nodes) for g in range(features)]
         for f in range(features)]
    c = [share * nodes * value for value in vector(b)]
    exact = affine(box(lb.reshape(-1), ub.reshape(-1)), M, c)
    assert escapes(exact, star(pooled.to_star())) == []


# ============================================================= Star bridge


def test_pooled_set_flattens_to_a_star_of_dim_F():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(3, 5))
    pooled = sum_pool(GraphStar.from_bounds(X - 0.1, X + 0.1))
    star = pooled.to_star()
    assert isinstance(star, Star)
    assert star.dim == 5
