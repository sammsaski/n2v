"""Unit tests for GraphStar set representation."""

from fractions import Fraction

import numpy as np
import pytest

from n2v.sets import GraphStar, Star
from tests._oracles.rational import affine, box, escapes, matrix, star, vector


# ============================================================ Construction & shape


def test_construction_shapes(simple_graph_star):
    gs = simple_graph_star
    assert gs.num_nodes == 4
    assert gs.num_features == 3
    assert gs.dim == 12
    assert gs.V.shape == (4, 3, gs.num_generators + 1)
    assert gs.C.shape == (2 * gs.num_generators, gs.num_generators)
    assert gs.d.shape == (2 * gs.num_generators, 1)
    assert gs.predicate_lb.shape == (gs.num_generators, 1)
    assert gs.predicate_ub.shape == (gs.num_generators, 1)


def test_from_bounds_collapses_zero_width():
    lb = np.array([[0.0, 1.0], [2.0, 3.0]])
    ub = np.array([[0.0, 1.5], [2.0, 3.0]])
    gs = GraphStar.from_bounds(lb, ub)
    # Only one entry has lb < ub, so num_generators == 1.
    assert gs.num_generators == 1
    np.testing.assert_allclose(gs.center, 0.5 * (lb + ub))


def test_from_bounds_rejects_inverted():
    lb = np.array([[1.0, 0.0]])
    ub = np.array([[0.0, 1.0]])
    with pytest.raises(ValueError):
        GraphStar.from_bounds(lb, ub)


def test_invalid_V_dim():
    with pytest.raises(ValueError):
        GraphStar(np.zeros((4, 5)))  # 2D, should fail


# ===================================================== Flatten / unflatten roundtrip


def test_to_star_then_from_star_is_identity(simple_graph_star):
    gs = simple_graph_star
    star = gs.to_star()
    assert isinstance(star, Star)
    assert star.dim == gs.num_nodes * gs.num_features
    gs2 = GraphStar._from_star(star, gs.num_nodes, gs.num_features, adjacency=gs.adjacency)
    np.testing.assert_allclose(gs2.V, gs.V)
    np.testing.assert_allclose(gs2.C, gs.C)
    np.testing.assert_allclose(gs2.d, gs.d)


def test_to_star_preserves_membership(simple_graph_star):
    gs = simple_graph_star
    center = gs.center
    assert gs.contains(center)
    star = gs.to_star()
    assert star.contains(center.reshape(-1, 1))


# ============================================================== Range queries


def test_estimate_bounds_matches_box_construction(simple_graph_star):
    gs = simple_graph_star
    lb_e, ub_e = gs.estimate_bounds()
    # GraphStar was built from a box; estimated ranges must equal that box exactly.
    center = gs.center
    np.testing.assert_allclose(0.5 * (lb_e + ub_e), center, atol=1e-12)


def test_bounds_recover_input_bounds():
    rng = np.random.default_rng(7)
    center = rng.uniform(-1.0, 1.0, size=(3, 2))
    eps = 0.05
    gs = GraphStar.from_bounds(center - eps, center + eps)
    lb, ub = gs.bounds()
    np.testing.assert_allclose(lb, center - eps, atol=1e-9)
    np.testing.assert_allclose(ub, center + eps, atol=1e-9)


def test_zero_perturbation_collapses_to_point():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    gs = GraphStar.from_bounds(X, X)
    assert gs.num_generators == 0
    lb, ub = gs.estimate_bounds()
    np.testing.assert_allclose(lb, X)
    np.testing.assert_allclose(ub, X)


# ============================================================== Affine transforms


def test_affine_map_right_matches_explicit_evaluation():
    rng = np.random.default_rng(1)
    center = rng.uniform(-1.0, 1.0, size=(4, 3))
    gs = GraphStar.from_bounds(center - 0.1, center + 0.1)
    W = rng.normal(size=(3, 5))
    b = rng.normal(size=(5,))

    out = gs.affine_map_right(W, b)

    # Check shape and that the center transforms correctly.
    assert out.V.shape == (4, 5, gs.num_generators + 1)
    np.testing.assert_allclose(out.center, gs.center @ W + b)

    # Verify against a sampled predicate.
    alpha = np.clip(rng.normal(size=gs.num_generators), -1.0, 1.0)
    expected = gs.evaluate(alpha) @ W + b
    actual = out.evaluate(alpha)
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_affine_map_left_matches_explicit_evaluation():
    rng = np.random.default_rng(2)
    center = rng.uniform(-1.0, 1.0, size=(4, 3))
    gs = GraphStar.from_bounds(center - 0.1, center + 0.1)
    A = rng.normal(size=(4, 4))

    out = gs.affine_map_left(A)

    assert out.V.shape == (4, 3, gs.num_generators + 1)
    np.testing.assert_allclose(out.center, A @ gs.center)

    alpha = np.clip(rng.normal(size=gs.num_generators), -1.0, 1.0)
    expected = A @ gs.evaluate(alpha)
    actual = out.evaluate(alpha)
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_compose_left_then_right_models_gcn_layer():
    """A_norm @ X @ W + b should be the composition of left-map then right-map."""
    rng = np.random.default_rng(3)
    N, F, K = 5, 4, 6
    A = rng.normal(size=(N, N))
    W = rng.normal(size=(F, K))
    b = rng.normal(size=(K,))
    center = rng.uniform(-1.0, 1.0, size=(N, F))
    gs = GraphStar.from_bounds(center - 0.05, center + 0.05)

    out = gs.affine_map_left(A).affine_map_right(W, b)
    np.testing.assert_allclose(out.center, A @ center @ W + b)

    # Random sample check.
    alpha = np.clip(rng.normal(size=gs.num_generators), -1.0, 1.0)
    expected = A @ gs.evaluate(alpha) @ W + b
    np.testing.assert_allclose(out.evaluate(alpha), expected, atol=1e-9)


# =========================================================== Membership / sampling


def test_center_is_contained(simple_graph_star):
    assert simple_graph_star.contains(simple_graph_star.center)


def test_obvious_outside_point_rejected(simple_graph_star):
    far = simple_graph_star.center + 1e3
    assert not simple_graph_star.contains(far)


def test_sample_returns_contained_points():
    rng = np.random.default_rng(11)
    center = rng.uniform(-1.0, 1.0, size=(3, 3))
    gs = GraphStar.from_bounds(center - 0.05, center + 0.05)
    samples = gs.sample(8)
    assert samples.shape[1:] == (3, 3)
    # Every sample lies inside the element-wise box, hence inside the GraphStar.
    lb, ub = gs.bounds()
    for k in range(samples.shape[0]):
        x = samples[k]
        assert np.all(x >= lb - 1e-9)
        assert np.all(x <= ub + 1e-9)


def test_evaluate_at_corner_matches_bound():
    center = np.array([[1.0]])
    eps = 0.5
    gs = GraphStar.from_bounds(center - eps, center + eps)
    # alpha = +1 should give the upper bound; alpha = -1 the lower bound.
    np.testing.assert_allclose(gs.evaluate(np.array([1.0])), center + eps)
    np.testing.assert_allclose(gs.evaluate(np.array([-1.0])), center - eps)


# ==================================================================== Edge cases


def test_repr_contains_shape(simple_graph_star):
    s = repr(simple_graph_star)
    assert "GraphStar" in s
    assert "num_nodes=4" in s
    assert "num_features=3" in s


def test_adjacency_validation():
    X = np.zeros((3, 2))
    with pytest.raises(ValueError):
        GraphStar.from_bounds(X, X + 0.1, adjacency=np.eye(4))


def test_adjacency_passes_through_affine_map_left():
    X = np.zeros((3, 2))
    A = np.eye(3)
    gs = GraphStar.from_bounds(X, X + 0.1, adjacency=A)
    out = gs.affine_map_left(A)
    np.testing.assert_array_equal(out.adjacency, A)


# ================================================== Rounding radius and sums


def _kron(P, Q):
    """The Kronecker product of two matrices of Fractions, given as rows."""
    return [[p * q for p in prow for q in qrow] for prow in P for qrow in Q]


def _times(P, Q):
    """The product of two matrices of Fractions, given as rows."""
    return [[sum((a * b for a, b in zip(row, col)), Fraction(0)) for col in zip(*Q)]
            for row in P]


def _plus(P, Q):
    return [[a + b for a, b in zip(r, s)] for r, s in zip(P, Q)]


_N, _F = 2, 2
_EYE_N, _EYE_F = matrix(np.eye(_N)), matrix(np.eye(_F))


def _flat_case(name):
    """The input box, the computed set and the exact map of one operation on
    the flat view (row-major, node by node): (lb, ub, result, M, c)."""
    rng = np.random.default_rng(13)
    # Bounds of eighths: the box star of them is the box itself, exactly.
    lb = rng.integers(-8, 8, size=(_N, _F)) / 8.0
    ub = lb + 0.25
    gs = GraphStar.from_bounds(lb, ub)
    W, W2 = rng.normal(size=(_F, 3)), rng.normal(size=(_F, 3))
    b, A = rng.normal(size=3), rng.normal(size=(_N, _N))
    right = _kron(_EYE_N, matrix(W.T))
    left = _kron(matrix(A), _EYE_F)
    bias = vector(np.tile(b, _N))
    if name == "affine_map_right":
        result, M, c = gs.affine_map_right(W, b), right, bias
    elif name == "affine_map_left":
        result, M, c = gs.affine_map_left(A), left, None
    elif name == "affine_map_left then affine_map_right":
        result, M, c = gs.affine_map_left(A).affine_map_right(W, b), _times(right, left), bias
    elif name == "add_set":
        result = gs.affine_map_right(W, b).add_set(gs.affine_map_left(A).affine_map_right(W2))
        M, c = _plus(right, _times(_kron(_EYE_N, matrix(W2.T)), left)), bias
    elif name == "add":
        shift = rng.normal(size=(_N, 3))
        result, M = gs.affine_map_right(W, b).add(shift), right
        c = [x + y for x, y in zip(bias, vector(shift.reshape(-1)))]
    elif name == "affine_map by factors":
        w, b4 = rng.normal(size=_N * _F), rng.normal(size=_N * _F)
        result, M, c = gs.affine_map(w, b4), matrix(np.diag(w)), vector(b4)
    else:
        W4, b4 = rng.normal(size=(_N * _F, _N * _F)), rng.normal(size=_N * _F)
        result, M, c = gs.affine_map(W4, b4.reshape(_N, _F)), matrix(W4), vector(b4)
    return lb.reshape(-1), ub.reshape(-1), result, M, c


@pytest.mark.parametrize("name", [
    "affine_map_right", "affine_map_left", "affine_map_left then affine_map_right",
    "add_set", "add", "affine_map by factors", "affine_map by a matrix"])
def test_operations_hold_the_exact_image_within_their_rounding_radius(name):
    """Soundness test for a repaired wrong answer: an operation of a graph
    star computes its arrays in float64, and without a bound of that
    rounding the set can miss the exact image by a few units in the last
    place. Every vertex of the exact image of the input box, in rational
    arithmetic, lies in the computed set widened by its rounding radius."""
    lb, ub, result, M, c = _flat_case(name)
    assert escapes(affine(box(lb, ub), M, c), star(result.to_star())) == []


def test_add_set_refuses_two_sets_over_different_predicate_systems():
    """Soundness test for a repaired wrong answer: two sets that hold [0, 1]
    over different rows. Added over the rows of the first, X + (1 - X) is
    the single point 1, where two points of the two sets sum to anything in
    [0, 2]. add_set refuses the pair and still adds a set to itself."""
    first = GraphStar.from_bounds(np.zeros((1, 1)), np.ones((1, 1)))
    second = GraphStar(np.array([[[0.5, -0.5]]]), np.vstack([first.C, [[1.0]]]),
                       np.vstack([first.d, [[1.0]]]), first.predicate_lb, first.predicate_ub)
    with pytest.raises(ValueError):
        first.add_set(second)
    np.testing.assert_array_equal(first.add_set(first).V, 2.0 * first.V)


def test_is_empty_answers_for_a_box_and_for_contradicting_rows():
    """API unit test of is_empty, a public method new to GraphStar: a box has
    a point, and a row a_0 <= -2 on a variable in [-1, 1] leaves none."""
    gs = GraphStar.from_bounds(np.zeros((2, 1)), np.ones((2, 1)))
    assert not gs.is_empty()
    cut = GraphStar(gs.V, np.vstack([gs.C, [[1.0, 0.0]]]), np.vstack([gs.d, [[-2.0]]]),
                    gs.predicate_lb, gs.predicate_ub)
    assert cut.is_empty()


def test_with_finite_predicate_box_bounds_a_set_given_by_rows():
    """API unit test of with_finite_predicate_box, a public method new to
    GraphStar: variables bounded by rows alone get a finite box that holds
    [-3, 3], over the same arrays and graph. A set with a finite box comes
    back as it is."""
    V = np.zeros((2, 1, 3))
    V[0, 0, 1] = V[1, 0, 2] = 1.0
    gs = GraphStar(V, np.vstack([np.eye(2), -np.eye(2)]), np.full((4, 1), 3.0),
                   adjacency=np.eye(2))
    bounded, empty = gs.with_finite_predicate_box()
    assert not empty
    assert np.all(np.isfinite(bounded.predicate_lb)) and np.all(np.isfinite(bounded.predicate_ub))
    assert np.all(bounded.predicate_lb <= -3.0) and np.all(bounded.predicate_ub >= 3.0)
    assert bounded.V is gs.V and bounded.adjacency is gs.adjacency
    boxed = GraphStar.from_bounds(np.zeros((2, 1)), np.ones((2, 1)))
    same, empty = boxed.with_finite_predicate_box()
    assert same is boxed and not empty
