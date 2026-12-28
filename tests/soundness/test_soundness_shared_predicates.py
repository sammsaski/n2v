"""Soundness and precision cells for two operands that share a part of their
predicate variables (`shared_system` in `n2v/reachability/layers/_join.py`).

A sum, a difference, a product or a quotient of two computed Stars reads both
operands over one vector of predicate variables. Three relations let the
operands keep the variables they share: identical systems, a system that the
other one extends (a residual connection), and two different extensions of
one system up to a predicate tag. Anything else is put side by side.

Sharing variables that are not the same is unsound: x - x' with x and x' in
[-1, 1] would come out as the point 0. So most cells here build two operands
that look alike and are not the same, and ask for the true range.

Oracles. The true outputs come from onnxruntime or from the closed form of the
function, not from n2v. The cells on `shared_system` itself compare the exact
points of the two operands: a point of the joint system must exist for every
point of the common ancestor, decided by substituting the values of the
variables, with no LP.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper

from n2v.reachability.layers._join import over_one_system, shared_system
from n2v.sets import Star
from n2v.sets.star import fresh_predicate_tag, is_predicate_tag
from n2v.utils.model_loader import load_onnx
from tests.cell_support import (
    assert_covered, flat_set, joins_as_approx, reach_model, replay_onnx, samples, save_onnx,
)

_LO, _HI = np.array([-1.0, -0.5]), np.array([1.0, 1.5])


def _reach(tmp_path, nodes, inits, method="approx"):
    path = save_onnx(tmp_path, nodes, [1, 2], [1, 2], inits=inits,
                     in_type="DOUBLE", out_type="DOUBLE")
    out = reach_model(load_onnx(path), flat_set("Star", _LO, _HI), method, "shared predicates",
                      **joins_as_approx(method, "Sub"))
    return out, path


def _hull(sets):
    ends = [s.bounds() for s in sets]
    return (np.min([np.ravel(low) for low, _ in ends], axis=0),
            np.max([np.ravel(high) for _, high in ends], axis=0))


# --------------------------------------------------------------------------- #
# Operands that look alike and are not the same                               #
# --------------------------------------------------------------------------- #
_LOOK_ALIKE = {
    # Both rebuild their output from bounds, over as many variables as x has.
    "softmax-minus-x": (
        [helper.make_node("Softmax", ["X"], ["S"], axis=1),
         helper.make_node("Sub", ["S", "X"], ["Y"])], {}),
    "x-minus-softmax": (
        [helper.make_node("Softmax", ["X"], ["S"], axis=1),
         helper.make_node("Sub", ["X", "S"], ["Y"])], {}),
    # The rebuilt operand is extended by one more node before the join.
    "relu-of-softmax-minus-x": (
        [helper.make_node("Softmax", ["X"], ["S"], axis=1),
         helper.make_node("Add", ["S", "shift"], ["T"]),
         helper.make_node("Relu", ["T"], ["R"]),
         helper.make_node("Sub", ["R", "X"], ["Y"])], {"shift": np.array([-0.4, -0.4])}),
    # Two nodes append variables with the same rows and the same bounds.
    "round-minus-floor": (
        [helper.make_node("Round", ["X"], ["A"]),
         helper.make_node("Add", ["X", "half"], ["H"]),
         helper.make_node("Floor", ["H"], ["B"]),
         helper.make_node("Sub", ["A", "B"], ["Y"])], {"half": np.array([0.5, 0.5])}),
    # The same two, each extended by the same node type after it.
    "relu-of-round-minus-relu-of-floor": (
        [helper.make_node("Round", ["X"], ["A"]),
         helper.make_node("Add", ["X", "half"], ["H"]),
         helper.make_node("Floor", ["H"], ["B"]),
         helper.make_node("Relu", ["A"], ["C"]),
         helper.make_node("Relu", ["B"], ["D"]),
         helper.make_node("Sub", ["C", "D"], ["Y"])], {"half": np.array([0.5, 0.5])}),
}


@pytest.mark.parametrize("case", sorted(_LOOK_ALIKE))
def test_operands_that_look_alike_are_kept_apart(tmp_path, case):
    """Every output of a sample point must be a member of the result. The
    difference is what a wrong merge shows: on shared variables it is a
    single point or a thin line."""
    nodes, inits = _LOOK_ALIKE[case]
    sets, path = _reach(tmp_path, nodes, inits)
    assert_covered(sets, replay_onnx(path, samples(_LO, _HI), [1, 2]), case)


def _box_star(n, rows=1.0):
    """[-1, 1]^n over n variables of its own system."""
    return Star(np.hstack([np.zeros((n, 1)), np.eye(n)]),
                rows * np.vstack([np.eye(n), -np.eye(n)]), rows * np.ones((2 * n, 1)),
                -np.ones((n, 1)), np.ones((n, 1)))


def _with_tag(star, tag):
    n = star.num_generators
    return Star(np.hstack([star.V, np.zeros((star.dim, 1))]),
                np.hstack([star.C, np.zeros((star.C.shape[0], 1))]), star.d,
                np.vstack([star.predicate_lb, [[0.0]]]), np.vstack([star.predicate_ub, [[tag]]]))


def _extended(star, low, high):
    """The star with one more entry, a new variable z in [low, high], and one
    row that ties z to the first variable: z <= alpha_1 + 2."""
    n, m = star.num_generators, star.C.shape[0]
    V = np.block([[star.V, np.zeros((star.dim, 1))], [np.zeros((1, 1 + n)), np.ones((1, 1))]])
    row = np.zeros((1, n + 1))
    row[0, 0], row[0, n] = -1.0, 1.0
    return Star(V, np.vstack([np.hstack([star.C, np.zeros((m, 1))]), row]),
                np.vstack([star.d, [[2.0]]]), np.vstack([star.predicate_lb, [[low]]]),
                np.vstack([star.predicate_ub, [[high]]]))


def _difference_range(a, b):
    low, high = (a.affine_map(np.eye(a.dim)[:1]), b.affine_map(np.eye(b.dim)[:1]))
    x, y = over_one_system(low, high)
    d = Star(x.V - y.V, x.C, x.d, x.predicate_lb, x.predicate_ub)
    ends = d.bounds()
    return float(np.ravel(ends[0])[0]), float(np.ravel(ends[1])[0])


def test_variables_without_a_common_system_stay_independent():
    """x - x' with x and x' in [-1, 1] ranges over [-2, 2] wherever the
    systems do not say that x and x' are one variable."""
    t, u = fresh_predicate_tag(), fresh_predicate_tag()
    base = _box_star(2)
    coupled = _extended(base, 0, 1)
    coupled.C[0, 2] = 1.0                 # alpha_1 + z <= 1 where base has alpha_1 <= 1
    loose = Star(base.V, base.C, base.d + 1.0, base.predicate_lb, base.predicate_ub)
    pairs = {
        "a later variable in the first rows": (base, coupled),
        "other right sides": (base, _extended(loose, 0, 1)),
        "other rows": (base, _box_star(2, rows=2.0)),
        "two tags": (_with_tag(base, t), _with_tag(base, u)),
        "two tags, both extended": (_extended(_with_tag(base, t), 0, 1),
                                    _extended(_with_tag(base, u), 0, 1)),
        "only one has a tag, other rows": (_with_tag(base, t), _box_star(2, rows=2.0)),
        "a bound in [1, 2) that is no tag": (
            _extended(_with_tag(base, 1.25), 0, 1), _extended(_with_tag(base, 1.25), 0, 0.5)),
        "one tag behind different rows": (
            _with_tag(base, t), _extended(_with_tag(_box_star(2, rows=2.0), t), 0, 1)),
        "one tag at two places": (_with_tag(base, t), _with_tag(_box_star(3), t)),
        "no rows": (Star(base.V, np.zeros((0, 2)), np.zeros((0, 1)), base.predicate_lb, base.predicate_ub),
                    _extended(base, 0, 1)),
    }
    for name, (a, b) in pairs.items():
        for first, second in ((a, b), (b, a)):
            assert shared_system(first, second) is None, name
            low, high = _difference_range(first, second)
            assert low <= -2.0 and high >= 2.0, (name, low, high)


def test_a_piece_with_its_own_row_shares_nothing_with_its_sibling():
    """Two pieces of one split carry the tag of the node before the split and
    differ in the row that the split added in front of the later variables."""
    tagged = _with_tag(_box_star(2), fresh_predicate_tag())
    row = np.array([[1.0, 0.0, 0.0]])

    def piece(sign, end=0.0):
        return Star(tagged.V, np.vstack([tagged.C, sign * row]), np.vstack([tagged.d, [[end]]]),
                    tagged.predicate_lb, tagged.predicate_ub)
    left, right = _extended(piece(1.0), 0, 1), _extended(piece(-1.0), 0, 1)
    assert shared_system(left, right) is None
    assert shared_system(left, _extended(piece(1.0, 0.5), 0, 1)) is None    # x <= 0 and x <= 1/2
    # A piece and the set it was cut from: the variables are the same ones,
    # and the row of the piece holds for both.
    whole, part = shared_system(tagged, left)
    assert whole.num_generators == part.num_generators == left.num_generators


# --------------------------------------------------------------------------- #
# Operands that share variables                                               #
# --------------------------------------------------------------------------- #
def _member(star, alpha, tol=1e-12):
    alpha = np.asarray(alpha, dtype=np.float64).reshape(-1, 1)
    return (np.all(star.C @ alpha <= star.d + tol) and np.all(alpha >= star.predicate_lb - tol)
            and np.all(alpha <= star.predicate_ub + tol))


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_two_extensions_of_one_system_keep_each_pair_of_points(order):
    """a and b extend one tagged system by a variable each. For values of the
    common variables and of the two others that satisfy both systems, the
    joint system must hold a point where the two stars take the values that a
    and b take there. The two others have different bounds, so a join that
    lays one of them over the other loses points."""
    base = _with_tag(_box_star(2), fresh_predicate_tag())
    a, b = _extended(base, -1.0, 1.0), _extended(base, 2.0, 3.0)
    x, y = shared_system(*((a, b) if order == "ab" else (b, a)))
    assert x.num_generators == base.num_generators + 2
    # Rows: those of the common system once, and one of each extension.
    assert x.C.shape[0] == base.C.shape[0] + 2
    np.testing.assert_array_equal(x.C, y.C)
    rng = np.random.default_rng(0)
    tested = 0
    for _ in range(400):
        common = np.append(rng.uniform(-1, 1, 2), rng.uniform(0, 1))
        za, zb = rng.uniform(-1, 1), rng.uniform(2, 3)
        if not (_member(a, np.append(common, za)) and _member(b, np.append(common, zb))):
            continue
        tested += 1
        first, second = (za, zb) if order == "ab" else (zb, za)
        joint = np.concatenate([common, [first, second]])
        assert _member(x, joint)
        for star, z in ((x, first), (y, second)):
            np.testing.assert_allclose(star.V[:, 0] + star.V[:, 1:] @ joint,
                                       np.append(common[:2], z), atol=1e-12)
    assert tested > 50


def test_residual_connection_keeps_the_tie_to_its_input(tmp_path):
    """Relu(x) - x lies in [0, max(0, -low)] entry by entry: the triangle
    relaxation of Relu gives z >= x, and x <= 0 where z - x is largest. The
    Minkowski sum gives up to high - low."""
    nodes = [helper.make_node("Relu", ["X"], ["R"]), helper.make_node("Sub", ["R", "X"], ["Y"])]
    sets, path = _reach(tmp_path, nodes, {})
    assert_covered(sets, replay_onnx(path, samples(_LO, _HI), [1, 2]), "Relu(x) - x")
    low, high = _hull(sets)
    np.testing.assert_allclose(low, 0.0, atol=1e-6)
    np.testing.assert_allclose(high, -_LO, atol=1e-6)


def test_two_functions_of_one_node_keep_the_tie_through_it(tmp_path):
    """R = Relu(x) feeds two further Relu nodes, whose sets extend that of R.
    Relu(R - 0.25) - Relu(R - 0.5) - 0 is within [0, 0.25], and the relaxation
    keeps a part of the tie, so its range is below that of two independent
    operands, [-(high - 0.5), high - 0.25]."""
    nodes = [helper.make_node("Relu", ["X"], ["R"]),
             helper.make_node("Add", ["R", "c1"], ["A0"]), helper.make_node("Relu", ["A0"], ["A"]),
             helper.make_node("Add", ["R", "c2"], ["B0"]), helper.make_node("Relu", ["B0"], ["B"]),
             helper.make_node("Sub", ["A", "B"], ["Y"])]
    sets, path = _reach(tmp_path, nodes, {"c1": np.array([-0.25, -0.25]), "c2": np.array([-0.5, -0.5])})
    assert_covered(sets, replay_onnx(path, samples(_LO, _HI), [1, 2]), "two functions of one node")
    low, high = _hull(sets)
    assert np.all(low > -(_HI - 0.5) + 0.1), low
    assert np.all(high < _HI - 0.25 - 0.05), high


@pytest.mark.parametrize("op", ["Sub", "Mul", "Div"])
def test_a_split_operand_and_its_input_cover_every_point(tmp_path, op):
    """Relu(x) under the exact method gives several pieces, x one set (Sub),
    and with a curve in between each piece extends the set of x."""
    if op == "Sub":
        nodes = [helper.make_node("Relu", ["X"], ["R"]), helper.make_node("Sub", ["R", "X"], ["Y"])]
        inits, method = {}, "exact"
    else:
        nodes = [helper.make_node("Relu", ["X"], ["R"]), helper.make_node("Sigmoid", ["R"], ["S"]),
                 helper.make_node(op, ["X", "S"], ["Y"])]
        inits, method = {}, "approx"
    sets, path = _reach(tmp_path, nodes, inits, method)
    assert_covered(sets, replay_onnx(path, samples(_LO, _HI), [1, 2]), op)


@pytest.mark.parametrize("order", ["AB", "BA"])
def test_two_branches_over_the_pieces_of_a_split_cover_every_point(tmp_path, order):
    """Under the exact method Relu splits; Sigmoid then adds variables to
    every piece, all with the tag of that one node; and two branches add
    variables of their own before they meet. A branch piece must be paired
    with the piece it descends from, and sibling pieces, which carry one tag
    behind different rows, must not lend each other their rows."""
    nodes = [helper.make_node("Relu", ["X"], ["R"]), helper.make_node("Sigmoid", ["R"], ["S"]),
             helper.make_node("MatMul", ["S", "W"], ["T"]),
             helper.make_node("Tanh", ["T"], ["A"]), helper.make_node("Sigmoid", ["T"], ["B"]),
             helper.make_node("Sub", list(order), ["Y"])]
    path = save_onnx(tmp_path, nodes, [1, 2], [1, 2], inits={"W": np.array([[1.0, -2.0], [1.5, 1.0]])},
                     in_type="DOUBLE", out_type="DOUBLE")
    sets = reach_model(load_onnx(path), flat_set("Star", _LO, _HI), "exact", "split branches",
                       **joins_as_approx("exact"))
    assert len(sets) > 1, "the cell needs a split"
    assert_covered(sets, replay_onnx(path, samples(_LO, _HI), [1, 2]), f"split branches, {order}")


def test_a_tag_is_recognized_and_other_numbers_are_not():
    tags = [fresh_predicate_tag() for _ in range(100)]
    assert len(set(tags)) == 100 and all(is_predicate_tag(t) for t in tags)
    assert not any(is_predicate_tag(v) for v in (0.0, 0.5, 1.0, 1.25, 1.5, 2.0, -1.5, np.inf, np.nan))
