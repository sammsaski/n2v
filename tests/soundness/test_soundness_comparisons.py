"""Equal, Less, LessOrEqual, Greater, GreaterOrEqual, Cast to bool, and Where.

A comparison is 1 where it holds and 0 where it does not. An entry whose
bounds decide it is that number; any other entry is in [0, 1]. The boxes here
touch the threshold, where a strict and a weak comparison differ.

Oracle: onnxruntime, on inputs and constants that float32 holds exactly.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper

import n2v
from n2v.errors import UnsupportedError
from n2v.reachability.registry import RULES
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.utils.model_loader import load_onnx
from tests.cell_support import assert_covered, flat_set, reach_model, replay_onnx, save_onnx

_KINDS = ["Star", "Zono", "Box"]
_COMPARISONS = {
    "Equal": np.equal, "Less": np.less, "LessOrEqual": np.less_equal,
    "Greater": np.greater, "GreaterOrEqual": np.greater_equal}

# Per entry: below, touching from below, across, equal, touching from above, above.
_LO = np.array([-2.0, -1.0, -0.5, 0.25, 0.25, 0.5])
_HI = np.array([-1.0, 0.25, 0.75, 0.25, 1.0, 2.0])
_THRESHOLD = np.full(6, 0.25, np.float32)


def _node(op, *inputs, out="Y", **attributes):
    return helper.make_node(op, list(inputs), [out], **attributes)


def _points(lo, hi, seed=0):
    """Corners, the threshold, and dyadic points of the box."""
    rng = np.random.default_rng(seed)
    x = lo + (hi - lo) * rng.integers(0, 17, size=(200, lo.size)) / 16
    x[:60] = np.where(rng.integers(0, 2, size=(60, lo.size)), lo, hi)
    x[60:90] = np.clip(0.25, lo, hi)
    return x


def _check(path, kind, lo, hi, what, method="approx", **options):
    sets = reach_model(load_onnx(path), flat_set(kind, lo, hi), method, what, **options)
    outputs = replay_onnx(path, _points(lo, hi), [1, lo.size])
    assert_covered(sets, outputs, what)
    assert len(sets) == 1
    return sets[0].bounds(), np.asarray(outputs).reshape(200, -1)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("constant_first", [False, True], ids=["x-op-c", "c-op-x"])
@pytest.mark.parametrize("op", _COMPARISONS)
def test_a_comparison_with_a_constant(tmp_path, op, constant_first, kind):
    """The set holds every output, and its bounds are the two values that the
    box really takes. Catches a strict comparison read as a weak one, the
    operands in the wrong order, and an entry decided too early."""
    operands = ("C", "X") if constant_first else ("X", "C")
    path = save_onnx(tmp_path, [_node(op, *operands, out="B"), _node("Cast", "B", to=TensorProto.FLOAT)],
                     [1, 6], [1, 6], {"C": _THRESHOLD[None]})
    (lb, ub), outputs = _check(path, kind, _LO, _HI, f"{op} {operands}")
    np.testing.assert_array_equal(np.round(lb, 5), outputs.min(0))
    np.testing.assert_array_equal(np.round(ub, 5), outputs.max(0))


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("op", _COMPARISONS)
def test_a_comparison_of_two_computed_tensors(tmp_path, op, kind):
    """x against -x: both operands are sets."""
    path = save_onnx(tmp_path, [_node("Neg", "X", out="N"), _node(op, "X", "N", out="B"),
                                _node("Cast", "B", to=TensorProto.FLOAT)], [1, 6], [1, 6])
    _check(path, kind, _LO, _HI, f"{op} of two sets")


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("branches", ["x-c", "c-x", "x-n", "c-d"])
def test_where(tmp_path, branches, kind):
    """X > 0.25 chooses between two branches: the input, its negative or a
    constant. Catches swapped branches and a chosen branch that is lost."""
    names = {"x": "X", "n": "N", "c": "K", "d": "L"}
    first, second = (names[b] for b in branches.split("-"))
    path = save_onnx(
        tmp_path, [_node("Neg", "X", out="N"), _node("Greater", "X", "C", out="B"), _node("Where", "B", first, second)],
        [1, 6], [1, 6], {"C": _THRESHOLD[None], "K": np.full((1, 6), 5.0, np.float32),
                         "L": np.arange(6, dtype=np.float32)[None]})
    (lb, ub), outputs = _check(path, kind, _LO, _HI, f"Where {branches}")
    decided = [0, 1, 3, 5]             # the comparison is decided there, so only one branch counts
    np.testing.assert_allclose(lb[decided].reshape(-1), outputs.min(0)[decided], atol=1e-5)
    np.testing.assert_allclose(ub[decided].reshape(-1), outputs.max(0)[decided], atol=1e-5)


@pytest.mark.parametrize("kind", _KINDS)
def test_where_broadcasts_its_operands(tmp_path, kind):
    """A condition of shape (2, 3), a branch of shape (1, 3) and a scalar."""
    lo, hi = _LO, _HI
    path = save_onnx(
        tmp_path,
        [_node("Reshape", "X", "S", out="R"), _node("Less", "R", "C", out="B"), _node("Where", "B", "K", "Z")],
        [1, 6], [2, 3], {"S": np.int64([2, 3]), "C": np.float32(0.25),
                         "K": np.float32([[1, 2, 3]]), "Z": np.float32(-7)})
    _check(path, kind, lo, hi, "Where with broadcast")


def test_where_with_a_stored_condition(tmp_path):
    path = save_onnx(tmp_path, [_node("Where", "M", "X", "K")], [1, 6], [1, 6],
                     {"M": np.array([[1, 0, 1, 0, 1, 0]], bool), "K": np.full((1, 6), 5.0, np.float32)})
    (lb, ub), outputs = _check(path, "Star", _LO, _HI, "Where with a mask")
    np.testing.assert_allclose(lb.reshape(-1)[1::2], 5.0)
    np.testing.assert_allclose(ub.reshape(-1)[1::2], 5.0)


def test_where_refuses_a_branch_that_is_not_finite(tmp_path):
    path = save_onnx(tmp_path, [_node("Greater", "X", "C", out="B"), _node("Where", "B", "X", "K")], [1, 6], [1, 6],
                     {"C": _THRESHOLD[None], "K": np.full((1, 6), -np.inf, np.float32)})
    with pytest.raises(UnsupportedError, match="finite"):
        reach_model(load_onnx(path), flat_set("Star", _LO, _HI), "approx", "inf")


@pytest.mark.parametrize("kind", _KINDS)
def test_cast_to_bool(tmp_path, kind):
    """bool is x != 0: only an entry that is always 0 is false."""
    lo, hi = np.array([-2.75, -0.75, 0.0, 0.25, 0.0, -1.0]), np.array([-1.25, 0.75, 0.0, 0.75, 4.5, 0.0])
    path = save_onnx(tmp_path, [_node("Cast", "X", out="B", to=TensorProto.BOOL),
                                _node("Cast", "B", to=TensorProto.FLOAT)], [1, 6], [1, 6])
    (lb, ub), _ = _check(path, kind, lo, hi, "Cast to bool")
    np.testing.assert_array_equal(np.round(lb.reshape(-1), 5), [1, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(np.round(ub.reshape(-1), 5), [1, 1, 0, 1, 1, 1])


def test_where_refuses_integer_branches(tmp_path):
    """3 // 2 is 1 on integers. A Where that gave the integers 3 and 5 as a
    set would hand them to the Div of real numbers, which gives 1.5."""
    path = save_onnx(tmp_path, [
        _node("Greater", "X", "C", out="B"), _node("Where", "B", "K", "L", out="I"), _node("Div", "I", "T", out="Q"),
        _node("Cast", "Q", to=TensorProto.FLOAT)], [1, 6], [1, 6],
        {"C": _THRESHOLD[None], "K": np.full((1, 6), 3), "L": np.full((1, 6), 5), "T": np.int64([2])})
    with pytest.raises(UnsupportedError, match="integer"):
        reach_model(load_onnx(path), flat_set("Star", _LO, _HI), "approx", "integers")


@pytest.mark.parametrize("nodes", [
    [_node("Greater", "X", "C", out="B"), _node("Cast", "B", to=TensorProto.FLOAT)],
    [_node("Cast", "X", out="B", to=TensorProto.BOOL), _node("Cast", "B", to=TensorProto.FLOAT)],
    [_node("Where", "M", "X", "C")],
], ids=["compare", "cast-to-bool", "where"])
def test_the_exact_method_refuses_them(tmp_path, nodes):
    inits = {"C": _THRESHOLD[None], "M": np.array([[1, 0, 1, 0, 1, 0]], bool)}
    path = save_onnx(tmp_path, nodes, [1, 6], [1, 6],
                     {name: inits[name] for node in nodes for name in node.input if name in inits})
    with pytest.raises(UnsupportedError):
        reach_model(load_onnx(path), flat_set("Star", _LO, _HI), "exact", "exact")


@pytest.mark.parametrize("nodes", [
    [_node("Less", "X", "C", out="B"), _node("Cast", "B", out="F", to=TensorProto.FLOAT)],
    [_node("Cast", "X", out="B", to=TensorProto.BOOL), _node("Cast", "B", out="F", to=TensorProto.FLOAT)],
    [_node("Greater", "X", "C", out="B"), _node("Where", "B", "X", "C", out="F")],
], ids=["compare", "cast-to-bool", "where"])
def test_an_open_answer_is_not_tied_to_the_input(tmp_path, nodes):
    """F - X for F = (X < 0), F = (X != 0) and F = Where(X > 0, X, 0), over a
    box that leaves every answer open: the result has as many variables as
    the input, in a box of the same form. Catches a star whose variables the
    Sub takes for those of the input (Star.from_bounds in place of
    fresh_from_bounds)."""
    lo, hi = np.full(3, -1.0), np.full(3, 1.0)
    path = save_onnx(tmp_path, nodes + [_node("Sub", "F", "X")], [1, 3], [1, 3],
                     {"C": np.zeros((1, 3), np.float32)} if "C" in nodes[0].input else {})
    sets = reach_model(load_onnx(path), flat_set("Star", lo, hi), "approx", "F - X")
    points = np.array(np.meshgrid(*[[-1.0, -0.5, 0.0, 0.5, 1.0]] * 3)).reshape(3, -1).T
    assert_covered(sets, replay_onnx(path, points, [1, 3]), "F - X")


def test_the_pieces_of_an_exact_split_stay_paired(tmp_path):
    """Where(Relu(X) > 0.25, Relu(X), X), the Relu split exactly: the
    condition, one branch and the other are lists of pieces, and piece k of
    each belongs to piece k of the others. Catches a rule that reads the
    first piece for all of them."""
    path = save_onnx(tmp_path, [_node("Relu", "X", out="R"), _node("Greater", "R", "C", out="B"),
                                _node("Where", "B", "R", "X")], [1, 2], [1, 2], {"C": np.float32([[0.25, 0.25]])})
    lo, hi = np.array([-1.0, -0.5]), np.array([1.0, 0.75])
    sets = reach_model(load_onnx(path), flat_set("Star", lo, hi), "exact", "pieces",
                       layer_methods={"Compare": "approx", "Where": "approx"})
    assert len(sets) > 1
    assert_covered(sets, replay_onnx(path, _points(lo, hi), [1, 2]), "pieces")


@pytest.mark.parametrize("kind", _KINDS)
def test_every_piece_uses_its_own_operands(tmp_path, kind):
    """The rules on two pieces that have nothing in common, as an exact layer
    in front can give them. The first entry of each condition is decided, the
    other way in the other piece, and the second one is open."""
    def pieces(*boxes):
        return [flat_set(kind, np.float64(lo), np.float64(hi)) for lo, hi in boxes]

    def bounds(word, layer, first, *others):
        node = NodeInputs(operands=others, shapes=((1, 2),) * (1 + len(others)))
        out = RULES[(word, type(first[0]), "approx")](layer, first, node, RuleOptions())
        return [np.round(np.reshape(end, -1), 5).tolist() for piece in out for end in piece.bounds()]

    condition = pieces(([1, 0], [1, 1]), ([0, 0], [0, 1]))
    x = pieces(([0, 0], [1, 1]), ([2, 2], [3, 3]))
    y = pieces(([10, 10], [11, 11]), ([12, 12], [13, 13]))
    assert bounds("Where", None, condition, x, y) == [[0, 0], [1, 11], [12, 2], [13, 13]]

    path = save_onnx(tmp_path, [_node("Neg", "X", out="N"), _node("Greater", "X", "N", out="B"),
                                _node("Cast", "B", to=TensorProto.FLOAT)], [1, 2], [1, 2])
    greater, = [m for m in load_onnx(path).modules() if type(m).__name__ == "OnnxCompare"]
    a = pieces(([4, 0], [5, 2]), ([0, 0], [1, 2]))
    b = pieces(([2, 1], [3, 3]), ([2, 1], [3, 3]))
    assert bounds("Compare", greater, a, b) == [[1, 0], [1, 1], [0, 0], [0, 1]]
    assert bounds("Compare", greater, b, a) == [[0, 0], [0, 1], [1, 0], [1, 1]]


def test_verify_decides_both_ways(tmp_path):
    """y = x where x > 0.25, else 5."""
    path = save_onnx(tmp_path, [_node("Greater", "X", "C", out="B"), _node("Where", "B", "X", "K")], [1, 1], [1, 1],
                     {"C": np.float32([[0.25]]), "K": np.float32([[5.0]])})
    above_two = n2v.HalfSpace(np.array([[-1.0]]), np.array([[-2.0]]))
    assert n2v.verify(path, n2v.Spec.from_box([0.5], [1.0], above_two)).verdict == "UNSAT"
    result = n2v.verify(path, n2v.Spec.from_box([0.0], [1.0], above_two))
    assert result.verdict == "SAT" and np.reshape(result.counterexample.x, -1)[0] <= 0.25


def test_check_support_names_them(tmp_path):
    path = save_onnx(tmp_path, [_node("Greater", "X", "C", out="B"), _node("Where", "B", "X", "K")], [1, 6], [1, 6],
                     {"C": _THRESHOLD[None], "K": np.zeros((1, 6), np.float32)})
    text = str(n2v.check_support(load_onnx(path)))
    assert "compare_star_approx" in text and "where_star_approx" in text
