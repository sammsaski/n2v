"""Properties with products and quotients, decided as more outputs of the network."""
import copy
import itertools

import numpy as np
import onnx
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper

from n2v.refine.formula import TooManySets, lower_rows, unsafe_sets
from n2v.refine.graph import agrees, lower_graph
from n2v.refine.graph_bounds import GraphBatch
from n2v.refine.graph_split import Region, verify_regions
from n2v.refine.types import LinearSpec, Status
from n2v.utils.model_loader import load_onnx
from n2v.utils.vnnlib2 import evaluate_ast

X0, X1, Y0, Y1 = ("var", "in", 0), ("var", "in", 1), ("var", "out", 0), ("var", "out", 1)
BOX = np.array([-1.0, -1.0]), np.array([1.0, 1.0])


def number(c):
    return "const", float(c)


def difference(row, x, y):
    return evaluate_ast(row[0], x, y) - evaluate_ast(row[1], x, y)


def network(seed=0, outputs=2, width=6):
    torch.manual_seed(seed)
    return fx.symbolic_trace(nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, outputs))).eval()


def lowered(model, *assertions, reasons=None):
    rows, sets = unsafe_sets(assertions, *BOX)
    found = lower_rows(model, (1, 2), rows, reasons)
    if found is None:
        return None
    return (*found, Region(*BOX, [LinearSpec(np.eye(len(rows))[list(chosen)], np.zeros(len(chosen))) for chosen in sets]))


def random_expression(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        return [X0, X1, Y0, Y1, number(rng.choice([-1.0, 0.0, 0.5, 1.0]))][rng.integers(5)]
    op = ["+", "-", "*"][rng.integers(3)]
    return (op, *(random_expression(rng, depth - 1) for _ in range(rng.integers(1 if op == "-" else 2, 4))))


def random_formula(rng, depth):
    if depth == 0 or rng.random() < 0.2:
        op = ["<=", "<", ">=", ">", "==", "!="][rng.integers(6)]
        if rng.random() < 0.6:                      # one variable and one number, in either order
            pair = [X0, X1, Y0, Y1][rng.integers(4)], number(rng.choice([-2.0, -1.0, 0.0, 0.5, 1.0, 2.0]))
            return (op, *(pair if rng.random() < 0.5 else pair[::-1]))
        return op, random_expression(rng, 2), random_expression(rng, 2)
    return (["and", "or"][rng.integers(2)], *(random_formula(rng, depth - 1) for _ in range(rng.integers(1, 4))))


@pytest.mark.parametrize("seed", range(150))
def test_every_point_of_the_formula_lies_in_a_set(seed):
    rng = np.random.default_rng(seed)
    assertions = [random_formula(rng, 2) for _ in range(rng.integers(1, 3))]
    try:
        rows, sets = unsafe_sets(assertions, *BOX, most=4096)
    except TooManySets:
        pytest.skip("many sets")
    grid = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    for _ in range(300):
        x, y = rng.choice(grid, 2), rng.choice(grid, 2)
        if all(evaluate_ast(a, x, y) for a in assertions):
            assert any(all(difference(rows[i], x, y) <= 0 for i in chosen) for chosen in sets)


@pytest.mark.parametrize("seed", range(60))
def test_the_sets_are_not_larger_than_the_formula(seed):
    """Off the borders of the comparisons, a point of a set satisfies the formula."""
    rng = np.random.default_rng(1000 + seed)
    assertions = [random_formula(rng, 2)]
    try:
        rows, sets = unsafe_sets(assertions, *BOX, most=4096)
    except TooManySets:
        pytest.skip("many sets")
    for _ in range(200):
        x, y = rng.uniform(-1, 1, 2), rng.uniform(-1, 1, 2)
        if any(all(difference(rows[i], x, y) < 0 for i in chosen) for chosen in sets):
            assert evaluate_ast(assertions[0], x, y)


@pytest.mark.parametrize("formula, count", [
    (("and", ("<", Y0, number(1)), (">=", Y0, number(1))), 0),
    (("and", ("<=", Y0, number(1)), (">=", Y0, number(1))), 1),
    (("and", ("<=", number(1), Y0), (">", number(1), Y0)), 0),
    (("and", ("==", Y0, number(0)), ("!=", Y0, number(0))), 0),
    (("and", ("==", Y0, number(0)), ("!=", Y0, number(1))), 1),
    (("and", ("<=", Y0, number(1)), ("!=", Y0, number(1))), 1),
    (("and", (">=", Y0, number(1)), ("!=", Y0, number(1))), 1),
    (("and", ("==", Y0, number(0)), ("==", Y0, number(1))), 0),
    ((">", X0, number(1)), 0),                                          # the box ends there
    ((">", X0, number(0.5)), 1),
    (("and", (">", X0, number(-2)), ("<=", X0, number(-1))), 1),        # the box ends at -1, and the strict bound before
    (("and", (">", X0, number(-1)), ("<=", X0, number(-1))), 0),
    (("or", ("<=", Y0, Y1), ("and", ("<=", Y0, Y1), ("<=", Y0, X0))), 1),       # the second one is part of the first
])
def test_sets_that_cannot_hold_are_left_out(formula, count):
    assert len(unsafe_sets([formula], *BOX)[1]) == count


def test_bounds_of_the_box_need_no_row():
    rows, sets = unsafe_sets([("and", (">=", X0, number(-1)), ("<=", X0, number(1))), ("<=", Y0, Y1)], *BOX)
    assert len(rows) == 1 and sets == [(0,)]


def test_too_many_sets_are_refused():
    part = [("or", ("<=", ("*", X0, Y0), number(i)), ("<=", ("*", X1, Y1), number(i))) for i in range(12)]
    with pytest.raises(TooManySets):
        unsafe_sets(part, *BOX, most=100)


EXPRESSIONS = [
    ("*", X0, X0), ("*", X0, Y0), ("*", number(3), ("+", X0, ("*", Y1, number(0.1)))),
    ("*", ("+", X1, ("*", Y0, number(0.1))), ("+", X1, ("*", Y0, number(0.1)))), ("-", Y1), ("-", X0, Y1, number(2)),
    ("/", Y0, number(4)), ("/", X0, ("+", number(3), X1)), ("*", X0, X1, Y0), ("+", number(1), number(2))]


@pytest.mark.parametrize("expression", EXPRESSIONS)
def test_the_new_outputs_are_the_expressions(expression):
    model = network()
    net, model_too, _ = lowered(model, ("<=", expression, Y0))
    for x in np.random.default_rng(0).uniform(-1, 1, (20, 2)).astype(np.float32):
        y = model(torch.tensor(x)[None]).detach().numpy().reshape(-1)
        want = evaluate_ast(expression, x.astype(np.float64), y.astype(np.float64)) - float(y[0])
        assert net(torch.tensor(x)[None]).item() == pytest.approx(want, abs=1e-5)
    assert agrees(net, model_too, (1, 2), *BOX)


def test_saturations_are_not_merged_into_one_operation():
    """Two ReLUs of one number are one function in the graph of a network. Here each keeps its own rounding."""
    signs = nn.Linear(2, 2)
    with torch.no_grad():
        signs.weight.copy_(torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
        signs.bias.copy_(torch.tensor([0.5, -0.5]))
    model = fx.symbolic_trace(nn.Sequential(signs, nn.ReLU(), nn.Linear(2, 2))).eval()
    assert "piecewise" in lower_graph(model, (1, 2)).kinds
    net, both, _ = lowered(model, ("<=", ("*", X0, Y0), Y1))
    assert "piecewise" not in net.kinds and agrees(net, both, (1, 2), *BOX)


def test_a_wrong_reading_is_noticed():
    net, _, _ = lowered(network(), ("<=", ("*", X0, Y0), Y1))
    _, other, _ = lowered(network(), ("<=", ("*", X1, Y0), Y1))
    assert not agrees(net, other, (1, 2), *BOX)


def least(model, formula_value, count=201):
    side = np.linspace(-1, 1, count)
    x = np.array(list(itertools.product(side, side)))
    y = model(torch.tensor(x, dtype=torch.float32)).detach().numpy().astype(np.float64)
    return min(formula_value(a, b) for a, b in zip(x, y))


@pytest.mark.parametrize("seed", range(4))
def test_a_true_property_is_proved_and_a_false_one_is_not(seed):
    model = network(seed)
    value = ("+", ("*", X0, Y0), ("*", X1, X1), ("*", Y1, Y1))
    low = least(model, lambda x, y: evaluate_ast(value, x, y))
    for shift, wanted in ((-0.05, Status.UNSAT), (0.02, Status.SAT)):
        net, _, region = lowered(model, ("<=", value, number(low + shift)))
        found = verify_regions(net, [region], 20.0)
        assert found.status == [wanted]


def test_a_formula_that_nothing_excludes_has_an_empty_set():
    """Its closure is everything, so no bound can refute it."""
    assert unsafe_sets([("!=", Y0, Y1)], *BOX) == ([], [()])


def test_an_unknown_part_of_the_network_is_refused():
    class Odd(nn.Module):
        def forward(self, x):
            return torch.special.gammaln(x + 3)
    reasons = []
    assert lowered(fx.symbolic_trace(Odd()), ("<=", Y0, Y1), reasons=reasons) is None
    assert reasons


@pytest.mark.parametrize("index", [("in", 2), ("out", 2)])
def test_a_variable_that_does_not_exist_is_an_error(index):
    with pytest.raises(ValueError, match="has 2 entries there"):
        lowered(network(), ("<=", ("var", *index), ("*", Y0, Y1)))


def limited(gain=1000.0, limit=100.1):
    """relu(v) - relu(v - limit) for a v of the size of `gain`: at most the limit, and in 32 bits above it by some
    units of the numbers that cancel."""
    first, second, last = nn.Linear(2, 8), nn.Linear(8, 2), nn.Linear(2, 1, bias=False)
    torch.manual_seed(0)
    with torch.no_grad():
        first.weight.copy_(torch.randn(8, 2) * gain)
        second.weight.copy_((torch.rand(8) + 0.1).expand(2, 8))
        second.bias.copy_(torch.tensor([0.0, -limit]))
        last.weight.copy_(torch.tensor([[1.0, -1.0]]))
    return fx.symbolic_trace(nn.Sequential(first, nn.ReLU(), second, nn.ReLU(), last)).eval()


@pytest.mark.parametrize("seed", range(20))
def test_the_bounds_hold_for_a_run_in_32_bits(seed):
    """At a single point the bounds without the error of such a run are far too narrow, so this test sees it."""
    torch.manual_seed(seed)
    model = network(seed, width=40)
    net, _, _ = lowered(model, ("<=", ("*", number(1), Y0), Y1))
    outside = 0
    for x in np.random.default_rng(seed).uniform(-1, 1, (20, 2)).astype(np.float32):
        y = model(torch.tensor(x)[None]).detach().numpy()[0].astype(np.float64)
        box = x[None].astype(np.float64)
        for tighten in (False, True):
            batch = GraphBatch(net, box, box, tighten=tighten)
            rows = torch.tensor([[[1.0], [-1.0]]], dtype=torch.float64)
            low = batch.backward(len(net.ops) - 1, rows)[0][0]
            assert low[0] <= y[0] - y[1] <= -low[1]
            assert batch.lo[-1] <= y[0] - y[1] <= batch.hi[-1]
        outside += abs(net(torch.tensor(x)[None]).item() - (y[0] - y[1])) > 1e-12
    assert outside > 10


def test_what_only_holds_in_exact_numbers_is_not_proved():
    """The output is at most 100. A run in 32 bits exceeds that."""
    model = limited()
    x = np.random.default_rng(0).uniform(-1, 1, (4000, 2)).astype(np.float32)
    run = model(torch.tensor(x)).detach().numpy().astype(np.float64).max()
    exact = copy.deepcopy(model).double()(torch.tensor(x, dtype=torch.float64)).max().item()
    limit = float(np.float32(100.1)) + 1e-9
    assert exact <= limit < run
    for end, wanted in ((limit, Status.UNKNOWN), (110.0, Status.UNSAT)):
        net, _, region = lowered(model, ("<=", number(end), ("*", number(1), Y0)))
        assert verify_regions(net, [region], 2.0, max_boxes=2000).status == [wanted]


def test_the_formula_itself_is_exact():
    """The rounding of a run belongs to the network. Large numbers of the formula do not weaken the bounds."""
    model, big = network(), number(1e6)
    value = ("+", ("*", big, X0), Y0, ("-", ("*", big, X0)))
    low = least(model, lambda x, y: float(y[0]))
    net, _, region = lowered(model, ("<=", value, number(low - 0.01)))
    assert verify_regions(net, [region], 20.0).status == [Status.UNSAT]


def test_an_operation_with_an_unknown_error_in_32_bits_is_refused():
    reasons = []
    model = fx.symbolic_trace(nn.Sequential(nn.Linear(2, 3), nn.Sigmoid(), nn.Linear(3, 2))).eval()
    assert lowered(model, ("<=", ("*", Y0, Y1), number(-3)), reasons=reasons) is None
    assert "32 bits" in reasons[0]


def onnx_network(path, width, *nodes):
    """A network with two inputs, whose nodes lead from x to y."""
    index = [numpy_helper.from_array(np.array([i], dtype=np.int64), name) for i, name in enumerate(("first", "second"))]
    graph = helper.make_graph([helper.make_node(kind, list(of), [to], **more) for kind, of, to, more in nodes], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, width])], index)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), str(path))
    return load_onnx(str(path)).eval()


def at_a_point(model, x, assertion):
    """The answer of the splits for the box that is only the point x."""
    box = x.astype(np.float64), x.astype(np.float64)
    rows, sets = unsafe_sets([assertion], *box)
    net, _ = lower_rows(model, (1, 2), rows)
    region = Region(*box, [LinearSpec(np.eye(len(rows))[list(chosen)], np.zeros(len(chosen))) for chosen in sets])
    return verify_regions(net, [region], 5.0).status[0]


def rounded_up(exact, rounded):
    """A point whose rounded value is more than 1e-8 above the exact one."""
    x = np.random.default_rng(0).uniform(0.5, 1, (1000, 2)).astype(np.float32)
    return x[np.argmax(rounded(x).astype(np.float64) - exact(x.astype(np.float64)) > 1e-8)]


def test_a_square_in_the_property_is_not_the_rounded_one_of_the_network(tmp_path):
    model = onnx_network(tmp_path / "net.onnx", 1, ("Gather", ["x", "first"], "a", {"axis": 1}),
                         ("Mul", ["a", "a"], "y", {}))
    x = rounded_up(lambda x: x[:, 0] ** 2, lambda x: x[:, 0] * x[:, 0])
    y = model(torch.tensor(x)[None]).item()
    assert y - float(x[0]) ** 2 > 1e-8                                  # a counterexample
    error = "-", Y0, ("*", X0, X0)
    assert at_a_point(model, x, (">=", error, number(1e-8))) is not Status.UNSAT
    assert at_a_point(model, x, (">=", error, number(1e-6))) is Status.UNSAT


def test_a_sum_in_the_property_is_not_the_rounded_one_of_the_network(tmp_path):
    model = onnx_network(tmp_path / "net.onnx", 1, ("Gather", ["x", "first"], "a", {"axis": 1}),
                         ("Gather", ["x", "second"], "b", {"axis": 1}), ("Add", ["a", "b"], "c", {}),
                         ("Relu", ["c"], "y", {}))
    x = rounded_up(lambda x: x.sum(1), lambda x: x[:, 0] + x[:, 1])
    y = model(torch.tensor(x)[None]).item()
    total = "+", X0, X1
    assert y ** 2 - (float(x[0]) + float(x[1])) ** 2 > 1e-8             # a counterexample
    error = "-", ("*", Y0, Y0), ("*", total, total)
    assert at_a_point(model, x, (">=", error, number(1e-8))) is not Status.UNSAT
    assert at_a_point(model, x, (">=", error, number(1e-5))) is Status.UNSAT


def test_two_decimals_that_are_one_float64_number_are_no_contradiction():
    """Y_0 < 0.1 and Y_0 >= 0.09999999999999999999999 hold for some numbers. The reader gives 0.1 for both, with the
    distance of the decimal."""
    far = 5.6e-18
    below = ("<", ("var", "out", 0), ("const", 0.1, far))
    above = (">=", ("var", "out", 0), ("const", 0.1, far))
    assert unsafe_sets([below, above], *BOX)[1]
