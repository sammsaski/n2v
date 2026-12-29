"""The entries of a softmax add up to 1, strict rows that touch a set, and base ** x.

The oracle of the softmax and of the power is exact or 50-digit arithmetic: a
set must hold every such value, and the ranges it gives are compared with the
ranges over many points.
"""

import decimal
from fractions import Fraction

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper

import n2v
from n2v.nn.layer_ops.pow_reach import pow_box_exact, pow_star_approx, pow_star_exact, pow_zono_approx
from n2v.nn.layer_ops.softmax_reach import softmax_star_approx
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.utils.verify_specification import verify_specification

decimal.getcontext().prec = 50


def _softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _reach(lo, hi, shape, axis, **options):
    star = Star.from_bounds(np.ravel(lo), np.ravel(hi))
    (out,) = softmax_star_approx(None, [star], NodeInputs(shapes=(shape,), arguments={"axis": axis}),
                                 RuleOptions(**options))
    return out


def _largest(star, row):
    """The largest value of row . y over a star, by an LP in the tests."""
    from scipy.optimize import linprog
    cost = -(row @ star.V)
    done = linprog(cost[1:], star.C, star.d.ravel(), bounds=np.hstack([star.predicate_lb, star.predicate_ub]))
    assert done.status == 0
    return -(done.fun + cost[0])


@pytest.mark.parametrize("shape, axis", [((1, 5), -1), ((3, 4), 1), ((3, 4), 0), ((2, 3, 2), 1), ((1, 1, 6), 2)])
@pytest.mark.parametrize("ranges", ["estimate", "lp"])
def test_every_group_adds_up_to_one(shape, axis, ranges):
    rng = np.random.default_rng(3)
    lo = rng.uniform(-2, 1, shape)
    hi = lo + rng.uniform(0, 3, shape)
    out = _reach(lo, hi, shape, axis, ranges=ranges)
    index = np.arange(out.dim).reshape(shape)
    groups = np.moveaxis(index, axis, -1).reshape(-1, shape[axis])
    for members in groups:
        row = np.zeros(out.dim)
        row[members] = 1.0
        assert abs(_largest(out, row) - 1) < 1e-9 and abs(_largest(out, -row) + 1) < 1e-9
    # No constraint ties entries of two groups: one entry of each group can be largest at once.
    if len(groups) > 1:
        low, high = (np.ravel(e) for e in out.estimate_bounds())
        row = np.zeros(out.dim)
        row[groups[:, 0]] = 1.0
        reachable = [min(high[g[0]], 1 - low[g[1:]].sum()) for g in groups]
        assert abs(_largest(out, row) - sum(reachable)) < 1e-9


@pytest.mark.parametrize("shape, axis", [((1, 5), -1), ((3, 4), 1), ((3, 4), 0), ((2, 3, 2), 1)])
def test_the_set_holds_every_softmax(shape, axis):
    """A softmax rounded to float64 satisfies every constraint of the star,
    decided in fractions."""
    rng = np.random.default_rng(4)
    for scale in (1e-9, 0.1, 3.0, 800.0):
        lo = rng.uniform(-1, 1, shape) * scale
        hi = lo + rng.uniform(0, 1, shape) * scale * (rng.uniform(size=shape) < 0.8)
        out = _reach(lo, hi, shape, axis)
        center = [Fraction(float(v)) for v in out.V[:, 0]]
        # The variable and the width of each entry; variable 0 is the tag of the call.
        own = {int(e): (int(v), Fraction(float(out.V[e, 1 + v]))) for e, v in zip(*np.nonzero(out.V[:, 1:]))}
        assert len(own) >= 1 and all(v > 0 for v, _ in own.values())
        rows = [([(int(v), Fraction(float(row[v]))) for v in np.flatnonzero(row)], Fraction(float(end)))
                for row, end in zip(out.C, out.d.ravel())]
        for _ in range(15):
            x = np.where(rng.uniform(size=shape) < 0.5, lo, hi) if rng.uniform() < 0.5 else rng.uniform(lo, hi)
            y = _softmax(x, axis).ravel()
            alpha = {v: (Fraction(float(y[e])) - center[e]) / width for e, (v, width) in own.items()}
            assert all(abs(a) <= 1 for a in alpha.values())
            assert all(sum((c * alpha.get(v, 0) for v, c in row), Fraction(0)) <= end for row, end in rows)


def test_the_right_hand_sides_are_rounded_outward():
    """The exact sum of the stored coefficients times an exact member stays
    within the row: checked in fractions at the ends of the range of one free
    entry."""
    rng = np.random.default_rng(6)
    for _ in range(300):
        n = int(rng.integers(2, 7))
        lo = rng.uniform(-3, 3, n)
        out = _reach(lo, lo + rng.uniform(0, 2, n), (1, n), -1)
        radius = [Fraction(float(out.V[i, 2 + i])) for i in range(n)]
        center = [Fraction(float(v)) for v in out.V[:, 0]]
        # The exact statement: sum(radius * alpha) = 1 - sum(center).
        need = 1 - sum(center)
        upper, lower = out.C[-2], out.C[-1]
        assert [Fraction(float(v)) for v in upper[1:]] == radius
        assert [Fraction(float(v)) for v in lower[1:]] == [-r for r in radius]
        assert Fraction(float(out.d[-2, 0])) >= need and Fraction(float(out.d[-1, 0])) >= -need
        assert Fraction(float(out.d[-2, 0])) - need < Fraction(1, 10 ** 14)


def _model(tmp_path, nodes, shape_in, shape_out, inits=()):
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(shape_in))],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(shape_out))],
                              [numpy_helper.from_array(np.asarray(v, dtype=np.float32), k) for k, v in inits])
    path = str(tmp_path / "m.onnx")
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), path)
    return path


def _verdict(path, low, high, *rows):
    """The verdict for a box and unsafe rows (coefficients, bound, strict)."""
    regions = [n2v.HalfSpace(np.array([g], dtype=float), np.array([[b]], dtype=float), strict=np.array([s]))
               for g, b, s in rows]
    return n2v.verify(path, n2v.Spec.from_box(np.array(low, dtype=float), np.array(high, dtype=float), regions),
                      methods=("falsify", "approx")).verdict


def test_a_sum_of_softmax_entries_is_proved(tmp_path):
    path = _model(tmp_path, [helper.make_node("Softmax", ["x"], ["y"], axis=-1)], (1, 3), (1, 3))
    box = [-10.0] * 3, [10.0] * 3
    assert _verdict(path, *box, ([-1, -1, -1], -1.01, False), ([1, 1, 1], 0.99, False)) == "UNSAT"
    assert _verdict(path, *box, ([-1, -1, 0], -0.9, False)) == "SAT"


@pytest.mark.parametrize("strict", [False, True])
def test_a_strict_row_that_only_touches_the_set_is_missed(strict):
    """The set [0, 1] x [2, 3] and the rows y < 0 and y > 1: the closed rows
    meet it, the strict ones do not."""
    def answer(star, *rows):
        spec = [n2v.HalfSpace(np.array([g], dtype=float), np.array([[b]], dtype=float), strict=np.array([strict]))
                for g, b in rows]
        return verify_specification([star], spec).verdict
    touching = "UNSAT" if strict else "UNKNOWN"
    star = Star.from_bounds(np.array([0.0, 2.0]), np.array([1.0, 3.0]))
    assert answer(star, ([1, 0], 0.0), ([-1, 0], -1.0)) == touching
    assert answer(star, ([1, 1], 2.0)) == touching
    assert answer(star, ([1, 0], np.nextafter(0.0, 1.0))) == "UNKNOWN"
    assert answer(star, ([-1, 0], np.nextafter(-1.0, 0.0))) == "UNKNOWN"
    # A rounding radius belongs to the set.
    wide = star.affine_map(np.eye(2) / 3.0)
    assert np.any(wide.rounding_radius > 0)
    assert answer(wide, ([-3, 0], -1.0)) == "UNKNOWN"


def test_a_strict_row_and_a_closed_row_together():
    """y0 < 0 and y1 <= 5: one missed row is enough. y0 <= 0 and y1 < 9: the
    strict one does not touch."""
    star = Star.from_bounds(np.array([0.0, 2.0]), np.array([1.0, 3.0]))
    for strict, verdict in (([True, False], "UNSAT"), ([False, True], "UNKNOWN")):
        spec = n2v.HalfSpace(np.eye(2), np.array([[0.0], [5.0]]), strict=np.array(strict))
        assert verify_specification([star], spec).verdict == verdict


_EXPONENTS = [(-3.0, 2.0), (0.0, 2.0), (-1.5, -1.5), (0.25, 0.75), (-40.0, 30.0)]


@pytest.mark.parametrize("base", [2.0, 0.5, 1.0, 1.0000001, 10.0, 0.037, 3.7])
def test_a_constant_to_the_power_of_a_set(base):
    """Every entry's range holds base ** x (50 digits) at both ends and is as
    tight as float64 allows."""
    lo, hi = (np.array(v) for v in zip(*_EXPONENTS))
    node = NodeInputs(operands=(np.array(base),), position=1, shapes=((1, 5), ()))
    results = [np.ravel(e) for e in pow_star_approx(None, [Star.from_bounds(lo, hi)], node, RuleOptions())[0]
               .estimate_bounds()]
    zono = pow_zono_approx(None, [Zono.from_bounds(lo, hi)], node, RuleOptions())[0].bounds()
    box = pow_box_exact(None, [Box(lo, hi)], node, RuleOptions())[0]
    for low, high in (results, zono, (box.lb, box.ub)):
        for i, (a, b) in enumerate(_EXPONENTS):
            ends = sorted(decimal.Decimal(base) ** decimal.Decimal(v) for v in (a, b))
            l, h = decimal.Decimal(float(np.ravel(low)[i])), decimal.Decimal(float(np.ravel(high)[i]))
            assert l <= ends[0] and ends[1] <= h
            assert h - l <= (ends[1] - ends[0]) + ends[1] * decimal.Decimal("1e-13")


def test_the_powers_of_a_constant_that_have_no_rule_are_refused():
    star = [Star.from_bounds(np.zeros(2), np.ones(2))]
    for base in (0.0, -2.0, np.inf, np.nan, np.array([2.0, 3.0])):
        with pytest.raises(NotImplementedError, match="base"):
            pow_star_approx(None, star, NodeInputs(operands=(np.asarray(base),), position=1, shapes=((1, 2), ())),
                            RuleOptions())
    with pytest.raises(NotImplementedError, match="approx"):
        pow_star_exact(None, star, NodeInputs(operands=(np.array(2.0),), position=1, shapes=((1, 2), ())),
                       RuleOptions())
    with pytest.raises(ValueError, match="float64"):
        pow_star_approx(None, [Star.from_bounds(np.zeros(2), np.full(2, 2000.0))],
                        NodeInputs(operands=(np.array(2.0),), position=1, shapes=((1, 2), ())), RuleOptions())


def test_a_whole_number_type_of_the_base_is_refused():
    """ONNX gives the result in the type of the base: 2 ** 0.5 is then 1."""
    with pytest.raises(NotImplementedError, match="base"):
        pow_star_approx(None, [Star.from_bounds(np.zeros(2), np.ones(2))],
                        NodeInputs(operands=(np.array(2, dtype=np.int64),), position=1, shapes=((1, 2), ())),
                        RuleOptions())


def test_the_rounding_radius_of_the_exponent_is_part_of_its_range():
    star = Star.from_bounds(np.zeros(2), np.ones(2))
    wide = Star._trusted(star.V, star.C, star.d, star.predicate_lb, star.predicate_ub,
                         rounding_radius=np.array([0.5, 0.0]))
    (out,) = pow_star_approx(None, [wide], NodeInputs(operands=(np.array(4.0),), position=1, shapes=((1, 2), ())),
                             RuleOptions())
    low, high = (np.ravel(e) for e in out.estimate_bounds())
    assert low[0] <= 0.5 and high[0] >= 8.0 and low[1] > 0.99 and high[1] < 4.01


def test_a_network_with_a_constant_base(tmp_path):
    path = _model(tmp_path, [helper.make_node("Pow", ["c", "x"], ["y"])], (1, 2), (1, 2), [("c", 2.0)])
    assert _verdict(path, [0.0, -1.0], [2.0, 1.0], ([-1, 0], -4.01, False), ([0, 1], 0.49, False)) == "UNSAT"
    assert _verdict(path, [0.0, -1.0], [2.0, 1.0], ([-1, 0], -3.9, False)) == "SAT"
    assert n2v.check_support(n2v.NeuralNetwork.from_onnx(path)).supported


def test_a_sum_row_keeps_a_torch_softmax_usable_in_a_chain():
    net = nn.Sequential(nn.Linear(3, 3), nn.Softmax(dim=-1), nn.Linear(3, 1))
    with torch.no_grad():
        net[2].weight[:] = 1.0
        net[2].bias[:] = 0.0
    (out,) = n2v.reach(net, Star.from_bounds(-np.ones(3), np.ones(3)), "approx")
    assert abs(_largest(out, np.ones(1)) - 1) < 1e-6 and abs(_largest(out, -np.ones(1)) + 1) < 1e-6
