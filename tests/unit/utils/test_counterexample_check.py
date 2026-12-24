"""The last test of a counterexample: rows of the unsafe set that hold only by
rounding, and files that declare a number type the weights do not show."""

from fractions import Fraction

import numpy as np
import pytest
from onnx import TensorProto, helper

import n2v
from n2v.sets import HalfSpace
from n2v.utils.onnx_validate import check_witness
from tests.cell_support import save_onnx


@pytest.mark.parametrize("strict,bound", [(True, 1.0), (False, 0.0)])
def test_a_row_that_holds_only_by_rounding_is_no_counterexample(strict, bound):
    """2^54 + 1 - 2^54 is 1, and 0 in float64."""
    row = HalfSpace([[2.0**54, 1.0, -2.0**54]], [bound], strict=[strict])
    assert row.contains(np.ones(3))
    assert check_witness(lambda x: np.ones(3), [0.0], [0.0], [0.0], [[row]]) is None


def test_the_rows_are_decided_as_fractions_decide_them():
    """Random rows with cancellation. An accepted output satisfies its row in
    exact arithmetic, and one that satisfies it clearly is accepted."""
    rng = np.random.default_rng(1)
    wrong_in_floating_point = 0
    for _ in range(3000):
        g = rng.integers(-3, 4, size=4) * 2.0 ** rng.integers(-60, 60, size=4)
        y = rng.standard_normal(4)
        y[3] = -(g[:3] @ y[:3]) / g[3] if g[3] else y[3]          # G y is close to 0
        exact = sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(g, y))
        row = HalfSpace(g[None], [0.0])
        accepted = check_witness(lambda x: y, [0.0], [0.0], [0.0], [[row]]) is not None
        wrong_in_floating_point += row.contains(y) and exact > 0
        assert not (accepted and exact > 0)
        assert accepted or not (row.contains(y) and exact <= 0)
    assert wrong_in_floating_point > 100


def test_every_group_needs_a_half_space_that_holds():
    """The unsafe set is an AND of ORs. The first group holds by its second
    member, and the second group holds only by rounding."""
    rounds = HalfSpace([[2.0**54, 1.0, -2.0**54]], [0.0])
    holds, fails = HalfSpace([[1.0, 0, 0]], [1.0]), HalfSpace([[1.0, 0, 0]], [0.0])
    ones = lambda x: np.ones(3)  # noqa: E731
    assert check_witness(ones, [0.0], [0.0], [0.0], [[fails, holds]]) is not None
    assert check_witness(ones, [0.0], [0.0], [0.0], [[fails, holds], [rounds]]) is None


def test_a_file_without_weights_is_searched_in_its_declared_type(tmp_path):
    """1 + 2^-12 is no float16 number, so no input of the file lies in the
    box. Run in float32 the network returned it as a counterexample."""
    path = save_onnx(tmp_path, [helper.make_node("Relu", ["X"], ["Y"])], [1, 1], [1, 1],
                     in_type=TensorProto.FLOAT16, out_type=TensorProto.FLOAT16)
    x = 1 + 2.0**-12
    unsafe = HalfSpace([[-1.0]], [-1.0], strict=[True])                          # y > 1
    assert n2v.verify(path, n2v.Spec.from_box([x], [x], unsafe), methods="falsify").verdict == "UNKNOWN"
    wide = n2v.verify(path, n2v.Spec.from_box([1.0], [1.5], unsafe), methods="falsify")
    assert wide.verdict == "SAT"
    assert float(np.float16(wide.counterexample.x[0])) == wide.counterexample.x[0]
