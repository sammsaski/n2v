"""Inputs that a network reads only as whole numbers: the graph has to show
it, all cases are calculated, and one unclear case leaves the property open."""

import os
import sys

import numpy as np
import pytest
import torch
from onnx import TensorProto, helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'vnncomp'))
import vnncomp_runner as R  # noqa: E402
from n2v.utils.whole_inputs import reads_only_whole_part, whole_values  # noqa: E402
from tests.cell_support import replay_onnx, save_onnx  # noqa: E402


def _network(tmp_path, extra=(), cast=TensorProto.INT64):
    """y = |k - 3| + 0.1 m + x0 for k and m, the whole parts of x2 and x3.
    `extra` nodes come between the sum "s" and the output."""
    nodes = [
        helper.make_node("Gather", ["X", "two"], ["p"], axis=1), helper.make_node("Cast", ["p"], ["i"], to=cast),
        helper.make_node("Cast", ["i"], ["k"], to=TensorProto.FLOAT),
        helper.make_node("Slice", ["X", "three", "four", "one"], ["q"]),
        helper.make_node("Cast", ["q"], ["j"], to=TensorProto.INT64),
        helper.make_node("Cast", ["j"], ["m"], to=TensorProto.FLOAT),
        helper.make_node("Slice", ["X", "zero", "one", "one"], ["x0"]),
        helper.make_node("Sub", ["k", "shift"], ["a"]), helper.make_node("Abs", ["a"], ["b"]),
        helper.make_node("Mul", ["m", "tenth"], ["c"]), helper.make_node("Add", ["b", "c"], ["d"]),
        helper.make_node("Add", ["d", "x0"], ["s"]), *(extra or [helper.make_node("Identity", ["s"], ["Y"])])]
    whole = {name: np.array([value], np.int64) for name, value in
             (("zero", 0), ("one", 1), ("two", 2), ("three", 3), ("four", 4))}
    return save_onnx(tmp_path, nodes, (1, 4), (1, 1), inits={
        **whole, "shift": np.array([3], np.float32), "tenth": np.array([0.1], np.float32)})


def _decide(tmp_path, unsafe, box=((1, 1), (0, 0), (0.0, 6.5), (0.0, 2.0)), **network):
    lines = [f"(declare-const X_{i} Real)" for i in range(4)] + ["(declare-const Y_0 Real)"]
    for i, (low, high) in enumerate(box):
        lines += [f"(assert (>= X_{i} {float(low)}))", f"(assert (<= X_{i} {float(high)}))"]
    spec = tmp_path / "p.vnnlib"
    spec.write_text("\n".join([*lines, unsafe]) + "\n")
    path = _network(tmp_path, **network)
    return path, R.verify_instance(path, str(spec), "any")


@pytest.fixture
def no_search(monkeypatch):
    monkeypatch.setattr(R, "get_config", lambda *a, **k: {"reach_methods": [], "n_rand": 1})
    monkeypatch.setattr(R, "falsify", lambda *a, **k: (2, None))


def test_the_graph_shows_which_inputs_are_whole(tmp_path):
    path = _network(tmp_path)
    marks = np.eye(4, dtype=bool)
    assert [reads_only_whole_part(path, mark) for mark in marks] == [False, True, True, True]
    assert reads_only_whole_part(path, marks[2] | marks[3])
    assert not reads_only_whole_part(path, marks[0] | marks[2])


def test_a_second_reader_of_the_same_input_is_seen(tmp_path):
    """x2 also enters the output as it is."""
    path = _network(tmp_path, extra=[helper.make_node("Gather", ["X", "two"], ["r"], axis=1),
                                     helper.make_node("Add", ["s", "r"], ["Y"])])
    assert not reads_only_whole_part(path, np.eye(4, dtype=bool)[2])


def test_an_input_that_is_an_output_is_not_whole(tmp_path):
    path = _network(tmp_path, extra=[helper.make_node("Gather", ["X", "two"], ["Y"], axis=1)])
    assert not reads_only_whole_part(path, np.eye(4, dtype=bool)[2])


def test_a_cast_to_another_type_is_not_whole(tmp_path):
    assert not reads_only_whole_part(_network(tmp_path, cast=TensorProto.DOUBLE), np.eye(4, dtype=bool)[2])


@pytest.mark.parametrize("low,high,expected", [
    (0, 3, [0, 1, 2, 3]), (0.5, 0.75, [0.5]), (-1.5, 1.25, [-1, 0, 1]), (2.5, 4.0, [2.5, 3, 4]), (-0.5, 0.5, [0])])
def test_each_whole_part_has_a_number_of_the_box(low, high, expected):
    np.testing.assert_array_equal(whole_values(low, high), np.array(expected, np.float32))


def test_every_whole_number_from_2_to_the_24_on_is_a_case():
    """From 16777216 on, float32 holds every second whole number. A count in float32 stops there."""
    cases = np.trunc(whole_values(16777210.0, 16777232.0))
    number = np.float32(16777210.0)
    while number <= 16777232.0:
        assert np.trunc(number) in cases
        number = np.nextafter(number, np.float32(np.inf))


def test_all_cases_are_calculated(tmp_path, no_search):
    """The least output is 1, at k = 3 and m = 0. 7 times 3 cases."""
    _, out = _decide(tmp_path, "(assert (<= Y_0 0.99))")
    assert out["result"] == R.RESULT_UNSAT
    assert out["stages"][-1] == {**out["stages"][-1], "method": "whole-number inputs",
                                 "note": "all 21 cases of whole-number inputs are safe"}


@pytest.mark.parametrize("unsafe,k,m", [("(assert (<= Y_0 1.05))", 3, 0), ("(assert (>= Y_0 4.15))", 0, 2)])
def test_the_one_unsafe_case_is_found(tmp_path, no_search, unsafe, k, m):
    path, out = _decide(tmp_path, unsafe)
    assert out["result"] == R.RESULT_SAT
    x = np.array([float(line.split()[1].rstrip(")")) for line in out["counterexample"].replace("(X", "\nX").split("\n")
                  if line.startswith("X_")])
    assert (int(x[2]), int(x[3])) == (k, m)
    assert abs(float(replay_onnx(path, x[None], [1, 4])[0].item()) - (abs(k - 3) + 0.1 * m + 1)) < 1e-6


def test_a_case_next_to_the_limit_stays_open(tmp_path, no_search):
    _, out = _decide(tmp_path, "(assert (<= Y_0 0.99999))")
    assert out["result"] == R.RESULT_UNKNOWN
    assert "1 of 21 cases" in out["stages"][-1]["note"]


class _WithNaN(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x) * (np.nan if int(x.reshape(-1)[2]) == 5 else 1)


@pytest.mark.parametrize("which", ["file", "model"])
def test_a_case_without_a_number_stays_open(tmp_path, no_search, monkeypatch, which):
    """The output for k = 5 is NaN, in ONNX Runtime or in the loaded model."""
    if which == "file":
        original = R.make_onnx_forward

        def make(path):
            forward = original(path)
            return lambda x: forward(x) * (np.nan if int(np.ravel(x)[2]) == 5 else 1)
        monkeypatch.setattr(R, "make_onnx_forward", make)
    else:
        load = R.load_onnx

        def loaded(path, **options):
            return _WithNaN(load(path, **options))
        monkeypatch.setattr(R, "load_onnx", loaded)
    _, out = _decide(tmp_path, "(assert (<= Y_0 0.5))")
    assert out["result"] == R.RESULT_UNKNOWN
    assert "3 of 21 cases" in out["stages"][-1]["note"]


def test_the_file_and_the_model_both_have_to_be_clear(tmp_path, no_search, monkeypatch):
    """ONNX Runtime gives 0.50001 for k = 5, just outside the unsafe set. The model gives 3."""
    original = R.make_onnx_forward

    def make(path):
        forward = original(path)
        return lambda x: np.full_like(forward(x), 0.50001) if int(np.ravel(x)[2]) == 5 else forward(x)
    monkeypatch.setattr(R, "make_onnx_forward", make)
    _, out = _decide(tmp_path, "(assert (<= Y_0 0.5))")
    assert out["result"] == R.RESULT_UNKNOWN
    assert "3 of 21 cases" in out["stages"][-1]["note"]


def test_an_input_that_is_read_as_it_is_ends_the_stage(tmp_path, no_search):
    """x0 in [0, 1] is no whole number: its least value makes 0.5 reachable."""
    _, out = _decide(tmp_path, "(assert (<= Y_0 0.5))", box=((0.25, 1), (0, 0), (0, 6), (0, 2)))
    assert out["result"] != R.RESULT_UNSAT
    assert "whole-number inputs" not in [stage["method"] for stage in out["stages"]]
