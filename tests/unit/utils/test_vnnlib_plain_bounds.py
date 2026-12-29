"""The bounds of large inputs are read together. The result is that of the
reader of single asserts."""

import numpy as np
import pytest

from n2v.utils import vnnlib2
from n2v.utils.vnnlib2 import VNNLibParseError, read_property


def _text(change=lambda lines: lines, output="(assert (> Y[0,0] 0.5))"):
    rng = np.random.default_rng(0)
    lines = []
    for name, shape in (("A", (2, 3)), ("B", (3, 2, 2))):
        for index in np.ndindex(*shape):
            low, width = rng.normal(), rng.random()
            at = f"{name}[{','.join(map(str, index))}]"
            lines.append(f"(assert (and (>= {at} {low!r}) (<= {at} {low + width!r})))")
    rng.shuffle(lines)
    return "\n".join(["; a comment", "(vnnlib-version <2.0>)", "(declare-network f", "(declare-input A real [2, 3])",
                      "(declare-input B real [3, 2, 2])", "(declare-output Y real [1, 2])", ")",
                      *change(lines), output])


def _both(text, monkeypatch):
    results = []
    for start in (10**9, 1):
        monkeypatch.setattr(vnnlib2, "_PLAIN_BOUNDS_FROM", start)
        results.append(read_property(text))
    return results


@pytest.mark.parametrize("extra", [
    [], ["(assert (<= A[0,1] 0.25))"], ["(assert (and (>= B[0,0,0] -9) (<= B[0,0,0] 1e-3)))"],
    ["(assert (or (<= A[0,0] -0.5) (>= A[0,0] 0.1)))"]])
def test_both_readers_give_the_same_regions(monkeypatch, extra):
    one, two = _both(_text(lambda lines: lines + extra), monkeypatch)
    assert len(one["pairs"]) == len(two["pairs"])
    outward = [[pair["outward"] for pair in result["pairs"]] for result in (one, two)]
    for a, b in zip(one["pairs"] + outward[0], two["pairs"] + outward[1]):
        np.testing.assert_array_equal(a["lb"], b["lb"])
        np.testing.assert_array_equal(a["ub"], b["ub"])
        np.testing.assert_array_equal(a["prop"][0]["Hg"].G, b["prop"][0]["Hg"].G)
        np.testing.assert_array_equal(a["prop"][0]["Hg"].g, b["prop"][0]["Hg"].g)
    assert one["input_tensors"] == two["input_tensors"] and one["output_tensors"] == two["output_tensors"]
    assert len(two["assertions"]) == 1 + len(extra) - sum("(and (>= B" in line for line in extra)


def test_a_nonlinear_property_keeps_all_asserts(monkeypatch):
    one, two = _both(_text(output="(assert (> (* Y[0,0] Y[0,1]) 0.5))"), monkeypatch)
    assert one["format"] == two["format"] == "nonlinear"
    assert one["assertions"] == two["assertions"]


@pytest.mark.parametrize("line", [
    "(assert (and (>= A[0,3] 0.0) (<= A[0,3] 1.0)))", "(assert (and (>= A[0] 0.0) (<= A[0] 1.0)))",
    "(assert (and (>= C[0,0] 0.0) (<= C[0,0] 1.0)))", "(assert (and (>= A[0,0] 1e999) (<= A[0,0] 1.0)))",
    "(assert (and (>= A[0,0] 1-2) (<= A[0,0] 1.0)))"])
def test_both_readers_refuse_the_same_bounds(monkeypatch, line):
    for start in (10**9, 1):
        monkeypatch.setattr(vnnlib2, "_PLAIN_BOUNDS_FROM", start)
        with pytest.raises(VNNLibParseError):
            read_property(_text(lambda lines: lines + [line]))


@pytest.mark.parametrize("kind,rounded", [("real", True), ("float64", False)])
def test_what_a_proof_reads_holds_the_decimals_of_real_inputs(monkeypatch, kind, rounded):
    """0.1 as a float64 number is above the decimal, 0.3 is below it."""
    line = "(assert (and (>= A[0,0] 0.1) (<= A[0,0] 0.3)))"
    text = _text(lambda lines: [line] + [old for old in lines if "A[0,0]" not in old])
    text = text.replace("input A real", f"input A {kind}")
    for result in _both(text, monkeypatch):
        pair, = result["pairs"]
        assert (pair["lb"][0], pair["ub"][0]) == (0.1, 0.3)
        wide = pair["outward"]
        assert (wide["lb"][0] < 0.1, wide["ub"][0] > 0.3) == (rounded, rounded)
