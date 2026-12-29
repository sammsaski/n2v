"""`n2v reach`: bounds of the outputs over the input regions of a property."""

import csv
import itertools
from decimal import Decimal

import numpy as np
import pytest
import torch
from onnx import helper

import n2v
from n2v import InputRegion, _budget
from n2v._api.verify import reach_region
from n2v.cli import vnnlib_cli
from n2v.cli.reach import outward

@pytest.fixture
def make_property(tmp_path):
    def write(boxes, asserts="(assert (<= Y_0 -100.0))", inputs=2, outputs=2):
        """A VNN-LIB 1.0 file, whose input region is the union of the boxes [(lb, ub), ...]."""
        names = [f"X_{i}" for i in range(inputs)] + [f"Y_{i}" for i in range(outputs)]
        text = "".join(f"(declare-const {name} Real)\n" for name in names)
        parts = ["(and " + " ".join(f"(>= X_{i} {lb}) (<= X_{i} {ub})" for i, (lb, ub) in enumerate(box)) + ")"
                 for box in boxes]
        text += f"(assert (or {' '.join(parts)}))\n{asserts}\n"
        path = tmp_path / "property.vnnlib"
        path.write_text(text)
        return str(path)
    return write


def _rows(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def _reach(capsys, *arguments):
    code = vnnlib_cli.main(["reach", *arguments])
    return code, capsys.readouterr()


def test_the_bounds_hold_every_output_and_the_exact_ones_are_reached(relu_net, make_property, tmp_path, capsys):
    """y = (relu(x0 - x1), relu(x0 + x1)) on [-1, 2] x [-1, 1]: y0 in [0, 3], y1 in [0, 3]."""
    path = make_property([[(-1.0, 2.0), (-1.0, 1.0)]])
    out = tmp_path / "bounds.csv"
    code, printed = _reach(capsys, path, "--network", relu_net, "--method", "exact", "--out", str(out))
    assert code == 0 and "region 1 of 1: exact, " in printed.out
    rows = _rows(out)
    assert [(row["region"], row["output"]) for row in rows] == [("0", "0"), ("0", "1")]
    for row in rows:
        assert -1e-6 < float(row["lower"]) <= 0.0 and 3.0 <= float(row["upper"]) < 3.0 + 1e-6
    code, printed = _reach(capsys, path, "--network", f"N={relu_net}", "--out", str(tmp_path / "approx.csv"))
    assert code == 0 and "approx" in printed.out
    for row, exact in zip(_rows(tmp_path / "approx.csv"), rows):
        assert float(row["lower"]) <= float(exact["lower"]) + 1e-6
        assert float(row["upper"]) >= float(exact["upper"]) - 1e-6


def test_every_region_has_its_own_bounds(relu_net, make_property, capsys):
    code, printed = _reach(capsys, make_property([[(1, 2), (0, 0.5)], [(5, 6), (0, 0.5)]]), "--network", relu_net)
    lines = printed.out.splitlines()
    assert code == 0 and [line for line in lines if line.startswith("region")][1].startswith("region 2 of 2")
    # y0 = x0 - x1 is at least 0.5 in the first region and at least 4.5 in the second.
    first, second = (float(line.split()[1]) for line in lines if line.split()[0] == "Y_0")
    assert first == pytest.approx(0.5, abs=1e-4) and second == pytest.approx(4.5, abs=1e-4)


def test_printed_decimals_are_rounded_outward():
    values = [0.1, -0.1, 1 / 3, -2 / 3, 1e-9, -1e-9, 123456.789, 3.0, 0.0, -0.0, 5e-324, 1.7e308]
    for value, up in itertools.product(values, (False, True)):
        shown = Decimal(outward(value, up))
        assert shown >= Decimal(value) if up else shown <= Decimal(value)
        assert abs(shown - Decimal(value)) <= abs(Decimal(value)) * Decimal("1e-5")
    assert outward(3.0, True) == "3" and outward(0.0, False) == "0"
    assert outward(np.inf, True) == "inf" and outward(-np.inf, False) == "-inf"


def test_a_convolution_gets_an_image_in_the_order_of_the_file(make_onnx, make_property, capsys):
    """y = sum over the 2 x 2 x 2 input of weight * x, with another weight and another range for every entry, so a
    wrong order of channels or pixels shows."""
    weights = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0])
    net = make_onnx([helper.make_node("Conv", ["x", "W"], ["h"], kernel_shape=[2, 2]),
                     helper.make_node("Flatten", ["h"], ["y"])],
                    {"W": weights.reshape(1, 2, 2, 2).astype(np.float32)}, [1, 2, 2, 2], [1, 1], "conv_net")
    box = [(i, i + 0.5) for i in range(8)]
    code, printed = _reach(capsys, make_property([box], "(assert (<= Y_0 -1.0))", 8, 1), "--network", net)
    line = printed.out.splitlines()[2].split()
    low, high = weights @ np.arange(8), weights @ (np.arange(8) + 0.5)
    assert code == 0 and line[0] == "Y_0" and np.allclose([float(v) for v in line[1:]], [low, high], rtol=1e-4)


def test_the_input_set_holds_what_a_proof_has_to_hold():
    """Not only the box of the region: also the inputs whose float32 value lies in it, and the decimals of the file
    where the nearest float64 lies inside. The margins of the solver would hide both in the bounds of the outputs."""
    prop = n2v.HalfSpace(np.array([[1.0]]), np.array([-1.0]))
    inner = InputRegion(np.array([0.0]), np.array([1.0]), prop)
    region = InputRegion(np.array([0.25]), np.array([0.5]), prop, outward=inner)
    net = n2v.NeuralNetwork(torch.nn.Sequential(torch.nn.Linear(1, 1)).eval(), input_size=(1,))
    config = n2v.ReachConfig(method="approx")

    def ends(region):
        star, _ = reach_region(net, region, config)
        corners = [star.center.reshape(-1) + star.generators @ v.reshape(-1)
                   for v in (star.predicate_lb, star.predicate_ub)]
        return min(c[0] for c in corners), max(c[0] for c in corners)
    assert ends(region)[0] <= 0.0 and ends(region)[1] >= 1.0
    tenths = InputRegion(-np.array([0.3]), np.array([0.3]), prop)
    assert ends(tenths)[0] <= -float(np.float32(0.3)) < -0.3 and ends(tenths)[1] >= float(np.float32(0.3)) > 0.3


def test_the_time_limit(relu_net, make_property, monkeypatch, capsys):
    def reach(*args, **kwargs):
        assert 0 < _budget.check_time() <= 5
        raise _budget.TimeIsUp()
    monkeypatch.setattr("n2v.cli.reach.reach_region", reach)
    code, printed = _reach(capsys, make_property([[(0, 1), (0, 1)]]), "--network", relu_net, "--timeout", "5")
    assert code == 1 and printed.out == "" and "5 s" in printed.err


@pytest.mark.parametrize("arguments, words", [
    ([], "network"), (["--network", "none.onnx"], "none.onnx"), (["--network", "a.onnx", "--network", "b.onnx"], "one"),
    (["--network", "NET", "--method", "conformal"], "conformal"), (["--network", "NET", "--timeout", "0"], "0")])
def test_wrong_usage(arguments, words, relu_net, make_property, capsys):
    arguments = [relu_net if a == "NET" else a for a in arguments]
    with pytest.raises(SystemExit) as stop:
        vnnlib_cli.main(["reach", make_property([[(0, 1), (0, 1)]]), *arguments])
    assert stop.value.code == 2 and words in capsys.readouterr().err


def test_a_layer_without_a_rule_is_an_error_message(make_onnx, make_property, capsys, monkeypatch):
    def reach(*args, **kwargs):
        raise n2v.UnsupportedError("no rule for the layer Foo")
    monkeypatch.setattr("n2v.cli.reach.reach_region", reach)
    net = make_onnx([helper.make_node("Relu", ["x"], ["y"])], {}, [1, 2], [1, 2])
    code, printed = _reach(capsys, make_property([[(0, 1), (0, 1)]]), "--network", net)
    assert code == 1 and "no rule for the layer Foo" in printed.err and printed.out == ""
