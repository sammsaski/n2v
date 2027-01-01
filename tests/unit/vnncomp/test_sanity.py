"""The script that runs one checked example per network type of a category.

The benchmarks of these tests are written on the spot, with small networks of
layer types that the competition uses.
"""

import csv
import gzip
import os
import subprocess
import sys

import numpy as np
import pytest
from onnx import helper

VNNCOMP = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'vnncomp')
sys.path.insert(0, VNNCOMP)
import sanity  # noqa: E402
from tests.cell_support import save_onnx  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="caps the memory of a process as Linux does")


def _folder(tmp_path, category):
    root = tmp_path / "benchmarks" / category / "2.0"
    for name in ("onnx", "vnnlib"):
        (root / name).mkdir(parents=True)
    return root


def _box(inputs, unsafe):
    lines = [f"(declare-const X_{i} Real)" for i in range(inputs)] + ["(declare-const Y_0 Real)"]
    for i in range(inputs):
        lines += [f"(assert (>= X_{i} -1.0))", f"(assert (<= X_{i} 1.0))"]
    return "\n".join([*lines, unsafe]) + "\n"


def _dense(root, name="abs.onnx"):
    """y = |x| for one input."""
    return save_onnx(root / "onnx", [
        helper.make_node("MatMul", ["X", "W"], ["a"]), helper.make_node("Relu", ["a"], ["b"]),
        helper.make_node("MatMul", ["b", "V"], ["Y"])], (1, 1), (1, 1), name=name.removesuffix(".onnx"),
        inits={"W": np.array([[1, -1]], np.float32), "V": np.ones((2, 1), np.float32)})


def _image(root):
    """Convolution, ReLU, max pooling and a sum over a 4x4 image."""
    kernel = np.linspace(-1, 1, 18, dtype=np.float32).reshape(2, 1, 3, 3)
    return save_onnx(root / "onnx", [
        helper.make_node("Conv", ["X", "K"], ["a"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["a"], ["b"]),
        helper.make_node("MaxPool", ["b"], ["c"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["c"], ["d"]), helper.make_node("MatMul", ["d", "V"], ["Y"])],
        (1, 1, 4, 4), (1, 1), name="image", inits={"K": kernel, "V": np.ones((8, 1), np.float32)})


@pytest.fixture
def benchmarks(tmp_path):
    root = _folder(tmp_path, "mixed")
    dense, image = os.path.basename(_dense(root)), os.path.basename(_image(root))
    (root / "vnnlib" / "sat.vnnlib").write_text(_box(1, "(assert (>= Y_0 0.5))"))
    (root / "vnnlib" / "safe.vnnlib").write_text(_box(1, "(assert (>= Y_0 1.5))"))
    (root / "vnnlib" / "image.vnnlib").write_text(_box(16, "(assert (>= Y_0 1000.0))"))
    (root / "instances.csv").write_text(
        f"onnx/{dense},vnnlib/sat.vnnlib,100\nonnx/{dense},vnnlib/safe.vnnlib,100\n"
        f"onnx/{image},vnnlib/image.vnnlib,100\n")
    return tmp_path / "benchmarks", dense, image


def test_one_example_per_set_of_operators(benchmarks):
    folder, dense, image = benchmarks
    rows = sanity.instances(folder / "mixed")
    chosen = sanity.choose(rows, {("mixed", dense, "safe.vnnlib"): "unsat"}, "mixed")
    assert sorted((sanity.short_name(row[1], "onnx"), sanity.short_name(row[2], "vnnlib")) for _, row in chosen) \
        == sorted([(dense, "safe.vnnlib"), (image, "image.vnnlib")])


def test_the_table_of_two_network_types(benchmarks, tmp_path):
    """Both networks load, agree with ONNX Runtime and get a reach set that
    holds; the known answer of one is false and is reported as wrong."""
    folder, dense, image = benchmarks
    with open(tmp_path / "answers.csv", "w", newline="") as f:
        csv.writer(f).writerows([("category", "onnx", "vnnlib", "answer"), ("mixed", dense, "safe.vnnlib", "sat"),
                                 ("mixed", image, "image.vnnlib", "unsat")])
    done = subprocess.run([sys.executable, os.path.join(VNNCOMP, "sanity.py"), str(folder), str(tmp_path / "out"),
                           "--answers", str(tmp_path / "answers.csv")], capture_output=True, text=True)
    with open(tmp_path / "out.csv", newline="") as f:
        rows = {row["property"]: row for row in csv.DictReader(f)}
    assert {(r["load"], r["same"], r["contained"], r["answer"]) for r in rows.values()} \
        == {("yes", "yes", "yes", "unsat")}, done.stderr
    assert sanity.wrong(rows["safe.vnnlib"]) and not sanity.wrong(rows["image.vnnlib"])
    assert done.returncode == 1
    assert "1 categories, 2 network types, 1 categories with an answer, 1 wrong rows." \
        in (tmp_path / "out.md").read_text()


def test_two_networks_and_packed_files(tmp_path):
    """The networks and the property of a pair are found in their folder,
    packed, and both networks are checked."""
    root = _folder(tmp_path, "pair")
    name = os.path.basename(_dense(root))
    (root / "vnnlib" / "p.vnnlib").write_text(
        "(vnnlib-version <2.0>)\n"
        "(declare-network f (declare-input X_f real [1,1]) (declare-output Y_f real [1,1]))\n"
        "(declare-network g (equal-to f) (declare-input X_g real [1,1]) (declare-output Y_g real [1,1]))\n"
        "(assert (and (<= X_f[0,0] 1.0) (>= X_f[0,0] -1.0)))\n(assert (== X_f[0,0] X_g[0,0]))\n"
        "(assert (> Y_f[0,0] (+ Y_g[0,0] 0.5)))\n")
    for path in (root / "onnx" / name, root / "vnnlib" / "p.vnnlib"):
        with gzip.open(str(path) + ".gz", "wb") as f:
            f.write(path.read_bytes())
        path.unlink()
    (root / "instances.csv").write_text(
        f"\"[('f', 'onnx/{name}'), ('g', 'onnx/{name}')]\",./vnnlib/p.vnnlib,100\n")
    (_, row), = sanity.choose(sanity.instances(root.parent), {}, "pair")
    told = {}
    paths = [sanity._unpacked(sanity.network_file(row[0], path), tmp_path) for _, path in sanity.networks_of(row[1])]
    prop = sanity._unpacked(sanity._present(os.path.join(row[0], row[2])), str(tmp_path))
    sanity.check("pair", paths, prop, lambda **columns: told.update(columns))
    assert (told["load"], told["same"], told["contained"]) == ("yes", "yes", "yes")


def test_a_reach_set_that_misses_an_output_is_reported(tmp_path, monkeypatch):
    from n2v.sets import Star
    from n2v.utils.model_loader import load_onnx
    monkeypatch.setattr("n2v.nn.NeuralNetwork.reach", lambda *a, **k: [Star.from_bounds([[2.0]], [[3.0]])])
    said = sanity.reach_contains(load_onnx(_dense(_folder(tmp_path, "x"))), (1,), np.array([-1.0]), np.array([1.0]),
                                 np.random.default_rng(0))
    assert said.startswith("NO") and sanity.wrong(dict(answer="unknown", known="", same="yes", contained=said))


def test_a_network_that_takes_too_long_does_not_stop_the_others():
    assert sanity._limited([sys.executable, "-c", "import time; time.sleep(60)"], 0.5, 2**30)[0] == "time"
