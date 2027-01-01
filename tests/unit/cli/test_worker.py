"""The verdicts of `n2v verify`, on networks small enough to decide each query by hand."""

import os
import time

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from n2v.cli import _worker, spec

pytestmark = pytest.mark.usefixtures("restore_settings")

BOX = ("(assert (and (>= X[0,0] 0.0) (<= X[0,0] 1.0)))\n"
       "(assert (and (>= X[0,1] 0.0) (<= X[0,1] 1.0)))\n")


@pytest.fixture
def restore_settings():
    """The run sets the number of LP workers of its process, which is a child process outside the tests."""
    import n2v
    with n2v.config_context():
        yield


@pytest.fixture
def decide(tmp_path):
    """Run the worker on one network N, or on a list of --network options."""
    def run(query, networks, folder=None, **options_of_verify):
        options = [f"N={networks}"] if isinstance(networks, str) else networks
        scratch = tmp_path / "scratch"
        scratch.mkdir(exist_ok=True)
        return _worker.verify(query, options, 1, folder, str(scratch), **options_of_verify)
    return run


def _values(lines, shapes):
    """The printed assignment as arrays, by variable."""
    values, rest = {}, list(lines)
    for name, shape in shapes.items():
        assert rest.pop(0) == f"{name} real [{','.join(map(str, shape))}]"
        size = int(np.prod(shape))
        values[name] = np.array([float(v) for v in rest[:size]]).reshape(shape)
        del rest[:size]
    assert rest == []
    return values


# On relu_net with X in the unit box, Y0 = relu(X0 - X1) and Y1 = X0 + X1.
@pytest.mark.parametrize("asserts, verdict", [
    ("(assert (>= Y[0,1] 1.5))", "sat"),
    ("(assert (>= Y[0,1] 2.5))", "unsat"),
    ("(assert (>= Y[0,1] 1.5))\n(assert (>= Y[0,0] 0.75))", "unsat"),      # each holds alone, never both
    ("(assert (or (>= Y[0,1] 2.5) (<= Y[0,0] -0.5)))", "unsat"),
    ("(assert (or (>= Y[0,1] 2.5) (>= Y[0,0] 0.5)))", "sat"),
    ("(assert (!= Y[0,1] 0.5))", "sat"),
    ("(assert (!= X[0,0] 0.5))\n(assert (>= Y[0,1] 2.5))", "unsat"),
    ("(assert (or (<= X[0,0] 0.25) (>= X[0,0] 0.75)))\n(assert (>= Y[0,1] 1.9))", "sat"),
    ("", "sat"),                                                          # the box alone
    ("(assert (>= X[0,0] 2.0))", "unsat"),                                 # an empty box
    ("(assert (or (>= X[0,0] 2.0) (>= X[0,1] 0.5)))\n(assert (>= Y[0,1] 1.2))", "sat"),   # one empty region
])
def test_verdicts(decide, make_query, relu_net, asserts, verdict):
    """A wrong verdict, or an error or an unknown for a query of the theories that `supports` claims."""
    lines = decide(make_query(BOX + asserts), relu_net)
    assert lines[0] == verdict
    if verdict == "sat":
        values = _values(lines[1:], {"X": (1, 2), "Y": (1, 2)})
        x0, x1 = values["X"][0]
        assert np.allclose(values["Y"][0], [max(x0 - x1, 0), max(x0 + x1, 0)], rtol=0, atol=1e-15)
    else:
        assert lines == [verdict]


@pytest.mark.parametrize("asserts, methods, verdict", [
    ("(assert (>= Y[0,1] 2.5))", ["split"], "unsat"),
    ("(assert (>= Y[0,1] 1.5))", ["split"], "sat"),
    ("(assert (>= Y[0,1] 2.5))", ["falsify", "exact"], "unsat"),
    ("(assert (>= Y[0,1] 2.5))", ["falsify"], "unknown"),
])
def test_the_named_methods_run_in_their_order(decide, make_query, relu_net, capfd, asserts, methods, verdict):
    lines = decide(make_query(BOX + asserts), relu_net, methods=methods)
    notes = capfd.readouterr().err.splitlines()
    assert lines[0] == verdict and [n.split()[1].rstrip(":") for n in notes if " in " in n] == methods


def test_every_method_but_the_last_gets_half_of_the_time_that_is_left(decide, make_query, relu_net, monkeypatch):
    """'split' plans its searches with the time it has. Without a limit it plans with 20 seconds of its own."""
    real, given = _worker.n2v.verify, []

    def watched(*args, timeout=None, **options):
        given.append(timeout)
        return real(*args, timeout=timeout, **options)
    monkeypatch.setattr(_worker.n2v, "verify", watched)
    query = make_query(BOX + "(assert (>= Y[0,1] 2.5))")
    assert decide(query, relu_net, methods=["falsify", "split"], deadline=time.monotonic() + 500) == ["unsat"]
    assert 200 < given[0] <= 250 and 400 < given[1] <= 500
    assert decide(query, relu_net, methods=["split"]) == ["unsat"] and given[2] is None


def test_backward_has_the_time_of_verify_without_a_limit(decide, make_query, relu_net, monkeypatch):
    """`n2v.verify` ends 'backward' after 20 seconds if another method follows. Here every method is a call."""
    real, given = _worker.n2v.verify, []

    def watched(*args, methods, timeout=None, **options):
        given.append((methods, timeout))
        return real(*args, methods="falsify", timeout=timeout, **options)
    monkeypatch.setattr(_worker.n2v, "verify", watched)
    query = make_query(BOX + "(assert (>= Y[0,1] 2.5))")
    assert decide(query, relu_net, methods=["backward", "approx", "backward"]) == ["unknown"]
    assert given == [("backward", 20.0), ("approx", None), ("backward", None)]


def test_the_next_method_runs_after_one_that_used_up_its_share(decide, make_query, relu_net, monkeypatch):
    real, ran = _worker.n2v.verify, []

    def slow_at_first(*args, methods, timeout=None, **options):
        ran.append(methods)
        return real(*args, methods=methods, timeout=1e-9 if len(ran) == 1 else timeout, **options)
    monkeypatch.setattr(_worker.n2v, "verify", slow_at_first)
    query, later = make_query(BOX + "(assert (>= Y[0,1] 2.5))"), time.monotonic() + 500
    assert decide(query, relu_net, methods=["split", "approx"], deadline=later) == ["unsat"]
    assert ran == ["split", "approx"]
    ran.clear()
    assert decide(query, relu_net, methods=["approx"], deadline=later) == ["timed-out"], "the last one has no successor"


def test_a_method_that_ran_out_of_time_is_no_unknown(decide, make_query, relu_net):
    query = make_query(BOX + "(assert (>= Y[0,1] 2.5))")
    assert decide(query, relu_net, deadline=time.monotonic() - 1.0) == ["timed-out"]


def test_exact_splits_the_relus_of_a_network_with_a_layer_that_has_no_exact_rule(decide, make_query, make_onnx):
    """y = sigmoid(relu(t) - relu(t - 0.5)) with t = x0 - x1 in [-1, 1] is at most sigmoid(0.5) = 0.62. The
    approximate method bounds the difference by 0.75, and sigmoid(0.75) = 0.68."""
    path = make_onnx([helper.make_node("Gemm", ["x", "W", "b"], ["h"], transB=1),
                      helper.make_node("Relu", ["h"], ["r"]),
                      helper.make_node("Gemm", ["r", "V"], ["d"], transB=1), helper.make_node("Sigmoid", ["d"], ["y"])],
                     {"W": [[1, -1], [1, -1]], "b": [0, -0.5], "V": [[1, -1]]}, [1, 2], [1, 1], "clip")
    query = make_query(BOX + "(assert (>= Y[0,0] 0.65))", y="[1,1]")
    assert decide(query, path, methods=["approx"]) == ["unknown"]
    assert decide(query, path, methods=["exact"]) == ["unsat"]


def test_an_open_box_is_only_searched_and_never_proved(decide, make_query, relu_net, capfd):
    """Without the search among the methods nothing is left to run."""
    query = make_query("(assert (>= X[0,0] 0.0))\n(assert (>= Y[0,1] 1.5))\n(assert (<= Y[0,0] -1.0))")
    assert decide(query, relu_net, methods=["split", "approx"]) == ["unknown"]
    assert "only a counterexample is searched" in capfd.readouterr().err


def test_a_query_without_asserts_is_satisfiable(decide, make_query, relu_net):
    """An error for the shortest query of the grammar."""
    assert decide(make_query(""), relu_net)[0] == "sat"


@pytest.mark.parametrize("asserts, verdict", [("(assert (>= Y[0,1] 1500.0))", "sat"),
                                              ("(assert (<= Y[0,1] -1.0))", "unknown")])
def test_inputs_without_bounds(decide, make_query, relu_net, asserts, verdict):
    """An unsat that holds only for the part of the inputs that was searched, or an error."""
    assert decide(make_query("(assert (>= X[0,0] 0.0))\n" + asserts), relu_net)[0] == verdict


@pytest.fixture
def difference(make_onnx):
    """y = x0 - x1 in float64, by slices, whose sets carry no rounding radius that would hide a wrong bound."""
    def cut(name, start):
        return helper.make_node("Slice", ["x", f"s{start}", f"s{start + 1}", "axis"], [name])
    ends = {f"s{i}": np.array([i], np.int64) for i in range(3)}
    return make_onnx([cut("a", 0), cut("b", 1), helper.make_node("Sub", ["a", "b"], ["y"])],
                     {**ends, "axis": np.array([1], np.int64)}, [1, 2], [1, 1], elem=TensorProto.DOUBLE)


def test_decimals_are_not_rounded_inward(decide, make_query, difference):
    """0.401 - 0.413 = -0.012, so the query is satisfiable. Over the nearest float64 numbers it is not. An unsat here is
    wrong."""
    query = make_query("(assert (== X[0,0] 0.401))\n(assert (== X[0,1] 0.413))\n(assert (<= Y[0,0] -0.012))", y="[1,1]")
    assert decide(query, difference)[0] != "unsat"


def test_an_input_fixed_at_a_decimal(decide, make_query, relu_net):
    """0.1 is no float32 and no float64 number, so a check on the binary values refuses every counterexample."""
    lines = decide(make_query("(assert (== X[0,0] 0.1))\n(assert (>= X[0,1] 0.2))\n(assert (<= X[0,1] 0.3))\n"
                              "(assert (>= Y[0,1] 0.35))"), relu_net)
    assert lines[:3] == ["sat", "X real [1,2]", "0.1"]


def test_a_counterexample_of_float32_alone_is_dropped(decide, make_query, make_onnx):
    """(x + 1e8) - 1e8 is 0 in float32 and x over the real numbers. A sat is wrong, and an unknown means that the
    proof was not tried after the search."""
    path = make_onnx([helper.make_node("Add", ["x", "c"], ["h"]), helper.make_node("Sub", ["h", "c"], ["y"])],
                     {"c": [[1e8]]}, [1, 1], [1, 1])
    query = make_query("(assert (>= X[0,0] 0.4))\n(assert (<= X[0,0] 0.6))\n(assert (<= Y[0,0] 0.1))", "[1,1]", "[1,1]")
    assert decide(query, path) == ["unsat"]


@pytest.mark.parametrize("shape, declared", [((), []), ((3,), [3]), ((2, 3), ["batch", 3]), ((1, 3), [None, None])])
def test_shapes_without_a_first_axis_of_one(decide, make_query, make_onnx, shape, declared):
    """A scalar, a vector, a batch of two and open axes, for which n2v's search refuses the file as it is."""
    text = "[" + ",".join(map(str, shape)) + "]"
    path = make_onnx([helper.make_node("Neg", ["x"], ["n"]), helper.make_node("Relu", ["n"], ["y"])], {}, declared,
                     declared)
    entries = ["[" + ",".join(map(str, i)) + "]" if i else "" for i in np.ndindex(*shape)]
    box = "\n".join(f"(assert (>= X{e} -1.0))\n(assert (<= X{e} 1.0))" for e in entries)
    lines = decide(make_query(f"{box}\n(assert (>= Y{entries[-1]} 0.5))", text, text), path)
    values = _values(lines[1:], {"X": shape, "Y": shape})
    assert lines[0] == "sat" and np.array_equal(values["Y"], np.maximum(-values["X"], 0))
    assert decide(make_query(f"{box}\n(assert (>= Y{entries[-1]} 1.5))", text, text), path) == ["unsat"]


def test_image_entries_keep_their_place(decide, make_query, make_onnx):
    """An image read as height, width, channel: the one entry that the query asks for is another one then."""
    path = make_onnx([helper.make_node("Conv", ["x", "W"], ["y"])], {"W": np.eye(2)[:, :, None, None]},
                     [1, 2, 2, 3], [1, 2, 2, 3])
    box = "\n".join(f"(assert (== X[{','.join(map(str, i))}] {n}.0))" for n, i in enumerate(np.ndindex(1, 2, 2, 3)))
    shape = "[1,2,2,3]"
    lines = decide(make_query(box + "\n(assert (== Y[0,1,0,2] 8.0))", shape, shape), path)
    assert lines[0] == "sat" and lines[1:14] == ["X real [1,2,2,3]", *(f"{n}.0" for n in range(12))]
    assert decide(make_query(box + "\n(assert (<= Y[0,1,0,2] 7.5))", shape, shape), path) == ["unsat"]


@pytest.fixture
def two_networks(tmp_path, relu_net, make_onnx):
    """f = relu_net and g = f + 1 at the same input. The query and the options, in the order g, f."""
    g = make_onnx([helper.make_node("Gemm", ["x", "W"], ["h"], transB=1), helper.make_node("Relu", ["h"], ["r"]),
                   helper.make_node("Add", ["r", "one"], ["y"])], {"W": [[1, -1], [1, 1]], "one": [[1, 1]]},
                  [1, 2], [1, 2], "g")

    def write(asserts):
        path = tmp_path / "two.vnnlib"
        path.write_text("(vnnlib-version <2.1>)\n"
                        "(declare-network f (declare-input A real [1,2]) (declare-output B real [1,2]))\n"
                        "(declare-network g (isomorphic-to f) (declare-input C real [1,2])\n"
                        "  (declare-output D real [1,2]))\n"
                        + BOX.replace("X", "A") + BOX.replace("X", "C")
                        + "(assert (and (== A[0,0] C[0,0]) (== A[0,1] C[0,1])))\n" + asserts)
        return str(path), [f"g={g}", f"f={relu_net}"]
    return write


def test_the_assignment_of_two_networks(decide, two_networks):
    """Files bound by the order of the options, or a joint input that is split or printed in another order."""
    lines = decide(*two_networks("(assert (>= (- D[0,1] B[0,1]) 0.5))"))
    values = _values(lines[1:], dict.fromkeys("ABCD", (1, 2)))
    assert lines[0] == "sat" and np.array_equal(values["A"], values["C"])
    assert np.allclose(values["D"] - values["B"], 1, rtol=0, atol=1e-15)
    assert decide(*two_networks("(assert (>= B[0,1] 2.5))")) == ["unsat"]


def test_serialised_assignment(decide, make_query, relu_net, tmp_path):
    """Section 6.3.1: one TensorProto per variable with the declared shape, and the verdict alone on stdout. A run
    without an assignment makes no folder."""
    folder = tmp_path / "new" / "folder"
    assert decide(make_query(BOX + "(assert (>= Y[0,1] 2.5))"), relu_net, str(folder)) == ["unsat"]
    assert not folder.parent.exists()
    assert decide(make_query(BOX + "(assert (>= Y[0,1] 1.5))"), relu_net, str(folder)) == ["sat"]
    assert sorted(os.listdir(folder)) == ["X.pb", "Y.pb"]
    tensors = {}
    for name in "XY":
        tensors[name] = TensorProto.FromString((folder / f"{name}.pb").read_bytes())
        assert (tensors[name].name, tensors[name].data_type) == (name, TensorProto.DOUBLE)
        assert list(tensors[name].dims) == [1, 2]
    assert numpy_helper.to_array(tensors["Y"])[0, 1] >= 1.5


@pytest.mark.parametrize("declarations, reason", [
    ('(declare-input X real [1,2]) (declare-hidden H real [1,2] "h") (declare-output Y real [1,2])', "theory H"),
    ("(declare-input X real [1,2]) (declare-input Z real [1,2]) (declare-output Y real [1,2])", "theory MIO"),
    ("(declare-input X real [1,3]) (declare-output Y real [1,2])", "declared with the shape")])
def test_queries_outside_the_claimed_theories_are_errors(decide, tmp_path, relu_net, declarations, reason):
    """A verdict for a query that n2v did not decide as it stands."""
    path = tmp_path / "query.vnnlib"
    path.write_text(f"(vnnlib-version <2.1>)\n(declare-network N {declarations})\n(assert (<= Y[0,0] 1.0))\n")
    with pytest.raises(spec.CLIError, match=reason):
        decide(str(path), relu_net)


def test_a_network_that_n2v_cannot_load(decide, make_query, make_onnx):
    """The converter's own exception types, which would end in a traceback instead of an error of the command."""
    path = make_onnx([helper.make_node("Hardmax", ["x"], ["y"])], {}, [1, 2], [1, 2])
    with pytest.raises(spec.CLIError, match="cannot load"):
        decide(make_query(BOX), path)


def test_a_method_that_fails_leaves_the_others(decide, make_query, relu_net, monkeypatch, capfd):
    """An error of the search that ends the run although a proof decides the query, or that is told as `unknown`."""
    real = _worker.n2v.verify

    def broken_search(model, prop, *, methods, **options):
        if methods == "falsify":
            raise RuntimeError("planted")
        return real(model, prop, methods=methods, **options)
    monkeypatch.setattr(_worker.n2v, "verify", broken_search)
    assert decide(make_query(BOX + "(assert (>= Y[0,1] 2.5))"), relu_net) == ["unsat"]
    assert "planted" in capfd.readouterr().err
    # The exact method returns the counterexample that the search missed.
    assert decide(make_query(BOX + "(assert (>= Y[0,1] 1.5))"), relu_net)[0] == "sat"
    # Without an upper bound on every input only the search runs, and no other method can answer.
    open_box = "(assert (>= X[0,0] 0.0))\n(assert (and (>= X[0,1] 0.0) (<= X[0,1] 1.0)))\n"
    with pytest.raises(RuntimeError, match="planted"):
        decide(make_query(open_box + "(assert (>= Y[0,1] 1.5))"), relu_net)


def test_a_set_that_does_not_fit_in_memory(monkeypatch):
    """A star over every pixel of a large image: 169 GiB, which the kernel answers by killing processes."""
    pixels = 3 * 224 * 224
    prop = {"pairs": [{"lb": np.zeros(pixels), "ub": np.ones(pixels)}]}
    monkeypatch.setattr(_worker.os, "sysconf", lambda name: {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 2 ** 24}[name])
    assert "GiB" in _worker._no_proof(prop)
    prop["pairs"][0]["ub"][10:] = 0
    assert _worker._no_proof(prop) is None
