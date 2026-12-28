"""Tests for the VNN-LIB 2.0 standard CLI (``python -m n2v``, n2v/cli).

Most cases run the real executable in a subprocess so that stdout hygiene
(exactly the verdict / assignment on stdout, everything else on stderr) is
checked end to end.  Models are tiny ONNX graphs built in ``tmp_path``.
"""

import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

import n2v
from n2v.cli import vnnlib_cli
from n2v.cli.capabilities import CAPABILITIES

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PY = sys.executable

# y = relu(W x + b): y0 = relu(x0 - x1), y1 = relu(x0 + x1)
W = np.array([[1.0, -1.0], [1.0, 1.0]])
B = np.zeros(2)


def make_model(path, elem=TensorProto.FLOAT, in_shape=(1, 2), out_shape=(1, 2)):
    np_t = {TensorProto.FLOAT: np.float32, TensorProto.DOUBLE: np.float64}[elem]
    x = helper.make_tensor_value_info("x", elem, list(in_shape))
    y = helper.make_tensor_value_info("y", elem, list(out_shape))
    inits = [numpy_helper.from_array(W.astype(np_t), "W"),
             numpy_helper.from_array(B.astype(np_t), "B")]
    nodes = [helper.make_node("Gemm", ["x", "W", "B"], ["h"], transB=1),
             helper.make_node("Relu", ["h"], ["y"])]
    g = helper.make_graph(nodes, "tiny", [x], [y], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    return str(path)


def query(dtype="real", body=None, xshape="[1,2]", yshape="[1,2]",
          header="(vnnlib-version <2.0>)", extra_decl="", networks=None):
    box = ("(assert (and (>= X[0,0] 0.0) (<= X[0,0] 1.0) "
           "(>= X[0,1] 0.0) (<= X[0,1] 1.0)))")
    decl = networks or (f"(declare-network N\n  (declare-input X {dtype} {xshape})\n"
                        f"{extra_decl}  (declare-output Y {dtype} {yshape}))")
    return f"{header}\n{decl}\n{box}\n{body or '(assert (>= Y[0,1] 1.5))'}\n"


UNSAT_BODY = "(assert (<= Y[0,1] -0.5))"            # relu output is >= 0
SAT_BODY = "(assert (or (>= Y[0,1] 1.5) (<= Y[0,0] -1.0)))"


def cli(*args, env_extra=None, timeout=120):
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    env.update(env_extra or {})
    return subprocess.run([PY, "-m", "n2v", *map(str, args)], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=timeout)


@pytest.fixture
def model(tmp_path):
    return make_model(tmp_path / "net.onnx")


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


# ---------------------------------------------------------------------------
# global options / supports
# ---------------------------------------------------------------------------

def test_name_and_version():
    r = cli("--name")
    assert r.returncode == 0 and r.stdout == vnnlib_cli.FULL_NAME + "\n"
    r = cli("--version")
    assert r.returncode == 0 and r.stdout == n2v.__version__ + "\n"


@pytest.mark.parametrize("flag", sorted(CAPABILITIES))
def test_supports_every_flag(flag, capsys):
    assert vnnlib_cli.main(["supports", f"--{flag}"]) == 0
    assert capsys.readouterr().out.splitlines() == CAPABILITIES[flag]


def test_supports_subprocess_and_bad_flags():
    assert len(CAPABILITIES) == 11
    r = cli("supports", "--vnnlib-versions")
    assert r.returncode == 0 and r.stdout == "2.0\n2.0\n"
    r = cli("supports", "--no-such-capability")
    assert r.returncode == 2 and r.stdout == "" and r.stderr
    r = cli("supports", "--hidden-node-theories", "--serialise-assignments")
    assert r.returncode == 2 and r.stdout == ""


# ---------------------------------------------------------------------------
# verify: verdicts and assignments
# ---------------------------------------------------------------------------

def test_unsat(tmp_path, model):
    q = write(tmp_path, "q.vnnlib", query(body=UNSAT_BODY))
    r = cli("verify", q, "--network", f"N={model}", "--timeout", 100, "--workers", 2)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "unsat\n"


def test_unsat_pdf_header_and_assume_real(tmp_path, model):
    # `(vnnlib-version 2.0)` (the PDF grammar form) is accepted; float32
    # declarations run only with the non-standard --assume-real consent.
    q = write(tmp_path, "q.vnnlib", query(dtype="float32", body=UNSAT_BODY,
                                          header="(vnnlib-version 2.0)"))
    r = cli("verify", q, "--network", f"N={model}", "--assume-real", "--workers", 2)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "unsat\n"
    assert "--assume-real" in r.stderr


def _parse_assignment(lines):
    out, i = {}, 0
    order = []
    while i < len(lines):
        name, dtype, dims = lines[i].split(" ")
        assert dims.startswith("[") and dims.endswith("]") and " " not in dims
        shape = tuple(int(d) for d in dims[1:-1].split(",") if d)
        n = int(np.prod(shape)) if shape else 1
        vals = [float(v) for v in lines[i + 1:i + 1 + n]]
        out[name] = (dtype, shape, np.array(vals).reshape(shape))
        order.append(name)
        i += 1 + n
    return order, out


def _real(x):
    """The tiny model evaluated in float64 (`real` semantics of its weights)."""
    return np.maximum(np.asarray(x, dtype=np.float64) @ W.T + B, 0.0)


def _ort(model_path, x):
    s = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return s.run(None, {"x": np.asarray(x, dtype=np.float32)})[0]


def test_sat_assignment(tmp_path, model):
    q = write(tmp_path, "q.vnnlib", query(body=SAT_BODY))
    r = cli("verify", q, "--network", f"N={model}", "--timeout", 100, "--workers", 2)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "sat"
    order, asg = _parse_assignment(lines[1:])
    assert order == ["X", "Y"]                       # declaration order
    assert asg["X"][:2] == ("real", (1, 2)) and asg["Y"][:2] == ("real", (1, 2))
    x, y = asg["X"][2], asg["Y"][2]
    assert np.all(x >= 0.0) and np.all(x <= 1.0)
    # `real` query: Y is the float64 forward pass AT the reported X (not a
    # float32 replay of a rounded X), and it matches the float32 ONNX closely.
    assert np.array_equal(y, _real(x))
    assert np.allclose(y, _ort(model, x), atol=1e-6)
    assert y[0, 1] >= 1.5 or y[0, 0] <= -1.0


def test_serialise_assignments(tmp_path, model):
    q = write(tmp_path, "q.vnnlib", query(body=SAT_BODY))
    out = tmp_path / "out" / "nested"
    r = cli("verify", q, "--network", f"N={model}", "--serialise-assignments", out,
            "--workers", 2)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "sat\n"
    assert sorted(os.listdir(out)) == ["X.pb", "Y.pb"]
    tensors = {}
    for name in ("X", "Y"):
        t = TensorProto()
        t.ParseFromString((out / f"{name}.pb").read_bytes())
        assert t.name == name
        assert t.data_type == TensorProto.DOUBLE          # `real` -> float64
        assert list(t.dims) == [1, 2]
        tensors[name] = numpy_helper.to_array(t)
    x = tensors["X"]
    assert np.all(x >= 0.0) and np.all(x <= 1.0)
    assert np.array_equal(tensors["Y"], _real(x))


# ---------------------------------------------------------------------------
# verify: error conditions (run concurrently; each must exit 1 with an
# empty stdout and a message on stderr)
# ---------------------------------------------------------------------------

def _error_cases(tmp_path):
    m32 = make_model(tmp_path / "m32.onnx")
    m64 = make_model(tmp_path / "m64.onnx", elem=TensorProto.DOUBLE)
    ok = write(tmp_path, "ok.vnnlib", query())
    two = write(tmp_path, "two.vnnlib", query(networks=(
        "(declare-network N (declare-input X real [1,2]) (declare-output Y real [1,2]))\n"
        "(declare-network G (equal-to N) (declare-input X2 real [1,2]) "
        "(declare-output Y2 real [1,2]))")))
    three = write(tmp_path, "three.vnnlib", query(networks="\n".join(
        f"(declare-network {n} (declare-input X{s} real [1,2]) "
        f"(declare-output Y{s} real [1,2]))" for n, s in
        (("N", ""), ("G", "2"), ("H", "3")))))
    return {
        "missing_network": (["verify", ok], "no --network mapping"),
        "unknown_network": (["verify", ok, "--network", f"N={m32}",
                             "--network", f"Z={m32}"], "does not name a network"),
        "duplicate_network": (["verify", ok, "--network", f"N={m32}",
                               "--network", f"N={m32}"], "more than once"),
        "equal_to_mapped": (["verify", two, "--network", f"N={m32}",
                             "--network", f"G={m32}"], "equal-to"),
        "malformed_network": (["verify", ok, "--network", m32], "NAME=PATH"),
        "missing_onnx_file": (["verify", ok, "--network",
                               f"N={tmp_path / 'nope.onnx'}"], "not found"),
        "dtype_mismatch": (["verify", write(tmp_path, "f64.vnnlib",
                                            query(dtype="float64")),
                            "--network", f"N={m32}", "--assume-real"],
                           "element type float32"),
        "shape_mismatch": (["verify", write(tmp_path, "shape.vnnlib",
                                            query(xshape="[1,3]")),
                            "--network", f"N={m32}"], "shape"),
        "float32_unsound": (["verify", write(tmp_path, "f32.vnnlib",
                                             query(dtype="float32")),
                             "--network", f"N={m32}"], "real"),
        "float64_unsound": (["verify", write(tmp_path, "f64b.vnnlib",
                                             query(dtype="float64")),
                             "--network", f"N={m64}"], "real"),
        "hidden_node": (["verify", write(tmp_path, "hid.vnnlib", query(
            extra_decl='  (declare-hidden H real [1,2] "h")\n')),
            "--network", f"N={m32}"], "theory H"),
        "multi_input": (["verify", write(tmp_path, "mio.vnnlib", query(
            extra_decl="  (declare-input X2 real [1,2])\n")),
            "--network", f"N={m32}"], "MIO"),
        "three_networks": (["verify", three, "--network", f"N={m32}",
                            "--network", f"G={m32}", "--network", f"H={m32}"],
                           "MNET"),
        "unparsable": (["verify", write(tmp_path, "bad.vnnlib",
                                        "(vnnlib-version <2.0>)\n(declare-network N"),
                        "--network", f"N={m32}"], "rejected by the VNN-LIB parser"),
        "type_error": (["verify", write(tmp_path, "badtype.vnnlib",
                                        query(body="(assert (>= Y[0,1] 1))")),
                        "--network", f"N={m32}"], "TypeMismatch"),
        "no_version_header": (["verify", write(tmp_path, "nohdr.vnnlib",
                                               query(header="")),
                               "--network", f"N={m32}"], "vnnlib-version"),
    }


@pytest.fixture(scope="module")
def error_runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("errors")
    cases = _error_cases(tmp)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {k: ex.submit(cli, *args) for k, (args, _) in cases.items()}
        return {k: (f.result(), cases[k][1]) for k, f in futs.items()}


ERROR_CASES = ["missing_network", "unknown_network", "duplicate_network",
               "equal_to_mapped", "malformed_network", "missing_onnx_file",
               "dtype_mismatch", "shape_mismatch", "float32_unsound",
               "float64_unsound", "hidden_node", "multi_input", "three_networks",
               "unparsable", "type_error", "no_version_header"]


@pytest.mark.parametrize("case", ERROR_CASES)
def test_error_conditions(case, error_runs):
    r, needle = error_runs[case]
    assert r.returncode == 1, (case, r.returncode, r.stderr)
    assert r.stdout == "", r.stdout
    assert "error" in r.stderr and needle in r.stderr, r.stderr


# ---------------------------------------------------------------------------
# timeout / signals: process-group cleanup
# ---------------------------------------------------------------------------

def _dead(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] in ("Z", "X")
    except FileNotFoundError:
        return True


def _wait_dead(pids, limit=5.0):
    end = time.monotonic() + limit
    while time.monotonic() < end and not all(_dead(p) for p in pids):
        time.sleep(0.1)
    return all(_dead(p) for p in pids)


def test_timeout_kills_process_group(tmp_path, model):
    q = write(tmp_path, "q.vnnlib", query(body=SAT_BODY))
    pidfile = tmp_path / "pids"
    t0 = time.monotonic()
    r = cli("verify", q, "--network", f"N={model}", "--timeout", 8,
            env_extra={"N2V_CLI_TEST_SLEEP": "600", "N2V_CLI_TEST_PIDFILE": str(pidfile)})
    elapsed = time.monotonic() - t0
    assert r.returncode == 0, r.stderr
    assert r.stdout == "timed-out\n"
    assert elapsed < 8 + 10, elapsed
    pids = [int(p) for p in pidfile.read_text().split()]
    assert len(pids) == 2 and _wait_dead(pids), pids


def test_sigterm_is_forwarded(tmp_path, model):
    q = write(tmp_path, "q.vnnlib", query(body=SAT_BODY))
    pidfile = tmp_path / "pids"
    env = dict(os.environ, PYTHONPATH=REPO, N2V_CLI_TEST_SLEEP="600",
               N2V_CLI_TEST_PIDFILE=str(pidfile))
    p = subprocess.Popen([PY, "-m", "n2v", "verify", q, "--network", f"N={model}"],
                         cwd=REPO, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    end = time.monotonic() + 60
    while not (pidfile.exists() and len(pidfile.read_text().split()) == 2):
        assert time.monotonic() < end and p.poll() is None
        time.sleep(0.1)
    p.send_signal(signal.SIGTERM)
    out, err = p.communicate(timeout=30)
    assert p.returncode == 128 + signal.SIGTERM
    assert out == "" and "interrupted" in err
    assert _wait_dead([int(x) for x in pidfile.read_text().split()])


# ---------------------------------------------------------------------------
# conformance-review fixes
# ---------------------------------------------------------------------------

def test_standard_spelling_aliases(capsys):
    # Section 5.3's usage block spells the option `--assignments`; section 5.1
    # calls the capability command `capabilities`.  Both are accepted.
    a = vnnlib_cli.build_parser().parse_args(["verify", "q", "--assignments", "d"])
    assert a.serialise_assignments == "d"
    assert vnnlib_cli.main(["capabilities", "--onnx-element-types"]) == 0
    assert capsys.readouterr().out == "real\n"


def test_capability_table_is_the_verified_one():
    assert CAPABILITIES["onnx-opset-versions"] == ["7", "17"]
    assert CAPABILITIES["multiple-network-theories"] == ["SNET"]
    ops = CAPABILITIES["onnx-operators"]
    assert len(ops) == 35 and ops == sorted(ops)
    for unsound in ("Sign", "Softmax", "MaxPool", "Pad", "AveragePool", "Cast"):
        assert unsound not in ops


def _sign_model(path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    g = helper.make_graph([helper.make_node("Relu", ["x"], ["r"]),
                           helper.make_node("Sign", ["r"], ["y"])], "sign", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(path))
    return str(path)


def test_unverified_features(tmp_path, model):
    from n2v.cli import spec
    q = spec.load_query(write(tmp_path, "q.vnnlib", query(body=UNSAT_BODY)))
    assert spec.unverified_features(q, {"N": model}) == []
    sign = _sign_model(tmp_path / "sign.onnx")
    (reason,) = spec.unverified_features(q, {"N": sign})
    assert "Sign" in reason and "--onnx-operators" in reason
    img = spec.load_query(write(tmp_path, "img.vnnlib", query(
        body="(assert (<= Y[0,1,0,0] -1.0))", yshape="[1,2,2,2]")))
    (reason,) = spec.unverified_features(img, {"N": model})
    assert "spatial" in reason


def test_forward64_is_double_precision(model):
    from n2v.cli import spec
    x = np.array([[0.1, 0.7]])
    y = spec.forward64(model, "x", "y", x)
    assert y.dtype == np.float64 and np.array_equal(y, _real(x))


def test_unverified_operator_warns_but_keeps_verdict(tmp_path):
    # Sign is not on the verified operator list.  The CLI warns on stderr and
    # passes the engine's verdict through unchanged.  (Known engine bug: n2v
    # maps sign(relu(x)) with lb == 0 to +1 although ONNX sign(0) == 0, so the
    # engine may answer `unsat` here although x = 0 satisfies the query.)
    sign = _sign_model(tmp_path / "sign.onnx")
    q = write(tmp_path, "q.vnnlib", query(body="(assert (<= Y[0,0] 0.5))"))
    r = cli("verify", q, "--network", f"N={sign}", "--timeout", 100, "--workers", 2)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[0] in ("sat", "unsat", "unknown")
    assert "not on the verified list" in r.stderr and "Sign" in r.stderr
    assert "reporting unknown" not in r.stderr


# ---------------------------------------------------------------------------
# adversarial-review regressions
# ---------------------------------------------------------------------------

# Valid per the grammar and the official parser, but n2v's regex lowering
# used to reject them: spaces inside / before index brackets, `real[1,2]`,
# comments between tokens, CRLF line endings, tabs.
WS_QUERY = ("; leading comment\r\n(vnnlib-version <2.0>) ; hdr\r\n"
            "(declare-network N ; c\r\n\t(declare-input X real[1, 2])\r\n"
            "  (declare-output Y real [ 1 , 2 ]))\r\n"
            "(assert (and (>= X[0, 0] 0.0) (<= X [0,0] 1.0) ; c\r\n"
            "   (>= X[ 0 , 1 ] 0.0) (<= X[0,1] 1.0)))\r\n"
            "(assert (<= Y [0, 1] -0.5))\r\n")

REL_DECL = ("(vnnlib-version <2.0>)\n"
            "(declare-network f (declare-input Xf real [1,2]) (declare-output Yf real [1,2]))\n"
            "(declare-network g (isomorphic-to f) (declare-input Xg real [1,2]) "
            "(declare-output Yg real [1,2]))\n"
            "(assert (and (>= Xf[0,0] 0.0) (<= Xf[0,0] 1.0) (>= Xf[0,1] 0.0) (<= Xf[0,1] 1.0)))\n"
            "(assert (and (>= Xg[0,0] 0.0) (<= Xg[0,0] 1.0) (>= Xg[0,1] 0.0) (<= Xg[0,1] 1.0)))\n"
            "(assert (and (== Xf[0,0] Xg[0,0]) (== Xf[0,1] Xg[0,1])))\n")


def _plus1_model(path):
    """y = relu(W x + b) + 1 (same structure as make_model plus an Add)."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])
    inits = [numpy_helper.from_array(W.astype(np.float32), "W"),
             numpy_helper.from_array(B.astype(np.float32), "B"),
             numpy_helper.from_array(np.ones((1, 2), np.float32), "C")]
    nodes = [helper.make_node("Gemm", ["x", "W", "B"], ["h"], transB=1),
             helper.make_node("Relu", ["h"], ["r"]),
             helper.make_node("Add", ["r", "C"], ["y"])]
    m = helper.make_model(helper.make_graph(nodes, "plus1", [x], [y], inits),
                          opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(path))
    return str(path)


@pytest.fixture(scope="module")
def adversarial_runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("adv")
    f = make_model(tmp / "f.onnx")
    g = _plus1_model(tmp / "g.onnx")             # Yg - Yf == 1 everywhere
    ws = tmp / "ws.vnnlib"
    ws.write_bytes(WS_QUERY.encode())
    rel_unsat = write(tmp, "rel_unsat.vnnlib",
                      REL_DECL + "(assert (>= (- Yf[0,0] Yg[0,0]) 0.5))\n")
    rel_sat = write(tmp, "rel_sat.vnnlib",
                    REL_DECL + "(assert (>= (- Yg[0,0] Yf[0,0]) 0.5))\n")
    cases = {
        "whitespace_crlf": ["verify", ws, "--network", f"N={f}"],
        "rel_unsat": ["verify", rel_unsat, "--network", f"f={f}", "--network", f"g={g}"],
        # mapping given in the opposite order to the declarations: a swapped
        # name->file binding would make this (truly sat) query look unsat.
        "rel_sat_swapped_order": ["verify", rel_sat, "--network", f"g={g}",
                                  "--network", f"f={f}"],
    }
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {k: ex.submit(cli, *a, "--workers", 2, "--timeout", 100)
                for k, a in cases.items()}
        return {k: fut.result() for k, fut in futs.items()}


def test_whitespace_comments_crlf_query(adversarial_runs):
    r = adversarial_runs["whitespace_crlf"]
    assert r.returncode == 0, r.stderr
    assert r.stdout == "unsat\n"


def test_relational_binds_files_by_declared_name(adversarial_runs):
    r = adversarial_runs["rel_unsat"]
    assert r.returncode == 0, r.stderr
    assert r.stdout in ("unsat\n", "unknown\n")
    r = adversarial_runs["rel_sat_swapped_order"]
    assert r.returncode == 0, r.stderr
    assert r.stdout == "unknown\n"         # truly sat; relational sat is conceded


def test_canonical_text_lowers_like_compact_form(tmp_path):
    from n2v.cli import spec
    from n2v.utils.vnnlib2 import load_vnnlib_v2
    p = tmp_path / "ws.vnnlib"
    p.write_bytes(WS_QUERY.encode())
    q = spec.load_query(str(p))
    canon = spec.canonical_text(q)
    assert "X[0,1]" in canon and "real [1,2]" in canon and ";" not in canon
    compact = write(tmp_path, "c.vnnlib", query(body=UNSAT_BODY))
    a, b = load_vnnlib_v2(str(p), text=canon), load_vnnlib_v2(compact)
    for k in ("lb", "ub"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k]))
    # literal lexemes survive verbatim (no float round trip)
    lit = write(tmp_path, "lit.vnnlib", query(
        body="(assert (<= Y[0,1] 0.12345678901234567890123))"))
    assert "0.12345678901234567890123" in spec.canonical_text(spec.load_query(lit))


def test_version_mentioned_in_leading_comment(tmp_path):
    from n2v.cli import spec
    p = write(tmp_path, "c.vnnlib", "; was (vnnlib-version <1.0>)\n" + query())
    assert spec.load_query(p).networks[0].name == "N"
    p = write(tmp_path, "d.vnnlib", "; (vnnlib-version 2.0)\n" + query(header=""))
    with pytest.raises(spec.CLIError, match="missing"):
        spec.load_query(p)


@pytest.mark.parametrize("argv", [["--timeout", "nan"], ["--timeout", "inf"],
                                  ["--timeout", "-inf"], ["--workers", "0"],
                                  ["--workers", "-2"]])
def test_rejects_nonsense_numbers(argv):
    with pytest.raises(SystemExit) as e:
        vnnlib_cli.build_parser().parse_args(["verify", "q", *argv])
    assert e.value.code == 2
