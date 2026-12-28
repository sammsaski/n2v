"""VNN-LIB 2.0 query front-end for the CLI, built on the OFFICIAL ``vnnlib``
parser (PyPI ``vnnlib``, by the standard's authors).

Everything the CLI needs to know about a query -- networks, declarations in
declaration order, element types, shapes, ``equal-to`` / ``isomorphic-to`` --
comes from the official typed AST.  This module also implements the
standard's verify-command error conditions (section 5.3.2) that can be
checked before any verification work starts, plus an exact (rational)
evaluator used to re-check a satisfying assignment against the query.

n2v's own regex lowering (``n2v.utils.vnnlib2``) is still what the
verification pipeline consumes; the official parser is the gatekeeper.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class CLIError(Exception):
    """A user-facing error: printed on stderr, nothing on stdout, exit 1."""


# Official-parser DType enum member name -> VNN-LIB element-type token
# (ONNX "Set 1" names, standard section 4.1.6).
DTYPE_TOKENS = {
    "Real": "real", "F16": "float16", "F32": "float32", "F64": "float64",
    "BF16": "bfloat16", "F8E4M3FN": "float8e4m3fn", "F8E5M2": "float8e5m2",
    "F8E4M3FNUZ": "float8e4m3fnuz", "F8E5M2FNUZ": "float8e5m2fnuz",
    "F4E2M1": "float4e2m1", "I8": "int8", "I16": "int16", "I32": "int32",
    "I64": "int64", "U8": "uint8", "U16": "uint16", "U32": "uint32",
    "U64": "uint64", "C64": "complex64", "C128": "complex128",
    "Bool": "bool", "String": "string",
}

# Element types n2v can carry through assignment output (value printing and
# TensorProto serialisation).  `real` is materialised as float64.
NUMPY_DTYPES = {
    "real": np.float64, "float64": np.float64, "float32": np.float32,
    "float16": np.float16, "int8": np.int8, "int16": np.int16,
    "int32": np.int32, "int64": np.int64, "uint8": np.uint8,
    "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64,
}
# Types accepted under the non-standard --assume-real consent flag.
ASSUME_REAL_TYPES = ("float16", "float32", "float64")

# The header must be the first form of the file: anchor the match after any
# leading whitespace / `;` comments so a version mentioned in a comment is
# never mistaken for the header.
_VERSION_RE = re.compile(
    r"\A(?:\s+|;[^\n]*(?:\n|\Z))*"
    r"(\(\s*vnnlib-version\s+(<?)\s*([0-9]+\.[0-9]+)\s*(>?)\s*\))")


@dataclass
class Decl:
    network: str
    kind: str                 # 'input' | 'hidden' | 'output'
    name: str
    dtype: str                # declared element-type token, e.g. 'real'
    shape: Tuple[int, ...]
    onnx_name: Optional[str]

    @property
    def header(self) -> str:
        """Command-line assignment header (standard section 5.3.1)."""
        return f"{self.name} {self.dtype} [{','.join(str(d) for d in self.shape)}]"


@dataclass
class NetInfo:
    name: str
    equal_to: Optional[str]
    isomorphic_to: Optional[str]
    inputs: List[Decl] = field(default_factory=list)
    hidden: List[Decl] = field(default_factory=list)
    outputs: List[Decl] = field(default_factory=list)

    @property
    def decls(self) -> List[Decl]:
        # The grammar fixes the order inside a network: inputs, hidden, outputs.
        return self.inputs + self.hidden + self.outputs


@dataclass
class Query:
    path: str
    text: str                 # possibly header-normalised text
    header_rewritten: bool
    ast: object               # vnnlib.Query
    networks: List[NetInfo]

    @property
    def decls(self) -> List[Decl]:
        return [d for n in self.networks for d in n.decls]


# ---------------------------------------------------------------------------
# Parsing / type checking
# ---------------------------------------------------------------------------

def _token(dtype) -> str:
    name = getattr(dtype, "name", None) or str(dtype).split(".")[-1]
    return DTYPE_TOKENS.get(name, name.lower())


def _strip_quotes(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] == '"':
        s = s[1:-1]
    return s or None


def load_query(path: str) -> Query:
    """Parse and type-check ``path`` with the official parser."""
    import vnnlib

    try:
        with open(path, "r") as f:
            text = f.read()
    except OSError as e:
        raise CLIError(f"cannot read query file {path!r}: {e}") from e

    m = _VERSION_RE.match(text)
    if m is None:
        raise CLIError(f"{path}: missing (vnnlib-version ...) header; only "
                       "VNN-LIB 2.0 queries are supported")
    if m.group(3) != "2.0":
        raise CLIError(f"{path}: VNN-LIB version {m.group(3)} is not supported "
                       "(supported: 2.0)")
    rewritten = False
    # The standard's grammar (p.16) writes `(vnnlib-version 2.0)`, while the
    # official parser (and the VNN-COMP 2026 corpus) use `<2.0>`.  Accept both.
    if not m.group(2):
        text = text[:m.start(1)] + "(vnnlib-version <2.0>)" + text[m.end(1):]
        rewritten = True

    try:
        ast = vnnlib.parse_query_string(text)
    except vnnlib.VNNLibException as e:
        raise CLIError(f"{path}: query rejected by the VNN-LIB parser "
                       f"(vnnlib {vnnlib.__version__}):\n{e}") from e

    nets = []
    for n in ast.networks:
        info = NetInfo(n.name, n.equal_to or None, n.isometric_to or None)
        for kind, src, dst in (("input", n.inputs, info.inputs),
                               ("hidden", n.hidden, info.hidden),
                               ("output", n.outputs, info.outputs)):
            for d in src:
                dst.append(Decl(n.name, kind, d.name, _token(d.dtype),
                                tuple(int(x) for x in d.shape),
                                _strip_quotes(d.onnx_name)))
        nets.append(info)
    return Query(os.path.abspath(path), text, rewritten, ast, nets)


# ---------------------------------------------------------------------------
# Canonical query text handed to n2v's own (regex-based) lowering
# ---------------------------------------------------------------------------

_BRACKET_RE = re.compile(r"\s*\[\s*([0-9,\s]*?)\s*\]")


def _squeeze_brackets(text: str, glue: bool) -> str:
    """``X [0, 1]`` -> ``X[0,1]`` (glue) or ``real [1, 2]`` -> ``real [1,2]``."""
    return _BRACKET_RE.sub(
        lambda m: ("[" if glue else " [") + re.sub(r"\s+", "", m.group(1)) + "]",
        text)


def canonical_text(query: Query) -> str:
    """The query re-printed from the OFFICIAL parser's AST, in the layout
    n2v's regex lowering (``n2v.utils.vnnlib2``) understands.

    The official parser accepts free whitespace that the lowering does not
    (``X[0, 1]``, ``X [0,1]``, ``real[1,2]``, comments between tokens, CRLF);
    without this, such valid queries fail inside the verifier.  The official
    printer keeps every literal's lexeme verbatim, so nothing is rounded."""
    lines = ["(vnnlib-version <2.0>)"]
    lines += [_squeeze_brackets(str(n).strip(), glue=False)
              for n in query.ast.networks]
    lines += [_squeeze_brackets(str(a).strip(), glue=True)
              for a in query.ast.assertions]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Section 5.3.2 (1): --network mappings
# ---------------------------------------------------------------------------

def resolve_networks(query: Query, mappings: Sequence[str]) -> Dict[str, str]:
    """Validate ``--network NAME=PATH`` options; return name -> ONNX path for
    EVERY declared network (``equal-to`` networks resolve to their target)."""
    declared = {n.name: n for n in query.networks}
    given: Dict[str, str] = {}
    problems = []
    for m in mappings:
        name, sep, p = m.partition("=")
        if not sep or not name or not p:
            problems.append(f"malformed --network {m!r} (expected NAME=PATH)")
            continue
        if name in given:
            problems.append(f"network {name!r} mapped more than once")
            continue
        if name not in declared:
            problems.append(f"--network {name}=... does not name a network "
                            f"declared in the query (declared: "
                            f"{', '.join(declared)})")
            continue
        if declared[name].equal_to:
            problems.append(f"network {name!r} is declared (equal-to "
                            f"{declared[name].equal_to}) and must not be given "
                            "its own --network mapping")
            continue
        given[name] = p
    for n in query.networks:
        if not n.equal_to and n.name not in given:
            problems.append(f"no --network mapping for network {n.name!r}")
    for name, p in given.items():
        if not os.path.isfile(p):
            problems.append(f"ONNX file for network {name!r} not found: {p}")
    if problems:
        raise CLIError("insufficient or unnecessary ONNX models for the "
                       "query's network declarations (VNN-LIB 2.0 section "
                       "5.3.2):\n  " + "\n  ".join(problems))

    out = {k: os.path.abspath(v) for k, v in given.items()}
    for n in query.networks:
        target, seen = n, set()
        while target.equal_to:
            if target.name in seen:
                raise CLIError(f"cyclic equal-to chain at network {n.name!r}")
            seen.add(target.name)
            target = declared[target.equal_to]
        out[n.name] = out[target.name]
    return out


# ---------------------------------------------------------------------------
# Section 5.3.2 (2): ONNX element types / shapes vs declarations
# ---------------------------------------------------------------------------

def _onnx_token(elem_type: int) -> str:
    import onnx
    name = onnx.TensorProto.DataType.Name(elem_type).lower()
    return {"float": "float32", "double": "float64"}.get(name, name)


def _onnx_dims(vi) -> Optional[List[Optional[int]]]:
    tt = vi.type.tensor_type
    if not tt.HasField("shape"):
        return None                              # unknown rank: wildcard
    return [d.dim_value if d.HasField("dim_value") and d.dim_value > 0
            else None for d in tt.shape.dim]     # symbolic dim: wildcard


def check_onnx(net: NetInfo, onnx_path: str) -> None:
    import onnx
    try:
        model = onnx.load(onnx_path, load_external_data=False)
    except Exception as e:  # noqa: BLE001
        raise CLIError(f"cannot load ONNX model {onnx_path!r} for network "
                       f"{net.name!r}: {e}") from e
    init = {i.name for i in model.graph.initializer}
    graph = {"input": [v for v in model.graph.input if v.name not in init],
             "output": list(model.graph.output)}
    problems = []
    for kind, decls in (("input", net.inputs), ("output", net.outputs)):
        vis = graph[kind]
        if any(d.onnx_name for d in decls):
            by_name = {v.name: v for v in vis}
            pairs = []
            for d in decls:
                key = d.onnx_name or d.name
                if key not in by_name:
                    problems.append(f"{kind} {d.name!r}: ONNX graph has no "
                                    f"{kind} named {key!r}")
                else:
                    pairs.append((d, by_name[key]))
        else:
            if len(decls) != len(vis):
                problems.append(f"query declares {len(decls)} {kind}(s) but "
                                f"the ONNX graph has {len(vis)}")
                continue
            pairs = list(zip(decls, vis))
        for d, vi in pairs:
            et = _onnx_token(vi.type.tensor_type.elem_type)
            if d.dtype != "real" and et != d.dtype:
                problems.append(f"{kind} {d.name!r} declared {d.dtype} but "
                                f"ONNX {kind} {vi.name!r} has element type {et}")
            dims = _onnx_dims(vi)
            if dims is None:
                continue
            if len(dims) != len(d.shape) or any(
                    o is not None and o != q for o, q in zip(dims, d.shape)):
                shown = ["?" if o is None else str(o) for o in dims]
                problems.append(f"{kind} {d.name!r} declared shape "
                                f"[{','.join(map(str, d.shape))}] but ONNX "
                                f"{kind} {vi.name!r} has shape "
                                f"[{','.join(shown)}]")
    if problems:
        raise CLIError(f"ONNX model {onnx_path} does not match the "
                       f"declarations of network {net.name!r} (VNN-LIB 2.0 "
                       "section 5.3.2):\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------------------
# Section 5.3.2 (3): soundness over the declared element types
# ---------------------------------------------------------------------------

def check_soundness(query: Query, assume_real: bool) -> List[Decl]:
    """Error unless every declared type is `real` (or the user consented via
    the non-standard --assume-real).  Returns the non-real declarations."""
    nonreal = [d for d in query.decls if d.dtype != "real"]
    if not nonreal:
        return []
    types = sorted({d.dtype for d in nonreal})
    names = ", ".join(d.name for d in nonreal)
    if not assume_real:
        raise CLIError(
            f"n2v cannot provide sound analysis over element type(s) "
            f"{', '.join(types)} (variables: {names}). n2v's set arithmetic "
            "is real-valued (float64) and does not model floating-point "
            "rounding, so it only supports the `real` element type. Per "
            "VNN-LIB 2.0 sections 4.1.6 and 5.3.2(3), consent to a real-valued "
            "analysis by rewriting the declarations with the `real` type.")
    bad = [t for t in types if t not in ASSUME_REAL_TYPES]
    if bad:
        raise CLIError(f"element type(s) {', '.join(bad)} are not supported "
                       "by n2v, even with --assume-real")
    return nonreal


# ---------------------------------------------------------------------------
# Queries outside n2v's fragment (theories of standard chapter 4)
# ---------------------------------------------------------------------------

def check_fragment(query: Query) -> None:
    problems = []
    hidden = [d.name for n in query.networks for d in n.hidden]
    if hidden:
        problems.append(f"hidden-node declarations ({', '.join(hidden)}) "
                        "need theory H; n2v supports only NH")
    for n in query.networks:
        if len(n.inputs) != 1 or len(n.outputs) != 1:
            problems.append(f"network {n.name!r} declares {len(n.inputs)} "
                            f"input(s) and {len(n.outputs)} output(s), which "
                            "needs theory MIO; n2v supports only SIO")
    if len(query.networks) > 2:
        problems.append(f"{len(query.networks)} networks (theory MNET with >2 "
                        "networks); n2v supports at most two networks")
    if problems:
        raise CLIError("query is outside the fragment n2v supports:\n  "
                       + "\n  ".join(problems))


# ---------------------------------------------------------------------------
# Exact evaluation of the query on a full assignment
# ---------------------------------------------------------------------------

def _arith(e, env) -> Fraction:
    import vnnlib as V
    if isinstance(e, V.Var):
        return Fraction(float(env[e.name][tuple(e.indices)]))
    if isinstance(e, V.Negate):
        return -_arith(e.expr, env)
    if isinstance(e, V.Plus):
        return sum((_arith(a, env) for a in e.args), Fraction(0))
    if isinstance(e, V.Minus):
        return _arith(e.head, env) - sum((_arith(a, env) for a in e.rest),
                                         Fraction(0))
    if isinstance(e, V.Multiply):
        out = Fraction(1)
        for a in e.args:
            out *= _arith(a, env)
        return out
    lexeme = getattr(e, "lexeme", None)
    if lexeme is not None:
        return Fraction(lexeme)
    return Fraction(e.value)


def _boolean(e, env) -> bool:
    import vnnlib as V
    if isinstance(e, V.And):
        return all(_boolean(a, env) for a in e.args)
    if isinstance(e, V.Or):
        return any(_boolean(a, env) for a in e.args)
    lhs, rhs = _arith(e.lhs, env), _arith(e.rhs, env)
    for cls, ok in ((V.LessEqual, lhs <= rhs), (V.LessThan, lhs < rhs),
                    (V.GreaterEqual, lhs >= rhs), (V.GreaterThan, lhs > rhs),
                    (V.NotEqual, lhs != rhs), (V.Equal, lhs == rhs)):
        if isinstance(e, cls):
            return ok
    raise CLIError(f"cannot evaluate query node {type(e).__name__}")


def satisfies(query: Query, env: Dict[str, np.ndarray]) -> bool:
    """True iff every assertion holds on ``env`` (name -> array of the
    declared shape), evaluated exactly over the rationals."""
    return all(_boolean(a.expr, env) for a in query.ast.assertions)


# ---------------------------------------------------------------------------
# Assignment output (standard section 5.3.1)
# ---------------------------------------------------------------------------

def format_value(v, dtype: str) -> str:
    """Round-trippable text for one element of the declared type."""
    if dtype in ("real", "float64"):
        return repr(float(v))
    if dtype == "float32":
        return str(np.float32(v))      # shortest repr that round-trips
    if dtype == "float16":
        return str(np.float16(v))
    return str(int(v))


def format_assignment(query: Query, env: Dict[str, np.ndarray]) -> List[str]:
    lines = []
    for d in query.decls:
        lines.append(d.header)
        arr = np.asarray(env[d.name]).reshape(-1)       # row-major
        lines.extend(format_value(v, d.dtype) for v in arr)
    return lines


def serialise_assignment(query: Query, env: Dict[str, np.ndarray],
                         folder: str) -> List[str]:
    from onnx import numpy_helper
    os.makedirs(folder, exist_ok=True)
    written = []
    for d in query.decls:
        arr = np.asarray(env[d.name], dtype=NUMPY_DTYPES[d.dtype]).reshape(d.shape)
        tensor = numpy_helper.from_array(arr, name=d.name)
        out = os.path.join(folder, f"{d.name}.pb")
        with open(out, "wb") as f:
            f.write(tensor.SerializeToString())
        written.append(out)
    return written


# ---------------------------------------------------------------------------
# Trusting an `unsat`: the model must stay inside the claimed fragment
# ---------------------------------------------------------------------------

def _all_nodes(graph):
    import onnx
    for n in graph.node:
        yield n
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                yield from _all_nodes(a.g)
            elif a.type == onnx.AttributeProto.GRAPHS:
                for g in a.graphs:
                    yield from _all_nodes(g)


def unverified_features(query: Query, net_paths: Dict[str, str]) -> List[str]:
    """Features of the query/models outside what has been checked for n2v.

    Used only to print warnings on stderr; the verdict is never changed.
    The operator check compares against the verified list in the capability
    table (``supports --onnx-operators``).  Several unlisted operators (Sign,
    Softmax on images, MaxPool/Pad/AveragePool with padding, Cast to int,
    ReduceMax/Min/L2/...) were found to be propagated unsoundly in some forms.
    Separately, n2v flattens multi-channel spatial (ImageStar) outputs in HWC
    order while VNN-LIB indexes them CHW.
    """
    import onnx
    from n2v.cli.capabilities import CAPABILITIES

    supported = {line.split()[0] for line in CAPABILITIES["onnx-operators"]}
    reasons = []
    for path in dict.fromkeys(net_paths.values()):
        try:
            model = onnx.load(path, load_external_data=False)
        except Exception as e:  # noqa: BLE001
            reasons.append(f"cannot inspect {path}: {e}")
            continue
        bad = sorted({(n.domain or "ai.onnx") + "::" + n.op_type
                      if n.domain not in ("", "ai.onnx") else n.op_type
                      for n in _all_nodes(model.graph)
                      if n.domain not in ("", "ai.onnx") or n.op_type not in supported})
        if bad:
            reasons.append(f"{os.path.basename(path)} uses operator(s) not on the "
                           f"verified list (`supports --onnx-operators`): {', '.join(bad)}")
    for d in (d for n in query.networks for d in n.outputs):
        if len(d.shape) >= 3 and sum(1 for s in d.shape[1:] if s > 1) >= 2:
            reasons.append(f"output {d.name} has multi-channel spatial shape "
                           f"[{','.join(map(str, d.shape))}]; n2v's ordering of "
                           "image-shaped outputs has not been verified against "
                           "VNN-LIB's row-major indexing")
    return reasons


# ---------------------------------------------------------------------------
# Float64 forward pass (witness replay under `real` semantics)
# ---------------------------------------------------------------------------

def _double_model(model):
    """Copy of ``model`` with every float32 tensor/type promoted to float64,
    so onnxruntime evaluates the graph in double precision (weights read as
    the exact reals their float32 values denote)."""
    import onnx
    from onnx import TensorProto, numpy_helper

    m = onnx.ModelProto()
    m.CopyFrom(model)
    F, D = TensorProto.FLOAT, TensorProto.DOUBLE

    def tensor(t):
        if t.data_type == F:
            t.CopyFrom(numpy_helper.from_array(
                numpy_helper.to_array(t).astype(np.float64), t.name))

    def graph(g):
        for t in g.initializer:
            tensor(t)
        for vi in list(g.input) + list(g.output) + list(g.value_info):
            if vi.type.tensor_type.elem_type == F:
                vi.type.tensor_type.elem_type = D
        for n in g.node:
            for a in list(n.attribute):
                if a.type == onnx.AttributeProto.TENSOR:
                    tensor(a.t)
                elif a.type == onnx.AttributeProto.GRAPH:
                    graph(a.g)
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for sg in a.graphs:
                        graph(sg)
                if n.op_type == "Cast" and a.name == "to" and a.i == F:
                    a.i = D
                if n.op_type == "Constant" and a.name in ("value_float", "value_floats"):
                    vals = np.asarray(a.f if a.name == "value_float" else list(a.floats),
                                      dtype=np.float64)
                    n.attribute.remove(a)
                    n.attribute.append(onnx.helper.make_attribute(
                        "value", numpy_helper.from_array(vals)))
    graph(m.graph)
    return m


def forward64(onnx_path: str, in_name: str, out_name: str, x: np.ndarray,
              y_ref: Optional[np.ndarray] = None) -> np.ndarray:
    """Evaluate the ONNX model at ``x`` in float64.

    First choice: onnxruntime on a float64-promoted copy of the RAW graph.
    Fallback (operators with float-only ORT kernels, e.g. Conv): n2v's own
    ONNX->torch conversion run in float64, accepted only if it agrees with the
    float32 onnxruntime replay ``y_ref`` (guards against converter bugs)."""
    import onnx
    import onnxruntime as ort

    x = np.asarray(x, dtype=np.float64)
    try:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        m = _double_model(onnx.load(onnx_path))
        sess = ort.InferenceSession(m.SerializeToString(), so,
                                    providers=["CPUExecutionProvider"])
        return np.asarray(sess.run([out_name], {in_name: x})[0], dtype=np.float64)
    except Exception as e:  # noqa: BLE001
        ort_err = e
    try:
        import torch
        from n2v.utils.model_loader import load_onnx
        net = load_onnx(onnx_path).double().eval()
        with torch.no_grad():
            y = net(torch.from_numpy(x)).numpy().astype(np.float64)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"no float64 forward pass available (onnxruntime: "
                           f"{ort_err}; torch: {e})") from e
    if y_ref is not None:
        y = y.reshape(np.asarray(y_ref).shape)
        if not np.allclose(y, y_ref, rtol=1e-3, atol=1e-4):
            raise RuntimeError("float64 torch replay disagrees with the float32 "
                               "onnxruntime replay of the raw model")
    return y
