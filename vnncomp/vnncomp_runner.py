#!/usr/bin/env python3
"""VNN-COMP 2026 instance runner for n2v.

Called by ``run_instance.sh`` with::

    vnncomp_runner.py CATEGORY ONNX VNNLIB RESULTS_FILE TIMEOUT [--log FILE]

Verifies one ONNX model against one VNNLIB property (1.0 or 2.0 — the
format is auto-detected by ``n2v.utils.load_vnnlib``) and writes the
VNN-COMP result to ``RESULTS_FILE``:

    sat | unsat | unknown | timeout

For `sat` the counterexample follows on the next lines. With
`--log FILE` the record of the run is written to `FILE` as JSON: the
result, the stage that decided it and one row per stage that ran. The runner
self-enforces ``TIMEOUT`` (the harness applies its own hard kill at
TIMEOUT+60). The strategy: falsification first (for a network with signs or
8-bit rounding by gradients with replaced slopes), then all cases of inputs
that the network reads only as whole numbers, then splits of the input box
over the graph of operations when few inputs change, then splits of the input
box and of ReLU phases for a chain of Linear and ReLU layers, then the
per-benchmark reachability methods, short-circuiting on the first definitive
result. With many regions the splits over the graph come first, since a search
in each region costs more than a proof of it. For a network with several input tensors there is only the search.

The ONNX argument is normally a single path. For the two-network
relational benchmarks (monotonic_acasxu, isomorphic_acasxu) the harness
passes a python list literal `[('f', path), ('g', path)]`; each file is
bound to the network that the property declares under that name, and the
instance is verified over the joint input: random search, splits of the shared
input box, then a joint reach set. A counterexample is written with the tensors
of every network under their declared names (``X_f``, ``Y_f``, ``X_g``, ``Y_g``),
the form that the checker of VNN-COMP 2026 accepts.

Every ``sat`` witness is re-validated on the RAW ONNX via
onnxruntime before it is emitted (``n2v.utils.onnx_validate``), so an
onnx2torch conversion divergence downgrades to ``unknown`` instead of
producing a witness the official checker would reject.
"""

import ast
import copy
import functools
import glob
import gzip
import itertools
import json
import logging
import math
import multiprocessing
import os
import re
import shutil
import signal
import sys
import tempfile
import time

# Before the libraries: loading them takes seconds, and the limit counts them.
_STARTED = time.monotonic()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deadline  # noqa: E402
if __name__ == "__main__":
    deadline.supervise(sys.argv[1:])

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import torch  # noqa: E402

logger = logging.getLogger("vnncomp_runner")

# --- repo-relative imports -------------------------------------------------
import n2v  # noqa: E402
from n2v.errors import SpecError  # noqa: E402
from n2v.nn import NeuralNetwork  # noqa: E402
from n2v.utils import load_vnnlib, falsify  # noqa: E402
from n2v.utils.attack import attack  # noqa: E402
from n2v.utils.falsify import FalsifyConfig  # noqa: E402
from n2v.utils.verify_specification import verify_specification  # noqa: E402
from n2v.utils.model_loader import load_onnx  # noqa: E402
from n2v.utils.onnx_validate import check_witness, make_onnx_forward  # noqa: E402
from n2v.utils.dequantized import without_rounding  # noqa: E402
from n2v.utils.eight_bit import EightBitNetwork  # noqa: E402
from n2v.utils.whole_inputs import reads_only_whole_part, whole_values  # noqa: E402
from n2v.refine import LinearSpec, Status, verify_refine_input_crown, verify_refine_phases  # noqa: E402
from n2v.nn.relational import coupling_holds  # noqa: E402
from n2v.refine.chain import linear_relu_chain  # noqa: E402
from n2v.refine.formula import TooManySets, lower_rows, unsafe_sets  # noqa: E402
from n2v.refine.graph import GraphNet, Unsupported, agrees, lower_graph, with_errors_of_a_run  # noqa: E402
from n2v.refine.graph_split import Region, verify_regions  # noqa: E402
from n2v.refine.pair import box_of_equal_inputs, coupled_chain  # noqa: E402
from n2v.refine.sign_regions import prove_by_signs  # noqa: E402
from n2v.specs import in_unsafe_region, unsafe_groups  # noqa: E402
from n2v.sets import Star  # noqa: E402
from n2v.sets.image_star import ImageStar  # noqa: E402

from benchmark_configs import get_config  # noqa: E402

RESULT_SAT = "sat"
RESULT_UNSAT = "unsat"
RESULT_UNKNOWN = "unknown"
RESULT_TIMEOUT = "timeout"

# Per-method falsify budget knobs that a category config may tune via
# 'falsify_kwargs'. n_samples/method/seed are passed to falsify() EXPLICITLY by
# the runner, so they must never be threaded here (would raise a duplicate-arg
# TypeError); only these budget knobs are honored.
_FALSIFY_KWARG_WHITELIST = {"n_iters", "batch", "p_init",
                            "n_restarts", "n_steps", "step_size"}


def _whitelist_falsify_kwargs(d):
    """Keep only the whitelisted per-method budget knobs from a config's
    falsify_kwargs (dropping anything that falsify() already receives
    explicitly, or any unknown key)."""
    return {k: v for k, v in (d or {}).items()
            if k in _FALSIFY_KWARG_WHITELIST}


class _Timeout(BaseException):
    """Raised by the SIGALRM handler. Subclasses BaseException so the
    broad ``except Exception`` guards inside verification do NOT swallow it."""


def _on_alarm(signum, frame):
    raise _Timeout()


def _arm_timeout(timeout):
    """Self-enforce TIMEOUT via SIGALRM where available (POSIX competition host).
    On platforms without setitimer/SIGALRM (e.g. Windows, for local testing) this
    is a no-op and we rely on the harness's hard kill at TIMEOUT+60.

    The alarm repeats every second until it is disarmed. One alarm can be
    lost: Python drops an exception that is raised in a hook of a fork, and
    the exact reach forks its workers all the time."""
    if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(1.0, timeout), 1.0)


def _disarm_timeout():
    if hasattr(signal, "setitimer"):
        signal.setitimer(signal.ITIMER_REAL, 0)


# ---------------------------------------------------------------------------
# Model / input-set helpers
# ---------------------------------------------------------------------------

def _maybe_decompress(path):
    """Return (usable_path, tmp_created). The harness usually decompresses,
    but handle .gz defensively."""
    if path.endswith(".gz"):
        fd, tmp = tempfile.mkstemp(suffix=os.path.basename(path)[:-3][-20:])
        os.close(fd)
        with gzip.open(path, "rb") as fi, open(tmp, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        return tmp, True
    return path, False


def _onnx_input(onnx_path):
    """The first true input of an ONNX file: its declared dims (0 = dynamic)
    and its numpy type."""
    import onnx
    model = onnx.load(onnx_path)
    init = {i.name for i in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in init]
    if not inputs:
        raise ValueError(f"no true input tensor in {onnx_path}")
    tensor = inputs[0].type.tensor_type
    return (tuple(d.dim_value for d in tensor.shape.dim),
            onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type).type)


def _onnx_input_dims(onnx_path):
    """Declared dims of the first true ONNX input (0 = dynamic)."""
    return _onnx_input(onnx_path)[0]


def _strip_batch_dim(vals):
    # Strip the leading dim only when it looks like a batch dim
    # (1, or 0 = dynamic). A rank-1 input (e.g. a flat vector packing
    # image + spec params) has no batch dim to strip.
    if len(vals) > 1 and vals[0] in (0, 1):
        vals = vals[1:]
    return vals


def get_input_shape(onnx_path):
    """Input tensor shape with the batch dimension stripped."""
    return _strip_batch_dim(_onnx_input_dims(onnx_path))


class _PerSampleModel(torch.nn.Module):
    """Run a converted graph whose ONNX input has no batch dimension one sample
    at a time.

    The falsifiers call the model on ``(N, *input_shape)``. A graph declared on
    the bare input shape (cctsdb_yolo_2023's flat ``[12296]``, which reshapes
    it internally to ``[1, 3, 64, 64]``) rejects that, so each sample is run at
    the declared shape and the flattened outputs are stacked. Autograd flows
    through, so the gradient attacks still work."""

    def __init__(self, model, input_shape):
        super().__init__()
        self.model = model
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        xs = x.reshape(-1, *self.input_shape)
        return torch.stack([self.model(xi).reshape(-1) for xi in xs])


def _falsify_model(model, input_shape, raw_dims, x_probe):
    """The model to hand to ``falsify``. Unchanged unless the ONNX input
    declares no batch dimension (nothing was stripped from ``raw_dims``) and
    the converted graph rejects a batch-prefixed input but accepts the bare
    one; then it is wrapped in :class:`_PerSampleModel`."""
    if len(input_shape) != len(raw_dims):
        return model
    x = torch.as_tensor(np.asarray(x_probe, dtype=np.float32)
                        .reshape(input_shape))
    with torch.no_grad():
        try:
            model(x.unsqueeze(0))
            return model
        except Exception:  # noqa: BLE001
            pass
        try:
            model(x)
        except Exception:  # noqa: BLE001
            return model
    logger.info("ONNX input %s has no batch dim; falsifying one sample at a "
                "time", tuple(raw_dims))
    return _PerSampleModel(model, input_shape)


def _physical_memory_bytes():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 64 * 2**30


# Largest dense input-set basis create_input_set builds: half the machine.
_MAX_INPUT_BASIS_BYTES = _physical_memory_bytes() // 2


def create_input_set(lb, ub, input_shape):
    """Build a Star (flat) or ImageStar (spatial) from VNNLIB bounds.

    Star vs ImageStar is decided by the *non-singleton* structure of the
    batch-stripped input shape, so degenerate spatial shapes like ACAS Xu's
    ``[1,1,1,5]`` -> stripped ``(1,1,5)`` become a flat Star (a genuine
    5-vector) instead of a 1x5 single-channel "image". Real images
    ((C,H,W) or grayscale (1,H,W)) still become ImageStars.
    """
    lb = np.asarray(lb, dtype=np.float64).flatten().reshape(-1, 1)
    ub = np.asarray(ub, dtype=np.float64).flatten().reshape(-1, 1)

    # The set's basis is dense: dim x (perturbed dims + 1) float64. A
    # full-image box on a large input (e.g. 640x640x3) would need terabytes
    # and get the process killed before it could report; refuse it instead
    # (the caller concedes unknown for this method).
    n_pert = int(np.count_nonzero(ub > lb))
    basis_bytes = lb.size * (n_pert + 1) * 8
    if basis_bytes > _MAX_INPUT_BASIS_BYTES:
        raise MemoryError(
            f"input set basis would take {basis_bytes / 2**30:.0f} GiB "
            f"({lb.size} dims, {n_pert} perturbed)")

    nontrivial = [d for d in input_shape if d != 1]
    if len(input_shape) >= 3 and len(nontrivial) >= 2:
        # The last two axes are the height and the width, also when one of them is 1.
        H, W = input_shape[-2], input_shape[-1]
        C = int(np.prod(input_shape[:-2]))
        # VNN-LIB X variables follow the ONNX input tensor order, i.e.
        # (C, H, W) row-major; ImageStar.from_bounds expects HWC. For
        # C == 1 the permutation is the identity.
        lb = lb.reshape(C, H, W).transpose(1, 2, 0).reshape(-1, 1)
        ub = ub.reshape(C, H, W).transpose(1, 2, 0).reshape(-1, 1)
        return ImageStar.from_bounds(lb, ub, shape=(H, W, C))
    return Star.from_bounds(lb, ub)


def _proof_box(lb, ub, input_type):
    """The box over which an `unsat` is proved: each end of `[lb, ub]` at
    its rounding in the input type of the ONNX file.

    The checker feeds the network values of that type and compares them with
    the ends of the box in that type. The inputs it accepts as a
    counterexample are therefore the values of that type between the rounded
    ends, and a rounded end can lie outside the box as written. An entry
    that the property fixes stays fixed, at the one value the checker
    accepts for it. A file whose input is float64 keeps the box as written.
    """
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    if input_type not in (np.float32, np.float16):
        return lb, ub
    with np.errstate(over="ignore"):
        low = lb.astype(input_type).astype(np.float64)
        high = ub.astype(input_type).astype(np.float64)
    return (np.where(np.isfinite(low), low, lb),
            np.where(np.isfinite(high), high, ub))


def _v2_ce_meta(vnnlib_path):
    """Declared I/O tensors of a VNNLIB 2.0 spec, in declaration order, for the
    section-5.3 textual counterexample format: a list of ``(kind, name, dtype,
    dims)`` with ``kind`` ``"input"`` or ``"output"``. Returns ``None`` for a
    1.0 spec (no ``(vnnlib-version ...)`` header), so the caller falls back to
    the legacy s-expr. Follows NNV's ``i_vnnlib2_ce_meta`` regex so our
    witnesses are byte-compatible with what the official 2.0 checker
    (``counterexamples_v2.py``) accepts."""
    if not vnnlib_path:
        return None
    try:
        with open(vnnlib_path) as f:
            txt = f.read()
    except Exception:  # noqa: BLE001
        return None
    # A comment runs from ';' to the end of its line, and the reader of the
    # property drops it. A declaration quoted in a comment declares nothing.
    txt = "\n".join(line.split(";", 1)[0] for line in txt.splitlines())
    if not re.search(r"\(\s*vnnlib-version", txt):
        return None
    meta = []
    for m in re.finditer(
            r"\(\s*declare-(input|output)\s+(\S+)\s+(\S+)\s+\[([0-9,\s]*)\]",
            txt):
        dims = m.group(4).strip()
        shape = [int(d) for d in dims.split(",") if d.strip()] if dims else []
        meta.append((m.group(1), m.group(2), m.group(3), shape))
    return meta or None


def _format_ce_v2(meta, input_vec, output_vec):
    """VNNLIB 2.0 section-5.3 textual witness: for each declared tensor, a
    ``name dtype [d0,d1,...]`` header then its C-order values one per line, in
    declaration order (``declare-output`` blocks drawn from the output witness,
    ``declare-input`` blocks from the input witness). The header repeats the
    declared dims verbatim, so a scalar ``[]`` stays ``[]`` with one value:
    the checker requires the header shape to equal the declared shape. The
    1.0 ``(X_i v)`` s-expr is scored ``malformed_ce`` for a 2.0 spec, which is
    why our 2.0-track SAT witnesses came back invalid. Raises ``ValueError``
    when a declared tensor has more values than the witness holds (the file
    would be malformed)."""
    out = []
    xi = yi = 0
    for kind, name, dtype, shape in meta:
        n = int(np.prod(shape))                 # 1 for a scalar []
        dimstr = ",".join(str(d) for d in shape)
        out.append(f"{name} {dtype} [{dimstr}]")
        if kind == "output":
            blk = output_vec[yi:yi + n]; yi += n
        else:
            blk = input_vec[xi:xi + n]; xi += n
        if len(blk) != n:
            raise ValueError(f"witness has {len(blk)} values for {kind} "
                             f"{name} {shape}, expected {n}")
        # repr() is the shortest ROUND-TRIP representation; ".16g" drops the
        # 17th significant digit, so a witness sitting exactly on a 17-digit
        # bound re-parsed outside the box (measured; invalid at zero tolerance).
        out.extend(repr(float(v)) for v in blk)
    return "\n".join(out)


def format_counterexample(input_vec, output_vec, vnnlib_path=None):
    """Emit the SAT witness in the format the grader expects for this spec's
    VNNLIB version: the section-5.3 textual assignment format for 2.0 specs,
    else the legacy ``((X_i v)...(Y_j v))`` s-expr for 1.0. The official 2.0
    checker rejects a 1.0-format witness as ``malformed_ce`` and vice-versa."""
    input_vec = np.asarray(input_vec).flatten()
    output_vec = np.asarray(output_vec).flatten()
    meta = _v2_ce_meta(vnnlib_path)
    if meta:
        return _format_ce_v2(meta, input_vec, output_vec)
    lines = [f"(X_{i}  {v})" for i, v in enumerate(input_vec)]
    lines += [f"(Y_{i}  {v})" for i, v in enumerate(output_vec)]
    return "(" + "\n".join(lines) + ")"


def _replayed_witness(forward, prop, groups, x, lb, ub):
    """The final SAT gate: `check_witness` with the competition's box rule.

    The candidate is clipped into the float64 box, replayed on the raw ONNX
    by `forward` (of `make_onnx_forward`) in the file's input type at batch
    size 1, and accepted when the output lies
    in the unsafe region `groups` of the witness's pair at zero tolerance
    (None for a property stated by its assertions alone). The parser lowers
    a strict `<` or `>` to the closed row, and the checker evaluates
    arithmetic in float32, so the float64 rows can admit points the checker
    rejects. For such properties the parser keeps the assertions, and they
    must hold as well. Returns `(x, y)` to write, or None."""
    kept = prop if prop.get("assertions") is not None else None
    return check_witness(lambda fed: forward(fed.reshape(1, -1))[0], x, lb, ub, groups,
                         assertions=kept, input_type=forward.input_type, box='input_type')


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _stage(method, outcome, began, note=""):
    """The record of one stage of a run, a row of `--log`: the method, its
    outcome ('SAT', 'UNSAT', 'UNKNOWN', 'unsupported' or 'error'), its
    seconds since `began` and one line on the outcome."""
    return {"method": method, "outcome": outcome,
            "seconds": round(time.time() - began, 3), "note": note}


def _answer(result, t0, stages, counterexample=None, reason=None):
    """What a route returns: the result word, the seconds since `t0`, the
    text of the counterexample of a `sat`, the records of the stages that
    ran, and the reason of an answer that no stage gave."""
    return {"result": result, "time": time.time() - t0,
            "counterexample": counterexample, "stages": stages, "reason": reason}


def _restores_global_config(fn):
    """Restore the settings of n2v (parallel LP, workers, LP solver) after
    `fn`.

    The runner switches the process-wide settings to use every core; callers
    that run several instances in one process (the test suite, the internal
    harness) must get them back unchanged.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with n2v.config_context():
            return fn(*args, **kwargs)
    return wrapper


def _resolve_workers(workers):
    """Worker count for parallel LP. Defaults to all cores (one instance at a
    time on the competition machine); ``N2V_WORKERS`` overrides it, which is
    useful when running many instances concurrently for a smoke test."""
    if workers is not None:
        return workers
    env = os.environ.get("N2V_WORKERS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return multiprocessing.cpu_count()


# Layer types whose only rule is an over-approximation: the arithmetic and the
# joins of the graph walk, and the layers without an exact rule.
_APPROX_ONLY_LAYERS = ("Add", "Sub", "Mul", "Div", "Concat", "MatMul", "Pow", "Softmax",
                       "Sigmoid", "Tanh", "GELU", "SiLU", "Erf", "Sin", "Cos", "Round", "Floor", "Ceil",
                       "Clip", "Sqrt", "Reciprocal", "LayerNorm", "RMSNorm", "Compare", "Where", "KANLinear",
                       "NeuralODE")


def _reach_options(method, kwargs):
    """The options of one reach attempt. An exact attempt accepts the
    over-approximating rule at the layers that have no exact one, unless the
    benchmark's settings name the layers themselves: the result is then an
    over-approximation where such a layer is met, which still proves UNSAT."""
    options = dict(kwargs)
    if method == "exact":
        options.setdefault("layer_methods", dict.fromkeys(_APPROX_ONLY_LAYERS, "approx"))
    return options


# The share of the time left that the input splits may use, up to the given
# number of inputs. With many inputs a split of one of them changes little, and
# the first bounds decide or nothing does.
_SPLIT_SHARE = ((50, 0.5), (float("inf"), 0.1))
_SPLIT_SECONDS_WITHOUT_ALARM = 60.0
# The parts of the box that are bounded at once, and the memory their largest
# coefficient array may take.
_SPLIT_WAVE = 1024
_SPLIT_WAVE_BYTES = 2**29
# The conditions on the output that share one tree of parts.
_SPLIT_CHOICES = 256
# The share of the time left for the splits of ReLU phases. With one hidden
# layer they describe the network exactly and run first.
_PHASE_SHARE_SHALLOW, _PHASE_SHARE_DEEP = 0.8, 0.25
# The share for the engine on the graphics card when another method follows it,
# and the share of the last method, which leaves the time to report.
_ENGINE_SHARE, _ALL_OF_THE_TIME = 0.6, 0.97
# The same when only a search follows it.
_ENGINE_SHARE_ALONE = 0.85
# The share for easy proofs before a long search.
_ENGINE_SHARE_SHORT = 0.05
# The search in batches on a graphics card (`n2v.utils.attack`): at first, up to these seconds and this share of the
# time left, then the share after the engine, and at the end. `search_seconds` of a category adds a search of that many
# seconds, up to the last share here.
_ATTACK_SECONDS, _ATTACK_SHARE, _ATTACK_SHARE_AFTER, _ATTACK_SHARE_LAST = 2.0, 0.1, 0.3, 0.9
_ATTACK_SHARE_LONG = 0.3
# The parts of a box of two networks that are bounded at once, and the share of
# the time left for their splits. Only a joint reach set comes after them.
_PAIR_WAVE, _PAIR_WAVE_ON_A_CARD, _PAIR_SHARE = 256, 2048, 0.9
# Splits over the graph of operations (`verify_regions`): the share of the time
# left, up to the given number of inputs that change in one region. With few of
# them halving always converges, and the reach methods gain little after it.
# With many of them the first bounds decide, or the splits of a few inputs.
_GRAPH_SHARE = ((8, 0.9), (50, 0.5), (400, 0.2))
# The conditions on the output of one region for these splits.
_GRAPH_CHOICES = 1024
# After this part of their time the splits stop if they would not end in time.
_GRAPH_TRIAL = 0.25
# Forward passes with few symbols come before the splits over the graph when at
# most this many inputs of a network with convolutions change, for this share
# of the time left.
_FORWARD_INPUTS, _FORWARD_SHARE = 100, 0.5
# Seconds on the processor before the long search, and before the splits go to a
# graphics card. Easy regions are proved before the card has started.
_GRAPH_EASY = 2.0
# A chain has its own splits, with dense matrices. It goes over the graph only
# if its matrices have this many times more entries than numbers that are not
# zero, or for many regions.
_GRAPH_SPARSER = 2
# The most entries in the maps of a graph. More of them are too slow to split.
_GRAPH_ENTRIES = 2**27
# Seconds for the splits of a property with products. The proofs that are known take less than one.
_FORMULA_SECONDS = 10.0
_NOT_IN_32_BITS = "no proof for this kind of question covers a run in 32 bits"
# The share of the time left for the proofs over the signs of all ReLUs.
_SIGNS_SHARE = 0.4
# From this number of regions on, the splits come before the search, and the
# search in all regions that are left gets a share of the time.
_MANY_REGIONS, _MANY_SHARE = 10, 0.3


# The most cases of whole-number inputs that are calculated one by one, and the
# distance of an output from the unsafe set that counts as safe, against the
# size of the numbers in the comparison.
_WHOLE_CASES = 2**14
_WHOLE_DISTANCE = 1e-4


def _distance_from(groups, y):
    """How far an output is outside an unsafe region: above 0 outside, and
    the size of the numbers that were compared."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    size = max([1.0, np.abs(y).max()] + [np.abs(part.g).max() for group in groups for part in group])
    return max(min(float((np.asarray(part.G) @ y - np.ravel(part.g)).max()) for part in group)
               for group in groups), size


def _whole_cases(model, onnx_path, raw_dims, input_type, prop, pairs):
    """Decide a property by calculating every case, when the network reads
    each input that can change only as a whole number.

    Returns (outcome, checked counterexample or None, note), or None when the
    network or the property is of another kind. A case counts as safe when
    ONNX Runtime and the loaded model in float64 both put its output clearly
    outside the unsafe set. One case that is not clear leaves the property
    open.
    """
    if input_type is not np.float32 or not pairs:
        return None
    boxes = [_proof_box(pair["lb"], pair["ub"], input_type) for pair in pairs]
    boxes = [(np.ravel(low), np.ravel(high)) for low, high in boxes]
    free = [np.flatnonzero(low < high) for low, high in boxes]
    if not all(np.isfinite(end).all() for box in boxes for end in box) or sum(
            math.prod(math.trunc(high[i]) - math.trunc(low[i]) + 1 for i in changing)
            for (low, high), changing in zip(boxes, free)) > _WHOLE_CASES:
        return None
    marked = np.zeros(boxes[0][0].size, dtype=bool)
    marked[np.concatenate(free)] = True
    if not marked.any() or not reads_only_whole_part(onnx_path, marked):
        return None
    forward, exact = make_onnx_forward(onnx_path), copy.deepcopy(model).double().eval()
    cases = unclear = 0
    for pair, (low, high), changing in zip(pairs, boxes, free):
        groups = unsafe_groups(pair["prop"])
        x = low.copy()
        for values in itertools.product(*(whole_values(low[i], high[i]) for i in changing)):
            x[changing] = values
            y = np.ravel(forward(x.astype(np.float32).reshape(1, -1))[0])
            distance, size = _distance_from(groups, y)
            cases += 1
            if distance <= 0:
                checked = _replayed_witness(forward, prop, groups, x, pair["lb"], pair["ub"])
                if checked is not None:
                    return "SAT", checked, f"a counterexample in case {cases} of whole-number inputs"
            with torch.no_grad():
                again = exact(torch.tensor(x).reshape([max(d, 1) for d in raw_dims])).numpy()
            other, _ = _distance_from(groups, again)
            finite = np.isfinite(y).all() and np.isfinite(again).all()
            unclear += not (finite and distance > _WHOLE_DISTANCE * size and other > _WHOLE_DISTANCE * size)
    note = f"{cases} cases of whole-number inputs"
    if unclear:
        return "UNKNOWN", None, f"{unclear} of {note} are not clear"
    return "UNSAT", None, f"all {note} are safe"


# The share of the time left for a search with replaced slopes, its steps, and
# the points it starts from.
_SLOPE_SHARE, _SLOPE_STEPS, _SLOPE_STARTS = 0.5, 30, 50
# The widths of the step that stands for a sign, as shares of the mean size of
# its arguments. A wide step gives signs a slope that no input of a small box
# can flip, and a narrow one leaves few signs with a slope.
_SIGN_WIDTHS = (0.1, 0.3, 0.03, 1.0)

# `_search_in_eight_bits`: its share of the time, the steps from each start,
# the steps between two looks at the tensors that have no model, and the first
# step as a share of the box. The slope of a run that is in the unsafe set
# already counts with the last number.
_EIGHT_BIT_SHARE, _EIGHT_BIT_STEPS, _EIGHT_BIT_FRESH, _EIGHT_BIT_FIRST = 0.7, 40, 8, 0.25
_EIGHT_BIT_INSIDE = 0.2


class _SmoothSign(torch.autograd.Function):
    """The sign with the slope of a smooth step. The sign itself has the slope
    0. `shares` are the widths of the step for the points of a batch in turn,
    in units of the mean size of the numbers."""

    @staticmethod
    def forward(ctx, x, shares):
        ctx.save_for_backward(x)
        ctx.shares = shares
        return torch.sign(x)

    @staticmethod
    def backward(ctx, slope):
        x, = ctx.saved_tensors
        turn = torch.arange(x.shape[0] if x.dim() else 1, device=x.device) % len(ctx.shares)
        shares = x.new_tensor(ctx.shares)[turn]
        width = (x.abs().mean() + 1e-9) * shares.reshape([-1] + [1] * (x.dim() - 1) if x.dim() else [])
        return slope / (1 + (x / width) ** 2) / width, None


class _SignWithSlope(torch.nn.Module):
    shares = _SIGN_WIDTHS

    def forward(self, x):
        return _SmoothSign.apply(x, self.shares)


def _operators(path):
    return {node.op_type for node in onnx.load(path, load_external_data=False).graph.node}


def _gradient_model(path, compares_outputs):
    """A model of the file with slopes where the file has steps: a quantized
    network without its rounding (`without_rounding`), and `_SmoothSign` for
    each Sign. A property that only compares outputs reads the values before a
    last Softmax, which has nearly no slope for a sure classifier."""
    if "QuantizeLinear" in _operators(path):
        with tempfile.TemporaryDirectory() as folder:
            plain = os.path.join(folder, "network.onnx")
            onnx.save(without_rounding(path), plain)
            model = load_onnx(plain, check_onnxruntime=False)
    else:
        model = load_onnx(path)
    modules = list(model.named_modules())
    for name, module in modules:
        if getattr(module, "function", None) is torch.sign:
            model.set_submodule(name, _SignWithSlope())
    if compares_outputs and isinstance(modules[-1][1], torch.nn.Softmax):
        model.set_submodule(modules[-1][0], torch.nn.Identity())
    return model


def _search_with_slopes(onnx_path, prop, pairs):
    """A counterexample (x, y) of a network with several inputs or with steps
    that have no slope, by gradient steps of `_gradient_model` from the middle
    and from random points of each region, or None. With a graphics card many
    points of a network with one input move at once. The file itself decides on
    each point, in ONNX Runtime. The outputs of a quantized network can depend
    on the processor (`make_onnx_forward`), so there the point also has to be a
    counterexample without the optimization of the graph."""
    quantized, card = "QuantizeLinear" in _operators(onnx_path), _card_for_the_search()
    if quantized and card is not None:
        try:
            checked = _search_in_eight_bits(onnx_path, prop, pairs, card)
        except (ValueError, RuntimeError) as e:
            checked = None
            logger.warning("no search with the sums of the 8-bit kernels: %s", e)
        if checked is not None:
            return checked
    left = signal.getitimer(signal.ITIMER_REAL)[0] if hasattr(signal, "getitimer") else 0.0
    end = time.monotonic() + (_SLOPE_SHARE * left if left > 0.0 else 60.0)
    forward = make_onnx_forward(onnx_path)
    shapes = forward.input_shapes
    plain = make_onnx_forward(onnx_path, optimized=False) if quantized else None
    ends = np.cumsum([0] + [math.prod(shape) for shape in shapes])
    declared = prop.get("input_tensors")
    if len(shapes) > 1 and [tuple(t["shape"]) for t in declared or []] != shapes:
        return None
    if any(np.size(pair["lb"]) != ends[-1] for pair in pairs):
        return None
    rng, model = np.random.default_rng(0), None
    regions = [(np.ravel(pair["lb"]), np.ravel(pair["ub"]), unsafe_groups(pair["prop"])) for pair in pairs]
    compares = all(not np.any(part.g) for _, _, groups in regions for group in groups for part in group)
    if not quantized and card is not None and len(shapes) == 1:
        model = _gradient_model(onnx_path, compares)
        try:
            found, starts = attack(
                model, regions, shapes[0][1:], end - time.monotonic(),
                lambda k, x: _replayed_witness(forward, prop, regions[k][2], x, *regions[k][:2]),
                reference=lambda x: model(torch.as_tensor(np.float32(x)).reshape(shapes[0])).detach().numpy(),
                device=card)
        except Exception as e:  # noqa: BLE001
            found, starts = None, 0
            logger.warning("no search in batches with replaced slopes: %s", e)
        if starts:
            return found
    for start, (lb, ub, groups) in itertools.product(range(_SLOPE_STARTS), regions):
        rows = [[(torch.tensor(part.G), torch.tensor(part.g).reshape(-1)) for part in group] for group in groups]
        x = (lb + ub) / 2 if start == 0 else lb + (ub - lb) * rng.random(lb.size)
        for step in range(_SLOPE_STEPS):
            # A strict comparison needs a point inside, so the check decides also at distance 0.
            if _distance_from(groups, forward(x.astype(forward.input_type)))[0] <= 0:
                checked = _replayed_witness(forward, prop, groups, x, lb, ub)
                if checked is not None and (
                        plain is None or _replayed_witness(plain, prop, groups, x, lb, ub) is not None):
                    return checked
            if time.monotonic() > end:
                return None
            model = model or _gradient_model(onnx_path, compares)
            for module in model.modules():
                if isinstance(module, _SignWithSlope):          # one point at a time, so the starts take turns
                    module.shares = _SIGN_WIDTHS[start % len(_SIGN_WIDTHS):][:1]
            z = torch.tensor(x, dtype=torch.float32, requires_grad=True)
            y = model(*(z[a:b].reshape(shape) for shape, a, b in zip(shapes, ends[:-1], ends[1:])))
            y = torch.cat([part.reshape(-1) for part in (y if isinstance(y, (tuple, list)) else [y])]).double()
            outside = torch.stack([torch.stack([(G @ y - g).max() for G, g in group]).min() for group in rows]).max()
            slope, = torch.autograd.grad(outside, z)
            # The first step from the middle ends in a corner of the box.
            width = 0.5 if start == step == 0 else 0.4 * 0.9 ** step
            x = np.clip(x - width * (ub - lb) * np.sign(slope.numpy()), lb, ub)
    return None


def _outside(outputs, groups):
    """How far flat outputs are from a region's unsafe set, as a tensor, at most 0 inside."""
    outputs = outputs.reshape(-1).double()
    return torch.stack([torch.stack([
        (torch.tensor(part.G, device=outputs.device) @ outputs
         - torch.tensor(part.g, device=outputs.device).reshape(-1)).max() for part in group]).min()
        for group in groups]).max()


def _search_in_eight_bits(onnx_path, prop, pairs, device):
    """A counterexample (x, y) of a quantized network, or None.

    The 8-bit kernels of ONNX Runtime clip sums on many processors, and then
    the outputs have little to do with those node by node. A counterexample
    has to hold in both runs. So the steps follow two models at once, one with
    the clipped sums (`EightBitNetwork`) and one without any rounding. The one
    that is not in the unsafe set yet counts more."""
    left = signal.getitimer(signal.ITIMER_REAL)[0] if hasattr(signal, "getitimer") else 0.0
    end = time.monotonic() + (_EIGHT_BIT_SHARE * left if left > 0.0 else 60.0)
    runs = [make_onnx_forward(onnx_path), make_onnx_forward(onnx_path, optimized=False)]
    shapes = runs[0].input_shapes
    parts = [slice(b - math.prod(s), b) for s, b in zip(shapes, np.cumsum([math.prod(s) for s in shapes]))]
    if len(shapes) > 1 and [tuple(t["shape"]) for t in prop.get("input_tensors") or []] != shapes:
        return None
    if any(np.size(pair["lb"]) != parts[-1].stop for pair in pairs):
        return None
    clipped, smooth = EightBitNetwork(onnx_path, device), _gradient_model(onnx_path, False).to(device)
    rng = np.random.default_rng(0)
    for start, pair in itertools.product(range(_SLOPE_STARTS), pairs):
        groups, lb, ub = unsafe_groups(pair["prop"]), np.ravel(pair["lb"]), np.ravel(pair["ub"])
        low, high = (torch.as_tensor(v.astype(np.float32), device=device) for v in (lb, ub))
        x = (lb + ub) / 2 if start == 0 else lb + (ub - lb) * rng.random(lb.size)
        x = torch.minimum(torch.maximum(torch.as_tensor(x.astype(np.float32), device=device), low), high)
        pull = torch.zeros_like(x)
        for step in range(_EIGHT_BIT_STEPS):
            if time.monotonic() > end:
                return None
            if step % _EIGHT_BIT_FRESH == 0:
                values = x.cpu().numpy()
                given = clipped.measure([values[part].reshape(s) for part, s in zip(parts, shapes)])
            x.requires_grad_(True)
            tensors = [x[part].reshape(s) for part, s in zip(parts, shapes)]
            y = smooth(*tensors)
            y = torch.cat([part.reshape(-1) for part in (y if isinstance(y, (tuple, list)) else [y])])
            outside = [_outside(clipped(tensors, given), groups), _outside(y, groups)]
            slopes = [torch.autograd.grad(value, x)[0] for value in outside]
            x = x.detach()
            if max(outside) <= 0:
                point = x.cpu().numpy().astype(np.float64)
                checked = [_replayed_witness(run, prop, groups, point, lb, ub) for run in runs]
                if all(found is not None for found in checked):
                    return checked[0]
            for value, slope in zip(outside, slopes):
                weight = 1.0 if value > 0 else _EIGHT_BIT_INSIDE
                for part in parts:
                    pull[part] += weight * slope[part] / slope[part].abs().mean().clamp_min(1e-30)
            width = _EIGHT_BIT_FIRST if step < 3 else 0.5 * _EIGHT_BIT_FIRST * 0.97 ** step
            x = torch.minimum(torch.maximum(x - width * (high - low) * pull.sign(), low), high)
            pull *= 0.75
    return None


def _card_for_the_search():
    """Where the search in batches runs. Without a graphics card it is slower than the other searches."""
    return "cuda" if torch.cuda.is_available() else None


def _share_of_time(share):
    """The seconds for a stage that gets this share of the time left."""
    left = signal.getitimer(signal.ITIMER_REAL)[0] if hasattr(signal, "getitimer") else 0.0
    return share * left if left > 0.0 else _SPLIT_SECONDS_WITHOUT_ALARM


def _input_share(n_inputs):
    """The share of the time left for the splits of a box with n inputs."""
    return next(share for most, share in _SPLIT_SHARE if n_inputs <= most)


def _split_stages(chain):
    """The searches for a chain, in their order: (name, function, share of
    the time left)."""
    inputs = ("input splits", _split_inputs, _input_share(chain[0].in_features))
    if sum(isinstance(layer, torch.nn.ReLU) for layer in chain) == 1:
        return [("phase splits", _split_phases, _PHASE_SHARE_SHALLOW), inputs]
    return [inputs, ("phase splits", _split_phases, _PHASE_SHARE_DEEP)]


def _split_wave(chain, conditions=0):
    """The number of parts of the box to bound at once. The bounds of one
    part hold a matrix from the widest layer, or from the conditions on the
    output, to the widest layer or the input."""
    widths = [layer.weight.shape for layer in chain if isinstance(layer, torch.nn.Linear)]
    widest = max(rows for rows, _ in widths)
    entries = max(widest, conditions) * max(widest, widths[0][1])
    return max(1, min(_SPLIT_WAVE, _SPLIT_WAVE_BYTES // (8 * entries)))


def _split_inputs(chain, lb, ub, groups, seconds, rows=None, bounds=None, wave=None):
    """Decide one region by splits of its box, with linear bounds of the
    network on each part (`verify_refine_input_crown`). `rows` are linear
    constraints (C, d) on the input, C x <= d. A candidate satisfies them,
    and a proof holds for the whole box. `bounds` replaces the bounds of the
    parts, see there, and `wave` is how many of these it takes at once.

    An unsafe output lies in one HalfSpace of every group. So the region is
    safe when no choice of one HalfSpace per group has an output in all of
    them. Up to _SPLIT_CHOICES choices share one tree of parts, and each
    such batch gets an equal share of the time that is left. Returns
    ('UNSAT', None), ('SAT', x) with a candidate that is still to be
    replayed, or ('UNKNOWN', None).
    """
    end = time.monotonic() + seconds
    if rows is not None and len(rows[0]):
        n = np.size(lb)
        box = Star(np.eye(n, n + 1, 1), rows[0], np.reshape(rows[1], (-1, 1)),
                   np.reshape(lb, (-1, 1)), np.reshape(ub, (-1, 1)))
    else:
        box = create_input_set(lb, ub, (np.size(lb),))
    proved = True
    choices = itertools.product(*groups)
    left = math.ceil(math.prod(len(group) for group in groups) / _SPLIT_CHOICES)
    while batch := list(itertools.islice(choices, _SPLIT_CHOICES)):
        specs = [LinearSpec(np.vstack([h.G for h in chosen]), np.concatenate([np.ravel(h.g) for h in chosen]))
                 for chosen in batch]
        result = verify_refine_input_crown(
            box, chain, specs, time_budget=max(0.0, end - time.monotonic()) / left,
            wave=wave or _split_wave(chain, sum(spec.g.size for spec in specs)),
            bounds=bounds)
        if result.status is Status.SAT:
            return "SAT", np.asarray(result.counterexample_x, dtype=np.float64).reshape(-1)
        proved &= result.status is Status.UNSAT
        left -= 1
        if not proved and time.monotonic() > end:
            break
    return ("UNSAT" if proved else "UNKNOWN"), None


def _few_inputs_of_convolutions(onnx_path, pairs):
    """Whether the network has convolutions, and at most _FORWARD_INPUTS inputs change in each region."""
    return bool({"Conv", "ConvTranspose"} & set(_operators(onnx_path))) and all(
        np.count_nonzero(np.ravel(pair["ub"]) > np.ravel(pair["lb"])) <= _FORWARD_INPUTS for pair in pairs)


def _graph_of(model, raw_dims, pairs, input_type, chain, runs_in_32_bits=False):
    """The operations of the network for splits over its graph, and the share
    of the time left they get, or None when such splits would not pay: many
    inputs change in a region, a part has no bounds, the maps are large, or
    the splits of a chain do the same. With `runs_in_32_bits` the bounds also
    hold for a run of the network in 32 bits; an operation whose error in such
    a run is not known raises `Unsupported`."""
    boxes = [_proof_box(pair["lb"], pair["ub"], input_type) for pair in pairs]
    changing = max((int(np.count_nonzero(np.ravel(high) > np.ravel(low))) for low, high in boxes), default=0)
    share = next((share for most, share in _GRAPH_SHARE if changing <= most), None)
    if not boxes or share is None:
        return None
    dims, reasons = [max(d, 1) for d in raw_dims], []
    net = lower_graph(model, dims, reasons)
    if net is None:
        logger.info("no splits over the graph: %s", "; ".join(reasons))
        return None
    entries = sum(linear.entries for op in net.ops for linear in op.maps)
    if entries > _GRAPH_ENTRIES:
        return None
    if chain is not None and len(pairs) < _MANY_REGIONS:
        dense = sum(layer.weight.numel() for layer in chain if isinstance(layer, torch.nn.Linear))
        filled = sum(len(linear.entry_list()[0]) if hasattr(linear, "entry_list") else linear.entries
                     for op in net.ops for linear in op.maps)
        if filled * _GRAPH_SPARSER > dense:
            return None
    for low, high in (boxes[0], boxes[-1]):
        if not (np.isfinite(low).all() and np.isfinite(high).all() and agrees(net, model, dims, low, high)):
            logger.warning("no splits over the graph: its values differ from those of the network")
            return None
    if runs_in_32_bits:             # merged operations have no error of their own
        return GraphNet(with_errors_of_a_run((net.plain[0] if net.plain else net).ops)).eval(), _ALL_OF_THE_TIME
    return net, share


def _split_graph(net, open_pairs, input_type, seconds, steps=("easy", "rest")):
    """Decide regions by splits of their boxes over the graph of operations.
    `steps` are the first seconds on the processor, and all the time, which
    goes to a graphics card if there is one. Returns the numbers of the regions
    that are proved, a candidate for each region that seems to hold a
    counterexample, and the number of parts."""
    numbers, regions, began = [], [], time.time()
    for index, pair in open_pairs.items():
        groups = unsafe_groups(pair["prop"])
        if math.prod(len(group) for group in groups) <= _GRAPH_CHOICES:
            numbers.append(index)
            regions.append(Region(*_proof_box(pair["lb"], pair["ub"], input_type), [
                LinearSpec(np.vstack([h.G for h in chosen]), np.concatenate([np.ravel(h.g) for h in chosen]))
                for chosen in itertools.product(*groups)]))
    card = torch.cuda.is_available()
    runs = []                   # the device, or None for the network as it is, the most seconds, and the trial
    if "easy" in steps and (card or "rest" not in steps):
        runs.append((None, _GRAPH_EASY, None))
    if "rest" in steps:
        runs += [(device, seconds, _GRAPH_TRIAL) for device in (("cuda", "cpu") if card else (None,))]
    proved, candidates, boxes, left = [], {}, 0, list(range(len(regions)))
    for device, most, trial in runs:
        limit = min(most, seconds - (time.time() - began))
        if not left or (limit <= 0 and boxes):
            break
        try:
            found = verify_regions(net if device is None else net.on(device), [regions[i] for i in left], limit,
                                   trial=trial)
        except RuntimeError as e:       # as when the memory of the card is full
            if device != "cuda":
                raise
            logger.warning("the splits go on without the graphics card: %s", e)
            continue
        boxes += found.boxes
        for i, status, x in zip(left, found.status, found.points):
            if status is Status.UNSAT:
                proved.append(numbers[i])
            elif status is Status.SAT:
                candidates[numbers[i]] = x
        left = [i for i, status in zip(left, found.status) if status not in (Status.SAT, Status.UNSAT)]
        if device == "cuda":
            break
    return proved, candidates, boxes


def _split_phases(chain, lb, ub, groups, seconds):
    """As `_split_inputs`, by splits of the ReLU phases with one linear
    program per node (`verify_refine_phases`). Every choice of one HalfSpace
    per group has its own tree, so many choices are left to the others."""
    if math.prod(len(group) for group in groups) > _SPLIT_CHOICES:
        return "UNKNOWN", None
    specs = [LinearSpec(np.vstack([h.G for h in chosen]), np.concatenate([np.ravel(h.g) for h in chosen]))
             for chosen in itertools.product(*groups)]
    result = verify_refine_phases(create_input_set(lb, ub, (np.size(lb),)), chain, specs, time_budget=seconds)
    if result.status is Status.SAT:
        return "SAT", np.asarray(result.counterexample_x, dtype=np.float64).reshape(-1)
    return ("UNSAT" if result.status is Status.UNSAT else "UNKNOWN"), None


@_restores_global_config
def verify_instance(onnx_path, vnnlib_path, category, workers=None, runs_in_32_bits=False):
    """Decide one question: "sat" with a counterexample, "unsat" with a proof, or "unknown".

    A proof is about the network in exact numbers. With ``runs_in_32_bits`` it also covers every run of the
    network in 32 bits, with the sums in any order. Only the splits over the graph count these errors, so no
    other method may prove anything then, and fewer questions get an answer. The search stays the same.
    """
    t0 = time.time()
    stages = []
    # The proofs of this runner cover the box that the checker reads (`_proof_box`).
    prop = load_vnnlib(vnnlib_path, outward=False)
    tensors = prop.get("tensors")
    if tensors is not None and (tensors["hidden"] or tensors["inputs_read"]):
        # The rows then read more than the outputs of the network.
        raise SpecError(f"{vnnlib_path}: this runner reads no hidden node and no comparison "
                        f"over several inputs or over inputs and outputs")

    # Multimodal / multi-input specs (e.g. smart_turn: X1 [1,80,800] + X2
    # [1,3,32,112,112] -> a ~1.27M-dim joint input). The sound-reach path builds
    # one input set over the CONCATENATED joint space, whose dense generator is
    # infeasible (an n-by-n diagonal at n ~ 1.27M is 11.7 TiB); there is no
    # multi-input set construction in the reach path. Concede `unknown` (sound,
    # -150-safe) from the spec header BEFORE loading the (124 MB) model, instead
    # of attempting -- and OOMing on -- the dense set. Mirrors NNV's header-level
    # multimodal gate.
    if len(prop.get("input_tensors", [])) > 1:
        logger.info("multi-input/multimodal spec (%d input tensors): sound reach "
                    "over the joint input is intractable; conceding unknown",
                    len(prop["input_tensors"]))
        began, checked, note = time.time(), None, "no counterexample"
        if prop.get("pairs"):
            try:
                checked = _search_with_slopes(onnx_path, prop, prop["pairs"])
            except Exception as e:  # noqa: BLE001
                note = f"{type(e).__name__}: {e}"
                logger.warning("error in the search over several inputs: %s", e)
        stages.append(_stage("falsify", "UNKNOWN" if checked is None else "SAT", began,
                             note if checked is None else "a counterexample"))
        if checked is not None:
            return _answer(RESULT_SAT, t0, stages, format_counterexample(*checked, vnnlib_path))
        return _answer(RESULT_UNKNOWN, t0, stages,
                       reason=f"{note}, and an input set is built over one tensor, not over "
                              f"{len(prop['input_tensors'])}")

    # ViT (transformer self-attention): onnx2torch cannot ingest the exported
    # graph (Slice v1 + per-token BatchNorm), and a star+LP attention reach does
    # not scale. Route to the LP-free CROWN attention verifier (method translated from NNV
    # ViTCrown): reconstruct ViT_BN from the ONNX initializers, lower to the CROWN
    # op DAG, and prove robustness with backward linear bounds + refinement + α.
    if category and "vit" in category.lower():
        if runs_in_32_bits:
            return _answer(RESULT_UNKNOWN, t0, stages, reason=_NOT_IN_32_BITS)
        return verify_vit_instance(onnx_path, prop, get_input_shape(onnx_path),
                                   category, t0, vnnlib_path, workers=workers)

    def forward_stage(open_pairs, input_type, options, share):
        """The answer if forward passes with few symbols give one, else None."""
        witnesses = []
        stages.append(_engine_stage("forward", onnx_path, open_pairs, input_type, options, share, witnesses))
        if stages[-1]["outcome"] == "UNSAT":
            return _answer(RESULT_UNSAT, t0, stages)
        for index, x in witnesses:
            pair = prop["pairs"][index]
            try:
                checked = _replayed_witness(make_onnx_forward(onnx_path), prop, unsafe_groups(pair["prop"]), x,
                                            pair["lb"], pair["ub"])
            except Exception as e:  # noqa: BLE001
                logger.warning("error in the replay of a counterexample: %s", e)
                continue
            if checked is not None:
                stages[-1].update(outcome="SAT", note=f"a counterexample in region {index}")
                return _answer(RESULT_SAT, t0, stages, format_counterexample(*checked, vnnlib_path))
        return None

    # Forward passes take seconds where few inputs change. The search, and even
    # loading the network for the other methods, can take longer.
    forward = dict(get_config(category, onnx_path, vnnlib_path)["reach_methods"]).get("forward")
    if prop.get("format") != "nonlinear" and forward is not None and not runs_in_32_bits:
        answer = forward_stage(dict(enumerate(prop["pairs"])), _onnx_input(onnx_path)[1], forward, 0.6)
        if answer is not None:
            return answer

    model = load_onnx(onnx_path)
    raw_dims, input_type = _onnx_input(onnx_path)
    input_shape = _strip_batch_dim(raw_dims)

    # Nonlinear output property (Pow/Mul over the variables): no linear
    # half-space `pairs`, so it has its own falsify -> sound-reach path.
    if prop.get("format") == "nonlinear":
        return verify_nonlinear_instance(model, onnx_path, prop, input_shape,
                                         input_type, category, vnnlib_path, t0,
                                         workers=workers, runs_in_32_bits=runs_in_32_bits)

    # Normalized (region, prop) pairs: a counterexample exists iff SOME
    # pair has an input in its region whose output satisfies that pair's
    # own prop. Verifying any region against another pair's prop (the old
    # global-prop behavior) is unsound for combined-form specs.
    pairs = prop["pairs"]

    cfg = get_config(category, onnx_path, vnnlib_path)
    if runs_in_32_bits:
        cfg = {**cfg, "reach_methods": []}
    n_rand = cfg.get("n_rand", 100)
    falsify_method = cfg.get("falsify_method", "random+pgd")
    # Per-method falsify budgets from config (e.g. {'n_iters': 20000} for square,
    # {'n_restarts': 1, 'n_steps': 30} for apgd), whitelisted to budget knobs only.
    falsify_kwargs = _whitelist_falsify_kwargs(cfg.get("falsify_kwargs", {}))

    workers = _resolve_workers(workers)
    n2v.set_parallel(True, n_workers=workers)
    n2v.set_lp_solver("highs")

    # The slopes of a Sign and of a rounding are 0, so the falsifier sees none.
    # This search also needs less memory, and comes first.
    if pairs and _operators(onnx_path) & {"Sign", "QuantizeLinear"}:
        began, checked = time.time(), None
        try:
            checked = _search_with_slopes(onnx_path, prop, pairs)
        except Exception as e:  # noqa: BLE001
            logger.warning("error in the search with replaced slopes: %s", e)
        stages.append(_stage("falsify", "UNKNOWN" if checked is None else "SAT", began, "with replaced slopes"))
        if checked is not None:
            return _answer(RESULT_SAT, t0, stages, format_counterexample(*checked, vnnlib_path))

    # Splits over the graph of operations. A region that is proved needs no
    # other stage.
    open_pairs = dict(enumerate(pairs))
    chain = linear_relu_chain(model, [max(d, 1) for d in raw_dims]) if pairs and not runs_in_32_bits else None

    graphs = []

    def graph_stage(*steps):
        """The answer if the splits over the graph give one, else None."""
        began, name = time.time(), "graph splits"
        try:
            if not graphs:
                graphs.append(None)
                graphs[0] = _graph_of(model, raw_dims, list(open_pairs.values()), input_type, chain, runs_in_32_bits)
            if graphs[0] is None:
                return None
            net, share = graphs[0]
            proved, candidates, boxes = _split_graph(net, open_pairs, input_type, _share_of_time(share), *steps)
            for index, x in candidates.items():
                pair = open_pairs[index]
                checked = _replayed_witness(make_onnx_forward(onnx_path), prop, unsafe_groups(pair["prop"]),
                                            x, pair["lb"], pair["ub"])
                if checked is not None:
                    stages.append(_stage(name, "SAT", began, f"a counterexample in region {index}"))
                    return _answer(RESULT_SAT, t0, stages, format_counterexample(*checked, vnnlib_path))
            for index in proved:
                del open_pairs[index]
        except Unsupported as e:
            stages.append(_stage(name, "unsupported", began, str(e)))
            return None
        except Exception as e:  # noqa: BLE001
            graphs[0] = None
            logger.warning("error in the %s: %s", name, e)
            stages.append(_stage(name, "error", began, f"{type(e).__name__}: {e}"))
            return None
        if not open_pairs:
            stages.append(_stage(name, "UNSAT", began, f"every region proved ({len(pairs)}), {boxes} parts"
                                 + (", also for a run in 32 bits" if runs_in_32_bits else "")))
            return _answer(RESULT_UNSAT, t0, stages)
        stages.append(_stage(name, "UNKNOWN", began,
                             f"{len(open_pairs)} of {len(pairs)} regions not proved, {boxes} parts"))
        return None

    def attack_stage(seconds):
        """Search in all open regions from many starts at once, on a graphics card. Returns whether the network runs
        on a batch, and the answer if there is a counterexample."""
        began, name, numbers = time.time(), "batched search", list(open_pairs)
        boxes = [(pair["lb"], pair["ub"], unsafe_groups(pair["prop"])) for pair in open_pairs.values()]
        try:
            forward = make_onnx_forward(onnx_path)
            found, starts = attack(
                model, boxes, input_shape, seconds,
                lambda k, x: (checked := _replayed_witness(forward, prop, boxes[k][2], x, *boxes[k][:2]))
                and (numbers[k], checked),
                reference=lambda x: forward(np.asarray(x).reshape(1, -1))[0], device=card, seed=len(stages))
        except Exception as e:  # noqa: BLE001
            logger.warning("error in the %s: %s", name, e)
            stages.append(_stage(name, "error", began, f"{type(e).__name__}: {e}"))
            return False, None
        if found is None:
            stages.append(_stage(name, "UNKNOWN", began, f"no counterexample from {starts} starts" if starts
                                 else "the network does not run on a batch"))
            return starts > 0, None
        stages.append(_stage(name, "SAT", began, f"a counterexample in region {found[0]}"))
        return True, _answer(RESULT_SAT, t0, stages, format_counterexample(*found[1], vnnlib_path))

    def signs_stage():
        """The answer if the signs of the ReLUs prove all open regions, else None. For unsafe inputs in an ellipsoid."""
        began, name, seconds, tried = time.time(), "signs of the ReLUs", _share_of_time(_SIGNS_SHARE), False
        net = graphs[0][0].plain[0] if graphs[0][0].plain else graphs[0][0]
        try:
            for index, pair in list(open_pairs.items()):
                groups = unsafe_groups(pair["prop"])
                if math.prod(len(group) for group in groups) > _GRAPH_CHOICES:
                    continue
                sets = [LinearSpec(np.vstack([h.G for h in chosen]), np.concatenate([np.ravel(h.g) for h in chosen]))
                        for chosen in itertools.product(*groups)]
                proved = prove_by_signs(net, *_proof_box(pair["lb"], pair["ub"], input_type), sets,
                                        seconds - (time.time() - began))
                if proved is None:                  # a property of another form
                    break
                tried = True
                if proved:
                    del open_pairs[index]
        except Exception as e:  # noqa: BLE001
            logger.warning("error in the %s: %s", name, e)
            stages.append(_stage(name, "error", began, f"{type(e).__name__}: {e}"))
            return None
        if tried:
            stages.append(_stage(name, "UNKNOWN" if open_pairs else "UNSAT", began,
                                 f"{len(open_pairs)} of {len(pairs)} regions not proved"))
        return None if open_pairs else _answer(RESULT_UNSAT, t0, stages)

    many = len(pairs) >= _MANY_REGIONS
    if many and (answer := graph_stage()) is not None:
        return answer

    in_batches, engine_came = False, False
    card = _card_for_the_search()
    if open_pairs and card is not None:
        in_batches, answer = attack_stage(min(_ATTACK_SECONDS, _share_of_time(_ATTACK_SHARE)))
        if answer is not None:
            return answer
        # A category whose counterexamples take longer than its proofs sets a longer search. Easy proofs go before it.
        longer, methods = cfg.get("search_seconds"), cfg["reach_methods"]
        if in_batches and longer:
            if methods and methods[0][0] == "split":
                stages.append(_engine_stage("split", onnx_path, open_pairs, input_type, methods[0][1],
                                            _ENGINE_SHARE_SHORT))
                if stages[-1]["outcome"] == "UNSAT":
                    return _answer(RESULT_UNSAT, t0, stages)
            _, answer = attack_stage(min(longer, _share_of_time(_ATTACK_SHARE_LONG)))
            if answer is not None:
                return answer
    # A question that a few parts decide needs neither the long searches nor the engine.
    if open_pairs and not many and (answer := graph_stage(("easy",))) is not None:
        return answer
    if (open_pairs and not many and graphs[0] is not None and not runs_in_32_bits
            and (answer := signs_stage()) is not None):
        return answer
    if open_pairs and card is not None:
        methods = cfg["reach_methods"]
        if in_batches and methods and methods[0][0] == "split":
            # The search from single points below can take most of the time. The engine comes before it, then a
            # longer search in batches.
            engine_came, alone = True, len(methods) == 1
            stages.append(_engine_stage("split", onnx_path, open_pairs, input_type, methods[0][1],
                                        _ENGINE_SHARE_ALONE if alone else _ENGINE_SHARE))
            if stages[-1]["outcome"] == "UNSAT":
                return _answer(RESULT_UNSAT, t0, stages)
            _, answer = attack_stage(_share_of_time(_ATTACK_SHARE_AFTER))
            if answer is not None:
                return answer

    # Stage 1: falsification (counterexample search) per pair. The sample
    # budget is shared across pairs so many-region specs (e.g. lindex_200
    # with 200 pairs) don't multiply the falsification cost by the region
    # count.
    n_rand_per_pair = max(20, n_rand // max(len(pairs), 1))
    began, rejected, failed = time.time(), 0, 0
    f_model = model
    if pairs:
        try:
            f_model = _falsify_model(
                model, input_shape, raw_dims,
                (np.asarray(pairs[0]["lb"], dtype=np.float64)
                 + np.asarray(pairs[0]["ub"], dtype=np.float64)) / 2)
        except Exception as e:  # noqa: BLE001
            logger.warning("falsify model probe failed: %s", e)
    # After the splits over many regions the search is a last try, with a limit.
    limited = many and bool(stages) and stages[-1]["method"] == "graph splits"
    search_end = time.monotonic() + _share_of_time(_MANY_SHARE)
    searched = 0
    for index, pair in open_pairs.items():
        if limited and time.monotonic() > search_end:
            break
        searched += 1
        try:
            lb_s = np.asarray(pair["lb"], dtype=np.float64).reshape(input_shape)
            ub_s = np.asarray(pair["ub"], dtype=np.float64).reshape(input_shape)
            res, cex = falsify(f_model, lb_s, ub_s, pair["prop"],
                               method=falsify_method,
                               n_samples=n_rand_per_pair, seed=42,
                               box='input_type', **falsify_kwargs)
            if res == 0 and cex is not None:
                # Re-execute the witness on the RAW ONNX in onnxruntime and
                # confirm the replayed output satisfies the (unsafe) spec with
                # NO output tolerance. This mirrors the VNN-COMP 2026 CORRECT
                # criterion exactly (scoring `counterexamples.py`,
                # `is_specification_vio(input_tol=0, output_tol=0)`): the
                # solver-provided Y is ignored and the ONNX CPU replay is the
                # sole authority for the output, with input bounds at zero
                # tolerance (the falsifier samples inside [lb, ub]). If ORT
                # disagrees (onnx2torch conversion divergence), do NOT emit a
                # `sat` the grader would score INCORRECT — keep searching the
                # remaining pairs, then fall to reach. NOTE: we do not gate on a
                # float64 re-forward — float64 is explicitly NOT the grader's
                # oracle, and gating on it discards witnesses the official ONNX
                # replay accepts. A strict comparison or
                # arithmetic is checked here as the checker evaluates it
                # (_replayed_witness), although the pair's half-spaces
                # are a float64 closure.
                try:
                    checked = _replayed_witness(
                        make_onnx_forward(onnx_path), prop,
                        unsafe_groups(pair["prop"]), cex[0], pair["lb"], pair["ub"])
                    if checked is not None:
                        witness = format_counterexample(
                            checked[0], checked[1], vnnlib_path)
                        stages.append(_stage("falsify", "SAT", began,
                                             f"a counterexample in region {index}"))
                        return _answer(RESULT_SAT, t0, stages, witness)
                    rejected += 1
                    logger.warning("falsify CE rejected by onnxruntime re-check "
                                   "(onnx2torch divergence, or a strict bound "
                                   "or float32 arithmetic in the spec); "
                                   "not emitting sat")
                except Exception as e:  # noqa: BLE001
                    logger.warning("onnxruntime CE re-validation error: %s", e)
        except Exception as e:  # noqa: BLE001
            failed += 1
            logger.warning("falsification failed: %s", e)
    stages.append(_stage(
        "falsify", "UNKNOWN", began,
        f"no counterexample in {searched} regions"
        + (f", {rejected} rejected by the replay" if rejected else "")
        + (f", the search raised in {failed}" if failed else "")))

    # A network that reads its changing inputs as whole numbers has finitely
    # many cases, and all of them are calculated.
    began = time.time()
    try:
        whole = None if runs_in_32_bits else _whole_cases(
            model, onnx_path, raw_dims, input_type, prop, list(open_pairs.values()))
    except Exception as e:  # noqa: BLE001
        logger.warning("error in the whole-number cases: %s", e)
        whole = None
    if whole is not None:
        outcome, checked, note = whole
        stages.append(_stage("whole-number inputs", outcome, began, note))
        if outcome == "SAT":
            return _answer(RESULT_SAT, t0, stages, format_counterexample(*checked, vnnlib_path))
        if outcome == "UNSAT":
            return _answer(RESULT_UNSAT, t0, stages)

    # Splits over the graph bound all of a large image in every part. With few
    # changing inputs most ReLUs have one sign, and one pass can use that.
    if (open_pairs and not many and forward is None and not runs_in_32_bits
            and _few_inputs_of_convolutions(onnx_path, open_pairs.values())):
        answer = forward_stage(open_pairs, input_type, {}, _FORWARD_SHARE)
        if answer is not None:
            return answer

    if not many and (answer := graph_stage(("rest",))) is not None:
        return answer

    # Stage 2: splits of the input box and of ReLU phases, for a chain of
    # Linear and ReLU layers. Bounds of thousands of parts cost less than the
    # LPs of one star, so this runs before the reach methods.
    for name, search, share in _split_stages(chain) if chain is not None else ():
        began, end = time.time(), time.monotonic() + _share_of_time(share)
        waiting = len(open_pairs)
        for turn, (index, pair) in enumerate(list(open_pairs.items())):
            # Each open region gets an equal share of the time that is left,
            # and an undecided one does not end the loop: a later one can hold
            # the counterexample.
            seconds = (end - time.monotonic()) / (waiting - turn)
            try:
                outcome, x = search(
                    chain, *_proof_box(pair["lb"], pair["ub"], input_type),
                    unsafe_groups(pair["prop"]), seconds)
                if outcome == "SAT":
                    checked = _replayed_witness(
                        make_onnx_forward(onnx_path), prop,
                        unsafe_groups(pair["prop"]), x, pair["lb"], pair["ub"])
                    if checked is not None:
                        stages.append(_stage(name, "SAT", began, f"a counterexample in region {index}"))
                        return _answer(RESULT_SAT, t0, stages, format_counterexample(
                            checked[0], checked[1], vnnlib_path))
                elif outcome == "UNSAT":
                    del open_pairs[index]
            except Exception as e:  # noqa: BLE001
                logger.warning("error in the %s: %s", name, e)
        if not open_pairs:
            stages.append(_stage(name, "UNSAT", began, f"every region proved ({len(pairs)})"))
            return _answer(RESULT_UNSAT, t0, stages)
        stages.append(_stage(name, "UNKNOWN", began, f"{len(open_pairs)} of {len(pairs)} regions not proved"))

    # Stage 3: reachability methods, in configured order; each pair that is
    # still open is verified against its own prop, UNSAT only if every one is
    # disjoint.
    # The input set of a pair is its proof box (_proof_box).
    net = NeuralNetwork(model)
    for number, (method, kwargs) in enumerate(cfg["reach_methods"], 1):
        began, open_regions = time.time(), 0
        if method == "forward":                         # it came first
            continue
        if method == "split":
            if engine_came and number == 1:
                continue
            share = _ALL_OF_THE_TIME if number == len(cfg["reach_methods"]) else _ENGINE_SHARE
            stages.append(_engine_stage(method, onnx_path, open_pairs, input_type, kwargs, share))
            if stages[-1]["outcome"] == "UNSAT":
                return _answer(RESULT_UNSAT, t0, stages)
            continue
        outcome, note = "UNSAT", f"every region proved ({len(pairs)})"
        for index, pair in open_pairs.items():
            try:
                input_set = create_input_set(
                    *_proof_box(pair["lb"], pair["ub"], input_type), input_shape)
                extra = _reach_options(method, kwargs)
                extra["input_shape"] = input_shape
                extra["bounds_prepass"] = "interval"
                reach_sets = net.reach(input_set, method=method, **extra)
                verdict = verify_specification(reach_sets, pair["prop"])
                if verdict.verdict == "SAT":
                    # Sound reach proved a counterexample EXISTS (only EXACT
                    # reach can soundly return SAT; approx over-approx cannot).
                    # A `sat` WITHOUT a witness is penalized -150 by the grader,
                    # so emit the reach witness, re-validated on the raw ONNX at
                    # zero output tolerance exactly like the falsification path.
                    # If no witness can be validated, concede `unknown` (0, safe)
                    # rather than a witness-less sat or an (unsound) unsat.
                    cx = getattr(verdict, "counterexample_x", None)
                    if cx is not None:
                        try:
                            checked = _replayed_witness(
                                make_onnx_forward(onnx_path), prop,
                                unsafe_groups(pair["prop"]), cx, pair["lb"], pair["ub"])
                            if checked is not None:
                                witness = format_counterexample(
                                    checked[0], checked[1], vnnlib_path)
                                stages.append(_stage(
                                    method, "SAT", began,
                                    f"a counterexample in region {index}"))
                                return _answer(RESULT_SAT, t0, stages, witness)
                        except Exception as e:  # noqa: BLE001
                            logger.warning("reach-SAT witness ORT re-validation "
                                           "error: %s", e)
                    logger.warning("reach returned SAT without a validatable "
                                   "witness; conceding unknown (sat-without-"
                                   "witness is penalized)")
                    stages.append(_stage(
                        method, "UNKNOWN", began,
                        f"a counterexample in region {index} that the replay did not accept"))
                    return _answer(RESULT_UNKNOWN, t0, stages)
                elif verdict.verdict == "UNSAT":
                    continue
                else:
                    outcome, open_regions = "UNKNOWN", open_regions + 1
            except NotImplementedError as e:
                logger.warning("unsupported in %s: %s", method, e)
                outcome, note = "unsupported", str(e)
                break
            except Exception as e:  # noqa: BLE001
                logger.warning("error in %s: %s", method, e)
                outcome, note = "error", f"{type(e).__name__}: {e}"
        if outcome == "UNKNOWN":
            note = f"{open_regions} of {len(pairs)} regions not proved"
        elif not pairs:
            outcome, note = "UNKNOWN", "the property has no region"
        stages.append(_stage(method, outcome, began, note))
        if outcome == "UNSAT":
            return _answer(RESULT_UNSAT, t0, stages)

    if in_batches:                      # nothing decided the question, so the search gets the rest of the time
        _, answer = attack_stage(_share_of_time(_ATTACK_SHARE_LAST))
        if answer is not None:
            return answer
    return _answer(RESULT_UNKNOWN, t0, stages)


# Falsification-sample floor for nonlinear specs. The shared DEFAULT_CONFIG
# n_rand (100) is tuned for linear half-space falsification; the nonlinear
# search relies on box corners + interior coverage near saturation boundaries,
# so it needs more samples. A per-benchmark config value, if set, wins.
_NONLINEAR_FALSIFY_SAMPLES = 2000


def _as_the_checker_reads(node, input_type):
    """A formula whose constants also stand for their rounding in the input type of the file.

    The checker computes a formula in that type, so `X_0 <= 0.1` is a comparison with the float32 number next
    to 0.1 there. A constant gets the distance between the two numbers as its error, and a proof then holds for
    both. Returns None for a constant beyond the numbers of the type."""
    if node[0] == "var":
        return node
    if node[0] == "const":
        with np.errstate(over="ignore"):
            read = float(input_type(node[1]))
        if not math.isfinite(read):
            return None
        error = abs(read - node[1]) + (node[2] if len(node) == 3 else 0.0)
        return ("const", node[1], float(np.nextafter(error, np.inf))) if error else node
    parts = [_as_the_checker_reads(part, input_type) for part in node[1:]]
    return None if any(part is None for part in parts) else (node[0], *parts)


def _proof_property(prop, input_type):
    """The property over which a formula is proved for a file of this input type, or None if it has none."""
    if input_type not in (np.float32, np.float16):
        return prop
    assertions = [_as_the_checker_reads(node, input_type) for node in prop["assertions"]]
    return None if any(node is None for node in assertions) else {**prop, "assertions": assertions}


@_restores_global_config
def _split_formula(model, forward, prop, raw_dims, input_type, seconds):
    """Decide a property with products by splits of the box over the graph of
    operations, with the sides of its comparisons as outputs. Returns the
    outcome, a checked witness (x, y) for SAT, and one line on the outcome.

    A proof also covers a run of the network in 32 bits
    (`n2v.refine.formula`), because the witnesses are judged by one."""
    low, high = _proof_box(prop["lb"], prop["ub"], input_type)
    try:
        rows, sets = unsafe_sets(prop["assertions"], low, high, _GRAPH_CHOICES)
    except TooManySets as reason:
        return "unsupported", None, str(reason)
    if not sets:
        return "UNSAT", None, "the comparisons of the property contradict each other"
    if not all(sets):
        return "UNKNOWN", None, "a part of the property has no comparison that could be refuted"
    dims, reasons = [max(d, 1) for d in raw_dims], []
    lowered = lower_rows(model, dims, rows, reasons)
    if lowered is None:
        return "unsupported", None, "; ".join(reasons)
    net, both = lowered
    if not agrees(net, both, dims, low, high):
        return "UNKNOWN", None, "the values of the graph differ from those of the network"
    choose = np.eye(len(rows))
    found = verify_regions(net, [Region(low, high, [
        LinearSpec(choose[list(chosen)], np.zeros(len(chosen))) for chosen in sets])], seconds)
    parts = f"{found.boxes} parts of the input box"
    if found.status[0] is Status.UNSAT:
        return "UNSAT", None, f"{parts} are free of unsafe points"
    if found.points[0] is not None:
        witness = _replayed_witness(forward, prop, None, found.points[0], prop["lb"], prop["ub"])
        if witness is not None:
            return "SAT", witness, f"a counterexample after {parts}"
        return "UNKNOWN", None, "a counterexample that the replay did not accept"
    return "UNKNOWN", None, parts


def verify_nonlinear_instance(model, onnx_path, prop, input_shape, input_type,
                              category, vnnlib_path, t0, workers=None, runs_in_32_bits=False):
    """Verify a ``format='nonlinear'`` single-network instance.

    Stage 1 (falsify): sample inputs in the box and test the resolved
    assertion AST for a concrete violation. A candidate is emitted as
    ``sat`` only after the witness input, replayed through onnxruntime,
    still satisfies the spec (the VNN-COMP 2026 CORRECT criterion: ONNX
    CPU replay is authoritative for the output, input bounds at zero
    tolerance; :func:`_replayed_witness` evaluates both the input
    constraints on the witness and the output constraints on the replayed
    output exactly, in float64 and in the checker's float32). The replayed
    output is finite-checked first so a NaN/Inf forward can never satisfy a
    `!=` conjunct and emit a spurious `sat`. Stage 2 (:func:`_split_formula`):
    splits of the box. Stage 3 (sound reach): propagate the proof box
    (:func:`_proof_box`) through the network and
    evaluate the assertion conjunction over the reach set with three-valued
    affine/interval arithmetic -> ``unsat`` when provably violation-free,
    else ``unknown``. The proofs of stage 2 also cover a run in 32 bits, those
    of stage 3 do not, so ``runs_in_32_bits`` leaves it out.
    """
    from n2v.utils.verify_nonlinear import (
        verify_nonlinear_reach, falsify_nonlinear,
        network_keeps_input_predicates,
    )

    lb = np.asarray(prop["lb"], dtype=np.float64)
    ub = np.asarray(prop["ub"], dtype=np.float64)
    if not (np.isfinite(lb).all() and np.isfinite(ub).all()):
        # The best-effort box left an input dimension unbounded; a sound
        # reach needs a bounded input region, so concede unknown.
        logger.warning("nonlinear spec has unbounded input box; unknown")
        return _answer(RESULT_UNKNOWN, t0, [],
                       reason="an input of the property has no finite bound")

    cfg = get_config(category, onnx_path, vnnlib_path)
    # Use the machine the same way the linear path does (parallel LP across
    # all cores, one instance at a time) -- the sound reach is the bottleneck.
    workers = _resolve_workers(workers)
    n2v.set_parallel(True, n_workers=workers)
    n2v.set_lp_solver("highs")

    # Stage 1: falsification. A candidate is emitted only if its input,
    # replayed through onnxruntime, still satisfies the spec — the VNN-COMP
    # 2026 CORRECT criterion (ONNX CPU replay is the output authority; the
    # input constraints, including the nonlinear ones, are checked exactly on
    # the witness at zero tolerance by ``_replayed_witness``). We do NOT gate
    # on a float64 re-forward: float64 is not the grader's oracle, and gating
    # on it discards witnesses the official ONNX replay accepts, e.g. acc
    # instances whose output saturates on the spec boundary.
    stages = []
    began, note = time.time(), "no counterexample"
    try:
        n_rand = max(int(cfg.get("n_rand", _NONLINEAR_FALSIFY_SAMPLES)),
                     _NONLINEAR_FALSIFY_SAMPLES)
        # Search with the SAME backend the grader replays on (onnxruntime), so
        # a witness on a spec boundary isn't missed because the onnx2torch
        # float32 forward disagrees with onnxruntime there. One reused session,
        # batched, handles every search forward.
        ort_forward = make_onnx_forward(onnx_path)
        x = falsify_nonlinear(model, lb, ub, prop, input_shape,
                              n_samples=n_rand, seed=42, forward=ort_forward,
                              box='input_type')
        if x is not None:
            try:
                checked = _replayed_witness(ort_forward, prop, None, x, lb, ub)
                if checked is not None:
                    witness = format_counterexample(
                        checked[0], checked[1], vnnlib_path)
                    stages.append(_stage("falsify", "SAT", began, "a counterexample"))
                    return _answer(RESULT_SAT, t0, stages, witness)
                note = "a counterexample that the replay did not accept"
                logger.warning("nonlinear CE rejected by onnxruntime re-check "
                               "(onnx2torch divergence / non-finite); not "
                               "emitting sat")
            except Exception as e:  # noqa: BLE001
                logger.warning("onnxruntime CE re-validation error: %s", e)
    except Exception as e:  # noqa: BLE001
        note = f"the search raised {type(e).__name__}: {e}"
        logger.warning("nonlinear falsification failed: %s", e)
    stages.append(_stage("falsify", "UNKNOWN", began, note))

    # A proof is over the box in the input type of the file (_proof_box), so it reads the constants of the
    # formula in that type as well.
    proved = _proof_property(prop, input_type)
    if proved is None:
        return _answer(RESULT_UNKNOWN, t0, stages,
                       reason="a constant of the property is beyond the numbers of the input type")

    # Stage 2: splits of the input box, with the property as part of the network.
    began, checked = time.time(), None
    try:
        outcome, checked, note = _split_formula(
            model, make_onnx_forward(onnx_path), proved, _onnx_input(onnx_path)[0], input_type, _FORMULA_SECONDS)
    except Exception as e:  # noqa: BLE001
        logger.warning("error in the splits: %s", e)
        outcome, note = "error", f"{type(e).__name__}: {e}"
    stages.append(_stage("formula splits", outcome, began, note))
    if outcome == "SAT":
        return _answer(RESULT_SAT, t0, stages, format_counterexample(checked[0], checked[1], vnnlib_path))
    if outcome == "UNSAT":
        return _answer(RESULT_UNSAT, t0, stages)
    if runs_in_32_bits:
        return _answer(RESULT_UNKNOWN, t0, stages)

    # Stage 3: sound reachability. Each configured sound method is tried in
    # turn; an op unsupported in one method (NotImplementedError) skips to the
    # next rather than abandoning the rest (a later method may still prove it).
    net = NeuralNetwork(model)
    input_set = create_input_set(*_proof_box(lb, ub, input_type), input_shape)
    # A pure Linear/ReLU network keeps the input predicates as the prefix of
    # every output star, so x and y may share them (a conjunct relating x and
    # y is then decided exactly); any other network uses disjoint variables.
    shared = network_keeps_input_predicates(net)
    for method, kwargs in cfg["reach_methods"]:
        began = time.time()
        outcome, note = "UNKNOWN", "the reach sets do not exclude the unsafe region"
        try:
            extra = _reach_options(method, kwargs)
            extra["input_shape"] = input_shape
            extra["bounds_prepass"] = "interval"
            reach_sets = net.reach(input_set, method=method, **extra)
            verdict = verify_nonlinear_reach(
                reach_sets, input_set, proved, input_predicates_shared=shared)
            if verdict == "UNSAT":
                stages.append(_stage(method, "UNSAT", began,
                                     "every reach set is free of the unsafe region"))
                return _answer(RESULT_UNSAT, t0, stages)
        except NotImplementedError as e:
            logger.warning("unsupported in %s: %s", method, e)
            outcome, note = "unsupported", str(e)
        except Exception as e:  # noqa: BLE001
            logger.warning("error in %s: %s", method, e)
            outcome, note = "error", f"{type(e).__name__}: {e}"
        stages.append(_stage(method, outcome, began, note))

    return _answer(RESULT_UNKNOWN, t0, stages)


# Output slack for the batched ViT candidate screen (absolute, on G @ y - g).
# Rows inside it are replayed at batch 1 and checked at zero tolerance; it only
# has to exceed the batched-vs-batch-1 difference (~2e-6 measured).
_VIT_SCREEN_TOL = 1e-4


def _vit_pgd(md, lb, ub, group, rng, n_starts=8, steps=60):
    """Gradient counterexample search on the reconstructed ViT (torch): drive the
    worst OR-halfspace value ``min_k (G_k @ Y - g_k)`` <= 0 inside the box."""
    import torch
    G = torch.tensor(np.vstack([np.atleast_2d(h.G) for h in group]), dtype=torch.float64)
    g = torch.tensor(np.concatenate([np.asarray(h.g).reshape(-1) for h in group]),
                     dtype=torch.float64)
    lo = torch.tensor(lb.reshape(3, 32, 32)); hi = torch.tensor(ub.reshape(3, 32, 32))
    outs = []
    for _ in range(n_starts):
        x0 = lb + (ub - lb) * rng.random(lb.size)
        x = torch.tensor(x0.reshape(3, 32, 32), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([x], lr=1e-2)
        for _ in range(steps):
            opt.zero_grad()
            y = md(x.reshape(1, 3, 32, 32))[0]
            (G @ y - g).min().backward()
            opt.step()
            with torch.no_grad():
                x.clamp_(lo, hi)
        outs.append(x.detach().reshape(-1).cpu().numpy())
    return np.asarray(outs)


def _on_a_card(search, network):
    """The proof engine `search` for a network, on the graphics card if there is one."""
    import torch
    if torch.cuda.is_available():
        try:
            return search(network, "cuda")
        except RuntimeError as e:
            logger.warning("the graphics card failed, the processor takes over: %s", e)
    return search(network, "cpu")


def _vit_search(model):
    """The proof engine for a rebuilt ViT. None for a model that it does not cover: the
    older bounds take that one."""
    from n2v.nn.vit_bounds import Search
    try:
        return _on_a_card(Search, model)
    except (AttributeError, NotImplementedError) as e:
        logger.warning("ViT bounds with splits do not cover this model: %s", e)
        return None


def _open_pairs(prove, pairs, input_type):
    """How many of the pairs stay open. `prove(lb, ub, G, g)` says whether every output y over
    the box has G y > g in all rows. An error leaves the pair open."""
    open_pairs = 0
    for pair in pairs:
        lb, ub = (end.reshape(-1) for end in _proof_box(pair["lb"], pair["ub"], input_type))
        safe = False
        for group in unsafe_groups(pair["prop"]):     # AND across groups: safe if ANY is unreachable
            G = np.vstack([np.atleast_2d(h.G) for h in group])
            g = np.concatenate([np.asarray(h.g).reshape(-1) for h in group])
            try:
                safe = bool(prove(lb, ub, G, g))
            except Exception as e:  # noqa: BLE001
                logger.warning("the proof stopped with an error: %s", e)
            if safe:
                break
        open_pairs += not safe
    return open_pairs


def _engine_stage(method, onnx_path, open_pairs, input_type, options, share=_ALL_OF_THE_TIME, witnesses=None):
    """The proof attempt on the network as the file holds it, on the graphics card if there is one: with bounds and
    splits of the ReLUs ("split"), or with forward passes for boxes in which few inputs change ("forward"). The
    second one may append (number of a region, an input that seems to be a counterexample) to ``witnesses``.
    ``open_pairs`` maps the numbers of the regions to them, and loses those that are proved. ``share`` is the part
    of the time left that the stage may use."""
    from n2v.nn.conv_bounds import Search, load_conv_onnx, property_rows
    from n2v.nn.forward_bounds import ForwardSearch
    began, end = time.time(), time.monotonic() + _share_of_time(share)
    try:
        search = _on_a_card({"split": Search, "forward": ForwardSearch}[method], load_conv_onnx(onnx_path))
    except NotImplementedError as e:
        logger.warning("the method %s does not cover this network: %s", method, e)
        return _stage(method, "unsupported", began, str(e))
    except Exception as e:  # noqa: BLE001
        logger.warning("the method %s stopped with an error: %s", method, e)
        return _stage(method, "error", began, f"{type(e).__name__}: {e}")
    if not open_pairs:
        return _stage(method, "UNKNOWN", began, "the property has no region")
    regions = len(open_pairs)
    for index, pair in list(open_pairs.items()):
        try:
            proved = search.prove(*_proof_box(pair["lb"], pair["ub"], input_type), *property_rows(pair["prop"]),
                                  **{"seconds": end - time.monotonic(), **options})
        except Exception as e:  # noqa: BLE001
            logger.warning("the proof stopped with an error: %s", e)
            return _stage(method, "error", began, f"{type(e).__name__}: {e}")
        if not proved:
            if witnesses is not None and getattr(search, "witness", None) is not None:
                witnesses.append((index, search.witness))
            return _stage(method, "UNKNOWN", began, f"region {index} not proved, {len(open_pairs)} of {regions} open")
        del open_pairs[index]
    return _stage(method, "UNSAT", began, f"every region proved ({regions})")


def verify_vit_instance(onnx_path, prop, input_shape, category, t0,
                        vnnlib_path=None, workers=None):
    """Verify a ViT robustness instance LP-free (method translated from NNV ViTCrown, no NNV dep).

    SAT iff a falsifier (random + ViT-gradient PGD), re-validated on the RAW ONNX
    in onnxruntime at batch 1 and zero tolerance, lands in the unsafe region.
    UNSAT iff the LP-free CROWN reach proves every (region, prop) pair disjoint
    from its unsafe region (a pair is safe iff SOME OR-group is fully
    unreachable, i.e. CROWN bounds ``G_k @ Y > g_k`` for every row). Else
    unknown (sound)."""
    from n2v.nn.vit_crown import load_vit_onnx, to_ops, verify_halfspace_group_safe

    try:
        model = load_vit_onnx(onnx_path)
        ops = to_ops(model)
    except Exception as e:  # noqa: BLE001 — unfamiliar ViT graph: concede unknown
        logger.warning("ViT reconstruction failed (%s); unknown", e)
        return _answer(RESULT_UNKNOWN, t0, [],
                       reason=f"the ViT was not rebuilt from the file ({type(e).__name__}: {e})")

    pairs = prop["pairs"]
    cfg = get_config(category, onnx_path, None)
    n_rand = cfg.get("n_rand", 200)
    rng = np.random.default_rng(42)
    fwd = make_onnx_forward(onnx_path)

    # Stage 1: falsification (counterexample search), grader-validated on raw ONNX.
    stages = []
    began = time.time()
    for index, pair in enumerate(pairs):
        lb = np.asarray(pair["lb"], dtype=np.float64).reshape(-1)
        ub = np.asarray(pair["ub"], dtype=np.float64).reshape(-1)
        groups = unsafe_groups(pair["prop"])
        X = lb + (ub - lb) * rng.random((n_rand, lb.size))
        try:
            X = np.vstack([X] + [_vit_pgd(model, lb, ub, gp, rng) for gp in groups])
        except Exception as e:  # noqa: BLE001
            logger.debug("ViT PGD failed: %s", e)
        # The batched run is a screen only: its rows can differ from the
        # batch-1 replay the grader performs by float reordering (up to ~2e-6
        # on ibp_3_3_8). A row within a small slack of the unsafe region is
        # replayed alone, and the witness is judged and emitted on that output.
        Y = fwd(X)
        for i in range(X.shape[0]):
            if not in_unsafe_region(Y[i], groups, tol=_VIT_SCREEN_TOL):
                continue
            try:
                checked = _replayed_witness(fwd, prop, groups, X[i], lb, ub)
                if checked is not None:
                    witness = format_counterexample(
                        checked[0], checked[1], vnnlib_path)
                    stages.append(_stage("falsify", "SAT", began,
                                         f"a counterexample in region {index}"))
                    return _answer(RESULT_SAT, t0, stages, witness)
            except Exception as e:  # noqa: BLE001
                logger.warning("ViT CE re-validation error: %s", e)
    stages.append(_stage("falsify", "UNKNOWN", began,
                         f"no counterexample in {len(pairs)} regions"))

    # Stage 2: LP-free CROWN reach over the proof box of each pair. UNSAT iff
    # every pair is provably safe.
    began, search = time.time(), _vit_search(model)

    def crown(lb, ub, G, g):
        return verify_halfspace_group_safe(ops, lb, ub, G, g, refine=True, refine_iters=2, alpha=True)[0]
    open_regions = _open_pairs(search.prove if search is not None else crown, pairs, fwd.input_type)
    if pairs and not open_regions:
        stages.append(_stage("crown", "UNSAT", began, f"every region proved ({len(pairs)})"))
        return _answer(RESULT_UNSAT, t0, stages)
    stages.append(_stage("crown", "UNKNOWN", began,
                         f"{open_regions} of {len(pairs)} regions not proved"))
    return _answer(RESULT_UNKNOWN, t0, stages)


def write_result(results_file, result_str, counterexample=None):
    with open(results_file, "w") as f:
        f.write(result_str)
        if result_str == RESULT_SAT and counterexample:
            f.write("\n")
            f.write(counterexample)
            f.write("\n")


def _resolve_relational_onnx(base, rel):
    """Resolve a tuple ONNX path against the benchmark version dir. The
    instances.csv path may not match packaging (monotonic lists
    onnx/original/X while its files are flat under onnx/), so fall back
    to a basename search under base/onnx."""
    for cand in (os.path.join(base, rel), os.path.join(base, rel) + ".gz"):
        if os.path.exists(cand):
            return cand
    bn = os.path.basename(rel)
    hits = (glob.glob(os.path.join(base, "onnx", "**", bn), recursive=True)
            + glob.glob(os.path.join(base, "onnx", "**", bn + ".gz"),
                        recursive=True))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"relational ONNX not found: {rel}")


def _input_type_of(paths):
    """The numpy type of the inputs of several networks, None when they differ."""
    types = {_onnx_input(path)[1] for path in paths}
    return types.pop() if len(types) == 1 else None


def _relational_witness(paths, spec, x, vnnlib_path):
    """The text of a counterexample over several networks, or None when the
    replay on the raw ONNX files does not accept it.

    Each network gets its part of the joint input in the type of the files.
    The outputs must lie in the unsafe set at zero tolerance, and the inputs
    must satisfy every coupling after the rounding to that type. The checker
    of VNN-COMP 2026 reads the tensors by the names that the property
    declares (`_format_ce_v2`).
    """
    input_type = _input_type_of(paths)
    if input_type is None or _v2_ce_meta(vnnlib_path) is None:
        return None
    forwards = [make_onnx_forward(path) for path in paths]
    sizes = [network["input_size"] for network in spec["networks"]]
    ends = np.cumsum([0, *sizes])

    def forward(fed):
        return np.concatenate([np.ravel(run(fed[a:b].reshape(1, -1))[0])
                               for run, a, b in zip(forwards, ends[:-1], ends[1:])])

    kept = spec if spec.get("assertions") is not None else None
    # The check moves an input to the end of its box, so equal inputs need equal ends.
    box = box_of_equal_inputs(spec["lb"], spec["ub"], spec.get("input_coupling"))
    checked = check_witness(forward, x, *box, unsafe_groups(spec["prop"]),
                            assertions=kept, input_type=input_type, box="input_type")
    if checked is None or not coupling_holds(spec.get("input_coupling"), checked[0].astype(input_type)):
        return None
    return format_counterexample(checked[0], checked[1], vnnlib_path)


def _split_pair(networks, paths, spec):
    """Splits of the shared input box of two networks (`coupled_chain`):
    ('UNSAT', None), ('SAT', the joint input of a candidate) or
    ('UNKNOWN', None). (None, None) when the networks or their coupling have
    another form."""
    input_type = _input_type_of(paths)
    if input_type is None:
        return None, None
    chains = [linear_relu_chain(networks[network["name"]], [max(d, 1) for d in _onnx_input_dims(path)])
              for network, path in zip(spec["networks"], paths)]
    pair = coupled_chain(chains, *_proof_box(spec["lb"], spec["ub"], input_type), spec.get("input_coupling"))
    if pair is None:
        return None, None
    groups = unsafe_groups(spec["prop"])
    end, card = time.monotonic() + _share_of_time(_PAIR_SHARE), _card_for_the_search()
    for device, wave in ((card, _PAIR_WAVE_ON_A_CARD), ("cpu", _PAIR_WAVE))[card is None:]:
        try:
            outcome, z = _split_inputs(pair.chain, pair.lb, pair.ub, groups, end - time.monotonic(),
                                       (pair.C, pair.d), pair.bounds(device), wave)
            break
        except RuntimeError as e:       # as when the memory of the card is full
            if device == "cpu":
                raise
            logger.warning("the splits go on without the graphics card: %s", e)
    return outcome, None if z is None else pair.joint(_further_inside(pair, z, groups))


def _further_inside(pair, z, groups, steps=100):
    """A point near the counterexample z of a pair whose outputs lie deeper
    in the unsafe set, by gradient steps. The splits can end at its border,
    where the rounding of the replay decides. Returns z when none is found."""
    low, high = torch.tensor(pair.lb), torch.tensor(pair.ub)
    rows = [[(torch.tensor(part.G), torch.tensor(part.g).reshape(-1)) for part in group] for group in groups]
    start = torch.tensor(z).reshape(1, -1)
    spread = torch.linspace(-1, 1, 32, dtype=torch.float64)[:, None] * torch.cos(torch.arange(
        32 * low.numel(), dtype=torch.float64)).reshape(32, -1)
    x = torch.cat([start, start + 0.01 * (high - low) * spread]).clamp(low, high)
    best, depth = start[0], np.inf
    for step in range(steps):
        x.requires_grad_(True)
        y = pair.chain(x)
        # Below 0 inside: every group has a part with all of its rows held.
        outside = torch.stack([torch.stack([(y @ G.T - g).amax(1) for G, g in group]).amin(0)
                               for group in rows]).amax(0)
        slope, = torch.autograd.grad(outside.sum(), x)
        x = x.detach()
        allowed = torch.as_tensor(np.all(x.numpy() @ pair.C.T <= pair.d, axis=1))
        value, index = torch.where(allowed, outside.detach(), torch.inf).min(0)
        if value < depth:
            best, depth = x[index], float(value)
        x = (x - 0.02 * 0.95 ** step * (high - low) * slope.sign()).clamp(low, high)
    return best.numpy()


@_restores_global_config
def verify_relational_instance(onnx_arg, vnnlib_arg, category):
    """Verify an instance of two networks: the search of a counterexample,
    splits of the shared input box, then a joint reach over the coupled
    inputs.

    `onnx_arg` is the list `[(name, path), ...]`. Each file is the network
    that the property declares under that name. A list whose names are not
    the declared ones is an error, which `main` answers `unknown`.
    """
    t0 = time.time()
    named = ast.literal_eval(onnx_arg.strip())   # [('f', path), ('g', path)]
    # ONNX tuple paths are relative to the benchmark version dir, which is
    # two levels up from the vnnlib (<bench>/<ver>/vnnlib/<file>).
    base = os.path.dirname(os.path.dirname(os.path.abspath(vnnlib_arg)))
    models = {}
    tmps = []
    vnnlib_path, vnnlib_tmp = _maybe_decompress(vnnlib_arg)
    try:
        for name, rel in named:
            path, tmp = _maybe_decompress(_resolve_relational_onnx(base, rel))
            if tmp:
                tmps.append(path)
            models[name] = path
        spec = load_vnnlib(vnnlib_path, outward=False)
        if spec.get("format") != "relational":
            return _answer(RESULT_UNKNOWN, t0, [],
                           reason="a list of networks with a property of one network")

        n2v.set_parallel(False)
        n2v.set_lp_solver("highs")
        cfg = get_config(category, str(named), vnnlib_arg)
        networks = {name: load_onnx(path) for name, path in models.items()}
        stages = []

        def decide(method):
            """The outcome of one method of n2v.verify and the inputs of a
            counterexample, recorded as a stage."""
            decided = n2v.verify(networks, spec, methods=(method,), counterexample_box="input_type", seed=42)
            stages.extend({"method": stage.method, "outcome": stage.outcome,
                           "seconds": round(stage.seconds, 3), "note": stage.note}
                          for stage in decided.stages)
            return decided.verdict, None if decided.counterexample is None else decided.counterexample.x

        # Stage 1: random joint inputs that satisfy the coupling.
        verdict, x = decide(FalsifyConfig(n_samples=cfg.get("n_rand", 200)))
        order = [models[network["name"]] for network in spec["networks"]]
        if verdict == "SAT":
            witness = _relational_witness(order, spec, x, vnnlib_path)
            if witness is not None:
                return _answer(RESULT_SAT, t0, stages, witness)
            stages[-1].update(outcome="UNKNOWN", note="a counterexample that the replay did not accept")

        # Stage 2: both networks as one chain of Linear and ReLU layers over
        # their shared inputs, decided by splits of these.
        began, note = time.time(), "the shared input box is not proved"
        try:
            outcome, x = _split_pair(networks, order, spec)
            if outcome == "SAT":
                witness = _relational_witness(order, spec, x, vnnlib_path)
                outcome = "SAT" if witness is not None else "UNKNOWN"
        except Exception as e:  # noqa: BLE001
            logger.warning("error in the input splits: %s", e)
            outcome, note = "UNKNOWN", f"{type(e).__name__}: {e}"
        if outcome is not None:
            stages.append(_stage("input splits", outcome, began, {
                "SAT": "a counterexample", "UNSAT": "the shared input box is proved"}.get(outcome, note)))
        if outcome == "SAT":
            return _answer(RESULT_SAT, t0, stages, witness)
        if outcome == "UNSAT":
            return _answer(RESULT_UNSAT, t0, stages)

        # Stage 3: a joint reach set.
        verdict, _ = decide("approx")
        return _answer(RESULT_UNSAT if verdict == "UNSAT" else RESULT_UNKNOWN, t0, stages)
    finally:
        if vnnlib_tmp and os.path.exists(vnnlib_path):
            os.remove(vnnlib_path)
        for t in tmps:
            if os.path.exists(t):
                os.remove(t)


def _decided_in_time(work, timeout, what):
    """The result of `work()`, or `timeout` when it is not decided within
    `timeout` seconds.

    The alarm ends work that runs past the deadline. An alarm can be lost:
    raised inside native code, or caught by a broad handler of a library.
    So the clock is read again when the work returns, and a verdict that
    comes back after the deadline is not written. An error of the work is
    answered `unknown`.
    """
    started = time.monotonic()
    _arm_timeout(timeout)
    try:
        try:
            result = work()
        finally:
            _disarm_timeout()
    except _Timeout:
        # An alarm that came during the disarming above left the timer on.
        # The next one is a second away.
        _disarm_timeout()
        result = {"result": RESULT_TIMEOUT, "counterexample": None,
                  "reason": "the time limit ended the run"}
    except Exception as e:  # noqa: BLE001
        logger.error("%s error: %s", what, e)
        result = {"result": RESULT_UNKNOWN, "counterexample": None,
                  "reason": f"{type(e).__name__}: {e}"}
    if time.monotonic() - started > timeout and result["result"] != RESULT_TIMEOUT:
        result = {"result": RESULT_TIMEOUT, "counterexample": None,
                  "stages": result.get("stages", []),
                  "reason": f"{result['result']} came back after the time limit"}
    return result


def write_log(log_file, result, seconds):
    """Write the record of a run as JSON: the result, the seconds of the
    run, the method of the stage that decided it (empty when none did), one
    line of reason, and one row per stage that ran."""
    stages = result.get("stages") or []
    decided = result["result"] in (RESULT_SAT, RESULT_UNSAT) and bool(stages)
    reason = result.get("reason")
    if not reason:
        told = stages[-1:] if decided else stages
        reason = ", ".join(f"{stage['method']}: {stage['note'] or stage['outcome']}"
                           for stage in told)
    with open(log_file, "w") as f:
        json.dump({"result": result["result"], "seconds": round(seconds, 3),
                   "decided_by": stages[-1]["method"] if decided else "",
                   "reason": reason, "stages": stages}, f, indent=1)
        f.write("\n")


def main(started=None):
    """Verify the instance of the command line and write its result.

    `started` is the time on the monotonic clock at which the program began.
    With it the work stops a little before the limit, counted from there.
    Without it the clock starts now.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    args, log_file = deadline.arguments(sys.argv[1:])
    options = {}
    if "--runs-in-32-bits" in args:
        args.remove("--runs-in-32-bits")
        options["runs_in_32_bits"] = True
    if len(args) < 5:
        print("usage: vnncomp_runner.py CATEGORY ONNX VNNLIB RESULTS_FILE TIMEOUT "
              "[--log FILE] [--runs-in-32-bits]", file=sys.stderr)
        return 2

    category, onnx_arg, vnnlib_arg, results_file = args[:4]
    timeout = float(args[4])
    begin = time.monotonic() if started is None else started

    def left():
        return timeout if started is None else deadline.time_left(timeout, started)

    # Two-network relational instances: ONNX is a python list literal of
    # (role, path) tuples over a coupled joint input space. Tolerate a
    # stray surrounding quote in case the CSV cell reaches us unparsed.
    onnx_arg = onnx_arg.strip()
    if onnx_arg.startswith('"') and onnx_arg.endswith('"'):
        onnx_arg = onnx_arg[1:-1]
    if onnx_arg.strip().startswith("[") and options:
        result = _answer(RESULT_UNKNOWN, time.time(), [], reason=_NOT_IN_32_BITS)
    elif onnx_arg.strip().startswith("["):
        result = _decided_in_time(
            lambda: verify_relational_instance(onnx_arg, vnnlib_arg, category),
            left(), "relational verification")
    else:
        onnx_path, onnx_tmp = _maybe_decompress(onnx_arg)
        vnnlib_path, vnnlib_tmp = _maybe_decompress(vnnlib_arg)
        try:
            result = _decided_in_time(
                lambda: verify_instance(onnx_path, vnnlib_path, category, **options),
                left(), "verification")
        finally:
            if onnx_tmp and os.path.exists(onnx_path):
                os.remove(onnx_path)
            if vnnlib_tmp and os.path.exists(vnnlib_path):
                os.remove(vnnlib_path)

    write_result(results_file, result["result"], result.get("counterexample"))
    if log_file:
        write_log(log_file, result, time.monotonic() - begin)
    print(result["result"])
    if result["result"] == RESULT_SAT and result.get("counterexample"):
        print(result["counterexample"])
    return 0


def _leave(code):
    """End the process now, with its workers. A normal exit waits until every
    LP worker has finished the task it holds, which after a timeout can take
    longer than the instance had."""
    for worker in multiprocessing.active_children():
        worker.kill()
    deadline.leave(code)


if __name__ == "__main__":
    _leave(main(_STARTED))
