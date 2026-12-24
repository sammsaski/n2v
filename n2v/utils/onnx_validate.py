"""Re-validate a falsification counterexample on the RAW ONNX via onnxruntime.

VNN-COMP 2026 grades a ``sat`` witness by replaying the witness *input* through
the ORIGINAL ONNX model in onnxruntime (the tool's competition CPU; solver
output values are ignored) and checking that the input satisfies the VNN-LIB
input bounds at **zero tolerance** and the replayed output satisfies the output
constraints with **output tolerance 0** (vnncomp2026 issue #2). n2v finds
counterexamples on the onnx2torch-CONVERTED model, so a converted-vs-raw
divergence (lossy/shimmed op conversion) could produce a witness the grader
rejects — scored *incorrect* (a catastrophic −150).

This module re-runs the witness input on the raw ONNX and reports whether it
genuinely lands in the unsafe region. The caller should emit the returned ORT
output as the witness ``Y`` so the grader's reproduction check passes by
construction. Conservative by design: any error or non-violation means "not a
sound counterexample", so the caller downgrades ``sat`` → ``unknown`` (0 points)
rather than emit a witness that would score −150.
"""

from fractions import Fraction
from typing import List

import numpy as np
import onnxruntime as ort

from n2v.sets.halfspace import HalfSpace
from n2v.specs.types import in_unsafe_region
from n2v.utils.vnnlib2 import evaluate_nonlinear

# The numpy type of each floating input type an ONNX model can declare.
_INPUT_TYPES = {'tensor(float)': np.float32, 'tensor(double)': np.float64,
                'tensor(float16)': np.float16}


def _concrete_input_shape(inp) -> list:
    """Declared ONNX input shape with dynamic/symbolic/batch dims coerced to 1."""
    return [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]


def _input_type(inp) -> type:
    """The numpy type of the input the ONNX model declares; the replay feeds
    the witness in that type, as the grader does."""
    if inp.type not in _INPUT_TYPES:
        raise ValueError(f"ONNX input {inp.name!r} has type {inp.type}; a replay feeds "
                         f"{sorted(_INPUT_TYPES)}")
    return _INPUT_TYPES[inp.type]


def onnx_forward(onnx_path: str, x_flat) -> np.ndarray:
    """Run `x_flat` (flat, in ONNX input-variable order over every input
    tensor) through the raw ONNX in onnxruntime and return the flat output
    as float64.

    For a single replay. For many forwards over one model (a sampling
    search), build the session once with `make_onnx_forward`."""
    return make_onnx_forward(onnx_path)(np.asarray(x_flat, dtype=np.float64).reshape(1, -1))[0]


def make_onnx_forward(onnx_path: str):
    """Build a reusable batched onnxruntime forward over one model, backed by
    a single CPU `InferenceSession` (the backend VNN-COMP 2026 replays
    against).

    The returned callable maps `X` of shape `(N, d)` (each row a flat input
    in ONNX input-variable order, concatenated across all input tensors) to
    the `(N, out)` float64 array of the flat outputs. A 1-D `(d,)` input is
    one row. Each input tensor is fed its slice in the type the file
    declares, and the callable's attribute `input_type` is that numpy type.
    When the model's batch dim is dynamic the whole batch runs in one
    `sess.run` call, otherwise the rows run one by one on the one session.

    Raises:
        ValueError: The file has several output tensors (a property's rows
            index one output, and nothing binds its names to the file's),
            its inputs are of different types, or of a type that is no
            float64, float32 or float16.
    """
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    inps = sess.get_inputs()
    outputs = [o.name for o in sess.get_outputs()]
    if len(outputs) != 1:
        raise ValueError(f"{onnx_path} has the output tensors {outputs}, a replay reads a file "
                         f"with one output tensor")
    shapes = [_concrete_input_shape(i) for i in inps]
    sizes = [int(np.prod(s)) for s in shapes]
    names = [i.name for i in inps]
    types = [_input_type(i) for i in inps]
    if len(set(types)) != 1:
        raise ValueError(f"the inputs of {onnx_path} are of the types "
                         f"{[t.__name__ for t in types]}, a replay reads a file with one input type")
    # True batching is available only for a single input whose leading dim is
    # dynamic (not a fixed positive int).
    can_batch = (len(inps) == 1 and len(inps[0].shape) >= 1
                 and not (isinstance(inps[0].shape[0], int) and inps[0].shape[0] > 0))

    def _row(xrow):
        feeds, off = {}, 0
        for nm, s, sz in zip(names, shapes, sizes):
            feeds[nm] = xrow[off:off + sz].astype(types[0]).reshape(s)
            off += sz
        return np.asarray(sess.run(None, feeds)[0], dtype=np.float64).ravel()

    def forward(X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        N = X.shape[0]
        if can_batch and N > 1:
            batched = X.astype(types[0]).reshape([N] + shapes[0][1:])
            out = sess.run(None, {names[0]: batched})[0]
            return np.asarray(out, dtype=np.float64).reshape(N, -1)
        return np.stack([_row(X[i]) for i in range(N)], axis=0)

    forward.input_type = types[0]
    return forward


def _holds_exactly(y: np.ndarray, groups: List[List[HalfSpace]]) -> bool:
    """Whether the finite output `y` lies in the unsafe set `groups` in exact
    arithmetic. `in_unsafe_region` rounds the product of a row with `y`, and a
    row can hold by that rounding alone."""
    def row(g, bound, strict):
        value = sum((Fraction(float(g[i])) * Fraction(float(y[i])) for i in np.flatnonzero(g)), Fraction(0))
        return value < Fraction(float(bound)) if strict else value <= Fraction(float(bound))

    # The test in float64 comes first, because it is fast and most half-spaces fail it.
    return all(any(hs.contains(y) and all(map(row, hs.G, hs.g[:, 0], hs.strict)) for hs in group)
               for group in groups)


def check_witness(forward, x, lb, ub, groups=None, *, assertions=None,
                  input_type: type = np.float32, box: str = 'as_written'):
    """The one test that accepts a counterexample.

    The candidate is clipped into the box, written in the network's input
    type and replayed once by `forward`, which runs the network as it was
    given. It is accepted when the point that was fed lies in the box, the
    output is finite and lies in the unsafe set at tolerance 0 (strict
    rows strictly), and the kept assertions hold. The rows of the unsafe set
    are compared in exact arithmetic.

    Args:
        forward: Maps the flat input, in the input type, to the output.
        x: The candidate, of any shape with the box's count of entries.
        lb: The lower bounds of the input box as the property states them.
        ub: The upper bounds.
        groups: The unsafe set as `unsafe_groups` returns it. None for a
            property that is stated by its assertions alone.
        assertions: The reader's result where it kept the assertions of
            the property text (a strict comparison, arithmetic). They are
            evaluated at the fed point and its output in float64, and in
            float32 too for a network whose input is not float64.
        input_type: The numpy type of the network's input.
        box: 'as_written': the fed point must lie in [lb, ub], and a
            coordinate that the rounding to the input type takes out of
            the box is moved one step of that type back in. 'input_type':
            the bounds are rounded to the input type before the
            comparison, which is how the VNN-COMP 2026 checker compares
            them.

    Returns:
        `(x, y)` as flat float64 arrays for an accepted candidate, None
        otherwise. `x` is a point of [lb, ub] whose rounding to the input
        type is the point that was fed: the fed point itself under
        'as_written', the clipped candidate under 'input_type'. `y` is
        the output at the fed point.

    Raises:
        ValueError: Neither `groups` nor `assertions` is given, the
            candidate has another count of entries than the box, or `box`
            is another word.
    """
    if box not in ('as_written', 'input_type'):
        raise ValueError(f"box must be 'as_written' or 'input_type', got {box!r}")
    if groups is None and assertions is None:
        raise ValueError("check_witness needs groups or assertions to test the output against")
    lb = np.asarray(lb, dtype=np.float64).reshape(-1)
    ub = np.asarray(ub, dtype=np.float64).reshape(-1)
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if not x.size == lb.size == ub.size:
        raise ValueError(f"the candidate has {x.size} entries, the box has {lb.size} and {ub.size}")
    with np.errstate(invalid='ignore', over='ignore'):
        x = np.clip(x, lb, ub)
        fed = x.astype(input_type)
        if box == 'as_written':
            low, high = fed < lb, fed > ub
            fed[low] = np.nextafter(fed[low], input_type(np.inf))
            fed[high] = np.nextafter(fed[high], input_type(-np.inf))
            inside = (fed >= lb) & (fed <= ub)
        else:
            inside = (fed >= lb.astype(input_type)) & (fed <= ub.astype(input_type))
    if not np.all(inside):
        return None       # a NaN, or no value of the input type inside the box
    y = np.asarray(forward(fed), dtype=np.float64).reshape(-1)
    if box == 'as_written':
        x = fed.astype(np.float64)
    if not np.all(np.isfinite(y)):
        return None
    if groups is not None and not (in_unsafe_region(y, groups) and _holds_exactly(y, groups)):
        return None
    if assertions is not None:
        if not evaluate_nonlinear(assertions, x, y):
            return None
        if input_type is not np.float64 and not evaluate_nonlinear(assertions, x, y, dtype=np.float32):
            return None
    return x, y
