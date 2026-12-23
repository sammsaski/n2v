"""Independent check of a SAT witness: replay it on onnxruntime, then evaluate the spec text.

A witness is the text a verifier writes after ``sat``. This module decides whether it is a
counterexample without calling any n2v code. The inputs it names are cast to the model's own
input type and run through the ONNX file on onnxruntime's CPU provider. The assertions of the
VNN-LIB file are then evaluated, with no tolerance, on those inputs and on the replayed outputs.
The outputs the verifier wrote are ignored, as the VNN-COMP grader ignores them.

The assertions are evaluated under two rules, because the two can disagree at the end of an
input interval:

* **as written**: in real arithmetic, by the naive evaluator of ``tests/differential``. A
  float32 input that is the rounding of a bound can lie outside the interval as the file
  writes it.
* **at the model's type**: every number stays in the type the model holds it in, so a constant
  of the file is rounded to float32 before it is compared with a float32 value. This is how
  the VNN-COMP 2026 grader compares (NumPy 2 rounds a Python float to the type of the array it
  meets), and under it the float32 rounding of a bound counts as inside.

Both witness formats are read: the VNN-LIB 2.0 text format (per declared tensor a header
``name type [d0,d1,...]`` followed by one value per line) and the VNN-LIB 1.0 list
``((X_0 v) ... (Y_0 v))``.

The answer is one of three words with a note:

* ``yes``: the replayed point satisfies every assertion under at least one rule. The note is
  empty when both rules accept the point, and names the rule that rejects it otherwise;
* ``no``: the witness is malformed, or the replayed point satisfies the assertions under
  neither rule;
* ``unchecked``: this module cannot judge the witness (more than one network, a witness format
  that does not match the spec's version, a failed replay). It claims nothing.

Usage:
    python benchmarks/witness.py ONNX VNNLIB WITNESS
"""
import functools
import operator
import re
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:      # the evaluator lives in the test tree of the same checkout
    sys.path.insert(0, str(_REPO))
from tests.differential import naive_eval, point_agreement  # noqa: E402

YES, NO, UNCHECKED = "yes", "no", "unchecked"
ONLY_AT_MODEL_TYPE = ("holds only at the model's number type, as the VNN-COMP grader compares; "
                      "fails on the file's numbers as written")
ONLY_AS_WRITTEN = ("holds only on the file's numbers as written; fails at the model's number type, "
                   "as the VNN-COMP grader compares")

_HEADER = re.compile(r"^(\S+)\s+(\S+)\s+\[([^\]]*)\]$")
_DECLARATION = re.compile(r"\(declare-(input|output)\s+(\S+)\s+\S+\s*\[([^\]]*)\]")
_PAIR_1_0 = re.compile(r"\(\s*([XY])_(\d+)\s+([^\s()]+)\s*\)")
_ORT_DTYPES = {
    "tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(float16)": np.float16,
    "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8, "tensor(bool)": np.bool_,
}


class MalformedWitness(ValueError):
    """The witness text cannot be read, or does not match the tensors the spec declares."""


def _shape(text):
    return tuple(int(s) for s in text.replace(",", " ").split())


def parse_witness(text):
    """Read a witness in either format.

    Returns ``("2.0", blocks)`` with ``blocks`` a list of ``(name, shape, values)`` in file order,
    or ``("1.0", inputs)`` with ``inputs`` the list of the ``X_i`` values in index order. The
    ``Y_i`` entries of a 1.0 witness are dropped: outputs are always replayed.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise MalformedWitness("the witness is empty")
    if lines[0].startswith("("):
        entries = {int(i): value for kind, i, value in _PAIR_1_0.findall(text) if kind == "X"}
        if not entries or sorted(entries) != list(range(len(entries))):
            raise MalformedWitness("the X_i entries of the 1.0 witness are not numbered 0, 1, 2, ...")
        return "1.0", [_number(entries[i]) for i in range(len(entries))]
    blocks = []
    for line in lines:
        header = _HEADER.match(line)
        if header:
            blocks.append((header.group(1), _shape(header.group(3)), []))
        elif not blocks:
            raise MalformedWitness(f"expected a tensor header, found {line[:40]!r}")
        else:
            blocks[-1][2].append(_number(line))
    return "2.0", blocks


def _number(token):
    try:
        return float(token)
    except ValueError:
        raise MalformedWitness(f"not a number: {token[:40]!r}") from None


def _declared_inputs(spec_text, blocks):
    """The written values of every declared input tensor, in declaration order, as ``(shape, values)``.

    Follows the 2.0 witness format strictly, as the VNN-COMP grader does: one block per declared
    tensor, in declaration order, each with the declared shape and as many values as the shape holds.
    """
    declared = [(name, kind, _shape(shape)) for kind, name, shape in _DECLARATION.findall(spec_text)]
    if [name for name, _, _ in declared] != [name for name, _, _ in blocks]:
        raise MalformedWitness(f"the spec declares {[n for n, _, _ in declared]} and the witness "
                               f"writes {[n for n, _, _ in blocks]}")
    inputs = []
    for (name, kind, shape), (_, written_shape, values) in zip(declared, blocks):
        if written_shape != shape:
            raise MalformedWitness(f"{name} is declared with shape {list(shape)} and written with "
                                   f"{list(written_shape)}")
        if len(values) != int(np.prod(shape, dtype=np.int64)):
            raise MalformedWitness(f"{name} has {len(values)} values for the shape {list(shape)}")
        if kind == "input":
            inputs.append((shape, values))
    return inputs


def _replay(onnx_path, inputs):
    """Run the model on the written inputs, each cast to the model's input type.

    ``inputs`` is a list of ``(shape, values)`` in the model's input order; a shape of ``None`` means
    the model's own shape with every free dimension set to 1. Returns the inputs as the model
    received them and the outputs, each as a list of flat arrays in the model's own types.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    feeds = session.get_inputs()
    if len(feeds) != len(inputs):
        raise RuntimeError(f"the model has {len(feeds)} inputs and the witness writes {len(inputs)}")
    feed = {}
    for node, (shape, values) in zip(feeds, inputs):
        dtype = _ORT_DTYPES.get(node.type)
        if dtype is None:
            raise RuntimeError(f"no replay for a model input of type {node.type}")
        if shape is None:
            shape = tuple(d if isinstance(d, int) else 1 for d in node.shape)
        feed[node.name] = np.asarray(values, dtype=np.float64).reshape(shape).astype(dtype)
    outputs = session.run(None, feed)
    return [x.reshape(-1) for x in feed.values()], [np.asarray(y).reshape(-1) for y in outputs]


_COMPARISONS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt,
                "==": operator.eq, "!=": operator.ne}


def _value_at_type(node, values):
    """An arithmetic expression of the spec on NumPy scalars; a literal stays a Python float."""
    if isinstance(node, float):
        return node
    if isinstance(node, str):
        return values[node]
    op, args = node[0], [_value_at_type(a, values) for a in node[1:]]
    if op == "+":
        return functools.reduce(operator.add, args)
    if op == "-":
        return -args[0] if len(args) == 1 else functools.reduce(operator.sub, args)
    if op == "*":
        return functools.reduce(operator.mul, args)
    if op == "/":
        return args[0] / args[1]
    raise ValueError(f"unknown arithmetic operator {op!r}")


def _holds_at_type(node, values):
    """A formula of the spec with every value in the type the model holds it in.

    ``values`` maps an atom to a NumPy scalar. NumPy 2 rounds a Python float to the type of the
    NumPy scalar it meets, so ``X <= 0.3`` on a float32 ``X`` compares with the float32 rounding
    of 0.3, and sums and products of float32 values stay in float32. Same grammar as
    ``naive_eval``: ``and``, ``or``, and a comparison in prefix or infix form.
    """
    op = node[0]
    if op == "and":
        return all(_holds_at_type(c, values) for c in node[1:])
    if op == "or":
        return any(_holds_at_type(c, values) for c in node[1:])
    if op in _COMPARISONS:
        a, b = node[1], node[2]
    elif len(node) == 3 and node[1] in _COMPARISONS:
        op, a, b = node[1], node[0], node[2]
    else:
        raise ValueError(f"unknown formula {node!r}")
    return bool(_COMPARISONS[op](_value_at_type(a, values), _value_at_type(b, values)))


def check_witness(onnx_path, vnnlib_path, witness_text):
    """Decide whether ``witness_text`` is a counterexample of the instance. Returns ``(word, note)``."""
    onnx_path = str(onnx_path)
    if onnx_path.lstrip().startswith("["):
        return UNCHECKED, "more than one network"
    with open(vnnlib_path) as f:
        spec_text = f.read()
    if spec_text.count("(declare-network") > 1:
        return UNCHECKED, "more than one network"
    try:
        version, content = parse_witness(witness_text)
        has_declarations = bool(_DECLARATION.search(spec_text))
        if version == "1.0" and has_declarations:
            return UNCHECKED, "a 1.0 witness for a 2.0 spec"
        if version == "2.0" and not has_declarations:
            return UNCHECKED, "a 2.0 witness for a 1.0 spec"
        inputs = _declared_inputs(spec_text, content) if version == "2.0" else [(None, content)]
    except MalformedWitness as e:
        return NO, f"malformed witness: {e}"
    if np.lib.NumpyVersion(np.__version__) < "2.0.0":
        return UNCHECKED, "the comparison at the model's type needs NumPy 2"
    try:
        xs, ys = _replay(onnx_path, inputs)
    except Exception as e:  # noqa: BLE001 - a failed replay is reported, never judged
        return UNCHECKED, f"replay failed: {type(e).__name__}: {str(e)[:200]}"
    if version == "1.0":    # the 1.0 grader multiplies its float64 rows by the outputs
        ys = [y.astype(np.float64) for y in ys]
    try:
        spec = naive_eval.NaiveSpec(spec_text)
        atoms = point_agreement.atom_index_map(spec_text, atoms=spec.variable_atoms())
        x, y = _joined(xs), _joined(ys)
        at_type = {atom: (x if kind == "in" else y)[i] for atom, (kind, i) in atoms.items()}
        as_written = {atom: float(value) for atom, value in at_type.items()}
        holds_as_written = spec.satisfied(as_written)
        holds_at_type = all(_holds_at_type(a, at_type) for a in spec.asserts)
    except Exception as e:  # noqa: BLE001 - a spec the evaluator cannot read is reported, never judged
        return UNCHECKED, f"evaluation failed: {type(e).__name__}: {str(e)[:200]}"
    if holds_as_written and holds_at_type:
        return YES, ""
    if holds_at_type:
        return YES, ONLY_AT_MODEL_TYPE
    if holds_as_written:
        return YES, ONLY_AS_WRITTEN
    return NO, "the assertions do not hold on the onnxruntime replay of the written input"


def _joined(arrays):
    """The scalars of several flat arrays in order, each keeping its own NumPy type."""
    return [value for array in arrays for value in array]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        sys.exit(__doc__)
    onnx_path, vnnlib_path, witness_path = argv
    with open(witness_path) as f:
        word, note = check_witness(onnx_path, vnnlib_path, f.read())
    print(f"{word} {note}".strip())


if __name__ == "__main__":
    main()
