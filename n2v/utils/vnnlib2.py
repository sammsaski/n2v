"""The reader of VNN-LIB property files, versions 1.0 and 2.0.

A property file is a sequence of statements written as s-expressions.
Version 1.0 declares each input and each output as a constant::

    (declare-const X_0 Real)
    (declare-const Y_0 Real)
    (assert (<= X_0 0.68))
    (assert (>= Y_0 Y_1))

Version 2.0 declares tensors inside a network and names an entry by its
index::

    (vnnlib-version <2.0>)
    (declare-network N
        (declare-input  X float32 [1, 1, 1, 5])
        (declare-output Y float32 [1, 5])
    )
    (assert (<= X[0,0,0,0] 0.68))
    (assert (or (<= Y[0,0] Y[0,1]) (<= Y[0,0] Y[0,2])))

Both versions are read by the same code. The declarations give each name
its place among the inputs or the outputs, and from there on the two
versions do not differ.

A version 2.0 network may declare several inputs and outputs, and the value
of a node inside it by the node's name in the ONNX file::

    (declare-hidden H float32 [1, 64] "relu_out")

All of these are places in one input vector and one output vector: the
declared outputs, then the hidden nodes. A comparison over several inputs, or
over inputs and outputs, is a row over the output vector as well, which then
ends with a copy of the inputs. The result says so under 'tensors', and
`n2v.utils.onnx_tensors.join_tensors` gives a network that output.

Meaning. The conjunction of all asserts describes the unsafe pairs: an
input x with the output y of the network is a counterexample exactly when
every assert holds. An assert is classified by the names it mentions,
wherever it stands in the file. The result of a linear property is a list
of pairs. Each pair is an input box with the unsafe set that belongs to
it, as a conjunction of groups, where a group is one HalfSpace or a list
of HalfSpaces of which one must hold.

Numbers. A decimal that is compared with one name is stored as the nearest
float64, which is what a network can be fed and what a counterexample is
searched with. Every other stored number, a bound or a right-hand side that
arithmetic produced, is computed in exact fractions and rounded outward.

The nearest float64 can cut off a point that the text accepts: with
`X0 == 0.401` and `X1 == 0.413` it finds no `X0 - X1 <= -0.012`. A proof
needs a set that holds every such point. Where a name is a real number (the
type `real` of version 2.0, every name of version 1.0) and a decimal of the
text is no float64 number, the reader therefore gives the property a second
time under the key `'outward'`, with those decimals rounded outward too. A
name of a floating-point type keeps the nearest number.

Three kinds of property are told apart by what the text holds, never by
the wording of an error: a linear property of one network, a property with
a product of names, a division by a name or `!=` on an output (kept as
expression trees), and a property over several networks.

Whatever the reader cannot state is refused with VNNLibParseError, a
ValueError.
"""

import math
import re
from decimal import Decimal
from fractions import Fraction
from itertools import product
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from n2v.errors import SpecError
from n2v.sets.halfspace import HalfSpace

# From this length on, a text is read in larger pieces: its statements, and an assert of one `or` of `and`s of
# plain comparisons.
_TABLE_FROM = 100_000

_COMPARE = {"<=", "<", ">=", ">", "==", "!="}
_ARITH = {"+", "-", "*", "/"}

# The most alternatives that a product may give: an `and` of several `or`s
# inside one assert, or several asserts with alternatives over inputs. One
# `or` is as long as the text states it.
_LIMIT = 20000

_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\Z")
_INDEXED = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\[([^\]]*)\]\Z")
_V1_NAME = re.compile(r"([XY])_(\d+)\Z")
_SHAPE = re.compile(r"\[(\d+(?:,\d+)*)?\]\Z")
_PAREN = re.compile(r"[()]")
_HEAD = re.compile(r"\(\s*([^\s()]+)")


class VNNLibParseError(SpecError):
    """A property text that the reader cannot state."""


class _OutsideLinear(VNNLibParseError):
    """The text is no linear property: it multiplies two names, divides by a
    name or states `!=` on an output. The entry reads it as expression
    trees then."""


# ---------------------------------------------------------------------------
# Text to statements
# ---------------------------------------------------------------------------

def _strip_comments(text: str) -> str:
    """The text without its `;` comments, as one line."""
    return " ".join(line.split(";", 1)[0] for line in text.splitlines())


def _outer_parentheses(text: str):
    """The places of the parentheses that open or close a statement. All parentheses if the text is short, or if
    they do not match, which the caller then reports."""
    if len(text) >= _TABLE_FROM and text.isascii():
        letters = np.frombuffer(text.encode(), dtype=np.uint8)
        places = np.flatnonzero((letters == ord("(")) | (letters == ord(")")))
        opens = letters[places] == ord("(")
        depth = np.cumsum(np.where(opens, 1, -1))
        if len(depth) and depth.min() == 0 and depth[-1] == 0:
            return places[depth == opens].tolist()
    return (match.start() for match in _PAREN.finditer(text))


def _statements(text: str) -> List[Tuple[str, int, int]]:
    """The top-level statements of a text without comments, each as its
    first word and the span it covers. Text outside a statement and
    parentheses that do not match are refused."""
    spans = []
    depth, start, last = 0, 0, 0
    for position in _outer_parentheses(text):
        if text[position] == "(":
            if depth == 0:
                if text[last:position].strip():
                    raise VNNLibParseError(
                        f"text outside a statement: "
                        f"{text[last:position].strip()[:40]!r}")
                start = position
            depth += 1
        else:
            depth -= 1
            if depth < 0:
                raise VNNLibParseError(
                    "a closing parenthesis without an opening one")
            if depth == 0:
                head = _HEAD.match(text, start)
                spans.append((head.group(1) if head else "", start,
                              position + 1))
                last = position + 1
    if depth:
        raise VNNLibParseError(
            f"the text ends inside a statement: {text[start:start + 40]!r}")
    if text[last:].strip():
        raise VNNLibParseError(
            f"text outside a statement: {text[last:].strip()[:40]!r}")
    return spans


def _read(sexpr: str):
    """One balanced s-expression as nested lists of words."""
    tokens = sexpr.replace("(", " ( ").replace(")", " ) ").split()
    position = 0

    def read_from():
        nonlocal position
        token = tokens[position]
        position += 1
        if token != "(":
            return token
        items = []
        while tokens[position] != ")":
            items.append(read_from())
        position += 1
        return items

    return read_from()


def _formulas(text: str, spans, translate=None) -> List:
    """The formula of every assert, in the order of the text."""
    formulas = []
    for head, start, end in spans:
        if head != "assert":
            continue
        sexpr = text[start:end]
        table = _table(sexpr) if len(sexpr) >= _TABLE_FROM else None
        if table is not None:
            formulas.append(table)
            continue
        if translate:
            for old, new in translate:
                if old in sexpr:
                    sexpr = re.sub(r"(?<=[\s(])" + re.escape(old)
                                   + r"(?=[\s()])", new, sexpr)
        tree = _read(sexpr)
        if len(tree) != 2:
            raise VNNLibParseError(
                f"an assert holds one formula, this one holds "
                f"{len(tree) - 1}: {sexpr[:60]!r}")
        formulas.append(tree[1])
    return formulas


_CELL = re.compile(r"\(\s*([<>]=)\s+([A-Za-z_][A-Za-z0-9_]*(?:\[[0-9,]+\])?)\s+"
                   r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\)", re.ASCII)
_TABLE = re.compile(r"\(\s*assert\s*\(\s*or\s*(?:\(\s*and\s*(?:@\s*)+\)\s*)+\)\s*\)", re.ASCII)


class _Table(NamedTuple):
    """`(assert (or (and C ... C) ... (and C ... C)))` with comparisons C of one name with one number. A list of
    regions has a million of them, and one expression tree for each takes many seconds."""
    text: str
    ops: List[str]
    names: List[str]
    numbers: List[str]
    counts: List[int]                      # the comparisons in each `and`

    def alternatives(self, names: "_Names"):
        """What `_lower_linear` keeps of each `and`, its bounds and its output rows, and the kinds of the names.
        None if a name or a number needs the reader of single comparisons, which has the words for it."""
        places = {name: names.place(name) for name in dict.fromkeys(self.names)}
        values = np.array([float(number) for number in self.numbers]) + 0.0
        if None in places.values() or np.isinf(values).any():
            return None
        inside = np.array([places[name][0] == "in" for name in self.names])
        index = np.array([places[name][1] for name in self.names])
        upper = np.array([op == "<=" for op in self.ops])
        real = {name: names.is_real(place) for name, place in places.items()}
        _read_outward(values, self.numbers, [real[name] for name in self.names], upper, names)
        ends = np.cumsum(self.counts)
        rows: List[List[Row]] = [[] for _ in ends]
        for j, row in zip(np.flatnonzero(~inside), np.searchsorted(ends, np.flatnonzero(~inside), side="right")):
            sign = 1.0 if upper[j] else -1.0
            rows[row].append(({int(index[j]): sign}, float(sign * values[j] + 0.0), False))
        cuts = np.concatenate([[0], np.cumsum(inside)[ends - 1]])
        index, upper, values = index[inside], upper[inside], values[inside]
        bounds = [_Bounds(index[a:b], upper[a:b], values[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
        return list(zip(bounds, rows)), {kind for kind, _ in places.values()}


class _Bounds(NamedTuple):
    """Bounds of inputs as arrays."""
    index: np.ndarray
    upper: np.ndarray
    value: np.ndarray


def _table(sexpr: str) -> Optional[_Table]:
    """The assert as a table, None if it has another form."""
    if "@" in sexpr:
        return None
    parts = _CELL.split(sexpr)
    frame = "@".join(parts[0::4])
    if not _TABLE.fullmatch(frame):
        return None
    counts = [run.count("@") for run in re.findall(r"@[@\s]*", frame)]
    return _Table(sexpr, parts[1::4], parts[2::4], parts[3::4], counts)


def _trees(formulas: List) -> List:
    """The formulas, with every table as an expression tree."""
    return [_read(formula.text)[1] if isinstance(formula, _Table) else formula for formula in formulas]


# ---------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------

def _flat_size(shape: Tuple[int, ...]) -> int:
    size = 1
    for d in shape:
        size *= d
    return size


class _Names:
    """The declared names of a property: each is an input or an output with
    its place in the flat vector of its kind.

    A version 2.0 network may declare several input or output tensors. They
    share one index space per kind, in the order of their declaration and
    row-major inside each tensor."""

    def __init__(self, inputs=(), outputs=(), constants=None, hidden=()):
        # inputs, outputs: (name, type, shape) in the order of declaration.
        # hidden: the same, with the node's name in the ONNX file. Its places
        # are those of outputs, after the declared outputs.
        self._tensors: Dict[str, Tuple[str, int, Tuple[int, ...]]] = {}
        self._constants: Dict[str, Tuple[str, int]] = dict(constants or {})
        self.input_tensors: List[Dict] = []
        self.output_tensors: List[Dict] = []
        self.hidden_tensors: List[Dict] = []
        sizes = {"in": 0, "out": 0}
        for kind, declared, tensors in (("in", inputs, self.input_tensors),
                                        ("out", outputs, self.output_tensors),
                                        ("out", hidden, self.hidden_tensors)):
            for name, dtype, shape, *node in declared:
                if name in self._tensors:
                    raise VNNLibParseError(
                        f"the name {name!r} is declared twice")
                size = _flat_size(shape)
                self._tensors[name] = (kind, sizes[kind], shape)
                tensors.append({"name": name, "shape": shape, "dtype": dtype,
                                "offset": sizes[kind], "size": size})
                if node:
                    tensors[-1]["node"] = node[0]
                sizes[kind] += size
        for kind, _ in self._constants.values():
            sizes[kind] += 1
        self._hidden_size = sum(tensor["size"] for tensor in self.hidden_tensors)
        self.in_size = sizes["in"]
        self.out_size = sizes["out"]
        # Per kind and place: is the name a real number? A version 1.0 text
        # declares every name as Real.
        self._real: Dict[str, List[bool]] = {}
        for kind, tensors in (("in", self.input_tensors),
                              ("out", self.output_tensors + self.hidden_tensors)):
            self._real[kind] = [True] * sizes[kind] if constants else [
                t["dtype"] == "real" for t in tensors for _ in range(t["size"])]
        self.outward = False     # read the decimals of real names outward
        self.rounded = False     # a decimal of a real name was no float64 number

    def is_real(self, place: Tuple[str, int]) -> bool:
        return self._real[place[0]][place[1]]

    def any_real(self) -> bool:
        return any(any(flags) for flags in self._real.values())

    def tensors(self, inputs_read: bool = False) -> Optional[Dict]:
        """What a network has to give besides one output for one input: its
        declared tensors, and whether its inputs follow its outputs. None
        for a property that needs no more."""
        if not (inputs_read or self.hidden_tensors or len(self.input_tensors) > 1
                or len(self.output_tensors) > 1):
            return None
        return {"inputs": self.input_tensors, "outputs": self.output_tensors,
                "hidden": self.hidden_tensors, "inputs_read": inputs_read,
                "output_size": self.out_size - self._hidden_size}

    def is_var(self, atom) -> bool:
        return self.place(atom) is not None

    def place(self, atom) -> Optional[Tuple[str, int]]:
        """('in' or 'out', flat index) of a declared name, None for a word
        that is no name. A name with an index outside its declaration is
        refused."""
        if not isinstance(atom, str):
            return None
        if atom in self._constants:
            return self._constants[atom]
        if atom in self._tensors:
            kind, offset, shape = self._tensors[atom]
            if _flat_size(shape) != 1:
                raise VNNLibParseError(
                    f"{atom!r} names a tensor of shape {list(shape)} "
                    f"without an index")
            return kind, offset
        match = _INDEXED.match(atom)
        if not match:
            return None
        name, index_text = match.groups()
        if name not in self._tensors:
            raise VNNLibParseError(f"{atom!r} names no declared tensor")
        kind, offset, shape = self._tensors[name]
        parts = index_text.split(",") if index_text.strip() else []
        if not all(p.strip().isdigit() for p in parts):
            raise VNNLibParseError(f"{atom!r} has an index that is no "
                                   f"list of numbers")
        index = tuple(int(p) for p in parts)
        if len(index) != len(shape):
            raise VNNLibParseError(
                f"{atom!r} has {len(index)} indices, the declared shape "
                f"{list(shape)} has {len(shape)}")
        flat = 0
        for i, d in zip(index, shape):
            if i >= d:
                raise VNNLibParseError(
                    f"{atom!r} lies outside the declared shape {list(shape)}")
            flat = flat * d + i
        return kind, offset + flat


def _tensor_declaration(item) -> Tuple[str, str, Tuple[int, ...]]:
    """(name, type, shape) of one `declare-input` or `declare-output`."""
    if len(item) < 4 or not all(isinstance(word, str) for word in item):
        raise VNNLibParseError(
            f"a tensor declaration holds a name, a type and a shape: {item!r}")
    shape = _SHAPE.match("".join(item[3:]))
    if not shape:
        raise VNNLibParseError(
            f"the shape of {item[1]!r} is no list of numbers: "
            f"{' '.join(item[3:])!r}")
    dims = tuple(int(d) for d in shape.group(1).split(",")) \
        if shape.group(1) else ()
    if 0 in dims:
        raise VNNLibParseError(
            f"the shape of {item[1]!r} has an axis of length 0")
    return item[1], item[2], dims


def _hidden_declaration(item) -> Tuple[str, str, Tuple[int, ...], str]:
    """(name, type, shape, node) of one `declare-hidden`, whose last word is
    the name in the ONNX file, in quotes."""
    node = item[-1] if len(item) > 4 and isinstance(item[-1], str) else ""
    if len(node) < 3 or node[0] != '"' or node[-1] != '"':
        raise VNNLibParseError(
            f"the declaration of a hidden node ends with its name in the ONNX "
            f"file, in quotes: {item!r}")
    return (*_tensor_declaration(item[:-1]), node[1:-1])


def _network_declarations(text: str, spans):
    """The names of a version 2.0 text and its networks, each with its name,
    its declared relation to another network and its places in the joint
    input and output vectors."""
    inputs, outputs, hidden, networks = [], [], [], []
    for head, start, end in spans:
        if head != "declare-network":
            continue
        tree = _read(text[start:end])
        if len(tree) < 2 or not isinstance(tree[1], str):
            raise VNNLibParseError("a network declaration without a name")
        own_inputs, own_outputs, relation = [], [], None
        for item in tree[2:]:
            word = item[0] if isinstance(item, list) and item else None
            if word == "declare-input":
                own_inputs.append(_tensor_declaration(item))
            elif word == "declare-output":
                own_outputs.append(_tensor_declaration(item))
            elif word == "declare-hidden":
                hidden.append(_hidden_declaration(item))
            elif word in ("equal-to", "isomorphic-to") and len(item) == 2:
                relation = (word, item[1])
            else:
                raise VNNLibParseError(
                    f"network {tree[1]!r} holds a declaration the reader "
                    f"does not know: {item!r}")
        if not own_inputs or not own_outputs:
            raise VNNLibParseError(
                f"network {tree[1]!r} declares no input or no output")
        networks.append({
            "name": tree[1],
            "relation": relation,
            "input_offset": sum(_flat_size(s) for _, _, s in inputs),
            "input_size": sum(_flat_size(s) for _, _, s in own_inputs),
            "output_offset": sum(_flat_size(s) for _, _, s in outputs),
            "output_size": sum(_flat_size(s) for _, _, s in own_outputs),
        })
        inputs.extend(own_inputs)
        outputs.extend(own_outputs)
    if not networks:
        raise VNNLibParseError("the text declares no network")
    if len({n["name"] for n in networks}) != len(networks):
        raise VNNLibParseError("two networks are declared under one name")
    if hidden and len(networks) > 1:
        raise VNNLibParseError(
            "a hidden node is not supported in a property of several networks")
    return _Names(inputs, outputs, hidden=hidden), networks


def _constant_declarations(text: str, spans) -> _Names:
    """The names of a version 1.0 text: `X_i` is input i and `Y_j` is
    output j. The declared numbers of each kind are 0 to n - 1, in any
    order."""
    places: Dict[str, Tuple[str, int]] = {}
    for head, start, end in spans:
        if head != "declare-const":
            continue
        tree = _read(text[start:end])
        match = _V1_NAME.match(tree[1]) if (
            len(tree) == 3 and isinstance(tree[1], str)) else None
        if not match:
            raise VNNLibParseError(
                f"a declaration names X_i or Y_j with its type: "
                f"{text[start:end]!r}")
        if tree[1] in places:
            raise VNNLibParseError(f"the name {tree[1]!r} is declared twice")
        places[tree[1]] = ("in" if match.group(1) == "X" else "out",
                           int(match.group(2)))
    for kind, letter in (("in", "X"), ("out", "Y")):
        numbers = sorted(i for k, i in places.values() if k == kind)
        if not numbers:
            raise VNNLibParseError(f"the text declares no {letter}_0")
        if numbers != list(range(len(numbers))):
            raise VNNLibParseError(
                f"the declared {letter} names are not {letter}_0 to "
                f"{letter}_{len(numbers) - 1}")
    return _Names(constants=places)


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def _number(atom) -> float:
    """The float64 nearest to a decimal of the text."""
    if not isinstance(atom, str) or not _NUMBER.match(atom):
        raise VNNLibParseError(
            f"{atom!r} is neither a declared name nor a number")
    value = float(atom)
    if math.isinf(value):
        raise VNNLibParseError(f"the number {atom!r} is too large")
    return value


def _exact(atom) -> Fraction:
    """A decimal of the text as the fraction it states."""
    _number(atom)
    return Fraction(atom)


def _up(value) -> float:
    """The smallest float64 that is not below `value`."""
    try:
        nearest = float(value)
    except OverflowError:
        raise VNNLibParseError("a number of the text is too large") from None
    if Fraction(nearest) < value:
        nearest = math.nextafter(nearest, math.inf)
    return nearest + 0.0


def _down(value) -> float:
    """The largest float64 that is not above `value`."""
    return -_up(-value) + 0.0


def _holds_rounded(formula) -> bool:
    """Does a formula hold a decimal that is no float64 number?"""
    if isinstance(formula, list):
        return any(_holds_rounded(part) for part in formula)
    return bool(_NUMBER.match(formula)) \
        and Fraction(formula) != float(formula)


def _read_outward(values: np.ndarray, texts, real, upper, names: "_Names") -> None:
    """What `_with_number` does for one number, for many: `values` are the
    float64 numbers of the decimals `texts`, each an upper or a lower limit of
    a name. When the property is read outward, a limit of a real name that is
    no float64 number moves up or down to the next one, in place. In the first
    reading, `names.rounded` says that there is such a limit."""
    for row, (value, text) in enumerate(zip(values.tolist(), texts)):
        if not real[row]:
            continue
        exact = Decimal(text)                 # comparisons with a float are exact
        if value == exact:
            continue
        if not names.outward:
            names.rounded = True
            return
        if upper[row] and value < exact:
            values[row] = math.nextafter(value, math.inf) + 0.0
        elif not upper[row] and value > exact:
            values[row] = math.nextafter(value, -math.inf) + 0.0


def _is_float(value) -> bool:
    """Is `value` a float64 number?"""
    try:
        return Fraction(float(value)) == value
    except OverflowError:
        return False


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------

class _Comparison(NamedTuple):
    """`sum(coeffs[v] * v)  op  rhs` over declared names.

    `literal` says that the text compares one name with one number or with
    one other name, and that the numbers are floats as the text states them
    (the decimal as its nearest float64). Otherwise they are exact
    fractions, which are stored rounded outward. `kinds` holds 'in', 'out'
    or both: the kinds of the names with a coefficient, or of the names of
    the text when they cancel."""
    op: str
    coeffs: Dict[Tuple[str, int], object]
    rhs: object
    literal: bool
    kinds: frozenset

    def holds_without_names(self) -> bool:
        """The closed comparison `0 op rhs`, for coefficients that cancel."""
        if self.op in ("<=", "<"):
            return 0 <= self.rhs
        if self.op in (">=", ">"):
            return 0 >= self.rhs
        return (self.rhs == 0) == (self.op == "==")


_FLIPPED = {"<=": ">=", "<": ">", ">=": "<=", ">": "<", "==": "==", "!=": "!="}


def _affine(node, names: _Names):
    """An arithmetic term as exact coefficients and an exact constant. A
    product of two names and a division by a name are no linear terms."""
    if isinstance(node, str):
        place = names.place(node)
        if place is not None:
            return {place: Fraction(1)}, Fraction(0)
        return {}, _exact(node)
    if not node or not isinstance(node[0], str) or node[0] not in _ARITH:
        raise VNNLibParseError(f"no arithmetic term: {node!r}")
    op, terms = node[0], [_affine(arg, names) for arg in node[1:]]
    if not terms or (op == "/" and len(terms) < 2):
        raise VNNLibParseError(f"{op!r} with too few operands: {node!r}")
    coeffs, const = dict(terms[0][0]), terms[0][1]
    if op == "-" and len(terms) == 1:
        return {k: -v for k, v in coeffs.items()}, -const
    for other, other_const in terms[1:]:
        if op in "+-":
            sign = 1 if op == "+" else -1
            for k, v in other.items():
                coeffs[k] = coeffs.get(k, 0) + sign * v
            const += sign * other_const
        elif op == "*":
            if coeffs and other:
                raise _OutsideLinear("a product of two names")
            if other:
                coeffs, const, other_const = other, other_const, const
            coeffs = {k: v * other_const for k, v in coeffs.items()}
            const *= other_const
        else:
            if other:
                raise _OutsideLinear("a division by a name")
            if other_const == 0:
                raise VNNLibParseError(f"a division by zero: {node!r}")
            coeffs = {k: v / other_const for k, v in coeffs.items()}
            const /= other_const
    return coeffs, const


def _with_number(op: str, place: Tuple[str, int], atom,
                 names: _Names) -> _Comparison:
    """The comparison of one name with one number of the text."""
    kinds = frozenset((place[0],))
    value = _number(atom)
    if names.is_real(place):
        if names.outward:
            return _Comparison(op, {place: Fraction(1)}, Fraction(atom),
                               False, kinds)
        names.rounded = names.rounded or Fraction(atom) != value
    return _Comparison(op, {place: 1.0}, value, True, kinds)


def _comparison(node, names: _Names) -> Optional[_Comparison]:
    """The comparison a node states, None for a node that is none. Both
    `(<= a b)` and `(a <= b)` are read."""
    if not isinstance(node, list) or len(node) != 3:
        return None
    if isinstance(node[0], str) and node[0] in _COMPARE:
        op, left, right = node
    elif isinstance(node[1], str) and node[1] in _COMPARE:
        left, op, right = node
    else:
        return None
    if isinstance(left, str) and isinstance(right, str):
        a, b = names.place(left), names.place(right)
        if a is not None and b is not None:
            coeffs = {} if a == b else {a: 1.0, b: -1.0}
            return _Comparison(op, coeffs, 0.0, True, frozenset((a[0], b[0])))
        if a is not None:
            return _with_number(op, a, right, names)
        if b is not None:
            return _with_number(_FLIPPED[op], b, left, names)
    left_coeffs, left_const = _affine(left, names)
    right_coeffs, right_const = _affine(right, names)
    coeffs = dict(left_coeffs)
    for k, v in right_coeffs.items():
        coeffs[k] = coeffs.get(k, 0) - v
    coeffs = {k: v for k, v in coeffs.items() if v != 0}
    kinds = frozenset(kind for kind, _ in (coeffs or {**left_coeffs,
                                                      **right_coeffs}))
    return _Comparison(op, coeffs, right_const - left_const, False, kinds)


def _dnf(node, names: _Names) -> List[List[_Comparison]]:
    """A formula in disjunctive normal form: a list of conjunctions of
    comparisons, of which one must hold."""
    comparison = _comparison(node, names)
    if comparison is not None:
        return [[comparison]]
    if isinstance(node, list) and len(node) > 1 and node[0] in ("and", "or"):
        parts = [_dnf(child, names) for child in node[1:]]
        if node[0] == "or":
            result = [conjunction for part in parts for conjunction in part]
        else:
            result = [[]]
            for part in parts:
                if len(result) > 1 and len(part) > 1 \
                        and len(result) * len(part) > _LIMIT:
                    raise VNNLibParseError(
                        f"an 'and' of 'or's with more than {_LIMIT} "
                        f"alternatives")
                result = [a + b for a in result for b in part]
        return result
    raise VNNLibParseError(f"no formula the reader knows: {_short(node)}")


def _short(node) -> str:
    text = repr(node)
    return text if len(text) <= 80 else text[:77] + "..."


# ---------------------------------------------------------------------------
# Stored numbers: input bounds and output rows
# ---------------------------------------------------------------------------

Bound = Tuple[int, str, float]             # (input index, 'lower' | 'upper' | 'both', value)
Row = Tuple[Dict[int, float], float, bool]  # (output index -> coefficient, right-hand side, strict)


def _input_bounds(comparison: _Comparison) -> List[Bound]:
    """The bounds that a comparison over one input states. A bound that
    arithmetic produced is rounded outward."""
    if comparison.op == "!=":
        raise VNNLibParseError(
            "'!=' on an input is not supported. State the two sides as two "
            "properties, one with '<' and one with '>'")
    if not comparison.coeffs:
        if comparison.holds_without_names():
            return []
        raise VNNLibParseError("a comparison over inputs that never holds")
    if len(comparison.coeffs) != 1:
        raise VNNLibParseError(
            f"a comparison over {len(comparison.coeffs)} inputs is no bound "
            f"of one input")
    (_, index), coefficient = next(iter(comparison.coeffs.items()))
    op = comparison.op
    if comparison.literal:
        value = comparison.rhs + 0.0
        if op == "==":
            return [(index, "both", value)]
        return [(index, "upper" if op in ("<=", "<") else "lower", value)]
    value = comparison.rhs / coefficient
    if coefficient < 0:
        op = _FLIPPED[op]
    if op == "==":
        low, high = _down(value), _up(value)
        if low == high:
            return [(index, "both", low)]
        return [(index, "lower", low), (index, "upper", high)]
    if op in ("<=", "<"):
        return [(index, "upper", _up(value))]
    return [(index, "lower", _down(value))]


def _apply_bounds(lb, ub, bounds):
    """Lay bounds over a box. A bound never widens the box: of two bounds
    on one end the tighter one stays, and an equality that contradicts an
    earlier bound leaves the lower end above the upper one."""
    if isinstance(bounds, _Bounds):
        index, upper, value = bounds
        np.minimum.at(ub, index[upper], value[upper])
        np.maximum.at(lb, index[~upper], value[~upper])
        return
    for index, kind, value in bounds:
        if kind != "lower":
            ub[index] = min(ub[index], value)
        if kind != "upper":
            lb[index] = max(lb[index], value)


def _scaled(coeffs: Dict, rhs):
    """Coefficients as float64 numbers that state the same comparison, with
    the right-hand side scaled along. Coefficients that are no float64
    numbers are multiplied by the least common multiple of their
    denominators."""
    if all(_is_float(v) for v in coeffs.values()):
        return {k: float(v) for k, v in coeffs.items()}, rhs
    scale = math.lcm(*(Fraction(v).denominator for v in coeffs.values()))
    scaled = {k: v * scale for k, v in coeffs.items()}
    if not all(_is_float(v) for v in scaled.values()):
        raise VNNLibParseError(
            "the coefficients of a comparison cannot be stored exactly in "
            "float64")
    return {k: float(v) for k, v in scaled.items()}, rhs * scale


def _rows(comparison: _Comparison) -> List[Tuple[Dict, float, bool]]:
    """The rows `coefficients . v <= right-hand side` that a comparison
    states, over the names it holds. A strict comparison gives the closed
    row with its flag set. A right-hand side that arithmetic produced is
    rounded up."""
    op = comparison.op
    if op == "!=":
        raise _OutsideLinear("'!=' on an output")
    strict = op in ("<", ">")
    if comparison.literal:
        coeffs, rhs = comparison.coeffs, comparison.rhs
        negated = {k: -v for k, v in coeffs.items()}
        upper, lower = (coeffs, rhs + 0.0, strict), (negated, -rhs + 0.0, strict)
    else:
        coeffs, rhs = _scaled(comparison.coeffs, comparison.rhs)
        negated = {k: -v for k, v in coeffs.items()}
        upper, lower = (coeffs, _up(rhs), strict), (negated, _up(-rhs), strict)
    if op in ("<=", "<"):
        return [upper]
    if op in (">=", ">"):
        return [lower]
    return [upper, lower]


def _halfspace(rows: List[Row], width: int) -> HalfSpace:
    """Rows stacked into one HalfSpace of `width` columns. No row is the
    whole space, stored as the row `0 <= 0`."""
    count = max(len(rows), 1)
    G = np.zeros((count, width), dtype=np.float64)
    g = np.zeros((count, 1), dtype=np.float64)
    strict = np.zeros(count, dtype=bool)
    for r, (coeffs, rhs, is_strict) in enumerate(rows):
        for index, value in coeffs.items():
            G[r, index] = value
        g[r, 0] = rhs
        strict[r] = is_strict
    return HalfSpace(G, g, strict=strict if strict.any() else None)


def _reads_inputs(comparison: _Comparison) -> bool:
    """Is a comparison no bound of one input and no row over outputs?"""
    return "in" in comparison.kinds and (
        "out" in comparison.kinds or len(comparison.coeffs) > 1)


def _over_the_copy(comparison: _Comparison, names: _Names) -> _Comparison:
    """A comparison that reads inputs as one over outputs alone: input i is
    the output `names.out_size + i`."""
    return comparison._replace(kinds=frozenset({"out"}), coeffs={
        ("out", index + (names.out_size if kind == "in" else 0)): value
        for (kind, index), value in comparison.coeffs.items()})


def _output_rows(comparison: _Comparison) -> List[Row]:
    return [({index: v for (_, index), v in coeffs.items()}, rhs, strict)
            for coeffs, rhs, strict in _rows(comparison)]


# ---------------------------------------------------------------------------
# Expression trees: every assert as the text states it
# ---------------------------------------------------------------------------

def _resolve_term(node, names: _Names):
    if isinstance(node, str):
        place = names.place(node)
        if place is not None:
            return ("var",) + place
        value = _number(node)
        if names.outward:
            error = _up(abs(Fraction(node) - Fraction(value)))
            return ("const", value, error) if error else ("const", value)
        return ("const", value)
    if not node or not isinstance(node[0], str) or node[0] not in _ARITH:
        raise VNNLibParseError(f"no arithmetic term: {_short(node)}")
    if len(node) < (3 if node[0] == "/" else 2):
        raise VNNLibParseError(
            f"{node[0]!r} with too few operands: {_short(node)}")
    return (node[0],) + tuple(_resolve_term(c, names) for c in node[1:])


def _resolve_ast(node, names: _Names):
    """A formula as nested tuples: `('and' | 'or', formulas...)`,
    `(op, left, right)` for a comparison, `('+' | '-' | '*' | '/',
    terms...)`, and the leaves `('var', 'in' | 'out', flat index)` and
    `('const', float)`. A tree that is read outward has the leaf
    `('const', float, error)` for a decimal that is no float64 number: the
    decimal lies within `error` of the float. A formula of another form is
    refused."""
    if isinstance(node, list) and len(node) > 1 and node[0] in ("and", "or"):
        return (node[0],) + tuple(_resolve_ast(c, names) for c in node[1:])
    if isinstance(node, list) and len(node) == 3:
        if isinstance(node[0], str) and node[0] in _COMPARE:
            return (node[0], _resolve_term(node[1], names),
                    _resolve_term(node[2], names))
        if isinstance(node[1], str) and node[1] in _COMPARE:
            return (node[1], _resolve_term(node[0], names),
                    _resolve_term(node[2], names))
    raise VNNLibParseError(f"no formula the reader knows: {_short(node)}")


def evaluate_ast(node, x, y, dtype=None):
    """The value of a resolved tree at an input vector and an output vector.

    By default every name is read as a Python float, so the arithmetic and
    the comparisons run in float64. With `dtype` (for example np.float32)
    every name, constant and intermediate value is a numpy scalar of that
    type, so each operation rounds in `dtype`. That is how the VNN-COMP 2026
    checker evaluates a witness of a float32 network: `(> Y 0.1)` with
    `Y = float32(0.1)` is False there although it is True in float64.

    A sum, a difference, a product and a quotient of several operands are
    taken from left to right."""
    op = node[0]
    if op == "var":
        value = x[node[2]] if node[1] == "in" else y[node[2]]
        return float(value) if dtype is None else dtype(value)
    if op == "const":
        return node[1] if dtype is None else dtype(node[1])
    if op == "and":
        return all(evaluate_ast(c, x, y, dtype) for c in node[1:])
    if op == "or":
        return any(evaluate_ast(c, x, y, dtype) for c in node[1:])
    args = [evaluate_ast(c, x, y, dtype) for c in node[1:]]
    if op in _ARITH:
        if op == "-" and len(args) == 1:
            return -args[0]
        value = args[0]
        for arg in args[1:]:
            if op == "+":
                value = value + arg
            elif op == "-":
                value = value - arg
            elif op == "*":
                value = value * arg
            else:
                value = value / arg
        return value
    return {"<=": args[0] <= args[1], "<": args[0] < args[1],
            ">=": args[0] >= args[1], ">": args[0] > args[1],
            "==": args[0] == args[1], "!=": args[0] != args[1]}[op]


def evaluate_nonlinear(result: Dict, x, y, dtype=None) -> bool:
    """Does (x, y) satisfy every kept assertion of a parsed property, and so
    is a counterexample of the text? A property kept as expression trees
    carries `assertions`, and so does a linear one with a strict comparison
    or with arithmetic. `dtype` is passed to evaluate_ast."""
    return all(evaluate_ast(a, x, y, dtype) for a in result["assertions"])


# One single-character operator followed by a delimiter (whitespace, a
# parenthesis or the end of the text). With the operator as a literal prefix
# the regex engine skips to each occurrence at C speed, which matters for
# `-`: large properties hold millions of them as signs.
_OPERATOR_THEN_DELIMITER = {
    op: re.compile(re.escape(op) + r"(?=[\s()]|\Z)") for op in "<>+-*/"
}


def _has_operator_token(text: str, ops: str) -> bool:
    """Does the text hold one of the single-character operators `ops` as a
    word of its own? `<=`, the `<2.0>` of the version line, the sign of
    `-0.5` and the exponent of `1e+05` are no such words."""
    for op in ops:
        if op not in text:
            continue
        for match in _OPERATOR_THEN_DELIMITER[op].finditer(text):
            i = match.start()
            if i == 0 or text[i - 1].isspace() or text[i - 1] in "()":
                return True
    return False


def _has_strict_comparison(text: str) -> bool:
    """Does the text hold a `<` or a `>`?"""
    return _has_operator_token(text, "<>")


def _has_arithmetic(text: str) -> bool:
    """Does the text hold a sum, a difference, a negation, a product or a
    quotient?"""
    return _has_operator_token(text, "+-*/")


# From this number on, asserts of two plain bounds on one input are read together.
_PLAIN_BOUNDS_FROM = 10000
_PLAIN_BOUNDS = re.compile(
    r"\(assert \(and \(>= ([A-Za-z_][A-Za-z0-9_]*)\[([\d,]+)\] ([-+.\deE]+)\) "
    r"\(<= \1\[\2\] ([-+.\deE]+)\)\)\)")


def _take_plain_bounds(text: str):
    """The text without its asserts `(and (>= X[i] low) (<= X[i] high))`, and
    these as (names, indices, lows, highs). An input of a million entries has
    a million of them, and one expression tree for each takes a minute."""
    found = _PLAIN_BOUNDS.findall(text)
    if len(found) < _PLAIN_BOUNDS_FROM:
        return text, None
    return _PLAIN_BOUNDS.sub("", text), tuple(zip(*found))


def _plain_box(plain, names: _Names):
    """The box that plain bounds state: (lb, ub) over all inputs."""
    lb, ub = np.full(names.in_size, -np.inf), np.full(names.in_size, np.inf)
    tensors = {tensor["name"]: (tensor["offset"], tensor["shape"]) for tensor in names.input_tensors}
    given = np.array(plain[0])
    for name in np.unique(given):
        if name not in tensors:
            raise VNNLibParseError(f"{str(name)!r} is no declared input")
        first, shape = tensors[name]
        rows = np.flatnonzero(given == name)
        indices = [plain[1][row] for row in rows]
        if any(index.count(",") != len(shape) - 1 for index in indices):
            raise VNNLibParseError(f"an index of {str(name)!r} does not have {len(shape)} parts")
        parts = np.fromstring(",".join(indices), dtype=np.int64, sep=",").reshape(len(rows), len(shape))
        if np.any(parts >= np.array(shape)):
            raise VNNLibParseError(f"an index of {str(name)!r} is out of its shape {shape}")
        entries = first + np.ravel_multi_index(tuple(parts.T), shape)
        real = [names.is_real(("in", entry)) for entry in entries]
        for end, texts, tighter in ((lb, plain[2], np.maximum), (ub, plain[3], np.minimum)):
            texts = [texts[row] for row in rows]
            values = np.array([_number(text) + 0.0 for text in texts])
            _read_outward(values, texts, real, np.full(len(rows), end is ub), names)
            tighter.at(end, entries, values)
    return lb, ub


def _keep_assertions_for_sat_checks(result: Dict, text: str, formulas: List,
                                    names: _Names) -> None:
    """Attach `result['assertions']` when the stored rows can accept a point
    that is no counterexample of the text:

    - a strict comparison is stored as the closed row;
    - the VNN-COMP 2026 checker evaluates arithmetic in float32, from left
      to right with a rounding after each operation, so a sum of three
      terms or a coefficient other than 1 can hold in float64 and fail
      there.

    Without either, every comparison is between two names or a name and a
    number. Rounding is monotone, so a point on the stored row also passes
    the checker's float32 comparison. For the same reason the plain bounds
    that `_take_plain_bounds` read are not kept.

    A proof reads the stored rows only, so a property that is read outward
    keeps none."""
    if names.outward:
        return
    if _has_strict_comparison(text) or _has_arithmetic(text):
        result["assertions"] = [_resolve_ast(f, names) for f in _trees(formulas)]


# ---------------------------------------------------------------------------
# A linear property of one network
# ---------------------------------------------------------------------------

def _lower_linear(text: str, formulas: List, names: _Names, box=None) -> Dict:
    """The pairs of a linear property: every input box with its unsafe set.

    Each assert is put in disjunctive normal form and classified by the
    names it mentions. Comparisons over one input are bounds of the box,
    comparisons over outputs are rows of the unsafe set. So are those over
    several inputs or over inputs and outputs, with the inputs copied behind
    the outputs. An assert with
    several alternatives over inputs gives one box per alternative, and
    several such asserts give every combination. `box` holds bounds that were
    read before."""
    base_lb = np.full(names.in_size, -np.inf, dtype=np.float64)
    base_ub = np.full(names.in_size, np.inf, dtype=np.float64)
    if box is not None:
        base_lb, base_ub = box
    rows: List[Row] = []            # the asserts over outputs with one alternative
    groups: List[List[HalfSpace]] = []   # an assert over outputs with several
    choices: List[List[Tuple[List[Bound], List[Row]]]] = []
    any_output = False
    readings = [formula.alternatives(names) if isinstance(formula, _Table) else None for formula in formulas]
    normal_forms = [() if reading else _dnf(*_trees([formula]), names) for reading, formula in zip(readings, formulas)]
    inputs_read = any(_reads_inputs(comparison) for form in normal_forms
                      for conjunction in form for comparison in conjunction)
    width = names.out_size + (names.in_size if inputs_read else 0)

    for reading, form in zip(readings, normal_forms):
        alternatives, kinds = reading or ([], set())
        for conjunction in form:
            bounds, own_rows = [], []
            for comparison in conjunction:
                if _reads_inputs(comparison):
                    comparison = _over_the_copy(comparison, names)
                kind = comparison.kinds
                if kind == {"out"}:
                    own_rows.extend(_output_rows(comparison))
                    kinds.add("out")
                elif kind == {"in"}:
                    bounds.extend(_input_bounds(comparison))
                    kinds.add("in")
                else:
                    raise VNNLibParseError("a comparison without a name")
            alternatives.append((bounds, own_rows))
        any_output = any_output or "out" in kinds
        if len(alternatives) == 1:
            _apply_bounds(base_lb, base_ub, alternatives[0][0])
            rows.extend(alternatives[0][1])
        elif kinds == {"out"}:
            groups.append([_halfspace(own_rows, width)
                           for _, own_rows in alternatives])
        else:
            choices.append(alternatives)

    if not any_output:
        raise VNNLibParseError(
            "the unsafe set is empty because no assert names an output")
    count = 1
    for alternatives in choices:
        count *= len(alternatives)
        if len(choices) > 1 and count > _LIMIT:
            raise VNNLibParseError(
                f"asserts with alternatives over inputs that give more than "
                f"{_LIMIT} input regions")

    shared = not any(own_rows for alternatives in choices
                     for _, own_rows in alternatives)
    or_groups = [{"Hg": group} for group in groups]
    pairs = []
    for combination in product(*choices):
        lb, ub = base_lb.copy(), base_ub.copy()
        region_rows = list(rows)
        for bounds, own_rows in combination:
            _apply_bounds(lb, ub, bounds)
            region_rows.extend(own_rows)
        prop = list(or_groups)
        if region_rows or not prop:
            prop.insert(0, {"Hg": _halfspace(region_rows, width)})
        pairs.append({"lb": lb, "ub": ub, "prop": prop})

    result = {"pairs": pairs}
    if len(pairs) == 1:
        result["lb"], result["ub"] = pairs[0]["lb"], pairs[0]["ub"]
    else:
        result["lb"] = [pair["lb"] for pair in pairs]
        result["ub"] = [pair["ub"] for pair in pairs]
    if shared:
        result["prop"] = pairs[0]["prop"]
    if names.input_tensors:
        result["input_tensors"] = names.input_tensors
        result["output_tensors"] = names.output_tensors
    if names.tensors(inputs_read) is not None:
        result["tensors"] = names.tensors(inputs_read)
    _keep_assertions_for_sat_checks(result, text, formulas, names)
    return result


# ---------------------------------------------------------------------------
# A property kept as expression trees
# ---------------------------------------------------------------------------

def _outside_linear(formulas: List, names: _Names) -> bool:
    """Does a comparison of the text multiply two names, divide by a name
    or state `!=` with an output?"""
    stack = list(formulas)
    while stack:
        node = stack.pop()
        if isinstance(node, list) and node and node[0] in ("and", "or"):
            stack.extend(node[1:])
            continue
        try:
            comparison = _comparison(node, names)
        except _OutsideLinear:
            return True
        except VNNLibParseError:
            continue
        if comparison is not None and comparison.op == "!=" \
                and "out" in comparison.kinds:
            return True
    return False


def _load_nonlinear(formulas: List, names: _Names) -> Dict:
    """A property outside the linear form: every assert as a resolved tree,
    which is what the property means, and an outer box of the inputs from
    the bounds that stand in a top-level conjunction."""
    lb = np.full(names.in_size, -np.inf, dtype=np.float64)
    ub = np.full(names.in_size, np.inf, dtype=np.float64)
    assertions = []
    for formula in formulas:
        assertions.append(_resolve_ast(formula, names))
        stack = [formula]
        while stack:
            node = stack.pop()
            if isinstance(node, list) and node and node[0] == "and":
                stack.extend(node[1:])
                continue
            try:
                comparison = _comparison(node, names)
            except VNNLibParseError:
                continue
            if comparison is not None and comparison.kinds == {"in"} \
                    and len(comparison.coeffs) == 1 and comparison.op != "!=":
                _apply_bounds(lb, ub, _input_bounds(comparison))
    if not assertions:
        raise VNNLibParseError("the text holds no assert")
    if names.any_real() and any(map(_holds_rounded, formulas)):
        names.rounded = True
    tensors = names.tensors()
    return {
        **({} if tensors is None else {"tensors": tensors}),
        "format": "nonlinear",
        "assertions": assertions,
        "lb": lb, "ub": ub,
        "prop": None,
        "input_tensors": names.input_tensors,
        "output_tensors": names.output_tensors,
    }


# ---------------------------------------------------------------------------
# A property over several networks
# ---------------------------------------------------------------------------

def _dense(coeffs: Dict, width: int) -> np.ndarray:
    row = np.zeros(width, dtype=np.float64)
    for (_, index), value in coeffs.items():
        row[index] = value
    return row


def _load_relational(text: str, formulas: List, names: _Names,
                     networks) -> Dict:
    """A property over several networks: the box of the joint input, the
    rows that couple inputs, and the unsafe set over the joint output with
    one group per assert.

    `!=` on one input does not narrow the box. The stored region then
    holds points the text rejects, and the kept assertions tell them
    apart. `!=` over several inputs is refused."""
    lb = np.full(names.in_size, -np.inf, dtype=np.float64)
    ub = np.full(names.in_size, np.inf, dtype=np.float64)
    coupling: List[Tuple[np.ndarray, float, bool]] = []
    groups: List[Dict] = []
    unequal_inputs = False

    for formula in formulas:
        alternatives = _dnf(formula, names)
        kinds = set().union(*(c.kinds for conjunction in alternatives
                              for c in conjunction))
        if kinds == {"out"}:
            polytopes = [
                _halfspace([row for c in conjunction
                            for row in _output_rows(c)], names.out_size)
                for conjunction in alternatives]
            groups.append({"Hg": polytopes[0] if len(polytopes) == 1
                           else polytopes})
            continue
        if kinds != {"in"}:
            raise VNNLibParseError(
                "an assert over inputs and outputs is not supported in a "
                "property of several networks")
        if len(alternatives) != 1:
            raise VNNLibParseError(
                "an assert with alternatives over inputs is not supported "
                "in a property of several networks")
        for comparison in alternatives[0]:
            if comparison.op == "!=" and len(comparison.coeffs) > 1:
                raise VNNLibParseError(
                    "'!=' over several inputs is not supported")
            if comparison.op == "!=":
                unequal_inputs = True
            elif len(comparison.coeffs) <= 1:
                _apply_bounds(lb, ub, _input_bounds(comparison))
            else:
                coupling.extend((_dense(coeffs, names.in_size), rhs, strict)
                                for coeffs, rhs, strict in _rows(comparison))

    if not groups:
        raise VNNLibParseError(
            "the unsafe set is empty because no assert names an output")

    # Every joint input is bounded on some side or stands in a coupling row.
    coupled = set()
    for row, _, _ in coupling:
        coupled.update(np.nonzero(row)[0].tolist())
    for i in range(names.in_size):
        if not (np.isfinite(lb[i]) or np.isfinite(ub[i])) and i not in coupled:
            raise VNNLibParseError(
                f"joint input {i} is neither bounded nor coupled")
    if (lb > ub).any():
        bad = int(np.argmax(lb > ub))
        raise VNNLibParseError(
            f"joint input {bad} has the lower bound {lb[bad]} above the "
            f"upper bound {ub[bad]}")

    result = {
        "format": "relational",
        "networks": networks,
        "lb": lb, "ub": ub,
        "input_coupling": HalfSpace(
            np.stack([row for row, _, _ in coupling]),
            np.array([[rhs] for _, rhs, _ in coupling], dtype=np.float64),
            strict=[strict for _, _, strict in coupling],
        ) if coupling else None,
        "prop": groups,
        "input_tensors": names.input_tensors,
        "output_tensors": names.output_tensors,
    }
    if unequal_inputs:
        result["assertions"] = [_resolve_ast(f, names) for f in formulas]
    else:
        _keep_assertions_for_sat_checks(result, text, formulas, names)
    return result


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------

_V1_WORDS = (("distinct", "!="), ("=", "=="))


def read_property(text: str, outward: bool = True) -> Dict:
    """A property text of either version as the reader's dict.

    Version 2.0 is told by a `vnnlib-version` or a `declare-network`
    statement, comments left out. A statement the version does not have is
    refused.

    Where a decimal of a real name is no float64 number, the key `'outward'`
    holds what a proof has to read instead (module docstring): per entry of
    `'pairs'` its `'lb'`, `'ub'` and `'prop'`, for a property over several
    networks the same three, and for expression trees `'lb'`, `'ub'` and
    `'assertions'`. `outward=False` leaves the key out and saves the second
    reading, for a caller that proves nothing or sets its own box."""
    text = _strip_comments(text)
    whole = text
    text, plain = _take_plain_bounds(text)
    spans = _statements(text)
    if plain is not None and sum(head == "declare-network" for head, _, _ in spans) != 1:
        text, plain, spans = whole, None, _statements(whole)
    if not spans:
        raise VNNLibParseError("the property text is empty")
    heads = {head for head, _, _ in spans}
    if heads & {"vnnlib-version", "declare-network"}:
        unknown = heads - {"vnnlib-version", "declare-network", "assert"}
        if unknown:
            raise VNNLibParseError(
                f"a statement the reader does not know: {sorted(unknown)[0]!r}")
        names, networks = _network_declarations(text, spans)
        formulas = _formulas(text, spans)
    else:
        unknown = heads - {"declare-const", "assert"}
        if unknown:
            raise VNNLibParseError(
                f"a statement the reader does not know: {sorted(unknown)[0]!r}")
        names, networks = _constant_declarations(text, spans), []
        formulas = _formulas(text, spans, translate=_V1_WORDS)
    result = _lower(text, formulas, names, networks, plain, whole)
    if outward and names.rounded:
        names.outward = True
        _attach_outward(result, _lower(text, formulas, names, networks, plain, whole))
    return result


def _lower(text: str, formulas: List, names: _Names, networks: List, plain, whole: str) -> Dict:
    """The formulas in the form that holds them: linear, over several
    networks, or expression trees. `plain` holds the bounds that
    `_take_plain_bounds` took out of the text `whole`, or None."""
    if len(networks) > 1:
        try:
            return _load_relational(text, _trees(formulas), names, networks)
        except _OutsideLinear as error:
            raise VNNLibParseError(
                f"{error} is not supported in a property of several "
                f"networks") from None
    try:
        return _lower_linear(text, formulas, names, plain and _plain_box(plain, names))
    except _OutsideLinear:
        if plain is not None:
            formulas = _formulas(whole, _statements(whole))
        return _load_nonlinear(_trees(formulas), names)
    except VNNLibParseError:
        # The linear form refuses the text. It is refused as a whole only
        # if no other assert puts it outside the linear form.
        if _outside_linear(_trees(formulas), names):
            if plain is not None:
                formulas = _formulas(whole, _statements(whole))
            return _load_nonlinear(_trees(formulas), names)
        raise


def _attach_outward(result: Dict, outward: Dict) -> None:
    """Give a property what its outward reading states. Both readings follow
    the same text, so they have the same regions in the same order."""
    if "pairs" in result:
        for pair, wide in zip(result["pairs"], outward["pairs"], strict=True):
            pair["outward"] = wide
        return
    proved = "assertions" if result["format"] == "nonlinear" else "prop"
    result["outward"] = {key: outward[key] for key in ("lb", "ub", proved)}


def load_vnnlib_v2(property_file: str, text: Optional[str] = None) -> Dict:
    """Read a VNN-LIB property file as the reader's dict, without the checks
    that `n2v.utils.load_vnnlib.load_vnnlib` lays over it."""
    if text is None:
        with open(property_file, "r") as f:
            text = f.read()
    return read_property(text)
