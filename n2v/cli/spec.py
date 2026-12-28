"""The query of an ``n2v verify`` run: read, checked, handed to n2v and evaluated.

The official parser of the standard (the PyPI package ``vnnlib``) reads and type-checks the query. n2v's own reader
gets the text that `engine_text` prints from the parser's tree, because it does not take every layout that the
standard allows. A counterexample is checked against the parser's tree as well (`satisfies`), in exact arithmetic.
"""

import os
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from vnnlib import query as vnn    # vnnlib 1.2 and later
except ImportError:
    import vnnlib as vnn

VERSIONS = ("2.0", "2.1")

# White space and comments, which may stand between any two words.
_GAP = r"(?:\s|;[^\n]*(?:\n|\Z))*"
_HEADER = re.compile(rf"\A{_GAP}\({_GAP}vnnlib-version{_GAP}(<?)([0-9]+\.[0-9]+)(>?){_GAP}\)")
_DECLARED_TYPE = re.compile(r"\(\s*declare-(?:input|hidden|output)\s+[^\s()]+\s+([A-Za-z0-9]+)")
_COMMENT = re.compile(r";[^\n]*")
# Comments, strings and index lists are matched first, so that nothing inside them is changed.
_TOLERATED = re.compile(r';[^\n]*|"[^"\n]*"|\[[^\]]*\]'
                        r"|(?<![^\s()])(?P<integer>-?[0-9]+)(?![^\s()\];])"
                        r"|\((?P<space>\s+)")

_COMPARISONS = ((vnn.LessEqual, "<="), (vnn.LessThan, "<"), (vnn.GreaterEqual, ">="), (vnn.GreaterThan, ">"),
                (vnn.Equal, "=="), (vnn.NotEqual, "!="))


class CLIError(Exception):
    """An error of the user's input: its message goes to stderr, and the exit code is 1."""


@dataclass
class Tensor:
    """A declared input, hidden or output variable."""
    name: str
    dtype: str
    shape: Tuple[int, ...]

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def header(self) -> str:
        """The line above the values of the variable (section 6.3.1)."""
        return f"{self.name} {self.dtype} [{','.join(map(str, self.shape))}]"


@dataclass
class Network:
    """A declared network. `relation` is the declared link to another network, `(word, name)`."""
    name: str
    relation: Optional[Tuple[str, str]] = None
    inputs: List[Tensor] = field(default_factory=list)
    hidden: List[Tensor] = field(default_factory=list)
    outputs: List[Tensor] = field(default_factory=list)


@dataclass
class Query:
    networks: List[Network]
    assertions: list              # the formulas of the asserts, as trees of the official parser

    @property
    def tensors(self) -> List[Tensor]:
        """Every variable in the order of its declaration."""
        return [t for n in self.networks for t in n.inputs + n.hidden + n.outputs]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def load_query(path: str) -> Query:
    """Read and check the query file `path`.

    Raises:
        CLIError: The file cannot be read, is no VNN-LIB 2.0 or 2.1 query, or declares an element type other than
            `real`, for which n2v has no sound analysis (section 6.3.2, case 3).
    """
    try:
        # A comment may hold any byte. newline="" leaves the line ends to the parser.
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            text = f.read()
    except OSError as error:
        raise CLIError(f"cannot read the query file {path!r}: {error}") from error
    query = _parse(_normalized_header(text, path), path)
    _check_scopes(query, path)
    _check_types({t.dtype for t in query.tensors})
    return query


def _normalized_header(text: str, path: str) -> str:
    """The text with `(vnnlib-version <2.0>)` as its header. The parser reads 2.1 the same way, with a warning.

    The grammar of standard 2.0 writes the version without brackets, which 2.1 corrects. Both forms are read for 2.0.
    """
    header = _HEADER.match(text)
    if header is None or bool(header[1]) != bool(header[3]):
        raise CLIError(f"{path}: the query does not start with (vnnlib-version <2.1>) or (vnnlib-version <2.0>)")
    version = header[2]
    if version not in VERSIONS:
        raise CLIError(f"{path}: VNN-LIB version {version} is not supported (supported: {' and '.join(VERSIONS)})")
    if not header[1] and version != "2.0":
        raise CLIError(f"{path}: the version stands in brackets: (vnnlib-version <{version}>)")
    # The line breaks stay, so that the line numbers of the parser's messages are those of the file.
    return "(vnnlib-version <2.0>)" + "\n" * header[0].count("\n") + text[header.end():]


def _parse(text: str, path: str) -> Query:
    """The query of a text, by the official parser.

    The parser refuses three things that the standard allows: an integer such as `1` as a `real` number, white space
    after an opening parenthesis, and a query without asserts. A refused text is tried again with the first two
    rewritten, then with an assert added, which is dropped from the result.
    """
    tolerated = _TOLERATED.sub(_rewrite, text)
    closed = tolerated + "\n(assert (<= 0.0 0.0))"
    first_error = None
    for attempt in (text, tolerated, closed):
        try:
            tree = vnn.parse_query_string(attempt)
        except (vnn.VNNLibException, ValueError) as error:    # ValueError: a word that is no UTF-8 or no number
            first_error = first_error or error
            continue
        assertions = [a.expr for a in tree.assertions]
        if attempt is closed:
            if len(assertions) != 1:
                break
            assertions = []
        return Query([_network(n) for n in tree.networks], assertions)
    # vnnlib 1.2 refuses a decimal that a declared float type cannot hold, with one message per number. The reason
    # that helps is the type.
    _check_types(set(_DECLARED_TYPE.findall(_COMMENT.sub("", text))))
    message = str(first_error)
    raise CLIError(f"{path}: the VNN-LIB parser refuses the query:\n{message[:2000]}")


def _rewrite(match) -> str:
    if match["integer"]:
        return match["integer"] + ".0"
    if match["space"]:
        return "(" + "\n" * match["space"].count("\n")
    return match[0]


def _network(tree) -> Network:
    def tensors(declarations):
        return [Tensor(d.name, _type_name(d.dtype), tuple(int(n) for n in d.shape)) for d in declarations]

    isomorphic_to = tree.isomorphic_to if hasattr(tree, "isomorphic_to") else tree.isometric_to
    relations = [(word, name) for word, name in (("equal-to", tree.equal_to), ("isomorphic-to", isomorphic_to)) if name]
    if len(relations) > 1:
        raise CLIError(f"network {tree.name!r} is declared both equal-to and isomorphic-to (section 3.1.3)")
    return Network(tree.name, relations[0] if relations else None,
                   tensors(tree.inputs), tensors(tree.hidden), tensors(tree.outputs))


def _type_name(dtype) -> str:
    """The parser's name of an element type (Real, F32) as the standard writes it for `real` and the floats."""
    name = dtype.name
    return {"F16": "float16", "F32": "float32", "F64": "float64"}.get(name, name.lower())


def _check_types(types) -> None:
    others = sorted(set(types) - {"real"})
    if others:
        raise CLIError(
            f"the query declares the element type {', '.join(others)}, and n2v supports `real` only: its analysis is "
            f"over the real numbers and does not model floating-point rounding. To ask for that analysis, declare "
            f"the variables of the query as `real` (VNN-LIB 2.1, sections 3.5 and 6.3.2)")


def _check_scopes(query: Query, path: str) -> None:
    """What the parser leaves unchecked: names that are declared twice, and negative indices."""
    names = [n.name for n in query.networks] + [t.name for t in query.tensors]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise CLIError(f"{path}: the name {', '.join(twice)} is declared more than once")
    for node in _nodes(query.assertions):
        if isinstance(node, vnn.Var) and any(i < 0 for i in node.indices):
            raise CLIError(f"{path}: {node.name} has a negative index")


def _nodes(formulas):
    """Every node of the given trees."""
    stack = list(formulas)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (vnn.And, vnn.Or, vnn.Plus, vnn.Multiply)):
            stack.extend(node.args)
        elif isinstance(node, vnn.Minus):
            stack.extend((node.head, *node.rest))
        elif isinstance(node, vnn.Negate):
            stack.append(node.expr)
        elif not isinstance(node, vnn.Var) and hasattr(node, "lhs"):
            stack.extend((node.lhs, node.rhs))


# ---------------------------------------------------------------------------
# The networks of the query
# ---------------------------------------------------------------------------

def check_fragment(query: Query) -> None:
    """Refuse a query that n2v has no method for (the theories of chapter 4)."""
    problems = []
    for n in query.networks:
        if n.hidden:
            problems.append(f"network {n.name!r} declares a hidden node (theory H)")
        if len(n.inputs) != 1 or len(n.outputs) != 1:
            problems.append(f"network {n.name!r} declares {len(n.inputs)} inputs and {len(n.outputs)} outputs, and "
                            f"n2v takes one of each (theory MIO)")
    if len(query.networks) > 2:
        problems.append(f"the query is over {len(query.networks)} networks, and n2v takes at most two (theory MNET)")
    if problems:
        raise CLIError("n2v does not support the query:\n  " + "\n  ".join(problems))


def resolve_networks(query: Query, options: Sequence[str]) -> Dict[str, str]:
    """The ONNX file of every declared network, from the `--network NAME=PATH` options. A network that is declared
    equal-to another one has the file of that one and takes no option of its own (section 6.3)."""
    declared = {n.name: n for n in query.networks}
    copies = {n.name: n.relation[1] for n in query.networks if n.relation and n.relation[0] == "equal-to"}
    files: Dict[str, str] = {}
    problems = []
    for option in options:
        name, _, path = option.partition("=")
        if not name or not path:
            problems.append(f"--network {option!r} is not of the form NAME=PATH")
        elif name in files:
            problems.append(f"--network names {name!r} more than once")
        elif name not in declared:
            problems.append(f"--network names {name!r}, and the query declares {', '.join(declared)}")
        elif name in copies:
            problems.append(f"--network names {name!r}, which is declared equal-to {copies[name]!r}")
        else:
            files[name] = path
            if not os.path.isfile(path):
                problems.append(f"the ONNX file of network {name!r} is not found: {path}")
    problems += [f"network {name!r} has no --network option" for name in declared
                 if name not in files and name not in copies]
    if problems:
        raise CLIError("the ONNX files do not match the networks of the query (VNN-LIB 2.1, section 6.3.2):\n  "
                       + "\n  ".join(problems))
    return {name: files[copies.get(name, name)] for name in declared}


# ---------------------------------------------------------------------------
# The text for n2v's reader
# ---------------------------------------------------------------------------

def _term(node, number: Callable[[str], str]) -> str:
    if isinstance(node, vnn.Var):
        return node.name + (f"[{','.join(map(str, node.indices))}]" if len(node.indices) else "")
    if isinstance(node, vnn.Negate):
        return f"(- {_term(node.expr, number)})"
    if isinstance(node, vnn.Minus):
        return f"(- {' '.join(_term(a, number) for a in (node.head, *node.rest))})"
    if isinstance(node, (vnn.Plus, vnn.Multiply)):
        word = "+" if isinstance(node, vnn.Plus) else "*"
        return f"({word} {' '.join(_term(a, number) for a in node.args)})"
    return number(node.lexeme)


def _comparison(node) -> str:
    return next(word for kind, word in _COMPARISONS if isinstance(node, kind))


def _formula(node, number: Callable[[str], str]) -> str:
    if isinstance(node, (vnn.And, vnn.Or)):
        word = "and" if isinstance(node, vnn.And) else "or"
        return f"({word} {' '.join(_formula(a, number) for a in node.args)})"
    word, left, right = _comparison(node), _term(node.lhs, number), _term(node.rhs, number)
    if word == "!=":              # the reader has no linear form for it
        return f"(or (< {left} {right}) (> {left} {right}))"
    return f"({word} {left} {right})"


def engine_text(query: Query, number: Callable[[str], str] = str) -> str:
    """The query in the layout of n2v's reader, with every number as `number` prints it.

    The reader needs an assert that names an output. Where the query has none, one that always holds is added.
    """
    lines = ["(vnnlib-version <2.0>)"]
    for n in query.networks:
        relation = f" ({' '.join(n.relation)})" if n.relation else ""
        tensors = [f"(declare-{kind} {t.name} real [{','.join(map(str, t.shape))}])"
                   for kind, group in (("input", n.inputs), ("output", n.outputs)) for t in group]
        lines.append(f"(declare-network {n.name}{relation} {' '.join(tensors)})")
    lines += [f"(assert {_formula(a, number)})" for a in query.assertions]
    outputs = {t.name for n in query.networks for t in n.outputs}
    if not any(isinstance(node, vnn.Var) and node.name in outputs for node in _nodes(query.assertions)):
        first = query.networks[0].outputs[0]
        entry = first.name + (f"[{','.join('0' for _ in first.shape)}]" if first.shape else "")
        lines.append(f"(assert (<= {entry} {entry}))")
    return "\n".join(lines) + "\n"


def exact_number(lexeme: str) -> str:
    """A decimal as a term of numbers that float64 holds exactly: `0.1` as `(/ 1 10)`.

    The reader stores a decimal beside a name as the nearest float64, which can cut off the point that satisfies a
    query: with X0 = 0.401 and X1 = 0.413 it finds no X0 - X1 <= -0.012. It rounds the result of arithmetic outward,
    so a proof over this text covers every real number that the query accepts.
    """
    value = Fraction(lexeme)
    try:
        if Fraction(float(value)) == value:
            return lexeme
    except OverflowError:
        raise CLIError(f"the number {lexeme[:40]}... is too large") from None
    power = -len(lexeme.partition(".")[2])
    digits = int(abs(value) / Fraction(10) ** power)
    parts = []
    while digits:
        digits, part = divmod(digits, 10 ** 15)
        if part:
            parts.append(_times_power_of_ten(part, power))
        power += 15
    term = parts[0] if len(parts) == 1 else f"(+ {' '.join(parts)})"
    return f"(- {term})" if value < 0 else term


def _times_power_of_ten(digits: int, power: int) -> str:
    if power == 0:
        return str(digits)
    # 10^22 is the largest power of ten that float64 holds.
    whole, rest = divmod(abs(power), 22)
    factors = [str(10 ** 22)] * whole + ([str(10 ** rest)] if rest else [])
    return f"({'/' if power < 0 else '*'} {digits} {' '.join(factors)})"


# ---------------------------------------------------------------------------
# Assignments
# ---------------------------------------------------------------------------

# The values of every variable in row-major order, as the decimals that are printed.
Assignment = Dict[str, List[str]]


def decimals(values: np.ndarray) -> List[str]:
    """Numbers as the shortest decimals that give back the same float64, without an exponent, which VNN-LIB does not
    have. A zero has no sign."""
    return [np.format_float_positional(v + 0.0, trim="0") for v in np.asarray(values, dtype=np.float64).reshape(-1)]


def input_decimals(query: Query, values: np.ndarray) -> List[str]:
    """The decimals of an input. A value that is the float64 of a number of the query is that number as the query
    writes it, so that an input fixed at a long decimal satisfies the query that fixes it."""
    lexemes = {node.lexeme for node in _nodes(query.assertions) if hasattr(node, "lexeme")}
    # The other sign as well, for a query that writes (- 0.1). A number that the query writes itself goes first.
    opposites = {lexeme[1:] if lexeme.startswith("-") else "-" + lexeme for lexeme in lexemes}
    written = {float(lexeme): lexeme for lexeme in (*opposites, *lexemes)}
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return [written.get(float(v), text) for v, text in zip(values, decimals(values))]


def satisfies(query: Query, assignment: Assignment) -> bool:
    """Whether every assert holds for the assignment, in exact arithmetic on its decimals."""
    shapes = {t.name: t.shape for t in query.tensors}

    def term(node) -> Fraction:
        if isinstance(node, vnn.Var):
            place = np.ravel_multi_index(tuple(node.indices), shapes[node.name]) if len(node.indices) else 0
            return Fraction(assignment[node.name][place])
        if isinstance(node, vnn.Negate):
            return -term(node.expr)
        if isinstance(node, vnn.Minus):
            return term(node.head) - sum(term(a) for a in node.rest)
        if isinstance(node, vnn.Plus):
            return sum((term(a) for a in node.args), Fraction(0))
        if isinstance(node, vnn.Multiply):
            product = Fraction(1)
            for a in node.args:
                product *= term(a)
            return product
        return Fraction(node.lexeme)

    def holds(node) -> bool:
        if isinstance(node, vnn.And):
            return all(holds(a) for a in node.args)
        if isinstance(node, vnn.Or):
            return any(holds(a) for a in node.args)
        left, right = term(node.lhs), term(node.rhs)
        return {"<=": left <= right, "<": left < right, ">=": left >= right, ">": left > right,
                "==": left == right, "!=": left != right}[_comparison(node)]

    return all(holds(a) for a in query.assertions)


def assignment_lines(query: Query, assignment: Assignment) -> List[str]:
    """The assignment as the lines of section 6.3.1: a header per variable, then one value per line."""
    return [line for t in query.tensors for line in (t.header, *assignment[t.name])]


def check_folder(folder: str) -> None:
    """Refuse a folder that `write_assignment` could not write, before the verification rather than after it."""
    place = os.path.abspath(folder)
    while not os.path.lexists(place):
        place = os.path.dirname(place)
    if not os.path.isdir(place) or not os.access(place, os.W_OK | os.X_OK):
        raise CLIError(f"--serialise-assignments {folder}: {place} is not a folder that can be written")


def write_assignment(query: Query, assignment: Assignment, folder: str) -> None:
    """Write every variable as `<folder>/<name>.pb`, a TensorProto. ONNX has no real type, so a `real` variable is
    written as float64."""
    from onnx import numpy_helper

    os.makedirs(folder, exist_ok=True)
    for t in query.tensors:
        values = np.array([float(v) for v in assignment[t.name]], dtype=np.float64).reshape(t.shape)
        with open(os.path.join(folder, f"{t.name}.pb"), "wb") as f:
            f.write(numpy_helper.from_array(values, t.name).SerializeToString())
