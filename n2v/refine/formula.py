"""
Properties with products and quotients, as more outputs of a network.

A property outside the linear fragment is a formula: "and" and "or" over
comparisons of expressions in the inputs x and the outputs y
(`n2v.utils.vnnlib2`, format "nonlinear"). It says which points are unsafe.
`unsafe_sets` writes it as a union of sets, each with a few rows
e(x, y) <= 0, and `lower_rows` appends the expressions e to the operations of
the network. The network then has linear unsafe sets, and the splits over its
graph (`n2v.refine.graph_split`) decide the property. The bounds see x and y
together there, and the products in all rows.

The union can only be larger than the unsafe points. A strict comparison
counts as "or equal", and a "!=" as true. Only a set in which the bounds of
one variable contradict each other is left out, strict ends included, such as
y < 100 together with y >= 100. So a proof holds for the formula. A point of
the union is still to be checked with the formula itself.

The numbers of the formula are the float64 numbers that the reader of the
file gives. Where a decimal is no such number, the reader says how far it is
from it, and the limit of a variable moves outward by that much. The rounding
of the arithmetic with the numbers is counted by the graph, as for the weights
of the network.

Counterexamples are judged by the outputs of a run of the network in 32 bits,
and such properties can depend on the last of these bits: an output that is
limited to 100.001 with ReLUs is 100.0012 in a run, and the property allows
100.001. So a proof covers such a run too. Every sum of the network has the
error gamma_k of a sum in 32 bits, in any order, times its magnitudes. The
formula is evaluated with the outputs of the run, in 64 bits.
"""

import functools
import itertools
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from n2v.refine.graph import GraphNet, Unsupported, _constant, lower_graph, with_errors_of_a_run
from n2v.utils.vnnlib2 import evaluate_ast

Row = Tuple[tuple, tuple]           # (a, b) stands for a - b <= 0
_FLIP = {"<=": ">=", "<": ">", ">=": "<=", ">": "<", "==": "==", "!=": "!="}


class TooManySets(Exception):
    """The formula has more sets than the caller wants."""


def _literals(op: str, a: tuple, b: tuple) -> FrozenSet[tuple]:
    """What a comparison says, as literals that all hold: ("bound", variable,
    sign, number, strict) for sign * variable <= number, ("not", variable,
    number), or ("row", a, b). A "!=" of other expressions says nothing."""
    if a[0] == "const" and b[0] == "var":
        op, a, b = _FLIP[op], b, a
    simple = a[0] == "var" and b[0] == "const"
    far = b[2] if simple and len(b) == 3 else 0.0       # the decimal of the file is within this of the number
    if op == "!=":
        return frozenset([("not", a, b[1])] if simple and not far else [])
    out = []
    for sign, first, second in ((1.0, a, b), (-1.0, b, a)):
        if op == "==" or op[0] == ("<" if sign > 0 else ">"):
            if not simple:
                out.append(("row", first, second))
            elif far:       # a limit that is not the decimal itself is taken outward, and is not a strict one
                out.append(("bound", a, sign, float(np.nextafter(sign * b[1] + far, np.inf)), False))
            else:
                out.append(("bound", a, sign, sign * b[1], op in "<>"))
    return frozenset(out)


def _reduced(literals: FrozenSet[tuple], ends: Dict[tuple, float]) -> Optional[FrozenSet[tuple]]:
    """The same set with one bound per variable and side, or None when the
    bounds contradict each other. `ends` has the most that sign * variable
    can be in the box, for the inputs."""
    bounds: Dict[tuple, Tuple[float, bool]] = {}
    for kind, *rest in literals:
        if kind == "bound":
            variable, sign, number, strict = rest
            old = bounds.get((variable, sign), (np.inf, False))
            bounds[variable, sign] = min(old, (number, strict), key=lambda e: (e[0], not e[1]))
    for (variable, sign), (number, strict) in bounds.items():
        other, strict_too = bounds.get((variable, -sign), (np.inf, False))
        least = max(-other, -ends.get((variable, -sign), np.inf))           # sign * variable is at least this
        if number < least or (number == least and (strict or (strict_too and least == -other))):
            return None
        if number == -other and ("not", variable, sign * number) in literals:
            return None
    # What the box says already goes, except a strict bound at its end: that one can still contradict another.
    kept = {("bound", v, sign, *end) for (v, sign), end in bounds.items()
            if (ends.get((v, sign), np.inf), end[1]) > (end[0], False)}
    return frozenset(kept | {literal for literal in literals if literal[0] != "bound"})


def _least(sets) -> List[FrozenSet[tuple]]:
    """The sets of literals without those that contain another one."""
    kept: List[FrozenSet[tuple]] = []
    for literals in sorted(set(sets), key=len):
        if not any(other <= literals for other in kept):
            kept.append(literals)
    return kept


def unsafe_sets(assertions: Sequence[tuple], lb, ub, most: int = 1024) -> Tuple[List[Row], List[Tuple[int, ...]]]:
    """Rows, and sets of numbers of rows. A point of the box at which all
    assertions hold is in one of the sets: all its rows are at most 0.

    An empty list of sets says that no point of the box is unsafe. An empty
    set has no row that could be refuted.

    Raises:
        TooManySets: More than `most` sets are left at some point.
        ValueError: The formula has a part that is not known here.
    """
    lb, ub = (np.asarray(end, dtype=np.float64).reshape(-1) for end in (lb, ub))
    ends = {(("var", "in", i), sign): float(end)
            for i in range(lb.size) for sign, end in ((1.0, ub[i]), (-1.0, -lb[i]))}

    def small(sets):
        sets = _least(s for s in (_reduced(literals, ends) for literals in sets) if s is not None)
        if len(sets) > most:
            raise TooManySets(f"more than {most} sets")
        return sets

    def sets_of(node):
        op, parts = node[0], node[1:]
        if op == "or":
            return small(itertools.chain.from_iterable(map(sets_of, parts)))
        if op == "and":
            found = [frozenset()]
            for more in sorted(map(sets_of, parts), key=len):
                found = small(one | other for one in found for other in more)
            return found
        if op not in _FLIP:
            raise ValueError(f"unsupported boolean node in nonlinear spec: {op!r}")
        return small([_literals(op, *parts)])

    rows: Dict[Row, int] = {}
    sets = []
    for literals in sets_of(("and", *assertions)):
        chosen = []
        for kind, *rest in sorted(literals, key=repr):
            if kind == "not":
                continue
            if kind == "bound":
                variable, sign, end, _ = rest
                if ends.get((variable, sign), np.inf) <= end:
                    continue
                rest = (variable, ("const", end)) if sign > 0 else (("const", -end), variable)
            chosen.append(rows.setdefault(tuple(rest), len(rows)))
        sets.append(tuple(sorted(chosen)))
    return list(rows), _without_larger(sets)


def _without_larger(sets):
    """As `_least`, after the literals that need no row are gone."""
    return [tuple(sorted(s)) for s in _least(map(frozenset, sets))]


class _WithRows(nn.Module):
    """The loaded model with the rows as outputs, by the evaluator of the
    formulas. Only to compare with the operations."""

    def __init__(self, model: nn.Module, rows: Sequence[Row]):
        super().__init__()
        self.model, self.formulas = model, rows

    def forward(self, x):
        y = self.model(x).detach().double().reshape(-1).numpy()
        x = x.detach().double().reshape(-1).numpy()
        return torch.tensor([float(evaluate_ast(a, x, y)) - float(evaluate_ast(b, x, y)) for a, b in self.formulas],
                            dtype=torch.float64)


def _check_variables(rows: Sequence[Row], count: Dict[str, int]) -> None:
    def visit(node):
        if node[0] == "var":
            if node[2] >= count[node[1]]:
                raise ValueError(f"the property reads {'X' if node[1] == 'in' else 'Y'}[{node[2]}], "
                                 f"and the network has {count[node[1]]} entries there")
        elif node[0] != "const":
            for child in node[1:]:
                visit(child)
    for row in rows:
        for side in row:
            visit(side)


def lower_rows(model: nn.Module, input_shape, rows: Sequence[Row],
               reasons: Optional[list] = None) -> Optional[Tuple[GraphNet, nn.Module]]:
    """The operations from the input to a - b for each row (a, b), and a
    module that computes the same from the model, for `graph.agrees`. The
    bounds of the operations also hold for a run of the network in 32 bits.
    None when a part is not known; `reasons` receives it."""
    def outputs(reader, x, y):
        # The output is an operation of its own: what comes after it is not part of the run.
        y, count = reader.operation(y), y.b.size
        reader.ops[:] = with_errors_of_a_run(reader.ops)
        # The property is computed exactly. Where it repeats a step of the network, it must not take the rounded value.
        reader.known.clear()
        x, y = (reader.entries(j, np.arange(n), (n,)) for j, n in ((0, x.b.size), (y, count)))
        _check_variables(rows, {"in": x.b.size, "out": y.b.size})

        @functools.lru_cache(maxsize=None)
        def value(node):
            op = node[0]
            if op == "const":
                number = _constant([node[1]])
                if len(node) == 3 and node[2]:      # a decimal within node[2] of the number, as one rounding
                    number.b_size, number.k = np.maximum(number.b_size, node[2] * 2.0 ** 53), 1
                return number
            if op == "var":
                return (x if node[1] == "in" else y).rows(np.array([node[2]]), (1,))
            parts = [value(child) for child in node[1:]]
            if op == "-" and len(parts) == 1:
                return reader.sum(_constant([0.0]), parts[0], -1.0)
            step = {"+": lambda a, b: reader.sum(a, b, 1.0), "-": lambda a, b: reader.sum(a, b, -1.0),
                    "*": reader.product, "/": reader.quotient}.get(op)
            if step is None:
                raise Unsupported(f"the operation {op!r} in the property")
            return functools.reduce(step, parts)
        return reader.concatenation([reader.sum(value(a), value(b), -1.0) for a, b in rows], 0)

    failure: List[ValueError] = []

    def checked(reader, x, y):
        try:
            return outputs(reader, x, y)
        except ValueError as error:             # an error of the caller, not a part that is unknown
            failure.append(error)
            raise
    net = lower_graph(model, input_shape, reasons, checked)
    if failure:
        raise failure[0]
    return None if net is None else (net, _WithRows(model, rows))
