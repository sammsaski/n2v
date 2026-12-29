"""Long lists of regions are read as a whole. The result is that of the reader of single comparisons."""

import numpy as np
import pytest

from n2v.utils import vnnlib2
from n2v.utils.vnnlib2 import VNNLibParseError, read_property

HEAD = "\n".join([f"(declare-const X_{i} Real)" for i in range(4)] + [f"(declare-const Y_{i} Real)" for i in range(3)])
HEAD_2 = "(vnnlib-version <2.0>)\n(declare-network f\n(declare-input X real [1, 4])\n(declare-output Y real [3])\n)"


def _number(rng):
    x = float(rng.normal() * 10.0 ** rng.integers(-6, 6))
    return str(rng.choice([repr(x), f"{x:.3f}", f"{x:.2e}", f"{x:+.4E}", str(int(x)), "-0.0", "0", ".5", "3."]))


def _region(rng, names, outputs):
    cells = []
    for i in rng.integers(4, size=rng.integers(0 if outputs else 1, 9)):
        cells.append(f"({rng.choice(['<=', '>='])} {names[0][i]} {_number(rng)})")
    for i in rng.integers(3, size=outputs):
        cells.append(f"({rng.choice(['<=', '>='])} {names[1][i]} {_number(rng)})")
    rng.shuffle(cells)
    gap = str(rng.choice([" ", "\n", "  \n\t"]))
    return f"(and{gap}{gap.join(cells)}{rng.choice(['', ' '])})"


def _text(seed):
    rng = np.random.default_rng(seed)
    second = bool(seed % 2)
    names = ([f"X[0,{i}]" for i in range(4)], [f"Y[{i}]" for i in range(3)]) if second else (
        [f"X_{i}" for i in range(4)], [f"Y_{i}" for i in range(3)])
    lines, both = [], rng.random() < 0.7
    for table in range(rng.integers(1, 3)):
        parts = [_region(rng, names, rng.integers(1, 3) if both or table else 0) for _ in range(rng.integers(1, 7))]
        lines.append("(assert (or " + " ".join(parts) + "))")
    if seed % 5 == 0:                                       # an `or` over outputs alone
        lines.append("(assert (or " + " ".join(f"(and (<= {y} {_number(rng)}))" for y in names[1]) + "))")
    if not both or seed % 3 == 0:
        lines.append(f"(assert (<= {names[1][0]} 0.5))")
    lines += [f"(assert (>= {x} -50.5))" for x in names[0][:2]]
    rng.shuffle(lines)
    return (HEAD_2 if second else HEAD) + "\n; a comment\n" + "\n".join(lines) + "\n"


def _read(text, monkeypatch, start):
    monkeypatch.setattr(vnnlib2, "_TABLE_FROM", start)
    try:
        return read_property(text)
    except VNNLibParseError as error:
        return str(error)


def _same(a, b):
    if isinstance(a, vnnlib2.HalfSpace):
        return np.array_equal(a.G, b.G) and np.array_equal(a.g, b.g) and np.array_equal(
            np.signbit(a.g), np.signbit(b.g)) and str(a.strict) == str(b.strict)
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b) and np.array_equal(np.signbit(a), np.signbit(b))
    return a == b


def test_random_lists_of_regions(monkeypatch):
    read, wide, table, old = 0, 0, [], vnnlib2._Table.alternatives
    monkeypatch.setattr(vnnlib2._Table, "alternatives", lambda self, names: table.append(1) or old(self, names))
    for seed in range(300):
        text = _text(seed)
        one, two = _read(text, monkeypatch, 10**9), _read(text, monkeypatch, 0)
        assert _same(one, two), text
        read += isinstance(one, dict)
        wide += isinstance(one, dict) and any("outward" in pair for pair in one["pairs"])
    assert read > 250 and len(table) > 300 and wide > 200


@pytest.mark.parametrize("old,new", [
    ("(<= X_1 2.0)", "(< X_1 2.0)"), ("(<= X_1 2.0)", "(<= 2.0 X_1)"), ("(<= X_1 2.0)", "(<= X_1 X_2)"),
    ("(<= X_1 2.0)", "(= X_1 2.0)"), ("(<= X_1 2.0)", "(<= (* 2 X_1) 4.0)"), ("(<= X_1 2.0)", "(<= X_9 2.0)"),
    ("(<= X_1 2.0)", "(<= X_1 1e999)"), ("(<= X_1 2.0)", "(<= X_1 2.0.0)"), ("(<= X_1 2.0)", "(<= X_1 - 2.0)"),
    ("(<= X_1 2.0)", "(or (<= X_1 2.0) (>= X_1 3.0))"), ("(<= X_1 2.0)", "@"), ("(<= X_1 2.0)", "(<= X_1 @)"),
    ("(<= X_1 2.0)", ""), ("(<= X_1 2.0)", "(<= X_1 2.0) (and)"), ("(<= X_1 2.0)", "(<= (* Y_0 Y_1) 2.0)"),
    ("(and (>= X_1", "(or (>= X_1"), ("(and (>= X_1", "(an d (>= X_1"), ("(and (>= X_1", "((and (>= X_1"),
    ("(assert (or", "(assert (and"), ("(assert (or", "(assert (or (<= X_0 1)"), ("(assert (or", "(assert ("),
    ("(assert (or", ") (assert (or"), ("(assert (or", "x (assert (or"), ("(assert (or", "(asser (or")])
def test_another_form_is_left_to_the_reader_of_single_comparisons(monkeypatch, old, new):
    text = HEAD + ("\n(assert (or (and (>= X_0 -1.0) (<= X_0 1.0) (<= Y_0 0.0)) "
                   "(and (>= X_1 -2.0) (<= X_1 2.0) (>= Y_1 0.25) (<= Y_2 -0.0))))\n")
    assert text.count(old) == 1
    changed = text.replace(old, new)
    one, two = _read(changed, monkeypatch, 10**9), _read(changed, monkeypatch, 0)
    assert _same(one, two), (one, two)
    assert _same(_read(text, monkeypatch, 10**9), _read(text, monkeypatch, 0))
