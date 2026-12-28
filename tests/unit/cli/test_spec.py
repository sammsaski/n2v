"""The query of `n2v verify`: what is read, what is refused, and what is handed to n2v's reader."""

import time
from fractions import Fraction

import numpy as np
import pytest

from n2v.cli import spec
from n2v.utils.vnnlib2 import read_property

BOX = ("(assert (and (>= X[0,0] 0.0) (<= X[0,0] 1.0)))\n"
       "(assert (and (>= X[0,1] 0.0) (<= X[0,1] 1.0)))\n")


@pytest.mark.parametrize("header", [
    "(vnnlib-version <2.0>)", "(vnnlib-version <2.1>)", "(vnnlib-version 2.0)",
    "; (vnnlib-version <1.0>)\n\n( vnnlib-version ; the version\n <2.1> )"])
def test_versions_that_are_read(make_query, header, capfd):
    """A 2.1 query refused, a comment taken for the header, or the parser's warning about 2.1 on every run."""
    query = spec.load_query(make_query(BOX, header=header))
    assert [n.name for n in query.networks] == ["N"]
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("header", [
    "", "; (vnnlib-version <2.1>)", "(vnnlib-version <1.0>)", "(vnnlib-version <2.2>)", "(vnnlib-version <2.10>)",
    "(vnnlib-version <3.0>)", "(vnnlib-version 2.1)", "(vnnlib-version 2.0>)"])
def test_versions_that_are_refused(make_query, header):
    """A version outside `supports --vnnlib-versions` answered as if it were 2.1. The parser itself takes 2.2."""
    with pytest.raises(spec.CLIError, match="vnnlib-version|not supported"):
        spec.load_query(make_query(BOX, header=header))


def test_a_missing_header_is_found_at_once(make_query):
    """A search for the header that tries every split of the blank lines before it: 34 of them took minutes."""
    began = time.perf_counter()
    with pytest.raises(spec.CLIError):
        spec.load_query(make_query(BOX, header="; a comment\n" + "\n" * 5000 + "(declare-const X_0 Real)"))
    assert time.perf_counter() - began < 5


def test_text_that_the_standard_allows_and_the_parser_does_not(make_query):
    """Integers as real numbers, white space after a parenthesis and a query without asserts refused, or an integer
    changed inside a comment, a shape or an index."""
    query = spec.load_query(make_query("( assert (<= X[0, 1] 1)) ; 7 (8)\n(assert (>= (* 2 Y[0 , 0]) -3))",
                                       x="[1, 2]"))
    text = spec.engine_text(query)
    assert "(assert (<= X[0,1] 1.0))" in text and "(assert (>= (* 2.0 Y[0,0]) -3.0))" in text
    assert spec.load_query(make_query("; nothing is asked")).assertions == []


@pytest.mark.parametrize("dtype", ["float32", "float64", "int8"])
def test_another_type_than_real_is_refused_with_the_reason(make_query, dtype):
    """Section 6.3.2 (3). vnnlib 1.2 refuses 0.1 as a float32 number before the type is looked at, with a message per
    number that does not say what to do."""
    with pytest.raises(spec.CLIError, match=f"{dtype}.*declare.*`real`"):
        spec.load_query(make_query("(assert (<= X[0,0] 0.1))", dtype=dtype))


@pytest.mark.parametrize("asserts, reason", [
    ("(assert (<= Z[0,0] 1.0))", "parser refuses"),
    ("(assert (<= X[0,2] 1.0))", "parser refuses"),
    ("(assert (<= X[0,-1] 1.0))", "negative index"),
    ("(assert (<= \u00e9 1.0))", "parser refuses"),
    ("(assert (<= X[0,0] 1.0)", "parser refuses")])
def test_wrong_queries_are_refused_with_a_message(make_query, asserts, reason):
    """A traceback, or an answer to a query that has none."""
    with pytest.raises(spec.CLIError, match=reason):
        spec.load_query(make_query(asserts))


def test_a_name_declared_twice_is_refused(tmp_path):
    """Two networks of one name. The parser takes them, and both would get the file of one --network option."""
    path = tmp_path / "twice.vnnlib"
    path.write_text("(vnnlib-version <2.1>)\n"
                    "(declare-network N (declare-input A real [1]) (declare-output B real [1]))\n"
                    "(declare-network N (declare-input C real [1]) (declare-output D real [1]))\n"
                    "(assert (<= A[0] C[0]))\n")
    with pytest.raises(spec.CLIError, match="N is declared more than once"):
        spec.load_query(str(path))


def test_a_comment_may_hold_any_byte(tmp_path):
    """A Latin-1 letter in a comment that ends the run with a UnicodeDecodeError."""
    path = tmp_path / "latin.vnnlib"
    path.write_bytes(b"(vnnlib-version <2.1>) ; caf\xe9\r\n(declare-network N (declare-input X real []) "
                     b"(declare-output Y real []))\r\n(assert (<= X 1.0))\r\n")
    assert spec.load_query(str(path)).tensors[0].shape == ()


def _networks(*names, relation=""):
    first, *others = [spec.Network(n) for n in names]
    for other in others:
        other.relation = (relation, first.name) if relation else None
    return spec.Query([first, *others], [])


def test_every_network_gets_the_file_of_its_own_option(tmp_path):
    """Files bound by position instead of by name, or a path cut at an equals sign."""
    a, b = tmp_path / "a=1.onnx", tmp_path / "b.onnx"
    a.touch(), b.touch()
    assert spec.resolve_networks(_networks("f", "g"), [f"g={b}", f"f={a}"]) == {"f": str(a), "g": str(b)}
    assert spec.resolve_networks(_networks("f", "g", relation="equal-to"), [f"f={a}"]) == {"f": str(a), "g": str(a)}


@pytest.mark.parametrize("options, reason", [
    ([], "'f' has no --network"), (["f={0}"], "'g' has no --network"), (["f={0}", "g={0}", "h={0}"], "names 'h'"),
    (["f={0}", "f={0}", "g={0}"], "more than once"), (["{0}", "g={0}"], "NAME=PATH"),
    (["f={0}x", "g={0}"], "not found")])
def test_files_that_do_not_match_the_networks(tmp_path, options, reason):
    """Section 6.3.2 (1): too few or too many ONNX files must be an error."""
    (tmp_path / "net.onnx").touch()
    with pytest.raises(spec.CLIError, match=reason):
        spec.resolve_networks(_networks("f", "g"), [o.format(tmp_path / "net.onnx") for o in options])


def test_a_copy_takes_no_file(tmp_path):
    """Section 6.3: an equal-to network has no --network option, so a second file for it is one too many."""
    (tmp_path / "net.onnx").touch()
    path = tmp_path / "net.onnx"
    with pytest.raises(spec.CLIError, match="equal-to 'f'"):
        spec.resolve_networks(_networks("f", "g", relation="equal-to"), [f"f={path}", f"g={path}"])


def test_the_text_for_the_reader(make_query):
    """`!=`, which the reader refuses on inputs, and a query that names no output, which it refuses as a whole."""
    text = spec.engine_text(spec.load_query(make_query("(assert (!= X[0,0] 0.5))")))
    assert "(assert (or (< X[0,0] 0.5) (> X[0,0] 0.5)))" in text
    assert "(assert (<= Y[0,0] Y[0,0]))" in text
    assert "Y[0,0] Y[0,0]" not in spec.engine_text(spec.load_query(make_query("(assert (<= Y[0,1] 0.5))")))


@pytest.mark.parametrize("number", ["0.5", "-3.0", "0.1", "-0.012", "0.30000001192092896", "123456789012345678.9",
                                    "0.00000000000000000000000000000000000012345", "-0.12345678901234567890123456789"])
def test_an_exact_number_is_the_number(number):
    """A decimal rounded inward, which turns a satisfiable query into an unsat. Every number of the term has to be a
    float64 number, since the reader rounds the others to the nearest one."""
    def value(term):
        if isinstance(term, str):
            assert Fraction(float(term)) == Fraction(term)
            return Fraction(term)
        first, *others = [value(t) for t in term[1:]]
        for v in others:
            first = {"+": first + v, "*": first * v, "/": first / v}[term[0]]
        return first if others else -first

    def read(words):
        word = words.pop(0)
        if word != "(":
            return word
        items = []
        while words[0] != ")":
            items.append(read(words))
        words.pop(0)
        return items

    term = spec.exact_number(number).replace("(", "( ").replace(")", " )").split()
    assert value(read(term)) == Fraction(number)


def test_the_proof_box_holds_every_accepted_input(make_query):
    """The reader's nearest float64 of 0.1 lies above 0.1, so a box that starts there leaves the point 0.1 out."""
    query = spec.load_query(make_query("(assert (== X[0,0] 0.1))\n(assert (== X[0,1] 0.3))\n(assert (<= Y[0,0] -0.7))"))
    prop = read_property(spec.engine_text(query, spec.exact_number))
    for low, high, exact in zip(prop["lb"], prop["ub"], ("0.1", "0.3")):
        assert Fraction(float(low)) < Fraction(exact) < Fraction(float(high))
    assert Fraction(float(prop["pairs"][0]["prop"][0]["Hg"].g[0, 0])) >= Fraction("-0.7")


def test_satisfies_reads_the_printed_decimals(make_query):
    """An input fixed at 0.1 rejected because the float64 nearest to 0.1 is another number, and each operator."""
    query = spec.load_query(make_query(
        "(assert (== X[0,0] 0.1))\n(assert (!= X[0,1] 0.1))\n"
        "(assert (or (< Y[0,0] 0.0) (>= (- Y[0,1] 1.0 X[0,0]) 0.5)))\n"
        "(assert (<= (* 2.0 X[0,0] (+ X[0,1] Y[0,0])) (- -0.4)))"))
    assert spec.satisfies(query, {"X": ["0.1", "2.0"], "Y": ["0.0", "1.6"]})
    assert not spec.satisfies(query, {"X": ["0.1", "2.0"], "Y": ["0.0", "1.5999999999999999"]})
    assert not spec.satisfies(query, {"X": ["0.1", "0.1"], "Y": ["-1.0", "0.0"]})
    assert not spec.satisfies(query, {"X": ["0.1", "2.1"], "Y": ["0.0", "1.6"]})


def test_printed_values(make_query):
    """A value with an exponent, which VNN-LIB cannot read back, and a long decimal of the query that comes back as
    another number."""
    assert spec.decimals(np.array([1.0, 1e-7, -2.5e17, 0.1])) == ["1.0", "0.0000001", "-250000000000000000.0", "0.1"]
    long = "0.0627451017498970031738281250000001"
    query = spec.load_query(make_query(f"(assert (== X[0,0] {long}))"))
    assert spec.input_decimals(query, np.array([float(long), -float(long), 0.25])) == [long, "-" + long, "0.25"]


def test_a_number_of_the_query_goes_before_its_opposite(make_query):
    """An input fixed at 0.0 printed as -0.0, or at 0.1 printed as the opposite of another number of the query."""
    query = spec.load_query(make_query("(assert (== X[0,0] 0.0))\n(assert (== X[0,1] 0.1))\n"
                                       "(assert (<= Y[0,0] -0.10000000000000000001))"))
    assert spec.input_decimals(query, np.array([0.0, 0.1])) == ["0.0", "0.1"]
    assert spec.decimals(np.array([-0.0])) == ["0.0"]


def test_the_assignment_of_the_standard():
    """Section 6.3.1: the example of the standard, with its order over two networks, a hidden node and row-major
    values."""
    def tensor(name, *shape):
        return spec.Tensor(name, "real", shape)
    query = spec.Query([
        spec.Network("f", None, [tensor("A", 2, 2), tensor("B", 1)], [tensor("H", 1, 2)], [tensor("Y", 1)]),
        spec.Network("g", None, [tensor("C", 2, 2)], [], [tensor("Z")])], [])
    values = {"Z": ["0.0"], "C": ["1.0", "0.3", "0.4", "0.2"], "Y": ["0.1"], "H": ["0.5", "0.3"], "B": ["-1.0"],
              "A": ["0.5", "0.3", "0.4", "0.2"]}
    assert spec.assignment_lines(query, values) == (
        "A real [2,2]|0.5|0.3|0.4|0.2|B real [1]|-1.0|H real [1,2]|0.5|0.3|Y real [1]|0.1|"
        "C real [2,2]|1.0|0.3|0.4|0.2|Z real []|0.0").split("|")


def test_a_folder_that_cannot_be_written_is_found_first(tmp_path):
    """A sat that is lost after a long run because its folder cannot be made."""
    (tmp_path / "file").touch()
    spec.check_folder(str(tmp_path / "new" / "folder"))
    assert not (tmp_path / "new").exists()
    with pytest.raises(spec.CLIError, match="not a folder"):
        spec.check_folder(str(tmp_path / "file" / "folder"))
