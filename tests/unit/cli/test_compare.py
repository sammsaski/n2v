"""`n2v compare`: what changed between two tables of `n2v batch`."""

import csv
import json

import pytest

from n2v.cli import vnnlib_cli
from n2v.cli.batch import COLUMNS


@pytest.fixture
def table(tmp_path):
    """A writer of tables: table(name, {(vnnlib, repeat): (verdict, seconds)}, **settings)."""
    def write(name, rows, **settings):
        path = tmp_path / f"{name}.csv"
        with open(path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            for (vnnlib, repeat), (verdict, seconds) in rows.items():
                writer.writerow(["net.onnx", vnnlib, "60", repeat, verdict, seconds, "", "a note", ""])
        if settings:
            path.with_name(f"{name}.settings.json").write_text(json.dumps(settings))
        return str(path)
    return write


def _compare(capsys, *arguments):
    code = vnnlib_cli.main(["compare", *arguments])
    return code, capsys.readouterr().out


def test_gains_losses_and_times(table, capsys):
    old = table("old", {("a", 0): ("sat", 1.0), ("b", 0): ("unsat", 10.0), ("c", 0): ("timed-out", 60.0),
                        ("d", 0): ("unsat", 5.0), ("e", 0): ("unknown", 2.0)})
    new = table("new", {("a", 0): ("sat", 1.5), ("b", 0): ("unsat", 4.0), ("c", 0): ("unsat", 30.0),
                        ("d", 0): ("memory", 9.0), ("e", 0): ("error", 0.1)})
    code, out = _compare(capsys, old, new)
    assert code == 0
    lines = {line.split("  ")[0]: line.split()[-2:] for line in out.splitlines()}
    assert lines["sat"] == ["1", "1"] and lines["unsat"] == ["2", "2"] and lines["error"] == ["0", "1"]
    assert "1 gained\n  net.onnx c: timed-out (60.0 s), now unsat (30.0 s)" in out
    assert "1 lost\n  net.onnx d: unsat (5.0 s), now memory (9.0 s)" in out
    assert "no contradiction" in out
    # a and b are answered in both tables.
    assert "2 answered in both: 11.0 s, now 5.5 s" in out


def test_a_contradiction_comes_first_and_gives_exit_code_1(table, capsys):
    code, out = _compare(capsys, table("old", {("a", 0): ("sat", 1.0), ("b", 0): ("unsat", 1.0)}),
                         table("new", {("a", 0): ("unsat", 1.0), ("b", 0): ("unsat", 1.0)}))
    assert code == 1 and out.startswith("1 CONTRADICTION: sat and unsat for the same question")
    assert "net.onnx a: sat, now unsat" in out


def test_a_contradiction_between_repeats_of_one_table(table, capsys):
    """The run of one seed says sat, that of another seed unsat. One of them is wrong."""
    code, out = _compare(capsys, table("old", {("a", 0): ("unknown", 1.0), ("a", 1): ("unknown", 1.0)}),
                         table("new", {("a", 0): ("sat", 1.0), ("a", 1): ("unsat", 1.0)}))
    assert code == 1 and "net.onnx a: sat and unsat in the second table" in out


def test_repeats_are_compared_one_by_one(table, capsys):
    code, out = _compare(capsys, table("old", {("a", 0): ("sat", 1.0), ("a", 1): ("unknown", 1.0)}),
                         table("new", {("a", 0): ("unknown", 1.0), ("a", 1): ("sat", 1.0)}))
    assert code == 0 and "1 gained\n  net.onnx a, run 1: unknown" in out and "1 lost\n  net.onnx a: sat" in out


def test_questions_of_one_table_only_and_other_settings_are_named(table, capsys):
    old = table("old", {("a", 0): ("sat", 1.0), ("b", 0): ("sat", 1.0)}, verify={"timeout": 60.0}, jobs=1)
    new = table("new", {("a", 0): ("sat", 1.0), ("c", 0): ("sat", 1.0), ("d", 0): ("sat", 1.0)},
                verify={"timeout": 90.0, "seed": 3}, jobs=1)
    _, out = _compare(capsys, old, new)
    assert "1 question is only in the first table, 2 are only in the second" in out
    assert "timeout: 60.0, now 90.0" in out and "seed: None, now 3" in out and "jobs" not in out
    # Only a question of both tables can be lost or gained.
    assert "0 gained" in out and "0 lost" in out


def test_one_changed_option_of_a_method_is_one_line(table, capsys):
    methods = [{"falsify": {"method": "strong", "n_steps": 50}}, "backward"]
    other = [{"falsify": {"method": "strong", "n_steps": 70}}, "backward"]
    _, out = _compare(capsys, table("old", {("a", 0): ("sat", 1.0)}, verify={"methods": methods}),
                      table("new", {("a", 0): ("sat", 1.0)}, verify={"methods": other}))
    assert out.endswith("other settings\n  methods 1 falsify n_steps: 50, now 70\n")


@pytest.mark.parametrize("text", ["", "name,price\nbread,3\n"])
def test_a_file_that_is_no_table_is_refused(text, table, tmp_path, capsys):
    (tmp_path / "other.csv").write_text(text)
    with pytest.raises(SystemExit) as stop:
        vnnlib_cli.main(["compare", table("old", {}), str(tmp_path / "other.csv")])
    assert stop.value.code == 2 and "other.csv" in capsys.readouterr().err


def test_a_missing_file_is_refused(table, tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        vnnlib_cli.main(["compare", str(tmp_path / "none.csv"), table("new", {})])
    assert stop.value.code == 2 and "none.csv" in capsys.readouterr().err


OFFICIAL = """\
acas,repo/benchmarks/acas/2.0/onnx/a.onnx,repo/benchmarks/acas/2.0/vnnlib/p1.vnnlib,.01,unsat,3.5
acas,repo/benchmarks/acas/2.0/onnx/a.onnx,repo/benchmarks/acas/2.0/vnnlib/p2.vnnlib,.01,run_instance_timeout,117.0
acas,repo/benchmarks/acas/2.0/onnx/sub/b.onnx,repo/benchmarks/acas/2.0/vnnlib/p1.vnnlib,.01,error_exit_code_1,1.0
pair,"[('f', 'repo/benchmarks/pair/2.0/onnx/x/a.onnx'), ('g', 'repo/benchmarks/pair/2.0/onnx/a.onnx')]",\
repo/benchmarks/pair/2.0/vnnlib/q.vnnlib,.01,sat,2.0
other,repo/benchmarks/other/2.0/onnx/c.onnx,repo/benchmarks/other/2.0/vnnlib/p1.vnnlib,.01,sat,2.0
"""


def _batch_table(tmp_path, rows):
    path = tmp_path / "own.csv"
    with open(path, "w", newline="") as file:
        csv.writer(file).writerows([COLUMNS, *([onnx, vnnlib, "60", 0, verdict, seconds, "", "", ""]
                                               for onnx, vnnlib, verdict, seconds in rows)])
    return str(path)


def test_an_official_table_of_the_competition(tmp_path, capsys):
    """It has no header, and its paths begin in another folder. A list for one benchmark has only that one."""
    (tmp_path / "results.csv").write_text(OFFICIAL)
    own = _batch_table(tmp_path, [
        ("onnx/a.onnx", "vnnlib/p1.vnnlib", "unsat", 1.5), ("onnx/a.onnx", "vnnlib/p2.vnnlib", "unsat", 2.0),
        ("./onnx/sub/b.onnx", "vnnlib/p1.vnnlib", "error", 2.0),
        ("[('f', 'onnx/x/a.onnx'), ('g', 'onnx/a.onnx')]", "vnnlib/q.vnnlib", "sat", 1.0)])
    code, out = _compare(capsys, str(tmp_path / "results.csv"), own)
    assert code == 0 and "no contradiction" in out
    assert "1 gained\n  a.onnx p2.vnnlib: timed-out (117.0 s), now unsat (2.0 s)" in out
    assert "2 answered in both: 5.5 s, now 2.5 s" in out
    assert "c.onnx" not in out and "only in the" not in out       # nothing of the benchmark `other` was asked
    assert {line.split()[0]: line.split()[1:] for line in out.splitlines() if line.startswith("error")} == {
        "error": ["1", "1"]}


def test_an_official_table_that_contradicts(tmp_path, capsys):
    (tmp_path / "results.csv").write_text(OFFICIAL)
    code, out = _compare(capsys, _batch_table(tmp_path, [("onnx/a.onnx", "vnnlib/p1.vnnlib", "sat", 1.5)]),
                         str(tmp_path / "results.csv"))
    assert code == 1 and "a.onnx p1.vnnlib: sat, now unsat" in out
    assert "0 questions are only in the first table, 2 are only in the second" in out


def test_two_official_tables(tmp_path, capsys):
    (tmp_path / "a.csv").write_text(OFFICIAL)
    (tmp_path / "b.csv").write_text(OFFICIAL.replace("run_instance_timeout", "no_result_in_file"))
    code, out = _compare(capsys, str(tmp_path / "a.csv"), str(tmp_path / "b.csv"))
    assert code == 0 and "3 answered in both" in out and "0 lost" in out


def test_one_name_for_questions_of_two_benchmarks_is_refused(tmp_path, capsys):
    (tmp_path / "a.csv").write_text(OFFICIAL.replace("onnx/c.onnx", "onnx/a.onnx"))
    with pytest.raises(SystemExit):
        vnnlib_cli.main(["compare", str(tmp_path / "a.csv"), str(tmp_path / "a.csv")])
    assert "acas/2.0 and in repo/benchmarks/other/2.0" in capsys.readouterr().err


def test_an_unknown_word_of_an_official_table_is_an_error(tmp_path, capsys):
    """Never a silent `unknown`: a new word for an answer would be lost."""
    (tmp_path / "a.csv").write_text(OFFICIAL.replace("no_result", "x").replace(",sat,", ",violated,"))
    with pytest.raises(SystemExit):
        vnnlib_cli.main(["compare", str(tmp_path / "a.csv"), str(tmp_path / "a.csv")])
    assert "violated" in capsys.readouterr().err


def test_tables_without_a_common_question_are_refused(table, tmp_path, capsys):
    """"No contradiction" would be a comfort without any reason."""
    (tmp_path / "results.csv").write_text(OFFICIAL)
    for other in (str(tmp_path / "results.csv"), table("new", {("b", 0): ("sat", 1.0)})):
        with pytest.raises(SystemExit):
            vnnlib_cli.main(["compare", table("old", {("a", 0): ("sat", 1.0)}), other])
        printed = capsys.readouterr()
        assert "no question in common" in printed.err and printed.out == ""


def test_equal_file_names_in_two_folders_are_two_questions(tmp_path, capsys):
    lines = ("b,r/b/2.0/onnx/{}a.onnx,r/b/2.0/vnnlib/p.vnnlib,.01,{},1.0\n".format(*x) for x in
             (("", "sat"), ("sub/", "unsat")))
    (tmp_path / "results.csv").write_text("".join(lines))
    code, out = _compare(capsys, str(tmp_path / "results.csv"), str(tmp_path / "results.csv"))
    assert code == 0 and "2 answered in both" in out


def test_a_question_that_an_official_list_holds_twice(tmp_path, capsys):
    """Some lists of the competition do. The two rows are two runs, and their answers have to agree."""
    line = "b,r/b/2.0/onnx/a.onnx,r/b/2.0/vnnlib/p.vnnlib,.01,{},1.0\n"
    (tmp_path / "a.csv").write_text(line.format("unsat") + line.format("unknown"))
    (tmp_path / "b.csv").write_text(line.format("unsat") + line.format("sat"))
    code, out = _compare(capsys, str(tmp_path / "a.csv"), str(tmp_path / "b.csv"))
    assert code == 1 and "a.onnx p.vnnlib: sat and unsat in the second table" in out
    assert "1 gained\n  a.onnx p.vnnlib, run 1: unknown (1.0 s), now sat (1.0 s)" in out
