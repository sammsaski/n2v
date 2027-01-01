"""The settings of a command: flags and a TOML file fill the settings classes of the Python API."""

import inspect
import json

import pytest

import n2v
from n2v import FalsifyConfig, ReachConfig
from n2v.cli.settings import DEFAULT_METHODS, UsageError, read_config, read_methods, to_json, verify_options


@pytest.fixture
def toml(tmp_path):
    def write(text):
        path = tmp_path / "run.toml"
        path.write_text(text)
        return str(path)
    return write


EXACT = ReachConfig(method="exact", bounds_prepass="interval")
BOX = {"counterexample_box": "input_type"}      # as the checker of the competition reads a box


def test_a_method_is_a_name_or_a_name_with_the_options_of_its_class():
    assert read_methods(["falsify", {"falsify": {"method": "strong", "n_steps": 7}}, "backward", "approx",
                         {"approx": {"relax_method": "area", "relax_factor": 0.5}}]) == (
        FalsifyConfig(), FalsifyConfig(method="strong", n_steps=7), "backward", ReachConfig(method="approx"),
        ReachConfig(method="approx", relax_method="area", relax_factor=0.5))


def test_the_exact_method_takes_the_workers_of_the_command_unless_the_file_says_otherwise():
    parallel = ReachConfig(method="exact", bounds_prepass="interval", parallel=True, n_workers=4)
    assert read_methods(["exact", {"exact": {}}]) == (EXACT, EXACT)
    assert read_methods(["exact", {"exact": {}}], workers=4) == (parallel, parallel)
    assert read_methods([{"exact": {"n_workers": 4}}]) == (parallel,)
    assert read_methods([{"exact": {"parallel": False, "n_workers": 1, "bounds_prepass": "none"}}], workers=4) == (
        ReachConfig(method="exact"),)


@pytest.mark.parametrize("methods, words", [
    ([], "methods is empty"), ("falsify", "a list"), (["magic"], "magic"), ([3], "3"),
    ([{"falsify": {}, "exact": {}}], "one method"), ([{"exact": 3}], "table"), ([{"backward": {"a": 1}}], "no options"),
    ([{"split": {"a": 1}}], "no options"),
    ([{"exact": {"paralel": True}}], "paralel"), ([{"falsify": {"n_samples": -1}}], "n_samples"),
    ([{"approx": {"method": "exact"}}], "method"), ([{"approx": {"relax_method": "magic"}}], "relax_method")])
def test_wrong_methods_are_refused_with_their_name(methods, words):
    with pytest.raises(UsageError, match=words):
        read_methods(methods)


def test_a_flag_overrides_the_file(toml):
    path = toml('timeout = 60\nseed = 3\nmethods = ["approx", "exact"]\nproof_box = "as_written"\n')
    options = verify_options(read_config(path, {"timeout", "seed", "methods", "proof_box"}), timeout=5.0, seed=None,
                             methods=None)
    assert options == {**BOX, "timeout": 5.0, "seed": 3, "proof_box": "as_written",
                       "methods": (ReachConfig(method="approx"), EXACT)}
    assert verify_options({}, timeout=None, seed=None, methods="falsify, exact") == {
        **BOX, "methods": (FalsifyConfig(), EXACT)}
    assert verify_options({"counterexample_box": "as_written"}, methods="exact") == {
        "counterexample_box": "as_written", "methods": (EXACT,)}
    assert verify_options({}) == {
        **BOX, "methods": (FalsifyConfig(), "split", "backward", ReachConfig(method="approx"), EXACT)}
    assert DEFAULT_METHODS == (*inspect.signature(n2v.verify).parameters["methods"].default, "exact")


@pytest.mark.parametrize("text, words", [
    ("timeuot = 5", "timeuot"), ("timeout = ", "run.toml"), ('timeout = "5"', "timeout"), ("timeout = 0", "timeout"),
    ("timeout = -1.5", "timeout"), ("seed = 1.5", "seed"), ("seed = -1", "seed"), ("seed = true", "seed"),
    ('proof_box = "inner"', "proof_box")])
def test_a_wrong_file_is_refused_before_the_work(text, words, toml):
    with pytest.raises(UsageError, match=words):
        verify_options(read_config(toml(text), {"timeout", "seed", "methods", "proof_box"}))


def test_a_file_that_is_not_there(tmp_path):
    with pytest.raises(UsageError, match="nothing.toml"):
        read_config(str(tmp_path / "nothing.toml"), {"timeout"})


def test_the_stored_settings_give_the_same_settings_again():
    options = verify_options({"methods": ["falsify", "backward", {"exact": {"layer_methods": {"Sigmoid": "approx"}}}],
                              "timeout": 2.5, "seed": 4})
    stored = json.loads(json.dumps(to_json(options)))
    assert stored["methods"][2]["exact"]["layer_methods"] == {"Sigmoid": "approx"}
    # A default can change with the version, so it is stored.
    assert stored["methods"][0]["falsify"]["n_steps"] == FalsifyConfig().n_steps
    assert verify_options(stored) == options == verify_options(stored, workers=8)


def test_the_methods_without_options_are_names():
    assert read_methods(["split", {"split": {}}, "backward"]) == ("split", "split", "backward")
