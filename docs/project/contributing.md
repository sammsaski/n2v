# Contributing

This page is for a contributor to the library. It covers how the code is laid out, how a layer gets a rule, and how the tests and this site are run.

## Set up

Clone the repository, then install the package with the packages the tests need:

```bash
git clone --recurse-submodules https://github.com/sammsaski/n2v.git
cd n2v
pip install -e third_party/onnx2torch -e ".[dev]"
```

The `dev` extra adds pytest and the packages the tests need, among them highspy.

## How the library is laid out

| Path | What it holds |
|---|---|
| `n2v/__init__.py` | the public names, listed in `n2v.__all__` |
| `n2v/nn/reach.py` | `n2v.reach`, `ReachConfig`, and the graph walk that maps sets through a traced model one node at a time |
| `n2v/nn/neural_network.py` | `NeuralNetwork`: the wrapper of a model, its printed table of layers, and `NeuralNetwork.from_onnx` |
| `n2v/_api/` | `n2v.verify`, `n2v.falsify` and `n2v.check_support` |
| `n2v/cli/` | the `n2v` command. `capabilities.py` holds what `n2v supports` prints, and a new rule for an ONNX operator needs an entry there |
| `n2v/reachability/registry.py` | `RULES`, the table of rules, and `layer_word`, which gives the word of a layer module (`'ReLU'`, `'Conv2d'`, ...) |
| `n2v/reachability/rule.py` | what every rule receives, `NodeInputs` and `RuleOptions` |
| `n2v/nn/layer_ops/dispatcher.py` | `reach_layer`: looks up the rule of one layer in `RULES` and applies it |
| `n2v/nn/layer_ops/<layer>_reach.py`, `n2v/reachability/layers/<layer>.py` | the rules, one file per layer type. A file whose name starts with an underscore holds helpers that several layer types share |
| `n2v/sets/` | the set types, one file each |
| `n2v/specs/` | `Spec` and `InputRegion`, the specification of a network |
| `n2v/utils/` | the ONNX and VNN-LIB loaders, the linear programs, the search for counterexamples |
| `n2v/probabilistic/` | the probabilistic methods |
| `n2v/results.py` | what a run returns, `ReachResult` with its record, `VerifyResult`, `SupportReport` |
| `n2v/config.py`, `n2v/errors.py` | the settings and the names of the LP solvers. The error types, `UnsupportedError` among them |

The library reports through the `logging` module. The record of a run, for example, goes to the logger `n2v.nn.reach` at level INFO. The scripts under `examples/` print.

## Rules

A rule maps a list of sets through one layer. Every rule has the same signature:

```text
rule(layer, sets, node, options) -> list of sets
```

`layer` is the module, `sets` the input sets, `node` a `NodeInputs` with what the node carries besides the sets (other operands, shapes, constants), and `options` a `RuleOptions` with the options of the run.

A rule is named `<layer>_<set>_<method>`, for example `relu_star_exact`. The method word states what the rule returns in real arithmetic, with `exact` for the image of the set, `approx` for a set that contains the image. The record of a run counts a layer as exact when the name of its rule ends in `_exact`, and calls the result exact when every layer is. A rule that over-approximates is therefore never named exact, nor filed under `'exact'` in the table.

The table `RULES` in `n2v/reachability/registry.py` holds one row per rule, keyed by the layer word, the class of the set and the method:

```text
('ReLU', Star, 'exact'): relu_star_exact,
('ReLU', Star, 'approx'): relu_star_approx,
('ReLU', ImageStar, 'exact'): relu_star_exact,
```

An image set has rows of its own. Where the rule of the flat set also answers the image set, both rows name the same function. Where a cell has only an exact rule, that rule also answers a request for `'approx'`. A layer word and a set class with no row are refused with `UnsupportedError`. n2v never falls back to another method without saying so.

## Add a rule for a layer

1. Find the word of the layer with `layer_word(module)` in `n2v/reachability/registry.py`. It returns `None` for a module that no rule knows. Add a branch for the new module class there.
2. Write the rule in the file of its layer type, under `n2v/nn/layer_ops/` or `n2v/reachability/layers/`, with the signature above and a name of the form `<layer>_<set>_<method>`. A set that the rule cannot answer is refused with an `UnsupportedError` whose message names the fix.
3. Add its row to `RULES`.
4. Check that the walk finds it. `n2v.check_support(model, method=..., set_type=...)` prints the rule of every layer without a run.
5. Add the cell to the support table written out in `tests/contracts/test_reach_coverage.py`. The test `test_the_support_table_is_the_recorded_one` fails when a rule is added, dropped or filed under another method without that table changing with it.
6. Add a soundness test under `tests/soundness/`, following the section "A soundness cell" of `tests/README.md`: the computed sets must contain the output of the model on sample points, checked against an oracle that is not n2v.

A layer that reaches the walk as a torch function rather than a module is turned into a module by `_function_node_to_module` in `n2v/nn/reach.py`: the functions of the map `FUNCTION_TO_MODULE_CLS` (`torch.relu`, `F.relu`, `torch.sigmoid`, `torch.tanh`), `F.leaky_relu` and `torch.flatten`. A new function of this kind needs an entry there.

## Tests

The tests are under `tests/`, grouped by what they check, with `contracts/` (the public promises), `soundness/` (the sets of every rule contain the true outputs), `unit/`, `integration/` and `differential/`. `tests/README.md` describes each group, the oracles the tests are checked against, and how to write a test.

```bash
pytest                                               # the default tier
pytest -n auto                                       # the same on every core
pytest tests/soundness/test_soundness_relu_cells.py  # one file
pytest -k "relu and exact"                           # the tests whose name matches
pytest -m slow                                       # the slow tier
```

The default tier leaves out the tests marked `slow`, `gpu` and `corpus` (the last needs the external VNN-COMP benchmark corpus). Warnings are errors. `pytest.ini` turns every warning into a failure except the ones it lists. Run single files while you work and the default tier before you propose a change.

## This site

The pages are MyST Markdown under `docs/`. The API pages are reStructuredText. Build the site with:

```bash
pip install -r docs/requirements.txt
sphinx-build docs docs/_build/html
```

The build does not run the examples. The printed outputs, figures and tables that the pages include are files under `docs/_generated/` and `docs/_static/figures/`, written by `docs/regenerate.py`:

```bash
python docs/regenerate.py                   # everything
python docs/regenerate.py tutorial step_3   # the outputs and figures of one tutorial step
```

Run it after a change that alters what a script prints or draws.
