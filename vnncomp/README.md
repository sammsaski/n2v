# The VNN-COMP entry of n2v

This folder holds what n2v runs at [VNN-COMP](https://sites.google.com/view/vnn-comp): one runner that decides one instance, and the settings of each benchmark. It is not part of the installed package.

| File | What it is |
|------|------------|
| `vnncomp_runner.py` | Decides one instance: an ONNX file and a VNN-LIB property in, `sat`, `unsat`, `unknown` or `timeout` out |
| `deadline.py` | Keeps the time limit of an instance from a process of its own |
| `benchmark_configs.py` | The settings of each benchmark: the search of a counterexample and the reach methods, in order |
| `BENCHMARK_SUPPORT.md` | Which benchmarks of the 2026 set n2v handles |

The three scripts the competition calls sit in the root of the repository: `install_tool.sh`, `prepare_instance.sh` and `run_instance.sh`. The last one calls the runner.

## Running one instance

```bash
python vnncomp/vnncomp_runner.py CATEGORY ONNX VNNLIB RESULTS_FILE TIMEOUT [--log FILE]
```

| Argument | Meaning |
|----------|---------|
| `CATEGORY` | The name of the benchmark, which selects its settings |
| `ONNX` | The ONNX file. For a property over two networks, the list the competition passes: `[('f', path), ('g', path)]` |
| `VNNLIB` | The property, in VNN-LIB 1.0 or 2.0 |
| `RESULTS_FILE` | Where the result is written |
| `TIMEOUT` | The time limit of the instance in seconds |
| `--log FILE` | Optional. The record of the run as JSON: the result, the stage that decided it, and one row per stage that ran |

A file that ends in `.gz` is read through a temporary copy. The environment variable `N2V_WORKERS` sets the number of LP workers, which is every core otherwise.

The first line of `RESULTS_FILE` is the result. For a `sat` the counterexample follows, in the format of the property's VNN-LIB version.

## How an instance is decided

1. The search. A counterexample is searched in each input region with the method the benchmark's settings name. A candidate is replayed on the ONNX file with onnxruntime, and `sat` is written only when the replayed output is unsafe at zero tolerance. This is how the competition's checker judges a counterexample.
2. The proof. The reach methods of the benchmark's settings run in order, and `unsat` is written when one of them proves every region. A region is proved over the box whose ends are rounded to the input type of the ONNX file, because the checker compares an input with the ends of the box in that type.
3. Otherwise the result is `unknown`. The limit counts from the start of the program, so it includes the time to load the libraries. The work stops itself 1.5 seconds before it, and work that does not stop is ended one second before it (`deadline.py`; both are shorter for a limit under 10 s). Then the result is `timeout`.

Three kinds of instance take a route of their own:

- A property with products of variables is searched with onnxruntime as the forward function, and proved with interval and affine arithmetic over the reach sets.
- A property over two networks is decided by `n2v.verify`. Each file is bound to the network that the property declares under its name. A counterexample of two networks is not written: the result is `unknown`.
- A benchmark whose name contains `vit` is proved with backward linear bounds over the attention layers.

## The settings of a benchmark

`benchmark_configs.py` maps a benchmark name to its settings. `get_config(category, onnx_path, vnnlib_path)` returns the settings of one instance, since some benchmarks choose by the model or the property.

| Key | Meaning |
|-----|---------|
| `reach_methods` | The reach methods in order, each as `(method, options)` with `method` one of `'approx'` and `'exact'`. The options go to `NeuralNetwork.reach`. An empty list means the search alone |
| `n_rand` | The number of samples of the search, shared among the regions of the property |
| `falsify_method` | The method of the search, `'random+pgd'` when it is not named |
| `falsify_kwargs` | Options of the search method |

A benchmark without an entry gets `DEFAULT_CONFIG`.

## Running many instances

`benchmarks/run.py` runs a list of instances through this runner, one process per instance, checks every `sat` and records one row per instance. See `benchmarks/README.md`.
