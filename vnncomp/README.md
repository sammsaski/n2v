# The VNN-COMP entry of n2v

This folder holds what n2v runs at [VNN-COMP](https://sites.google.com/view/vnn-comp): one runner that decides one instance, and the settings of each benchmark. It is not part of the installed package.

| File | What it is |
|------|------------|
| `vnncomp_runner.py` | Decides one instance: an ONNX file and a VNN-LIB property in, `sat`, `unsat`, `unknown` or `timeout` out |
| `deadline.py` | Keeps the time limit of an instance from a process of its own |
| `benchmark_configs.py` | The settings of each benchmark: the search of a counterexample and the reach methods, in order |
| `sanity.py` | One checked example for every network type of every category: loads it, compares it with ONNX Runtime, checks a reach set and the runner's answer |
| `BENCHMARK_SUPPORT.md` | Which benchmarks of the 2026 set n2v handles |

The three scripts the competition calls sit in the root of the repository: `install_tool.sh`, `prepare_instance.sh` and `run_instance.sh`. The last one calls the runner.

## Running one instance

```bash
python vnncomp/vnncomp_runner.py CATEGORY ONNX VNNLIB RESULTS_FILE TIMEOUT [--log FILE] [--runs-in-32-bits]
```

| Argument | Meaning |
|----------|---------|
| `CATEGORY` | The name of the benchmark, which selects its settings |
| `ONNX` | The ONNX file. For a property over two networks, the list the competition passes: `[('f', path), ('g', path)]` |
| `VNNLIB` | The property, in VNN-LIB 1.0 or 2.0 |
| `RESULTS_FILE` | Where the result is written |
| `TIMEOUT` | The time limit of the instance in seconds |
| `--log FILE` | Optional. The record of the run as JSON: the result, the stage that decided it, and one row per stage that ran |
| `--runs-in-32-bits` | Optional, off by default. A proof also covers every run of the network in 32 bits, not only exact numbers. Only the splits over the graph count these errors, so fewer questions get an answer |

A file that ends in `.gz` is read through a temporary copy. The environment variable `N2V_WORKERS` sets the number of LP workers, which is every core otherwise.

The first line of `RESULTS_FILE` is the result. For a `sat` the counterexample follows, in the format of the property's VNN-LIB version.

## How an instance is decided

The runner tries several methods, one after the other, until one gives an answer. The chapter [Proofs by splits](../docs/overview/proofs-by-splits.md) explains the engines. A stage that does not fit the network or the property is left out, and an engine that fails leaves the instance to the next stage.

| | Stage | When it runs | Largest share of the time left |
|---|---|---|---|
| 1 | Forward passes | The category names them first (`forward`) | 0.6 |
| 2 | Search with slopes for signs and rounding | The network has a `Sign` or 8-bit rounding | 0.5 |
| 3 | Splits over the graph, all regions together | At least 10 input regions | 0.9, less with more than 8 changing inputs |
| 4 | Search in batches | There is a graphics card | 0.1, at most 2 s |
| 5 | A short engine proof, then a longer search in batches | The category sets `search_seconds` | 0.05 and 0.3 |
| 6 | Splits over the graph, easy questions | Fewer than 10 regions | At most 2 s |
| 7 | Signs of the ReLUs inside an ellipsoid | The property bounds a quadratic function | 0.4 |
| 8 | Convolution engine, then the search in batches | There is a card and the category names the engine first (`split`) | 0.6, or 0.85 if it is the only method, and 0.3 |
| 9 | Search in each region | Always | 0.3 after stage 3, else the number of samples limits it |
| 10 | All cases of a whole-number input | The network rounds its changing inputs first | |
| 11 | Forward passes | A network with convolutions, and at most 100 inputs change | 0.5 |
| 12 | Splits over the graph, the rest | Fewer than 10 regions | As in stage 3 |
| 13 | Splits of the input box and of ReLU phases | A chain of Linear and ReLU layers | 0.5 or 0.1 for the box, 0.25 for the phases, 0.8 with one hidden layer |
| 14 | The reach methods of the benchmark's settings, in order | Always | The rest |
| 15 | Search in batches | There is a card and stage 4 could run the network on a batch | 0.9 |

Every answer passes the same checks, whatever stage it comes from:

- **`sat`.** A candidate is replayed on the ONNX file with onnxruntime, and `sat` is written only when the replayed output is unsafe at zero tolerance. This is how the competition's checker judges a counterexample.
- **`unsat`.** It is written when every region is proved. A region is proved over the box whose ends are rounded to the input type of the ONNX file, because the checker compares an input with the ends of the box in that type. Different regions may be proved by different stages. Stage 10 calculates every case, in onnxruntime and in 64 bits, and each output has to be outside the unsafe set by more than 0.0001 times the size of the compared numbers. This margin is far above the expected rounding errors, but it is not a counted bound like those of the engines.
- **`timeout`.** The limit counts from the start of the program, so it includes the time to load the libraries. The work stops itself 1.5 seconds before it, and work that does not stop is ended one second before it (`deadline.py`; both are shorter for a limit under 10 s).
- **`unknown`.** Everything else.

Four kinds of instance take a route of their own:

- A property with products of variables is searched with onnxruntime as the forward function. It is proved by splits over the graph, with the expressions of the property as further outputs of the network, or with interval and affine arithmetic over the reach sets.
- A property over two networks with coupled inputs is searched with random inputs that satisfy the coupling. Then come splits of the shared input box, if both networks are chains of Linear and ReLU layers, and a joint reach set of `n2v.verify`. Each file is bound to the network that the property declares under its name.
- A network with several input tensors is only searched. A set over all of them together would be too large.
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
