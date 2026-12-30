# Benchmarks

The repository holds two folders for running n2v on instances of VNN-COMP, the International Verification of Neural Networks Competition: `vnncomp/`, the entry of n2v in the competition, and `benchmarks/`, a suite that compares one state of n2v with another. Neither is part of the installed package. Both run from a clone of the repository.

## The competition entry: `vnncomp/`

| File | What it is |
|---|---|
| `vnncomp/vnncomp_runner.py` | Verifies one instance, with an ONNX file and a VNN-LIB specification in, `sat`, `unsat`, `unknown` or `timeout` out. |
| `vnncomp/benchmark_configs.py` | The settings of each benchmark, which are the search for a counterexample and the reach methods, in order. |
| `install_tool.sh`, `prepare_instance.sh`, `run_instance.sh` | The three scripts the competition calls, in the root of the repository. The last one calls the runner. |

To verify one instance:

```bash
python vnncomp/vnncomp_runner.py CATEGORY ONNX VNNLIB RESULTS_FILE TIMEOUT [--log FILE] [--runs-in-32-bits]
```

| Argument | Meaning |
|---|---|
| `CATEGORY` | The name of the benchmark, which selects its settings. |
| `ONNX` | The ONNX file. |
| `VNNLIB` | The specification, in VNN-LIB 1.0 or 2.0. |
| `RESULTS_FILE` | Where the result is written. |
| `TIMEOUT` | The time limit of the instance in seconds. |
| `--log FILE` | Optional. The record of the run as JSON: the result, the stage that decided it, and one row per stage that ran. |
| `--runs-in-32-bits` | Optional, off by default. A proof also covers every run of the network in 32 bits, not only exact numbers. Only the splits over the graph count these errors, so fewer questions get an answer. |

The first line of `RESULTS_FILE` is the result. For `sat` the counterexample follows, in the format of the specification's VNN-LIB version. The environment variable `N2V_WORKERS` sets the number of LP workers, which is every core otherwise. For example, with an ACAS Xu network and property of the tutorial:

```bash
N2V_WORKERS=4 python vnncomp/vnncomp_runner.py acasxu_2023 \
    examples/tutorial/data/acasxu/ACASXU_run2a_2_1_batch_2000.onnx \
    examples/tutorial/data/acasxu/prop_2.vnnlib result.txt 60
```

writes `sat` and a counterexample to `result.txt`.

The runner first searches for a counterexample and writes `sat` only when the model's output at the point found, replayed on the ONNX file with ONNX Runtime, is unsafe at zero tolerance. It then runs the reach methods of the benchmark's settings in order and writes `unsat` when one of them proves the specification. Otherwise the result is `unknown`.

`benchmark_configs.py` maps a benchmark name to its settings. `get_config(category, onnx_path, vnnlib_path)` returns the settings of one instance, and a benchmark without an entry gets `DEFAULT_CONFIG`. The keys are `reach_methods`, `n_rand` (the number of samples of the search), `falsify_method` and `falsify_kwargs`. Each entry of `reach_methods` is a pair `(method, options)` whose `method` is `'approx'` or `'exact'`, and an empty list means the search alone.

## The benchmark suite: `benchmarks/`

The suite runs a list of instances through the competition runner, one process per instance, checks every `sat` without n2v, and records one row per instance. It is a development tool that compares a run before a change with a run after it, or a run with a stored baseline.

| Path | What it is |
|---|---|
| `benchmarks/run.py` | Runs a list of instances and records the results. |
| `benchmarks/compare.py` | Compares a run with a stored baseline and with reference answers, instance by instance. |
| `benchmarks/plot.py` | Cactus plots and a summary table of a run. |
| `benchmarks/witness.py` | The check of a `sat` witness, a replay on ONNX Runtime, then the assertions of the specification file. |
| `benchmarks/manifest.py` | Instance lists, with a seeded selection, reading and writing. |
| `benchmarks/manifests/` | `smoke.csv`, 27 fixed instances chosen to cover distinct paths, and `standard.csv`, 3 instances of each of the 34 benchmarks of 2026. |
| `benchmarks/baselines/` | Stored runs to compare with. |
| `benchmarks/reference/` | `vnncomp2025.csv`, reference answers taken from the published results of VNN-COMP 2025, and `build.py`, which derives such a file. |

The instances are not part of the repository. The suite needs a clone of the VNN-COMP benchmark repository (the folder that holds `benchmarks/<name>/<version>/instances.csv`), named with `--bench-root DIR` or the environment variable `N2V_BENCH_ROOT`.

```bash
# the smoke list
python benchmarks/run.py --bench-root DIR --manifest benchmarks/manifests/smoke.csv \
    --timeout-cap 120 --out benchmarks/runs/smoke

# 5 random instances of each of two benchmarks, drawn with seed 1
python benchmarks/run.py --bench-root DIR --benchmarks acasxu_2023 cersyve --per-benchmark 5 --seed 1
```

`--concurrency` instances run at once (8 by default), each with `--workers` worker processes (14 by default). Choose them so that their product is about the number of cores. Each instance gets its official timeout times `--timeout-scale`, at most `--timeout-cap`. An interrupted run continues with `--resume`. A run writes, in its output folder, `results.csv` (one row per instance), `run.json` (the commit, the library versions, the machine and the settings), the list of instances that ran as `manifest.csv`, the witness of every `sat`, and the runner's record of each instance. Runs go under `benchmarks/runs/` by default, which git ignores.

To judge a run against a baseline or against reference answers, and to draw it:

```bash
python benchmarks/compare.py benchmarks/runs/smoke --baseline benchmarks/baselines/pre-redesign/smoke
python benchmarks/compare.py benchmarks/runs/standard --reference benchmarks/reference/vnncomp2025.csv
python benchmarks/plot.py benchmarks/runs/standard --reference benchmarks/reference/vnncomp2025.csv
```

`compare.py` lists, among others, the instances answered `sat` in one run and `unsat` in the other, the witnesses that the check rejected, and the results that contradict the reference file. Its exit code is 1 when there is any of these. Compare two runs only on the same list of instances, by passing the `manifest.csv` of the first run back with `--manifest`.

`benchmarks/README.md` describes every column of `results.csv`, the two rules of the witness check, the reference answers and the plots in detail.
