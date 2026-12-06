# n2v benchmarks

A suite for comparing one state of n2v with another on VNN-COMP instances: before and after a change, or one commit against a stored baseline. It is a development tool. It is not the competition entry, which lives in `vnncomp/`; the suite runs that entry's runner on each instance.

```
benchmarks/
├── run.py        run a list of instances, one process each, and record the results
├── compare.py    compare a run with a stored baseline, instance by instance
├── witness.py    independent check of a SAT witness (onnxruntime replay, then the spec text)
├── manifest.py   instance lists: seeded selection, read, write
├── manifests/    smoke.csv (27 fixed instances) and standard.csv (3 per benchmark, seed 0)
├── baselines/    stored runs to compare with
└── vit_vnncomp2023/   a separate ViT study with its own README
```

## What you need

A checkout of the VNN-COMP benchmark repository (the folder that holds `benchmarks/<name>/<version>/instances.csv`). Name it with `--bench-root DIR` or the environment variable `N2V_BENCH_ROOT`. The instances are not part of this repository.

## Running

```bash
# the smoke list: 27 instances chosen to cover distinct paths
python benchmarks/run.py --bench-root DIR --manifest benchmarks/manifests/smoke.csv \
    --timeout-cap 120 --out benchmarks/runs/smoke

# the standard list: 3 instances of each of the 34 benchmarks of 2026
python benchmarks/run.py --bench-root DIR --manifest benchmarks/manifests/standard.csv \
    --timeout-cap 120 --out benchmarks/runs/standard

# a selection of your own: 5 random instances of two benchmarks, drawn with seed 1
python benchmarks/run.py --bench-root DIR --benchmarks acasxu_2023 cersyve --per-benchmark 5 --seed 1
```

`--concurrency` instances run at once (default 8), each with `--workers` worker processes (default 14). Choose them so that their product is about the number of cores. With the defaults on a 112-core machine and a 120 s cap, the smoke list takes about 2 minutes and the standard list about 12. Each instance gets its official timeout times `--timeout-scale`, at most `--timeout-cap`. An interrupted run continues with `--resume`. Runs are written under `benchmarks/runs/` by default, which git ignores.

A selection depends only on the seed and each benchmark's name, so adding a benchmark never changes the instances drawn from another. The list that ran is written to `<out>/manifest.csv`; pass it back with `--manifest` to run the same instances again. Compare two runs only on the same manifest: a fresh draw of a few instances per benchmark differs more than most changes do.

## What a run records

- `results.csv`: one row per instance.

  | Column | Meaning |
  |---|---|
  | `benchmark`, `onnx`, `vnnlib` | the instance, as its manifest row names it |
  | `timeout` | the time limit of this run, in seconds |
  | `result` | `sat`, `unsat`, `unknown`, `timeout` or `error` |
  | `seconds` | wall time of the instance's process, start-up included |
  | `decided_by`, `reason` | reserved for the method that decided; empty for now |
  | `witness_ok`, `witness_note` | the check of a `sat` witness, see below |
  | `config` | hash of the benchmark's entry in `vnncomp/benchmark_configs.py`; `run.json` holds the entry |
  | `n2v_commit`, `dirty` | the commit of the n2v tree and whether it had uncommitted changes |

- `run.json`: the commit and a hash of the working tree, the library versions, the machine, and the settings of every session of the run.
- `counterexamples/`: the witness of every `sat`. `logs/`: the runner's output for an instance that gave no result.

## The witness check

Every `sat` is checked without n2v. The inputs of the witness are cast to the model's input type and replayed through the ONNX file on onnxruntime; the outputs the verifier wrote are ignored. The assertions of the VNN-LIB file are then evaluated on the replay with no tolerance.

`witness_ok` is `yes` when the point satisfies the assertions and `no` when it does not or the witness is malformed. It is empty when the check claims nothing, for example for an instance with two networks.

A `yes` can carry a note. The check evaluates the assertions under two rules: on the file's numbers as written, in real arithmetic, and at the model's number type, as the VNN-COMP 2026 grader compares. The two can disagree at the end of an interval, because a float32 model cannot receive most decimal numbers exactly. A witness on the end of an input interval reaches the model as a float32 number that can lie just outside the interval as the file writes it; the grader rounds the file's bound to float32 before it compares and accepts the point. The check answers `yes` when at least one rule accepts the point, and the note names the rule that rejects it.

## Comparing

```bash
python benchmarks/compare.py benchmarks/runs/smoke --baseline benchmarks/baselines/pre-redesign/smoke
```

The report lists flips between `sat` and `unsat`, rejected witnesses, instances lost and newly solved, instances undecided in both runs under different words, and the time ratio on the instances decided the same way in both. The exit code is 1 when there is a flip or a rejected witness.

Read the times with care. They include the start of a Python process, about 4 seconds, and they move by several percent from run to run on a busy machine. An instance that sits close to its time limit can change between `unknown` and `timeout` with no change in the code.

## Baselines

`baselines/pre-redesign/` holds the smoke and the standard run of the library before the API redesign, at a 120 s cap. Its `run.json` files name the commit and the machine.
