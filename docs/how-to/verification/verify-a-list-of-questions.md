# How to verify a list of questions

The command `n2v batch` decides every question of a list and writes one table of results. This guide runs a list of two questions, reads the table, changes the settings, compares two runs and continues one that was stopped.

## Run a list

A list is a CSV file with one question per row: a network, a property and a time limit in seconds. The `instances.csv` files of VNN-COMP have this form. The list of this guide is `examples/tutorial/data/acasxu/questions.csv`:

```text
ACASXU_run2a_2_1_batch_2000.onnx,prop_2.vnnlib,60
ACASXU_run2a_1_5_batch_2000.onnx,prop_3.vnnlib,120
```

The paths start at the folder of the list. A file that is there only as `.gz` is read from the packed file. A property over two networks takes a list of names and paths in the first column, as `"[('f', 'a.onnx'), ('g', 'b.onnx')]"`.

```bash
n2v batch examples/tutorial/data/acasxu/questions.csv --out results.csv --jobs 2 --workers 4
```

```text
[1/2] sat           0.1 s  ACASXU_run2a_2_1_batch_2000.onnx prop_2.vnnlib
[2/2] unsat         0.8 s  ACASXU_run2a_1_5_batch_2000.onnx prop_3.vnnlib
2 of 2 questions: 1 sat, 1 unsat
results.csv
```

`--jobs` is the number of questions that run at once. `--workers` is the number of cores of one question. By default, one question runs at a time and takes all cores.

## Read the results

The run writes three things:

- `results.csv`: one row per question, with the verdict, the seconds, the method that decided, and a note. The rows are in the order in which the questions ended.
- `results.settings.json`: every setting of the run, the version and the commit of n2v, and the computer.
- `results.counterexamples/`: one file per `sat`, with the input `x` and the output `y`.

```python
import csv
import numpy as np

for row in csv.DictReader(open("results.csv", newline="")):
    print(row["vnnlib"], row["verdict"], row["seconds"], row["method"])
    if row["counterexample"]:
        print(np.load(row["counterexample"])["x"])
```

```text
prop_2.vnnlib sat 0.10 falsify
[ 0.65063542 -0.00342831 -0.33645657  0.48368666 -0.48409912]
prop_3.vnnlib unsat 0.79 split
```

| Verdict | Meaning |
|---|---|
| `sat` | A counterexample was found. |
| `unsat` | n2v proved that there is none. |
| `unknown` | Every method ended without an answer. |
| `timed-out` | The time limit was over. An answer that comes after the limit counts as `timed-out` too. |
| `memory` | The question took more memory than `--memory` allows, or an allocation failed. |
| `error` | The question ended with an error, which is in the note. The other questions run on. |

The exit code is 0, or 1 when a question ended with `error`.

## Change the settings

Common settings are flags. `n2v batch --help` lists them. `--timeout` replaces the limits of the list, `--methods` chooses the methods of [`n2v.verify`](verify-a-specification.md) (by default `falsify,split,backward,approx,exact`), and `--repeat 5` runs every question five times with the seeds 0 to 4.

A TOML file takes the same settings and also the options of a method. They are the fields of `FalsifyConfig` and of `ReachConfig`:

```toml
timeout = 60
jobs = 2
workers = 4
methods = [{falsify = {method = "strong", n_restarts = 30}}, "split", "backward", "approx", "exact"]
```

```bash
n2v batch examples/tutorial/data/acasxu/questions.csv --out strong.csv --config run.toml --seed 7
```

A flag overrides the file. The box of each input region is rounded to the input type of the network before a counterexample is accepted, as the checker of the VNN-COMP 2026 competition compares it. `counterexample_box = "as_written"` in the file turns this off ([What a result means](../../overview/what-a-result-means.md)). The exact method uses the cores of `--workers`, unless its table sets `n_workers`.

## Compare two runs

`n2v compare` tells what changed between two tables:

```bash
n2v compare results.csv strong.csv
```

```text
no contradiction

sat             1     1
unsat           1     1

0 gained

0 lost

2 answered in both: 0.9 s, now 1.9 s

other settings
  methods 1 falsify method: 'random+apgd', now 'strong'
  methods 1 falsify n_restarts: 10, now 30
  timeout: None, now 60
  seed: None, now 7
```

A question that is `sat` in one table and `unsat` in the other is a contradiction. It comes first in the output and gives the exit code 1. This finds errors when the version, the method or the seed changes.

In rare cases both answers are right. A `sat` is an output that the network gave when it ran, for most files in float32. An `unsat` is a proof about the network without rounding ([What a result means](../../overview/what-a-result-means.md)). Where the largest output lies closer to the limit than the rounding error of a run, a float32 run can cross the limit although the network itself does not. To check this, run the network on the counterexample in float64 and look at the distance to the limit.

One of the tables, or both, can also be a `results.csv` from the results of [VNN-COMP](https://github.com/VNN-COMP), for example `n2v compare vnncomp/results.csv results.csv`. The questions are matched by their paths inside the folders `onnx` and `vnnlib`, and only the benchmarks that both tables have are compared. The official tables do not hold the time limits. An answer that came after the limit counts here, but not in the scoring of the competition.

## Continue a run

Run the same command again with the same `--out`. The questions that have a row are not repeated:

```text
2 answers are in results.csv already, 0 are left
```

To run a question again, delete its row. A table never mixes two setups: with other settings, another version of n2v or another computer, the command stops and names the difference. Choose another file for `--out` then.

## Why it works

Every question runs in a process of its own. A crash, a full memory or a run without an end costs one answer, not the whole run. The process is stopped 5 seconds after its limit, together with every process that it started.

The command calls [`n2v.verify`](#n2v.verify) and adds nothing to the answers, so an `unsat` means what it means there.

## Related pages

- [How to verify a specification](verify-a-specification.md): the methods and what their answers cover.
- [How to verify from the command line](verify-from-the-command-line.md): one query, in the form of the VNN-LIB standard. That command checks a `sat` a second time with the original ONNX file.
- [How to run in parallel](../performance/run-in-parallel.md): what more cores change.
