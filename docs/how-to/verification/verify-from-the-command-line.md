# How to verify from the command line

The command `n2v verify` decides a VNN-LIB query over ONNX files. This guide runs two queries, reads the answers, and lists what the command refuses. The command follows chapter 6 of the VNN-LIB standard, version 2.1, so a script that calls another solver of the standard can call n2v in the same way.

## Run a query

`pip install -e .` puts the command `n2v` on the path. `python -m n2v` is the same command. The paths below are relative to the root of the repository.

```bash
n2v verify examples/tutorial/data/acasxu/prop_2_v2.vnnlib \
    --network acasxu=examples/tutorial/data/acasxu/ACASXU_run2a_2_1_batch_2000.onnx \
    --timeout 60
```

```text
sat
X real [1,1,1,5]
0.6506354212760925
-0.003428306197747588
-0.3364565968513489
0.4836866557598114
-0.4840991199016571
Y real [1,5]
0.026769950745379432
-0.02316975253359284
0.019070876832916195
-0.015609525644940295
0.020527392053884125
```

`acasxu` is the name that the query gives the network in its `declare-network` statement. A query over two networks takes one `--network` option for each of them. A network that is declared `equal-to` another one takes none.

The first line of stdout is the verdict:

| Verdict | Meaning |
|---|---|
| `sat` | An input satisfies every assert. The values of all variables follow. |
| `unsat` | No input does. n2v proved it. |
| `unknown` | n2v found no such input and no proof. |
| `timed-out` | The time of `--timeout` is over. |

After `sat`, each variable has a line with its name, element type and shape, and then one line per value in row-major order.

The second query has no such input. The proof takes the exact method, about 20 seconds with 16 workers.

```bash
n2v verify examples/tutorial/data/acasxu/prop_3_v2.vnnlib \
    --network acasxu=examples/tutorial/data/acasxu/ACASXU_run2a_1_5_batch_2000.onnx \
    --workers 16
```

```text
unsat
```

stderr tells what each stage did:

```text
n2v: falsify: UNKNOWN in 0.53 s, no counterexample in 1 of 1 regions
n2v: approx: UNKNOWN in 0.05 s, 1 of 1 regions not proved
n2v: exact: UNSAT in 16.29 s, every region proved (1)
```

## Why it works

The command runs the stages of [`n2v.verify`](#n2v.verify) in the order search, approximate method, exact method, and stops at the first answer. `--methods` chooses others. For small networks with ReLU, `--methods falsify,approx,split` often decides far more within the same time. [Proofs by splits](../../overview/proofs-by-splits.md) lists the networks that it takes. In the exact stage, a layer without an exact rule runs its approximate one.

- An `unsat` holds for every real number that the query accepts. The decimals of the query are read exactly and rounded outward.
- A `sat` is checked before it is printed. The original ONNX file runs again in float64 on the input that was found, and every assert is evaluated on the printed decimals in exact arithmetic. A counterexample that does not pass is dropped, and the next stage runs.

## Options

| Option | Effect |
|---|---|
| `--network NAME=PATH` | The ONNX file of a declared network. |
| `--timeout SECONDS` | A whole number of seconds for the entire run. Every stage but the last gets at most half of the time that is left. Without it the exact method runs until it is done, which can take very long on a large network. |
| `--serialise-assignments FOLDER` | Writes each variable of a `sat` as `FOLDER/<variable>.pb`, a TensorProto, in place of the printed values. ONNX has no real type, so the values are float64. |
| `--workers N` | The number of parallel workers. The default is every core that the process may use. This option is not part of the standard. |
| `--methods NAMES` | The stages and their order, with commas between them: `falsify`, `approx`, `exact`, `backward` and `split`. The default is `falsify,approx,exact`. Without `--timeout`, `split` stops after 20 seconds, and so does `backward` if another stage follows. This option is not part of the standard. |

The exit code is 0 for all four verdicts, 1 for an error, such as a file that does not match the query, and 2 for wrong options. An error prints a message on stderr and nothing on stdout.

`n2v --name` and `n2v --version` print the name and the version. `n2v supports` prints one capability per call, for example:

```bash
n2v supports --arithmetic-complexity-theories
```

```text
BND
OUTC
```

`n2v supports --help` lists the capabilities.

## What the command refuses

**Element types other than `real`.** The sets of n2v hold every output of the network as a function over the real numbers. They do not model the rounding of a float32 run, so n2v cannot answer a query that declares `float32`. To ask about the network over the real numbers, declare the variables of the query as `real`. The ONNX file stays as it is.

**Queries that n2v has no method for.** The run ends with an error for hidden nodes, several inputs or outputs of one network, more than two networks, a linear constraint over several inputs of one network, a comparison between an input and an output, and a product of two variables in a query over two networks.

**Files that do not match the query.** The number, order and shape of the inputs and outputs have to be those of the declarations. An axis that the file leaves open takes the size that the query declares.

**Weights among the inputs.** The standard wants every input of the ONNX file declared, those with a value stored in the file included. Some exporters list the weights among the inputs, and the command then reports that the file has more inputs than the query declares. The three networks of the VNN-COMP benchmark `collins_rul_cnn_2022` are such files. Other solvers may accept them, because they skip every input with a stored value. If these inputs are weights, remove them from the input list. The network computes the same as before:

```python
import onnx

model = onnx.load("net.onnx")
weights = {tensor.name for tensor in model.graph.initializer}
inputs = [entry for entry in model.graph.input if entry.name not in weights]
del model.graph.input[:]
model.graph.input.extend(inputs)
onnx.save(model, "net_fixed.onnx")
```

A file of IR version 3 or lower had to list its weights there, so the command skips them. The ACAS Xu networks are of this kind.

**Proof files.** `--unsat-proofs` is refused, because n2v writes no proofs in a file.

Some queries run and end in `unknown` more often than others:

- An input without a finite lower and upper bound is searched for a counterexample, and no proof is tried.
- A strict comparison is proved as its closed form, so a query that only its boundary satisfies stays `unknown`.
- A query over two networks runs, but a proof loses the link between their inputs for most graphs, and no counterexample is searched when one file is float32 and the other float64. `supports --multiple-network-theories` claims one network only.

## Related pages

- [How to verify a specification](verify-a-specification.md) does the same from Python.
- [How to verify a list of questions](verify-a-list-of-questions.md) runs many queries with one command.
- [How to bound the outputs from the command line](../reachability/bound-the-outputs-from-the-command-line.md) shows `n2v reach`.
- [ONNX and VNN-LIB support](../../reference/onnx-and-vnnlib-support.md) lists the operators and the statements that n2v reads.
- [How to read an `UNKNOWN`](read-an-unknown.md) goes through what to try next.
