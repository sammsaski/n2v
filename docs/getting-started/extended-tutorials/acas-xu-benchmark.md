# An ACAS Xu benchmark instance

This tutorial verifies two instances of ACAS Xu, a standard benchmark of neural network verification. Each instance is given as two files, the network as an ONNX file and the specification as a VNN-LIB file. Then it takes one instance apart, to show what n2v reads from each file.

What you will learn:

- How to verify a specification from its two files with one call to `n2v.verify`, and how to read a counterexample.
- How to choose the stages yourself, with an exact stage that runs on several worker processes.
- What n2v checks when it loads an ONNX file, and what a VNN-LIB file states.

## Run the script

```bash
python examples/tutorial/extended_acasxu_benchmark.py
```

The figure goes to an `outputs/` folder beside the script, or to the folder given with `--save-dir DIR`.

## The instances

ACAS Xu is a standard benchmark of neural network verification. It consists of 45 networks of a collision avoidance system for unmanned aircraft and 10 safety properties. Each network takes 5 inputs, which are the distance and the angle to an intruding aircraft, the heading of the intruder and the speeds of both aircraft. It returns 5 scores, one for each of the advisories clear of conflict, weak left, weak right, strong left and strong right.

The tutorial ships two networks and two properties of the benchmark in `examples/tutorial/data/acasxu`:

```{literalinclude} ../../../examples/tutorial/extended_acasxu_benchmark.py
:language: python
:start-after: "# [files]"
:end-before: "# [files-end]"
```

Property 2 covers an intruder that is far away and much slower than the own aircraft, and marks an output as unsafe when the score of clear of conflict is the largest of the five. Property 3 covers an intruder directly ahead that moves toward the own aircraft, and marks an output as unsafe when the score of clear of conflict is the smallest. The advisory with the smallest score is the one the system gives, so property 3 states that the network never advises clear of conflict in that situation.

## Verify an instance from its files

`n2v.verify` takes the path of an ONNX file and the path of a VNN-LIB file directly:

```{literalinclude} ../../../examples/tutorial/extended_acasxu_benchmark.py
:language: python
:start-after: "# [verify-sat]"
:end-before: "# [verify-sat-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_acasxu_benchmark/output.txt
:language: text
:class: output
:start-after: "=== network 2_1, property 2, the default stages ==="
:end-before: "=== the counterexample ==="
```

The call loads both files and runs the default stages in order, first the search `falsify` and then the proofs, up to the first stage that decides. The first line of the answer is the verdict, the stage that decided and the time of the whole call, loading included. Below it is one line per stage that ran. Here the search of the `falsify` stage found a counterexample, the verdict is `SAT`, and no other stage ran. [Step 4](../tutorial/step-4-verify-a-specification.md) explains the stages and the `VerifyResult` in detail.

## Read the counterexample

```{literalinclude} ../../../examples/tutorial/extended_acasxu_benchmark.py
:language: python
:start-after: "# [counterexample]"
:end-before: "# [counterexample-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_acasxu_benchmark/output.txt
:language: text
:class: output
:start-after: "=== the counterexample ==="
:end-before: "=== the counterexample, run by ONNX Runtime ==="
```

`x` is an input of the region that the specification states, flat, in the order of the network's input. `y` is the output that the network computed at `x`, in its own number type. The score of clear of conflict is the largest of the five, which is what property 2 marks as unsafe.

```{figure} ../../_generated/tutorial/extended_acasxu_benchmark/counterexample.svg
:alt: Left, five horizontal gray bars, one interval per input X_0 to X_4, each with a red dot inside. Right, five horizontal bars of the scores at the counterexample; the bar of Y_0, clear of conflict, is red and the longest to the right.

The counterexample of network 2_1 and property 2. The left panel shows the input box of the specification, one interval per input, and the counterexample $x$ inside it. The right panel shows the five scores at $x$. The score of clear of conflict (red) is the largest.
```

A `SAT` verdict comes with an input that anyone can feed to the network. Here the file runs in ONNX Runtime, without n2v:

```{literalinclude} ../../../examples/tutorial/extended_acasxu_benchmark.py
:language: python
:start-after: "# [onnxruntime]"
:end-before: "# [onnxruntime-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_acasxu_benchmark/output.txt
:language: text
:class: output
:start-after: "=== the counterexample, run by ONNX Runtime ==="
:end-before: "=== network 1_5, property 3, the default stages ==="
```

The file declares its input as a float32 tensor of shape `[1, 1, 1, 5]`, so the flat counterexample is reshaped and converted before it is fed. The scores agree with those of n2v to within float32 precision, and clear of conflict is again the largest.

## A specification that holds

Network 1_5 satisfies property 3:

```{literalinclude} ../../../examples/tutorial/extended_acasxu_benchmark.py
:language: python
:start-after: "# [verify-unsat]"
:end-before: "# [verify-unsat-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_acasxu_benchmark/output.txt
:language: text
:class: output
:start-after: "=== network 1_5, property 3, the default stages ==="
:end-before: "=== network 1_5, property 3, with an exact stage ==="
```

The search found no counterexample, which proves nothing. The `split` stage then proved the specification, and the verdict is `UNSAT`. It halves the input box until linear bounds of the network settle every part. [Proofs by splits](../../overview/proofs-by-splits.md) explains how.

## Choose the stages yourself

The argument `methods` names the stages to run. Here the approximate and the exact method take the place of the splits. A `ReachConfig` in place of a stage name runs that stage with its options:

```{literalinclude} ../../../examples/tutorial/extended_acasxu_benchmark.py
:language: python
:start-after: "# [verify-exact]"
:end-before: "# [verify-exact-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_acasxu_benchmark/output.txt
:language: text
:class: output
:start-after: "=== network 1_5, property 3, with an exact stage ==="
:end-before: "=== the network as n2v loads it ==="
```

The approximate reachable set of the `approx` stage is not disjoint from the unsafe region. This proves nothing, because an over-approximation can reach the unsafe region with points that no input produces. The exact method computes the reachable set itself, so it can prove a specification that the approximate method leaves open. Its cost can grow quickly with the number of ReLU neurons whose input can take both signs, because it splits a star at each of them. This is why it is not among the default stages, and here it takes much longer than the splits. With `parallel=True` the exact rule of a ReLU layer hands the stars that reach the layer to `n_workers` worker processes. The script uses 8, or fewer on a machine with fewer cores. The stages still run in order, so a cheap stage that decides saves the expensive one.

:::{note}
The input of this network is float32. [What a result means](../../overview/what-a-result-means.md) explains what an `UNSAT` promises for such a network, and the argument `proof_box` of `n2v.verify`, which chooses the box over which the proof is made.
:::

## The network, as n2v loads it

The rest of the tutorial does by hand what `n2v.verify` did with the two paths. First the network:

```{literalinclude} ../../../examples/tutorial/extended_acasxu_benchmark.py
:language: python
:start-after: "# [load-network]"
:end-before: "# [load-network-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_acasxu_benchmark/output.txt
:language: text
:class: output
:start-after: "=== the network as n2v loads it ==="
:end-before: "=== the property as n2v reads it ==="
```

`n2v.NeuralNetwork.from_onnx` checks the file with the checker of the `onnx` package, refuses a file that holds a node the converter is known to misread, and converts the file to a PyTorch module. It then runs the module and ONNX Runtime on the same four random inputs and refuses the module when their outputs differ by more than a relative $10^{-4}$: a check that the conversion computes what the file computes. For a file that ONNX Runtime cannot run, `n2v.NeuralNetwork.from_onnx(path, check_onnxruntime=False)` loads it without this comparison.

The table has the columns that [step 1](../tutorial/step-1-load-a-network.md) explained. The layer references come from the operations of the file. Each fully connected layer of the network is a `MatMul` followed by an `Add`, and six hidden layers of 50 ReLU neurons each lead to the 5 scores. The file first subtracts a constant from its input (all zeros in this file). n2v keeps this operation as the layer `Sub_1` instead of removing it. The `output shape` column is filled because the file declares the shape of its input, `(1, 1, 1, 5)`.

## The specification, as n2v reads it

A VNN-LIB file states a specification as a list of assertions. This is the file of property 3:

```{literalinclude} ../../../examples/tutorial/data/acasxu/prop_3.vnnlib
:language: text
```

The file declares the inputs `X_0` to `X_4` and the outputs `Y_0` to `Y_4`. The assertions on the inputs give the input region, a box. The comments give the unscaled ranges, while the network reads the scaled values of the assertions. The assertions on the outputs describe the unsafe outputs. An input is a counterexample when every assertion holds at the input and its output. n2v reads VNN-LIB versions 1.0 and 2.0. These files are version 1.0, and version 2.0 declares the inputs and outputs as tensors of a named network.

```{literalinclude} ../../../examples/tutorial/extended_acasxu_benchmark.py
:language: python
:start-after: "# [load-property]"
:end-before: "# [load-property-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_acasxu_benchmark/output.txt
:language: text
:class: output
:start-after: "=== the property as n2v reads it ==="
:end-before: "=== the pieces, verified ==="
```

`n2v.load_vnnlib` returns what the file states as a dictionary, and `n2v.Spec.from_vnnlib` turns it into a specification, the `Spec` object that [step 4](../tutorial/step-4-verify-a-specification.md) built in code. The specification has one input region, with the box of the file. Its unsafe set is one `HalfSpace` with four rows, $U = \{\, y : G y \le g \,\}$, where the four rows read $y_0 - y_j \le 0$ for $j = 1, \dots, 4$: the score of clear of conflict is no larger than any other score. An output is unsafe when it satisfies all four rows.

A specification that is not linear in this sense, such as one that multiplies two outputs, or a specification over several networks is also read by `n2v.load_vnnlib`, which marks it in the dictionary. `n2v.Spec.from_vnnlib` refuses it, and `n2v.verify` takes it by the path of its file. [ONNX and VNN-LIB support](../../reference/onnx-and-vnnlib-support.md) lists what is read from each file.

## The pieces, verified

```{literalinclude} ../../../examples/tutorial/extended_acasxu_benchmark.py
:language: python
:start-after: "# [verify-pieces]"
:end-before: "# [verify-pieces-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_acasxu_benchmark/output.txt
:language: text
:class: output
:start-after: "=== the pieces, verified ==="
:end-before: "figure:"
```

`n2v.check_support` reads the network without a run and confirms that every layer has a rule of the exact method, so no missing rule stops an exact stage. `n2v.verify` takes the loaded network and the specification as it takes the paths, and gives the same answer as with the default stages above. Loading the network once saves the load when you verify several specifications of one network.

## Recap

- `n2v.verify(onnx_path, vnnlib_path)` verifies a benchmark instance from its two files with the default stages, a search and then three kinds of proof.
- A `SAT` comes with a counterexample, an input of the region and its output, which you can check with any runtime.
- The argument `methods` chooses other stages. An exact stage given as `n2v.ReachConfig(method="exact", parallel=True, n_workers=...)` can prove what the default stages leave open, at a cost that can grow quickly with the size of the network.
- `n2v.NeuralNetwork.from_onnx` converts the file to a PyTorch module, compares the module with ONNX Runtime, and prints the operations of the file as layers.
- A VNN-LIB file states an input box and the unsafe outputs. `n2v.load_vnnlib` and `n2v.Spec.from_vnnlib` turn it into a `Spec`.

Related pages:

- [Specifications](../../overview/specifications.md) in the theory section explains specifications, unsafe regions and the VNN-LIB format.
- [From sets to a verdict](../../overview/from-sets-to-a-verdict.md) explains why the stages run in this order.
- [How to load a network](../../how-to/networks-and-specifications/load-a-network.md), [How to write a specification](../../how-to/networks-and-specifications/write-a-specification.md), [How to verify a specification](../../how-to/verification/verify-a-specification.md), [How to verify from the command line](../../how-to/verification/verify-from-the-command-line.md) and [How to run in parallel](../../how-to/performance/run-in-parallel.md).
- [ONNX and VNN-LIB support](../../reference/onnx-and-vnnlib-support.md) and [Troubleshooting](../../reference/troubleshooting.md), for a file that does not load.
- The API entries of [`n2v.verify`](#n2v.verify), [`n2v.NeuralNetwork`](#n2v.NeuralNetwork), [`n2v.load_vnnlib`](#n2v.load_vnnlib), [`n2v.Spec`](#n2v.Spec) and [`n2v.ReachConfig`](#n2v.ReachConfig).
