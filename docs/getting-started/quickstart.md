# Quickstart

This page shows the basic outline of using n2v on a simple example, so that you are up and running quickly. It follows the four steps that every verification with n2v takes, which are to load a neural network, define a specification, compute the reachable set, and verify the property. The [tutorial](tutorial/index.md) then explains each of these steps in depth.

## Run the script

With n2v installed (see [Installation](installation.md)), run from the root of the repository:

```bash
python examples/quickstart.py
```

The sections below show the script part by part, each part followed by what it prints.

## The neural network for this example

The network has two inputs, one hidden layer of three ReLU neurons, and two outputs.

```{literalinclude} ../../examples/quickstart.py
:language: python
:start-after: "# [network]"
:end-before: "# [network-end]"
```

The network computes its output layer by layer. For an input $x$ with two entries,

$$h = W_1 x, \qquad a = \max(0, h), \qquad y = W_2\, a,$$

where the first linear layer gives the three values $h$, the ReLU layer replaces each negative value of $h$ by 0, and the second linear layer gives the two outputs $y$. The weights are

$$W_1 = \begin{pmatrix} 1 & 0.5 \\ -0.5 & 1 \\ 1 & -1 \end{pmatrix}, \qquad W_2 = \begin{pmatrix} 1 & -1 & 1 \\ 1 & 1 & -1 \end{pmatrix},$$

and both layers have a bias of zero.

```{note}
n2v analyzes a network with fixed weights. Every result is a statement about the network as it was loaded.
```

## Loading the neural network in n2v

[`n2v.NeuralNetwork`](#n2v.NeuralNetwork) takes the PyTorch model. Printing it shows the layers that n2v found.

```{literalinclude} ../../examples/quickstart.py
:language: python
:start-after: "# [load]"
:end-before: "# [load-end]"
:dedent: 4
```

```{literalinclude} ../_generated/tutorial/quickstart/output.txt
:language: text
:class: output
:start-after: "== The neural network =="
:end-before: "== The specification =="
```

The first line counts the layers and states the number type of the weights. Each row is one layer.

- `ref` is its layer reference, the name that n2v gives the layer, made of its layer type and its position counted from 1.
- `layer` is its layer type.
- `reads` names the layer whose output it takes as its input, and `input` stands for the input of the network.

A network in an ONNX file is loaded with [`n2v.NeuralNetwork.from_onnx`](#n2v.NeuralNetwork.from_onnx) in the same way, as [step 1 of the tutorial](tutorial/step-1-load-a-network.md) shows.

## Defining the specification

A specification states the input set and the property to verify on it. This example reads it from a file in the [VNN-LIB](https://www.vnnlib.org/) format, the standard format for specifications of neural networks.

```{literalinclude} ../../examples/tutorial/data/tiny_network/property_1.vnnlib
:language: text
:caption: examples/tutorial/data/tiny_network/property_1.vnnlib
```

The file declares the two inputs `X_0` and `X_1` and the two outputs `Y_0` and `Y_1`, counted from 0. The first four assertions bound each input between $-1$ and $1$, which makes the input set the box $[-1, 1]^2$. The last assertion describes the unsafe outputs, those whose first entry is 3.5 or more. The property is therefore that the first output stays below 3.5 for every input of the box.

[`n2v.load_vnnlib`](#n2v.load_vnnlib) reads the file and [`n2v.Spec.from_vnnlib`](#n2v.Spec.from_vnnlib) turns it into a specification. The input set is then built from the bounds of the specification as a star.

```{literalinclude} ../../examples/quickstart.py
:language: python
:start-after: "# [specification]"
:end-before: "# [specification-end]"
:dedent: 4
```

```{literalinclude} ../_generated/tutorial/quickstart/output.txt
:language: text
:class: output
:start-after: "== The specification =="
:end-before: "== The reachable set =="
```

A specification can also be written in code, as [How to write a specification](../how-to/networks-and-specifications/write-a-specification.md) describes.

## Computing the reachable set

[`n2v.reach`](#n2v.reach) passes the input set through the network one layer at a time. The method `"exact"` asks for the reachable set itself.

```{literalinclude} ../../examples/quickstart.py
:language: python
:start-after: "# [reach]"
:end-before: "# [reach-end]"
:dedent: 4
```

```{literalinclude} ../_generated/tutorial/quickstart/output.txt
:language: text
:class: output
:start-after: "== The reachable set =="
:end-before: "== Property 1 =="
```

`result.record` is the record of the analysis. Below is a breakdown of what the record contains.

- The first line describes the problem setup: what method was used, the input set with its number of dimensions and its bounds, and the choice of precision for the computation and for the weights of the model.
- Each row describes how one layer was handled. n2v maps the sets through a layer with a rule, which is a function of the library that takes the sets entering the layer and returns the sets leaving it. The rule that runs depends on the layer type, the set type and the method, and its name spells out all three. `relu_star_exact` is the function that maps a star through a ReLU layer with the exact method. The remaining columns count the sets that entered and left the layer and give the time the layer took.
- `ReLU_2` turned one star into six. Each of the three hidden neurons receives negative inputs on one part of the input set and positive inputs on another. At such a neuron the exact rule splits a star in two, one star that holds the points where the input of the neuron is negative and one that holds the points where it is positive. Three such neurons allow up to eight combinations of signs, and six of them occur on this input set.
- The last line states the result. The reachable set is the union of six stars, and it is exact.

`result.bounds()` gives the lowest and the highest value of each output dimension over the whole reachable set. The first output dimension reaches 2.5 at most, which can be checked by hand. At $x = (1, -1)$ the hidden values are $a = (0.5, 0, 2)$, so the first output is $0.5 - 0 + 2 = 2.5$.

## Verifying the property

[`n2v.verify`](#n2v.verify) takes the network and the specification and returns a verdict.

```{literalinclude} ../../examples/quickstart.py
:language: python
:start-after: "# [verify]"
:end-before: "# [verify-end]"
:dedent: 4
```

```{literalinclude} ../_generated/tutorial/quickstart/output.txt
:language: text
:class: output
:start-after: "== Property 1 =="
:end-before: "== Property 2 =="
```

The verdict is `UNSAT`, which means that the specification holds. No input of the box has a first output of 3.5 or more. The lines below the verdict list the stages that `n2v.verify` ran. By default it first searches for a counterexample (`falsify`), which found none here. Then it tries to prove the property. The first kind of proof bounds the output on the input box and, where that is not enough, on smaller and smaller parts of it (`split`). Here it proved the property at once.

`n2v.verify` also takes the path of a VNN-LIB file directly. The file `property_2.vnnlib` states the same input set with a stricter property, that the first output stays below 2.0. This property is violated, since the first output reaches 2.5.

```{literalinclude} ../../examples/quickstart.py
:language: python
:start-after: "# [violated]"
:end-before: "# [violated-end]"
:dedent: 4
```

```{literalinclude} ../_generated/tutorial/quickstart/output.txt
:language: text
:class: output
:start-after: "== Property 2 =="
```

The verdict is `SAT`, which means that the specification is violated. The search found a counterexample, an input of the box whose first output is 2.0 or more, and `answer.counterexample` holds this input and its output.

The three verdicts of n2v are listed below.

| Verdict | Meaning |
|---|---|
| `UNSAT` | The specification holds. No input of the input set has an unsafe output. |
| `SAT` | The specification is violated. `answer.counterexample` holds an input with an unsafe output. |
| `UNKNOWN` | Neither was established, and `answer.reason` says why. |

## Next steps

- The [tutorial](tutorial/index.md) continues with the same network and explains each step in depth.
- [What is n2v?](what-is-n2v.md) describes the verification problem and the approach of n2v.
- The [theory section](../overview/index.md) explains the method, from [reachability layer by layer](../overview/reachability.md) to [the verdict](../overview/from-sets-to-a-verdict.md).
