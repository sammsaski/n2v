# Step 1: Load a network

This step builds the neural network of the tutorial, loads it into n2v from a PyTorch model or from an ONNX file, and shows how n2v represents it, as a table of layers that each carry a name. It ends with a check of which analysis methods n2v supports for the network.

What you will learn:

- How to load a network into n2v with `n2v.NeuralNetwork`, from a PyTorch model or from an ONNX file.
- How to read the table of layers that n2v prints, and what a layer reference such as `ReLU_2` is.
- How to ask which analysis methods n2v supports for a network with `n2v.check_support`.

## Run the step

```bash
python examples/tutorial/step_1_load_a_network.py
```

The script prints everything shown on this page and draws the figure of the network. The figure goes to an `outputs/` folder beside the script, or to the folder given with `--save-dir DIR`.

## The neural network

Steps 1 to 3 use one network that is small enough to compute by hand and to draw. It has two inputs, one hidden layer of three neurons with the ReLU activation, and two outputs. The file `examples/tutorial/tiny_network.py` builds it in PyTorch:

```{literalinclude} ../../../examples/tutorial/tiny_network.py
:language: python
:pyobject: tiny_network
```

The network computes its output layer by layer. For an input $x \in \mathbb{R}^2$,

$$h = W_1 x, \qquad a = \max(0, h), \qquad y = W_2\, a, \qquad W_1 = \begin{pmatrix} 1 & 0.5 \\ -0.5 & 1 \\ 1 & -1 \end{pmatrix}, \qquad W_2 = \begin{pmatrix} 1 & -1 & 1 \\ 1 & 1 & -1 \end{pmatrix}.$$

The first linear layer gives the three values $h$, one for each hidden neuron. The ReLU layer acts on each of the three values separately and replaces a negative value by 0. The second linear layer gives the two outputs $y$. Both linear layers have a bias of zero.

The script builds the model and prints it as PyTorch shows it:

```{literalinclude} ../../../examples/tutorial/step_1_load_a_network.py
:language: python
:start-after: "# [model]"
:end-before: "# [model-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_1_load_a_network/output.txt
:language: text
:class: output
:start-after: "== The PyTorch model =="
:end-before: "== Two outputs of the model =="
```

The model is an ordinary PyTorch module, so it can be evaluated on a batch of inputs:

```{literalinclude} ../../../examples/tutorial/step_1_load_a_network.py
:language: python
:start-after: "# [evaluate]"
:end-before: "# [evaluate-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_1_load_a_network/output.txt
:language: text
:class: output
:start-after: "== Two outputs of the model =="
:end-before: "== The network in n2v, from the PyTorch model =="
```

You can check both rows by hand. At $x = (1, -1)$ the hidden neurons receive $h = (0.5, -1.5, 2)$, the ReLU layer turns this into $a = (0.5, 0, 2)$, and the second linear layer gives $y = (2.5, -1.5)$. At $x = (-1, -1)$ the hidden neurons receive $(-1.5, -0.5, 0)$, no value is positive, and the output is $(0, 0)$. Remember the first point. Step 2 shows that no input of the box $[-1, 1]^2$ gives a larger first output than 2.5.

## Loading the network into n2v

[`n2v.NeuralNetwork`](#n2v.NeuralNetwork) is the object that n2v works with. It is created from a PyTorch model or from an ONNX file, and printing it lists the layers of the network.

::::{tab-set}
:sync-group: network-source

:::{tab-item} From a PyTorch model
:sync: pytorch

Pass the model to `n2v.NeuralNetwork`:

```{literalinclude} ../../../examples/tutorial/step_1_load_a_network.py
:language: python
:start-after: "# [load-pytorch]"
:end-before: "# [load-pytorch-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_1_load_a_network/output.txt
:language: text
:class: output
:start-after: "== The network in n2v, from the PyTorch model =="
:end-before: "== The network in n2v, from the ONNX file =="
```
:::

:::{tab-item} From an ONNX file
:sync: onnx

Pass the path of the file to [`n2v.NeuralNetwork.from_onnx`](#n2v.NeuralNetwork.from_onnx). The file `examples/tutorial/data/tiny_network/tiny_network.onnx` holds the same network, and `ONNX_FILE` is its path:

```{literalinclude} ../../../examples/tutorial/step_1_load_a_network.py
:language: python
:start-after: "# [load-onnx]"
:end-before: "# [load-onnx-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_1_load_a_network/output.txt
:language: text
:class: output
:start-after: "== The network in n2v, from the ONNX file =="
:end-before: "== The rules of the exact method on a star =="
```

An ONNX file states the shape of its input, so the table has one more column, `output shape`, with the shape of the values that each layer returns for one input. n2v converts the file to PyTorch modules when it loads it and compares the converted network with ONNX Runtime on random inputs.

The file was written from the PyTorch model with `torch.onnx.export`, by running `python examples/tutorial/tiny_network.py`.
:::
::::

The functions of the later steps, `n2v.reach`, `n2v.check_support` and `n2v.verify`, take a `NeuralNetwork` from either source. They also take a PyTorch model directly.

## How n2v represents the network

Both tables above describe the same three layers. The first line gives the number of layers and the number type of the weights. Then there is one row per layer.

- `ref` is the layer reference, the name that n2v gives the layer. It is made of the layer type and the position of the layer in the network, counted from 1. `ReLU_2` is the second layer, a ReLU.
- `layer` is the layer type.
- `reads` names the layer whose output this layer takes as its input, and `input` stands for the input of the network. In a chain like this one, each layer reads the one before it. In a network with branches, a layer can read an earlier layer or several layers, and the column lists all of them.

```{figure} ../../_generated/tutorial/step_1_load_a_network/step_1_tiny_network.svg
:alt: Four columns of circles, with 2, 3, 3 and 2 circles, for the input, the inputs of the hidden neurons, their outputs and the output. Lines join the columns, and the labels Linear_1, ReLU_2 and Linear_3 name the layer between each pair of columns.

The network as n2v represents it. Each column is a vector of values, and the label between two columns is the layer reference of the layer that maps one to the next. `ReLU_2` acts on each neuron separately.
```

A layer reference identifies one layer wherever n2v reports on the network or takes an option for a single layer. The next section shows the first such report.

```{note}
n2v finds the layers of a PyTorch model by tracing its `forward` method with `torch.fx`. A model whose `forward` branches on the values of its input cannot be traced. [How to load a network](../../how-to/networks-and-specifications/load-a-network.md) covers this case.
```

## Checking which analysis methods are supported

Now that the model is loaded into the tool, we need to decide how to do the analysis. n2v offers several reachability algorithms, which determine how the reachable set is computed, and several set types, which determine how the set that is propagated through the network is represented. The combination of algorithm and set type determines the cost of the computation as well as its precision. As a general rule, a cheaper computation incurs more over-approximation, and with it a higher risk of being unable to verify an instance that does satisfy its specification.

The algorithm is chosen with the `method` argument, which is `'exact'` or `'approx'`, and step 3 compares the two. The set type is the class of the set that is propagated, such as a star (`n2v.Star`) or a zonotope (`n2v.Zono`). n2v maps a set through a layer with a rule, a function of the library written for one layer type, one set type and one method. A combination of method and set type is supported for a network when every layer has such a rule. [`n2v.check_support`](#n2v.check_support) reports the rule that each layer of a network would get, without running anything.

The exact method on a star has a rule for every layer of this network.

```{literalinclude} ../../../examples/tutorial/step_1_load_a_network.py
:language: python
:start-after: "# [support-exact]"
:end-before: "# [support-exact-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_1_load_a_network/output.txt
:language: text
:class: output
:start-after: "== The rules of the exact method on a star =="
:end-before: "== The rules of the exact method on a zonotope =="
```

Each row gives the layer reference, the method asked for and the name of the rule. `report.supported` is `True` when every layer has a rule.

The exact method on a zonotope lacks a rule for the ReLU layer.

```{literalinclude} ../../../examples/tutorial/step_1_load_a_network.py
:language: python
:start-after: "# [support-gap]"
:end-before: "# [support-gap-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_1_load_a_network/output.txt
:language: text
:class: output
:start-after: "== The rules of the exact method on a zonotope =="
:end-before: "== The rules of the approximate method on a zonotope =="
```

The report names the layer without a rule by its layer reference, and its last line gives the way around it. The approximate method has a rule for every layer on a zonotope.

```{literalinclude} ../../../examples/tutorial/step_1_load_a_network.py
:language: python
:start-after: "# [support-approx]"
:end-before: "# [support-approx-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_1_load_a_network/output.txt
:language: text
:class: output
:start-after: "== The rules of the approximate method on a zonotope =="
:end-before: "figure:"
```

`n2v.check_support` takes two options that matter most.

| Option | Values | Default |
|---|---|---|
| `method` | `'exact'` or `'approx'` | `'approx'` |
| `set_type` | `n2v.Star`, `n2v.Zono`, `n2v.Box`, `n2v.Hexatope` or `n2v.Octatope` | `n2v.Star` |

For your own network, run `n2v.check_support` before a long analysis. The [layer support table](../../reference/layer-support.md) lists the rules of every layer type, and [How to check support before a run](../../how-to/reachability/check-support-before-a-run.md) covers the remaining options.

## Recap

- `n2v.NeuralNetwork(model)` loads a PyTorch model, and `n2v.NeuralNetwork.from_onnx(path)` loads an ONNX file.
- Printing the network shows one row per layer with its layer reference, its layer type and what it reads.
- A layer reference such as `ReLU_2` is the name that n2v gives one layer.
- `n2v.check_support(net, method=..., set_type=...)` reports the rule of every layer for a method and a set type, before any run.

## Next

[Step 2: Reachable sets](step-2-reachable-sets.md) computes every output that the network can produce on a set of inputs.

Related pages:

- [Neural networks](../../overview/neural-networks.md) in the theory section explains networks as compositions of layers.
- [How to load a network](../../how-to/networks-and-specifications/load-a-network.md) covers PyTorch models and ONNX files in more detail.
- [Layer reference](../../reference/glossary.md#layer-reference) in the glossary.
