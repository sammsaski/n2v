# Troubleshooting

Each entry gives a symptom with the message as n2v or Python prints it, its cause, and the fix. The messages come from runs of the tool. The names of layers, files and solvers in them are those of the examples.

## Reachability

### The exact method is refused at a layer

```text
n2v.errors.UnsupportedError: The exact method has no rule for 1 layer of this network on a Star: Sigmoid_2. The rule of each is an over-approximation. To accept it there, pass layer_methods={'Sigmoid_2': 'approx'}, or layer_methods={'Sigmoid': 'approx'} to accept it at every Sigmoid layer
```

**Cause.** The exact method runs only when every layer has an exact rule for the set type. A Sigmoid layer has only an approximate rule on a star, so the run is refused before the first layer.

**Fix.** Accept the approximation at that layer with `n2v.reach(model, input_set, "exact", config=n2v.ReachConfig(method="exact", layer_methods={"Sigmoid_2": "approx"}))`, or `{"Sigmoid": "approx"}` for every Sigmoid layer. The other layers keep their exact rules, and the result is an over-approximation. The last line of the record of the run states at how many layers an approximate rule ran, and the rows show which. [How to accept an approximation at one layer](../how-to/reachability/accept-an-approximation-at-one-layer.md) shows both forms of the key.

### The exact method is refused for a set type

```text
n2v.errors.UnsupportedError: method='exact' has no rules for a Box; use method='approx'
```

**Cause.** A run with the method `'exact'` takes a `Star` or an `ImageStar` as input set. For a `Box`, `Zono`, `ImageZono`, `Hexatope` or `Octatope` the method `'exact'` is refused as a whole, before the first layer. The exact rules that these set types have run under the method `'approx'`.

**Fix.** Use the method `'approx'` with that set type, or build the input set as a star: `n2v.Star.from_bounds(lb, ub)`.

### A layer has no rule for the set type

```text
n2v.errors.UnsupportedError: Star reachability not implemented for layer type: Softplus
```

```text
n2v.errors.UnsupportedError: Hexatope reachability not implemented for layer type: Sigmoid
```

**Cause.** n2v has no rule for this layer on this set type. It refuses rather than guess a result.

**Fix.** Run `n2v.check_support(model, method="approx", set_type=n2v.Hexatope)` before the run. It lists the rule of every layer and a line for each layer without one, such as `Sigmoid_2: no rule for Sigmoid on a Hexatope`. Choose a set type that has a rule for every layer. The [layer support table](layer-support.md) lists them. Where no set type has a rule for a layer, the sound methods cannot run on the network. The conformal method needs no rule, because it only calls the model, and its result is a box with a coverage and a confidence, as [How to bound a black-box model](../how-to/probabilistic/bound-a-black-box-model.md) describes.

### An exact run grows too large

There is no message. The run takes long or uses much memory. Logged at level INFO, the record of the run shows each layer as it finishes, with the number of sets that came out:

```text
INFO:n2v.nn.reach:reach: method 'exact'; input Star, 3 dimensions, bounds [-1, -1, -1] to [1, 1, 1]; run precision float64; weights float32
INFO:n2v.nn.reach:  Linear_1        linear_star_exact                 1         1    0.001
INFO:n2v.nn.reach:  ReLU_2          relu_star_exact                   1       541    4.564
INFO:n2v.nn.reach:  Linear_3        linear_star_exact               541       541    0.026
INFO:n2v.nn.reach:  ReLU_4          relu_star_exact                 541      2795   45.618
INFO:n2v.nn.reach:  Linear_5        linear_star_exact              2795      2795    0.115
INFO:n2v.nn.reach:result: 2795 Stars, exact
```

The network of this record has 3 inputs and two ReLU layers of 20 neurons. The approximate run of the same network returns one star.

**Cause.** The exact rule of a ReLU layer splits a star at every neuron whose input takes both signs on it, so the number of stars can double with each such neuron.

**Fix.** Watch the run with `logging.basicConfig(level=logging.INFO)`, or with `logging.getLogger("n2v.nn.reach").setLevel(logging.INFO)` where logging is set up already. Then take these steps in order. Verify the specification with `n2v.verify`, whose default stages try the search and the approximate method first. Use the method `'approx'`, or `'approx'` at some layers through `layer_methods`. Split the input region into smaller regions ([How to read an `UNKNOWN`](../how-to/verification/read-an-unknown.md)). Send the stars to worker processes ([How to run in parallel](../how-to/performance/run-in-parallel.md)).

### A config that names another method

```text
TypeError: config.method ('exact') disagrees with method= argument ('approx')
```

**Cause.** The field `method` of `n2v.ReachConfig` defaults to `'exact'`, and `n2v.reach` requires it to agree with its argument `method`.

**Fix.** Name the method in the config too: `n2v.reach(model, input_set, "approx", config=n2v.ReachConfig(method="approx", ...))`.

### A layer reference that the network does not have

```text
ValueError: layer_methods names 'Sigmoid_3', which is no layer reference of this network and no layer type; its layers are Linear_1, Sigmoid_2, Linear_3
```

**Cause.** A key of `layer_methods` is a layer reference as n2v prints it for the network, or a layer type.

**Fix.** Print the network, `print(n2v.NeuralNetwork(model))`, and take the reference from its first column. [How to load a network](../how-to/networks-and-specifications/load-a-network.md) explains the table.

### A layer in training mode

```text
n2v.errors.UnsupportedError: Layers of this model are in training mode (BatchNorm1d), where they compute another function than their rules model. Call model.eval() first
```

**Cause.** A model with a Dropout or a BatchNorm layer in training mode is refused. A PyTorch model is in training mode until `eval()` is called.

**Fix.** Call `model.eval()` before handing the model to n2v.

### The trace computes another function

```text
n2v.errors.UnsupportedError: the trace of Net computes another function than the network: its forward takes another way for the stand-in of torch.fx than for a tensor, for example behind isinstance, hasattr or try. Write the forward without that question
```

**Cause.** n2v works on the graph that `torch.fx` records while `forward` runs once with a stand-in for the input. A line such as `if isinstance(x, torch.Tensor)` gives another answer for the stand-in, so the graph is another network. n2v runs the network and its graph once on the same input and compares the calls. A similar message says that `forward` computes with values that change from call to call, such as a random number.

**Fix.** Write `forward` without the question. Make a random number an input of the network, or store it in a buffer that `forward` only reads.

### The conformal method on a set that is not a box

```text
TypeError: method='conformal' requires Box input, got Star
```

**Cause.** The conformal method draws its samples from a box.

**Fix.** Pass an `n2v.Box(lb, ub)` as the input set.

## Verdicts

### The verdict is `UNKNOWN`

```text
UNKNOWN: no method decided. falsify: no counterexample in 1 of 1 regions, approx: 1 of 1 regions not proved (0.29 s)
  falsify  UNKNOWN         0.27 s  no counterexample in 1 of 1 regions
  approx   UNKNOWN         0.02 s  1 of 1 regions not proved
```

**Cause.** No stage decided. The search found no counterexample, and the approximate sets meet the unsafe region. The specification may hold or fail.

**Fix.** [How to read an `UNKNOWN`](../how-to/verification/read-an-unknown.md) goes through the next steps, which are an exact stage, a split of the input region, tighter approximate rules, a stronger search.

### A stage is unsupported for a convolutional network

```text
UNKNOWN: no method decided. approx: Star reachability not implemented for layer type: Conv2d (0.02 s)
  approx   unsupported     0.02 s  Star reachability not implemented for layer type: Conv2d
```

**Cause.** The PyTorch model was given without the shape of its input, so `n2v.verify` built a flat star from the box of each input region, and a flat star is refused at a convolution.

**Fix.** Give the input shape without the batch axis, as in `n2v.verify(n2v.NeuralNetwork(model, input_size=(1, 28, 28)), spec)`. With it, `n2v.verify` builds an `n2v.ImageStar` for a network that has a convolution or a pooling layer. The extended tutorial [A convolutional network](../getting-started/extended-tutorials/convolutional-network.md) shows such a run.

### The search fails on a convolutional network

```text
RuntimeError: Expected 3D (unbatched) or 4D (batched) input to conv2d, but got input of size: [1, 16]
```

**Cause.** The search of `n2v.verify` and `n2v.falsify` feeds the flat box of the specification to a PyTorch model that does not say the shape of its input.

**Fix.** Give the input shape without the batch axis: `n2v.verify(n2v.NeuralNetwork(model, input_size=(1, 4, 4)), spec)`, and the same for `n2v.falsify`.

## Files

### An ONNX file that does not load

```text
FileNotFoundError: ONNX file not found: model.onnx
```

**Cause and fix.** The path does not lead to a file. A relative path is read from the folder in which Python runs.

```text
google.protobuf.message.DecodeError: Error parsing message with type 'onnx.ModelProto'
```

**Cause and fix.** The file is not an ONNX model, for example a text file or a model of another format. Export the network to ONNX again.

```text
onnx.onnx_cpp2py_export.checker.ValidationError: No Op registered for Mish with domain_version of 13

==> Context: Bad node spec for node. Name:  OpType: Mish
```

**Cause and fix.** The ONNX checker refuses the file. Here it uses an operator that the opset the file declares does not have. Export the network with an opset that has the operator, or without the operator.

```text
NotImplementedError: Converter is not implemented (OperationDescription(domain='', operation_type='Hardmax', version=13))
```

**Cause and fix.** The converter from ONNX to PyTorch has no rule for this operator. Export the network without it. [ONNX and VNN-LIB support](onnx-and-vnnlib-support.md) lists what loads.

### A specification file that is not read

```text
n2v.utils.vnnlib2.VNNLibParseError: prop.vnnlib: the text ends inside a statement: '(assert (>= X_0 -1.0) (assert (>= Y_0 2.'
```

**Cause and fix.** A parenthesis is missing. The reader reached the end of the text inside a statement, which it quotes. Close the statement.

```text
n2v.utils.vnnlib2.VNNLibParseError: prop.vnnlib: no formula the reader knows: ['foo', 'Y_0', '2.0']
```

**Cause and fix.** A statement uses an operator that the reader does not know. Write it with the operators of VNN-LIB.

```text
n2v.utils.vnnlib2.VNNLibParseError: prop.vnnlib: input 0 has no finite lower and upper bound in region 0
```

**Cause and fix.** The input region must be a box with finite ends. Assert a lower and an upper bound for every input.

```text
n2v.utils.vnnlib2.VNNLibParseError: prop.vnnlib: the unsafe set is empty because no assert names an output
```

**Cause and fix.** The file states no condition on the outputs, so there is nothing to verify. Assert the unsafe outputs.

`VNNLibParseError` is a `ValueError`. [How to write a specification](../how-to/networks-and-specifications/write-a-specification.md) reads a specification from a file.

### The `n2v` command refuses the element type of a query

```text
n2v: error: the query declares the element type float32, and n2v supports `real` only: its analysis is over the real numbers and does not model floating-point rounding. To ask for that analysis, declare the variables of the query as `real` (VNN-LIB 2.1, sections 3.5 and 6.3.2)
```

**Cause.** A query with `float32` variables asks about the rounded outputs of a float32 run. The sets of n2v hold the outputs over the real numbers, so an `unsat` of n2v would not answer that query.

**Fix.** To verify the network over the real numbers, write `real` in place of `float32` in each `declare-input` and `declare-output`. The ONNX file stays as it is. [How to verify from the command line](../how-to/verification/verify-from-the-command-line.md) lists what else the command refuses.

## Settings

### An unknown solver name

```text
ValueError: Unknown LP solver: 'clarabel'. Valid names: highs, highs-ds, highs-ipm, CLARABEL, SCS, ECOS, OSQP, GUROBI, MOSEK, CBC, GLPK, GLPK_MI, CPLEX, COPT, XPRESS, PIQP, PROXQP, SCIP, NAG, CUOPT, DAQP, SDPA
```

**Cause.** A solver name is spelled exactly as in the list, with the HiGHS names in lower case, the CVXPY names as CVXPY spells them.

**Fix.** Take the name from the list, here `'CLARABEL'`.

### A solver that is not installed

```text
n2v.errors.UnsupportedError: LP solver 'ECOS' is not installed: it runs through CVXPY, which does not find it. Install the Python package 'ecos', or use one of the installed solvers: highs, highs-ds, highs-ipm, CLARABEL, SCS, OSQP, GUROBI.
```

**Cause.** A CVXPY solver needs its own Python package. The list of installed solvers at the end of the message depends on the environment.

**Fix.** Install the package that the message names, or choose an installed solver. [How to choose an LP solver](../how-to/performance/choose-an-lp-solver.md) explains what the solver changes.
