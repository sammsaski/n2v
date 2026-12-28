# ONNX and VNN-LIB support

What n2v loads from an ONNX file and what it reads from a VNN-LIB specification file. The tables of operators are written by `docs/tables/layer_support.py` from files of one node that it loads and runs.

## Loading an ONNX file

[`n2v.NeuralNetwork.from_onnx(path, check_onnxruntime=True)`](#n2v.NeuralNetwork.from_onnx) loads a file into a network. [`n2v.utils.load_onnx`](#n2v.utils.load_onnx) returns the PyTorch module alone. [`n2v.verify`](#n2v.verify) also takes the path of an ONNX file as its model. The steps of a load, in order:

| Step | What happens |
|---|---|
| The file | A path that does not exist raises FileNotFoundError. The ONNX checker checks the file. |
| Repeated constants | An Identity node of a constant becomes a constant. torch writes one for the second of two equal weights. |
| Refused nodes | A node that the converter would read as another operation than the file states is refused with UnsupportedError, which names the node. See [Refused nodes](#refused-nodes). |
| Shape subgraphs | A subgraph that computes shapes (Shape, ConstantOfShape) is folded to constants, with the batch axis fixed to 1. |
| Weights as nodes | Constant nodes that give the weights of a layer (Conv, ConvTranspose, Gemm and the normalization layers) become stored weights. |
| Quantized constants | QuantizeLinear and DequantizeLinear nodes over constants are folded into the constants. |
| Equal nodes | Some nodes are written in an equal form that has a rule: the padding of `auto_pad` for an image of fixed size, the axes of a ReduceSum that names none, Expand as a product with ones, `x * x` as `x` to the power 2, and a graph output that is a constant. |
| Conversion | The graph becomes a PyTorch module by onnx2torch. Operators of opsets up to 25 whose definition changed only in the number types are read as in the older opset. A file with an operator version that the converter has no rule for is converted to opset 13 first. |
| Input shape and type | The module keeps the input shape that the file declares (None for an open axis) and its number type, such as float32. A file with several inputs keeps neither. |
| Comparison with onnxruntime | The module and onnxruntime run on 4 random inputs drawn from [-1, 1) in the declared shape and type, an open axis taken as 1. A largest difference above 1e-4, divided by the largest absolute output of onnxruntime where that exceeds 1, raises ModelError. An input that is not a floating tensor, or a file that onnxruntime cannot run, raises UnsupportedError. `check_onnxruntime=False` leaves this step out. |

A reach run needs a network of one input and one output, and a graph of two inputs or two outputs is refused at the run. [`n2v.verify`](#n2v.verify) joins several inputs into one input vector and several outputs into one output vector when it gets the path of the ONNX file and a property that declares them. A float64 input and an open batch axis load and run. An input without a batch axis, such as `[5]` or `[3, 4]`, loads and runs too: the search for a counterexample then runs the network on one input at a time, which is slower.

## Refused nodes

| Operator | Refused when |
|---|---|
| Every Reduce operator except ReduceSum | The axes are given as an input (opset 18 or later) and computed by the graph. Constant axes are read. |
| ReduceSum | A reduction over every axis with `keepdims=0`. |
| ReduceMax, ReduceMin, ReduceProd | `keepdims=0` with several axes that are negative or not in ascending order. |
| AveragePool | A dilation other than 1. |
| Resize (opset 11 or later) | The coordinate rule 'tf_crop_and_resize', or nearest mode with a pair of coordinate and rounding rules whose index map differs from that of the converter ('asymmetric' with 'floor'), or that cannot be compared without the input shape and constant scales or sizes. The options of opsets 18 and 19: `antialias`, `axes`, `keep_aspect_ratio_policy`, and the coordinate rule 'half_pixel_symmetric' with an interpolating mode. |
| ConvTranspose | An `output_shape` that asks for another size than the pads give. |
| Split (before opset 18) | No split sizes, and an axis that cannot be divided into equal outputs. |
| Split (opset 18 or later) | A `num_outputs` that leaves the last output empty, or split sizes computed by the graph. |
| Pad (before opset 11) | A constant value other than 0. |
| Pad (opset 18 or later) | The axes are given as an input. |
| Gemm | `alpha` or `beta` other than 1 whose product with the stored weight or bias is not a float32 number. |
| Graph outputs | An output that is a graph input or a constant. |

## Operators with a rule

The layer type that n2v reads for each ONNX operator. The set types and methods of each layer type are on the page [Layer support](layer-support.md).

```{include} ../_generated/reference/onnx_operators.md
```

A Resize or Upsample node has a rule in nearest-neighbor mode only. The run refuses another mode.

## Operators that load without a rule

These operators load, check_support lists them as layers without a rule, and a run refuses them. The list holds the operators that the table script loads. Others load without a rule too (Celu, Selu and Softsign among them), so ask check_support about your own network.

```{include} ../_generated/reference/onnx_without_rule.md
```

## Reading a VNN-LIB file

[`n2v.load_vnnlib(path)`](#n2v.load_vnnlib) reads a specification file into a dict. [`n2v.Spec.from_vnnlib`](#n2v.Spec.from_vnnlib) turns the dict of a linear specification into a `Spec`. [`n2v.verify`](#n2v.verify) takes the path, the dict or the `Spec`.

| Version | Statements |
|---|---|
| 1.0 | `declare-const` of each input `X_i` and each output `Y_j` as `Real`, and `assert`. |
| 2.0, 2.1 | `vnnlib-version`, `declare-network` with `declare-input` and `declare-output` (name, number type, shape), `declare-hidden` (the same, and the name of the value in the ONNX file, in quotes) and `equal-to` or `isomorphic-to`, and `assert`. An entry is named by its index, as `X[0]`. |

The [`n2v` command](../how-to/verification/verify-from-the-command-line.md) reads versions 2.0 and 2.1 with the official parser of the standard and is stricter: it takes the element type `real` only.

A file is read as version 2.0 when it holds a `vnnlib-version` or a `declare-network` statement. A statement that its version does not have is refused.

| Text | Read as |
|---|---|
| All asserts together | The unsafe condition. An input of the input region whose output makes every assert hold is a counterexample. |
| `<=`, `<`, `>=`, `>`, `==`, `!=`, `and`, `or`, `+`, `-`, `*`, `/` | The comparisons, connectives and arithmetic that an assert can hold. |
| A comparison of one input with a number | A bound of the input box. |
| An `or` over inputs | One input region per case, up to 20000 regions. |
| A hidden node | An output that follows the declared outputs. |
| A comparison over several inputs, or over inputs and outputs | A row of the unsafe region. The output vector then ends with a copy of the inputs. |
| A comparison over outputs | A row of the unsafe region $G y \le g$. An `or` over outputs, a choice between rows. |
| A decimal compared with one name | The nearest float64 number. For a name of type `real`, and in a file of version 1.0, a proof takes the decimal rounded outward instead, so that an `UNSAT` holds for the decimal as it is written. |
| Any other stored number | Computed in exact fractions and rounded outward, so that the stored set holds every point that the text accepts. |

Three kinds of specification are read:

| Kind | Text | How it is used |
|---|---|---|
| Linear | Linear comparisons over the inputs and outputs of one network | `Spec.from_vnnlib`, or `n2v.verify` with the path or the dict. |
| Nonlinear | A product of two names, a division by a name, or `!=` on an output | Kept as expression trees, with `'format'` equal to `'nonlinear'`. `Spec.from_vnnlib` raises ValueError. Pass the dict or the path to `n2v.verify`. |
| Relational | Several networks declared in one file (version 2.0) | `'format'` equal to `'relational'`. `n2v.verify` takes `model={name: model, ...}`, one model per declared network. A network that is declared `equal-to` another one may be left out. |

A property over several inputs, several outputs or hidden nodes, or with a comparison over several inputs or over inputs and outputs, needs the path of the ONNX file as the model of `n2v.verify`. The dict holds these tensors under `'tensors'`, and `load_onnx(path, tensors=...)` gives the network with one input and one output vector. The tensors must be of one floating number type. `result.counterexample.x` holds the declared inputs one after another and `result.counterexample.y` the declared outputs.

Refused with VNNLibParseError, a ValueError:

| Text | Message |
|---|---|
| A hidden node in a file of several networks | a hidden node is not supported in a property of several networks |
| No assert that names an output | the unsafe set is empty because no assert names an output |
| An input without a finite lower and upper bound | input 0 has no finite lower and upper bound in region 0 |
