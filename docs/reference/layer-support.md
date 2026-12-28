# Layer support

Which layer types have a rule, on which set type and for which method. The script `docs/tables/layer_support.py` writes the tables of this page, except those under How to read a cell, Columns and forms and Conditions inside a rule. It asks [`n2v.check_support`](#n2v.check_support) and confirms each answer by a run of [`n2v.reach`](#n2v.reach) on a network of one layer.

## Check your own network

[`n2v.check_support`](#n2v.check_support) reads the graph of a network and names the rule of each layer for a method and a set type, without a run. Every gap is listed at once, where a run stops at the first.

```python
import torch.nn as nn
import n2v

model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2), nn.Sigmoid()).eval()
print(n2v.check_support(model, method="exact", set_type=n2v.Star))
```

```text
1 layer without a rule
  Linear_1   exact   linear_star_exact
  ReLU_2     exact   relu_star_exact
  Linear_3   exact   linear_star_exact
  Sigmoid_4  exact   no rule
Sigmoid_4: the rule of Sigmoid on a Star is an over-approximation. To accept it there, pass layer_methods={'Sigmoid_4': 'approx'}
```

Each row is a layer reference, the method asked for it and the rule of that method. `set_type` takes Star, Zono, Box, Hexatope or Octatope, and also ImageStar or ImageZono, which give the rules of Star or Zono. `layer_methods` takes the same mapping as [`n2v.ReachConfig`](#n2v.ReachConfig).

## How to read a cell

| Cell | Meaning |
|---|---|
| exact | The layer type has an exact rule on the set type. It returns the image of its input set in real arithmetic. |
| approx | The layer type has an approximate rule. It returns a set that holds the image. |
| exact, approx | Both rules exist. |
| – | No rule. A run refuses the layer for both methods. |

How a method picks the rule of a layer:

| Method of the layer | Rule that runs |
|---|---|
| `'approx'` | The approximate rule. Where the cell is exact alone, the exact rule, since it holds every output too. |
| `'exact'` | The exact rule. Where the cell is approx alone, the run stops before the first layer, and the message names the `layer_methods` entry that accepts the over-approximation, as in the example above. |

The method of a run applies to every layer. `layer_methods` sets the method of single layers by layer reference (`ReLU_2`) or by layer type (`ReLU`).

The method `'exact'` for a whole run takes a Star or an ImageStar. With a Zono, a Box, a Hexatope or an Octatope it is refused before the first layer. On those set types the exact rules run under the method `'approx'`: by themselves where the cell is exact alone, and where `layer_methods` sets the layer to `'exact'`.

## Columns and forms

| Column or form | Meaning |
|---|---|
| Star, ImageStar | check_support answers for the two together. A flat Star goes into the layers of form flat, an ImageStar into the layers of form image. Both go into the layers of form flat or image. |
| Zono, ImageZono | The same for the zonotope and its image form. |
| Box, Hexatope, Octatope | These set types have no image form. |
| Form flat | The layer takes a flat set. An ImageStar is refused (checked for Linear and Softmax). |
| Form image | The layer takes an ImageStar or an ImageZono. A flat Star or Zono is refused at the run, also where check_support names the rule (checked for Conv2d, ConvTranspose2d, AvgPool2d, AdaptiveAvgPool2d, MaxPool2d, ZeroPad2d and Upsample). |
| Form flat or image | The layer takes both. |

[`n2v.verify`](#n2v.verify) builds its star from the box of a specification. The star is an ImageStar for a network that has a layer of form image and an input with the three axes (channels, height, width), and a flat Star otherwise.

## Layer types and set types

### Affine layers

```{include} ../_generated/reference/layer_support_affine.md
```

### Activations

```{include} ../_generated/reference/layer_support_activations.md
```

GELU is also the layer that `load_onnx` makes of the nodes Div, Erf, Add and Mul that spell it out in an ONNX file.

### Normalization

```{include} ../_generated/reference/layer_support_normalization.md
```

RMSNorm is the layer that `load_onnx` makes of the nodes that spell it out in an ONNX file.

### Pooling and image layout

```{include} ../_generated/reference/layer_support_pooling_and_image_layout.md
```

### Shape and selection

```{include} ../_generated/reference/layer_support_shape_and_selection.md
```

### Arithmetic with a constant

```{include} ../_generated/reference/layer_support_arithmetic.md
```

### Comparison and choice

Compare is the layer type of Equal, Less, LessOrEqual, Greater, GreaterOrEqual and of a Cast to bool, which is `x != 0`. An entry that the bounds of the operands decide is 0 or 1, and any other entry is a number in [0, 1]. Where takes the chosen branch in an entry whose condition is decided, and the interval hull of both branches in any other entry. Both take operands that are computed or constant. An image set has no rule.

```{include} ../_generated/reference/layer_support_comparison.md
```

### Reductions

```{include} ../_generated/reference/layer_support_reductions.md
```

### Rounding

```{include} ../_generated/reference/layer_support_rounding.md
```

### Graph layers

The layers of a graph neural network take a GraphStar, the set type of [`n2v.nn.GraphNeuralNetwork`](#n2v.nn.GraphNeuralNetwork). Its `reach` looks up the rule of each layer in the same table of rules and refuses a method without a rule before the first layer runs. The chapter [Graph neural networks](../overview/graph-neural-networks.md) explains the rules.

```{include} ../_generated/reference/layer_support_graph.md
```

The row of Pow is that of the exponents 2 and 3. See [Pow by its exponent](#pow-by-its-exponent). The rows of Add, Sub, Mul, Div, MatMul and Concat hold where one operand is a constant. See [Operations of two computed operands](#operations-of-two-computed-operands). These rows are those of the ONNX operators of the same names. In the forward of a PyTorch model, arithmetic such as `x + 1` or `x * 2` is refused by the run. See [Calls inside a forward](#calls-inside-a-forward).

## Conditions inside a rule

check_support names the rule of a layer type. Some rules refuse a layer of their type when the run reaches it:

| Layer type | Answered | Refused at the run |
|---|---|---|
| Upsample | Nearest-neighbor mode with a whole scale factor | Another mode (`nn.Upsample(mode='bilinear')`, an ONNX Resize in linear mode), or a factor such as 1.5 |
| GlobalAvgPool | `nn.AdaptiveAvgPool2d` whose output size divides the image into equal blocks (output 2 on a 4 x 4 image) | An output size that does not (output 3 on a 4 x 4 image) |
| Pad | Pads of 0 or more | A negative pad (`nn.ZeroPad2d(-1)`) |
| ReduceMax, ReduceMin, ReduceProd, ReduceLogSumExp | A reduction over axes of size 1, where it returns its input | A reduction over an axis of size 2 or more |
| Pow | See [Pow by its exponent](#pow-by-its-exponent) | |

## Pow by its exponent

A Pow layer with a constant exponent, and with a constant base, from runs on an input set within [1, 2]:

```{include} ../_generated/reference/pow_exponents.md
```

A constant base must be one positive number of a floating type. The rule keeps the range of each entry and drops its ties to the input.

## The sum of a Softmax

The entries of a softmax add up to 1. The star rule states this with two constraints per group of entries, so a property such as "the first two scores add up to at most 1.01" can be proved. Zonotopes and boxes hold the range of each entry only.

## Operations of two computed operands

Add, Sub, Mul, Div, MatMul and Concat nodes of an ONNX file where both operands are computed from the input. "One branch" means that both operands are the same tensor (`x + x`). "Two branches" means that one operand passes through a ReLU first (`relu(x) + x`). The cells come from runs on an input set within [1, 2]:

```{include} ../_generated/reference/two_operands.md
```

The sum, the difference and the concatenation are exact on stars whose operands share their predicate variables (one branch). The same operations written in the forward of a PyTorch model (`h + h`, `torch.relu(h) + h`, `torch.cat`) run the same rules.

## Rules that check_support names and the run refuses

In these cells of the last two tables check_support names a rule, and the run refuses the layer:

```{include} ../_generated/reference/named_but_refused.md
```

## Layers from PyTorch

The layer type that n2v reads for each PyTorch module:

```{include} ../_generated/reference/pytorch_modules.md
```

### Calls inside a forward

A function or method call inside `forward` is a node of the graph too. A call that has a layer with the same meaning becomes that layer when n2v traces the model: `x + y` is an Add, `torch.cat` a Concat. These calls ran, each on a Star with the method `'approx'`. "graph walk (approx)" is the name that the record of the run gives to a node that the walk answers itself:

```{include} ../_generated/reference/pytorch_calls.md
```

Every other call is a gap in the report of check_support, and the run refuses it. Examples:

```{include} ../_generated/reference/pytorch_calls_refused.md
```

A call that writes into its input (`h += y`, `h.relu_()`, `F.relu(h, inplace=True)`) is the layer without the write, as long as no later call reads the memory it wrote into. n2v refuses it otherwise, and also when it writes into the input of the network or into a stored tensor. A call with an argument that the layer does not know, such as `alpha=2` above, is refused as well.

The layer types of ONNX operators are on the page [ONNX and VNN-LIB support](onnx-and-vnnlib-support.md).

## The rules of each layer type

Each rule links to its entry in the [layer rules](../api/layer-rules.rst) of the API reference.

```{include} ../_generated/reference/layer_rules.md
```
