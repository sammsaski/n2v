# How to read the record of a run

Every run of `n2v.reach` with `'exact'` or `'approx'` keeps a [record](../../reference/glossary.md#record-of-the-run) of what was asked, which rule ran at each layer, how many sets went in and came out, and what the result is. This guide reads the printed record line by line and gets the same facts from the [`n2v.ReachResult`](#n2v.ReachResult).

## The answer

Print `result.record`. The run below is the exact method on the tiny network of the tutorial.

```python
import numpy as np
import torch
import torch.nn as nn

import n2v

model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
with torch.no_grad():
    model[0].weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]))
    model[2].weight.copy_(torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))
    model[0].bias.zero_()
    model[2].bias.zero_()
model.eval()

input_set = n2v.Star.from_bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
result = n2v.reach(model, input_set, "exact")
print(result.record)
```

```text
reach: method 'exact'; input Star, 2 dimensions, bounds [-1, -1] to [1, 1]; run precision float64; weights float32
  ref       rule               sets in  sets out  seconds
  Linear_1  linear_star_exact        1         1    0.001
  ReLU_2    relu_star_exact          1         6    0.016
  Linear_3  linear_star_exact        6         6    0.001
result: 6 Stars, exact
```

## The first line

The first line states what was asked:

- `method 'exact'`: the method of the run. When the run has `layer_methods`, they follow, as in `method 'exact', layer_methods {'Tanh': 'approx'}`.
- `input Star, 2 dimensions`: the type of the input set and its number of entries.
- `bounds [-1, -1] to [1, 1]`: the bounds of the input set, for a `Star`, a `Zono` or a `Box`. For more than eight entries the line gives the smallest lower and the largest upper bound, as `bounds within [0, 1]`.
- `run precision float64`: the number type in which the input set stores its values. `from_bounds` stores float64.
- `weights float32`: the number types of the weights of the network.

A network loaded from an ONNX file adds the number type that the file declares for its input:

```python
acas = n2v.NeuralNetwork.from_onnx("examples/tutorial/data/acasxu/ACASXU_run2a_2_1_batch_2000.onnx")
prop = n2v.load_vnnlib("examples/tutorial/data/acasxu/prop_2.vnnlib")
print(n2v.reach(acas, n2v.Star.from_bounds(prop["lb"], prop["ub"]), "approx").record.header)
```

```text
reach: method 'approx'; input Star, 5 dimensions, bounds [0.6, -0.5, -0.5, 0.45, -0.5] to [0.679858, 0.5, 0.5, 0.5, -0.45]; run precision float64; weights float32; ONNX input type float32
```

## The table

One row per layer, in the order in which the layers ran:

- `ref`: the layer reference, as the printed network lists it.
- `rule`: the rule that ran, named `<layer>_<set>_<method>`. Under `'approx'`, a layer that has only an exact rule runs that one, so the rows of an approximate run can name exact rules. A row that reads `graph walk (exact)` or `graph walk (approx)` is a step that the walk through the graph computes without a rule. In a measured run this was the call `h.size(0)` in the forward of a model, whose value is a number and carries no set. The word in parentheses is the method of the run, and a row `graph walk (approx)` counts as not exact. In a measured run under `'approx'` of a Linear layer, a call `h.size(0)` and a `view`, every other row named an exact rule, and the last line read `An over-approximation: size_2 ran graph walk (approx).`
- `sets in` and `sets out`: the number of sets that entered and left the layer. A split shows as more sets out than in. `ReLU_2` turned one star into six. For a layer that reads two operands, `sets in` counts the operand with the most sets.
- `seconds`: the wall time of the layer.

## The last line

The last line gives the number and the type of the output sets, and whether they are exact. The word `exact` says that every layer ran an exact rule, so the union of the sets is the reachable set in real arithmetic. [What a result means](../../overview/what-a-result-means.md) says what n2v does about floating point. Otherwise the line counts the layers whose rule is not exact, and the rows above show which ones they are.

```python
approx = n2v.reach(model, input_set, "approx")
print(approx.record.result)
```

```text
result: 1 Star, over-approximation at 1 of 3 layers
```

Such a result holds every output of the network on the input set, and possibly more.

## The same facts in code

```python
record = result.record
print(record.header)
for row in record.layers:
    print(f"{row.reference:9s} {row.rule:18s} {row.sets_in:2d} {row.sets_out:2d} {row.seconds:.3f} {row.exact}")
print(record.result)
print(result.exact, result.method, len(result), result.output_shape, f"{result.seconds:.3f}")
```

```text
reach: method 'exact'; input Star, 2 dimensions, bounds [-1, -1] to [1, 1]; run precision float64; weights float32
Linear_1  linear_star_exact   1  1 0.001 True
ReLU_2    relu_star_exact     1  6 0.016 True
Linear_3  linear_star_exact   6  6 0.001 True
result: 6 Stars, exact
True exact 6 (1, 2) 0.025
```

- `record.header`, `record.layers` and `record.result` are the three parts of the printed record. Each row is a `LayerRecord`. Its `exact` is `True` when the rule that ran is exact.
- `result.exact` is `True` when every layer ran an exact rule, the same answer as the last line.
- `result.method` is the method of the call, `len(result)` the number of output sets, and `result.seconds` the wall time of the whole run.
- `result.output_shape` is the shape of the tensor that the model returns for one input, with its batch axis of 1.
- The result is a sequence of its sets, so `result[0]` is the first star, and `for output_set in result` goes through all of them. `result.bounds()` gives the bounds of every output over all the sets.

## Watch a long run

The walk also writes each line to the logger `n2v.nn.reach` at the level INFO, as soon as a layer ends. Turn the logger on to follow a run that takes long:

```python
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")
result = n2v.reach(model, input_set, "exact")
```

```text
reach: method 'exact'; input Star, 2 dimensions, bounds [-1, -1] to [1, 1]; run precision float64; weights float32
  Linear_1        linear_star_exact                 1         1    0.001
  ReLU_2          relu_star_exact                   1         6    0.010
  Linear_3        linear_star_exact                 6         6    0.001
result: 6 Stars, exact
```

The log has no line of column names, and its columns have a fixed width. The same record is in `result.record` when the run ends.

## Where to go next

- The layer references and how a network is printed: [How to load a network](../networks-and-specifications/load-a-network.md).
- The rule of each layer before a run: [How to check support before a run](check-support-before-a-run.md).
- What exact and approximate sets can prove: [What a result means](../../overview/what-a-result-means.md).
- The tutorial reads its first record in [Step 2](../../getting-started/tutorial/step-2-reachable-sets.md).
