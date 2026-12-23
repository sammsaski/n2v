# How to check support before a run

A run stops at the first layer that has no [rule](../../reference/glossary.md#rule) for its set type and method. [`n2v.check_support`](#n2v.check_support) reads the graph of the network without a run and lists every such layer at once.

## The answer

The network below is a small convolutional network with random weights and a Sigmoid layer in its head. The question is whether the exact method can run on it from an image star.

```python
import numpy as np
import torch
import torch.nn as nn

import n2v

torch.manual_seed(0)
model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                      nn.Linear(18, 4), nn.Sigmoid(), nn.Linear(4, 2))
model.eval()

report = n2v.check_support(model, method="exact", set_type=n2v.ImageStar)
print(report)
```

```text
1 layer without a rule
  Conv2d_1     exact   conv2d_star_exact
  ReLU_2       exact   relu_star_exact
  MaxPool2d_3  exact   maxpool2d_star_exact
  Flatten_4    exact   flatten_star_exact
  Linear_5     exact   linear_star_exact
  Sigmoid_6    exact   no rule
  Linear_7     exact   linear_star_exact
Sigmoid_6: the rule of Sigmoid on a ImageStar is an over-approximation. To accept it there, pass layer_methods={'Sigmoid_6': 'approx'}
```

The answer is no, because `Sigmoid_6` has only an approximate rule on an image star. The last line gives the way around, which [How to accept an approximation at one layer](accept-an-approximation-at-one-layer.md) explains.

## Reading the report

The printed report has three parts:

- The first line: "every layer has a rule", or the number of layers without one.
- One line per layer, in the order of the graph, with the layer reference, the method asked for that layer, and the name of the rule, `<layer>_<set>_<method>`. A gap reads `no rule`. A function or method call in the forward of the model, such as `x.view(...)` or `x.clone()`, reads `decided by the walk`: the report names no rule for it, and the run decides at that node. In measured runs a `view` ran `reshape_star_exact`, and a `clone` passed its sets on without a rule.
- One line per gap, starting with its reference, with the way around it where there is one.

The same facts are attributes of the [`n2v.SupportReport`](#n2v.SupportReport):

```python
print(report.supported)
print(report.gaps)
for reference, layer_type, method, rule in report.layers:
    print(f"{reference:12s} {layer_type:10s} {method:6s} {rule}")
```

```text
False
("Sigmoid_6: the rule of Sigmoid on a ImageStar is an over-approximation. To accept it there, pass layer_methods={'Sigmoid_6': 'approx'}",)
Conv2d_1     Conv2d     exact  conv2d_star_exact
ReLU_2       ReLU       exact  relu_star_exact
MaxPool2d_3  MaxPool2d  exact  maxpool2d_star_exact
Flatten_4    Flatten    exact  flatten_star_exact
Linear_5     Linear     exact  linear_star_exact
Sigmoid_6    Sigmoid    exact  None
Linear_7     Linear     exact  linear_star_exact
```

`rule` is `None` for a gap and for a line that reads `decided by the walk`.

## Other set types and methods

`set_type` is the class of the input set, and `method` is `'approx'` (the default) or `'exact'`. A `Box` has no rule for the convolution and the max pooling, and no option gets around that:

```python
print(n2v.check_support(model, method="approx", set_type=n2v.Box))
```

```text
2 layers without a rule
  Conv2d_1     approx  no rule
  ReLU_2       approx  relu_box_exact
  MaxPool2d_3  approx  no rule
  Flatten_4    approx  flatten_box_exact
  Linear_5     approx  linear_box_approx
  Sigmoid_6    approx  sigmoid_box_exact
  Linear_7     approx  linear_box_approx
Conv2d_1: no rule for Conv2d on a Box
MaxPool2d_3: no rule for MaxPool2d on a Box
```

`layer_methods` takes the same mapping as in `ReachConfig`. With it, the Sigmoid layer has a rule:

```python
print(n2v.check_support(model, method="exact", set_type=n2v.ImageStar,
                        layer_methods={"Sigmoid": "approx"}).supported)
```

```text
True
```

## What the report does not say

- `supported` does not say that a run ends in time. Under `'exact'` the number of stars can grow fast, and the report does not count them.
- A rule can still refuse the sets that reach it.
- The lines `decided by the walk` are not checked, and a run can stop at one of them. In measured runs, an indexing such as `x[:, :1]`, a method call such as `h.relu()`, and a sum or a concatenation of two branches written in the forward of a PyTorch model (`a + b`, `torch.cat`) were all listed as decided by the walk, and the run stopped at them with a `NotImplementedError`.
- The method `'exact'` runs on a `Star` or an `ImageStar` only. For another set type the run refuses `'exact'` as a whole, also where the report lists exact rules. Ask for `method="approx"` there.
- The report for `set_type=n2v.Star` or `set_type=n2v.Zono` lists, for an image layer, the rule of the image form of the set. A flat star or zonotope does not enter a convolution, so a network that starts with one needs an `ImageStar` or an `ImageZono` as its input set.

## Where to go next

- The table of every layer type against every set type and method: [Layer support](../../reference/layer-support.md).
- Choose the set type and the method: [How to choose a set type and a method](choose-a-set-type-and-a-method.md).
- The rule that ran for each layer, after a run: [How to read the record of a run](read-the-record-of-a-run.md).
- What a rule does: [Reachability, layer by layer](../../overview/reachability.md).
