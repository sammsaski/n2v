# How to accept an approximation at one layer

The method `'exact'` is refused when a layer has no exact rule on the set type, for example a Tanh layer on a star. This guide keeps `'exact'` for every other layer and accepts the approximate rule where there is no exact one.

## The refusal

The network below has two Tanh layers and one ReLU layer. Its weights are random.

```python
import numpy as np
import torch
import torch.nn as nn

import n2v

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 4), nn.ReLU(),
                      nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 2))
model.eval()
net = n2v.NeuralNetwork(model)
print(net)

input_set = n2v.Star.from_bounds(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
try:
    n2v.reach(net, input_set, "exact")
except n2v.UnsupportedError as refusal:
    print(refusal)
```

```text
NeuralNetwork: 7 layers, weights float32
  ref       layer   reads
  Linear_1  Linear  input
  Tanh_2    Tanh    Linear_1
  Linear_3  Linear  Tanh_2
  ReLU_4    ReLU    Linear_3
  Linear_5  Linear  ReLU_4
  Tanh_6    Tanh    Linear_5
  Linear_7  Linear  Tanh_6
The exact method has no rule for 2 layers of this network on a Star: Tanh_2, Tanh_6. The rule of each is an over-approximation. To accept it there, pass layer_methods={'Tanh_2': 'approx', 'Tanh_6': 'approx'}, or layer_methods={'Tanh': 'approx'} to accept it at every Tanh layer
```

The refusal comes before the first layer runs. It names every layer without an exact rule and the two ways to accept the approximation.

## The answer: `layer_methods`

`layer_methods` of [`n2v.ReachConfig`](#n2v.ReachConfig) sets the method of single layers where it differs from the method of the run. A key is a layer type, for every layer of that type, or a layer reference as the printed network lists it, for that one layer.

```python
config = n2v.ReachConfig(method="exact", layer_methods={"Tanh": "approx"})
result = n2v.reach(net, input_set, "exact", config=config)
print(result.record)
print(result.exact)
```

```text
reach: method 'exact', layer_methods {'Tanh': 'approx'}; input Star, 2 dimensions, bounds [-1, -1] to [1, 1]; run precision float64; weights float32
  ref       rule               sets in  sets out  seconds
  Linear_1  linear_star_exact        1         1    0.001
  Tanh_2    tanh_star_approx         1         1    0.015
  Linear_3  linear_star_exact        1         1    0.001
  ReLU_4    relu_star_exact          1         5    0.021
  Linear_5  linear_star_exact        5         5    0.001
  Tanh_6    tanh_star_approx         5         5    0.051
  Linear_7  linear_star_exact        5         5    0.001
result: 5 Stars, over-approximation at 2 of 7 layers
False
```

Both Tanh layers ran their approximate rule, and the ReLU layer still split the star into five. The key `{"Tanh_2": "approx", "Tanh_6": "approx"}` gives the same run. A reference alone covers one layer only, so the other Tanh layer is still refused:

```python
try:
    n2v.reach(net, input_set, "exact", config=n2v.ReachConfig(layer_methods={"Tanh_2": "approx"}))
except n2v.UnsupportedError as refusal:
    print(refusal)
```

```text
The exact method has no rule for 1 layer of this network on a Star: Tanh_6. The rule of each is an over-approximation. To accept it there, pass layer_methods={'Tanh_6': 'approx'}, or layer_methods={'Tanh': 'approx'} to accept it at every Tanh layer
```

The rules of `layer_methods`:

- A value is `'exact'` or `'approx'`.
- A reference wins over a type, so `{"ReLU": "exact", "ReLU_4": "approx"}` runs `ReLU_4` under `'approx'`.
- A layer type that the network does not hold is accepted and does nothing, so one mapping serves several networks.
- A key that is neither a reference of the network nor a layer type is refused with a `ValueError` that lists the references of the network.
- The `method` of the `ReachConfig` must be the method given to `n2v.reach`. Its default is `'exact'`. A config for an `'approx'` run needs `method="approx"`, or the run is refused with a `TypeError`.

The mapping works in the other direction too: `n2v.ReachConfig(method="approx", layer_methods={"ReLU_4": "exact"})`, given to `n2v.reach(net, input_set, "approx", config=...)`, splits the star at `ReLU_4` and relaxes every other nonlinear layer.

## What the result states

The first line of the record repeats the `layer_methods` of the run, and each row names the rule that ran. The last line says that the result is an [over-approximation](../../reference/glossary.md#over-approximation) and counts the layers whose rule is not exact, and `result.exact` is `False`. The union of the sets still holds every output of the network on the input set, so an empty intersection with an unsafe region proves the specification. A set that meets the unsafe region proves nothing, since the part it meets may lie outside the reachable set.

## Check before the run

`n2v.check_support` takes the same mapping and lists the method and the rule of every layer:

```python
print(n2v.check_support(net, method="exact", layer_methods={"Tanh": "approx"}))
```

```text
every layer has a rule
  Linear_1  exact   linear_star_exact
  Tanh_2    approx  tanh_star_approx
  Linear_3  exact   linear_star_exact
  ReLU_4    exact   relu_star_exact
  Linear_5  exact   linear_star_exact
  Tanh_6    approx  tanh_star_approx
  Linear_7  exact   linear_star_exact
```

## In `n2v.verify`

A `ReachConfig` in place of a stage name runs that stage with its options:

```python
unsafe = n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-0.2]))   # output 1 >= 0.2
spec = n2v.Spec.from_box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), unsafe)
stage = n2v.ReachConfig(method="exact", layer_methods={"Tanh": "approx"})
print(n2v.verify(net, spec, methods=("falsify", stage)))
```

```text
UNSAT: exact: every region proved (1) (0.41 s)
  falsify  UNKNOWN         0.32 s  no counterexample in 1 of 1 regions
  exact    UNSAT           0.09 s  every region proved (1)
```

The stage is listed under its method, `exact`. Its `UNSAT` is a proof, for the reason given in [What the result states](#what-the-result-states).

## Where to go next

- Find the layers without an exact rule before a run: [How to check support before a run](check-support-before-a-run.md).
- Read every line of the record: [How to read the record of a run](read-the-record-of-a-run.md).
- What an over-approximation can and cannot prove: [From sets to a verdict](../../overview/from-sets-to-a-verdict.md).
- The tutorial meets the same refusal in [Step 3](../../getting-started/tutorial/step-3-exact-and-approximate.md).
