# How to choose a set type and a method

A run of `n2v.reach` needs a set type for the input set and a method, `'exact'` or `'approx'`. This guide gives a table for the choice and the runs that the table rests on.

## The table

| Your case | Set type and method | What you get |
|---|---|---|
| You need the reachable set itself, or a proof that `'approx'` leaves open, and every layer has an exact rule | `Star`, `'exact'` (`ImageStar` for image input) | The union of the output stars is the reachable set. A star can split in two at each ReLU neuron whose input range contains 0, so the number of stars can grow fast with the size of the network. |
| A first attempt at a proof, or a network too large for `'exact'` | `Star`, `'approx'` (`ImageStar` for image input) | One star that holds every output. Its bounds come from linear programs. |
| A network with several hidden layers, under `'approx'` | `Star`, `'approx'`, with `ReachConfig(method='approx', bounds_prepass='zonotope')` or `ReachConfig(method='approx', relax_method='area', relax_factor=...)`, or `Zono` | On the deeper network measured below, each of these gives far tighter sets than the default star. |
| Bounds without any linear program | `Zono` or `Box`, `'approx'` | Bounds in closed form. How tight they are depends on the network, as the two measurements below show. |
| A network with convolution or pooling layers | `ImageStar` or `ImageZono` | The image layout that the rules of these layers read. A `Box` has no rule for `Conv2d` or `MaxPool2d`. |
| A Sigmoid or Tanh layer, with `'exact'` everywhere else | `Star`, `'exact'`, with `layer_methods` | See [How to accept an approximation at one layer](accept-an-approximation-at-one-layer.md). |
| A ReLU network, under `'approx'` | `Hexatope` or `Octatope` | The ReLU rule of these types splits every neuron whose input range contains 0, so the number of sets grows as under `'exact'`. Their bounds come from linear programs. They have no rule for LeakyReLU, Sigmoid or Tanh. |

The method `'exact'` runs on a `Star` or an `ImageStar` only. Any other set type refuses it as a whole, with the message `method='exact' has no rules for a Zono; use method='approx'` (with the name of the set type). Under `'approx'`, a layer that has only an exact rule runs that rule, and the record of the run names it.

## What `n2v.check_support` reports

[`n2v.check_support`](#n2v.check_support) tells, without a run, whether every layer of a network has a rule for a set type and a method. The code below asks it for the tiny network of the tutorial (ReLU) and for the same network with Tanh in place of ReLU.

```python
import numpy as np
import torch
import torch.nn as nn

import n2v


def tiny_network(activation):
    """The tiny network of the tutorial, with the given activation layer."""
    model = nn.Sequential(nn.Linear(2, 3), activation, nn.Linear(3, 2))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]))
        model[2].weight.copy_(torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))
        model[0].bias.zero_()
        model[2].bias.zero_()
    return model.eval()


model, tanh_model = tiny_network(nn.ReLU()), tiny_network(nn.Tanh())
set_types = (n2v.Star, n2v.Zono, n2v.Box, n2v.Hexatope, n2v.Octatope)

print("set type  ReLU, exact  ReLU, approx  Tanh, approx")
for set_type in set_types:
    cells = [n2v.check_support(network, method=method, set_type=set_type).supported
             for network, method in ((model, "exact"), (model, "approx"), (tanh_model, "approx"))]
    print(f"{set_type.__name__:9s} {cells[0]!s:12s} {cells[1]!s:13s} {cells[2]!s}")
```

```text
set type  ReLU, exact  ReLU, approx  Tanh, approx
Star      True         True          True
Zono      False        True          True
Box       False        True          True
Hexatope  False        True          False
Octatope  False        True          False
```

The full table of layer types against set types and methods is the [layer support](../../reference/layer-support.md) reference.

## Measured on the tiny network

The six choices that run on the tiny network, on the input box $[-1, 1]^2$:

```python
lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])

choices = [(n2v.Star, "exact"), (n2v.Star, "approx"), (n2v.Zono, "approx"), (n2v.Box, "approx"),
           (n2v.Hexatope, "approx"), (n2v.Octatope, "approx")]
print("set type  method  sets  output 1         output 2")
for set_type, method in choices:
    result = n2v.reach(model, set_type.from_bounds(lb, ub), method)
    low, high = result.bounds()
    print(f"{set_type.__name__:9s} {method:6s} {len(result):5d}  [{low[0]:5.2f}, {high[0]:5.2f}]  "
          f"[{low[1]:5.2f}, {high[1]:5.2f}]")
```

```text
set type  method  sets  output 1         output 2
Star      exact      6  [-1.50,  2.50]  [-1.50,  2.00]
Star      approx     1  [-1.50,  3.00]  [-1.75,  2.50]
Zono      approx     1  [-2.75,  3.75]  [-2.50,  3.00]
Box       approx     1  [-1.50,  3.50]  [-2.00,  3.00]
Hexatope  approx     8  [-1.50,  2.50]  [-1.50,  2.00]
Octatope  approx     8  [-1.50,  2.50]  [-1.50,  2.00]
```

The exact method gives six stars, whose union is the reachable set. Output 1 ranges over $[-1.5, 2.5]$ and output 2 over $[-1.5, 2.0]$. The approximate star is one set and reaches 3.0 for output 1. The zonotope and the box are wider. The hexatope and the octatope split the three neurons into eight pieces and reach the exact bounds on this network.

## Measured on a deeper network

The ranking of the approximate choices is not the same on every network. The network below is ACAS Xu network 1_5 (six hidden layers of 50 ReLU neurons, shipped with the tutorial), on the input box of property 3. The outputs of random inputs give a lower limit, since the reachable set is at least as wide as they spread.

```python
acas = n2v.NeuralNetwork.from_onnx("examples/tutorial/data/acasxu/ACASXU_run2a_1_5_batch_2000.onnx")
region = n2v.Spec.from_vnnlib(n2v.load_vnnlib("examples/tutorial/data/acasxu/prop_3.vnnlib")).regions[0]

rng = np.random.default_rng(0)
x = rng.uniform(region.lb, region.ub, size=(10000, 5)).astype(np.float32)
with torch.no_grad():
    y = acas.model(torch.from_numpy(x).reshape(-1, 1, 1, 5)).reshape(-1, 5).numpy()
print(f"{'outputs of 10000 random inputs':42s} widest output {np.max(y.max(0) - y.min(0)):9.4f}")

runs = [("Star, approx", n2v.Star, n2v.ReachConfig(method="approx")),
        ("Star, approx, bounds_prepass='zonotope'", n2v.Star,
         n2v.ReachConfig(method="approx", bounds_prepass="zonotope")),
        ("Star, approx, relax_method='area'", n2v.Star,
         n2v.ReachConfig(method="approx", relax_method="area", relax_factor=0.1)),
        ("Zono, approx", n2v.Zono, n2v.ReachConfig(method="approx")),
        ("Box, approx", n2v.Box, n2v.ReachConfig(method="approx"))]
for name, set_type, config in runs:
    result = n2v.reach(acas, set_type.from_bounds(region.lb, region.ub), "approx", config=config)
    low, high = result.bounds()
    print(f"{name:42s} widest output {np.max(high - low):9.4f}")
```

```text
outputs of 10000 random inputs             widest output    0.0038
Star, approx                               widest output   21.0782
Star, approx, bounds_prepass='zonotope'    widest output    0.7180
Star, approx, relax_method='area'          widest output    0.0168
Zono, approx                               widest output    1.6053
Box, approx                                widest output  592.3162
```

The approximate rule of ReLU on a star relaxes each neuron whose input range contains 0 by a triangle built on the two ends of that range. By default it takes the ends from the interval estimate of the star, which ignores the constraints that earlier layers added to the star. On this network the sets come out thousands of times wider than the spread of the outputs. Two options of [`n2v.ReachConfig`](#n2v.ReachConfig) give the triangles better ends. `bounds_prepass='zonotope'` runs a zonotope reach before the star reach, and the ends of each triangle are those of the interval estimate cut down to the bounds of that ReLU input in the zonotope reach. `relax_method='area'` with `relax_factor=0.1` solves linear programs for the ends of 90 percent of these neurons, those with the largest triangles, and keeps the interval estimate for the other 10 percent. A plain zonotope reach is also tighter here than the default star.

The ReLU rule of the hexatope and the octatope splits neurons on this network as the exact method does (the two set types share the rule). In one run with a hexatope, the first two ReLU layers turned one set into 24 and then into 113 sets. The code above leaves these two set types out for that reason.

## Where to go next

- What each set type is: [Set representations](../../overview/set-representations.md). What the two methods do at a ReLU: [Reachability, layer by layer](../../overview/reachability.md).
- Every field of `ReachConfig`: [Settings](../../reference/settings.md).
- Check your own network: [How to check support before a run](check-support-before-a-run.md).
- The tutorial compares the two methods in [Step 3](../../getting-started/tutorial/step-3-exact-and-approximate.md).
