# How to verify a Kolmogorov-Arnold network

A Kolmogorov-Arnold network (KAN) has a learned univariate spline on every edge and a plain sum at every node. `n2v.reach`, `n2v.verify` and `n2v.check_support` take a KAN like every other network. For hard questions, [`n2v.nn.verify_kan`](#n2v.nn.verify_kan) adds bound propagation with branch and bound, and an exact MILP.

## Verify a KAN like any other network

```python
import numpy as np
import torch

import n2v
from n2v.nn import KAN, verify_kan

torch.manual_seed(0)
net = KAN([2, 5, 1], grid_size=5, spline_order=3)       # train it, or load one

lb, ub = np.array([-0.1, -0.1]), np.array([0.1, 0.1])
unsafe = n2v.HalfSpace(np.array([[1.0]]), np.array([-1.0]))   # the output is -1 or less
print(n2v.check_support(net))
print(n2v.verify(net, n2v.Spec.from_box(lb, ub, unsafe)))
```

```text
every layer has a rule
  KANLinear_1  approx  kan_star_approx
  KANLinear_2  approx  kan_star_approx
UNSAT: approx: every region proved (1) (1.20 s)
  falsify  UNKNOWN         1.17 s  no counterexample in 1 of 1 regions
  split    unsupported     0.00 s  'split' does not take this network: the module KANLinear
  backward unsupported     0.01 s  ImplicitStar reachability not implemented for layer type: KANLinear
  approx   UNSAT           0.04 s  every region proved (1)
```

The default stages `'split'` and `'backward'` have no rule for a KAN layer, so they are skipped, and the approximate method proves the specification. The unsafe region is written as for every network, see [How to write a specification](../networks-and-specifications/write-a-specification.md).

## Use the methods made for KANs

`n2v.verify` uses star sets. `verify_kan` takes the same box and unsafe region, and adds methods that split the input where it helps:

```python
result = verify_kan(net, lb, ub, unsafe)
print(result.verdict, result.method, round(result.margin, 3))
```

```text
VERIFIED crown 0.928
```

`verdict` is `'VERIFIED'`, `'FALSIFIED'` with a `counterexample` that has been run through the network, or `'UNKNOWN'`. `margin` is a certified distance to the unsafe region.

## Get a KAN into n2v

| Source | How |
|---|---|
| New model | `n2v.nn.KAN(widths, grid_size, spline_order, use_base, grid_range)`; a normal trainable `nn.Sequential` |
| efficient-kan | `n2v.utils.convert_kan(model)` |
| pykan | `n2v.utils.convert_kan(model)`; masks, scales and node offsets are folded in |
| Benchmark `.npz` | `n2v.utils.load_kan(path)`, `n2v.utils.save_kan(net, path)` |
| MATLAB (NNV) | the same with a `.mat` path; NNV reads it with `load_KAN_from_mat` |

`convert_kan` refuses what it cannot represent exactly, such as pykan's symbolic edges and multiplication nodes, instead of dropping it. `KANLinear` layers mix freely with other layers:

```python
model = torch.nn.Sequential(torch.nn.Linear(4, 2), *KAN([2, 5, 3]), torch.nn.ReLU(), torch.nn.Linear(3, 1))
print(n2v.NeuralNetwork(model))
```

```text
NeuralNetwork: 5 layers, weights float32
  ref          layer      reads
  Linear_1     Linear     input
  KANLinear_2  KANLinear  Linear_1
  KANLinear_3  KANLinear  KANLinear_2
  ReLU_4       ReLU       KANLinear_3
  Linear_5     Linear     ReLU_4
```

:::{note}
A spline is identically zero outside its extended grid, and only the base branch is left there. n2v models that exactly, so inputs or activations that leave the grid are handled soundly.
:::

## Choose a method

An edge is `w * silu(x) + spline(x)`. With `spline_order=1` and `use_base=False` the network is piecewise affine and can be verified **exactly**. Otherwise every method is sound but incomplete in finite time.

| `method` | Order 1, no base | Other KANs | Use it for |
|---|---|---|---|
| `'auto'` | CROWN, then MILP | CROWN, then `beta-crown` | the default |
| `'ibp'`, `'crown'`, `'alpha-crown'` | sound | sound | many queries, small boxes; each is tighter and slower than the one before |
| `'beta-crown'` | sound, refines until the timeout | sound, refines until the timeout | hard queries |
| `'star-approx'` | sound | sound | a reachable set, not only a verdict |
| `'star-split'` | sound | sound | tighter sets, few inputs |
| `'star-exact'` | **exact** | not available | the exact reachable set |
| `'milp'` | **exact** | not available | the exact margin, or a smaller proved one if the time runs out |

`verify_kan` accepts `KANLinear` and `nn.Linear` layers. For networks with other layers, use `n2v.verify`.

## Compute reachable sets

```python
x = n2v.Star.from_bounds([-0.5, -0.5], [0.5, 0.5])
one = n2v.reach(net, x, "approx")
split = n2v.reach(net, x, "approx", config=n2v.ReachConfig(method="approx", kan_split=True))
for name, stars in [("one star", one), ("split at the knots", split)]:
    bounds = [s.bounds() for s in stars]
    print(name, len(stars), "%.3f" % min(low.min() for low, _ in bounds), "%.3f" % max(high.max() for _, high in bounds))
```

```text
one star 1 -0.217 0.011
split at the knots 35 -0.205 -0.020
```

`Zono` and `Box` inputs work as well. Three options of [`n2v.ReachConfig`](#n2v.ReachConfig) control the star method:

- `kan_split=True` cuts the star at the knots of the splines before the edges are relaxed. This gives more stars and a tighter union.
- `kan_max_stars` is the largest number of stars that a layer makes of one star. The exact method stops with an error when it is not enough. With `kan_split` the rest is relaxed without cuts, which stays sound.
- `kan_tighten` also bounds each relaxed edge by its own range, at the price of one variable per edge. By default this depends on the size of the layer.

`method='exact'` needs splines of order 1 without a base branch. n2v refuses it for every other KAN layer, as it does for a Sigmoid layer, because the image is not a union of stars. In a network that mixes such a layer with ReLU layers, `ReachConfig(method='exact', layer_methods={'KANLinear': 'approx'})` relaxes the KAN layer and keeps the rest exact.

The number of stars depends on a layer's **input** width and grid, not on its output width: all edges that leave an input have their knots at the same places and are split together.

## Run the example and the benchmark

```bash
python examples/KAN/verify_kan.py       # the calls on this page, on a trained KAN
python examples/KAN/benchmark_kan.py    # all methods against reference verdicts
```

## See also

- [Kolmogorov-Arnold networks](../../overview/kolmogorov-arnold-networks.md) explains how the bounds are certified.
- [How to verify a neural barrier function](verify-a-neural-barrier-function.md) covers KANs as barrier functions.
- [Layer support](../../reference/layer-support.md) lists the rules of the KAN layers on each set type.
