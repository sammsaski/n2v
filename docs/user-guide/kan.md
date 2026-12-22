# Kolmogorov-Arnold Networks

A Kolmogorov-Arnold network (KAN) has a learned univariate spline on every edge
and a plain sum at every node. n2v verifies KANs with the same sets, `reach()`
call and specifications as any other network, and adds bound-propagation and
MILP methods behind one function, `verify_kan`.

## Quick start

```python
import numpy as np
from n2v import HalfSpace
from n2v.nn import KAN, verify_kan

net = KAN([2, 5, 1], grid_size=5, spline_order=3)       # train it, or load one
unsafe = HalfSpace(np.array([[1.0]]), np.array([[-1.0]]))   # y <= -1

r = verify_kan(net, lb=[-0.1, -0.1], ub=[0.1, 0.1], spec=unsafe)
print(r.verdict, r.margin, r.counterexample)
```

`verdict` is `'VERIFIED'`, `'FALSIFIED'` (with a counterexample that has been run
through the network) or `'UNKNOWN'`. `margin` is a certified distance to the
unsafe set. Specifications describe the **unsafe** outputs, as everywhere in
n2v: a `HalfSpace` is a conjunction of its rows, a list of them a union, and
properties loaded with `load_vnnlib` work too.

## Getting a KAN into n2v

| Source | How |
|---|---|
| New model | `n2v.nn.KAN(widths, grid_size, spline_order, use_base, grid_range)`; a normal trainable `nn.Sequential` |
| efficient-kan | `n2v.utils.convert_kan(model)` |
| pykan | `n2v.utils.convert_kan(model)`; masks, scales and node offsets are folded in |
| Benchmark `.npz` | `n2v.utils.load_kan(path)`, `n2v.utils.save_kan(net, path)` |
| MATLAB (NNV) | the same with a `.mat` path; NNV reads it with `load_KAN_from_mat` |

`convert_kan` refuses what it cannot represent exactly, such as pykan's symbolic
edges and multiplication nodes, instead of dropping it. `KANLinear` layers mix
freely with other layers:

```python
model = nn.Sequential(nn.Linear(4, 2), *KAN([2, 5, 3]), nn.ReLU(), nn.Linear(3, 1))
```

:::{note}
A spline is identically zero outside its extended grid, and only the base branch
is left there. n2v models that exactly, so inputs or activations that leave the
grid are handled soundly.
:::

## Choosing a method

An edge is `w * silu(x) + spline(x)`. With `spline_order=1` and `use_base=False`
the network is piecewise affine and can be verified **exactly**. Otherwise every
method is sound but incomplete in finite time.

| `method` | Order 1, no base | Other KANs | Use it for |
|---|---|---|---|
| `'auto'` | CROWN, then MILP | CROWN, then `beta-crown` | the default |
| `'ibp'`, `'crown'`, `'alpha-crown'` | sound | sound | many queries, small boxes; each is tighter and slower than the one before |
| `'beta-crown'` | sound, refines until the timeout | sound, refines until the timeout | hard queries |
| `'star-approx'` | sound | sound | a reachable set, not only a verdict |
| `'star-split'` | sound | sound | tighter sets, few inputs |
| `'star-exact'` | **exact** | not available | the exact reachable set |
| `'milp'` | **exact** | not available | the exact margin |

`verify_kan` accepts `KANLinear` and `nn.Linear` layers. For mixed networks, use
`NeuralNetwork.reach`.

## Reachable sets

```python
from n2v import NeuralNetwork, Star

x = Star.from_bounds([-0.1, -0.1], [0.1, 0.1])
stars = NeuralNetwork(net).reach(x, method="approx")                   # one star
stars = NeuralNetwork(net).reach(x, method="approx", kan_split=True)   # split at knots
```

`Zono` and `Box` inputs work as well. Three options control the star method:

- `kan_split`: split every input of a KAN layer at the spline knots before
  relaxing. On by default for `method='exact'`.
- `kan_max_stars`: the most stars one input star may become per layer. On a
  piecewise-affine KAN, `method='exact'` raises an error if that is not enough;
  the other modes relax what is left and stay sound.
- `kan_tighten`: bound each relaxed edge by its own range, at the price of one
  variable per edge. By default this depends on the layer's size.

`method='exact'` on a KAN that is not piecewise affine warns, and then splits and
relaxes, because no exact star image exists.

The number of stars depends on a layer's **input** width and grid, not on its
output width: all edges that leave an input have their knots at the same places
and are split together.

## Examples and benchmark

```bash
python examples/KAN/verify_kan.py       # the calls on this page, on a trained KAN
python examples/KAN/benchmark_kan.py    # all methods against reference verdicts
```

See {doc}`/theory/kan-verification` for how the bounds are certified, and
{doc}`neural-cbf` for KANs as barrier functions.
