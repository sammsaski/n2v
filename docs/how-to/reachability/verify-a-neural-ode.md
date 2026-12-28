# How to verify a network with a neural ODE

A neural ODE is a layer whose output is the end of a differential equation. The input $x$ is the state at time 0, a small network $f$ gives the speed, $x'(t) = f(x(t))$, and the output is the state at the time $T$. In n2v it is the layer [`n2v.nn.NeuralODE`](#n2v.nn.NeuralODE), which stands in a network like any other.

## Build the layer

```python
import torch
import torch.nn as nn

import n2v
from n2v.nn import NeuralODE

torch.manual_seed(0)
dynamics = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
net = nn.Sequential(nn.Linear(3, 2), NeuralODE(dynamics, time=1.0), nn.ReLU(), nn.Linear(2, 2)).eval()

box = n2v.Box([0.1, 0.2, 0.3], [0.2, 0.3, 0.4])
print(n2v.check_support(net))
print(n2v.reach(net, box.to_star(), "approx")[0].bounds())
```

`n2v.reach`, `n2v.verify` and `n2v.falsify` then work as for every network. The layer can be trained, because its forward has a gradient.

| Dynamics | Rule on a star or zonotope | How to speed up or tighten |
|---|---|---|
| `Linear` layers only | exact | |
| `Linear`, `Tanh` and `Sigmoid` layers | approximate | `substeps` |
| any other layer, such as `ReLU` | refused, since the method needs smooth dynamics | |
| a module with a `forward` of its own or a forward hook | refused, since the rules read the layers only | |

The layer takes a vector. In a convolutional network, put an `nn.Flatten` in front of it.

If you trained the network with another library, such as torchdiffeq, put the trained dynamics into a `NeuralODE` with the same time. The sets hold the exact solution of the equation. A network that is run with a coarse solver, such as ten Euler steps, computes something else, and the sets do not speak about it.

## Look inside the layer

A reach through the layer gives the states at its end. [`n2v.nncs.reach_flow`](#n2v.nncs.reach_flow) gives them at every time from 0 to $T$, for a property of the whole trajectory:

```python
tube = n2v.nncs.reach_flow(net[1], n2v.Box([0.1, 0.2], [0.2, 0.3]))
times, lb, ub = tube.segment_bounds()
print(times.shape, lb.min(axis=0), ub.max(axis=0))
```

`lb[i]` and `ub[i]` bound the states from `times[i][0]` to `times[i][1]`, at every time in between.

## When the bounds are loose

- **Raise `substeps`.** The dynamics are replaced by a linear function once per substep. More substeps give tighter sets, and the time grows in proportion. In [examples/neural_ode/classifier.py](https://github.com/sammsaski/n2v/blob/main/examples/neural_ode/classifier.py), 20 substeps prove 3 of the 20 test points, 50 prove 19 and 100 prove all.
- **Cut the input region.** The error grows with the square of the size of the set.
- **Expect more from few states.** The error of each part enters every state. In [the benchmark](https://github.com/sammsaski/n2v/blob/main/benchmarks/neural_ode/run.py) the sets are close for 2 states and wide for 40.

## When the search for a counterexample is slow

The search runs the network hundreds of times, and each run solves the equation. Try the proof first with `methods=("approx", "falsify")`.

## When the training is slow

Pass a larger `tolerance` to the layer, such as `1e-6`, and set it back before you verify, here with `net[1].tolerance = 1e-8`. The sets hold the exact solution, and the output of a coarser solve can lie outside them, so n2v refuses the sets of nonlinear dynamics with a `tolerance` above the default `1e-8`.

## Coming from NNV

| NNV | n2v |
|---|---|
| `ODEblockLayer(LinearODE(...), tfinal, ...)` | `NeuralODE(nn.Linear(n, n), time=tfinal)`, or several `Linear` layers |
| `ODEblockLayer(NonLinearODE(...), tfinal, ...)` | `NeuralODE(dynamics, time=tfinal, substeps=...)` |
| `time_series = true` | `n2v.nncs.reach_flow(block, input_set)` |

Dynamics that depend on the time $t$ or on an input that is not a state are not supported in the layer. A network as the plant of a control loop goes into a [`NonlinearODE`](#n2v.nncs.NonlinearODE), written with its matrices: `lambda x, u: W2 @ np.tanh(W1 @ np.concatenate([x, u]) + b1) + b2`.

## See also

- [Reachability, layer by layer](../../overview/reachability.md) explains the rules.
- [Control systems](../../overview/control-systems.md) explains the method for nonlinear dynamics.
