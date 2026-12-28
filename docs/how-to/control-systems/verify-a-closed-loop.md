# How to verify a closed loop

This guide proves that a network keeps a system out of an unsafe set for a number of control steps. The system is an [`n2v.nncs.NNCS`](#n2v.nncs.NNCS), a [plant](../../reference/glossary.md#plant) and a network in a loop.

## Verify a system

The plant is a cart on a line. Its state is the position and the speed, and the control is the acceleration. The network was chosen by hand and pushes the cart towards 0. The cart starts between 0.9 and 1.0, and a position of 1.1 or more is unsafe.

```python
import torch
import torch.nn as nn

import n2v

# u = -x - 2 v, limited to [-1, 1]
controller = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
with torch.no_grad():
    controller[0].weight.copy_(torch.tensor([[-1.0, -2.0], [-1.0, -2.0]]))
    controller[0].bias.copy_(torch.tensor([1.0, -1.0]))
    controller[2].weight.copy_(torch.tensor([[1.0, -1.0]]))
    controller[2].bias.fill_(-1.0)
controller.eval()

# position' = speed, speed' = u, and a new control every 0.1 s
plant = n2v.nncs.LinearODE(A=[[0, 1], [0, 0]], B=[[0], [1]], control_period=0.1)
system = n2v.nncs.NNCS(controller, plant)

initial = n2v.Box([0.9, -0.1], [1.0, 0.1])
unsafe = n2v.HalfSpace([[-1, 0]], [-1.1])           # position >= 1.1
result = system.verify(initial, unsafe, steps=30)
print(result)
```

```text
UNSAT: no reachable state of 30 steps is unsafe (0.86 s)
```

`verify` first simulates 100 trajectories to find an unsafe one. Then it computes the reachable sets step by step and separates them from the unsafe set.

| Verdict | Meaning |
|---|---|
| `UNSAT` | No trajectory enters the unsafe set within the steps. For a plant in continuous time this includes the times between the samples. |
| `SAT` | A simulated trajectory is unsafe. It is in `result.counterexample`, and `result.time` is the time at which it is unsafe. |
| `UNKNOWN` | Neither was shown. `result.time` is the first time at which the sets could not be separated from the unsafe set. |

With `unsafe = n2v.HalfSpace([[-1, 0]], [-1.004])` the same call finds a counterexample. The cart passes 1.004 for a moment between the samples at time 0 and 0.1:

```text
SAT: a simulated trajectory is unsafe at time 0.06 (0.08 s)
```

## Look at the sets

[`reach`](#n2v.nncs.NNCS.reach) returns the sets without a property, and `bounds` reads them. A matrix `W` gives the bounds of `W x`, which are tighter than what the bounds of the single states give.

```python
reach = system.reach(initial, steps=30)
print(reach)
lb, ub = reach.bounds()                             # one row per sample time
print(f"at time {reach.times[-1]:g}: {lb[-1].round(3)} to {ub[-1].round(3)}")
lb, ub = reach.bounds([[1, 1]])                     # position + speed
print(f"position + speed: {lb[-1].round(3)} to {ub[-1].round(3)}")
```

```text
NNCSReachResult(30 steps, at most 1 star per step, method='approx', exact=False, seconds=0.36)
at time 3: [ 0.157 -0.153] to [ 0.205 -0.119]
position + speed: [0.038] to [0.052]
```

`reach.states[k]` holds the stars at sample `k`. `reach.segment_bounds()` gives the bounds between the samples, for a plot or a table over time. [`simulate`](#n2v.nncs.NNCS.simulate) runs one initial state or a batch of them.

## Choose the plant

| Plant | Give it | The property is checked |
|---|---|---|
| [`LinearODE`](#n2v.nncs.LinearODE) | $x' = Ax + Bu + c$, and the control period | at every time |
| [`DLinearODE`](#n2v.nncs.DLinearODE) | $x_{k+1} = Ax_k + Bu_k + c$ | at the samples |
| [`NonlinearODE`](#n2v.nncs.NonlinearODE) | $x' = f(x, u)$ as a Python function, and the control period | at every time |
| [`DNonlinearODE`](#n2v.nncs.DNonlinearODE) | $x_{k+1} = f(x_k, u_k)$ as a Python function | at the samples |

The guide [How to verify a nonlinear plant](verify-a-nonlinear-plant.md) covers the last two. All four take an output matrix `C` for a controller that sees $y = Cx$ and not the state. The control is held between two samples.

## Match the input of the network

The input of the network is one vector. It holds the reference first, then the output of the plant.

- **A reference.** Pass `reference=[30.0, 1.4]` to `verify`, `reach` or `simulate`. Pass a set, such as an `n2v.Box`, when the reference is only known to lie in it. It may then change at every step.
- **Older outputs.** `NNCS(controller, plant, delays=(0, 1))` gives the network $y_k$ and then $y_{k-1}$. An output from before the start is 0.
- **Another order or a scaling.** Wrap the network in a module that rearranges or scales the vector first, for example with an `nn.Linear` in front.

The controller is a torch module, an [`n2v.NeuralNetwork`](#n2v.NeuralNetwork) or the path of an ONNX file.

## Coming from NNV

| NNV | n2v |
|---|---|
| `LinearODE(A, B, C, D, controlPeriod, numReachSteps)` | `LinearODE(A, B, C=C, control_period=..., substeps=...)` |
| `DLinearODE(A, B, C, D, Ts)` | `DLinearODE(A, B, C=C)` |
| `NonLinearODE(dim, nI, @dynamics, reachTimeStep, controlPeriod, C)` | `NonlinearODE(dynamics, dim, nI, C, control_period=..., substeps=...)` |
| `DNonLinearODE(dim, nI, @dynamics, Ts, C)` | `DNonlinearODE(dynamics, dim, nI, C)` |
| `LinearNNCS`, `DLinearNNCS`, `NNCS`, `DNonlinearNNCS` | `NNCS` for every plant |
| `feedbackMap = [0; 1]` | `delays=(0, 1)` |
| `reachPRM.init_set`, `.ref_input`, `.numSteps`, `.reachMethod` | the arguments of `reach` |
| `verify(reachPRM, unsafeRegion)` | `verify(initial, unsafe, steps)` |
| the control of the first step is 0 | the network gives the control of the first step too |

`D` has no counterpart, because the loops of NNV do not use it. A constant term that NNV needs an extra state for goes into `c`. NNV hands nonlinear plants to the toolbox CORA, and n2v has its own method for them. Hybrid plants are not supported yet.

## See also

- [Control systems](../../overview/control-systems.md) explains the method and what each verdict rests on.
- [examples/control/cruise_control.py](https://github.com/sammsaski/n2v/blob/main/examples/control/cruise_control.py) verifies an adaptive cruise control with an ONNX controller and draws the sets.
- [How to verify a nonlinear plant](verify-a-nonlinear-plant.md)
- [How to handle a long run](handle-a-long-run.md)
