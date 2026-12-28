# How to verify a nonlinear plant

Most plants are not linear: a pendulum has a sine in its dynamics, and the drag of a car grows with the square of its speed. For such a plant you write the dynamics as a Python function. The rest of [How to verify a closed loop](verify-a-closed-loop.md) stays as it is.

## Write the dynamics

The plant is a pendulum that stands on its foot, with a torque there. The state is the angle $x_1$ and the angular speed $x_2$, and $x_2' = 2 \sin x_1 + 8u$. The network was chosen by hand and pushes the pendulum upright.

```python
import numpy as np
import torch
import torch.nn as nn

import n2v

# u = -x / 2 - v / 4, limited to [-1, 1]
controller = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
with torch.no_grad():
    controller[0].weight.copy_(torch.tensor([[-0.5, -0.25], [-0.5, -0.25]]))
    controller[0].bias.copy_(torch.tensor([1.0, -1.0]))
    controller[2].weight.copy_(torch.tensor([[1.0, -1.0]]))
    controller[2].bias.fill_(-1.0)
controller.eval()


def pendulum(x, u):
    return [x[1], 2 * np.sin(x[0]) + 8 * u[0]]


plant = n2v.nncs.NonlinearODE(pendulum, num_states=2, num_inputs=1, control_period=0.05)
system = n2v.nncs.NNCS(controller, plant)

initial = n2v.Box([0.4, -0.1], [0.5, 0.1])
unsafe = n2v.HalfSpace([[-1, 0]], [-0.55])          # angle >= 0.55
print(system.verify(initial, unsafe, steps=40))
```

```text
UNSAT: no reachable state of 40 steps is unsafe (7.31 s)
```

The proof covers two seconds, at every time and not only at the samples. For a plant in discrete time use [`n2v.nncs.DNonlinearODE`](#n2v.nncs.DNonlinearODE), whose function returns the next state.

## What the function may do

`x` and `u` are vectors with one entry per state and per control. The function returns one entry per state.

| Works | Does not work |
|---|---|
| `+`, `-`, `*`, `/`, `A @ x` with a numpy matrix | `abs`, `np.maximum`, `if x[0] > 0` |
| a power with an integer exponent, such as `x[0] ** 3` | `x[0] ** 0.5` (use `np.sqrt`), `x[0] ** x[1]` |
| `np.sin`, `np.cos`, `np.tan`, `np.exp`, `np.log`, `np.sqrt`, `np.tanh`, `np.arctan`, `np.square` | the functions of `math`, such as `math.sin` |

n2v calls the function with ranges in place of numbers, which is why a comparison has no answer. An operation without a rule raises a `TypeError` when you build the plant. Constants of the plant can come from outside the function.

## When the answer is UNKNOWN

- **"The states of one step were not enclosed by a bounded set."** The sets grew until no bound was found. Raise `substeps`, or cut the initial set into smaller boxes and verify each. If a trajectory of the plant really escapes to infinity, neither helps.
- **The sets touch the unsafe set.** Each step replaces the dynamics by a linear function and adds what that leaves out. The error grows with the square of the size of the set, so smaller initial boxes help most.
- **A long run is slow.** Each step adds one variable per state, and the network adds its own. See [How to handle a long run](handle-a-long-run.md).

`substeps` is the number of linearizations per control period. The time grows in proportion. On the third Sherlock system of [the benchmark](https://github.com/sammsaski/n2v/blob/main/benchmarks/nncs/run_nonlinear.py), 5 substeps give a final width of 0.40 in the second state, 10 give 0.25, and 20 give 0.21.

## See also

- [Control systems](../../overview/control-systems.md) explains the method.
- [examples/control/pendulum.py](https://github.com/sammsaski/n2v/blob/main/examples/control/pendulum.py) verifies a pendulum with a trained ONNX controller and draws the sets.
