# How to verify a neural barrier function

A control barrier function (CBF) proves that a controlled system stays in a safe set. When the function is a neural network, training only suggests that its conditions hold. [`n2v.cbf.verify_cbf`](#n2v.cbf.verify_cbf) proves or refutes them over a whole region. The barrier can be a network with ReLU, smooth or KAN layers.

## Quick start

The system is an inverted pendulum with a torque limit. It is written in plain NumPy, as x' = f(x) + g(x) u on a box:

```python
import numpy as np
import torch
import torch.nn as nn
from n2v import Box
from n2v.cbf import ControlAffineSystem, verify_cbf

pendulum = ControlAffineSystem(
    f=lambda x: [x[1], 9.8 * np.sin(x[0])],
    g=lambda x: [[0.0], [1.0]],
    lb=[-0.8, -0.8], ub=[0.8, 0.8],
    u_lb=[-14.0], u_ub=[14.0])
```

The barrier `h` is any network with one output. This one is fitted to 1 - x'Px, which is positive on an ellipse around the upright position. The controller is a linear feedback:

```python
torch.manual_seed(0)
P = torch.tensor([[115.0, 31.7], [31.7, 11.2]], dtype=torch.float64)
h = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1)).double()
optimizer = torch.optim.Adam(h.parameters(), lr=1e-2)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 1500)
for _ in range(1500):
    x = 1.6 * torch.rand(512, 2, dtype=torch.float64) - 0.8
    target = 1 - ((x @ P) * x).sum(1)
    weight = 1 / (1 + target.clamp(max=0) ** 2)     # far outside only the sign matters
    loss = (weight * (h(x)[:, 0] - target) ** 2).mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()

policy = nn.Linear(2, 1, bias=False).double()
policy.weight.data = torch.tensor([[-20.0, -7.0]], dtype=torch.float64)
```

Fitting proves nothing. The verifier does:

```python
result = verify_cbf(h, pendulum,
                    initial=Box([-0.05, -0.05], [0.05, 0.05]),
                    unsafe=[Box([0.7, -0.8], [0.8, 0.8]),
                            Box([-0.8, -0.8], [-0.7, 0.8])],
                    controller=policy)                 # optional
print(result.verdict)
print(list(result.conditions))
```

```text
VERIFIED
['initial', 'unsafe', 'derivative', 'containment', 'input']
```

`print(result.summary())` lists the verdict, the number of boxes and the time of each condition.

A `FALSIFIED` condition comes with `result.conditions[name].counterexample`, a state that violates it when evaluated in ordinary floating point.

## What is checked

The safe set is `{x : h(x) >= 0}`.

| Condition | Meaning | Checked when |
|---|---|---|
| `initial` | `h >= 0` on the initial set | `initial` is given |
| `unsafe` | `h < 0` on the unsafe set | `unsafe` is given |
| `derivative` | `dh/dt + alpha(h) >= 0` on the safe set and a thin band around it | always |
| `containment` | `h < 0` on the faces of the domain | always |
| `input` | the controller respects `u_lb`, `u_ub` on the safe set | both are given |

`containment` is easy to forget. Without it, a trajectory could leave the region in which the other conditions were checked while `h` is still positive. Use `conditions=[...]` to check a subset; the overall verdict covers only those.

## Common variations

- **Controller in the loop, or best input.** With `controller=` (a network or a NumPy function) the closed loop is verified. Without it, the derivative condition asks whether *some* admissible input works at every state.
- **Barrier certificates.** `alpha=None` requires `dh/dt >= 0` near `{h = 0}` only.
- **Other sign convention.** `safe_when='nonpositive'` for barriers that are negative on the safe set.
- **Class-K functions.** `alpha=2.0`, or a function such as `lambda h: h ** 3`. A function that is positive at 0 is refused, because the barrier could then decrease at the edge of the safe set.
- **Autonomous systems.** Leave out `g`.
- **Regions.** A `Box`, a `HalfSpace`, a function `r` with `r(x) <= 0` inside, or a list of these (their union). A region outside the domain is refused, because checking it would prove nothing.

## Writing the dynamics

`f` and `g` are evaluated on numbers and on sets of states, through interval arithmetic. Use arithmetic, integer powers, `A @ x`, `np.sin`, `cos`, `tan`, `exp`, `log`, `sqrt`, `tanh`, `abs`, `minimum`, `maximum` and `clip`, and return a list or `np.stack([...])`. Unsupported functions and data-dependent branches raise an error instead of giving a wrong bound. Prefer `x[0] ** 2` to `x[0] * x[0]`: it gives tighter intervals.

States come in batches: the first axis is the state and the second one the batch. Reduce over the coordinates with `np.sum(..., axis=0)`, and return `g` as rows, as in `[[0.0], [1.0]]` for a single input. Functions that mix the states of a batch are rejected.

Barriers and controllers can use `Linear`, `ReLU`, `LeakyReLU`, `Tanh`, `Sigmoid`, `SiLU`, `Softplus` and `KANLinear` layers in an `nn.Sequential`. `Softplus` needs its default `beta` and `threshold`.

## Choosing the bounds

The default, `bounds='crown'`, bounds each condition as a whole by a linear function of the state. `bounds='interval'` bounds the gradient and the dynamics separately. It is cheaper per box but needs more boxes. Both are sound and give the same answers when they finish. With two or three states either takes about a second. For a plant with four states and a controller in the loop, only the linear bounds finished within two minutes.

`slope_steps=10` also optimises the linear bounds by gradient ascent, on the boxes that are still open. This saves boxes but costs time per box. On the plants in `examples/NeuralCBF` it did not pay off, so it is off by default.

## When the answer is UNKNOWN

The search splits the domain, so its cost grows quickly with the number of states. `reason` says what stopped it:

- *timeout* or *budget exhausted*: raise `timeout_s` or `max_boxes`, or shrink the domain.
- *undecided at working precision*: the condition holds, or fails, with almost no slack. Train with a margin.

## Limits of the guarantee

- For barriers with kinks (ReLU, order-1 KANs) the derivative condition covers every limit of nearby gradients. Without a controller, one input must work for all of them. If the two sides of a kink need different inputs, the answer is UNKNOWN.
- Without a controller, whether the inputs can be combined into a Lipschitz feedback law is a separate question.
- Bounds are padded for floating-point rounding, but directed rounding is not used.

## Examples and benchmark

```bash
python examples/NeuralCBF/verify_cbf.py       # KAN and tanh barriers, pendulum
python examples/NeuralCBF/benchmark_cbf.py    # 3 plants x 5 architectures
python examples/NeuralCBF/benchmark_cbf.py --systems double-pendulum \
    --barriers tanh --bounds crown interval   # four states, compare the bounds
```

## See also

- [Neural barrier functions](../../overview/neural-barrier-functions.md) gives the argument behind the conditions and the bounds.
- [How to verify a Kolmogorov-Arnold network](verify-a-kan.md) covers KANs as classifiers and controllers.
