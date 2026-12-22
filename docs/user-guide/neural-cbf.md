# Neural Control Barrier Functions

A control barrier function (CBF) proves that a controlled system stays in a safe
set. When the function is a neural network, training only suggests that its
conditions hold. `n2v.cbf.verify_cbf` proves or refutes them over a whole region,
for MLP and KAN barriers alike.

## Quick start

```python
import numpy as np
from n2v import Box
from n2v.cbf import ControlAffineSystem, verify_cbf

# x' = f(x) + g(x) u on a box, written in plain NumPy
pendulum = ControlAffineSystem(
    f=lambda x: [x[1], 9.8 * np.sin(x[0])],
    g=lambda x: [[0.0], [1.0]],
    lb=[-0.8, -0.8], ub=[0.8, 0.8],
    u_lb=[-14.0], u_ub=[14.0])

result = verify_cbf(h, pendulum,                       # h: a scalar network
                    initial=Box([-0.05, -0.05], [0.05, 0.05]),
                    unsafe=[Box([0.7, -0.8], [0.8, 0.8]),
                            Box([-0.8, -0.8], [-0.7, 0.8])],
                    controller=policy)                 # optional
print(result.summary())
```

```text
CBF verification: VERIFIED
  initial      VERIFIED          1 boxes    0.01 s
  unsafe       VERIFIED          2 boxes    0.01 s
  derivative   VERIFIED        307 boxes    0.10 s
  containment  VERIFIED         32 boxes    0.05 s
  input        VERIFIED         19 boxes    0.01 s
```

A `FALSIFIED` condition comes with `result.conditions[name].counterexample`, a
state that violates it when evaluated in ordinary floating point.

## What is checked

The safe set is `{x : h(x) >= 0}`.

| Condition | Meaning | Checked when |
|---|---|---|
| `initial` | `h >= 0` on the initial set | `initial` is given |
| `unsafe` | `h < 0` on the unsafe set | `unsafe` is given |
| `derivative` | `dh/dt + alpha(h) >= 0` on the safe set and a thin band around it | always |
| `containment` | `h < 0` on the faces of the domain | always |
| `input` | the controller respects `u_lb`, `u_ub` on the safe set | both are given |

`containment` is easy to forget. Without it, a trajectory could leave the region
in which the other conditions were checked while `h` is still positive. Use
`conditions=[...]` to check a subset; the overall verdict covers only those.

## Common variations

- **Controller in the loop, or best input.** With `controller=` (a network or a
  NumPy function) the closed loop is verified. Without it, the derivative
  condition asks whether *some* admissible input works at every state.
- **Barrier certificates.** `alpha=None` requires `dh/dt >= 0` near `{h = 0}` only.
- **Other sign convention.** `safe_when='nonpositive'` for barriers that are
  negative on the safe set.
- **Class-K functions.** `alpha=2.0`, or a function such as `lambda h: h ** 3`.
- **Autonomous systems.** Leave out `g`.
- **Regions.** A `Box`, a `HalfSpace`, a function `r` with `r(x) <= 0` inside, or a
  list of these (their union).

## Writing the dynamics

`f` and `g` are evaluated on numbers and on sets of states, through interval
arithmetic. Use arithmetic, integer powers, `A @ x`, `np.sin`, `cos`, `tan`,
`exp`, `log`, `sqrt`, `tanh`, `abs`, `minimum`, `maximum` and `clip`, and return a
list or `np.stack([...])`. Unsupported functions and data-dependent branches
raise an error instead of giving a wrong bound. Prefer `x[0] ** 2` to
`x[0] * x[0]`: it gives tighter intervals.

States come in batches: the first axis is the state and the second one the batch.
Reduce over the coordinates with `np.sum(..., axis=0)`, and return `g` as rows, as in
`[[0.0], [1.0]]` for a single input. Functions that mix the states of a batch are
rejected.

Barriers and controllers can use `Linear`, `ReLU`, `LeakyReLU`, `Tanh`, `Sigmoid`,
`SiLU`, `Softplus` and `KANLinear` layers in an `nn.Sequential`.

## Choosing the bounds

The default, `bounds='crown'`, bounds each condition as a whole by a linear function
of the state. `bounds='interval'` bounds the gradient and the dynamics separately. It
is cheaper per box but needs more boxes. Both are sound and give the same answers when
they finish. With two or three states either takes about a second. For a
plant with four states and a controller in the loop, only the linear bounds finished
within two minutes.

`slope_steps=10` also optimises the linear bounds by gradient ascent, on the boxes
that are still open. This saves boxes but costs time per box. On the plants in
`examples/NeuralCBF` it did not pay off, so it is off by default.

## When the answer is UNKNOWN

The search splits the domain, so its cost grows quickly with the number of
states. `reason` says what stopped it:

- *timeout* or *budget exhausted*: raise `timeout_s` or `max_boxes`, or shrink the
  domain.
- *undecided at working precision*: the condition holds, or fails, with almost no
  slack. Train with a margin.

## Limits of the guarantee

- For barriers with kinks (ReLU, order-1 KANs) the derivative condition covers
  every limit of nearby gradients. Without a controller, one input must work for
  all of them. If the two sides of a kink need different inputs, the answer is
  UNKNOWN.
- Without a controller, whether the inputs can be combined into a Lipschitz
  feedback law is a separate question.
- Bounds are padded for floating-point rounding, but directed rounding is not
  used.

## Examples and benchmark

```bash
python examples/NeuralCBF/verify_cbf.py       # KAN and tanh barriers, pendulum
python examples/NeuralCBF/benchmark_cbf.py    # 3 plants x 5 architectures
python examples/NeuralCBF/benchmark_cbf.py --systems double-pendulum \
    --barriers tanh --bounds crown interval   # four states, compare the bounds
```

See {doc}`/theory/neural-cbf` for the argument behind the conditions.
