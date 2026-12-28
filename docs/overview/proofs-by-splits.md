# Proofs by splits

A star describes all outputs of a network at once. For one question, whether any input of a box has an unsafe output, this is often more than needed, and one approximate star can be too coarse to answer it. n2v therefore has engines that bound only the rows of the unsafe region, very fast, and that split the problem into parts until each part is easy. The runner for VNN-COMP uses them before the star methods.

This chapter explains what the engines share, what each one does, and why its proofs hold.

## An example

The network below has two inputs. Its largest output on the box is known up to the grid, and outputs above that are declared unsafe. One approximate star cannot rule them out. Splits of the input box can:

```python
import numpy as np
import torch
import torch.nn as nn

import n2v
from n2v.refine import LinearSpec, verify_refine_input_crown

torch.manual_seed(1)
model = nn.Sequential(nn.Linear(2, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU(), nn.Linear(24, 1)).double().eval()
box = n2v.Star.from_bounds(-np.ones(2), np.ones(2))

grid = torch.cartesian_prod(*[torch.linspace(-1, 1, 201, dtype=torch.float64)] * 2)
threshold = model(grid).max().item() + 0.01                     # unsafe: an output of at least this value

(star,) = n2v.reach(model, box, "approx")
print("one star proves it:", star.bounds()[1].item() < threshold)

unsafe = LinearSpec(G=np.array([[-1.0]]), g=np.array([-threshold]))
result = verify_refine_input_crown(box, model, unsafe, time_budget=20)
print("splits:", result.status.name, "with", result.nodes, "parts")
```

```text
one star proves it: False
splits: UNSAT with 27 parts
```

## What all engines share

An unsafe region is a list of alternatives. Each alternative is a system $G y \le g$, and an output is unsafe when all rows of one alternative hold. Let $f$ be the network and $P$ a part of the input box.

**A part is proved by one row per alternative.** If $G_r f(x) - g_r > 0$ for every $x$ in $P$, no output of $P$ satisfies row $r$, so none satisfies the alternative. An engine computes a lower bound of $G_r f(x) - g_r$ over $P$. When each alternative has a row with a positive bound, $P$ is safe.

**The bound is a linear function.** Most engines replace every nonlinear operation by a line below and a line above that hold on the range of its argument. Going back from the row to the inputs, they always choose the line that makes the result smaller. What is left is a linear function $L_r(x) \le G_r f(x) - g_r$, and its minimum over a box is a sum. This is the backward pass of CROWN [1]. The slope of a line may be any number for which the line holds, so gradient ascent can look for the slopes with the best bound [2, 3].

**The parts cover the box.** A part that is not proved is split in two, whose union is the part. For an input the halves meet at the middle. For a ReLU with argument $h$ they are $h \ge 0$ and $h \le 0$. The box is safe when no part is left. Which split comes first decides how long this takes, never whether the answer is right.

**A sign condition enters through a multiplier.** On a part with $h \ge 0$, every $\beta \ge 0$ gives $G_r f(x) - g_r \ge G_r f(x) - g_r - \beta h(x)$, and the right side is bounded instead [4]. So the search may take any $\beta \ge 0$ that it finds.

**The search proposes, a second computation decides.** Slopes, multipliers and splits may come from 32-bit numbers on a graphics card. A part is closed only by a bound in 64-bit numbers that includes a limit of its own rounding error. A wrong proposal costs time and cannot give a wrong proof.

### Rounding

A computed coefficient differs from the exact one. The engines do not carry this error through the network. A pass takes the coefficients it has computed as given and asks how much the *value* of the row changes by that. For a layer $x \mapsto W x + b$ with computed coefficients $c$ and $|x| \le m$, the change is at most

$$
K \, |c| \, (|W| m + |b|),
$$

where $K$ covers the longest sum of the pass in any order. Each layer pays this once, and it is subtracted from the bound. A product that is too small for 64 bits becomes 0 and is wrong by up to $2^{-1074}$. Each coefficient pays for that too, times the size of the value it stands for. The engines refuse to run when the processor rounds such small numbers to 0 much earlier (`require_gradual_underflow`).

A proof holds for the function that the file describes over the real numbers. A run of the network in 32 bits rounds and can give slightly different outputs.

## The engines

| Engine | Networks | What is split | Runs on |
|---|---|---|---|
| Input splits, `n2v.refine.input_split` | Chains of Linear and ReLU layers with few inputs | The input box | Processor |
| Phases in one program, `n2v.refine.phase_split` | Chains of Linear and ReLU layers with few neurons | Signs of ReLUs | Processor |
| Convolutions, `n2v.nn.conv_bounds` | ReLU networks with convolutions, pooling and residual sums | Signs of ReLUs | Processor or graphics card |
| Forward passes, `n2v.nn.forward_bounds` | The same networks, over boxes in which few inputs change | The input box | Processor or graphics card |
| Vision transformer, `n2v.nn.vit_bounds` | The transformers of the benchmark `vit_2023` | Signs of ReLUs | Processor or graphics card |

### Splits of the input box

`verify_refine_input_crown` halves the box along one input at a time and bounds up to 1024 parts in one pass. A part with narrow ranges has fewer open ReLUs, so its bounds get better on their own. The input to halve is the one whose coefficient times width is largest. No coefficient counts as less than 1 % of the largest one, since the search could otherwise halve thin inputs without end. After 8192 parts, a second tree with the rule without this floor starts, and the two take turns. Each covers the whole box, so either may finish.

The number of parts can double with every input that matters. This engine is for about 20 inputs or fewer [5, 6].

### ReLU phases in one linear program

The triangle relaxation of all open ReLUs is one linear program, with a variable $y$ per open ReLU. A split keeps this program and tightens one bound: $y \le 0$ for the phase "off", $y \le h$ for the phase "on". So the solver goes on from its last basis, and a part costs a few pivots.

The solver only proposes here as well. A part is closed by the bound of Neumaier and Shcherbina [7]: any multipliers of the rows give a valid lower bound of the program, and this one is computed on the original numbers with its own rounding subtracted. The engine is for networks with few neurons. For one hidden layer all splits together describe the network exactly.

### Convolutions and residual sums

Over a small box most ReLUs have a known sign. `n2v.nn.conv_bounds` numbers the open ones layer by layer. The argument of each open ReLU, and each row of the property, is a linear function of the input and of the outputs of the open ReLUs before it. One backward pass through the layers gives its coefficients. After that the layers are not needed any more: all slopes, multipliers and splits work with this small system, thousands of parts at a time.

A part also gets better bounds from the question itself. Only inputs with an unsafe output matter, and for these $q = G_r f(x) - g_r \le 0$. So $h \ge h + \lambda q$ holds for them for every $\lambda \ge 0$, and a bound of the right side bounds $h$ on all inputs that matter. When the range of some $h$ becomes empty, the part has no unsafe output. Bounds that use the output are known from [8].

### Forward passes for few changing inputs

When a box changes few inputs, almost all of a large network is fixed. `n2v.nn.forward_bounds` writes each value as

$$
v = h + l + \sum_k e_k G_k + d, \qquad e_k \in [-1, 1], \quad |d| \le r,
$$

with one $e_k$ per changing input, one per ReLU whose sign is open, and one per maximum without a clear winner. This is a zonotope [9] whose cost grows with the number of these variables and not with the size of the network. The box is halved when the bounds are too weak.

Rounding is the difficulty in a deep network. $d$ holds only rounding, and it grows by a large factor per layer, since a bound with $|W|$ ignores all signs. So the center $h + l$ has twice the length of a 64-bit number, and the weights are cut into parts with few bits, for which the large products and their sums are exact.

### Vision transformers

`n2v.nn.vit_bounds` runs the backward pass through attention layers. Two of its steps are special to them. A product of two entries is replaced by a mix of its two McCormick planes [10], with a free weight per product. The softmax is written through the differences of its scores,

$$
a_j = \frac{1}{1 + \sum_{k \ne j} e^{s_k - s_j}},
$$

so it needs no product of two unknown numbers. Its lines touch at points that the ascent moves. Backward bounds for transformers are from [11], and splits for general nonlinear operations from [12]. The engine reads only networks with the layers of `vit_2023`.

## Limits

- An engine answers `UNSAT` or gives up. `verify_refine_input_crown` and `verify_refine_phases` can also return a counterexample, which they confirm on the network.
- An engine that does not know an operation of a network refuses the network. The star methods or the other engines then go on.
- The tests in `tests/soundness` compare the bounds with exact arithmetic on small networks, and ask questions with a known unsafe output, which must stay unproved.

## References

1. Zhang, H., Weng, T.W., Chen, P.Y., Hsieh, C.J., Daniel, L. "Efficient Neural Network Robustness Certification with General Activation Functions." *NeurIPS 2018*. [arXiv:1811.00866](https://arxiv.org/abs/1811.00866).
2. Xu, K., Shi, Z., Zhang, H., et al. "Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond." *NeurIPS 2020*. [arXiv:2002.12920](https://arxiv.org/abs/2002.12920).
3. Xu, K., Zhang, H., Wang, S., et al. "Fast and Complete: Enabling Complete Neural Network Verification with Rapid and Massively Parallel Incomplete Verifiers." *ICLR 2021*. [arXiv:2011.13824](https://arxiv.org/abs/2011.13824).
4. Wang, S., Zhang, H., Xu, K., et al. "Beta-CROWN: Efficient Bound Propagation with Per-neuron Split Constraints for Neural Network Robustness Verification." *NeurIPS 2021*. [arXiv:2103.06624](https://arxiv.org/abs/2103.06624).
5. Wang, S., Pei, K., Whitehouse, J., Yang, J., Jana, S. "Formal Security Analysis of Neural Networks using Symbolic Intervals." *USENIX Security 2018*. [arXiv:1804.10829](https://arxiv.org/abs/1804.10829).
6. Bunel, R., et al. "Branch and Bound for Piecewise Linear Neural Network Verification." [arXiv:1909.06588](https://arxiv.org/abs/1909.06588).
7. Neumaier, A., Shcherbina, O. "Safe bounds in linear and mixed-integer linear programming." *Mathematical Programming*, 2004. [doi:10.1007/s10107-003-0433-3](https://doi.org/10.1007/s10107-003-0433-3).
8. Kotha, S., Brix, C., Kolter, J.Z., Dvijotham, K., Zhang, H. "Provably Bounding Neural Network Preimages." *NeurIPS 2023*. [arXiv:2302.01404](https://arxiv.org/abs/2302.01404).
9. Singh, G., Gehr, T., Mirman, M., Püschel, M., Vechev, M. "Fast and Effective Robustness Certification." *NeurIPS 2018*.
10. McCormick, G.P. "Computability of global solutions to factorable nonconvex programs: Part I — Convex underestimating problems." *Mathematical Programming*, 1976. [doi:10.1007/BF01580665](https://doi.org/10.1007/BF01580665).
11. Shi, Z., Zhang, H., Chang, K.W., Huang, M., Hsieh, C.J. "Robustness Verification for Transformers." *ICLR 2020*. [arXiv:2002.06622](https://arxiv.org/abs/2002.06622).
12. Shi, Z., Jin, Q., Kolter, Z., Jana, S., Hsieh, C.J., Zhang, H. "Neural Network Verification with Branch-and-Bound for General Nonlinearities." *TACAS 2025*. [arXiv:2405.21063](https://arxiv.org/abs/2405.21063).
