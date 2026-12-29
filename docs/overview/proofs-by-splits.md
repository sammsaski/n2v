# Proofs by splits

A star describes all outputs of a network at once. For one question, whether any input of a box has an unsafe output, this is often more than needed, and one approximate star can be too coarse to answer it. n2v therefore has engines that bound only the rows of the unsafe region, very fast, and that split the problem into parts until each part is easy. The runner for VNN-COMP uses them before the star methods. [`n2v.verify`](#n2v.verify) runs five of them as the stage `'split'`.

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

The stage `'split'` of `n2v.verify` asks the same question. It builds the input set and the unsafe region from the specification, and moves the ends of the box outward for a float32 network:

```python
spec = n2v.Spec.from_box(-np.ones(2), np.ones(2), n2v.HalfSpace(np.array([[-1.0]]), np.array([-threshold])))
print(n2v.verify(model, spec, methods="split").verdict)
```

```text
UNSAT
```

The stage chooses among five of the engines below by the network and the property. What one of them leaves open goes to the next:

- **Splits over the graph** take every network whose [layers they know](#splits-over-the-graph), if at most 400 inputs change in a region. They come first. A chain of Linear and ReLU layers goes there only if its matrices are sparse or the property has ten regions or more.
- **Splits of the input box and of ReLUs** take a chain of Linear and ReLU layers. With one hidden layer the ReLUs are split first, otherwise the box.
- **[Convolutions](#convolutions-and-residual-sums)** take any other network whose operations are linear or ReLUs, if more than 8 inputs change. This is the engine for images.
- **[Signs inside an ellipsoid](#signs-inside-an-ellipsoid)** take a network with a quadratic function of the state, if the unsafe region bounds this function. They come after two seconds of splits over the graph, and what they leave open goes back there.

A property with products, such as $x_1 y_1 \le y_2^2$, always goes over the graph. The two sides of each comparison become the last operations of the network.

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

A proof holds for the function that the file describes over the real numbers. A run of the network in 32 bits rounds and can give slightly different outputs. Only the splits over the graph can count these errors as well, see below.

## The engines

| Engine | Networks | What is split | Runs on |
|---|---|---|---|
| Input splits, `n2v.refine.input_split` | Chains of Linear and ReLU layers with few inputs | The input box | Processor |
| Phases in one program, `n2v.refine.phase_split` | Chains of Linear and ReLU layers with few neurons | Signs of ReLUs | Processor |
| Convolutions, `n2v.nn.conv_bounds` | ReLU networks with convolutions, pooling and residual sums | Signs of ReLUs | Processor or graphics card |
| Forward passes, `n2v.nn.forward_bounds` | The same networks, over boxes in which few inputs change | The input box | Processor or graphics card |
| Vision transformer, `n2v.nn.vit_bounds` | The transformers of the benchmark `vit_2023` | Signs of ReLUs | Processor or graphics card |
| Splits over the graph, `n2v.refine.graph_split` | Any graph of the operations it knows: sums, products, quotients, sigmoid, tanh, sine, cosine, floor and others | The input box | Processor or graphics card |
| Two networks, `n2v.refine.pair` | Two chains of Linear and ReLU layers with coupled inputs | The input box | Processor or graphics card |
| Signs inside an ellipsoid, `n2v.refine.sign_regions` | Small ReLU networks with a quadratic function of the state | Signs of ReLUs | Processor |

### Splits of the input box

`verify_refine_input_crown` halves the box along one input at a time and bounds up to 1024 parts in one pass. A part with narrow ranges has fewer open ReLUs, so its bounds get better on their own. The input to halve is the one whose coefficient times width is largest. No coefficient counts as less than 1 % of the largest one, since the search could otherwise halve thin inputs without end. After 8192 parts, a second tree with the rule without this floor starts, and the two take turns. Each covers the whole box, so either may finish.

The number of parts can double with every input that matters. This engine is for about 20 inputs or fewer [5, 6].

### ReLU phases in one linear program

The triangle relaxation of all open ReLUs is one linear program, with a variable $y$ per open ReLU. A split keeps this program and tightens one bound: $y \le 0$ for the phase "off", $y \le h$ for the phase "on". So the solver goes on from its last basis, and a part costs a few pivots.

The solver only proposes here as well. A part is closed by the bound of Neumaier and Shcherbina [7]: any multipliers of the rows give a valid lower bound of the program, and this one is computed on the original numbers with its own rounding subtracted. The engine is for networks with few neurons. For one hidden layer all splits together describe the network exactly.

### Convolutions and residual sums

Over a small box most ReLUs have a known sign. `n2v.nn.conv_bounds` numbers the open ones layer by layer. The argument of each open ReLU, and each row of the property, is a linear function of the input and of the outputs of the open ReLUs before it. One backward pass through the layers gives its coefficients. After that the layers are not needed any more: all slopes, multipliers and splits work with this small system, thousands of parts at a time.

A part also gets better bounds from the question itself. Only inputs with an unsafe output matter, and for these $q = G_r f(x) - g_r \le 0$. So $h \ge h + \lambda q$ holds for them for every $\lambda \ge 0$, and a bound of the right side bounds $h$ on all inputs that matter. When the range of some $h$ becomes empty, the part has no unsafe output. Bounds that use the output are known from [8].

The runner for VNN-COMP reads the layers from the ONNX file. The stage `'split'` takes them from the list of operations of the [splits over the graph](#splits-over-the-graph), so it works for PyTorch models as well (`n2v.refine.layers`). There a weight can be the result of a computation, for example of a normalization that was multiplied into a matrix. The pass allows for more rounding than it needs, and the rounding behind such a weight has to fit into the rest. A network with a weight that lost more digits than that is refused.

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

### Splits over the graph

Many files are no chain: a controller joined with a plant, a power grid, a clause of a SAT problem, a detector. `n2v.refine.graph.lower_graph` reads such a file as a short list of operations. Everything linear between two nonlinear operations becomes one matrix, whose entries carry the errors of that step.

It reads these layers, as modules, as functions and methods of PyTorch, or as ONNX operators:

- Linear layers, convolutions, batch normalization, means, average pooling, and the product with a constant matrix.
- ReLU, LeakyReLU, limits (`clamp`, `Hardtanh`, `ReLU6`), absolute values, the larger or smaller of two tensors, and max pooling. All of these are sums of ReLUs. For example, $\max(a, b) = b + \mathrm{relu}(a - b)$.
- Sigmoid, tanh, SiLU, sine, cosine and floor.
- Sums, products and quotients of two tensors, sums over axes, squares and cubes.
- Everything that only moves entries: reshaping, transposing, slicing, stacking, repeating.

It does not read Softmax, GELU, layer normalization or a product of two matrices that both depend on the input. For transformers there is the method [`'backward'`](from-sets-to-a-verdict.md#the-stages-of-n2vverify).

`GraphBatch` bounds the list over many boxes at once, in two steps. A forward pass gives each value $v$ a form $c + A e + d$ with $e \in [-1, 1]^k$ and $|d| \le r$, with one column of $A$ per changing input. Then a backward pass bounds the rows of the property, and on request the arguments of operations that are still undecided. For a few changing inputs it also bounds all products together. With both factors written around their centers, what the lines leave of a row is $e^\top Q e$ for one matrix $Q$. If the products belong to $x^\top P x$ with a positive definite $P$, this is never negative, while the products one by one lose the sum of all their radii.

`verify_regions` decides many regions in the same search:

- The parts of all regions share one batch, so a property with thousands of small regions costs a few passes.
- The backward pass gives a linear function $L_r(x) \le G_r f(x) - g_r$ for each row. An unsafe input has $L_r(x) \le 0$ for all rows of one alternative, and so for every sum of them with weights $\ge 0$. A part shrinks to where these sums allow unsafe inputs, and it is safe when nothing is left.
- `graph_fold` computes what depends on unchanged inputs only once per region. The result enters the rest of the network as an interval that includes its rounding.
- `graph_inward` starts from the unsafe outputs and shrinks the intervals of all operations toward the inputs, as interval constraint solvers do. On a network that writes down clauses this is unit propagation.
- `scalar` puts the ReLUs and products of one single number together to one function, piece by piece, in exact fractions. Exporters write a sigmoid or a sine this way.

**Properties with products and quotients.** `n2v.refine.formula` writes such a property as a union of systems $e(x, y) \le 0$ and appends the expressions $e$ to the network as further outputs. The union may only be larger than the unsafe points: a strict comparison counts as "or equal". So a proof holds for the property, and a point of the union is checked with the property itself before it counts as a counterexample.

**Runs in 32 bits.** `n2v.refine.graph.with_errors_of_a_run` adds to each operation the error that a run in 32 bits can make, for sums in any order. A proof then covers the exact network and every such run. For linear properties this is an option of the runner, off by default. For properties with products it is always on, also in `n2v.verify`.

### Two networks

A property over two networks $f$ and $g$ often asks how far their outputs are apart for equal inputs. When $g$ is close to $f$, separate bounds of the two are too coarse. `PairBatch` keeps the difference $d$ of each layer as a variable of its own. A linear layer maps it to $V d + (V - W) u + (c - b)$, where $W, b$ belong to $f$, $V, c$ to $g$ and $u$ is the value in $f$. For a ReLU

$$
\min(0, d) \le \mathrm{relu}(u + d) - \mathrm{relu}(u) \le \max(0, d)
$$

holds, since it is monotone and changes by at most the change of its argument. So the error of the lines has the size of $d$ and not of $u$. Bounding the difference of two networks directly is known from [13].

### Signs inside an ellipsoid

A property of a closed loop often asks only about states with $V(x) \le \rho$ for a quadratic function $V$, and its unsafe outputs are linear or quadratic functions of the next state. `n2v.refine.sign_regions` maps the ellipsoid to the unit ball and goes through the signs of the ReLUs. With fixed signs every value is an affine function of the input, and each output a quadratic one.

On a region with the conditions $C (u, 1) \ge 0$, a linear function has the bound

$$
p u + c \le |p + v C'| + c + v c'
$$

for every $v \ge 0$, where $c'$ is the last column of $C$ and $C'$ the others. This is Lagrangian duality, and any $v$ that the iteration finds gives a valid bound. A quadratic function is written with the eigenvectors of its matrix. Each square has a line above it on the range of its coordinate, and what this leaves open is halved along a coordinate.

Going through the linear regions of a ReLU network to check invariant sets, barrier functions or Lyapunov functions is known from [14, 15, 16, 17].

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
13. Paulsen, B., Wang, J., Wang, J., Wang, C. "NeuroDiff: Scalable Differential Verification of Neural Networks using Fine-Grained Approximation." *ASE 2020*. [doi:10.1145/3324884.3416560](https://doi.org/10.1145/3324884.3416560).
14. Vincent, J.A., Schwager, M. "Reachable Polyhedral Marching (RPM): An Exact Analysis Tool for Deep-Learned Control Systems." *IEEE Transactions on Neural Networks and Learning Systems*, 2025. [arXiv:2210.08339](https://arxiv.org/abs/2210.08339).
15. Zhang, H., Qin, Z., Gao, S., Clark, A. "SEEV: Synthesis with Efficient Exact Verification for ReLU Neural Barrier Functions." *NeurIPS 2024*. [arXiv:2410.20326](https://arxiv.org/abs/2410.20326).
16. Wayment, J., Yarbrough, B., Wang, J., Sundaram, S., Paré, P.E. "Hyperlyve: Hyperplane Partitioning for Neural Lyapunov Verification." 2026. [arXiv:2605.03992](https://arxiv.org/abs/2605.03992).
17. Yarbrough, B., Wayment, J., Wang, J., Paré, P.E., Sundaram, S. "Hyperlyve: Parallelized Enumeration and Exact Lyapunov Stability Certification for Deep ReLU Networks." 2026. [arXiv:2611.21599](https://arxiv.org/abs/2611.21599).
