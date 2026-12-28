# Cone linear programs

n2v bounds a star by linear programs over its predicate variables, two per output. Every relaxed neuron adds a variable, so on a large graph or image these programs grow with the whole network. Yet most outputs depend on a small part of it: a node of a graph on its neighborhood, a pixel on its receptive field.

A **cone linear program** keeps only the variables that a query depends on. The bounds stay those of the whole program, and the program no longer grows with the graph or the image. n2v uses cone programs on its own, in `n2v.reach`, in `n2v.verify` and in the `bounds()` of every star.

## An example

The network below has two convolutions. Its reach set has one variable per pixel of the input and one per relaxed neuron:

```python
import time

import numpy as np
import torch
import torch.nn as nn

import n2v
from n2v.utils.predicate_cone import whole_lps

torch.manual_seed(0)
model = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.Conv2d(2, 1, 3, padding=1), nn.ReLU()).eval()
image = n2v.ImageStar.from_bounds(-np.ones((14, 14, 1)), np.ones((14, 14, 1)))
star = n2v.reach(model, image, "approx")[0].to_star()

started = time.perf_counter()
lb, ub = star.bounds()
cone_seconds = time.perf_counter() - started
with whole_lps():                      # for this comparison only
    started = time.perf_counter()
    whole_lb, whole_ub = star.bounds()
    whole_seconds = time.perf_counter() - started

print(star.num_generators, "variables,", star.dim, "outputs")
print("largest difference below 1e-6:", max(abs(lb - whole_lb).max(), abs(ub - whole_ub).max()) < 1e-6)
print("at least 3 times faster:", whole_seconds > 3 * cone_seconds)
```

```text
784 variables, 196 outputs
largest difference below 1e-6: True
at least 3 times faster: True
```

## Which variables can be left out

A star is $x = c + V\alpha$ with $C\alpha \le d$ and $l \le \alpha \le u$. When a rule relaxes neuron $j$, it adds a variable $\alpha_j$ and a few rows that bound $\alpha_j$ by the input $x_j$ of the neuron. These rows *belong* to $\alpha_j$. For a ReLU neuron with $x_j \in [l_j, u_j]$ they are the three sides of its triangle:

$$
\alpha_j \ge 0, \qquad \alpha_j \ge x_j, \qquad \alpha_j \le \frac{u_j (x_j - l_j)}{u_j - l_j}.
$$

A row that belongs to no variable is *shared*. Shared rows come from half-spaces on the input, from the cuts of an exact rule and from unsafe regions.

The **cone** of a query starts with the variables of its objective and of the shared rows. It then takes in every variable that is named by a row belonging to a variable in the cone, until nothing is added:

```text
Input:  a star (c, V, C, d, l, u), the owner of each row, an objective f
Output: min f a over the star

S <- variables of f  and  variables of the shared rows
repeat
    R <- rows that belong to a variable in S
    S <- S and the variables named in R
until S does not change
solve  min f a  over the variables S, subject to R and the shared rows
```

## Why the bounds are the same

**Sound.** The cone program has some of the rows of the whole program and no others. Its feasible set is larger, so its minimum is at most the minimum over the star, and if it has no solution, neither has the whole program. This holds whatever the owners of the rows are. A wrong owner could make a bound wider, never wrong.

**Tight.** Take a solution of the cone program and fill in the variables that were left out, in the order in which the layers added them. An input variable takes any value in its bounds. For a relaxed neuron $j$ the earlier variables are already feasible, so $x_j$ lies in $[l_j, u_j]$, and the true output of the neuron satisfies all rows that belong to $\alpha_j$. No row of the cone program names a variable that was filled in. The completed point is therefore in the star and has the same objective value.

The second argument needs only that the relaxation holds for the bounds it was built with. It covers ReLU, LeakyReLU, the S-shaped activations, sign, rounding, sine, cosine, powers, max pooling, products and quotients. Bounds from a pass over the network (`bounds_prepass`) can be tighter than those of the star and then cut it. Rows built from them count as shared.

A star without shared rows is never empty. For a star with shared rows, only their cone is checked.

## When it helps

| Network | Cone of an output | Effect |
|---|---|---|
| Graph network (GCN, GraphSAGE, GINE) | The nodes within k hops | Grows with the graph |
| Convolutional network | The receptive field | Grows with the image |
| Dense network | Every variable | None |
| Exact rules, half-spaces on the input | The variables of the shared rows, and the above | Shrinks with every cut |

A query whose cone covers more than half of the variables is solved as a whole, and so is every query of a star with at most 16 variables. The outputs of one pixel or node often have the same cone and then share one solver model.

`python benchmarks/cone_lp/run.py` measures the effect and compares every bound. On one machine, with 4 threads:

| Network | Outputs | Variables | Whole programs | Cone programs | Speed-up |
|---|---|---|---|---|---|
| GCN, 9 by 9 grid graph | 324 | 599 | 2.55 s | 0.53 s | 4.8 |
| GCN, 16 by 16 grid graph | 1024 | 2075 | 44.3 s | 1.45 s | 30 |
| GraphSAGE, 9 by 9 grid graph | 324 | 575 | 1.81 s | 0.50 s | 3.6 |
| GraphSAGE, 16 by 16 grid graph | 1024 | 1952 | 22.0 s | 1.37 s | 16 |
| GCN, IEEE-118 power grid | 472 | 646 | 8.23 s | 0.67 s | 12 |
| GraphSAGE, IEEE-118 power grid | 472 | 1013 | 6.47 s | 0.52 s | 12 |
| GINE, IEEE-24 power grid | 96 | 218 | 0.34 s | 0.15 s | 2.3 |
| CNN with ReLU, 14 by 14 image | 98 | 636 | 2.36 s | 0.36 s | 6.5 |
| CNN with ReLU and max pooling, 12 by 12 image | 72 | 450 | 0.54 s | 0.19 s | 2.8 |
| CNN with ReLU and max pooling, 20 by 20 image | 200 | 1257 | 8.55 s | 0.52 s | 16 |
| CNN with sigmoid, 8 by 8 image | 32 | 416 | 8.54 s | 3.19 s | 2.7 |
| Dense network with ReLU | 10 | 140 | 0.07 s | 0.08 s | 0.9 |

The times cover the reach and the bounds. The larger graphs and images are those of `--large`.

## In a rule of your own

The owners travel with the constraint matrix `C` of a star. A rule that adds rows names them with one call:

```python
from n2v.utils.predicate_cone import append_rows

n = star.num_generators
old_rows = np.hstack([star.C, np.zeros((star.C.shape[0], 1))])
new_rows = np.hstack([star.V[:1, 1:], [[-1.0]]])          # x_0 - a_new <= -c_0
C = append_rows(np.vstack([old_rows, new_rows]), star)
print(C.owner[-1] == n)
```

```text
True
```

A new row that names exactly one new variable belongs to it. Pass `local=False` if the new rows also cut the earlier variables. Any other NumPy operation on `C` forgets the owners. The star then solves whole programs, which takes longer and gives the same bounds.

## Where to go next

- [Set representations](set-representations.md) defines the star, and [Reachability, layer by layer](reachability.md) the rules that add variables.
- [How to run in parallel](../how-to/performance/run-in-parallel.md) puts the linear programs on threads.
- [How to choose an LP solver](../how-to/performance/choose-an-lp-solver.md)
