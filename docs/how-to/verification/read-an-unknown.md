# How to read an `UNKNOWN`

An `UNKNOWN` [verdict](../../reference/glossary.md#verdict) says that n2v established neither a counterexample nor a proof. This guide reads why from the result and tries the next steps one by one, on the [tiny network](../../getting-started/tutorial/step-1-load-a-network.md) of the tutorial with the unsafe region "output 1 is at least 2.75". The default stages prove this specification at once. To meet an `UNKNOWN` on a network this small, the guide starts with the search and the approximate method alone.

## Read the reason

```python
import numpy as np
import torch
import torch.nn as nn

import n2v

model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
with torch.no_grad():
    model[0].weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]))
    model[2].weight.copy_(torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))
    model[0].bias.zero_()
    model[2].bias.zero_()
model.eval()

lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
unsafe = n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-2.75]))
spec = n2v.Spec.from_box(lb, ub, unsafe)

result = n2v.verify(model, spec, methods=("falsify", "approx"))
print(result)
```

```text
UNKNOWN: no method decided. falsify: no counterexample in 1 of 1 regions, approx: 1 of 1 regions not proved (0.29 s)
  falsify  UNKNOWN         0.28 s  no counterexample in 1 of 1 regions
  approx   UNKNOWN         0.02 s  1 of 1 regions not proved
```

Each stage says what it did not establish. The search found no input with an unsafe output. The approximate stage computed sets that hold every output of the box, and they meet the unsafe region, so they prove nothing. `UNKNOWN` does not say that the specification fails. It may hold, with sets too coarse to show it, or fail, with a counterexample that the search missed.

The bounds of the approximate sets show how coarse they are:

```python
approx = n2v.reach(model, n2v.Star.from_bounds(lb, ub), "approx")
print("output 1 at most", np.round(approx.bounds()[1][0], 4))
```

```text
output 1 at most 3.0
```

The approximate sets reach 3.0, above the threshold 2.75. The largest output 1 that an input of the box gives is 2.5, so the specification holds, and the next steps show it.

## Let n2v split the problem

The stage `'split'` cuts the problem into parts by itself. It is one of the default stages, so a call without `methods` runs it. It takes most networks without attention layers ([which layers](../../overview/proofs-by-splits.md#splits-over-the-graph)):

```python
print(n2v.verify(model, spec))
```

```text
UNSAT: split: every region proved (1) (0.26 s)
  falsify  UNKNOWN         0.25 s  no counterexample in 1 of 1 regions
  split    UNSAT           0.01 s  every region proved (1)
```

Without a `timeout` this stage gives up after 20 seconds. If its outcome is `'timeout'`, a call with a longer `timeout=` gives it more time. [Proofs by splits](../../overview/proofs-by-splits.md) explains how it works.

## Add the exact stage

The exact method computes the reachable set itself, as a union of stars. On this network it takes six stars and proves the specification:

```python
print(n2v.verify(model, spec, methods=("falsify", "approx", "exact")))
```

```text
UNSAT: exact: every region proved (1) (0.30 s)
  falsify  UNKNOWN         0.28 s  no counterexample in 1 of 1 regions
  approx   UNKNOWN         0.01 s  1 of 1 regions not proved
  exact    UNSAT           0.02 s  every region proved (1)
```

The number of stars of the exact method can grow quickly with the number of ReLU neurons whose input changes sign, so it is not one of the default stages. Name it last, after the cheaper ones: `methods=("falsify", "split", "backward", "approx", "exact")`. A network with a layer that has no exact rule, such as a Sigmoid, needs `layer_methods` for that layer, as [How to accept an approximation at one layer](../reachability/accept-an-approximation-at-one-layer.md) shows.

## Split the input region by hand

For a network that `'split'` does not take, you can cut the box yourself. An approximate set is tighter on a smaller box. A specification of several input regions whose union is the box states the same as the specification of the box, and each region is proved on its own. Four quarters of the box are enough here:

```python
edges = [(-1.0, 0.0), (0.0, 1.0)]
quarters = [
    n2v.InputRegion(np.array([x_low, y_low]), np.array([x_high, y_high]), unsafe)
    for x_low, x_high in edges
    for y_low, y_high in edges
]
print(n2v.verify(model, n2v.Spec(tuple(quarters)), methods=("approx",)))
```

```text
UNSAT: approx: every region proved (4) (0.02 s)
  approx   UNSAT           0.02 s  every region proved (4)
```

The note counts the regions that were proved. When some regions stay open, the note says how many, for example `1 of 2 regions not proved` for the two halves $x_1 \le 0$ and $x_1 \ge 0$ of this box.

## Bound more neurons with linear programs

The approximate rule of a ReLU layer relaxes each neuron whose input changes sign. By default it takes the range of that input from a cheap interval estimate. With `relax_method` set to `'area'`, `'range'` or `'bound'`, it computes the range by linear programs for a share of these neurons, ranked by that measure. `relax_factor`, in $(0, 1]$, is the share that keeps the estimate, so 0.1 bounds nine in ten of them by linear programs. On the tiny network this changes nothing, because its only ReLU layer reads an affine image of the box, where the estimate is already exact. It does change the result on a network with two ReLU layers:

```python
torch.manual_seed(0)
deeper = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 10), nn.ReLU(), nn.Linear(10, 2)).eval()
deeper_spec = n2v.Spec.from_box(lb, ub, n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-0.1])))

tighter = n2v.ReachConfig(method="approx", relax_method="area", relax_factor=0.1)
print(n2v.verify(deeper, deeper_spec, methods=("approx",)))
print(n2v.verify(deeper, deeper_spec, methods=(tighter,)))
```

```text
UNKNOWN: no method decided. approx: 1 of 1 regions not proved (0.01 s)
  approx   UNKNOWN         0.01 s  1 of 1 regions not proved
UNSAT: approx: every region proved (1) (0.05 s)
  approx   UNSAT           0.05 s  every region proved (1)
```

## Search harder

When the specification may be violated, a stronger search can turn the `UNKNOWN` into a `SAT`. With the threshold 2.49 the unsafe outputs lie in a small corner of the box. Uniform samples miss them, and the default attacks find one:

```python
near_corner = n2v.Spec.from_box(lb, ub, n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-2.49])))
print(n2v.verify(model, near_corner, methods=(n2v.FalsifyConfig(method="random"), "approx")))
print(n2v.verify(model, near_corner, methods=(n2v.FalsifyConfig(), "approx")))
```

```text
UNKNOWN: no method decided. falsify: no counterexample in 1 of 1 regions, approx: 1 of 1 regions not proved (0.02 s)
  falsify  UNKNOWN         0.01 s  no counterexample in 1 of 1 regions
  approx   UNKNOWN         0.01 s  1 of 1 regions not proved
SAT: falsify: a counterexample in region 0 (0.02 s)
  falsify  SAT             0.02 s  a counterexample in region 0
```

The default attacks have a fixed budget. `n2v.FalsifyConfig(n_restarts=30, n_steps=200)` starts the descent from more points and lets it take more steps. [How to search for a counterexample](search-for-a-counterexample.md) lists the attacks and their budget.

Where the exact stage is affordable, it can find the counterexample as well. Its sets meet the unsafe region, and it takes the input from them:

```python
print(n2v.verify(model, near_corner, methods=(n2v.FalsifyConfig(method="random"), "approx", "exact")))
```

```text
SAT: exact: a counterexample in region 0 (0.04 s)
  falsify  UNKNOWN         0.01 s  no counterexample in 1 of 1 regions
  approx   UNKNOWN         0.01 s  1 of 1 regions not proved
  exact    SAT             0.02 s  a counterexample in region 0
```

## A stage that is unsupported

A stage whose outcome is `'unsupported'` stopped at a refusal. A layer of the network has no rule for that method, and the note is the message of the refusal. [How to check support before a run](../reachability/check-support-before-a-run.md) lists the rule of each layer before a run, and the [troubleshooting page](../../reference/troubleshooting.md) gives the usual refusals with their fixes.

## A stage that the time limit stopped

A stage whose outcome is `'timeout'` was stopped by the `timeout=` of the call, and the reason of the verdict starts with "the time limit". A stopped stage proves nothing, so the verdict is `UNKNOWN`. Give the call more time, or leave out the stage that takes it. `stage.seconds` in `result.stages` tells which one that is. [How to verify a specification](verify-a-specification.md#limit-the-time) describes the limit.

## Where to go next

- [How to verify a specification](verify-a-specification.md)
- [From sets to a verdict](../../overview/from-sets-to-a-verdict.md) and [What a result means](../../overview/what-a-result-means.md) in the theory section
- [`n2v.verify`](#n2v.verify), [`n2v.InputRegion`](#n2v.InputRegion), and the fields of `ReachConfig` in [Settings](../../reference/settings.md)
