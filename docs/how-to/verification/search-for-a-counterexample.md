# How to search for a counterexample

This guide runs [`n2v.falsify`](#n2v.falsify), which searches the [input region](../../reference/glossary.md#input-region) for a [counterexample](../../reference/glossary.md#counterexample), an input whose output is unsafe. Then it chooses the attacks of the search and their budget with a [`n2v.FalsifyConfig`](#n2v.FalsifyConfig).

## Search with the default attacks

The example is the [tiny network](../../getting-started/tutorial/step-1-load-a-network.md) of the tutorial on the box $[-1, 1]^2$. Output 1 reaches at most 2.5 there, at the corner $x = (1, -1)$. The unsafe region "output 1 is at least 2.49" is therefore reached only near that corner.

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
spec = n2v.Spec.from_box(lb, ub, n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-2.49])))

result = n2v.falsify(model, spec)
print(result)
print(result.counterexample)
```

```text
SAT: falsify: a counterexample in region 0 (0.03 s)
  falsify  SAT             0.03 s  a counterexample in region 0
Counterexample(x=array([ 1., -1.]), y=array([ 2.5, -1.5]), region=0)
```

The verdict is `SAT`, and the counterexample is the corner, whose output 1 is 2.5, at least 2.49.

## Why it works

Without a config the search runs the attacks `'strong'`: 500 inputs drawn uniformly from the box, then projected gradient descent from 10 random starting points with 50 steps each, whose length halves when the search stops improving, then a search without gradients with at most 8000 runs of the model. Gradient descent lowers a margin of the output that is at most 0 exactly inside the unsafe region, which leads it to the corner that the samples miss.

A point that an attack finds is run through the model again alone, at batch size 1 and in the model's own number type. It is returned only when that output lies in the unsafe region, with no tolerance. So a `SAT` is a real counterexample of the model. The search only looks for counterexamples. When it finds nothing the verdict is `UNKNOWN`, and `n2v.falsify` never answers `UNSAT`. The result is the same [`n2v.VerifyResult`](#n2v.VerifyResult) that [`n2v.verify`](#n2v.verify) returns, with one stage.

## Choose the attacks

The `method` of a `FalsifyConfig` names the attacks. Uniform sampling alone misses the corner here, and both gradient descent and the square attack find it:

```python
for method in ("random", "pgd", "square"):
    result = n2v.falsify(model, spec, n2v.FalsifyConfig(method=method))
    print(f"{method:7s}", result.verdict)
```

```text
random  UNKNOWN
pgd     SAT
square  SAT
```

| `method` | What it runs |
|---|---|
| `'random'` | Inputs drawn uniformly from the box, run through the model in batches |
| `'pgd'` | Projected gradient descent, with signed gradient steps down the margin of the unsafe region, each step projected back onto the box |
| `'apgd'` | The same descent with a step that halves when the margin has not improved for a while |
| `'square'` | A search without gradients, where each candidate sets a random share of the inputs to the ends of the box or to uniform values inside it, and what improves the margin is kept. It suits models whose gradient vanishes. |
| `'strong'` (the default) | `'random'`, then `'apgd'`, then `'square'`, up to the first counterexample |
| `'random+apgd'`, `'random+pgd'`, `'random+pgd+apgd'`, `'random+square'` | These attacks in this order, up to the first counterexample |

These nine names are the only ones accepted. Another name, such as `'pgd+square'`, is refused with the list.

## Set the budget

Each attack reads its own fields of the `FalsifyConfig`:

| Field | Default | Read by | Meaning |
|---|---|---|---|
| `n_samples` | 500 | `'random'` | The number of inputs drawn. 0 draws none. |
| `n_restarts` | 10 | `'pgd'`, `'apgd'` | The number of starting points |
| `n_steps` | 50 | `'pgd'`, `'apgd'` | The steps from each starting point |
| `step_size` | `None` | `'pgd'`, `'apgd'` | One step for every coordinate. `None` is 1 percent of each side of the box for `'pgd'`, and 5 percent as the first step of `'apgd'`. |
| `n_iters` | 8000 | `'square'` | The most model evaluations |
| `batch` | 256 | `'square'` | The candidates of one forward pass |
| `p_init` | 0.3 | `'square'` | The share of the coordinates that a candidate changes at first, in $(0, 1]$ |

A small budget can miss what a larger one finds. One start with 5 steps of 1 percent of the box does not reach the corner, and larger steps do:

```python
for step_size in (None, 0.5):
    config = n2v.FalsifyConfig(method="pgd", n_restarts=1, n_steps=5, step_size=step_size)
    print(f"step_size={step_size}:", n2v.falsify(model, spec, config).verdict)
```

```text
step_size=None: UNKNOWN
step_size=0.5: SAT
```

## Variations

**Inside `n2v.verify`.** A `FalsifyConfig` in the stages of [`n2v.verify`](#n2v.verify) runs the search with these options as one stage: `n2v.verify(model, spec, methods=(n2v.FalsifyConfig(n_restarts=30), "approx"))`. [How to verify a specification](verify-a-specification.md) shows the stages.

**The seed.** `seed` (default 0) seeds every attack, so a call repeats its result. Another seed draws other samples and other starting points.

**Several input regions.** A specification with several input regions is searched region by region, and the counterexample names its region in `counterexample.region`. The settings hold for each region, so a specification with thousands of regions can take many minutes. `timeout` limits the whole call, in `n2v.falsify` as in `n2v.verify`.

**Limits.** The search draws its points from the box of each input region. For a specification that `n2v.verify` keeps as expression trees, or that is stated over two networks, the search draws `n_samples` points and reads no other field. `counterexample_box` chooses whether the box is compared as written (the default) or after rounding its ends to the number type of the network. [What a result means](../../overview/what-a-result-means.md) explains the difference.

## Where to go next

- [Falsification](../../overview/falsification.md) in the theory section, which describes each attack
- [`n2v.falsify`](#n2v.falsify), [`n2v.FalsifyConfig`](#n2v.FalsifyConfig), and the fields of `FalsifyConfig` in [Settings](../../reference/settings.md)
- [How to verify a specification](verify-a-specification.md) and [How to read an `UNKNOWN`](read-an-unknown.md)
