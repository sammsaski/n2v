# How to bound a black-box model

This guide computes a box that holds most outputs of a model that n2v can only call, with [`n2v.conformal_reach`](#n2v.conformal_reach), and reads the statement that comes with the box.

## Bound the outputs

The model is any function from a batch of inputs to a batch of outputs. Here it is the [tiny network](../../getting-started/tutorial/step-1-load-a-network.md) of the tutorial written in NumPy, so that n2v sees nothing of it but its outputs. The input region is the box $[-1, 1]^2$.

```python
import numpy as np

import n2v

W1 = np.array([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]])
W2 = np.array([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])


def model(x):
    """One input per row in, one output per row out."""
    return np.maximum(x @ W1.T, 0.0) @ W2.T


box = n2v.Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
config = n2v.ConformalReachConfig(surrogate="naive", m=8000, seed=0)
pbox = n2v.conformal_reach(model, box, config)

print(pbox)
lower, upper = pbox.bounds()
print("lower", np.round(lower, 3), "upper", np.round(upper, 3))
print(pbox.get_guarantee_string())
```

```text
ProbabilisticBox(dim=2, coverage=0.9990, confidence=0.9969, m=8000, ℓ=7999, ε=0.001)
lower [-1.77  -1.572] upper [2.439 1.968]
With 99.69% confidence, at least 99.90% of outputs are contained in this set
```

The result is an [`n2v.ProbabilisticBox`](#n2v.ProbabilisticBox): a box of outputs with a coverage and a confidence.

## Read the statement

Write $B$ for the box, $\varepsilon$ for the miscoverage level, $m$ for the number of calibration samples and $\ell$ for the rank of the threshold among their scores. The box states

$$\Pr\big[\, \Pr[f(x) \in B] \ge 1 - \varepsilon \,\big] \ge \delta_2, \qquad \delta_2 = 1 - \mathrm{betacdf}(1 - \varepsilon;\ \ell,\ m + 1 - \ell).$$

The inner probability is over an input $x$ drawn uniformly from the box of inputs. The outer probability is over the random draw of the calibration samples from which $B$ was built. The [coverage](../../reference/glossary.md#coverage) is $1 - \varepsilon$ and the [confidence](../../reference/glossary.md#confidence) is $\delta_2$:

```python
print("coverage", pbox.coverage, "confidence", pbox.confidence)
print("epsilon", pbox.epsilon, "m", pbox.m, "ell", pbox.ell)
```

```text
coverage 0.999 confidence 0.9969902212511332
epsilon 0.001 m 8000 ell 7999
```

Here, with confidence 99.69 percent, at least 99.9 percent of the outputs of uniformly drawn inputs lie in the box. `get_guarantee_string()` says the same in one sentence, with both percentages cut off after two decimals and never rounded up. `get_guarantee()` returns the pair `(coverage, confidence)`.

## Why it works

The method draws inputs uniformly from the box and calls the model on them. It fits a [surrogate](../../reference/glossary.md#surrogate) on a first set of outputs. The `'naive'` surrogate of this example is their mean. It then draws $m$ calibration inputs, scores each output by its largest deviation from the surrogate, entry by entry and scaled per entry, and takes the $\ell$-th smallest score as the threshold. The scale of an entry is the largest deviation of that entry over the training and the calibration outputs together. The box is the surrogate's box widened by the threshold, scaled per entry. The statement comes from [conformal inference](../../reference/glossary.md#conformal-inference). The calibration inputs are drawn independently from the same distribution, and the threshold is a score of a known rank among them. [Probabilistic reachability](../../overview/probabilistic-reachability.md) in the theory section goes through each step.

## What the box does not give

The box is not sound. It may miss outputs, and it says nothing about a single input. On this network output 1 reaches 2.5 at the corner $x = (1, -1)$, and the box stops below it:

```python
corner = model(np.array([[1.0, -1.0]]))[0]
print("output at the corner", corner, "inside the box:", pbox.contains(corner))
```

```text
output at the corner [ 2.5 -1.5] inside the box: False
```

A `ProbabilisticBox` is therefore not a [`n2v.Box`](#n2v.Box), and a conversion to a sound set is refused:

```python
try:
    pbox.to_star()
except n2v.UnsupportedError as refusal:
    print(refusal)
```

```text
ProbabilisticBox has no to_star: the result would be a sound set, and a probabilistic box may miss a fraction epsilon of the outputs. To check a specification, give the box itself to verify_specification.
```

## Check the coverage with fresh samples

New inputs, drawn independently of the run, show how often the box holds an output:

```python
rng = np.random.default_rng(1)
fresh_outputs = model(rng.uniform(-1.0, 1.0, size=(100_000, 2)))
print("share inside the box:", pbox.contains(fresh_outputs).mean())
```

```text
share inside the box: 0.99932
```

The share is an estimate from samples, not the guarantee. Here it lies above the coverage 0.999. A share below the coverage is possible, but only for a few of the boxes that one gets from different seeds: the confidence bounds how many. [How to choose the surrogate and the sample sizes](choose-the-surrogate-and-the-sample-sizes.md#reduce-many-outputs) measures the share for a model with 100 outputs.

## Variations

**What the callable receives.** The callable gets a float32 array with one input per row, in batches of `batch_size` rows (100 by default), and returns an array with one output per row. An output with more axes, such as an image, is flattened per row.

**A very narrow box.** The inputs are uniform numbers, rounded to the type the model computes in, as the model would round them itself. A draw at the edge can therefore lie outside the box by a rounding error. A box that holds fewer than 1024 numbers of that type along a side is refused, because rounding would move the draws to a few points, and the statement would say little about the box. In float32 that is a side of about 0.00006 around the value 0.9. Sides that are a single point are fine. For a narrower box, compute in double precision: pass `dtype='float64'` for a function that does so, or convert a PyTorch model with `model.double()`.

**A PyTorch model.** `n2v.conformal_reach` also takes a PyTorch module and calls it on tensors of the module's own number type. [`n2v.reach`](#n2v.reach) runs the same computation under the method name `'conformal'`, with the same config, and takes a [`n2v.Box`](#n2v.Box) as input set:

```python
import torch
import torch.nn as nn

torch_model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
with torch.no_grad():
    torch_model[0].weight.copy_(torch.tensor(W1, dtype=torch.float32))
    torch_model[2].weight.copy_(torch.tensor(W2, dtype=torch.float32))
    torch_model[0].bias.zero_()
    torch_model[2].bias.zero_()
torch_model.eval()

same = n2v.reach(torch_model, box, "conformal", config=config)
print("upper", np.round(same.bounds()[1], 3))
```

```text
upper [2.439 1.968]
```

**Keywords in place of a config.** `n2v.conformal_reach(model, box, surrogate="naive", m=8000, seed=0)` builds the same config from its keywords. A call with both a config and keywords is refused.

**A threshold.** The upper end of output 1 is about 2.45, below 2.75. So, with the confidence above, at least 99.9 percent of the outputs have output 1 below 2.75. This is a statement about most inputs. For a proof that covers every input, see [How to verify a specification](../verification/verify-a-specification.md).

## Where to go next

- [How to certify a property from samples](certify-a-property-from-samples.md)
- [How to choose the surrogate and the sample sizes](choose-the-surrogate-and-the-sample-sizes.md)
- [Probabilistic reachability](../../overview/probabilistic-reachability.md) and [What a result means](../../overview/what-a-result-means.md) in the theory section
- [`n2v.conformal_reach`](#n2v.conformal_reach), [`n2v.ConformalReachConfig`](#n2v.ConformalReachConfig), [`n2v.ProbabilisticBox`](#n2v.ProbabilisticBox), and the fields of `ConformalReachConfig` in [Settings](../../reference/settings.md)
- The extended tutorial [Probabilistic reachability](../../getting-started/extended-tutorials/probabilistic-reachability.md)
