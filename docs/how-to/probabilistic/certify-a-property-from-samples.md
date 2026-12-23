# How to certify a property from samples

This guide bounds how often a random input violates a property, with [`n2v.clopper_pearson_verify`](#n2v.clopper_pearson_verify). It suits a model that n2v can only call and a property that may fail on a few inputs. No output set is built, so the output can also be a label, a transcript or an image.

## Certify an unsafe region

The model is the tiny network of [How to bound a black-box model](bound-a-black-box-model.md), and output 1 is unsafe from 2.3 on:

```python
import numpy as np

import n2v

W1 = np.array([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]])
W2 = np.array([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])


def model(x):
    """One input per row in, one output per row out."""
    return np.maximum(x @ W1.T, 0.0) @ W2.T


box = n2v.Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
unsafe = n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-2.3]))  # output 1 >= 2.3
certificate = n2v.clopper_pearson_verify(model, box, unsafe, n_samples=5000, beta=1e-6, tau=0.02, seed=0)

print("certified", certificate.certified)
print(certificate.get_guarantee_string())
print("an unsafe input:", certificate.counterexample)
```

```text
certified True
With confidence 1 - 1e-06, the violation probability is at most 1.16% (25 of 5000 draws violated)
an unsafe input: [ 0.96097064 -0.9077461 ]
```

n2v drew 5000 inputs uniformly from the box and counted the violations. `beta` is the probability that the certificate is wrong, and `tau` is the violation rate you tolerate. The property is certified when the bound is at most `tau`. `certified` being `False` is no proof that the property fails. It means that these draws do not support the claim.

## Use your own property and input distribution

The property can be any function that returns one flag per output, true for a violation. The inputs can come from any sampler. Here the input is a point with Gaussian noise, and a violation is a change of the largest output:

```python
x0 = np.array([0.5, 0.2])
label = model(x0[None]).argmax()
certificate = n2v.clopper_pearson_verify(
    model,
    lambda n, rng: x0 + rng.normal(0, 0.1, size=(n, 2)),
    lambda y: y.argmax(axis=1) != label,
    seed=0,
)
print(certificate.get_guarantee_string())
```

```text
With confidence 1 - 1e-06, the violation probability is at most 12.91% (81 of 1000 draws violated)
```

If you already have the outcomes, from an experiment for example, `n2v.probabilistic.certify_violations` turns a 0/1 vector or a count into the same certificate.

## Choose the number of draws

```python
from n2v.probabilistic import max_violations, min_samples

print("draws needed without a violation:", min_samples(tau=0.02, beta=1e-6))
print("violations allowed in 5000 draws:", max_violations(5000, beta=1e-6, tau=0.02))
```

```text
draws needed without a violation: 684
violations allowed in 5000 draws: 56
```

## Certify a box of outputs

[`n2v.clopper_pearson_reach`](#n2v.clopper_pearson_reach) builds a box from one set of draws and certifies it with a second one. The result is an [`n2v.ProbabilisticBox`](#n2v.ProbabilisticBox), as from the conformal method:

```python
pbox = n2v.clopper_pearson_reach(model, box, n_samples=8000, beta=1e-6, seed=0)
lower, upper = pbox.bounds()
print("lower", np.round(lower, 3), "upper", np.round(upper, 3))
print("coverage", round(pbox.coverage, 5), "confidence", round(pbox.confidence, 7))
```

```text
lower [-1.414 -1.47 ] upper [2.299 1.939]
coverage 0.98318 confidence 0.999999
```

The conformal method takes the coverage from you and widens the box. This method takes the confidence from you and reports the coverage that the box reached. `margin=0.1` widens the box by 10 percent of its width on each side, which raises the coverage. `n2v.reach(model, box, 'clopper_pearson')` runs the same computation on a PyTorch module.

## Certify a box with every draw

[`n2v.scenario_reach`](#n2v.scenario_reach) returns the smallest box around all samples and certifies it with the same samples, by the scenario approach. No draws are held out:

```python
pbox = n2v.scenario_reach(model, box, n_samples=9000, beta=1e-6, seed=0)
lower, upper = pbox.bounds()
print("lower", np.round(lower, 3), "upper", np.round(upper, 3))
print("coverage", round(pbox.coverage, 5), "confidence", round(pbox.confidence, 7))
```

```text
lower [-1.487 -1.497] upper [2.444 1.972]
coverage 0.99699 confidence 0.999999
```

Both methods called the model 9000 times here (the Clopper-Pearson method builds its box from 1000 draws by default). With few outputs the scenario approach certifies a higher coverage. Its bound grows with the number of outputs. With many outputs, or when a wider box is acceptable, use `n2v.clopper_pearson_reach` with a `margin`. `n2v.reach(model, box, 'scenario')` runs the same computation on a PyTorch module, and [`n2v.scenario_verify`](#n2v.scenario_verify) takes the arguments of `n2v.clopper_pearson_verify`.

## What the certificate needs

- **Independent draws from the distribution you care about.** The certificate says nothing about another distribution or about the worst input. For a statement about every input, see [How to verify a specification](../verification/verify-a-specification.md).
- **A box that is wide enough for the number type.** A box with fewer than 1024 numbers of the model's type along a side is refused. [A very narrow box](bound-a-black-box-model.md#variations) says what to do then.
- **A property fixed before the draws.** Do not choose the property, or the box, by looking at the draws that certify it.
- **An outcome that depends on its own draw alone.** A PyTorch module in training mode is refused. n2v also evaluates a few draws again one at a time, and stops with an error if an outcome changes with the batch.
- **One certificate per claim.** To certify $K$ properties together at level $\beta$, pass `beta / K` to each. The same holds for $K$ attempts with new seeds.

## Where to go next

- [`examples/CaseStudies`](https://github.com/sammsaski/n2v/tree/main/examples/CaseStudies) certifies a classifier, a speech detector, a depth network and a spiking network under noise.
- [The Clopper-Pearson bound](../../overview/probabilistic-reachability.md#the-clopper-pearson-bound) and [the scenario approach](../../overview/probabilistic-reachability.md#the-scenario-approach) explain why the bounds hold, and the first also how to bound a strict and a loose version of a property from one sample.
- [`n2v.clopper_pearson_verify`](#n2v.clopper_pearson_verify), [`n2v.ClopperPearsonConfig`](#n2v.ClopperPearsonConfig), [`n2v.clopper_pearson_reach`](#n2v.clopper_pearson_reach) and [`n2v.ClopperPearsonReachConfig`](#n2v.ClopperPearsonReachConfig)
- [`n2v.scenario_reach`](#n2v.scenario_reach) and [`n2v.scenario_verify`](#n2v.scenario_verify)
- `benchmarks/scenario/run.py` compares the two bounds. `benchmarks/clopper_pearson/run.py` checks the bound on random networks and compares the boxes with those of the conformal method.
