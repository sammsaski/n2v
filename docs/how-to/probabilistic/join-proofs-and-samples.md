# How to join proofs and samples

This guide bounds the share of a population of inputs that can be broken, with [`n2v.verify_samples`](#n2v.verify_samples). A proof covers every change of one input. A sample covers a whole population, but only the inputs as they were drawn. Together they answer a question that neither answers alone: for how many inputs of this kind does a small change flip the decision?

## Verify a random sample

The network has two inputs and two outputs, and its decision is the larger output. An input is broken when a change of at most 0.2 per entry flips the decision:

```python
import numpy as np
import torch

import n2v

torch.manual_seed(3)
net = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.ReLU(), torch.nn.Linear(16, 2)).double().eval()


def case(x):
    """The network and the property of one draw."""
    label = int(net(torch.from_numpy(x)).argmax())
    other = 1 - label
    row = np.zeros(2)
    row[label], row[other] = 1.0, -1.0
    flipped = n2v.HalfSpace(row, [0.0])        # y[label] <= y[other]
    return net, n2v.Spec.from_box(x - 0.2, x + 0.2, flipped)


draws = np.random.default_rng(0).normal(size=(100, 2))
result = n2v.verify_samples(draws, case, beta=0.001)
print(result)
```

```text
With confidence 1 - 0.001, between 15.58% and 49.81% of the population can be broken (67 of 100 draws proved, 29 broken, 4 open)
  4 open: no method decided. falsify: no counterexample in 1 of 1 regions, approx: 1 of 1 regions not proved
```

A draw with a proof cannot be broken, and a draw with a counterexample can. A draw that n2v leaves open could be either, so it widens the range. `result.lower` and `result.upper` are the two ends, and `result.draws` has the verdict, the reason and the `VerifyResult` of every draw.

`timeout` limits the seconds for each draw. A draw whose time is over counts as open, so the two ends stay valid with any limit. A larger limit leaves fewer draws open.

## Use verdicts that you already have

Long proofs often run in several processes with a time limit. `n2v.probabilistic.certify_verdicts` takes the verdicts:

```python
from n2v.probabilistic import certify_verdicts

print(certify_verdicts(["UNSAT"] * 219 + ["SAT"] * 7 + ["UNKNOWN"] * 14, beta=0.001))
```

```text
With confidence 1 - 0.001, between 0.56% and 16.29% of the population can be broken (219 of 240 draws proved, 7 broken, 14 open)
```

A timeout, a full memory and an error are `"UNKNOWN"`. Do not leave these draws out. They are often the hard ones, and without them the range would be wrong.

## What the range needs

- **Independent draws from the population you care about.** From a data set, draw with replacement, for example with `rng.integers(len(data), size=200)`. The range says nothing about inputs from another source.
- **A number of draws that you fix first.** Do not add draws because the range is not what you hoped for.
- **Proofs and counterexamples about the same function.** A proof holds in exact arithmetic, and the network computes with rounding. `verify_samples` therefore counts a counterexample only if n2v proves that the output at this one input is unsafe in exact arithmetic too. If you pass verdicts yourself, count a counterexample only if it misses the edge of the unsafe set by more than the rounding error.

## Where to go next

- [How to certify a property from samples](certify-a-property-from-samples.md) bounds how often the inputs themselves violate a property, without changes and without proofs.
- [How to verify a specification](../verification/verify-a-specification.md) decides the property of one input.
