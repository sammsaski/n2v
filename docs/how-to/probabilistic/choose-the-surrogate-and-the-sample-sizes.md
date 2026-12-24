# How to choose the surrogate and the sample sizes

This guide sets the fields of [`n2v.ConformalReachConfig`](#n2v.ConformalReachConfig) and shows, in small runs on the [tiny network](../../getting-started/tutorial/step-1-load-a-network.md) of the tutorial, what each field trades.

## The fields

| Field | Default | What it sets |
|---|---|---|
| `m` | 8000 | The number of calibration samples. A larger `m` gives a higher confidence for the same coverage, at the cost of more calls of the model. |
| `ell` | `m - 1` | The rank of the threshold among the `m` scores, from 1 to `m`. A larger rank gives a larger threshold, so a wider box and a higher confidence. |
| `epsilon` | 0.001 | The miscoverage level, in $(0, 1)$. The coverage is $1 - \varepsilon$. It changes the statement, not the box. |
| `surrogate` | `'clipping_block'` | `'naive'` or `'clipping_block'`, the model of typical outputs that the box is built around |
| `training_samples` | `m // 2` | The number of samples the surrogate is fitted on |
| `scale_samples` | `m // 10` | The number of samples from which the clipping block takes the scale of the error in each output. The naive surrogate draws none. |
| `pca_components` | `None` | With a number below the output dimension, the outputs are reduced to that many principal directions before the surrogate is fitted |
| `batch_size` | 100 | The number of inputs per call of the model. It does not change the result. |
| `seed` | `None` | The seed of the sampling. It sets NumPy's global random state. `None` leaves that state as it is. |
| `verbose` | `False` | Log the progress of the run |

The model in the examples below is the tiny network written in NumPy. On the box $[-1, 1]^2$ its reachable set has output 1 in $[-1.5, 2.5]$ and output 2 in $[-1.5, 2.0]$, which the boxes below can be compared with.

```python
import numpy as np

import n2v
from n2v.probabilistic import compute_confidence

W1 = np.array([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]])
W2 = np.array([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])


def model(x):
    return np.maximum(x @ W1.T, 0.0) @ W2.T


box = n2v.Box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))


def run(f=model, **fields):
    """Run the conformal method with these fields and print what it gave."""
    pbox = n2v.conformal_reach(f, box, n2v.ConformalReachConfig(seed=0, **fields))
    lower, upper = pbox.bounds()
    print(f"{fields}: lower {np.round(lower, 3)}, upper {np.round(upper, 3)}, confidence {pbox.confidence:.4f}")
    return pbox
```

## Choose m from the coverage and the confidence

The confidence follows from `m`, `ell` and `epsilon` alone, before any run: $\delta_2 = 1 - \mathrm{betacdf}(1 - \varepsilon;\ \ell,\ m + 1 - \ell)$. `compute_confidence` evaluates it, and `n2v.ProbabilisticBox.compute_parameters` returns the smallest `m` that reaches a target coverage and confidence with $\ell = m - 1$:

```python
for m in (1000, 2000, 6636, 8000):
    print(f"m = {m}: confidence {compute_confidence(m, m - 1, 0.001):.4f} at coverage 0.999")

m, ell, epsilon = n2v.ProbabilisticBox.compute_parameters(0.999, 0.99)
print("coverage 0.999 with confidence 0.99 needs m =", m, "and ell =", ell)
```

```text
m = 1000: confidence 0.2642 at coverage 0.999
m = 2000: confidence 0.5941 at coverage 0.999
m = 6636: confidence 0.9900 at coverage 0.999
m = 8000: confidence 0.9970 at coverage 0.999
coverage 0.999 with confidence 0.99 needs m = 6636 and ell = 6635
```

## Epsilon changes the statement, not the box

The box depends on the samples, the surrogate and the rank `ell`. `epsilon` only names the coverage that the statement claims. The same run with two values gives the same box and two statements:

```python
run(surrogate="naive", m=1000, epsilon=0.001)
run(surrogate="naive", m=1000, epsilon=0.01)
```

```text
{'surrogate': 'naive', 'm': 1000, 'epsilon': 0.001}: lower [-1.67  -1.572], upper [2.384 1.938], confidence 0.2642
{'surrogate': 'naive', 'm': 1000, 'epsilon': 0.01}: lower [-1.67  -1.572], upper [2.384 1.938], confidence 0.9995
```

With 1000 samples, the claim "99.9 percent of the outputs" holds with confidence 0.26 only, and the weaker claim "99 percent" with confidence 0.9995. Fix the coverage you need first, then choose `m` for the confidence.

## Choose the surrogate

The `'naive'` surrogate is the mean of the training outputs. The box is that point widened by the threshold, so every output's deviation from the mean counts. The `'clipping_block'` surrogate is the convex hull of the training outputs. Each calibration output is scored by its distance to that hull, found by a linear program, and an output inside the hull scores 0. The box is the box of the training outputs, widened by the threshold.

```python
run(surrogate="naive", m=2000)
run(surrogate="clipping_block", m=2000, training_samples=100)
run(surrogate="clipping_block", m=2000, training_samples=300)
run(surrogate="clipping_block", m=2000, training_samples=1000)
```

```text
{'surrogate': 'naive', 'm': 2000}: lower [-1.722 -1.497], upper [2.411 1.953], confidence 0.5941
{'surrogate': 'clipping_block', 'm': 2000, 'training_samples': 100}: lower [-1.611 -1.851], upper [2.716 2.076], confidence 0.5941
{'surrogate': 'clipping_block', 'm': 2000, 'training_samples': 300}: lower [-1.455 -1.556], upper [2.462 2.015], confidence 0.5941
{'surrogate': 'clipping_block', 'm': 2000, 'training_samples': 1000}: lower [-1.454 -1.523], upper [2.44  1.982], confidence 0.5941
```

What the runs show:

- The naive surrogate costs almost nothing beyond the calls of the model. Its box can be wider than the reachable set on one side and stop short on another. Output 1 goes down to about $-1.72$, where the reachable set stops at $-1.5$, and up to about 2.41, where the reachable set reaches 2.5.
- The clipping block solves one linear program per calibration sample and per sample for the scales over all training outputs, in 4 worker processes, so its cost grows with `m` times `training_samples`. With few training samples the hull covers little, many outputs score above 0, and the box is wide. With more training samples the box is close to the reachable set.
- With the default fields (`m=8000`, 4000 training samples, the clipping block) a run solves 8800 linear programs, each over 4000 weights. Set `training_samples` explicitly for a cheaper run.
- For the naive surrogate, the training samples give the mean and enter the scale of each entry, which is the largest deviation of that entry over the training outputs. With few of them the scales fit the entries less well, and the box is wider. They cost only calls of the model.

## Choose the rank

A smaller `ell` takes a smaller score as the threshold, which gives a smaller box and a lower confidence:

```python
for ell in (7999, 7995, 7990):
    run(surrogate="naive", m=8000, ell=ell)
```

```text
{'surrogate': 'naive', 'm': 8000, 'ell': 7999}: lower [-1.77  -1.572], upper [2.439 1.968], confidence 0.9970
{'surrogate': 'naive', 'm': 8000, 'ell': 7995}: lower [-1.745 -1.55 ], upper [2.413 1.947], confidence 0.8089
{'surrogate': 'naive', 'm': 8000, 'ell': 7990}: lower [-1.728 -1.536], upper [2.396 1.932], confidence 0.1840
```

The default $\ell = m - 1$ is the second largest score.

## Reduce many outputs

With `pca_components`, the outputs are reduced to that many principal directions before the surrogate is fitted, and the box is mapped back to all outputs. The errors of the calibration outputs are taken in the full output space, so the part of an output outside the principal directions still counts. For the clipping block this makes each linear program smaller. The model below has 100 outputs that lie in a space of three directions:

```python
rng = np.random.default_rng(0)
A = rng.normal(size=(100, 3))


def wide_model(x):
    return np.maximum(x @ W1.T, 0.0) @ A.T


for components in (None, 3):
    pbox = n2v.conformal_reach(wide_model, box, n2v.ConformalReachConfig(
        m=500, training_samples=200, pca_components=components, seed=0))
    lower, upper = pbox.bounds()
    print(f"pca_components={components}: mean width {np.mean(upper - lower):.3f}")
```

```text
pca_components=None: mean width 3.097
pca_components=3: mean width 5.499
```

Here the reduction made each linear program smaller and the box wider. The box of the reduced outputs is mapped back to the 100 outputs by interval arithmetic, which encloses the mapped box in a larger one. Use the reduction when the clipping block is too slow on a model with many outputs.

To check a box, measure the share of fresh outputs that it holds, as [How to bound a black-box model](bound-a-black-box-model.md#check-the-coverage-with-fresh-samples) does. The example script `examples/probabilistic/surrogates_and_pca.py` measures it on a network with 100 outputs, with `m=1000` and `epsilon=0.01`. In one run, the box of the naive surrogate held 0.9984 of 20000 fresh outputs, above its stated coverage of 0.99, and the boxes of the clipping block held all of them.

## Where to go next

- [How to bound a black-box model](bound-a-black-box-model.md)
- [Probabilistic reachability](../../overview/probabilistic-reachability.md) in the theory section, which derives the threshold and the confidence
- [`n2v.ConformalReachConfig`](#n2v.ConformalReachConfig), [`n2v.ProbabilisticBox`](#n2v.ProbabilisticBox), and the fields of `ConformalReachConfig` in [Settings](../../reference/settings.md)
- The example script `examples/probabilistic/surrogates_and_pca.py`, listed in [Example scripts](../examples.md)
