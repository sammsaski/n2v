# How to run in parallel

n2v runs work in parallel at two places. The exact rule of a ReLU layer sends the stars that reach the layer to worker processes, and a query of the bounds of a star solves its linear programs on threads. This guide turns on each one and measures what it saves.

## Exact reachability in worker processes

The network below has two ReLU layers and fixed random weights. The exact method splits its input box into 529 stars.

```python
import time

import numpy as np
import torch
import torch.nn as nn

import n2v

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(3, 12), nn.ReLU(), nn.Linear(12, 12), nn.ReLU(), nn.Linear(12, 2)).eval()
input_set = n2v.Star.from_bounds(-np.ones(3), np.ones(3))

for config in (n2v.ReachConfig(method="exact"), n2v.ReachConfig(method="exact", parallel=True, n_workers=4)):
    started = time.perf_counter()
    result = n2v.reach(model, input_set, "exact", config=config)
    print(f"parallel={config.parallel}, n_workers={config.n_workers}: "
          f"{time.perf_counter() - started:.2f} s, {len(result)} stars")
print(result.record)
```

```text
parallel=False, n_workers=1: 4.21 s, 529 stars
parallel=True, n_workers=4: 1.54 s, 529 stars
reach: method 'exact'; input Star, 3 dimensions, bounds [-1, -1, -1] to [1, 1, 1]; run precision float64; weights float32
  ref       rule               sets in  sets out  seconds
  Linear_1  linear_star_exact        1         1    0.001
  ReLU_2    relu_star_exact          1       112    0.455
  Linear_3  linear_star_exact      112       112    0.006
  ReLU_4    relu_star_exact        112       529    1.049
  Linear_5  linear_star_exact      529       529    0.023
result: 529 Stars, exact
```

With `parallel=True` the exact ReLU rule hands each star that reaches the layer to a pool of `n_workers` processes, at most one process per star. The record is that of the second run. Its first ReLU layer receives one star and runs it alone. The second receives 112 stars and runs them in 4 processes, which brought the whole run from 4.2 to 1.5 seconds on one machine. The result is the same 529 stars, with the pieces of each star in the order of the stars.

The processes are started by `fork`. Each worker receives its star and the LP solver as plain values, and reads no setting of n2v.

## Which setting applies

The same switch exists as a setting of the process and as two fields of [`n2v.ReachConfig`](#n2v.ReachConfig). Which one a run reads depends on how it is started:

| How the exact method is started | What decides whether stars go to worker processes |
|---|---|
| `n2v.reach(model, input_set, "exact")` without a config | The settings. `n2v.set_parallel(True, n_workers=4)` turns it on for the process |
| `n2v.reach(model, input_set, "exact", config=n2v.ReachConfig(...))` | The fields `parallel` and `n_workers` of the config, with the defaults `False` and 1. The settings are not read. |
| The stage `'exact'` of `n2v.verify` | A `ReachConfig(method="exact")` with its defaults, so no worker processes. Pass `n2v.ReachConfig(method="exact", parallel=True, n_workers=4)` as the stage instead. |

The specification below calls output 1 unsafe where it is at least 0. The search and the approximate method leave it open, and an exact stage with worker processes proves it. (The stage `'split'`, which the default runs, proves it as well.)

```python
spec = n2v.Spec.from_box(-np.ones(3), np.ones(3), n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([0.0])))
exact_in_parallel = n2v.ReachConfig(method="exact", parallel=True, n_workers=4)
print(n2v.verify(model, spec, methods=("falsify", "approx", exact_in_parallel)))
```

```text
UNSAT: exact: every region proved (1) (2.20 s)
  falsify  UNKNOWN         0.30 s  no counterexample in 1 of 1 regions
  approx   UNKNOWN         0.01 s  1 of 1 regions not proved
  exact    UNSAT           1.89 s  every region proved (1)
```

A `ReachConfig` passed to `n2v.reach` names the method twice, as the argument and as its field `method`, and the two must agree. `n2v.reach(model, input_set, "approx", config=n2v.ReachConfig(parallel=True))` is refused, because the field `method` defaults to `'exact'`.

## Bounds on threads

A query of the bounds of a star solves two linear programs per entry. With the settings of [`n2v.set_parallel`](#n2v.set_parallel) these programs run on threads:

- `n2v.set_parallel("auto", threshold=10)`: on threads for a star of at least `threshold` entries. This is how n2v starts, with the threshold 10.
- `n2v.set_parallel(True)`: always on threads. `n2v.set_parallel(False)`: never.
- `n_workers` is the number of threads (4 at the start), at most 2 for a star of fewer than 10 entries and at most 4 for fewer than 20.

The star below is the approximate reachable set of a network with 50 outputs, and its bounds take 100 linear programs:

```python
torch.manual_seed(0)
wide = nn.Sequential(nn.Linear(10, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU(), nn.Linear(100, 50)).eval()
approx = n2v.reach(wide, n2v.Star.from_bounds(-np.ones(10), np.ones(10)), "approx")

for enabled, workers in ((False, 4), (True, 4), (True, 8)):
    n2v.set_parallel(enabled, n_workers=workers)
    started = time.perf_counter()
    approx.bounds()
    print(f"set_parallel({enabled}, n_workers={workers}): {time.perf_counter() - started:.2f} s")

n2v.set_parallel("auto", n_workers=4)
print(n2v.get_config())
```

```text
set_parallel(False, n_workers=4): 2.51 s
set_parallel(True, n_workers=4): 0.69 s
set_parallel(True, n_workers=8): 0.40 s
{'parallel_lp': False, 'n_workers': 4, 'auto_parallel': True, 'parallel_threshold': 10, 'lp_solver': 'highs'}
```

The last line shows the settings back at their start values. [`n2v.config_context`](#n2v.config_context) changes settings for a `with` block only, with the keys of `n2v.get_config()`: `with n2v.config_context(parallel_lp=True, n_workers=8):`.

## Variations

**The conformal method.** Its `'clipping_block'` surrogate solves its linear programs in 4 worker processes, one per calibration sample, and with `pca_components` set also one per training sample. No setting and no field of `ConformalReachConfig` changes that number.

**Worker processes and settings.** The settings belong to the process that sets them. A worker process that n2v starts receives what it needs as plain values and does not read them.

## Where to go next

- [How to choose an LP solver](choose-an-lp-solver.md)
- [Settings](../../reference/settings.md), which lists every setting and every field of `ReachConfig` with its default
- [`n2v.set_parallel`](#n2v.set_parallel), [`n2v.config_context`](#n2v.config_context), [`n2v.ReachConfig`](#n2v.ReachConfig)
- [How to read the record of a run](../reachability/read-the-record-of-a-run.md), for the time of each layer
