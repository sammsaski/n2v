# How to choose an LP solver

n2v solves [linear programs](../../reference/glossary.md#linear-program) to bound sets and to test whether a set is empty. This guide names the solver for a whole process, for a block of code or for one run, and shows what the choice changes.

## Name the solver

A solver is named by a string. [`n2v.set_lp_solver`](#n2v.set_lp_solver) sets it for the process, [`n2v.config_context`](#n2v.config_context) for a `with` block, and [`n2v.get_config`](#n2v.get_config) reads it:

```python
import time

import numpy as np
import torch
import torch.nn as nn

import n2v

print(n2v.get_config()["lp_solver"])

n2v.set_lp_solver("highs-ds")
print(n2v.get_config()["lp_solver"])
n2v.set_lp_solver("highs")

with n2v.config_context(lp_solver="highs-ipm"):
    print(n2v.get_config()["lp_solver"])
print(n2v.get_config()["lp_solver"])
```

```text
highs
highs-ds
highs-ipm
highs
```

The default is `'highs'`. When the `with` block ends, the settings are what they were when it began, also after an exception. One run takes its own solver with `n2v.ReachConfig(method=..., lp_solver=...)`, and one query of bounds with `result.bounds(lp_solver=...)`. `None`, the default of both, stands for the solver of the settings.

## Compare the solvers on one run

The run below computes the exact reachable set of a small network with two ReLU layers and fixed random weights, under four solvers:

```python
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
input_set = n2v.Star.from_bounds(-np.ones(3), np.ones(3))

for solver in ("highs", "highs-ds", "highs-ipm", "CLARABEL"):
    with n2v.config_context(lp_solver=solver):
        started = time.perf_counter()
        result = n2v.reach(model, input_set, "exact")
        seconds = time.perf_counter() - started
        upper = result.bounds()[1]
    print(f"{solver:9s}  {seconds:5.2f} s  {len(result)} stars  output upper bounds {np.round(upper, 4)}")
```

```text
highs       0.59 s  107 stars  output upper bounds [0.1926 0.0948]
highs-ds    1.44 s  107 stars  output upper bounds [0.1926 0.0948]
highs-ipm   1.62 s  107 stars  output upper bounds [0.1926 0.0948]
CLARABEL    0.58 s  107 stars  output upper bounds [0.1926 0.0948]
```

All four give the same number of stars and the same bounds. The default was the fastest on this run, on one machine. With `'CLARABEL'` n2v also logs, once per solver, the notice `bounds are computed with HiGHS and not with CLARABEL: a bound is proven from the solver's row multipliers, which the CVXPY route does not return`.

## Why it works this way

- `'highs'` calls the HiGHS solver directly through its Python interface `highspy`, an optional dependency of n2v, and through `scipy.optimize.linprog` where `highspy` is not installed. `'highs-ds'` and `'highs-ipm'` fix the dual simplex or the interior point method of HiGHS and always run through `scipy.optimize.linprog`.
- A linear program whose optimum is used as a bound runs on HiGHS whatever solver is named. Such programs give the range of an entry of a set, the side of a ReLU neuron and the box of a relaxation. Its optimum is moved outward to a bound that the solver's multipliers prove, and then by a small margin sized for HiGHS, so that rounding cannot cut off a reachable output. A HiGHS variant that you name is kept for these programs. A CVXPY solver is replaced by `'highs'`, which is why the times of `'highs'` and `'CLARABEL'` agree above.
- The named solver runs the other linear programs, such as the test whether the intersection of a set with the unsafe region is empty. A report of emptiness from any solver is confirmed with HiGHS before a set counts as empty.
- The conformal method's `'clipping_block'` surrogate solves its programs with HiGHS through `scipy.optimize.linprog` and reads no setting.

Keep `'highs'` unless you have a reason to change it, such as comparing solvers.

## The names

| Name | Solver |
|---|---|
| `'highs'` | HiGHS, which chooses its method (the default) |
| `'highs-ds'` | HiGHS, dual simplex |
| `'highs-ipm'` | HiGHS, interior point method |
| `'CLARABEL'`, `'SCS'`, `'ECOS'`, `'OSQP'`, `'GUROBI'`, `'MOSEK'`, `'CBC'`, `'GLPK'`, `'GLPK_MI'`, `'CPLEX'`, `'COPT'`, `'XPRESS'`, `'PIQP'`, `'PROXQP'`, `'SCIP'`, `'NAG'`, `'CUOPT'`, `'DAQP'`, `'SDPA'` | The solver of that name through CVXPY |

A name is spelled exactly as listed, and another spelling is refused with the list of names:

```python
try:
    n2v.set_lp_solver("clarabel")
except ValueError as refusal:
    print(refusal)
```

```text
Unknown LP solver: 'clarabel'. Valid names: highs, highs-ds, highs-ipm, CLARABEL, SCS, ECOS, OSQP, GUROBI, MOSEK, CBC, GLPK, GLPK_MI, CPLEX, COPT, XPRESS, PIQP, PROXQP, SCIP, NAG, CUOPT, DAQP, SDPA
```

A CVXPY solver needs its own Python package. A solver whose package is not installed is refused when it is set, with the name of the package and the solvers that are installed. `cvxpy.installed_solvers()` lists what CVXPY finds. Commercial solvers among them, such as GUROBI, MOSEK and CPLEX, also need a license. n2v does not ship them.

## Where to go next

- [How to run in parallel](run-in-parallel.md)
- [Settings](../../reference/settings.md), which lists every setting with its default
- [`n2v.set_lp_solver`](#n2v.set_lp_solver), [`n2v.config_context`](#n2v.config_context), [`n2v.get_config`](#n2v.get_config)
- [Set representations](../../overview/set-representations.md) in the theory section, on how bounds of a star come from linear programs
