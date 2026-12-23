| Setting | Default | Changed by | Meaning |
|---|---|---|---|
| `parallel_lp` | `False` | `n2v.set_parallel(True)` sets it, `set_parallel(False)` and `set_parallel('auto')` clear it | Solve the LPs of every range query of a set on threads, whatever the number of dimensions. |
| `n_workers` | `4` | `n2v.set_parallel(..., n_workers=k)` | The size of the thread pool of a range query, at most 2 below 10 dimensions and at most 4 below 20. Also the most processes of the pool of the exact ReLU rule on stars, at most one per star, when `parallel_lp` is on and the run has no ReachConfig. |
| `auto_parallel` | `True` | `n2v.set_parallel('auto')` sets it, `set_parallel(False)` clears it | With `parallel_lp` off: solve the LPs of a range query on threads when the query is over at least `parallel_threshold` dimensions. |
| `parallel_threshold` | `10` | `n2v.set_parallel(..., threshold=k)` | The number of dimensions from which `auto_parallel` uses threads. |
| `lp_solver` | `'highs'` | `n2v.set_lp_solver(name)` | The solver of every LP whose run names no solver. A name is checked when it is set: an unknown name and a solver that is not installed are refused there. |
