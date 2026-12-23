| Field | Default | Values | Meaning |
|---|---|---|---|
| `method` | `'exact'` | `'exact'`, `'approx'` | The method of every layer that `layer_methods` does not name. It must equal the method argument of `n2v.reach`. |
| `lp_solver` | `None` | `None` or a name of the LP solver table | The solver of the LPs of this run. `None` stands for the setting `lp_solver` of the process. |
| `verbose` | `None` | `None`, or any value | With a true value, such as `'display'`, the walk and the rules that split write their progress to the Python logger of n2v (levels DEBUG and INFO). `None`, `False` and other false values write nothing. Nothing is printed unless logging is configured. |
| `parallel` | `False` | `True`, `False` | Map the stars of the exact ReLU rule on a pool of processes, at most `n_workers` and at most one per star. A pool is started only when that number is above 1. |
| `n_workers` | `1` | an integer of at least 1 | The most processes of that pool. |
| `relax_factor` | `None` | `None`, or a number in (0, 1] | With `relax_method` 'range', 'area' or 'bound': the share of the crossing neurons that are relaxed without an LP. Required there and refused with 'standard'. |
| `relax_method` | `'standard'` | `'standard'`, `'range'`, `'area'`, `'bound'` | How the approximate ReLU rule of a star bounds the neurons whose input range crosses 0: 'standard' from the interval estimate alone, the other three with LP bounds for a share of them, ranked by that measure. |
| `solver` | `None` | `None`, `'lp'` | How the ReLU rule of a Hexatope or an Octatope decides the side of a neuron: `None` by the interval estimate, `'lp'` by an LP per neuron. Another value is refused when the rule runs. |
| `layer_methods` | `{}` | a dict from a layer reference or a layer type to `'exact'` or `'approx'` | The method of single layers where it differs from `method`. A reference (ReLU_2) wins over a type (ReLU). A type that the network does not hold does nothing. |
| `bounds_prepass` | `'none'` | `'none'`, `'interval'`, `'zonotope'` | A pass before the run that bounds the input of every ReLU and LeakyReLU, by interval arithmetic or by a zonotope reach. The star rules of the two layers solve no LP for a neuron whose side these bounds decide. |
