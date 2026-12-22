# How to handle a long run

Every control step passes the sets through the network once more, so they gain predicate variables and constraints. This guide keeps a run with many steps fast and its sets tight. The numbers come from the cruise control of [examples/control](https://github.com/sammsaski/n2v/blob/main/examples/control/cruise_control.py) over 50 steps, and `python benchmarks/nncs/run.py` measures them again.

| Settings | Time | Final range of the margin |
|---|---|---|
| the default | 6.1 s | 24.1 to 44.3 m |
| `max_variables=60` | 2.6 s | 20.6 to 47.2 m |
| zonotope prepass | 3.2 s | 23.9 to 45.3 m |
| quick estimates | 2.6 s | 23.9 to 45.8 m |

## Limit the variables

`max_variables` replaces a star that has more variables than the limit by a simpler star that holds it.

```python
result = system.verify(initial, unsafe, steps=70, max_variables=60)
```

The simpler star forgets part of how the states depend on each other, so the sets get wider. Choose the largest limit that is fast enough.

## Use a quicker range for the neurons

The approximate rule needs a range for the input of every ReLU. `NNCS` finds it with linear programs by default, because the loop feeds a loose set back into the network. A large network can need too many of them. Two settings of [`n2v.ReachConfig`](#n2v.ReachConfig) are quicker and looser.

```python
prepass = n2v.ReachConfig(method="approx", bounds_prepass="zonotope")
estimates = n2v.ReachConfig(method="approx")
result = system.verify(initial, unsafe, steps=50, config=prepass)
```

Try the zonotope prepass first. The estimates get worse as the sets gain variables, and after about 60 steps of the cruise control they are too wide to be of use. Over 70 steps the lower end of the margin is 14.4 m with the default and 10.3 m with the prepass.

## With the exact method

`method="exact"` splits a star at every ReLU that can switch, and the number of stars grows with the steps. On the cruise control 10 steps give 109 stars and take 11 seconds. `max_sets=N` merges the stars of a step into one when there are more than `N`. The result is then no longer exact, and `reach.exact` says so.

## Split the initial set

When the answer stays `UNKNOWN`, cut the initial set into smaller boxes and verify each. The property holds when all of them give `UNSAT`. The network behaves more like a linear function on a small box, so its approximation is tighter there.
