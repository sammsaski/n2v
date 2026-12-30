# Upgrading from the July 2026 version

The version that ran in VNN-COMP 2026 (July 2026) had several names for the same question. Since December 2026 each question has one name, and it is the same for every set type. The old names were removed, so old code that uses them stops with an error.

## Changes that give no error

The same calls, run in both versions, showed these differences. The list may not be complete.

- `Star.sample(100)` and `Box.sample(100)` returned one point per column. They return one point per row now, as the other sets always did.
- `contains` of a star accepted points up to about 1e-9 outside the set, and `contains` of a hexatope or an octatope points up to 1e-7 outside. No set does that now. `tol=` gives the tolerance.
- `contains` answers with an array for points given as rows, also for a single row. For a vector it answers with one `bool`, as before.

`n2v.verify` came after the July version, and its defaults changed once:

- Without `methods` it runs the search, `'split'`, `'backward'` and `'approx'`. At first it ran only the search and `'approx'`. The new default decides more questions, and some calls take longer before they end with `UNKNOWN`. `methods=("falsify", "approx")` gives the old order.
- The search uses the attacks `'strong'` (random samples, APGD, then Square) instead of `'random+pgd'`. `n2v.FalsifyConfig(method="random+pgd")` gives the old search.

## Sets

| Before | Now |
|---|---|
| `s.get_ranges()`, `s.get_bounds()` | `s.bounds()` as `(lower, upper)`: the range of each entry, moved outward by a small margin (about 1e-7) so that rounding cannot make it too small |
| `s.get_range(i)`, `s.get_min(i)`, `s.get_max(i)` | `s.bounds()`, then entry `i` |
| `s.estimate_ranges()`, `s.estimate_range(i)` | `s.estimate_bounds()`, faster and wider, without linear programs |
| `s.get_box()` | `Box(*s.bounds())` |
| `s.is_empty_set()` | `s.is_empty()`. `True` is proved. `False` can also mean that no proof was found |
| `s.contains(x)` for one point | `s.contains(points)`, one point per row and one answer per point. A single point still works |
| `s.sample(100)`, one point per **column** | `s.sample(100, seed=0)`, one point per **row** |
| `ImageStar.from_bounds(lb, ub, height, width, channels)` | `ImageStar.from_bounds(lb, ub, shape=(height, width, channels))` |
| `hexatope.get_ranges('lp')` | `hexatope.bounds()`, and `lp_solver=` chooses the solver |

## Reach sets and verdicts

| Before | Now |
|---|---|
| `net.reach(s, method='approx', relax_factor=0.5)` | `net.reach(s, method='approx', relax_method='area', relax_factor=0.5)`. A factor alone is refused, because it has no effect without a method |
| Reach set, then a comparison of ranges by hand | `n2v.verify(model, spec)`, which also searches a counterexample and says what the answer rests on |
| `LPSolver.HIGHS` and the other members of `LPSolver` and `Backend` | the name as text, for example `n2v.set_lp_solver('highs')` |
| `n2v.config` as an object with settings | `n2v.get_config()`, and `n2v.config_context(...)` for settings that hold inside a `with` block |

## Models

n2v traces the `forward` function of a model. A layer that is made inside `forward`, such as `nn.ReLU()(x)`, is refused with an error that names it. Use a function (`torch.relu(x)`) or a layer that belongs to the model.

A model with a Dropout or a BatchNorm layer in training mode is refused everywhere. Before, `falsify` switched the model to inference mode by itself and left it there. Call `model.eval()` first.

A model whose trace is another function is refused too: one that asks for the type of its input in `forward`, one that computes with random numbers or counts its calls, and one with a hook on a layer. Before, such a model could get a proof about the function in the trace.
