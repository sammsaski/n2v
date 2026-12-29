| Field | Default | Values | Meaning |
|---|---|---|---|
| `method` | `'random+apgd'` | a name of the method table | The attacks of the search, run in order up to the first counterexample. |
| `n_samples` | `500` | an integer of at least 0 | The uniform draws of the attack 'random'. With 0 it draws nothing. |
| `n_restarts` | `10` | an integer of at least 0 | The starting points of 'pgd' and of 'apgd'. |
| `n_steps` | `50` | an integer of at least 0 | The steps of 'pgd' and of 'apgd' from each starting point. |
| `step_size` | `None` | `None`, or a positive number | The step of 'pgd' and the first step of 'apgd', one number for every input. `None` is 1 percent ('pgd') or 5 percent ('apgd') of each side of the box. |
| `n_iters` | `8000` | an integer of at least 0 | The most model evaluations of 'square'. |
| `batch` | `256` | an integer of at least 1 | The candidates of one forward pass of 'square'. |
| `p_init` | `0.3` | a number in (0, 1] | The share of the inputs that a candidate of 'square' changes at first. The share shrinks as the search goes on. |
