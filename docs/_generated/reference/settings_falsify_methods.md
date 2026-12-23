| Method | What runs |
|---|---|
| `'random'` | draws `n_samples` uniform points of the box |
| `'pgd'` | projected gradient descent on the margin of the unsafe region, from `n_restarts` uniform starting points, `n_steps` steps each |
| `'apgd'` | projected gradient descent whose step halves when the margin stops improving (Auto-PGD) |
| `'square'` | a random search without gradients: each candidate sets a random share of the inputs to the ends of the box or to uniform values inside it, and each improvement is kept (adapted from the Square Attack) |
| `'strong'` | 'random', then 'apgd', then 'square' |
| `'random+pgd'` | 'random', then 'pgd' |
| `'random+pgd+apgd'` | 'random', then 'pgd', then 'apgd' |
| `'random+square'` | 'random', then 'square' |
| `'random+apgd'` | 'random', then 'apgd' |
