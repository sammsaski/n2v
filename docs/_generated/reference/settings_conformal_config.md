| Field | Default | Values | Meaning |
|---|---|---|---|
| `surrogate` | `'clipping_block'` | `'clipping_block'`, `'naive'` | The surrogate that the scores of the calibration outputs are measured against: 'clipping_block' projects each output onto the convex hull of the training outputs, 'naive' takes the mean of the training outputs. |
| `m` | `8000` | an integer of at least 1 | The number of calibration samples. |
| `ell` | `None` | `None`, or an integer in [1, m] | The rank of the score that is the threshold. `None` is `m - 1`. |
| `epsilon` | `0.001` | a number in (0, 1) | The share of the outputs that the box may miss: the coverage is `1 - epsilon`. |
| `training_samples` | `None` | `None`, or an integer of at least 1 | The samples that fit the surrogate. `None` is `m // 2`. |
| `scale_samples` | `None` | `None`, or an integer of at least 1 | The samples from which the clipping block takes the scale of the error in each output, apart from the training and the calibration samples. `None` is `m // 10`, at least 1. The naive surrogate draws none. |
| `pca_components` | `None` | `None`, or an integer of at least 1 | Fit the surrogate on this many principal components of the outputs. `None` uses all outputs. |
| `batch_size` | `100` | an integer of at least 1 | The samples of one forward pass. |
| `seed` | `None` | `None`, or an integer | With an integer, the global NumPy random state is seeded with it before sampling. `None` leaves that state as it is. |
| `verbose` | `False` | `True`, `False` | Write the steps of the run to the Python logger of n2v (levels DEBUG and INFO). |
| `dtype` | `None` | `None`, `'float16'`, `'float32'`, `'float64'` | The number type of the inputs that a function receives. `None` stands for float32. A PyTorch module always receives its own type. A box that is too narrow for the type is refused. |
