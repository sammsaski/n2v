"""Outputs of a model for samples, computed in batches of one size.

In floating point the output for an input depends on the size of the batch it is
computed in: a GPU picks another kernel for another size, and the results differ by
about 1e-5. On a very small input box the outputs vary no more than that. Training,
calibration and test outputs are then comparable only if they come from batches of
the same size.
"""

from typing import Callable, Union

import numpy as np
import torch
import torch.nn as nn

BATCH_SIZE = 1000


def forward_in_equal_batches(
    model: Union[Callable[[np.ndarray], np.ndarray], nn.Module],
    x: torch.Tensor,
    *,
    numpy_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """The outputs of ``model`` for the rows of ``x``, in their order.

    Every call of the model gets ``BATCH_SIZE`` rows. The last batch is filled up
    with copies of the last row, and their outputs are dropped.

    Args:
        model: A PyTorch module, which runs on its own device, or a function from a
            NumPy array to a NumPy array.
        x: The samples, one per row.
        numpy_dtype: The number type of the result for a function.

    Returns:
        One row per sample: on the device of a module, or in ``numpy_dtype`` on the CPU
        for a function. The rows share no memory with an array of the model.
    """
    n = len(x)
    missing = -n % BATCH_SIZE
    if missing:
        x = torch.cat([x, x[-1:].expand(missing, *x.shape[1:])])
    if isinstance(model, nn.Module):
        x = x.to(_device(model))
        with torch.no_grad():
            outputs = [model(batch.clone()).clone() for batch in x.split(BATCH_SIZE)]
    else:
        outputs = [torch.tensor(model(batch.detach().cpu().numpy().copy()), dtype=numpy_dtype)
                   for batch in x.split(BATCH_SIZE)]
    return torch.cat(outputs)[:n]


def _device(model: nn.Module) -> torch.device:
    """The device of the first parameter or buffer; the CPU for a module without any."""
    for tensors in (model.parameters(), model.buffers()):
        for tensor in tensors:
            return tensor.device
    return torch.device('cpu')
