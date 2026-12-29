"""A linear image operation applied to every basis column of an image set.
Used by the rules of the convolution, the transposed convolution and the
average pool, and by the bound precomputation (the kernel area)."""

from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from n2v._budget import check_time


# Rough cap, in bytes, on the float64 temporaries of one batch of basis
# columns in map_basis_columns (the batch's input copy, the op's internal
# scratch and its output), so they stay small next to V itself.
_COLUMN_BATCH_BYTES = 1 << 28


def kernel_area(layer: nn.Module) -> int:
    """kh * kw of a conv, conv-transpose or pooling layer."""
    k = layer.kernel_size
    if isinstance(k, (tuple, list)):
        return int(np.prod(k))
    return int(k) ** 2


def map_basis_columns(op: Callable[[torch.Tensor], torch.Tensor],
                      V: np.ndarray, scratch_factor: int = 1) -> np.ndarray:
    """Apply a linear torch image op to every basis column of a 4D V.

    ``V`` has the ImageStar layout (H, W, C, n): column ``V[..., j]`` is one
    image. ``op`` maps a float64 (k, C, H, W) batch to (k, C', H', W') and
    must be linear (no bias; callers add the bias to the center column).
    Returns the float64 (H', W', C', n) result.

    The op runs in float64. Rounding the center or the generators to
    float32 would move the set by about one float32 ulp of their magnitude
    (relative 6e-8), far more than the float64-level outward slack the
    downstream bounds and emptiness checks allow, so the output set could
    miss real outputs. A float64 convolution on the CPU unfolds its input
    (``scratch_factor`` times the larger of a column's input and output, the
    kernel area for a convolution), so the columns go through in batches
    written into one preallocated output: the extra memory is one batch,
    not full-size copies of V and of the result.
    """
    V = np.asarray(V, dtype=np.float64)
    h, w, c, n = V.shape
    with torch.no_grad():
        out_chw = tuple(op(torch.zeros((0, c, h, w), dtype=torch.float64)).shape[1:])
        c_out, h_out, w_out = out_chw
        out = np.empty((h_out, w_out, c_out, n), dtype=np.float64)
        in_elems, out_elems = h * w * c, h_out * w_out * c_out
        col_bytes = 8 * (in_elems + out_elems
                         + max(int(scratch_factor), 1) * max(in_elems, out_elems))
        batch = max(1, _COLUMN_BATCH_BYTES // max(col_bytes, 1))
        for start in range(0, n, batch):
            check_time()
            stop = min(n, start + batch)
            x = torch.from_numpy(np.ascontiguousarray(
                V[:, :, :, start:stop].transpose(3, 2, 0, 1)))
            out[:, :, :, start:stop] = op(x).permute(2, 3, 1, 0).numpy()
    return out
