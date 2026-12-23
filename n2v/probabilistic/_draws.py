"""Uniform draws from a box, as numbers of the type the model computes in.

A model sees a draw only after it is rounded to its number type. On a side of the
box that holds few numbers of that type, the rounded draws bunch up on a few
points or leave the box, and a certificate would describe another input region.
Such a box is refused, and every draw is kept inside the box.
"""

from typing import Callable, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from n2v.sets.box import Box
from n2v.utils.model_preprocessing import model_number_type

MIN_NUMBERS_PER_SIDE = 1024
_TYPES = ('float16', 'float32', 'float64')


def check_dtype(dtype, owner: str) -> None:
    """Refuses a ``dtype`` option that is neither None nor a NumPy floating type."""
    if dtype is None:
        return
    try:
        known = np.dtype(dtype).name in _TYPES
    except TypeError:
        known = False
    if not known:
        raise ValueError(f"{owner}.dtype must be one of {', '.join(map(repr, _TYPES))} or None, got {dtype!r}")


def draw_type(model: Union[Callable, nn.Module], dtype=None) -> np.dtype:
    """The type of the draws: that of a module, or ``dtype`` for a function
    (float32 when it is None)."""
    if not isinstance(model, nn.Module):
        return np.dtype(np.float32 if dtype is None else dtype)
    own = torch.empty(0, dtype=model_number_type(model)).numpy().dtype
    if dtype is not None and np.dtype(dtype) != own:
        raise ValueError(f"a PyTorch module receives its inputs in its own number type, here {own}, so "
                         f"dtype={np.dtype(dtype).name!r} does not apply; convert the model instead, "
                         f"e.g. with model.double()")
    return own


def inner_bounds(box: Box, dtype) -> Tuple[np.ndarray, np.ndarray]:
    """The smallest and the largest number of type ``dtype`` in each side of the box.

    A side that is a single point gives the number nearest to it.

    Raises:
        ValueError: A side that is not a point holds fewer than
            ``MIN_NUMBERS_PER_SIDE`` numbers of the type.
    """
    lb, ub = (np.asarray(b, dtype=np.float64).reshape(-1) for b in (box.lb, box.ub))
    dtype = np.dtype(dtype)
    low, high = lb.astype(dtype), ub.astype(dtype)
    wide = ub > lb
    # the numbers are spaced widest at the end of the side farther from zero
    spacing = np.spacing(np.maximum(np.abs(low), np.abs(high))).astype(np.float64)
    narrow = wide & ~(ub - lb >= MIN_NUMBERS_PER_SIDE * spacing)
    if np.any(narrow):
        i = int(np.argmax(narrow))
        more = f" ({np.count_nonzero(narrow)} sides are too narrow)" if np.count_nonzero(narrow) > 1 else ""
        way_out = ("Widen the box" if dtype == np.float64 else
                   "Compute in double precision: convert a PyTorch model with model.double(), or pass dtype='float64' "
                   "for a function that computes in double precision")
        raise ValueError(
            f"side {i} of the box, [{float(lb[i])!r}, {float(ub[i])!r}], is too narrow for {dtype} draws: it holds about "
            f"{(ub[i] - lb[i]) / spacing[i]:.0f} numbers of that type, and a certificate needs at least "
            f"{MIN_NUMBERS_PER_SIDE}, or draws would not be spread evenly over the box{more}. {way_out}")
    low = np.where(wide & (low.astype(np.float64) < lb), np.nextafter(low, dtype.type(np.inf)), low)
    high = np.where(wide & (high.astype(np.float64) > ub), np.nextafter(high, dtype.type(-np.inf)), high)
    return low, high


def draw_uniform(box: Box, n: int, rng, dtype) -> np.ndarray:
    """``n`` uniform draws from the box as an ``(n, dim)`` array of type ``dtype``.

    Args:
        rng: A NumPy generator, or ``numpy.random`` for the global state.
    """
    low, high = inner_bounds(box, dtype)
    lb, ub = box.lb.reshape(-1), box.ub.reshape(-1)
    x = rng.uniform(lb, ub, size=(n, lb.size)).astype(low.dtype)
    return np.clip(x, low, high, out=x)
