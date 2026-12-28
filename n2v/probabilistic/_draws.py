"""Uniform draws from a box, rounded to the type the model computes in.

The rounding is what the model itself does to a uniform input, so a certificate
holds for the model as it runs. A draw can therefore lie outside the box by half
the distance between two numbers of that type. It is not moved back: on one side
this is rare, but it adds up over many inputs, and violations would be missed.

On a side that holds few numbers of the type, the rounded draws bunch up on a few
points, and a certificate would say little about the box. Such a box is refused,
and so is one with an infinite side, which has no uniform distribution.
"""

from typing import Callable, Optional, Union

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


def check_width(box: Box, dtype, *, flow: bool = False) -> None:
    """Refuses a box with a side that is infinite or too narrow for draws of type ``dtype``.

    Args:
        flow: The draws are for the flow-matching method, whose type cannot be
            chosen, so the error names other ways out.

    Raises:
        ValueError: A side is not finite in the type, or it is not a single
            point and holds fewer than ``MIN_NUMBERS_PER_SIDE`` numbers of it.
    """
    lb, ub = (np.asarray(b, dtype=np.float64).reshape(-1) for b in (box.lb, box.ub))
    dtype = np.dtype(dtype)
    with np.errstate(over='ignore', invalid='ignore'):
        endless = ~(np.isfinite(lb.astype(dtype)) & np.isfinite(ub.astype(dtype)) & np.isfinite(ub - lb))
    if np.any(endless):
        i = int(np.argmax(endless))
        raise ValueError(f"side {i} of the box, [{float(lb[i])!r}, {float(ub[i])!r}], has no uniform draws in {dtype}: "
                         f"its ends and its width must be finite numbers of that type. Give the side finite bounds")
    # the numbers are spaced widest at the end of the side farther from zero
    spacing = np.spacing(np.maximum(np.abs(lb), np.abs(ub)).astype(dtype)).astype(np.float64)
    narrow = (ub > lb) & ~(ub - lb >= MIN_NUMBERS_PER_SIDE * spacing)
    if np.any(narrow):
        i = int(np.argmax(narrow))
        more = f" ({np.count_nonzero(narrow)} sides are too narrow)" if np.count_nonzero(narrow) > 1 else ""
        way_out = ("The flow-matching method always draws in float32. Widen the box, or use the method 'conformal' or "
                   "'clopper_pearson' with a model that computes in double precision" if flow else
                   "Widen the box" if dtype == np.float64 else
                   "Compute in double precision: convert a PyTorch model with model.double(), or pass dtype='float64' "
                   "for a function that computes in double precision")
        raise ValueError(
            f"side {i} of the box, [{float(lb[i])!r}, {float(ub[i])!r}], is too narrow for {dtype} draws: it holds about "
            f"{(ub[i] - lb[i]) / spacing[i]:.0f} numbers of that type, and a certificate needs at least "
            f"{MIN_NUMBERS_PER_SIDE}, or draws would not be spread evenly over the box{more}. {way_out}")


def draw_uniform(box: Box, n: int, rng, dtype) -> np.ndarray:
    """``n`` uniform draws from the box, rounded to ``dtype``, as an ``(n, dim)`` array.

    Args:
        rng: A NumPy generator, or ``numpy.random`` for the global state.
    """
    check_width(box, dtype)
    lb, ub = box.lb.reshape(-1), box.ub.reshape(-1)
    return rng.uniform(lb, ub, size=(n, lb.size)).astype(dtype)
