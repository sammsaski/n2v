"""
The index rule of an ONNX Resize in nearest mode, in exact fractions.

The loader reads it to refuse a node that the converter loads by another
rule, and the upsample rules read it to answer only a block copy.
"""

import math
from fractions import Fraction
from functools import lru_cache

_HALF = Fraction(1, 2)
COORDINATE_RULES = ('half_pixel', 'pytorch_half_pixel', 'align_corners',
                     'asymmetric', 'tf_half_pixel_for_nn')
NEAREST_RULES = ('round_prefer_floor', 'round_prefer_ceil', 'floor', 'ceil')


def source_index(ctm: str, nearest_mode: str, x: int, factor: int, n_in: int) -> int:
    """The input index that output index x reads along one axis of an ONNX
    Resize in nearest mode, by the formula of the ONNX specification, in
    exact fractions: the input coordinate of x under the coordinate rule,
    rounded by the nearest rule and clamped to the input."""
    n_out = factor * n_in
    if ctm == 'asymmetric':
        coordinate = Fraction(x, factor)
    elif ctm == 'tf_half_pixel_for_nn':
        coordinate = (x + _HALF) / factor
    elif ctm == 'align_corners':
        coordinate = Fraction(x * (n_in - 1), n_out - 1) if n_out > 1 else Fraction(0)
    elif ctm == 'pytorch_half_pixel' and n_out == 1:
        coordinate = Fraction(0)
    else:
        coordinate = (x + _HALF) / factor - _HALF
    whole = math.floor(coordinate)
    part = coordinate - whole
    if part == 0 or nearest_mode == 'floor':
        index = whole
    elif nearest_mode == 'ceil':
        index = whole + 1
    elif nearest_mode == 'round_prefer_floor':
        index = whole if part <= _HALF else whole + 1
    else:
        index = whole if part < _HALF else whole + 1
    return min(max(index, 0), n_in - 1)


@lru_cache(maxsize=None)
def is_block_copy(ctm: str, nearest_mode: str, factor: int, n_in: int) -> bool:
    """Whether output index x reads input index x // factor for every x of
    one axis."""
    return all(source_index(ctm, nearest_mode, x, factor, n_in) == x // factor
               for x in range(factor * n_in))
