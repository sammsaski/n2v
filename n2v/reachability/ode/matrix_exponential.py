"""An enclosure of a matrix exponential.

The state of a linear plant after a time t is `exp(A t) x0`, and a float64
`expm` returns that matrix only up to an error it does not state. Here the
result is a pair (mid, rad): every entry of the exact matrix lies within rad
of the entry of mid.

The method is scaling and squaring with a Taylor polynomial. The argument is
halved until its norm is at most 1/2, the polynomial of degree 20 is summed
by Horner's rule, and the result is squared as often as the argument was
halved. Every step is done on pairs (mid, rad), whose radius takes up the
rounding of the step (`n2v.utils.ns_certificate.rounded_sum_error`) and the
radii of its operands.
"""

import math
from typing import Optional, Tuple

import numpy as np

from n2v.utils.ns_certificate import _add_dir, _mul_dir, rounded_sum_error

_DEGREE = 20
# 2^-52: twice the relative error of one rounded operation.
_ULP = 2.0 ** -52
_TINY = 2.0 ** -1074

Pair = Tuple[np.ndarray, np.ndarray]


def _product_above(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """An upper bound of P Q for two matrices without a negative entry."""
    value = P @ Q
    return value + rounded_sum_error(value, P.shape[1], P.shape[1])


class MatrixOverflowError(ValueError, OverflowError):
    """The matrix exponential has an entry that float64 cannot hold."""


def multiply(X: Pair, Y: Pair) -> Pair:
    """Every product of a matrix within X and a matrix within Y."""
    (Xm, Xr), (Ym, Yr) = X, Y
    size = np.abs(Xm) @ np.abs(Ym)
    rounding = rounded_sum_error(size, Xm.shape[1], Xm.shape[1])
    spread = _add_dir(_product_above(np.abs(Xm), Yr),
                      _product_above(Xr, _add_dir(np.abs(Ym), Yr, 1.0)), 1.0)
    return Xm @ Ym, _add_dir(rounding, spread, 1.0)


def exponential(M: np.ndarray, period: float, parts: int = 1, multiple: int = 1,
                spread: Optional[np.ndarray] = None) -> Pair:
    """An enclosure of exp(M t) for t = period * multiple / parts.

    The time is given as a quotient because a sample time such as a third of
    a control period is no float64 number.

    Args:
        M: A square matrix with finite entries.
        period: A finite number, not negative.
        parts: An integer of at least 1.
        multiple: An integer, not negative.
        spread: How far each entry of the true matrix may be from that of M;
            None for M itself.

    Returns:
        (mid, rad): two matrices. Each entry of exp(M t) is within the entry
        of rad of the entry of mid.

    Raises:
        MatrixOverflowError: An entry overflows float64.
    """
    n = M.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        # t takes two rounded operations and its product with M a third.
        X = M * (period * multiple / parts)
        X_rad = np.where(M == 0.0, 0.0, _add_dir(_mul_dir(np.abs(X), 4.0 * _ULP, 1.0), 4.0 * _TINY, 1.0))
        if spread is not None:
            X_rad = _add_dir(X_rad, spread * (period * multiple / parts) * (1.0 + 1e-10), 1.0)
        norm = float(np.max(np.sum(np.abs(X) + X_rad, axis=1), initial=0.0)) * (1.0 + 1e-10)
        halvings = max(0, math.ceil(math.log2(norm)) + 1) if 0.0 < norm < math.inf else 0
        scale = 2.0 ** -halvings
        # A power of two changes no digit, except where the result underflows.
        X = (X * scale, _add_dir(X_rad * scale, np.where((M == 0.0) & (X_rad == 0.0), 0.0, 2.0 * _TINY), 1.0))

        identity = np.eye(n)
        P: Pair = (identity, np.zeros((n, n)))
        for k in range(_DEGREE, 0, -1):
            mid, rad = multiply(X, P)
            mid = mid / k
            rad = _add_dir(rad / k, _add_dir(np.abs(mid) * _ULP, 2.0 * _TINY, 1.0), 1.0)
            total = identity + mid
            P = (total, _add_dir(_mul_dir(rad, 1.0 + 2 * _ULP, 1.0), np.abs(total) * _ULP, 1.0))
        # The terms after degree K: at most r^(K+1)/(K+1)! (1 + r + r^2 + ...) with r <= 1/2.
        rest = 0.0 if norm == 0.0 else 4.0 * 0.5001 ** (_DEGREE + 1) / math.factorial(_DEGREE + 1)
        P = (P[0], _add_dir(P[1], rest, 1.0))

        for _ in range(halvings):
            P = multiply(P, P)
    if not (np.all(np.isfinite(P[0])) and np.all(np.isfinite(P[1]))):
        raise MatrixOverflowError(
            "The matrix exponential of the plant overflows float64: the plant grows too fast "
            "for this control period")
    return P
