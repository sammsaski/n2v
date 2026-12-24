"""
HalfSpace class for representing linear constraints.

A HalfSpace represents the constraint: G @ x <= g
where G is a matrix and g is a vector.
"""

from fractions import Fraction
from typing import Optional

import numpy as np

from n2v.utils.ns_certificate import rounded_sum_error


class HalfSpace:
    """
    The points x with G @ x <= g, row by row.

    A row marked strict states G[i] @ x < g[i]. No row is the whole space.

    Attributes:
        G: Half-space matrix (n x m) where n is number of constraints, m is dimension
        g: Half-space vector (n x 1)
        strict: one bool per row, True where the row is a strict inequality
        dim: Dimension of the half-space (m)

    The arrays are copies of the arguments and cannot be written.
    """

    def __init__(self, G: np.ndarray, g: np.ndarray,
                 strict: Optional[np.ndarray] = None):
        """
        Constructor for HalfSpace.

        Args:
            G: Half-space matrix (n x m), or one row of length m
            g: Half-space vector (n x 1) or (n,)
            strict: one bool per row, None for no strict row

        Raises:
            ValueError: If dimensions are inconsistent, if an entry is NaN
                or infinite, or if G has no columns
        """
        G = np.array(G, dtype=np.float64)
        g = np.array(g, dtype=np.float64)

        if g.ndim == 1:
            g = g.reshape(-1, 1)
        if G.ndim == 1:
            G = G.reshape(1, -1)
        if G.ndim != 2 or g.ndim != 2:
            raise ValueError(
                f'Half-space matrix should have two axes and the vector one '
                f'column, got shapes {G.shape} and {g.shape}'
            )

        n1, m1 = G.shape
        n2, m2 = g.shape

        if n1 != n2:
            raise ValueError(
                f'Inconsistent dimension between half-space matrix and half-space vector: '
                f'G has {n1} rows but g has {n2} rows'
            )

        if m2 != 1:
            raise ValueError(f'Half-space vector should have one column, got {m2}')

        if m1 == 0:
            raise ValueError('Half-space matrix should have at least one column, got 0')

        if not (np.isfinite(G).all() and np.isfinite(g).all()):
            raise ValueError('Half-space matrix and vector should hold finite numbers, got NaN or infinity')

        if strict is None:
            strict = np.zeros(n1, dtype=bool)
        else:
            strict = np.array(strict, dtype=bool).reshape(-1)
            if strict.shape[0] != n1:
                raise ValueError(
                    f'strict should hold one entry per row: G has {n1} rows '
                    f'but strict has {strict.shape[0]} entries'
                )

        for array in (G, g, strict):
            array.setflags(write=False)
        self.G = G
        self.g = g
        self.strict = strict
        self.dim = m1

    def contains(self, x: np.ndarray, *, tol: float = 0.0) -> bool:
        """
        Check if the half-space contains point x.

        Args:
            x: Input vector (dim x 1) or (dim,)
            tol: a row holds when G[i] @ x <= g[i] + tol, and a strict
                row when G[i] @ x < g[i] + tol

        Returns:
            True if every row holds, False otherwise

        Raises:
            ValueError: If dimensions are inconsistent
        """
        x = np.asarray(x, dtype=np.float64)

        if x.ndim == 1:
            x = x.reshape(-1, 1)

        n, m = x.shape

        if n != self.dim:
            raise ValueError(
                f'Inconsistent dimension between the vector x and the half-space object: '
                f'x has dimension {n} but half-space has dimension {self.dim}'
            )

        if m != 1:
            raise ValueError(f'Input vector x should have one column, got {m}')

        if not np.isfinite(x).all():
            return False
        if not np.isfinite(tol):
            return bool(tol == np.inf)

        # Decide by the sign of G x - g - tol only when rounding cannot
        # change it. Overflow and cancellation can both hide the sign.
        with np.errstate(over='ignore', invalid='ignore'):
            residual = (self.G @ x - self.g - tol)[:, 0]
            magnitude = (np.abs(self.G) @ np.abs(x) + np.abs(self.g) + abs(tol))[:, 0]
            error = rounded_sum_error(magnitude, self.dim, self.dim + 2)
        if np.any(residual > error):
            return False
        for i in np.flatnonzero(~(residual < -error)):
            row = self.G[i]
            value = sum(Fraction(float(row[j])) * Fraction(float(x[j, 0]))
                        for j in np.flatnonzero(row))
            bound = Fraction(float(self.g[i, 0])) + Fraction(float(tol))
            if value > bound or (self.strict[i] and value == bound):
                return False
        return True

    def __repr__(self) -> str:
        """String representation of HalfSpace."""
        return f"HalfSpace(dim={self.dim}, constraints={self.G.shape[0]})"

    def __str__(self) -> str:
        """Human-readable string representation."""
        return f"HalfSpace: G @ x <= g\n  G shape: {self.G.shape}\n  g shape: {self.g.shape}"
