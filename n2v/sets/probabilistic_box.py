"""
The probabilistic box: a box with a statement of how often it holds the
output, from conformal inference.
"""

from decimal import ROUND_FLOOR, Decimal
from typing import Optional, Tuple, Union

import numpy as np
from scipy.stats import beta

from n2v.errors import UnsupportedError
from n2v.sets.box import Box


class ProbabilisticBox:
    """
    A box that holds the output of a random input with a stated probability.

    The statement of a probabilistic box R is

        Pr[ Pr[f(x) in R] >= coverage ] >= confidence

    The inner probability is over a random input x. The outer probability is
    over the draw of the calibration sample from which R was built.

    A probabilistic box is not a sound set and is not a Box: a sound set
    holds every output, and this one may miss a fraction epsilon of them. It
    offers the two operations under which its statement still holds, the
    affine map and the sum, and the queries of its bounds. It has none of the
    other operations of a Box, because their result would read as a sound
    set. verify_specification takes a probabilistic box as it is.

    Attributes:
        lb: Lower bounds, a column (n, 1)
        ub: Upper bounds, a column (n, 1)
        dim: The number of entries n
        epsilon: The miscoverage level
        coverage: 1 - epsilon
        confidence: The probability that the coverage holds
        m: The size of the calibration sample. None after the sum of two
            probabilistic boxes, whose statement comes from two calibrations
        ell: The rank of the order statistic used. None where m is None

    Example:
        >>> pbox = ProbabilisticBox(lb, ub, m=8000, ell=7999, epsilon=0.001)
        >>> pbox.coverage      # 0.999
        >>> pbox.confidence    # about 0.997
    """

    # Read by is_probabilistic() of n2v.sets.base.
    _n2v_probabilistic = True

    def __init__(self, lb: np.ndarray, ub: np.ndarray, m: int, ell: int, epsilon: float):
        """
        Build a probabilistic box from its bounds and its calibration.

        The confidence follows from the calibration: it is
        1 - betacdf(1 - epsilon; ell, m + 1 - ell).

        Args:
            lb: Lower bounds: n entries as a vector or a column
            ub: Upper bounds, in the same form
            m: The size of the calibration sample
            ell: The rank of the order statistic used, 1 <= ell <= m
            epsilon: The miscoverage level, 0 < epsilon < 1

        Raises:
            TypeError: m or ell is not an integer, or a bound cannot be read
                as numbers.
            ValueError: m < 1, ell is outside [1, m], epsilon is outside
                (0, 1), or the bounds are refused by Box.
        """
        for name, value in (("m", m), ("ell", ell)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer, got {value!r}")
        if m < 1:
            raise ValueError(f"m must be >= 1, got {m}")
        if ell < 1 or ell > m:
            raise ValueError(f"ell must be in [1, m], got ell={ell}, m={m}")
        if not 0 < epsilon < 1:
            raise ValueError(f"epsilon must be in (0, 1), got {epsilon}")

        self._box = Box(lb, ub)
        self.m = int(m)
        self.ell = int(ell)
        self.epsilon = float(epsilon)
        self.coverage = 1 - self.epsilon
        # P(X > 1 - epsilon) for X ~ Beta(ell, m + 1 - ell).
        self.confidence = float(1 - beta.cdf(1 - self.epsilon, self.ell, self.m + 1 - self.ell))

    @classmethod
    def _with_statement(cls, box: Box, epsilon: float, confidence: float,
                        m: Optional[int], ell: Optional[int]) -> 'ProbabilisticBox':
        """A probabilistic box around `box` with a statement that the caller
        has derived."""
        new = cls.__new__(cls)
        new._box = box
        new.m = m
        new.ell = ell
        new.epsilon = epsilon
        new.coverage = 1 - epsilon
        new.confidence = confidence
        return new

    @property
    def lb(self) -> np.ndarray:
        """Lower bounds, a column (n, 1)."""
        return self._box.lb

    @property
    def ub(self) -> np.ndarray:
        """Upper bounds, a column (n, 1)."""
        return self._box.ub

    @property
    def dim(self) -> int:
        """The number of entries."""
        return self._box.dim

    def __repr__(self) -> str:
        return (
            f"ProbabilisticBox(dim={self.dim}, "
            f"coverage={_cut_off(self.coverage, 4)}, confidence={_cut_off(self.confidence, 4)}, "
            f"m={self.m}, ℓ={self.ell}, ε={self.epsilon})"
        )

    # ======================== Operations that keep the statement ========================

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'ProbabilisticBox':
        """
        The box around the image under x -> W x + b, with the same statement.

        If R holds y, the image of R holds W y + b. So the image holds the
        mapped output at least as often as R holds the output.

        Args:
            W: The matrix of the map, (k, n)
            b: The vector of the map, k entries, optional

        Returns:
            A new probabilistic box of dimension k.
        """
        return self._with_statement(self._box.affine_map(W, b), self.epsilon, self.confidence,
                                    self.m, self.ell)

    def minkowski_sum(self, other: Union[Box, 'ProbabilisticBox']) -> 'ProbabilisticBox':
        """
        The Minkowski sum with a Box or with another probabilistic box.

        With a Box the statement is kept: a Box is a fixed set. With a
        probabilistic box the sum holds the sum of the two outputs whenever
        both operands hold theirs. By the union bound the two epsilons add
        and the confidence is confidence_1 + confidence_2 - 1. The bound
        makes no assumption on how the two calibrations depend on each other.
        Such a sum has no calibration of its own: its m and ell are None.

        Args:
            other: A Box or a ProbabilisticBox of the same dimension

        Returns:
            A new probabilistic box.

        Raises:
            TypeError: other is neither a Box nor a ProbabilisticBox.
            ValueError: the dimensions differ, or the two statements together
                support none: the epsilons add to 1 or more, or the
                confidence is 0 or less.
        """
        if isinstance(other, Box):
            return self._with_statement(self._box.minkowski_sum(other), self.epsilon,
                                        self.confidence, self.m, self.ell)
        if not isinstance(other, ProbabilisticBox):
            raise TypeError(
                f"ProbabilisticBox.minkowski_sum takes a Box or a ProbabilisticBox, "
                f"got {type(other).__name__}")
        box = self._box.minkowski_sum(other._box)
        epsilon = self.epsilon + other.epsilon
        confidence = self.confidence + other.confidence - 1
        if epsilon >= 1 or confidence <= 0:
            raise ValueError(
                f"The sum of these two probabilistic boxes supports no statement: by the union "
                f"bound its epsilon is {epsilon} and its confidence is {confidence}")
        return self._with_statement(box, epsilon, confidence, None, None)

    # ======================== Operations that the statement does not survive ========================

    def to_star(self):
        """Refused: a Star is a sound set and carries no statement."""
        raise _no_sound_form("to_star")

    def to_zono(self):
        """Refused: a Zono is a sound set and carries no statement."""
        raise _no_sound_form("to_zono")

    # ======================== Queries ========================

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The lower and the upper bound of every entry, as two new vectors
        of n entries."""
        return self._box.bounds()

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The same as bounds(): the bounds of a box need no estimate."""
        return self._box.estimate_bounds()

    def get_range(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds as two new columns (n, 1). An older name of bounds()."""
        return self._box.get_range()

    def get_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds as two new columns (n, 1). An older name of bounds()."""
        return self._box.get_ranges()

    def estimate_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds as two new columns (n, 1). An older name of estimate_bounds()."""
        return self._box.estimate_ranges()

    def contains(self, points: np.ndarray, *, tol: float = 0.0) -> Union[bool, np.ndarray]:
        """
        Whether points lie in the box. The statement of the box is about
        this membership.

        Args:
            points: One point, or one point per row
            tol: A distance by which a point may lie outside a bound

        Returns:
            A bool for one point, an array of bools for several.
        """
        return self._box.contains(points, tol=tol)

    def get_guarantee(self) -> Tuple[float, float]:
        """The statement of the box as (coverage, confidence)."""
        return (self.coverage, self.confidence)

    def get_guarantee_string(self) -> str:
        """
        The statement of the box as a sentence.

        The two percentages are cut off after two decimals and never rounded
        up, so the sentence states no more than the box does.
        """
        return (
            f"With {_cut_off(100 * _as_printed(self.confidence), 2)}% confidence, "
            f"at least {_cut_off(100 * _as_printed(self.coverage), 2)}% of outputs are "
            f"contained in this set"
        )

    @staticmethod
    def compute_parameters(
        target_coverage: float,
        target_confidence: float,
        max_m: int = 1000000
    ) -> Tuple[int, int, float]:
        """
        Compute (m, ℓ, ε) to achieve target coverage and confidence.

        Finds the smallest m such that with ℓ = m-1 and ε = 1-target_coverage,
        the confidence level meets or exceeds target_confidence.

        Args:
            target_coverage: Desired coverage level (e.g., 0.999)
            target_confidence: Desired confidence level (e.g., 0.99)
            max_m: Maximum m to try

        Returns:
            Tuple of (m, ℓ, ε) that achieves the targets

        Raises:
            ValueError: If targets cannot be achieved with m <= max_m
        """
        epsilon = 1 - target_coverage

        # Binary search for minimum m
        for m in range(10, max_m + 1):
            ell = m - 1
            confidence = 1 - beta.cdf(1 - epsilon, ell, m + 1 - ell)
            if confidence >= target_confidence:
                return (m, ell, epsilon)

        raise ValueError(
            f"Cannot achieve coverage={target_coverage}, confidence={target_confidence} "
            f"with m <= {max_m}"
        )


def _no_sound_form(operation: str) -> UnsupportedError:
    """The error of a conversion to a sound set."""
    return UnsupportedError(
        f"ProbabilisticBox has no {operation}: the result would be a sound set, and a "
        f"probabilistic box may miss a fraction epsilon of the outputs. To check a specification, "
        f"give the box itself to verify_specification.")


def _as_printed(value: float) -> Decimal:
    """`value` as the decimal number that its repr prints, so that 0.95 is
    read as 0.95 and not as the binary number just below it."""
    return Decimal(repr(float(value)))


def _cut_off(value, places: int) -> str:
    """`value` with `places` decimals, rounded down."""
    if not isinstance(value, Decimal):
        value = _as_printed(value)
    return str(value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_FLOOR))
