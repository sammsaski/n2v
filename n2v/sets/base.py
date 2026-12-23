"""
The base class of the sound sets, and what their constructors share.

A sound set is one that reach propagates with a guarantee: every output of
the network on a point of the input set lies in the sets that reach returns.
"""

import abc
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

# For the type hints only: both modules import this one.
if TYPE_CHECKING:
    from n2v.sets.star import Star
    from n2v.sets.volume import VolumeEstimate

__all__ = ['ReachableSet']


def float64_copy(name: str, value, *, finite: bool = False) -> np.ndarray:
    """`value` as a new float64 array in C order.

    The copy makes a set a value: a later change of the caller's array does
    not reach the set.

    Raises:
        TypeError: `value` cannot be read as an array of numbers.
        ValueError: it holds NaN, or an infinite entry while `finite` is set.
    """
    if value is None:
        raise TypeError(f"{name} is None")
    try:
        array = np.array(value, dtype=np.float64, order='C')
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} cannot be read as an array of numbers") from error
    if np.isnan(array).any():
        raise ValueError(f"{name} holds NaN")
    if finite and np.isinf(array).any():
        raise ValueError(f"{name} holds an infinite entry")
    return array


def affine_operands(W, b, dim: int, *, finite: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """The operands of x -> W x + b for a set of dimension `dim`: W as a
    float64 matrix with dim columns, and b as a float64 vector with one
    entry per row of W, or None where the caller gave none.

    A one-dimensional W is one row.

    Raises:
        ValueError: W is not a matrix with dim columns, b does not have one
            entry per row of W, W or b holds NaN, or one holds an infinite
            entry while `finite` is set.
    """
    W = np.asarray(W, dtype=np.float64)
    if W.ndim == 1:
        W = W.reshape(1, -1)
    if W.ndim != 2 or W.shape[1] != dim:
        raise ValueError(f"W must be a matrix with {dim} columns, got an array of shape {W.shape}")
    if b is not None:
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if b.shape[0] != W.shape[0]:
            raise ValueError(
                f"b must have one entry per row of W ({W.shape[0]}), got {b.shape[0]}")
    given = (W,) if b is None else (W, b)
    if any(np.isnan(array).any() for array in given):
        raise ValueError("W and b must not hold NaN")
    if finite and any(np.isinf(array).any() for array in given):
        raise ValueError("W and b must not hold an infinite entry")
    return W, b


def refuse_unordered_bounds(lb: np.ndarray, ub: np.ndarray) -> None:
    """Refuse two ends that state no box.

    Raises:
        ValueError: a lower end lies above its upper end, a lower end is
            +inf, or an upper end is -inf.
    """
    if np.any(lb > ub):
        raise ValueError("Lower bounds must be less than or equal to upper bounds")
    if np.any(lb == np.inf) or np.any(ub == -np.inf):
        raise ValueError("A lower bound of +inf or an upper bound of -inf states no set")


def box_columns(lb, ub) -> Tuple[np.ndarray, np.ndarray]:
    """The two ends of a box as float64 columns of their own, (n, 1).

    An end is n entries as a vector or a column, or one number.

    Raises:
        TypeError: an end cannot be read as numbers.
        ValueError: the ends are not two vectors of one length, an end holds
            NaN, a lower end lies above its upper end, a lower end is +inf
            or an upper end is -inf.
    """
    columns = []
    for name, end in (("lb", lb), ("ub", ub)):
        end = float64_copy(name, end)
        if end.ndim <= 1:
            end = end.reshape(-1, 1)
        elif end.ndim != 2 or end.shape[1] != 1:
            raise ValueError("Lower and upper bounds must be column vectors")
        columns.append(end)
    lb, ub = columns
    if lb.shape[0] != ub.shape[0]:
        raise ValueError("Lower and upper bounds must have same dimension")
    refuse_unordered_bounds(lb, ub)
    return lb, ub


def image_bounds(lb, ub, shape) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """The two bounds of a box of images as flat arrays, and the image shape.

    A bound is an image (height, width, channels), or its entries flat in
    that order together with `shape`.

    Raises:
        ValueError: flat bounds come without a shape, the shape is not three
            non-negative integers, or a bound has neither the image shape
            nor its entries flat (a channels-first image, for example).
    """
    lb, ub = np.asarray(lb), np.asarray(ub)
    if shape is None:
        if lb.ndim != 3:
            raise ValueError(
                f"lb has shape {lb.shape} and no image shape is given. "
                "Pass shape=(height, width, channels)")
        shape = lb.shape
    shape = tuple(shape)
    if len(shape) != 3 or any(isinstance(size, bool) or not isinstance(size, (int, np.integer))
                              or size < 0 for size in shape):
        raise ValueError(
            f"shape must be three non-negative integers (height, width, channels), got {shape!r}")
    shape = tuple(int(size) for size in shape)
    entries = shape[0] * shape[1] * shape[2]
    for name, bound in (("lb", lb), ("ub", ub)):
        if (bound.ndim > 2 and bound.shape != shape) or bound.size != entries:
            raise ValueError(
                f"{name} has shape {bound.shape}, expected the image shape {shape} "
                "or its entries flat in that order")
    return lb.reshape(-1), ub.reshape(-1), shape


def is_probabilistic(value) -> bool:
    """Whether `value` is a probabilistic set.

    A probabilistic set states how often it holds the output and proves
    nothing about a single output. Its class says so with the class attribute
    `_n2v_probabilistic`, so this module imports no probabilistic code.
    """
    return getattr(type(value), "_n2v_probabilistic", False)


class ReachableSet(abc.ABC):
    """A set that reach propagates soundly.

    Every sound set type derives from this class, and from no other set
    type. The probabilistic sets stay outside: their guarantee holds with a
    probability, not for every point.

    A set is a value. Its public constructor checks the caller's arrays and
    stores float64 copies; library code that owns its arrays uses the private
    constructor `_trusted` of the type, which stores them as they are.

    Every type describes its points as a center plus generators times
    predicate variables:
        center: one point, in the shape of a point of the set (a plain
            vector for a flat set, (height, width, channels) for an image
            set)
        generators: one direction per predicate variable, in that shape
            with one more axis at the end
        num_generators: how many
        shape: the shape of one point
    """

    @property
    @abc.abstractmethod
    def center(self) -> np.ndarray:
        """The center, in the shape of one point of the set."""

    @property
    @abc.abstractmethod
    def generators(self) -> np.ndarray:
        """The generators: the shape of one point, then one axis that counts them."""

    @property
    def shape(self) -> Tuple[int, ...]:
        """The shape of one point of the set."""
        return self.center.shape

    @property
    def num_generators(self) -> int:
        """The number of generators."""
        return self.generators.shape[-1]

    @abc.abstractmethod
    def affine_map(self, W: np.ndarray, b=None) -> 'ReachableSet':
        """The image of the set under x -> W x + b, a set of the same type."""

    @abc.abstractmethod
    def to_star(self) -> 'Star':
        """The same set as a flat star."""

    def volume(self, *, method: Optional[str] = None, n_samples: int = 100_000, seed: int = 0,
               confidence: float = 0.99, lp_solver: Optional[str] = None) -> 'VolumeEstimate':
        """The volume of the set, measured in the space of the set.

        Every set type is measured as a star (to_star), by one algorithm
        that does not look at the number of predicate variables
        (n2v.sets.volume.star_volume). A box has its closed form instead. A
        set that is flat in its space has volume 0.

        Args:
            method: 'exact' lists the corners of the predicate polytope and
                measures the convex hull of their images; the number of
                corners can double with each predicate variable. 'mc' draws
                points from the box around the set and counts the members.
                None is 'exact' for a set with at most 10 predicate
                variables that move its points, and 'mc' for a larger one.
            n_samples: The number of points that 'mc' draws.
            seed: The seed of the draws.
            confidence: The confidence of the interval of 'mc', strictly
                between 0 and 1.
            lp_solver: The LP solver (None is the one set with
                n2v.set_lp_solver).

        Returns:
            A VolumeEstimate (n2v.sets.volume). `mean` is the volume,
            `ci_low` and `ci_high` are the interval of a sampled value,
            `lower` and `upper` are bounds that do not rest on a sample, and
            `method` says which method gave the value.

        Raises:
            ValueError: an unknown method, n_samples below 1, a confidence
                that is not strictly between 0 and 1, or a set that is not
                bounded.
            TypeError: n_samples is not an integer.
            RuntimeError: 'exact' could not list the corners (the message
                names 'mc'), or an LP gave no answer.
        """
        return self.to_star().volume(method=method, n_samples=n_samples, seed=seed,
                                     confidence=confidence, lp_solver=lp_solver)
