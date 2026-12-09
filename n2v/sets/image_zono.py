"""
The image zonotope: a zonotope whose points are images.
"""

from typing import Optional, Tuple, Union

import numpy as np

from n2v.sets._membership import images_as_rows
from n2v.sets.base import ReachableSet
from n2v.sets.star import Star
from n2v.sets.zono import Zono


class ImageZono(ReachableSet):
    """
    A zonotope of images: {c + V alpha | -1 <= alpha_i <= 1}.

    The arrays are stored flat, one row per entry of the image, in the order
    (height, width, channel): entry (i, j, k) of an image is row
    (i * width + j) * num_channels + k. `center` and `generators` give the
    same arrays in image shape.

    An image zonotope is no Zono. Its queries are answered by the flat
    zonotope over the same arrays, which `to_zono` returns without a copy.

    Attributes:
        c: Center as a column (n, 1), n = height * width * num_channels
        V: Generator matrix (n, m)
        height: Image height
        width: Image width
        num_channels: Number of channels
        dim: The number of entries n
        shape: The shape of one point, (height, width, num_channels)
        center: The center as an image (a view of c)
        generators: The generators as images, with one more axis (a view of V)
        rounding_radius: One number per entry, in image shape: how far
            rounding in the operations behind this set may have moved a
            point (0 for a set built by the public constructor)
    """

    def __init__(
        self,
        c: np.ndarray,
        V: np.ndarray,
        height: int,
        width: int,
        num_channels: int,
    ):
        """
        Build an image zonotope from the caller's arrays.

        The arrays are checked and stored as float64 copies (see Zono). The
        rounding radius is zero.

        Args:
            c: Center vector, height * width * num_channels entries in the
                order (height, width, channel)
            V: Generator matrix, one row per entry of c
            height: Image height
            width: Image width
            num_channels: Number of channels

        Raises:
            ValueError: a size is not a non-negative integer, or the sizes do not
                give the number of entries of c (and the refusals of Zono).
        """
        flat = Zono(c, V)
        height, width, num_channels = self._checked_sizes(flat.dim, height, width, num_channels)
        self._store(flat.c, flat.V, height, width, num_channels,
                    rounding_radius=np.zeros((height, width, num_channels)))

    @classmethod
    def _trusted(cls, c: np.ndarray, V: np.ndarray, height: int, width: int,
                 num_channels: int, *, rounding_radius: np.ndarray) -> 'ImageZono':
        """An image zonotope over these very arrays: no check and no copy.

        For library code whose arrays are its own, float64 and finite: c a
        column and V a matrix with height * width * num_channels rows. The
        rounding radius, (height, width, num_channels), is required.
        """
        zono = object.__new__(cls)
        zono._store(c, V, height, width, num_channels, rounding_radius=rounding_radius)
        return zono

    def _store(self, c: np.ndarray, V: np.ndarray, height: int, width: int, num_channels: int,
               *, rounding_radius: np.ndarray) -> None:
        """Set every attribute of an image zonotope. Both constructors end here."""
        self.c = c
        self.V = V
        self.dim = c.shape[0]
        self.height = height
        self.width = width
        self.num_channels = num_channels
        self.rounding_radius = rounding_radius

    @staticmethod
    def _checked_sizes(dim: int, height: int, width: int, num_channels: int) -> Tuple[int, int, int]:
        """The three sizes as integers, once they are known to describe `dim` entries."""
        for name, size in (("height", height), ("width", width), ("num_channels", num_channels)):
            if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {size!r}")
        expected_dim = height * width * num_channels
        if dim != expected_dim:
            raise ValueError(
                f"Image dimensions {height}x{width}x{num_channels} = {expected_dim} "
                f"don't match Zono dimension {dim}"
            )
        return int(height), int(width), int(num_channels)

    @property
    def center(self) -> np.ndarray:
        """The center as an image, (height, width, num_channels) (a view of c)."""
        return self.c.reshape(self.height, self.width, self.num_channels)

    @property
    def generators(self) -> np.ndarray:
        """The generators as images, (height, width, num_channels, m) (a view of V)."""
        return self.V.reshape(self.height, self.width, self.num_channels, self.V.shape[1])

    def __repr__(self) -> str:
        """Return string representation of the ImageZono."""
        return (
            f"ImageZono(height={self.height}, width={self.width}, "
            f"channels={self.num_channels}, n_generators={self.V.shape[1]})"
        )

    @classmethod
    def from_bounds(
        cls, lb: np.ndarray, ub: np.ndarray, height: int, width: int, num_channels: int
    ) -> 'ImageZono':
        """
        The image zonotope of a box of images.

        Args:
            lb: Lower bound image (height, width, channels), or its entries
                flat in that order
            ub: Upper bound image, in the same form
            height: Image height
            width: Image width
            num_channels: Number of channels

        Returns:
            ImageZono object

        Raises:
            ValueError: a bound is an array of three axes that are not
                (height, width, num_channels), for example a channels-first
                image (and the refusals of Zono.from_bounds).
        """
        flat_bounds = []
        for name, bound in (("lb", lb), ("ub", ub)):
            bound = np.asarray(bound)
            if bound.ndim > 2 and bound.shape != (height, width, num_channels):
                raise ValueError(
                    f"{name} has shape {bound.shape}, expected the image shape "
                    f"({height}, {width}, {num_channels}) or its entries flat in that order"
                )
            flat_bounds.append(bound.reshape(-1, 1))
        zono = Zono.from_bounds(*flat_bounds)
        return cls(zono.c, zono.V, height, width, num_channels)

    def get_image_shape(self) -> tuple:
        """Get image shape (height, width, channels)."""
        return (self.height, self.width, self.num_channels)

    # ======================== The flat view ========================

    def to_zono(self) -> Zono:
        """The flat zonotope over the same arrays, entries in the order
        (height, width, channel). Nothing is copied."""
        return Zono._trusted(self.c, self.V, rounding_radius=self.rounding_radius.reshape(-1))

    def to_star(self) -> Star:
        """The flat star of the same set, entries in the order (height,
        width, channel): the star of to_zono()."""
        return self.to_zono().to_star()

    def flatten_to_zono(self) -> Zono:
        """The flat zonotope with the entries in the order (channel, height,
        width), the order in which torch flattens an image.

        This is the set of the same images, with the rows of c and V permuted.
        to_zono keeps the stored order instead.
        """
        n_gens = self.V.shape[1]
        c = self.center.transpose(2, 0, 1).reshape(-1, 1)
        V = self.generators.transpose(2, 0, 1, 3).reshape(-1, n_gens)
        radius = self.rounding_radius.transpose(2, 0, 1).reshape(-1)
        return Zono._trusted(c, V, rounding_radius=radius)

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> Zono:
        """Returns a flat Zono, not an ImageZono: the image of the flat view
        under x -> W x + b, which has no image layout."""
        return self.to_zono().affine_map(W, b)

    def bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every entry, rounded outward.

        Args:
            lp_solver: Not used. Every set type takes it; a zonotope solves no LP.

        Returns:
            (lb, ub): two new images (height, width, num_channels).
        """
        lb, ub = self.to_zono().bounds()
        shape = (self.height, self.width, self.num_channels)
        return lb.reshape(shape), ub.reshape(shape)

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The same as bounds(): the bounds of a zonotope need no LP."""
        return self.bounds()

    def is_empty(self, *, lp_solver: Optional[str] = None) -> bool:
        """False: a zonotope always holds its center.

        Args:
            lp_solver: Not used. Every set type takes it; a zonotope solves no LP.
        """
        return False

    def contains(self, points: np.ndarray, *, tol: float = 0.0,
                 lp_solver: Optional[str] = None) -> Union[bool, np.ndarray]:
        """
        Whether images lie in the set (Zono.contains on the flat zonotope).

        An image of the set is never rejected: False is answered only with a
        proof that the image is outside. An image with a NaN or an infinite
        entry is not a member.

        Args:
            points: One image, (height, width, channels), or several,
                (N, height, width, channels)
            tol: How far outside an image may lie in an entry and still be
                accepted; 0 by default
            lp_solver: The LP solver (None is the one set with
                n2v.set_lp_solver)

        Returns:
            A bool for one image; an array of N bools for N images.

        Raises:
            ValueError: the images do not have the shape of the set, or tol
                is negative, infinite or NaN.
            LPFailure: no solve decided an image.
        """
        rows, one_image = images_as_rows(points, self.shape)
        inside = self.to_zono().contains(rows, tol=tol, lp_solver=lp_solver)
        return bool(inside[0]) if one_image else inside

    def sample(self, n: int, *, seed: Optional[int] = None) -> np.ndarray:
        """
        Draw points of the image zonotope (see Zono.sample).

        Returns:
            The points as images, (n, height, width, num_channels).
        """
        points = self.to_zono().sample(n, seed=seed)
        return points.reshape(n, self.height, self.width, self.num_channels)

    # ======================== Older names of the bounds ========================
    # The kernels still call these. Each gives the bounds of the stored arrays
    # (bounds() without the rounding radius), flat, in the stored order
    # (height, width, channel).

    def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds of the stored arrays as two columns (n, 1). An older name."""
        return self.to_zono().get_bounds()

    def get_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds of the stored arrays as two columns (n, 1). An older name."""
        return self.to_zono().get_bounds()

    def estimate_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds of the stored arrays as two columns (n, 1). An older name."""
        return self.to_zono().get_bounds()

    def get_range(self, index: int) -> Tuple[float, float]:
        """The bounds of the stored arrays at this flat index. An older name."""
        return self.to_zono().get_range(index)
