"""
The image zonotope: a zonotope whose points are images.
"""

from typing import Optional, Tuple, Union

import numpy as np

from n2v._budget import check_time
from n2v.sets._membership import images_as_rows
from n2v.sets.base import ReachableSet, float64_copy, image_bounds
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
        center: The center as an image, (height, width, num_channels)
        generators: The generators as images, with one more axis:
            (height, width, num_channels, m)
        height: Image height
        width: Image width
        num_channels: Number of channels
        dim: The number of entries n = height * width * num_channels
        shape: The shape of one point, (height, width, num_channels)
        rounding_radius: One number per entry, in image shape: how far
            rounding in the operations behind this set may have moved a
            point (0 for a set built by the public constructor)
    """

    def __init__(self, center: np.ndarray, generators: np.ndarray):
        """
        Build an image zonotope from the caller's arrays.

        The arrays are checked and stored as float64 copies. The rounding
        radius is zero.

        Args:
            center: The center image, (height, width, num_channels)
            generators: The generator images, (height, width, num_channels, m)

        Raises:
            TypeError: an array cannot be read as numbers.
            ValueError: an array holds NaN or an infinite entry, the center
                is no image, or the generators do not have the shape of the
                center and one more axis.
        """
        center = float64_copy("center", center, finite=True)
        generators = float64_copy("generators", generators, finite=True)
        if center.ndim != 3:
            raise ValueError(
                f"center must be an image (height, width, num_channels), got shape {center.shape}")
        if generators.ndim != 4 or generators.shape[:3] != center.shape:
            raise ValueError(
                "generators must have the shape of the center and one more axis, "
                f"got {generators.shape} for a center of shape {center.shape}")
        self._store(center, generators, *center.shape, rounding_radius=np.zeros(center.shape))

    @classmethod
    def _trusted(cls, center: np.ndarray, generators: np.ndarray, height: int, width: int,
                 num_channels: int, *, rounding_radius: np.ndarray) -> 'ImageZono':
        """An image zonotope over these very arrays: no check and no copy.

        For library code whose arrays are its own, float64 and finite. The
        center and the generators come as images, (height, width,
        num_channels) and one more axis, or flat with one row per entry in
        that order. The rounding radius, (height, width, num_channels), is
        required.
        """
        zono = object.__new__(cls)
        zono._store(center, generators, height, width, num_channels,
                    rounding_radius=rounding_radius)
        return zono

    @classmethod
    def _from_zono(cls, zono: Zono, height: int, width: int, num_channels: int) -> 'ImageZono':
        """The same zonotope as an image zonotope, over the same arrays: the
        entries of the flat zonotope are read in the order (height, width,
        channel). Nothing is copied, and the rounding radius is kept.

        Raises:
            ValueError: the sizes do not give the dimension of the zonotope.
        """
        height, width, num_channels = cls._checked_sizes(zono.dim, height, width, num_channels)
        return cls._trusted(
            zono.center, zono.generators, height, width, num_channels,
            rounding_radius=zono.rounding_radius.reshape(height, width, num_channels))

    def _store(self, center: np.ndarray, generators: np.ndarray, height: int, width: int,
               num_channels: int, *, rounding_radius: np.ndarray) -> None:
        """Set every attribute of an image zonotope. Both constructors end here.

        The class keeps its arrays flat, _c (n, 1) and _V (n, m), one row per
        entry of the image.
        """
        check_time()
        self.dim = height * width * num_channels
        self._c = center.reshape(self.dim, 1)
        self._V = generators.reshape(self.dim, generators.shape[-1])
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
        return self._c.reshape(self.height, self.width, self.num_channels)

    @property
    def generators(self) -> np.ndarray:
        """The generators as images, (height, width, num_channels, m) (a view of V)."""
        return self._V.reshape(self.height, self.width, self.num_channels, self._V.shape[1])

    def __repr__(self) -> str:
        """Return string representation of the ImageZono."""
        return (
            f"ImageZono(height={self.height}, width={self.width}, "
            f"channels={self.num_channels}, n_generators={self._V.shape[1]})"
        )

    @classmethod
    def from_bounds(cls, lb: np.ndarray, ub: np.ndarray, *,
                    shape: Optional[Tuple[int, int, int]] = None) -> 'ImageZono':
        """
        The image zonotope of a box of images.

        Args:
            lb: Lower bound image (height, width, channels), or its entries
                flat in that order together with `shape`
            ub: Upper bound image, in the same form
            shape: The image shape (height, width, channels), required with
                flat bounds

        Returns:
            ImageZono object

        Raises:
            ValueError: flat bounds come without a shape, or a bound has
                neither the image shape nor its entries flat, for example a
                channels-first image (and the refusals of Zono.from_bounds).
        """
        lb_flat, ub_flat, shape = image_bounds(lb, ub, shape)
        zono = Zono.from_bounds(lb_flat, ub_flat)
        return cls._trusted(zono.center, zono.generators, *shape, rounding_radius=np.zeros(shape))

    def get_image_shape(self) -> tuple:
        """Get image shape (height, width, channels)."""
        return (self.height, self.width, self.num_channels)

    # ======================== The flat view ========================

    def to_zono(self) -> Zono:
        """The flat zonotope over the same arrays, entries in the order
        (height, width, channel). Nothing is copied."""
        return Zono._trusted(self._c, self._V, rounding_radius=self.rounding_radius.reshape(-1))

    def to_star(self) -> Star:
        """The flat star of the same set, entries in the order (height,
        width, channel): the star of to_zono()."""
        return self.to_zono().to_star()

    def flatten_to_zono(self) -> Zono:
        """The flat zonotope with the entries in the order (channel, height,
        width), the order in which torch flattens an image.

        This is the set of the same images, with the stored rows permuted.
        to_zono keeps the stored order instead.
        """
        n_gens = self._V.shape[1]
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

    def _stored_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """The bounds of the stored arrays, for the layer rules: bounds()
        without the rounding radius, as two vectors in the stored order
        (height, width, channel)."""
        return self.to_zono()._stored_bounds()
