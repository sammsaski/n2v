"""
ImageStar set representation for image inputs.

Represents a star set in image format with native 4D storage (H, W, C, nVar+1).
This design aligns with the ImageStar paper (arXiv:2004.05511) and MATLAB NNV implementation.

Key design decisions:
- V is stored as 4D array (H, W, C, nVar+1) for efficient spatial operations
- to_star() converts to 2D Star using HWC flattening order
- Flatten layer uses CHW ordering to match PyTorch's nn.Flatten()
- Set operations (convex_hull, minkowski_sum, etc.) delegate to Star

Translated from MATLAB NNV ImageStar.m
"""

import copy
from typing import List, Optional, Tuple, Union

import numpy as np

from n2v.sets._membership import images_as_rows
from n2v.sets._rounding import radius_after_scaling
from n2v.sets.base import ReachableSet, float64_copy, next_token
from n2v.sets.star import Star

from n2v.utils.ns_certificate import outward_center_radius


class ImageStar(ReachableSet):
    """
    ImageStar class with native 4D V representation.

    A 4D Star set designed for image data, where V is stored as (H, W, C, nVar+1).
    This enables efficient spatial operations (convolution, pooling) without reshaping.

    Representation:
        x(h, w, c) = V[h, w, c, 0] + sum_{i=1}^{nVar} alpha_i * V[h, w, c, i]
        subject to: C * alpha <= d
                    predicate_lb <= alpha <= predicate_ub

    Attributes:
        V: Basis tensor (H, W, C, nVar+1) where V[:,:,:,0] is center, V[:,:,:,1:] are generators
        C: Constraint matrix (nConstr, nVar)
        d: Constraint vector (nConstr, 1)
        height: Image height (H)
        width: Image width (W)
        num_channels: Number of channels (C)
        dim: Total dimension (H * W * C)
        nVar: Number of predicate variables
        predicate_lb: Lower bounds of predicate variables (nVar, 1)
        predicate_ub: Upper bounds of predicate variables (nVar, 1)
        state_lb: Lower bounds of state variables (dim, 1) - cached
        state_ub: Upper bounds of state variables (dim, 1) - cached
        center: The center image, (H, W, C) (a view of V)
        generators: The generator images, (H, W, C, nVar) (a view of V)
        rounding_radius: One number per pixel, (H, W, C): how far rounding in
            the operations behind this set may have moved a point (0 for a
            set built by the public constructor)
        token: The provenance token, an integer that marks the predicate
            system this set is written over (see Star)
    """

    def __init__(
        self,
        V: np.ndarray,
        C: np.ndarray,
        d: np.ndarray,
        predicate_lb: Optional[np.ndarray] = None,
        predicate_ub: Optional[np.ndarray] = None,
        height: int = 0,
        width: int = 0,
        num_channels: int = 0,
    ) -> None:
        """
        Build an image star from the caller's arrays.

        The arrays are checked and stored as float64 copies in C order, so
        the set does not change when the caller changes an array afterwards
        and its flat view never copies. The set gets a rounding radius of
        zero and a new provenance token.

        Args:
            V: Basis matrix/tensor. Can be:
               - 2D (H*W*C, nVar+1): Will be reshaped to 4D
               - 4D (H, W, C, nVar+1): Used directly
            C: Constraint matrix (nConstr, nVar)
            d: Constraint vector (nConstr, 1) or (nConstr,)
            predicate_lb: Predicate lower bounds (nVar, 1) or (nVar,)
            predicate_ub: Predicate upper bounds (nVar, 1) or (nVar,)
            height: Image height (required if V is 2D)
            width: Image width (required if V is 2D)
            num_channels: Number of channels (required if V is 2D)

        Raises:
            TypeError: an array cannot be read as numbers.
            ValueError: an array holds NaN, V or C holds an infinite entry,
                or the shapes do not fit each other.
        """
        V = float64_copy("V", V, finite=True)
        C = np.zeros((0, 0)) if C is None else float64_copy("C", C, finite=True)
        d = np.zeros((0, 1)) if d is None else float64_copy("d", d)

        # Ensure d is column vector
        if d.ndim == 1:
            d = d.reshape(-1, 1)

        # Handle V dimensionality
        if V.ndim == 2:
            # 2D input - need image dimensions to reshape
            if height <= 0 or width <= 0 or num_channels <= 0:
                raise ValueError(
                    "When V is 2D, height, width, and num_channels must be provided"
                )
            expected_dim = height * width * num_channels
            if V.shape[0] != expected_dim:
                raise ValueError(
                    f"V has {V.shape[0]} rows but image dimensions "
                    f"{height}x{width}x{num_channels} = {expected_dim}"
                )
            # Reshape to 4D (H, W, C, nVar+1)
            V = V.reshape(height, width, num_channels, -1)
        elif V.ndim == 4:
            # If dimensions provided, validate them
            if height > 0 and height != V.shape[0]:
                raise ValueError(f"height={height} doesn't match V shape {V.shape}")
            if width > 0 and width != V.shape[1]:
                raise ValueError(f"width={width} doesn't match V shape {V.shape}")
            if num_channels > 0 and num_channels != V.shape[2]:
                raise ValueError(f"num_channels={num_channels} doesn't match V shape {V.shape}")
        else:
            raise ValueError(f"V must be 2D or 4D, got {V.ndim}D")
        n = V.shape[3] - 1  # Last dimension is nVar+1

        # Validate constraint dimensions
        nC = C.shape[0] if C.size > 0 else 0
        mC = C.shape[1] if C.size > 0 else n
        nd = d.shape[0] if d.size > 0 else 0

        if C.size > 0 and mC != n:
            raise ValueError(
                f"C has {mC} columns but V implies {n} predicate variables"
            )
        if C.size > 0 and nC != nd:
            raise ValueError(
                f"C has {nC} rows but d has {nd} rows"
            )

        # No constraint rows (C omitted or empty): store a (0, nVar) matrix so
        # rows can be stacked onto it (same rule as Star).
        if C.size == 0 and (C.ndim != 2 or C.shape[0] == 0):
            C = np.zeros((0, n))

        # Handle predicate bounds
        if predicate_lb is not None:
            predicate_lb = float64_copy("predicate_lb", predicate_lb).reshape(-1, 1)
            if predicate_lb.shape[0] != n:
                raise ValueError(f"pred_lb size {predicate_lb.shape[0]} != nVar {n}")
        if predicate_ub is not None:
            predicate_ub = float64_copy("predicate_ub", predicate_ub).reshape(-1, 1)
            if predicate_ub.shape[0] != n:
                raise ValueError(f"pred_ub size {predicate_ub.shape[0]} != nVar {n}")

        self._store(V, C, d, predicate_lb, predicate_ub,
                    rounding_radius=np.zeros(V.shape[:3]), token=next_token())

    @classmethod
    def _trusted(cls, V: np.ndarray, C: np.ndarray, d: np.ndarray,
                 predicate_lb: Optional[np.ndarray], predicate_ub: Optional[np.ndarray], *,
                 rounding_radius: np.ndarray, token: int) -> 'ImageStar':
        """An image star over these very arrays: no check and no copy.

        For library code whose arrays are its own, float64 and consistent:
        V (H, W, C, n + 1) in C order, C (rows, n), d (rows, 1), each
        predicate bound (n, 1) or None. The rounding radius, (H, W, C), and
        the provenance token are required, so that no caller drops them.
        """
        star = object.__new__(cls)
        star._store(V, C, d, predicate_lb, predicate_ub,
                    rounding_radius=rounding_radius, token=token)
        return star

    def _store(self, V, C, d, predicate_lb, predicate_ub, *, rounding_radius, token) -> None:
        """Set every attribute of an image star. Both constructors end here."""
        self.V = V
        self.height, self.width, self.num_channels = V.shape[:3]
        self.dim = self.height * self.width * self.num_channels
        self.nVar = V.shape[3] - 1
        self.C = C
        self.d = d
        self.predicate_lb = predicate_lb
        self.predicate_ub = predicate_ub
        self.rounding_radius = rounding_radius
        self.token = token
        # State bounds (computed lazily)
        self.state_lb = None
        self.state_ub = None

    @property
    def center(self) -> np.ndarray:
        """The center image, (H, W, C) (a view of V)."""
        return self.V[..., 0]

    @property
    def generators(self) -> np.ndarray:
        """The generator images, (H, W, C, nVar) (a view of V)."""
        return self.V[..., 1:]

    def __repr__(self) -> str:
        """Return string representation of the ImageStar."""
        return (
            f"ImageStar(height={self.height}, width={self.width}, "
            f"channels={self.num_channels}, nVar={self.nVar})"
        )

    # ======================== Conversion Methods ========================

    def to_star(self) -> 'Star':
        """
        The flat star over the same arrays, entries in the stored order
        (height, width, channel). Nothing is copied.

        It is the same set, so it keeps the rounding radius and the
        provenance token. Star.to_image_star goes back the same way.

        Returns:
            Star object with 2D V matrix (H*W*C, nVar+1)
        """
        return Star._trusted(
            self.V.reshape(-1, self.V.shape[3]), self.C, self.d,
            self.predicate_lb, self.predicate_ub,
            rounding_radius=self.rounding_radius.reshape(-1), token=self.token,
            state_lb=self.state_lb, state_ub=self.state_ub)

    def flatten_to_star(self) -> 'Star':
        """
        Convert ImageStar to Star with CHW ordering (PyTorch Flatten convention).

        This method reorders V from HWC to CHW order to match PyTorch's nn.Flatten().
        Use this when transitioning from convolutional to fully-connected layers.

        Note: This is different from to_star() which uses HWC ordering.
        The rounding radius is reordered with the entries, and the
        provenance token is kept. The kept state bounds are not passed on:
        they are in the stored order.

        Returns:
            Star object with CHW-ordered flattening
        """
        # Transpose from (H, W, C, nVar+1) to (C, H, W, nVar+1)
        V_chw = np.transpose(self.V, (2, 0, 1, 3))

        # Flatten to (C*H*W, nVar+1)
        V_flat = V_chw.reshape(-1, self.V.shape[3])

        return Star._trusted(
            V_flat, self.C, self.d, self.predicate_lb, self.predicate_ub,
            rounding_radius=self.rounding_radius.transpose(2, 0, 1).reshape(-1),
            token=self.token)

    def get_image_shape(self) -> tuple:
        """Get image shape (height, width, channels)."""
        return (self.height, self.width, self.num_channels)

    # ======================== Factory Methods ========================

    @classmethod
    def from_bounds(
        cls,
        lb: np.ndarray,
        ub: np.ndarray,
        height: int,
        width: int,
        num_channels: int
    ) -> 'ImageStar':
        """
        Create ImageStar from image bounds.

        Each pixel becomes an independent predicate variable.

        Args:
            lb: Lower bound image (H, W, C) or flattened (H*W*C,)
            ub: Upper bound image (H, W, C) or flattened (H*W*C,)
            height: Image height
            width: Image width
            num_channels: Number of channels

        Returns:
            ImageStar object
        """
        lb = np.asarray(lb, dtype=np.float64)
        ub = np.asarray(ub, dtype=np.float64)

        # Flatten if needed
        lb_flat = lb.reshape(-1)
        ub_flat = ub.reshape(-1)

        dim = height * width * num_channels
        if lb_flat.shape[0] != dim:
            raise ValueError(
                f"lb has {lb_flat.shape[0]} elements but expected {dim} "
                f"for image {height}x{width}x{num_channels}"
            )
        if ub_flat.shape[0] != dim:
            raise ValueError(f"ub has {ub_flat.shape[0]} elements but expected {dim}")

        # Center and generators (only for dimensions with nonzero range). The
        # half-widths are rounded outward so ``center +- radius`` contains the
        # box exactly; a point dimension keeps its value as the center.
        nonzero_mask = ub_flat != lb_flat
        center, radius = outward_center_radius(lb_flat, ub_flat)
        center = np.where(nonzero_mask, center, lb_flat)
        nVar = int(nonzero_mask.sum())

        if nVar == 0:
            # Point input — no predicates
            V_2d = center.reshape(-1, 1)
            C = np.zeros((0, 0))
            d = np.zeros((0, 1))
            pred_lb = np.zeros((0, 1))
            pred_ub = np.zeros((0, 1))
        else:
            # Build generator columns only for perturbed dimensions
            generators = np.zeros((dim, nVar))
            nonzero_idx = np.where(nonzero_mask)[0]
            for j, idx in enumerate(nonzero_idx):
                generators[idx, j] = radius[idx]

            V_2d = np.hstack([center.reshape(-1, 1), generators])

            # Constraints: each predicate variable in [-1, 1]
            C = np.vstack([np.eye(nVar), -np.eye(nVar)])
            d = np.ones((2 * nVar, 1))
            pred_lb = -np.ones((nVar, 1))
            pred_ub = np.ones((nVar, 1))

        return cls(V_2d, C, d, pred_lb, pred_ub, height, width, num_channels)

    # ======================== Bounds ========================

    def bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every pixel, by LP.

        Answered by the flat star (Star.bounds, which says what the bounds
        rest on).

        Args:
            lp_solver: The solver of the caller's choice; None is the one set
                with n2v.set_lp_solver.

        Returns:
            (lb, ub): two new arrays in image shape, (H, W, C).
        """
        lb, ub = self.to_star().bounds(lp_solver=lp_solver)
        shape = self.get_image_shape()
        return lb.reshape(shape), ub.reshape(shape)

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        The lower and the upper bound of every pixel by interval arithmetic
        over the predicate box, with no LP (Star.estimate_bounds).

        Returns:
            (lb, ub): two new arrays in image shape, (H, W, C).
        """
        lb, ub = self.to_star().estimate_bounds()
        shape = self.get_image_shape()
        return lb.reshape(shape), ub.reshape(shape)

    def estimate_ranges(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        The interval bounds as two columns (dim, 1), pixels in the stored
        order (height, width, channel). Unlike estimate_bounds they are the
        bounds of the stored set alone: the rounding radius is not added.

        It answers as Star.estimate_ranges does: a set without a predicate
        box gets its bounds by LP. The result is also kept on the set
        (state_lb, state_ub).
        """
        flat = self.to_star()
        lb, ub = flat.estimate_ranges()
        self.state_lb, self.state_ub = flat.state_lb, flat.state_ub
        return lb, ub

    def estimate_range(self, index: int) -> Tuple[float, float]:
        """
        The interval bounds of one pixel (Star.estimate_range).

        Args:
            index: The pixel's place in the stored order, 0 to dim - 1

        Returns:
            (lower, upper)
        """
        return self.to_star().estimate_range(index)

    def get_ranges(self, lp_solver: Optional[str] = None,
                   parallel: bool = None,
                   n_workers: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        The LP range of every pixel as two columns (dim, 1), pixels in the
        stored order (height, width, channel). Answered by the flat star
        (Star.get_ranges), and kept on the set (state_lb, state_ub).

        Args:
            lp_solver: LP solver to use
            parallel: If True, use parallel LP solving (None = use global config)
            n_workers: Number of workers (None = use global config)

        Returns:
            Tuple of (lb, ub) arrays, each shape (dim, 1)
        """
        lb, ub = self.to_star().get_ranges(lp_solver=lp_solver, parallel=parallel,
                                           n_workers=n_workers)
        self.state_lb, self.state_ub = lb, ub
        return lb, ub

    def get_range(self, h: int, w: int, c: int,
                  lp_solver: Optional[str] = None) -> Tuple[float, float]:
        """
        The LP range of one pixel (Star.get_range on the flat star).

        Args:
            h: Height index
            w: Width index
            c: Channel index
            lp_solver: LP solver to use

        Returns:
            (min, max), or (None, None) when an LP has no optimum
        """
        if h < 0 or h >= self.height:
            raise ValueError(f"h={h} out of range [0, {self.height})")
        if w < 0 or w >= self.width:
            raise ValueError(f"w={w} out of range [0, {self.width})")
        if c < 0 or c >= self.num_channels:
            raise ValueError(f"c={c} out of range [0, {self.num_channels})")
        index = (h * self.width + w) * self.num_channels + c
        return self.to_star().get_range(index, lp_solver)

    def get_range_flat(self, index: int,
                       lp_solver: Optional[str] = None) -> Tuple[float, float]:
        """
        The LP range of one pixel, named by its place in the stored order.

        Args:
            index: Flattened index (0 to dim-1)
            lp_solver: LP solver to use

        Returns:
            (min, max), or (None, None) when an LP has no optimum
        """
        h = index // (self.width * self.num_channels)
        remainder = index % (self.width * self.num_channels)
        w = remainder // self.num_channels
        c = remainder % self.num_channels
        return self.get_range(h, w, c, lp_solver)

    def _solve_lp_batch(
        self,
        objectives: List[np.ndarray],
        minimize_flags: List[bool],
        lp_solver: Optional[str] = None,
    ) -> List[Optional[float]]:
        """The optima of several objectives over the predicate system
        (Star._solve_lp_batch on the flat star)."""
        return self.to_star()._solve_lp_batch(objectives, minimize_flags, lp_solver)

    def _solve_lp(
        self, f: np.ndarray, minimize: bool = True,
        lp_solver: Optional[str] = None,
    ) -> Optional[float]:
        """The optimum of one objective over the predicate system
        (Star._solve_lp on the flat star)."""
        return self.to_star()._solve_lp(f, minimize, lp_solver)

    # ======================== Evaluation Methods ========================

    def evaluate(self, pred_val: np.ndarray) -> np.ndarray:
        """
        Evaluate the ImageStar at specific predicate values.

        Args:
            pred_val: Predicate values, shape (nVar,) or (nVar, 1)

        Returns:
            Image of shape (height, width, num_channels)

        Raises:
            ValueError: If pred_val has wrong dimension
        """
        pred_val = np.asarray(pred_val, dtype=np.float64).flatten()
        if pred_val.shape[0] != self.nVar:
            raise ValueError(
                f"Predicate vector has {pred_val.shape[0]} elements, expected {self.nVar}"
            )

        # Vectorized evaluation using einsum
        center = self.V[:, :, :, 0]        # (H, W, C)
        generators = self.V[:, :, :, 1:]   # (H, W, C, nVar)

        image = center + np.einsum('hwcn,n->hwc', generators, pred_val)
        return image

    def contains(self, points: np.ndarray, *, tol: float = 0.0,
                 lp_solver: Optional[str] = None) -> Union[bool, np.ndarray]:
        """
        Whether images lie in the set (Star.contains on the flat star).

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
        inside = self.to_star().contains(rows, tol=tol, lp_solver=lp_solver)
        return bool(inside[0]) if one_image else inside

    # ======================== Sampling Methods ========================

    def sample(self, n: int, *, seed: Optional[int] = None) -> np.ndarray:
        """
        Draw up to n images of the set (Star.sample on the flat star).

        Args:
            n: Number of images at most
            seed: Seed of the draw; the same seed gives the same images

        Returns:
            The images, (k, height, width, channels) with k <= n.

        Raises:
            ValueError: n is negative, or the set has no finite predicate box
                and none can be proven.
        """
        return self.to_star().sample(n, seed=seed).reshape((-1,) + self.shape)

    # ======================== Set Operations ========================

    def is_empty(self, *, lp_solver: Optional[str] = None) -> bool:
        """
        Whether the set has no point (Star.is_empty on the flat star: True
        only with a proof).

        Args:
            lp_solver: The solver of the caller's choice; None is the one set
                with n2v.set_lp_solver.
        """
        return self.to_star().is_empty(lp_solver=lp_solver)

    def is_empty_set(self, lp_solver: Optional[str] = None) -> bool:
        """The older name of `is_empty`."""
        return self.is_empty(lp_solver=lp_solver)

    def with_finite_predicate_box(self, *, lp_solver: Optional[str] = None) -> Tuple['ImageStar', bool]:
        """This set over a finite predicate box, or the proof that it is empty
        (Star.with_finite_predicate_box on the flat star).

        An image star whose predicate box is finite is returned as it is, with
        no LP. Otherwise the new image star is the same set: it shares the
        arrays of this one and keeps all its attributes but the box.

        Args:
            lp_solver: The solver of the second solve of each side (None is
                the one set with n2v.set_lp_solver).

        Returns:
            `(image_star, empty)`. `empty` is True only with a proof that the
            set has no point, and the image star is then this one.

        Raises:
            ValueError: no proven finite box exists, or the box or the rows
                hold NaN.
        """
        flat = self.to_star()
        star, empty = flat.with_finite_predicate_box(lp_solver=lp_solver)
        if star is flat:
            return self, empty
        image = copy.copy(self)
        image.predicate_lb = star.predicate_lb
        image.predicate_ub = star.predicate_ub
        return image, False

    def affine_map(self, W: np.ndarray, b: Optional[np.ndarray] = None) -> 'ImageStar':
        """
        The image of the set under a map that keeps the image shape.

        A one-dimensional W holds one factor per entry, in the stored order
        (height, width, channel): x -> W * x + b, entry by entry. A square
        matrix W is applied to the flat view in that order: x -> W x + b.
        A spatial map (a convolution) is a layer operation, not this method.

        The new arrays are computed in float64; their rounding is bounded
        and added to the rounding radius (n2v.sets._rounding). The predicate
        system is unchanged, so the result keeps the provenance token.

        Args:
            W: dim factors, or a matrix (dim, dim)
            b: The bias as an image (H, W, C), or flat (a vector or a column
                of dim entries) in the stored order; optional

        Returns:
            New ImageStar of the same shape

        Raises:
            ValueError: W is neither dim factors nor a (dim, dim) matrix (a
                matrix that is not square would change the image shape), b
                is neither an image of this shape nor flat with dim entries,
                W or b holds NaN or an infinite entry, or an entry of the
                result overflows.
        """
        W = np.asarray(W, dtype=np.float64)
        shape = self.get_image_shape()
        if W.shape not in ((self.dim,), (self.dim, self.dim)):
            raise ValueError(
                f"W must hold {self.dim} factors or be a ({self.dim}, {self.dim}) matrix, "
                f"got an array of shape {W.shape}")
        if b is not None:
            b = np.asarray(b, dtype=np.float64)
            if b.shape not in (shape, (self.dim,), (self.dim, 1)):
                raise ValueError(
                    f"b must be an image of shape {shape} or flat with {self.dim} entries, "
                    f"got an array of shape {b.shape}")
            b = b.reshape(-1)
        flat = self.to_star()
        if W.ndim == 2:
            return flat.affine_map(W, b).to_image_star(*shape)

        if not np.all(np.isfinite(W)) or (b is not None and not np.all(np.isfinite(b))):
            raise ValueError("W and b must not hold NaN or an infinite entry")
        with np.errstate(over='ignore', invalid='ignore'):
            new_V = flat.V * W[:, np.newaxis]
            if b is not None:
                new_V[:, 0] += b
        if not np.all(np.isfinite(new_V)):
            raise ValueError("The image of the set under this map has an entry that overflows")
        magnitude, weight = flat._term_magnitude()
        radius = radius_after_scaling(W, b, magnitude, weight, flat.rounding_radius)
        return ImageStar._trusted(new_V.reshape(self.V.shape), self.C, self.d,
                                  self.predicate_lb, self.predicate_ub,
                                  rounding_radius=radius.reshape(shape), token=self.token)

    def minkowski_sum(self, other: 'ImageStar') -> 'ImageStar':
        """
        Compute Minkowski sum with another ImageStar.

        Delegates to Star.minkowski_sum() and converts back.

        Args:
            other: Another ImageStar with same dimensions

        Returns:
            New ImageStar representing the Minkowski sum
        """
        if not isinstance(other, ImageStar):
            raise TypeError("Can only compute Minkowski sum with another ImageStar")
        if self.get_image_shape() != other.get_image_shape():
            raise ValueError(
                f"Shape mismatch: {self.get_image_shape()} vs {other.get_image_shape()}"
            )

        # Convert to Stars, compute, convert back
        s1 = self.to_star()
        s2 = other.to_star()
        result = s1.minkowski_sum(s2)

        # Convert back to ImageStar
        return result.to_image_star(self.height, self.width, self.num_channels)

    def convex_hull(self, other: 'ImageStar') -> 'ImageStar':
        """
        Compute over-approximation of convex hull with another ImageStar.

        Delegates to Star.convex_hull() and converts back.

        Args:
            other: Another ImageStar with same dimensions

        Returns:
            New ImageStar over-approximating the convex hull
        """
        if not isinstance(other, ImageStar):
            raise TypeError("Can only compute convex hull with another ImageStar")
        if self.get_image_shape() != other.get_image_shape():
            raise ValueError(
                f"Shape mismatch: {self.get_image_shape()} vs {other.get_image_shape()}"
            )

        s1 = self.to_star()
        s2 = other.to_star()
        result = s1.convex_hull(s2)

        return result.to_image_star(self.height, self.width, self.num_channels)

    def intersect_half_space(self, H: np.ndarray, g: np.ndarray) -> 'ImageStar':
        """
        Intersect ImageStar with half-space: H*x <= g.

        Delegates to Star.intersect_half_space() and converts back.

        Args:
            H: Half-space matrix
            g: Half-space vector

        Returns:
            New ImageStar representing the intersection
        """
        star = self.to_star()
        result = star.intersect_half_space(H, g)

        return result.to_image_star(self.height, self.width, self.num_channels)
