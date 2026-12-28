"""
Probabilistic set representation for flow-based conformal reachability.

Represents the implicit set ``{y : score(y) <= threshold}`` with a
probabilistic coverage guarantee from conformal inference.

Coordinate-frame convention
---------------------------

Flow-matching reachability trains the flow on *whitened* outputs to keep
the source-to-target bridge well-conditioned (see the discussion in
``n2v.probabilistic.flow.reach`` for why this matters numerically).
Consequently the calibrated level set ``{y_white : score(y_white) <= q}``
is defined in whitened coordinates, not the raw output coordinates that
specs are written in.

To bridge the two frames, :class:`ProbabilisticSet` optionally carries
an :class:`AffineTransform` describing the per-dimension whitening:
``y_white = (y_raw - mean) / std``. Callers that work in raw output
coordinates (e.g. the spec-disjointness check in
:func:`n2v.utils.verify_specification.verify_specification`) use the
transform to map raw inputs into the frame the set lives in. When
``affine_transform`` is ``None`` the set is already in raw coordinates;
this is the case for synthetic-network examples where no whitening was
applied during training.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Tuple, List, Optional

import numpy as np
import torch

from n2v.probabilistic._draws import check_width
from n2v.probabilistic.flow.scores import FlowScore, NonconformityScore
from n2v.probabilistic.flow.calibrate import compute_guarantee
from n2v.sets.halfspace import HalfSpace

# Keeps the draws of estimate_coverage apart from those of flow_reach, which
# uses the seed itself.
_COVERAGE_STREAM = 0x636F7665


@dataclass(frozen=True)
class AffineTransform:
    """Per-dimension shift+scale transform for output-space whitening.

    Encodes the coordinate transform ``y_white = (y_raw - mean) / std``
    used by :class:`ProbabilisticSet` to bridge raw network outputs and
    the whitened frame the flow was trained in. Both arrays are flat 1-D
    of length equal to the network output dimensionality.

    Attributes:
        mean: Per-dimension shift; the empirical mean of training outputs.
            Shape ``(d,)``.
        std: Per-dimension scale; the empirical std of training outputs.
            Shape ``(d,)``. All entries strictly positive (the constructor
            rejects zero/negative entries — degenerate dimensions should
            be flattened upstream, not silently divided by epsilon).

    Example:
        >>> at = AffineTransform(mean=np.zeros(3), std=np.ones(3))
        >>> at.whiten(np.array([1., 2., 3.]))      # identity
        array([1., 2., 3.])
        >>> at = AffineTransform(mean=np.array([0., 1., 0.]),
        ...                      std=np.array([1., 2., 1.]))
        >>> at.unwhiten(at.whiten(np.array([5., 7., 9.])))   # round-trip
        array([5., 7., 9.])
    """

    mean: np.ndarray
    std: np.ndarray

    def __post_init__(self):
        mean = np.asarray(self.mean, dtype=np.float64).flatten()
        std = np.asarray(self.std, dtype=np.float64).flatten()
        if mean.shape != std.shape:
            raise ValueError(
                f"AffineTransform: mean.shape ({mean.shape}) and "
                f"std.shape ({std.shape}) must match"
            )
        if mean.ndim != 1:
            raise ValueError(
                f"AffineTransform: mean and std must be 1-D, got shape "
                f"{mean.shape}"
            )
        if not np.all(std > 0):
            raise ValueError(
                "AffineTransform: std must be strictly positive in every "
                "dimension (degenerate dims should be flattened upstream)"
            )
        # Replace with the normalised float64 1-D versions.
        object.__setattr__(self, 'mean', mean)
        object.__setattr__(self, 'std', std)

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    def whiten(self, y_raw: np.ndarray) -> np.ndarray:
        """Map raw outputs to whitened coordinates: ``(y_raw - mean) / std``.

        Accepts either a single point ``(d,)`` or a batch ``(N, d)``.
        Returns the same shape.
        """
        return (np.asarray(y_raw) - self.mean) / self.std

    def unwhiten(self, y_white: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`whiten`: ``y_white * std + mean``."""
        return np.asarray(y_white) * self.std + self.mean

    def transform_halfspace(self, hs: HalfSpace) -> HalfSpace:
        """Express a halfspace ``G·y_raw <= g`` in whitened coordinates.

        Substituting ``y_raw = mean + std * y_white`` into ``G·y_raw <= g``
        gives ``(G * std)·y_white <= g - G·mean``. Returns a new
        :class:`HalfSpace` carrying the transformed ``(G, g)`` pair.

        Compute each offset exactly before rounding upward so cancellation
        cannot shrink the unsafe region. The scaled coefficients still
        round to float64, so the transformed row is an outer bound only
        when those products are exact.
        """
        if hs.dim != self.dim:
            raise ValueError("Halfspace and whitening dimensions differ")
        g_white = []
        for row, rhs in zip(hs.G, hs.g.ravel()):
            offset = Fraction(rhs) - sum(Fraction(row[j]) * Fraction(self.mean[j])
                                         for j in np.flatnonzero(row))
            rounded = float(offset)
            if Fraction(rounded) < offset:
                rounded = np.nextafter(rounded, np.inf)
            g_white.append(rounded)
        return HalfSpace(hs.G * self.std, g_white, strict=hs.strict)


class ProbabilisticSet:
    """Implicit set ``{y : score(y) <= threshold}`` with a probabilistic guarantee.

    Works with any :class:`NonconformityScore`, allowing direct comparison
    of hyperrectangular, ellipsoidal, ball, and flow-based reach sets.

    Coverage guarantee (conformal inference):
        ``Pr[ Pr[f(x) in this set] > 1 - epsilon ] > confidence``

    Coordinate-frame contract:
        The set is defined in the coordinates ``score_fn`` operates in.
        For flow-based sets that's the *whitened* output space (see the
        module-level ``Coordinate-frame convention`` docstring above).
        Raw-coordinate inputs (e.g. user-provided VNN-LIB spec
        halfspaces) must be transformed via :attr:`affine_transform`
        before membership / disjointness tests.

        If ``affine_transform`` is ``None`` the set is in raw
        coordinates and no transformation is needed (typical for
        synthetic test networks that don't need whitening).

    Args:
        score_fn: :class:`NonconformityScore` instance defining the
            implicit set's score function.
        threshold: Calibrated threshold ``q`` from conformal inference.
        m: Calibration set size.
        ell: Rank parameter (``ell``-th smallest score is used as ``q``).
        epsilon: Miscoverage level — the guarantee is
            ``Pr[f(x) in set] > 1 - epsilon`` with confidence below.
        dim: Output dimensionality.
        affine_transform: Optional :class:`AffineTransform` describing
            the per-dim shift+scale relating raw network outputs to the
            coordinate frame the set lives in. ``None`` means the set
            is already in raw coordinates. Default ``None`` for backwards
            compatibility with callers that don't whiten.
    """

    # Read by is_probabilistic() of n2v.sets.base.
    _n2v_probabilistic = True

    def __init__(
        self,
        score_fn: NonconformityScore,
        threshold: float,
        m: int,
        ell: int,
        epsilon: float,
        dim: int,
        affine_transform: Optional[AffineTransform] = None,
    ):
        self.score_fn = score_fn
        self.threshold = threshold
        self.m = m
        self.ell = ell
        self.epsilon = epsilon
        self.dim = dim
        self.affine_transform = affine_transform

        coverage, confidence = compute_guarantee(m, ell, epsilon)
        self.coverage = coverage
        self.confidence = confidence

    @property
    def flow_score(self) -> Optional[FlowScore]:
        """The score when the set is a ball in the latent space of a flow, else None.

        Only a :class:`FlowScore` itself is the latent norm. A score that is
        derived from it, such as ``LogDetFlowScore``, has another threshold.
        """
        return self.score_fn if type(self.score_fn) is FlowScore else None

    def contains(self, y: torch.Tensor) -> torch.Tensor:
        """
        Check membership: is score(y) <= threshold?

        Args:
            y: (batch, d) tensor of points.

        Returns:
            (batch,) boolean tensor.
        """
        scores = self.score_fn(y)
        return scores <= self.threshold

    def estimate_volume(
        self,
        n_samples: int = 1_000_000,
        bounding_box: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[float, float]:
        """
        Estimate volume of the set via Monte Carlo sampling.

        Args:
            n_samples: Number of MC samples.
            bounding_box: (low, high) tensors defining the sampling region.
                If None, uses a heuristic based on the threshold.

        Returns:
            (volume_estimate, standard_error)
        """
        if bounding_box is not None:
            low, high = bounding_box
            samples = (
                torch.rand(n_samples, self.dim) * (high - low) + low
            )
            sampling_volume = (high - low).prod().item()
        else:
            radius = self.threshold * 3.0
            samples = (
                torch.rand(n_samples, self.dim) * 2 * radius - radius
            )
            sampling_volume = (2 * radius) ** self.dim

        with torch.no_grad():
            inside = self.contains(samples).float()

        frac = inside.mean().item()
        volume = frac * sampling_volume
        std_err = inside.std().item() / np.sqrt(n_samples) * sampling_volume

        return volume, std_err

    def boundary_2d(
        self,
        resolution: int = 200,
        bounds: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> List[np.ndarray]:
        """
        Extract the 2D boundary contour of the set.

        Evaluates the score on a grid and extracts the contour
        at the threshold level.

        Args:
            resolution: Grid resolution per dimension.
            bounds: (low, high) tensors for the grid extent.
                If None, uses a heuristic.

        Returns:
            List of (N, 2) numpy arrays, each a contour path.

        Raises:
            ValueError: If dim != 2.
        """
        if self.dim != 2:
            raise ValueError(
                f"boundary_2d only works for dim=2, got dim={self.dim}"
            )

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if bounds is not None:
            low, high = bounds
            x_min, y_min = low[0].item(), low[1].item()
            x_max, y_max = high[0].item(), high[1].item()
        else:
            r = self.threshold * 3.0
            x_min, y_min = -r, -r
            x_max, y_max = r, r

        xs = np.linspace(x_min, x_max, resolution)
        ys = np.linspace(y_min, y_max, resolution)
        xx, yy = np.meshgrid(xs, ys)
        grid_points = torch.tensor(
            np.stack([xx.ravel(), yy.ravel()], axis=1),
            dtype=torch.float32,
        )

        with torch.no_grad():
            scores = self.score_fn(grid_points).numpy()

        zz = scores.reshape(resolution, resolution)

        # Use matplotlib contour to extract paths
        fig, ax = plt.subplots()
        cs = ax.contour(xx, yy, zz, levels=[self.threshold])

        paths = []
        for seg_list in cs.allsegs:
            for seg in seg_list:
                arr = np.asarray(seg)
                if arr.ndim == 2 and arr.shape[0] > 0:
                    paths.append(arr)

        plt.close(fig)

        return paths

    def estimate_coverage(
        self,
        model,
        input_box,
        n_test: int = 2000,
        seed: Optional[int] = None,
    ) -> float:
        """Empirical coverage on uniform samples from ``input_box``.

        Samples ``n_test`` points uniformly from ``input_box``, forwards
        them through ``model`` to get outputs, applies the set's
        ``affine_transform`` (when present) to bring outputs into the
        set's coordinate frame, and returns the fraction inside the set
        (i.e. the fraction of test samples ``y`` satisfying
        ``score(y_whitened) <= threshold``).

        This is a *diagnostic* — it does not produce the conformal
        guarantee (which is fixed by the calibration parameters
        ``(m, ell, epsilon)``). It's useful for sanity-checking that
        the calibrated set behaves as expected on a held-out sample.

        Args:
            model: A numpy callable (``y_np = model(x_np)``, any
                framework) or a PyTorch ``nn.Module`` (device-aware
                forward).
            input_box: :class:`n2v.sets.Box` to sample inputs from
                uniformly.
            n_test: Number of test samples. Default ``2000``.
            seed: RNG seed for the sample. Default ``None`` (uses 0). The
                draws differ from those of ``flow_reach`` with the same
                seed, so they are new to the set.

        Returns:
            Fraction (in ``[0, 1]``) of test samples whose output lies
            in the probabilistic set.
        """
        import torch.nn as nn
        from n2v.probabilistic.flow.sampling import sample_box

        stream = np.random.SeedSequence([(seed or 0) % 2**64, _COVERAGE_STREAM])
        seed = int(stream.generate_state(1, np.uint64)[0] >> np.uint64(1))

        # Sample uniformly from input_box. ``Box`` stores lb/ub as
        # column vectors; flatten to 1-D for ``sample_box``.
        # The draws are computed in float64 and only then rounded for the model.
        check_width(input_box, np.float32, flow=True)
        lb_t = torch.as_tensor(np.asarray(input_box.lb, dtype=np.float64).reshape(-1))
        ub_t = torch.as_tensor(np.asarray(input_box.ub, dtype=np.float64).reshape(-1))
        x_te = sample_box(lb_t, ub_t, n_samples=n_test,
                          seed=0 if seed is None else seed).float()

        # Forward through model (device-aware for nn.Module, numpy
        # round-trip for arbitrary callable).
        if isinstance(model, nn.Module):
            with torch.no_grad():
                try:
                    target_device = next(model.parameters()).device
                except StopIteration:
                    try:
                        target_device = next(model.buffers()).device
                    except StopIteration:
                        target_device = torch.device('cpu')
                y_te = model(x_te.to(target_device))
        else:
            y_np = model(x_te.detach().cpu().numpy())
            y_te = torch.as_tensor(y_np, dtype=torch.float32)

        # Bring into the set's coordinate frame.
        if self.affine_transform is not None:
            y_mean = torch.as_tensor(
                self.affine_transform.mean, dtype=torch.float32,
            ).to(y_te.device)
            y_std = torch.as_tensor(
                self.affine_transform.std, dtype=torch.float32,
            ).to(y_te.device)
            y_te = (y_te - y_mean) / y_std

        return self.contains(y_te).float().mean().item()

    def get_guarantee(self) -> Tuple[float, float]:
        """
        Get the probabilistic guarantee.

        Returns:
            (coverage, confidence) where coverage = 1-epsilon.
        """
        return (self.coverage, self.confidence)

    def __repr__(self) -> str:
        return (
            f"ProbabilisticSet(dim={self.dim}, "
            f"threshold={self.threshold:.4f}, "
            f"coverage={self.coverage:.4f}, "
            f"confidence={self.confidence:.4f})"
        )
