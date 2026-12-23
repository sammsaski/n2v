"""
Kolmogorov-Arnold Network (KAN) layers.

A KAN layer puts a learnable univariate function on every edge and sums them::

    y_q = sum_p phi_{q,p}(x_p),
    phi_{q,p}(x) = base_weight[q,p] * silu(x) + sum_i spline_weight[q,p,i] * B_i(x)

with ``B_i`` the B-splines of order ``k`` on the knots ``grid[p]``.  Unlike a
ReLU network, the nonlinearity sits on the edges and comes *before* the sum.

Two facts matter for verification and are easy to get wrong:

* **The grid is part of the function.** Two KANs with equal weights and
  different grids are different networks, so ``grid`` is a buffer and is saved
  with the state dict.
* **The spline part is zero outside the extended grid.** It is not extrapolated
  or clamped.  An input that leaves the grid is still handled soundly by every
  reachability method here, because they all use this same definition.
"""

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from n2v.utils.model_preprocessing import refuse_changed_forward


class KANLinear(nn.Module):
    """One fully connected KAN layer.

    The parameter layout matches the widely used ``efficient-kan`` layer, so its
    checkpoints map over directly (see :func:`n2v.utils.convert_kan`).

    Args:
        in_features: Number of inputs.
        out_features: Number of outputs.
        grid_size: Number of knot cells ``G`` inside ``grid_range``.
        spline_order: B-spline order ``k >= 1``. ``k = 1`` with
            ``use_base=False`` makes the layer piecewise affine, which is the
            case ``method='exact'`` handles exactly.
        use_base: Include the ``base_weight * silu(x)`` branch.
        grid_range: Interval covered by the grid before the ``k`` extra knots
            on each side.

    Attributes:
        grid: Buffer of shape ``(in_features, G + 2k + 1)``. Knots are per input
            and need not be uniform, only strictly increasing.
        spline_weight: Parameter of shape ``(out_features, in_features, G + k)``.
        base_weight: Parameter of shape ``(out_features, in_features)``, or
            ``None``.

    Example:
        >>> layer = KANLinear(2, 5, grid_size=5, spline_order=3)
        >>> layer(torch.rand(8, 2)).shape
        torch.Size([8, 5])
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        use_base: bool = True,
        grid_range: Tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        super().__init__()
        if spline_order < 1:
            raise ValueError(
                f"spline_order must be >= 1, got {spline_order}: an order-0 "
                f"spline is discontinuous at its knots")
        if grid_size < 1:
            raise ValueError(f"grid_size must be >= 1, got {grid_size}")
        lo, hi = float(grid_range[0]), float(grid_range[1])
        if not lo < hi:
            raise ValueError(f"grid_range must be increasing, got {grid_range}")

        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # G + k basis functions of order k need G + 2k + 1 knots, k of them beyond each end.
        step = (hi - lo) / grid_size
        knots = lo + step * torch.arange(
            -spline_order, grid_size + spline_order + 1, dtype=torch.get_default_dtype())
        self.register_buffer("grid", knots.repeat(in_features, 1))
        self.spline_weight = nn.Parameter(
            0.1 * torch.randn(out_features, in_features, grid_size + spline_order))
        if use_base:
            self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
            nn.init.kaiming_uniform_(self.base_weight, a=5 ** 0.5)
        else:
            self.register_parameter("base_weight", None)

    @property
    def is_piecewise_affine(self) -> bool:
        """True when exact star reachability applies (order 1, no base branch)."""
        return self.spline_order == 1 and self.base_weight is None

    def basis(self, x: torch.Tensor) -> torch.Tensor:
        """B-spline basis values, shape ``(batch, in_features, G + k)``."""
        t = self.grid
        x = x.unsqueeze(-1)
        # Cox-de Boor recursion. Order 0 marks the cell of x, and every round raises the
        # order by one. Outside the knots all basis functions are 0, so the spline is 0
        # there.
        b = ((x >= t[:, :-1]) & (x < t[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            left = (x - t[:, :-(k + 1)]) / (t[:, k:-1] - t[:, :-(k + 1)])
            right = (t[:, k + 1:] - x) / (t[:, k + 1:] - t[:, 1:-k])
            b = left * b[..., :-1] + right * b[..., 1:]
        return b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The layer on inputs of shape ``(..., in_features)``."""
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"KANLinear expects {self.in_features} input features, "
                f"got shape {tuple(x.shape)}")
        lead = x.shape[:-1]
        x = x.reshape(-1, self.in_features)
        y = torch.einsum("bpi,qpi->bq", self.basis(x), self.spline_weight)
        if self.base_weight is not None:
            y = y + F.linear(F.silu(x), self.base_weight)
        return y.reshape(*lead, self.out_features)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"grid_size={self.grid_size}, spline_order={self.spline_order}, "
                f"use_base={self.base_weight is not None}")


def sequential_layers(model: nn.Module) -> List[nn.Module]:
    """The layers of a possibly nested ``nn.Sequential``, in order.

    Raises:
        NotImplementedError: If a module overrides ``forward`` or has a forward
            hook: its layers alone do not say what it computes.
    """
    refuse_changed_forward(model)
    if not str(getattr(model.forward, "__module__", "")).startswith(("torch.", "n2v.")):
        raise NotImplementedError(
            f"{type(model).__name__} defines its own forward(), so its layers alone "
            f"do not say what it computes; write the network as a plain nn.Sequential")
    if isinstance(model, nn.Sequential):
        return [x for child in model for x in sequential_layers(child)]
    return [model]


class KAN(nn.Sequential):
    """A stack of :class:`KANLinear` layers.

    Being an ``nn.Sequential``, it can be sliced, or unpacked into a larger
    model next to any other layer: ``nn.Sequential(nn.Linear(3, 2), *kan)``.

    Args:
        widths: Layer widths ``[n_in, ..., n_out]``.
        **kwargs: Passed to every :class:`KANLinear`.

    Example:
        >>> net = n2v.NeuralNetwork(KAN([2, 5, 1], spline_order=1, use_base=False))
        >>> stars = net.reach(Star.from_bounds([0, 0], [0.2, 0.2]), method='exact')
    """

    def __init__(self, widths: Sequence[int], **kwargs) -> None:
        if len(widths) < 2:
            raise ValueError("KAN needs at least an input and an output width")
        super().__init__(*(KANLinear(a, b, **kwargs)
                           for a, b in zip(widths[:-1], widths[1:])))

    @classmethod
    def from_layers(cls, layers: List[KANLinear]) -> "KAN":
        """Wrap existing layers, which may differ in grid and order."""
        net = cls.__new__(cls)
        nn.Sequential.__init__(net, *layers)
        return net

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return KAN.from_layers(list(self)[idx])
        return super().__getitem__(idx)
