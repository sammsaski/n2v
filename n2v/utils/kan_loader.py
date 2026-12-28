"""
Load and convert Kolmogorov-Arnold networks.

* :func:`load_kan` / :func:`save_kan`: the ``.npz`` layout of the KAN
  verification benchmark (Wooding and Johnson, ICLR 2027), which stores the grid
  next to the weights because the grid is part of the function, or a ``.mat``
  file that NNV's ``load_KAN_from_mat`` reads as well.
* :func:`convert_kan`: turn an ``efficient-kan`` or ``pykan`` model into an
  :class:`n2v.nn.KAN`.  Neither package has to be installed to import this file.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Union

import numpy as np
import torch
import torch.nn as nn

if TYPE_CHECKING:
    from n2v.nn.kan import KAN, KANLinear

# n2v.nn imports n2v.sets, which imports n2v.utils: the layer classes are
# therefore imported inside the functions that need them.


def load_kan(path: Union[str, Path]) -> "KAN":
    """
    Load a KAN from an ``.npz`` or ``.mat`` file.

    Args:
        path: For ``.mat``, a file written by :func:`save_kan`. For ``.npz``, a
            file with ``n_layers`` and, per layer ``i``, ``coef{i}`` of shape
            ``(n_out, n_in, G + k)``, ``base{i}`` of shape ``(n_out, n_in)`` and
            ``meta{i} = [n_in, n_out, grid_min, grid_max, G, k, use_base]``. An
            optional ``grid{i}`` overrides the uniform grid of ``meta{i}``.
            Other keys are ignored.

    Returns:
        The network in float64 and evaluation mode.
    """
    from n2v.nn.kan import KAN, KANLinear
    if Path(path).suffix == ".mat":
        return _load_mat(path)
    layers = []
    with np.load(path, allow_pickle=False) as z:
        if "n_layers" not in z.files:
            raise ValueError(f"{path} is not a KAN file: it has no 'n_layers'")
        for i in range(int(np.ravel(z["n_layers"])[0])):
            n_in, n_out, lo, hi, cells, order, use_base = z[f"meta{i}"].ravel()
            layer = KANLinear(int(n_in), int(n_out), int(cells), int(order),
                              bool(use_base), (float(lo), float(hi))).double()
            grid = z[f"grid{i}"] if f"grid{i}" in z.files else None
            _fill(layer, z[f"coef{i}"], z[f"base{i}"] if use_base else None, grid)
            if grid is None:
                # in float64 from the start, not widened from float32
                step = (float(hi) - float(lo)) / int(cells)
                knots = float(lo) + step * np.arange(-int(order), int(cells) + int(order) + 1)
                layer.grid.copy_(torch.as_tensor(knots).expand_as(layer.grid))
            layers.append(layer)
    return KAN.from_layers(layers).eval()


def save_kan(model: nn.Module, path: Union[str, Path]) -> None:
    """Write a sequence of :class:`KANLinear` layers for :func:`load_kan`.

    The suffix of ``path`` selects the format. A ``.mat`` file holds one cell per
    layer in ``coef`` (outputs x inputs x basis functions), ``grid`` (inputs x
    knots) and ``base`` (empty without base branch), and the spline orders in
    ``order``. NNV loads it with ``load_KAN_from_mat``.
    """
    from n2v.nn.kan import KANLinear, sequential_layers
    layers = sequential_layers(model)
    if not all(isinstance(m, KANLinear) for m in layers):
        raise TypeError("save_kan writes networks made of KANLinear layers only")
    if Path(path).suffix == ".mat":
        return _save_mat(layers, path)
    out = {"n_layers": np.array(len(layers))}
    for i, m in enumerate(layers):
        g = m.grid.detach().cpu().double().numpy()
        k = m.spline_order
        out[f"coef{i}"] = m.spline_weight.detach().cpu().double().numpy()
        out[f"base{i}"] = (np.zeros((m.out_features, m.in_features))
                           if m.base_weight is None
                           else m.base_weight.detach().cpu().double().numpy())
        out[f"grid{i}"] = g
        out[f"meta{i}"] = np.array([m.in_features, m.out_features, g[0, k], g[0, -k - 1],
                                    m.grid_size, k, m.base_weight is not None], float)
    np.savez_compressed(path, **out)


def _save_mat(layers, path) -> None:
    """The ``.mat`` format of :func:`save_kan`, which NNV reads."""
    from scipy.io import savemat

    def cells(arrays):
        """Arrays of different shapes as a MATLAB cell array, empty for ``None``."""
        out = np.empty((1, len(arrays)), dtype=object)
        for i, a in enumerate(arrays):
            out[0, i] = (np.zeros((0, 0)) if a is None
                         else a.detach().cpu().double().numpy())
        return out
    savemat(path, {"coef": cells([m.spline_weight for m in layers]),
                   "grid": cells([m.grid for m in layers]),
                   "base": cells([m.base_weight for m in layers]),
                   "order": np.array([[float(m.spline_order) for m in layers]])},
            do_compression=True)


def _load_mat(path) -> "KAN":
    """Read what :func:`_save_mat` wrote."""
    from scipy.io import loadmat
    from n2v.nn.kan import KAN, KANLinear
    z = loadmat(path)
    if not all(k in z for k in ("coef", "grid", "base", "order")):
        raise ValueError(f"{path} is not a KAN file: it needs the variables "
                         f"coef, grid, base and order")
    layers = []
    for coef, grid, base, order in zip(z["coef"].ravel(), z["grid"].ravel(),
                                       z["base"].ravel(), z["order"].ravel()):
        k = int(order)
        layer = KANLinear(coef.shape[1], coef.shape[0], coef.shape[2] - k, k,
                          base.size > 0).double()
        _fill(layer, coef, base if base.size else None, grid)
        layers.append(layer)
    return KAN.from_layers(layers).eval()


def convert_kan(model: nn.Module) -> nn.Sequential:
    """
    Convert a trained KAN from another library.

    Supported sources, recognised by their attributes:

    * **efficient-kan** ``KAN``: B-splines plus a SiLU branch, with or without the
      separate spline scaler.
    * **pykan** ``KAN``: B-splines plus a SiLU branch, with masks, scales and node
      affine maps folded in.  Symbolic edges and multiplication nodes are refused.

    Anything that would change the function raises instead of being dropped.

    Args:
        model: The source model.

    Returns:
        ``nn.Sequential`` of :class:`KANLinear` (and ``nn.Linear`` where pykan
        applies a node bias), in the source's precision and evaluation mode.

    Example:
        >>> net = n2v.NeuralNetwork(convert_kan(trained_efficient_kan))
    """
    from n2v.nn.kan import KAN
    if hasattr(model, "act_fun") and hasattr(model, "symbolic_fun"):
        return _from_pykan(model)
    layers = list(getattr(model, "layers", None) or [model])
    if all(hasattr(m, a) for m in layers for a in
           ("grid", "spline_weight", "base_weight", "spline_order", "grid_size")):
        return KAN.from_layers([_from_efficient(m) for m in layers]).eval()
    raise TypeError(
        f"do not know how to convert {type(model).__name__}; supported are "
        f"efficient-kan and pykan models. Other KANs can be assembled from "
        f"n2v.nn.KANLinear layers directly.")


def _fill(layer, coef, base, grid=None):
    """Copy parameters into ``layer``. ``copy_`` checks their shapes."""
    with torch.no_grad():
        layer.spline_weight.copy_(torch.as_tensor(coef))
        if base is not None:
            layer.base_weight.copy_(torch.as_tensor(base))
        if grid is not None:
            layer.grid.copy_(torch.as_tensor(grid))


def _require_silu(fn):
    """Refuse any other base function, as :class:`KANLinear` has SiLU built in."""
    if isinstance(fn, nn.SiLU) or (isinstance(fn, type) and issubclass(fn, nn.SiLU)):
        return
    raise NotImplementedError(
        f"only a SiLU base branch is supported, the model uses {fn!r}")


def _from_efficient(m) -> "KANLinear":
    """One efficient-kan layer, with its spline scaler multiplied into the weights."""
    from n2v.nn.kan import KANLinear
    if isinstance(m, KANLinear):
        return m
    _require_silu(m.base_activation)
    coef = m.spline_weight.detach()
    if getattr(m, "enable_standalone_scale_spline", False):
        coef = coef * m.spline_scaler.detach().unsqueeze(-1)
    out = KANLinear(m.in_features, m.out_features, m.grid_size, m.spline_order).to(coef.dtype)
    _fill(out, coef, m.base_weight.detach(), m.grid.detach())
    return out


def _from_pykan(m) -> nn.Sequential:
    """A pykan model, layer by layer.

    pykan computes ``mask (scale_base silu(x) + scale_sp spline(x))`` per edge, and then an
    affine map of every node. Masks, scales and the slope of that map go into the weights.
    Its offset needs an ``nn.Linear`` layer of its own.
    """
    from n2v.nn.kan import KAN, KANLinear
    layers = []
    n_in = m.act_fun[0].in_dim
    if hasattr(m, "input_id") and not torch.equal(
            m.input_id.long().cpu(), torch.arange(n_in)):
        raise NotImplementedError("pykan input selection is not supported")
    for i, act in enumerate(m.act_fun):
        width = m.width[i + 1]
        if not isinstance(width, int) and len(width) > 1 and width[1] > 0:
            raise NotImplementedError("pykan multiplication nodes are not supported")
        if getattr(m, "symbolic_enabled", True) and bool(
                (m.symbolic_fun[i].mask != 0).any()):
            raise NotImplementedError(
                f"layer {i} has symbolic edges, which have no spline form; "
                f"unfix them before converting")
        _require_silu(act.base_fun)
        # pykan indexes (in, out)
        scale = act.mask.detach() * act.scale_sp.detach()
        coef = act.coef.detach() * scale.unsqueeze(-1)
        base = act.mask.detach() * act.scale_base.detach()
        a, b = _node_affine(m, i)
        coef = (coef * a[None, :, None]).permute(1, 0, 2)
        base = (base * a[None, :]).T
        layer = KANLinear(act.in_dim, act.out_dim, act.num, act.k).to(coef.dtype)
        _fill(layer, coef, base, act.grid.detach())
        layers.append(layer)
        if bool((b != 0).any()):
            shift = nn.Linear(act.out_dim, act.out_dim).to(coef.dtype)
            with torch.no_grad():
                shift.weight.copy_(torch.eye(act.out_dim))
                shift.bias.copy_(b)
            layers.append(shift)
    if all(isinstance(x, KANLinear) for x in layers):
        return KAN.from_layers(layers).eval()
    return nn.Sequential(*layers).eval()


def _node_affine(m, i):
    """pykan maps each sum to ``node*(sub*x + sub_bias) + node_bias``."""
    s, t = m.subnode_scale[i].detach(), m.subnode_bias[i].detach()
    a, b = m.node_scale[i].detach(), m.node_bias[i].detach()
    return a * s, a * t + b
