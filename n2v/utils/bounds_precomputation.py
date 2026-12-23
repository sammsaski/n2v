"""
Pre-pass for computing intermediate bounds before nonlinear layers.

Two strategies:
- 'interval': Interval Bound Propagation using PyTorch forward passes. O(n) per layer,
         works for any model. Fast but loose bounds.
- 'zonotope': Zonotope propagation. O(n*g) per layer where g = generators.
          Tighter bounds but expensive for high-dimensional inputs.

These bounds are passed to Star reachability to skip LP calls for stable neurons
(provably always-active or always-inactive).

SOUNDNESS: the IBP bounds are rounded outward at every operation, so each one
encloses the real-number range of its node. The approximate ReLU/LeakyReLU
reach uses them as given (nn/bab.py relies on that to pin a forced neuron's
bound to exactly 0), and a round-to-nearest pass measurably gave an upper
bound of 0.0 for a true max of +2.8e-17, which zeroed the neuron. A bound the
pass computes exactly (e.g. a zero row, or an exact-zero lower bound after a
ReLU) stays exact.

The zonotope bounds are the bounds of the zonotopes that the zonotope reach
computes. Every rule of that reach, and the arithmetic of the graph walk,
carries a rounding radius on its result: how far rounding can have moved the
stored set from the real-number one. A zonotope's bounds are rounded outward
and moved outward by that radius, so they enclose the real-number range of
the node like the IBP bounds.
"""

import logging
import operator

import numpy as np
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from onnx2torch.node_converters.pad import OnnxPadDynamic
from typing import Dict, Tuple, Union, Optional, Any

from n2v.errors import UnsupportedError
from n2v.nn.kan import KANLinear
from n2v.nn.layer_ops.batchnorm_reach import batchnorm_box_exact
from n2v.nn.layer_ops.dispatcher import _check_layer, reach_layer
from n2v.nn.layer_ops.pad_reach import _PAD_TYPES, _extract_padding
from n2v.reachability.layers.kan import kan_box_approx
from n2v.reachability.registry import layer_word
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Star, Zono, Box
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.ns_certificate import (
    _add_dir, _div_dir, _mul_dir, _widen_relative, _widen_sum, outward_interval_bounds,
)


logger = logging.getLogger(__name__)

# Layer types that are nonlinear and benefit from pre-computed bounds
_ACTIVATIONS = (nn.ReLU, nn.LeakyReLU, nn.Sigmoid, nn.Tanh)
NONLINEAR_TYPES = _ACTIVATIONS + (KANLinear,)
# Layers that keep every entry in its place: behind them a flat input set
# still stands for the input tensor in its own order.
_KEEPS_LAYOUT = _ACTIVATIONS + (nn.Identity, nn.Dropout)


def compute_intermediate_bounds(
    model: nn.Module,
    input_set: Union[Star, Zono, Box, ImageStar, ImageZono],
    method: str = 'interval',
    input_shape: Optional[tuple] = None,
    node_shapes: Optional[Dict[str, tuple]] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Compute bounds before each nonlinear layer via a fast pre-pass.

    Args:
        model: A traced GraphModule; or an nn.Sequential or a single
            layer, walked entry by entry.
        input_set: Input set (Star, Zono, Box, ImageStar, or ImageZono).
        method: 'interval' (interval bound propagation) or 'zonotope'
            (a zonotope reach).
        input_shape: Batch-stripped model input shape, if known. The
            zonotope pass on a GraphModule uses it for the tensor shapes of
            shape-dependent ops (see ``n2v.nn.reach._propagate_shapes``).
            The interval pass reads from it the image shape of a flat input
            set in front of a convolution, and refuses that convolution
            without it.
        node_shapes: The tensor shape of every graph node, which the reach
            walk hands over. Left out, the interval pass on a GraphModule
            tracks them itself.

    Returns:
        The bounds (lb, ub) of the input of each recorded layer, by n2v's
        reference of the layer (ReLU_2: the second layer of the network, a
        ReLU), as `n2v.nn.reach.layer_references` numbers the layers. lb
        and ub have shape (dim, 1).

    Raises:
        ValueError: An unknown method.
        UnsupportedError: An input set of a type the pass has no bounds for
            (a Hexatope, an Octatope), or a model that is no GraphModule,
            no nn.Sequential and no single layer.
    """
    if method == 'interval':
        return _compute_bounds_ibp(model, input_set, input_shape, node_shapes)
    elif method == 'zonotope':
        return _compute_bounds_zono(model, input_set, input_shape)
    else:
        raise ValueError(f"Unknown bounds pass {method!r}. Use 'interval' or 'zonotope'.")


# ============================================================================
# IBP (Interval Bound Propagation) — fast, works for any model
# ============================================================================

def _chain(model: nn.Module) -> list:
    """The layers of a model that is a chain, in the order its forward calls
    them: the entries of an nn.Sequential (a module entered twice is two
    layers), or the one layer of a module without children.

    Raises:
        UnsupportedError: Any other module: the order in which its children
            are registered says nothing about its forward.
    """
    if isinstance(model, nn.Sequential):
        if type(model).forward is nn.Sequential.forward:
            return list(model)
    elif next(model.children(), None) is None:
        return [model]
    raise UnsupportedError(
        f"The bounds pass walks a traced GraphModule, an nn.Sequential or a single layer; "
        f"got {type(model).__name__}. Trace the model with torch.fx.symbolic_trace first")


def _chain_reference(layer: nn.Module, position: int) -> str:
    """n2v's reference of the layer at a position of a chain, which is its
    reference in the traced chain."""
    return f"{layer_word(layer)}_{position + 1}"


def _refuse_set(input_set) -> None:
    """Refuse an input set that the pass has no bounds for."""
    raise UnsupportedError(
        f"The bounds pass has no bounds for a {type(input_set).__name__}; it reads a Star, "
        f"an ImageStar, a Zono, an ImageZono or a Box")


def _compute_bounds_ibp(
    model: nn.Module,
    input_set: Union[Star, Zono, Box, ImageStar, ImageZono],
    input_shape: Optional[tuple] = None,
    node_shapes: Optional[Dict[str, tuple]] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Compute bounds via Interval Bound Propagation.

    Hooks into PyTorch forward pass to record pre-activation bounds at every
    nonlinear layer. Uses two forward passes with lb and ub tensors.
    `input_shape` (batch-stripped) gives a flat input set its image shape
    for a convolution that reads the input.
    """
    lb, ub = _extract_bounds(input_set)

    # Determine initial spatial shape from input set
    spatial_shape = None
    flat_shape = None
    if isinstance(input_set, (ImageStar, ImageZono)):
        spatial_shape = (input_set.num_channels, input_set.height, input_set.width)
    elif input_shape is not None and int(np.prod(input_shape)) == lb.size:
        flat_shape = tuple(int(v) for v in input_shape)

    if isinstance(model, fx.GraphModule):
        return _ibp_graphmodule(model, lb, ub, spatial_shape, flat_shape, node_shapes,
                                input_set, input_shape)
    return _ibp_sequential(_chain(model), lb, ub, spatial_shape, flat_shape)


def _hwc_flat_to_chw_flat(v: np.ndarray, height: int, width: int,
                          channels: int) -> np.ndarray:
    """Reorder a spatial vector from the ImageStar/ImageZono HWC ravel to the
    NCHW (channel-major) ravel the IBP forward pass assumes.

    ImageStar/ImageZono store their data (H, W, C) and their bounds are
    flat in that HWC order. The IBP conv/pool/batchnorm
    helpers, however, ``reshape`` their flat input to ``(C, H, W)`` (torch's
    NCHW layout). Feeding an HWC-flat vector into a ``(C, H, W)`` reshape
    silently scrambles the image (channels read as rows), so multi-channel
    CNNs produce wrong — and unsound — precomputed bounds. Reorder up front."""
    return v.reshape(height, width, channels).transpose(2, 0, 1).reshape(-1)


def _record_spatial_bounds(lb: np.ndarray, ub: np.ndarray,
                           shape: Optional[tuple]) -> Tuple[np.ndarray, np.ndarray]:
    """Package (lb, ub) for a nonlinear layer so their row order matches the
    Star the reach consumer builds.

    The IBP pass carries NCHW (channel-major) flat vectors. A spatial ReLU in
    the reach path runs on an ImageStar, which ``to_star()`` flattens in HWC
    order; the precomputed bounds are matched positionally against those rows,
    so a spatial (rank-3 ``(C, H, W)``) layer's bounds must be reordered
    CHW->HWC. Flat layers (``shape is None``, e.g. after a flatten/Linear)
    already agree and are passed through unchanged."""
    if shape is not None and len(shape) == 3:
        c, h, w = shape
        lb = lb.reshape(c, h, w).transpose(1, 2, 0).reshape(-1)
        ub = ub.reshape(c, h, w).transpose(1, 2, 0).reshape(-1)
    return lb.reshape(-1, 1), ub.reshape(-1, 1)


def _extract_bounds(input_set: Union[Star, Zono, Box, ImageStar, ImageZono]) -> Tuple[np.ndarray, np.ndarray]:
    """The (lb, ub) of an input set, in the NCHW (channel-major) order the
    IBP forward pass reshapes to. An image set stores HWC, so its bounds are
    reordered to CHW here (see :func:`_hwc_flat_to_chw_flat`). The bounds of
    a star are its estimate, those of a zonotope its own; both hold the
    rounding radius of the set."""
    if isinstance(input_set, Box):
        return input_set.lb.flatten(), input_set.ub.flatten()
    if isinstance(input_set, (ImageStar, ImageZono)):
        lb, ub = (input_set.estimate_bounds() if isinstance(input_set, ImageStar)
                  else input_set.bounds())
        h, w, c = input_set.height, input_set.width, input_set.num_channels
        return (_hwc_flat_to_chw_flat(np.asarray(lb).reshape(-1), h, w, c),
                _hwc_flat_to_chw_flat(np.asarray(ub).reshape(-1), h, w, c))
    if isinstance(input_set, Star):
        lb, ub = input_set.estimate_bounds()
        return np.asarray(lb).reshape(-1), np.asarray(ub).reshape(-1)
    if isinstance(input_set, Zono):
        lb, ub = input_set.bounds()
        return np.asarray(lb).reshape(-1), np.asarray(ub).reshape(-1)
    _refuse_set(input_set)


def _ibp_linear(lb: np.ndarray, ub: np.ndarray, weight: np.ndarray, bias: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """IBP through a linear layer: y = W*x + b, rounded outward
    (``outward_interval_bounds``: c = b, generators W, box [lb, ub])."""
    weight = np.asarray(weight, dtype=np.float64)
    center = (np.zeros(weight.shape[0]) if bias is None
              else np.asarray(bias, dtype=np.float64).reshape(-1))
    return outward_interval_bounds(center, weight, lb, ub)


def _ibp_conv(
    lb: np.ndarray,
    ub: np.ndarray,
    layer: Union[nn.Conv2d, nn.Conv1d],
    input_shape: tuple,
) -> Tuple[np.ndarray, np.ndarray, tuple]:
    """IBP through Conv2d/Conv1d using PyTorch (handles padding, stride, dilation)."""
    # Reshape to NCHW/NCW
    lb_t = torch.tensor(lb.reshape(input_shape), dtype=torch.float64).unsqueeze(0)
    ub_t = torch.tensor(ub.reshape(input_shape), dtype=torch.float64).unsqueeze(0)

    weight = layer.weight.detach().double()
    W_pos = torch.clamp(weight, min=0)
    W_neg = torch.clamp(weight, max=0)

    # Convolve with split positive/negative weights. ``_conv_forward``
    # applies the layer's own padding mode: a mode other than 'zeros' copies
    # border entries, and a copy's bounds are those of the entry it copies.
    def conv_fn(x, w):
        return layer._conv_forward(x, w, None)

    new_lb = conv_fn(lb_t, W_pos) + conv_fn(ub_t, W_neg)
    new_ub = conv_fn(ub_t, W_pos) + conv_fn(lb_t, W_neg)

    # Rounding: each output is a sum of the nonzero weight x endpoint
    # products of its window plus the bias. The same convolution of the
    # magnitudes bounds the terms, and of the nonzero indicators counts them
    # (small integers, exact).
    x_abs = torch.maximum(lb_t.abs(), ub_t.abs())
    mag = conv_fn(x_abs, weight.abs())
    count = conv_fn((x_abs != 0).double(), (weight != 0).double())

    if layer.bias is not None:
        bias = layer.bias.detach().double()
        # Reshape bias for broadcasting: (1, C, 1, 1) or (1, C, 1)
        shape = [1, -1] + [1] * (lb_t.dim() - 2)
        new_lb = new_lb + bias.view(*shape)
        new_ub = new_ub + bias.view(*shape)
        mag = mag + bias.abs().view(*shape)

    out_shape = new_lb.squeeze(0).shape
    lo, hi = _widen_sum(new_lb.numpy().ravel(), new_ub.numpy().ravel(),
                        mag.numpy().ravel(), count.numpy().ravel())
    return lo, hi, out_shape


def _ibp_relu(lb: np.ndarray, ub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """IBP through ReLU."""
    return np.maximum(lb, 0), np.maximum(ub, 0)


def _ibp_leakyrelu(lb: np.ndarray, ub: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray]:
    """IBP through LeakyReLU, f(x) = x for x >= 0 and gamma * x otherwise.

    f is linear on each side of 0, so its extremes over [lb, ub] are among
    f(lb), f(ub) and, for a crossing interval, f(0) = 0. Taking the hull of
    those values holds for any slope: a negative gamma (allowed by ONNX
    LeakyRelu) makes f non-monotone, so mapping lb to lb and ub to ub
    would drop the gamma * lb maximum of a crossing neuron and invert the
    bounds of an all-negative one. The products gamma * x are rounded
    outward."""
    g = np.float64(gamma)
    # f at each endpoint, rounded down (for the lower bound) and up.
    f_lb_dn = np.where(lb >= 0, lb, _mul_dir(g, lb, -1.0))
    f_lb_up = np.where(lb >= 0, lb, _mul_dir(g, lb, 1.0))
    f_ub_dn = np.where(ub >= 0, ub, _mul_dir(g, ub, -1.0))
    f_ub_up = np.where(ub >= 0, ub, _mul_dir(g, ub, 1.0))
    new_lb = np.minimum(f_lb_dn, f_ub_dn)
    new_ub = np.maximum(f_lb_up, f_ub_up)
    crossing = (lb < 0) & (ub > 0)
    new_lb = np.where(crossing, np.minimum(new_lb, 0.0), new_lb)
    new_ub = np.where(crossing, np.maximum(new_ub, 0.0), new_ub)
    return new_lb, new_ub


def _ibp_sigmoid(lb: np.ndarray, ub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """IBP through Sigmoid (monotone). ``expit`` is accurate to a few ulps,
    not correctly rounded, so the bounds are moved outward by a relative
    ``gamma_4`` (times the safety factor) and clipped to the range [0, 1]."""
    from scipy.special import expit
    s_ub = expit(ub)
    lo, hi = _widen_relative(expit(lb), s_ub, lb, ub, 4)
    # expit returns exactly 0 once exp(-x) overflows (x below about -709.78),
    # where the true value is positive, so the relative widening leaves the
    # upper bound below it. For such x, sigmoid(x) < e^x < 2^-1021, so an
    # upper bound computed from a value under 2^-1021 is raised to 2^-1021
    # (a widened bound above it is kept).
    floor = 2.0 ** -1021
    hi = np.where(s_ub < floor, np.maximum(hi, floor), hi)
    return np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)


def _ibp_tanh(lb: np.ndarray, ub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """IBP through Tanh (monotone), moved outward the same way as
    :func:`_ibp_sigmoid` and clipped to the range [-1, 1]."""
    lo, hi = _widen_relative(np.tanh(lb), np.tanh(ub), lb, ub, 4)
    return np.clip(lo, -1.0, 1.0), np.clip(hi, -1.0, 1.0)


def _ibp_pool(
    lb: np.ndarray,
    ub: np.ndarray,
    layer: Union[nn.MaxPool2d, nn.AvgPool2d],
    spatial_shape: tuple,
) -> Tuple[np.ndarray, np.ndarray, tuple]:
    """IBP through MaxPool2d/AvgPool2d."""
    lb_t = torch.tensor(lb.reshape(spatial_shape), dtype=torch.float64).unsqueeze(0)
    ub_t = torch.tensor(ub.reshape(spatial_shape), dtype=torch.float64).unsqueeze(0)

    if isinstance(layer, nn.MaxPool2d):
        # MaxPool is monotone
        new_lb = nn.functional.max_pool2d(lb_t, layer.kernel_size, layer.stride,
                                           layer.padding, layer.dilation,
                                           layer.ceil_mode).squeeze(0)
        new_ub = nn.functional.max_pool2d(ub_t, layer.kernel_size, layer.stride,
                                           layer.padding, layer.dilation,
                                           layer.ceil_mode).squeeze(0)
    elif isinstance(layer, nn.AvgPool2d):
        # AvgPool is linear with weights of one sign, so it maps lb to lb and
        # ub to ub (or each to the other, for a negative divisor_override).
        # The reach's own pooling divides border windows the way
        # the layer does (count_include_pad=False, the ONNX default, averages
        # only the in-image entries) and raises for a divisor torch and ONNX
        # disagree on, which leaves the graph pass untrusted downstream.
        from n2v.nn.layer_ops.avgpool2d_reach import _avg_pool
        from n2v.reachability.layers._image_maps import kernel_area
        new_lb = _avg_pool(layer, lb_t).squeeze(0)
        new_ub = _avg_pool(layer, ub_t).squeeze(0)
        if layer.divisor_override is not None and layer.divisor_override < 0:
            # A negative divisor turns the order round.
            new_lb, new_ub = new_ub, new_lb
        # Rounding: a window sum and one division. The pooled magnitudes
        # bound the terms; a window with no nonzero entry is an exact 0.
        x_abs = torch.maximum(lb_t.abs(), ub_t.abs())
        mag = np.abs(_avg_pool(layer, x_abs).squeeze(0).numpy().ravel())
        live = np.abs(_avg_pool(layer, (x_abs != 0).double()).squeeze(0).numpy().ravel())
        k = kernel_area(layer)
        lo, hi = _widen_sum(new_lb.numpy().ravel(), new_ub.numpy().ravel(),
                            mag, np.where(live > 0, k + 1, 0))
        return lo, hi, new_lb.shape
    else:
        raise NotImplementedError(f"Pool IBP not implemented for {type(layer)}")

    # MaxPool selects entries: exact.
    return new_lb.numpy().flatten(), new_ub.numpy().flatten(), new_lb.shape


def _ibp_transpose(
    layer: nn.Module,
    lb: np.ndarray,
    ub: np.ndarray,
    spatial_shape: Optional[tuple],
) -> Tuple[np.ndarray, np.ndarray, Optional[tuple]]:
    """IBP through OnnxTranspose.

    A transpose moves entries, so the bounds must move with them. The pass
    knows the tensor shape only for an image, (C, H, W) behind a size-1
    batch axis: a batch-preserving rank-4 perm of such an image is applied
    exactly, the same way the reach permutes an ImageStar, and the result is
    again an image. A flat vector carries no shape here, and only the
    identity perm provably keeps its order, so any other perm raises and
    the graph pass stops trusting the bounds downstream.
    """
    perm = getattr(layer, 'perm', None)
    if perm is not None:
        perm = [int(p) for p in perm]
        if perm == list(range(len(perm))):
            return lb, ub, spatial_shape
        if (spatial_shape is not None and len(spatial_shape) == 3
                and len(perm) == 4 and perm[0] == 0):
            axes = [p - 1 for p in perm[1:]]  # over (C, H, W)
            new_lb = lb.reshape(spatial_shape).transpose(axes)
            new_ub = ub.reshape(spatial_shape).transpose(axes)
            return new_lb.reshape(-1), new_ub.reshape(-1), new_lb.shape
    raise NotImplementedError(
        f"IBP through Transpose perm={perm} needs the tensor shape")


def _ibp_batchnorm(
    lb: np.ndarray,
    ub: np.ndarray,
    layer: Union[nn.BatchNorm1d, nn.BatchNorm2d],
    spatial_shape: tuple,
) -> Tuple[np.ndarray, np.ndarray, tuple]:
    """IBP through a BatchNorm in evaluation mode: the Box rule of the layer
    on the bounds, whose entries are in tensor order with the channel axis
    first. The rule bounds the rounding of the folded scale and shift and of
    the map, and refuses a layer without running statistics."""
    box = Box(lb.reshape(-1, 1), ub.reshape(-1, 1))
    node = NodeInputs(shapes=((1, *(int(v) for v in spatial_shape)),))
    out = batchnorm_box_exact(layer, [box], node, RuleOptions())[0]
    return out.lb.reshape(-1), out.ub.reshape(-1), tuple(spatial_shape)


def _ibp_pad(lb: np.ndarray, ub: np.ndarray, layer: nn.Module,
             spatial_shape: Optional[tuple]) -> Tuple[np.ndarray, np.ndarray, tuple]:
    """IBP through a pad of an image or a sequence: every output entry
    copies one input entry or holds the constant of the layer, so both ends
    are padded as torch pads the tensor and nothing is rounded.

    Raises:
        NotImplementedError: The bounds have no tensor shape, the pad has no
            rule in the reach (see `_extract_padding`), its amounts come
            from an input of the node, or torch refuses it on this shape.
    """
    if spatial_shape is None or isinstance(layer, OnnxPadDynamic):
        raise NotImplementedError(
            f"IBP through {type(layer).__name__} needs the tensor shape and pad amounts "
            f"stored in the layer")
    pads, mode, value = _extract_padding(layer, NodeInputs())
    try:
        ends = [F.pad(torch.from_numpy(np.ascontiguousarray(end, dtype=np.float64))
                      .reshape(1, *spatial_shape), pads, mode=mode, value=value)
                for end in (lb, ub)]
    except (RuntimeError, ValueError) as exc:
        raise NotImplementedError(
            f"IBP through {type(layer).__name__}: torch refuses the pad {pads} on a tensor "
            f"of shape {tuple(spatial_shape)}: {exc}") from exc
    return (ends[0].numpy().reshape(-1), ends[1].numpy().reshape(-1),
            tuple(int(v) for v in ends[0].shape[1:]))


def _ibp_sequential(
    layers: list,
    lb: np.ndarray,
    ub: np.ndarray,
    spatial_shape: Optional[tuple] = None,
    flat_shape: Optional[tuple] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """IBP for a chain of layers."""
    layer_bounds = {}

    for i, layer in enumerate(layers):
        # Record bounds BEFORE nonlinear layers (reordered CHW->HWC for a
        # spatial layer so they line up with the reach set's row order).
        if isinstance(layer, NONLINEAR_TYPES):
            layer_bounds[_chain_reference(layer, i)] = _record_spatial_bounds(
                lb, ub, spatial_shape)

        # Propagate
        lb, ub, spatial_shape = _ibp_propagate_layer(layer, lb, ub, spatial_shape, flat_shape)
        if not isinstance(layer, _KEEPS_LAYOUT):
            flat_shape = None

    return layer_bounds


def _get_param_np(graph_module: Any, node: Any) -> np.ndarray:
    """Value of a constant node as a numpy array: a get_attr, an OnnxConstant,
    or a constant subgraph (ops applied to constants only), folded the way
    the reach folds it."""
    from n2v.nn.reach import _get_parameter
    return _get_parameter(graph_module, node).detach().cpu().numpy()


def _ibp_onnx_matmul(graph_module, node, node_bounds, const_names):
    """IBP through OnnxMatMul ``y = x @ W`` (W a constant node)."""
    if len(node.args) != 2:
        return None
    a, w = node.args
    if not (hasattr(a, 'name') and a.name in node_bounds):
        return None
    if getattr(w, 'name', None) not in const_names:
        return None
    W = _get_param_np(graph_module, w)
    la, ua, _ = node_bounds[a.name]
    la_flat = la.flatten()
    # Soundness/robustness guard: only the plain flat ``x @ W`` form (W a 2-D matrix whose
    # contraction dim matches the flattened activation) is handled here. For any other shape
    # (multi-dim left operand, weight-on-the-left, conv-flattened/batched matmul) return None
    # so the caller falls back to the untrusted/LP path -- mirrors ``_ibp_onnx_binary``. IBP is
    # only a precompute speedup, so skipping it stays sound and avoids a hard ValueError crash
    # on these matmuls (see status repo CRASH_ROOTCAUSE.md, Bug A).
    if W.ndim != 2 or la_flat.shape[0] != W.shape[0]:
        return None
    new_lb, new_ub = _ibp_linear(la_flat, ua.flatten(), W.T, None)
    return new_lb, new_ub, None


def _ibp_onnx_binary(graph_module, node, module, node_bounds, const_names, node_shapes):
    """IBP through OnnxBinaryMathOperation (Add/Sub/Mul/Div).

    Handles both the residual case (two computed branches) and the
    constant case (second operand a constant node, see
    :func:`_get_param_np`). The bounds are in the row-major order of the
    node's tensor, and the tracked shapes of `node_shapes` place the
    operands: two computed operands must have the same shape, and a constant
    of more than one entry is broadcast onto the shape of the operand.
    Returns None when the operation cannot be soundly propagated (a shape
    is not known, the broadcast adds entries, or the constant is placed by
    the axis attribute of the oldest opsets), so the caller marks the
    result untrusted and falls back to LP.
    """
    if len(node.args) != 2 or not hasattr(module, 'math_op_function'):
        return None
    a, b = node.args
    op = module.math_op_function.__name__
    a_known = hasattr(a, 'name') and a.name in node_bounds
    b_known = hasattr(b, 'name') and b.name in node_bounds

    if a_known and b_known:  # residual: both operands are computed sets
        la, ua, sa = node_bounds[a.name]
        lb2, ub2, _ = node_bounds[b.name]
        la, ua, lb2, ub2 = (x.flatten() for x in (la, ua, lb2, ub2))
        # Two shapes of one entry count can broadcast to a larger tensor.
        shape_a, shape_b = node_shapes.get(a.name), node_shapes.get(b.name)
        if (la.shape != lb2.shape or shape_a is None or shape_b is None
                or tuple(shape_a) != tuple(shape_b)):
            return None
        # Every result below is rounded outward (see _add_dir / _mul_dir).
        if 'add' in op:
            return _add_dir(la, lb2, -1.0), _add_dir(ua, ub2, 1.0), sa
        if 'sub' in op:
            return _add_dir(la, -ub2, -1.0), _add_dir(ua, -lb2, 1.0), sa
        if op == 'mul':
            pairs = [(la, lb2), (la, ub2), (ua, lb2), (ua, ub2)]
            lo = np.min([_mul_dir(x, y, -1.0) for x, y in pairs], axis=0)
            hi = np.max([_mul_dir(x, y, 1.0) for x, y in pairs], axis=0)
            return lo, hi, sa
        return None

    if not a_known or getattr(b, 'name', None) not in const_names:
        return None
    param = _get_param_np(graph_module, b)
    la, ua, sa = node_bounds[a.name]
    la, ua = la.flatten(), ua.flatten()
    if param.size != 1:
        shape = node_shapes.get(a.name)
        if (shape is None or int(np.prod(shape)) != la.size
                or (getattr(module, 'broadcast', None) == 1
                    and getattr(module, 'axis', None) is not None)):
            return None
        try:
            placed = np.broadcast_shapes(tuple(int(v) for v in shape), param.shape)
        except ValueError:
            return None
        if int(np.prod(placed)) != la.size:
            return None     # the constant broadcasts the operand to more entries
        param = np.broadcast_to(param, placed)
    param = param.astype(np.float64).reshape(-1)
    if op == 'mul':
        lo = np.minimum(_mul_dir(la, param, -1.0), _mul_dir(ua, param, -1.0))
        hi = np.maximum(_mul_dir(la, param, 1.0), _mul_dir(ua, param, 1.0))
        return lo, hi, sa
    if op == '_onnx_div':
        if np.any(param == 0):
            return None
        lo = np.minimum(_div_dir(la, param, -1.0), _div_dir(ua, param, -1.0))
        hi = np.maximum(_div_dir(la, param, 1.0), _div_dir(ua, param, 1.0))
        return lo, hi, sa
    if 'add' in op:
        return _add_dir(la, param, -1.0), _add_dir(ua, param, 1.0), sa
    if 'sub' in op:
        return _add_dir(la, -param, -1.0), _add_dir(ua, -param, 1.0), sa
    return None


def _ibp_getitem(node, node_bounds, node_shapes):
    """IBP through an index into a tensor: every output entry is one input
    entry, found by indexing a tensor of the entry numbers the same way.

    Returns (lb, ub, None), or None (no entry) when the source has no
    bounds or no tracked shape, the index is computed by the graph, torch
    refuses it, or the result has more than two axes, whose layout the pass
    does not track.
    """
    source, index = node.args[0], node.args[1]
    if getattr(source, 'name', None) not in node_bounds:
        return None
    lb, ub, _ = node_bounds[source.name]
    computed = []
    fx.node.map_arg(index, computed.append)
    shape = node_shapes.get(source.name)
    if computed or shape is None:
        return None
    try:
        numbers = torch.arange(lb.size).reshape(tuple(int(v) for v in shape))[index]
    except (IndexError, TypeError, RuntimeError, ValueError):
        return None
    if numbers.dim() > 2:
        return None
    entries = numbers.reshape(-1).numpy()
    return lb.reshape(-1)[entries], ub.reshape(-1)[entries], None


def _ibp_getitem(node, node_bounds, node_shapes):
    """IBP through an index into a tensor: every output entry is one input
    entry, found by indexing a tensor of the entry numbers the same way.

    Returns (lb, ub, None), or None (no entry) when the source has no
    bounds or no tracked shape, the index is computed by the graph, torch
    refuses it, or the result has more than two axes, whose layout the pass
    does not track.
    """
    source, index = node.args[0], node.args[1]
    if getattr(source, 'name', None) not in node_bounds:
        return None
    lb, ub, _ = node_bounds[source.name]
    computed = []
    fx.node.map_arg(index, computed.append)
    shape = node_shapes.get(source.name)
    if computed or shape is None:
        return None
    try:
        numbers = torch.arange(lb.size).reshape(tuple(int(v) for v in shape))[index]
    except (IndexError, TypeError, RuntimeError, ValueError):
        return None
    if numbers.dim() > 2:
        return None
    entries = numbers.reshape(-1).numpy()
    return lb.reshape(-1)[entries], ub.reshape(-1)[entries], None


def _ibp_graphmodule(
    graph_module: Any,
    lb: np.ndarray,
    ub: np.ndarray,
    spatial_shape: Optional[tuple] = None,
    flat_shape: Optional[tuple] = None,
    node_shapes: Optional[Dict[str, tuple]] = None,
    input_set: Optional[Any] = None,
    input_shape: Optional[tuple] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """IBP for GraphModule (ONNX-converted or traced) models.

    Tracks, per node, whether its bounds are *trusted* (every op on the
    path was soundly propagated). Bounds are recorded for a nonlinear
    layer only when its input is trusted — so an unhandled op makes the
    pre-pass skip downstream layers (reach falls back to LP for them)
    rather than attach stale / wrong-dimension bounds. A node the pass does
    not propagate (an unhandled call_function or call_method such as a
    ``view``) gets no entry, and a consumer of a node without an entry is
    untrusted: it never falls back to the network input box. A `getitem`
    moves the bounds of the entries it picks (:func:`_ibp_getitem`).
    `node_shapes` are the tracked tensor shapes of the nodes; without
    them the pass tracks them itself from `input_set` and `input_shape`.
    """
    # Inside the function: n2v.nn.reach imports this module.
    from n2v.nn.reach import (
        _constant_node_names, _function_node_to_module, _propagate_shapes, layer_references,
    )

    if node_shapes is None:
        node_shapes = _propagate_shapes(graph_module, [input_set], input_shape)
    named_modules = dict(graph_module.named_modules())
    # Nodes that depend on no input (parameters, OnnxConstant, ops on
    # constants only). They carry no bounds: consumers read their value.
    const_names = _constant_node_names(graph_module)
    node_bounds = {}    # node_name -> (lb, ub, spatial_shape)
    node_trusted = {}   # node_name -> bool
    input_layout = set()    # nodes whose bounds are the input's, entry for entry
    references = layer_references(graph_module)
    layer_bounds = {}

    def _propagate(node, module):
        """Record bounds before a nonlinear layer and propagate through a
        standard layer; a failure leaves the output untrusted."""
        arg = node.args[0] if node.args else None
        name = getattr(arg, 'name', None)
        if name in node_bounds:
            cur_lb, cur_ub, cur_shape = node_bounds[name]
            cur_trusted = node_trusted.get(name, False)
        else:
            # The producer was not propagated: nothing is known about the
            # input, so nothing downstream may be trusted.
            cur_lb, cur_ub, cur_shape = lb, ub, spatial_shape
            cur_trusted = False

        # Record bounds before nonlinear layers (only if trusted),
        # reordered CHW->HWC for a spatial layer so they line up with the
        # reach set's row order (ImageStar.to_star() is HWC).
        if isinstance(module, NONLINEAR_TYPES) and cur_trusted:
            layer_bounds[references[node.name][0]] = _record_spatial_bounds(
                cur_lb.reshape(-1), cur_ub.reshape(-1), cur_shape)
        hint = flat_shape if name in input_layout else None
        try:
            new_lb, new_ub, new_shape = _ibp_propagate_layer(
                module, cur_lb, cur_ub, cur_shape, hint)
            node_bounds[node.name] = (new_lb, new_ub, new_shape)
            node_trusted[node.name] = cur_trusted
            if name in input_layout and isinstance(module, _KEEPS_LAYOUT):
                input_layout.add(node.name)
        except Exception:  # noqa: BLE001 - unknown op: stop trusting
            node_bounds[node.name] = (cur_lb, cur_ub, cur_shape)
            node_trusted[node.name] = False

    for node in graph_module.graph.nodes:
        if node.op == 'placeholder':
            node_bounds[node.name] = (lb, ub, spatial_shape)
            node_trusted[node.name] = True
            input_layout.add(node.name)

        elif node.name in const_names:
            pass

        elif node.op == 'call_module':
            module = named_modules.get(node.target)
            if module is None:
                continue

            # Propagate. Try ONNX graph ops first, then standard layers.
            module_type = type(module).__name__
            result = None
            try:
                if module_type == 'OnnxMatMul':
                    result = _ibp_onnx_matmul(
                        graph_module, node, node_bounds, const_names)
                elif module_type == 'OnnxBinaryMathOperation':
                    result = _ibp_onnx_binary(
                        graph_module, node, module, node_bounds, const_names, node_shapes)
            except Exception:  # noqa: BLE001 - IBP precompute is an optimization; never crash reach
                result = None

            if result is not None:
                # Trusted only if every operand with bounds is: a residual
                # add must not inherit trust from its first operand alone.
                # Constant operands carry no entry.
                node_bounds[node.name] = result
                node_trusted[node.name] = all(
                    node_trusted.get(arg.name, False) for arg in node.args
                    if hasattr(arg, 'name') and arg.name in node_bounds)
            else:
                _propagate(node, module)

        elif node.op == 'call_function' and node.target is operator.getitem:
            picked = _ibp_getitem(node, node_bounds, node_shapes)
            if picked is not None:
                node_bounds[node.name] = picked
                node_trusted[node.name] = node_trusted.get(node.args[0].name, False)

        elif node.op == 'call_function':
            # Functional activations and torch.flatten, converted the way
            # the reach converts them (it looks up the bounds of a
            # functional activation too). Any other function gets no
            # entry.
            try:
                equiv_module = _function_node_to_module(node)
            except Exception:  # noqa: BLE001 - unhandled: no entry
                equiv_module = None
            if equiv_module is not None:
                _propagate(node, equiv_module)

        elif node.op == 'call_method':
            # x.flatten() keeps the flat order, like nn.Flatten, and
            # x.contiguous() only changes the memory layout. Other methods
            # (view, reshape, size, ...) get no entry.
            if node.target == 'flatten':
                _propagate(node, nn.Flatten())
            elif node.target == 'contiguous':
                _propagate(node, nn.Identity())

        elif node.op == 'output':
            pass

    return layer_bounds


def _ibp_propagate_layer(
    layer: nn.Module,
    lb: np.ndarray,
    ub: np.ndarray,
    spatial_shape: Optional[tuple],
    flat_shape: Optional[tuple] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[tuple]]:
    """Propagate IBP bounds through a single layer. Returns (lb, ub, spatial_shape).

    `flat_shape` is the image shape of the bounds when they are still the
    flat input's, entry for entry; a Conv2d without an image shape reads it
    and is refused without it. A layer that computes another function than
    its class says (a subclass with its own forward, a hook, a Dropout or a
    BatchNorm in training mode) is refused as the reach refuses it."""
    _check_layer(layer)
    if isinstance(layer, nn.Linear):
        W = layer.weight.detach().double().numpy()
        b = layer.bias.detach().double().numpy() if layer.bias is not None else None
        new_lb, new_ub = _ibp_linear(lb, ub, W, b)
        return new_lb, new_ub, None

    elif isinstance(layer, KANLinear):
        box, = kan_box_approx(layer, [Box(lb, ub)], NodeInputs(), RuleOptions())
        return box.lb.reshape(-1), box.ub.reshape(-1), None

    elif isinstance(layer, nn.ReLU):
        new_lb, new_ub = _ibp_relu(lb, ub)
        return new_lb, new_ub, spatial_shape

    elif isinstance(layer, nn.LeakyReLU):
        new_lb, new_ub = _ibp_leakyrelu(lb, ub, layer.negative_slope)
        return new_lb, new_ub, spatial_shape

    elif isinstance(layer, nn.Sigmoid):
        new_lb, new_ub = _ibp_sigmoid(lb, ub)
        return new_lb, new_ub, spatial_shape

    elif isinstance(layer, nn.Tanh):
        new_lb, new_ub = _ibp_tanh(lb, ub)
        return new_lb, new_ub, spatial_shape

    elif isinstance(layer, (nn.Conv2d, nn.Conv1d)):
        if spatial_shape is None:
            if isinstance(layer, nn.Conv2d):
                # The image shape of a flat input is the one the caller
                # gave: the entry count alone does not tell height from width.
                if (flat_shape is None or len(flat_shape) != 3
                        or flat_shape[0] != layer.in_channels
                        or int(np.prod(flat_shape)) != len(lb)):
                    raise NotImplementedError(
                        "IBP through Conv2d needs the image shape of its input; give "
                        "input_shape as (channels, height, width)")
                spatial_shape = flat_shape
            else:
                c_in = layer.in_channels
                seq_len = len(lb) // c_in
                spatial_shape = (c_in, seq_len)
        new_lb, new_ub, out_shape = _ibp_conv(lb, ub, layer, spatial_shape)
        return new_lb, new_ub, tuple(out_shape)

    elif isinstance(layer, (nn.MaxPool2d, nn.AvgPool2d)):
        if spatial_shape is None:
            # Pooling changes the size; without the image shape it cannot be
            # propagated, and passing the bounds through would misplace them.
            raise NotImplementedError(
                f"IBP through {type(layer).__name__} needs the image shape")
        new_lb, new_ub, out_shape = _ibp_pool(lb, ub, layer, spatial_shape)
        return new_lb, new_ub, tuple(out_shape)

    elif isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
        if spatial_shape is not None:
            new_lb, new_ub, out_shape = _ibp_batchnorm(lb, ub, layer, spatial_shape)
            return new_lb, new_ub, tuple(out_shape)
        else:
            # 1D case
            new_lb, new_ub, out_shape = _ibp_batchnorm(lb, ub, layer, (len(lb),))
            return new_lb, new_ub, None

    elif isinstance(layer, _PAD_TYPES):
        return _ibp_pad(lb, ub, layer, spatial_shape)
    elif isinstance(layer, (nn.Flatten,)):
        return lb, ub, None

    elif isinstance(layer, (nn.Identity, nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
        return lb, ub, spatial_shape

    else:
        # Check for onnx2torch types
        module_type = type(layer).__name__
        if module_type == 'OnnxTranspose':
            return _ibp_transpose(layer, lb, ub, spatial_shape)
        if module_type == 'OnnxFlatten':
            return lb, ub, None
        if module_type == 'OnnxCast':
            # A cast to a float type is the identity in real arithmetic; a
            # cast to an integer type truncates.
            if layer.torch_dtype not in (torch.float32, torch.float64):
                raise NotImplementedError(
                    f"IBP not implemented for a Cast to {layer.torch_dtype}")
            return lb, ub, spatial_shape
        elif module_type == 'OnnxNeg':
            return -ub, -lb, spatial_shape

        raise NotImplementedError(f"IBP not implemented for {type(layer).__name__}")


# ============================================================================
# Zonotope pre-pass — tighter bounds, expensive for large inputs
# ============================================================================

def _compute_bounds_zono(
    model: nn.Module,
    input_set: Union[Star, Zono, Box, ImageStar, ImageZono],
    input_shape: Optional[tuple] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Compute bounds using Zonotope propagation."""
    zono_set = _convert_to_zono(input_set)
    if input_shape is None and isinstance(input_set, (ImageStar, ImageZono)):
        input_shape = (input_set.num_channels, input_set.height, input_set.width)

    if isinstance(model, fx.GraphModule):
        return _zono_graphmodule(model, zono_set, input_shape)
    return _zono_sequential(_chain(model), zono_set)


def _convert_to_zono(
    input_set: Union[Star, Zono, Box, ImageStar, ImageZono],
) -> Union[Zono, ImageZono]:
    """The zonotope the pass starts from: a zonotope as given, any other set
    as the zonotope of its interval enclosure, which ``from_bounds`` rounds
    outward so that it holds the enclosure."""
    if isinstance(input_set, (Zono, ImageZono)):
        return input_set
    if isinstance(input_set, ImageStar):
        shape = (input_set.height, input_set.width, input_set.num_channels)
        lb, ub = input_set.estimate_bounds()
        return ImageZono.from_bounds(np.asarray(lb).reshape(shape),
                                     np.asarray(ub).reshape(shape), shape=shape)
    if isinstance(input_set, Star):
        return Zono.from_bounds(*input_set.estimate_bounds())
    if isinstance(input_set, Box):
        return Zono.from_bounds(input_set.lb, input_set.ub)
    _refuse_set(input_set)


def _zono_layer_bounds(sets: list) -> Tuple[np.ndarray, np.ndarray]:
    """Bounds recorded for a nonlinear layer: the hull of the bounds of the
    sets entering it, in the order the sets store their entries. The bounds
    of a set hold its rounding radius, so they hold the real-number range of
    the node."""
    lbs, ubs = zip(*(tuple(np.asarray(end).reshape(-1) for end in s.bounds()) for s in sets))
    return np.min(lbs, axis=0).reshape(-1, 1), np.max(ubs, axis=0).reshape(-1, 1)


def _zono_sequential(layers: list, zono_set: Union[Zono, ImageZono],
                     ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Zonotope pre-pass for a chain of layers."""
    layer_bounds = {}
    current_sets = [zono_set]
    for i, layer in enumerate(layers):
        if isinstance(layer, NONLINEAR_TYPES) and current_sets:
            layer_bounds[_chain_reference(layer, i)] = _zono_layer_bounds(current_sets)
        current_sets = reach_layer(layer, current_sets, method='approx')
    return layer_bounds


def _zono_graphmodule(graph_module: Any, zono_set: Union[Zono, ImageZono],
                      input_shape: Optional[tuple] = None,
                      ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Zonotope pre-pass for GraphModule models.

    Runs the reach executor itself (``n2v.nn.reach._handle_graphmodule``,
    approx, on the zonotope) and records the bounds of the sets entering
    each nonlinear layer. The executor resolves every node's input from its
    own producer, folds constant subgraphs (e.g. a Reshape of a constant),
    broadcasts constants by the tensor shapes, and raises on a node it has
    no rule for, instead of computing on the sets of an unrelated node. If
    it raises, the pass stops there: the bounds recorded up to that node
    came from correctly propagated sets and are kept, and later layers get
    none (the reach computes its own).
    """
    # Inside the function: n2v.nn.reach imports this module.
    from n2v.nn.reach import _handle_graphmodule, layer_references

    references = layer_references(graph_module)
    layer_bounds = {}

    def record(name, module, sets):
        if isinstance(module, NONLINEAR_TYPES) and sets:
            layer_bounds[references[name][0]] = _zono_layer_bounds(sets)

    try:
        _handle_graphmodule(graph_module, [zono_set], 'approx',
                            input_shape=input_shape, _on_layer_input=record)
    except Exception as e:  # noqa: BLE001 - the pre-pass only saves LPs
        logger.debug(
            f'zonotope bound pre-pass stopped ({type(e).__name__}: {e}); '
            f'{len(layer_bounds)} layer(s) have bounds')

    return layer_bounds
