"""
Layer reachability dispatcher - routes computation based on layer type and set type.

Dispatches reachability computation for a single layer based on PyTorch layer type
and input set type, without requiring custom layer wrapper classes.
"""

import warnings
import torch
import torch.nn as nn
import numpy as np
from typing import List

# Import set types
from n2v.sets import Star, Zono, Box, Hexatope, Octatope
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono

# LP solver enum + resolver (coerce kwargs once at the dispatcher boundary)
from n2v.utils.lp_solver_enum import LPSolver, resolve as _resolve_lp

# Profiler hooks (no-op when profiling is disabled)
from n2v.profiling import region, count, LAYER, is_enabled

# Set-representation arrays whose bytes constitute the carried memory. tracemalloc
# does NOT see these (numpy buffers are C-allocated), so memory is measured
# directly from the set's own arrays. Missing attrs are simply skipped.
# Covers Star/ImageStar (V/C/d/predicate_*), Zono/ImageZono (c/V), Box (lb/ub),
# and Hexatope/Octatope (center/generators).
_SET_ARRAY_ATTRS = (
    "V", "C", "d", "c", "lb", "ub", "predicate_lb", "predicate_ub",
    "center", "generators",
)


def _set_nbytes(s) -> int:
    """Total bytes of a set's representation arrays (the memory it carries)."""
    total = 0
    for attr in _SET_ARRAY_ATTRS:
        arr = getattr(s, attr, None)
        if isinstance(arr, np.ndarray):
            total += arr.nbytes
    return total

# Import layer-specific reach functions
from . import linear_reach, relu_reach, conv2d_reach, flatten_reach
from . import maxpool2d_reach, avgpool2d_reach, global_avgpool_reach
from . import batchnorm_reach
from . import pad_reach
from .pad_reach import _PAD_TYPES
from . import reduce_reach
from . import leakyrelu_reach
from . import sigmoid_reach
from . import tanh_reach
from . import conv1d_reach
from . import conv_transpose2d_reach
from . import upsample_reach
from . import sign_reach
from . import round_reach
from . import softmax_reach
from . import trig_reach
from . import kan_reach
from n2v.nn.kan import KANLinear

# ONNX types (onnx2torch is a required dependency)
from onnx2torch.node_converters.global_average_pool import (
    OnnxGlobalAveragePool,
    OnnxGlobalAveragePoolWithKnownInputShape,
)
from onnx2torch.node_converters.reduce import OnnxReduceStaticAxes, OnnxReduceSumStaticAxes
from onnx2torch.node_converters.resize import OnnxResize
from onnx2torch.node_converters.neg import OnnxNeg
from onnx2torch.node_converters.roundings import OnnxRound
from onnx2torch.node_converters.cast import OnnxCast
from onnx2torch.node_converters.functions import OnnxFunction
from onnx2torch.node_converters.transpose import OnnxTranspose
from onnx2torch.node_converters.flatten import OnnxFlatten
from onnx2torch.node_converters.squeeze import (
    OnnxSqueezeStaticAxes,
    OnnxSqueezeDynamicAxes,
)
from onnx2torch.node_converters.unsqueeze import (
    OnnxUnsqueezeStaticAxes,
    OnnxUnsqueezeDynamicAxes,
)
from onnx2torch.node_converters.dropout import OnnxDropoutDynamic

_ONNX_GAP_TYPES = (nn.AdaptiveAvgPool2d, OnnxGlobalAveragePool, OnnxGlobalAveragePoolWithKnownInputShape)
_ONNX_REDUCE_TYPES = (OnnxReduceStaticAxes, OnnxReduceSumStaticAxes)
_ONNX_RESIZE_TYPES = (nn.Upsample, OnnxResize)
_ONNX_NEG_TYPES = (OnnxNeg,)
_ONNX_ROUND_TYPES = (OnnxRound,)
_ONNX_CAST_TYPES = (OnnxCast,)
_ONNX_FUNCTION_TYPES = (OnnxFunction,)
_ONNX_TRANSPOSE_TYPES = (OnnxTranspose,)
_ONNX_FLATTEN_TYPES = (nn.Flatten, OnnxFlatten)
# Squeeze removes only size-1 axes and Unsqueeze inserts size-1 axes, so for a
# FLAT set (Star/Zono/Box) the row-major ordering is unchanged: an exact
# identity, for both static (compile-time attribute) and dynamic (runtime
# tensor input) axes. ImageStar/ImageZono are the exception — see
# ``_shape_identity_star`` / ``_shape_identity_zono`` below.
_SHAPE_IDENTITY_TYPES = (
    OnnxSqueezeStaticAxes, OnnxUnsqueezeStaticAxes,
    OnnxSqueezeDynamicAxes, OnnxUnsqueezeDynamicAxes,
)


def _shape_identity_star(input_sets: List) -> List:
    """Squeeze/Unsqueeze as a flat identity, guarding the ImageStar hazard.

    For a flat Star the row-major order is unchanged, so returning the set is
    exact. An ImageStar instead carries explicit (H, W, C) metadata that does
    NOT record *which* logical axis the op removed/inserted; returning it
    unchanged would leave that metadata describing the pre-op rank. A
    *downstream* channel/spatial broadcast (e.g. a per-channel ``Mul``) keys off
    that stale metadata and would silently pick the wrong axis — an
    over-approximation that no longer contains the true output (unsound). Until
    shape-tracked squeeze/unsqueeze lands we raise loudly rather than risk that;
    flatten before the squeeze if a spatial reshape is intended.
    """
    for s in input_sets:
        if isinstance(s, ImageStar):
            raise NotImplementedError(
                "Squeeze/Unsqueeze on a spatial ImageStar needs tensor-shape "
                "tracking (its H,W,C metadata cannot encode the rank change); "
                "flatten before the squeeze."
            )
    return input_sets


def _shape_identity_zono(input_sets: List) -> List:
    """Squeeze/Unsqueeze flat identity; raises for ImageZono (see
    :func:`_shape_identity_star` for the soundness rationale)."""
    for s in input_sets:
        if isinstance(s, ImageZono):
            raise NotImplementedError(
                "Squeeze/Unsqueeze on a spatial ImageZono needs tensor-shape "
                "tracking (its H,W,C metadata cannot encode the rank change); "
                "flatten before the squeeze."
            )
    return input_sets


# Layers that are the identity at inference time: a no-op for reachability.
# OnnxDropoutDynamic.forward is F.dropout(..., training=self.training); the
# model is in eval mode, so it passes its input through unchanged.
_PASSTHROUGH_TYPES = (
    nn.Identity, nn.Dropout, nn.Dropout2d, nn.Dropout3d, OnnxDropoutDynamic,
)


def reach_layer(
    layer: nn.Module,
    input_sets: List,
    method: str = 'exact',
    **kwargs
) -> List:
    """
    Compute reachable sets through a PyTorch layer.

    Automatically detects the input set type and dispatches to the appropriate
    layer-specific implementation.

    Args:
        layer: PyTorch layer (nn.Linear, nn.ReLU, nn.Conv2d, etc.)
        input_sets: List of input sets (Star, Zono, Box, Hexatope, or Octatope)
        method: 'exact' or 'approx' (not all combinations supported)
        **kwargs: Additional options:
            - lp_solver: LP solver to use
            - verbose: Display option
            - parallel: Enable parallel processing
            - n_workers: Number of workers
            - relax_factor: Relaxation factor for approx methods
            - relax_method: Relaxation strategy
            - kan_split, kan_max_stars, kan_tighten: KAN layers on Star sets
              (see :mod:`n2v.nn.layer_ops.kan_reach`)

    Returns:
        List of output sets (same type as input)

    Raises:
        NotImplementedError: If layer/set combination is not supported
    """

    if not input_sets:
        return []

    # Detect set type from first input
    first_set = input_sets[0]

    # Per-layer profiling region (a true no-op when profiling is disabled).
    with region(type(layer).__name__, LAYER, layer_type=type(layer).__name__):
        count("n_sets_in", len(input_sets))

        # Route based on set type (including ImageStar/ImageZono as subclasses)
        if isinstance(first_set, (Star, ImageStar)):
            out = _reach_layer_star(layer, input_sets, method, **kwargs)
        elif isinstance(first_set, (Zono, ImageZono)):
            out = _reach_layer_zono(layer, input_sets, method, **kwargs)
        elif isinstance(first_set, Box):
            out = _reach_layer_box(layer, input_sets, method, **kwargs)
        elif isinstance(first_set, Hexatope):
            out = _reach_layer_hexatope(layer, input_sets, method, **kwargs)
        elif isinstance(first_set, Octatope):
            out = _reach_layer_octatope(layer, input_sets, method, **kwargs)
        else:
            raise TypeError(
                f"Unsupported set type: {type(first_set).__name__}. "
                f"Supported: Star, ImageStar, Zono, ImageZono, Box, Hexatope, Octatope"
            )

        count("n_sets_out", len(out))
        # Memory carried out of this layer (the n2v-meaningful peak driver).
        if is_enabled():
            count("set_bytes_out", sum(_set_nbytes(s) for s in out))
        return out


def _reach_layer_star(layer: nn.Module, input_sets: List, method: str, **kwargs) -> List:
    """Star set reachability through a layer."""

    if isinstance(layer, nn.Linear):
        return linear_reach.linear_star(layer, input_sets)

    elif isinstance(layer, nn.ReLU):
        lp_solver = _resolve_lp(kwargs.get('lp_solver', LPSolver.DEFAULT))
        verbose = kwargs.get('verbose', False)
        parallel = kwargs.get('parallel', None)
        n_workers = kwargs.get('n_workers', None)
        precomputed_bounds = kwargs.get('precomputed_bounds', None)

        if method == 'exact':
            return relu_reach.relu_star_exact(
                input_sets, lp_solver=lp_solver, verbose=verbose,
                parallel=parallel, n_workers=n_workers,
                precomputed_bounds=precomputed_bounds,
            )
        else:  # approx
            relax_factor = kwargs.get('relax_factor', 0.5)
            relax_method = kwargs.get('relax_method', 'standard')
            return relu_reach.relu_star_approx(
                input_sets, relax_factor, lp_solver, relax_method,
                precomputed_bounds=precomputed_bounds,
            )

    elif isinstance(layer, nn.LeakyReLU):
        gamma = layer.negative_slope
        lp_solver = _resolve_lp(kwargs.get('lp_solver', LPSolver.DEFAULT))
        verbose = kwargs.get('verbose', False)
        precomputed_bounds = kwargs.get('precomputed_bounds', None)
        if method == 'exact':
            return leakyrelu_reach.leakyrelu_star_exact(
                input_sets, gamma=gamma, lp_solver=lp_solver, verbose=verbose,
                precomputed_bounds=precomputed_bounds,
            )
        else:
            return leakyrelu_reach.leakyrelu_star_approx(
                input_sets, gamma=gamma, lp_solver=lp_solver,
                precomputed_bounds=precomputed_bounds,
            )

    elif _is_sigmoid_layer(layer):
        lp_solver = _resolve_lp(kwargs.get('lp_solver', LPSolver.DEFAULT))
        if method == 'exact':
            warnings.warn("Sigmoid does not support exact method; using approx.")
        return sigmoid_reach.sigmoid_star_approx(input_sets, lp_solver=lp_solver)

    elif _is_tanh_layer(layer):
        lp_solver = _resolve_lp(kwargs.get('lp_solver', LPSolver.DEFAULT))
        if method == 'exact':
            warnings.warn("Tanh does not support exact method; using approx.")
        return tanh_reach.tanh_star_approx(input_sets, lp_solver=lp_solver)

    elif _trig_kind(layer) is not None:
        lp_solver = kwargs.get('lp_solver', 'default')
        return trig_reach.trig_star(input_sets, _trig_kind(layer), lp_solver=lp_solver)

    elif isinstance(layer, nn.Softmax):
        lp_solver = kwargs.get('lp_solver', 'default')
        if method == 'exact':
            warnings.warn("Softmax does not support exact method; using approx.")
        return softmax_reach.softmax_star(layer, input_sets, lp_solver=lp_solver)

    elif isinstance(layer, nn.Conv2d):
        return conv2d_reach.conv2d_star(layer, input_sets, method=method, **kwargs)

    elif isinstance(layer, nn.Conv1d):
        return conv1d_reach.conv1d_star(layer, input_sets, **kwargs)

    elif isinstance(layer, nn.ConvTranspose2d):
        return conv_transpose2d_reach.conv_transpose2d_star(
            layer, input_sets, method=method, **kwargs)

    elif isinstance(layer, nn.MaxPool2d):
        lp_solver = _resolve_lp(kwargs.get('lp_solver', LPSolver.DEFAULT))
        verbose = kwargs.get('verbose', False)
        return maxpool2d_reach.maxpool2d_star(
            layer, input_sets, method=method, lp_solver=lp_solver,
            verbose=verbose, **kwargs
        )

    elif isinstance(layer, nn.AvgPool2d):
        return avgpool2d_reach.avgpool2d_star(layer, input_sets, **kwargs)

    elif isinstance(layer, _ONNX_GAP_TYPES):
        return global_avgpool_reach.global_avgpool_star(input_sets)

    elif isinstance(layer, _ONNX_FLATTEN_TYPES):
        return flatten_reach.flatten_star(layer, input_sets)

    elif isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
        return batchnorm_reach.batchnorm_star(layer, input_sets)

    elif isinstance(layer, _PAD_TYPES):
        return pad_reach.pad_star(layer, input_sets)

    elif isinstance(layer, _ONNX_REDUCE_TYPES):
        return reduce_reach.reduce_star(layer, input_sets)

    elif isinstance(layer, _ONNX_RESIZE_TYPES):
        return upsample_reach.upsample_star(layer, input_sets, **kwargs)

    elif isinstance(layer, _ONNX_NEG_TYPES):
        return _neg_sets_star(input_sets)

    elif isinstance(layer, _ONNX_ROUND_TYPES):
        return round_reach.round_star(
            layer, input_sets,
            lp_solver=kwargs.get('lp_solver', 'default'))

    elif isinstance(layer, _ONNX_CAST_TYPES):
        return input_sets

    elif isinstance(layer, _ONNX_TRANSPOSE_TYPES):
        return _transpose_sets_star(layer, input_sets)

    elif _is_sign_layer(layer):
        return sign_reach.sign_star(layer, input_sets, method, **kwargs)

    elif isinstance(layer, _SHAPE_IDENTITY_TYPES):
        return _shape_identity_star(input_sets)

    elif isinstance(layer, _PASSTHROUGH_TYPES):
        return input_sets

    elif isinstance(layer, KANLinear):
        return kan_reach.kan_star(
            layer, input_sets, method=method,
            lp_solver=_resolve_lp(kwargs.get('lp_solver', LPSolver.DEFAULT)),
            kan_split=kwargs.get('kan_split', None),
            kan_max_stars=kwargs.get('kan_max_stars', None),
            kan_tighten=kwargs.get('kan_tighten', None),
            precomputed_bounds=kwargs.get('precomputed_bounds', None),
        )

    elif isinstance(layer, nn.Sequential):
        # Recursively handle Sequential
        current_sets = input_sets
        for sublayer in layer:
            current_sets = reach_layer(sublayer, current_sets, method, **kwargs)
        return current_sets

    else:
        raise NotImplementedError(
            f"Star reachability not implemented for layer type: {type(layer).__name__}"
        )


def _reach_layer_zono(layer: nn.Module, input_sets: List, method: str, **kwargs) -> List:
    """Zonotope reachability through a layer."""

    if isinstance(layer, nn.Linear):
        return linear_reach.linear_zono(layer, input_sets)

    elif isinstance(layer, nn.ReLU):
        return relu_reach.relu_zono_approx(input_sets)

    elif isinstance(layer, nn.LeakyReLU):
        return leakyrelu_reach.leakyrelu_zono_approx(input_sets, gamma=layer.negative_slope)

    elif _is_sigmoid_layer(layer):
        return sigmoid_reach.sigmoid_zono_approx(input_sets)

    elif _is_tanh_layer(layer):
        return tanh_reach.tanh_zono_approx(input_sets)

    elif _trig_kind(layer) is not None:
        return trig_reach.trig_zono(input_sets, _trig_kind(layer))

    elif isinstance(layer, nn.Conv2d):
        return conv2d_reach.conv2d_zono(layer, input_sets)

    elif isinstance(layer, nn.ConvTranspose2d):
        return conv_transpose2d_reach.conv_transpose2d_zono(
            layer, input_sets)

    elif isinstance(layer, nn.Conv1d):
        return conv1d_reach.conv1d_zono(layer, input_sets, **kwargs)

    elif isinstance(layer, nn.MaxPool2d):
        return maxpool2d_reach.maxpool2d_zono(layer, input_sets)

    elif isinstance(layer, nn.AvgPool2d):
        return avgpool2d_reach.avgpool2d_zono(layer, input_sets)

    elif isinstance(layer, _ONNX_GAP_TYPES):
        return global_avgpool_reach.global_avgpool_zono(input_sets)

    elif isinstance(layer, _ONNX_FLATTEN_TYPES):
        return flatten_reach.flatten_zono(layer, input_sets)

    elif isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
        return batchnorm_reach.batchnorm_zono(layer, input_sets)

    elif isinstance(layer, _PAD_TYPES):
        return pad_reach.pad_zono(layer, input_sets)

    elif isinstance(layer, _ONNX_REDUCE_TYPES):
        return reduce_reach.reduce_zono(layer, input_sets)

    elif isinstance(layer, _ONNX_RESIZE_TYPES):
        return upsample_reach.upsample_zono(layer, input_sets, **kwargs)

    elif isinstance(layer, _ONNX_NEG_TYPES):
        return _neg_sets_zono(input_sets)

    elif isinstance(layer, _ONNX_ROUND_TYPES):
        return round_reach.round_zono(layer, input_sets)

    elif isinstance(layer, _ONNX_CAST_TYPES):
        return input_sets

    elif isinstance(layer, _ONNX_TRANSPOSE_TYPES):
        return _transpose_sets_zono(layer, input_sets)

    elif _is_sign_layer(layer):
        return sign_reach.sign_zono(input_sets)

    elif isinstance(layer, _SHAPE_IDENTITY_TYPES):
        return _shape_identity_zono(input_sets)

    elif isinstance(layer, _PASSTHROUGH_TYPES):
        return input_sets

    elif isinstance(layer, KANLinear):
        return kan_reach.kan_zono(layer, input_sets)

    elif isinstance(layer, nn.Sequential):
        current_sets = input_sets
        for sublayer in layer:
            current_sets = reach_layer(sublayer, current_sets, method, **kwargs)
        return current_sets

    else:
        raise NotImplementedError(
            f"Zono reachability not implemented for layer type: {type(layer).__name__}"
        )


def _reach_layer_box(layer: nn.Module, input_sets: List, method: str, **kwargs) -> List:
    """Box reachability through a layer."""

    if isinstance(layer, nn.Linear):
        return linear_reach.linear_box(layer, input_sets)

    elif isinstance(layer, nn.ReLU):
        return relu_reach.relu_box(input_sets)

    elif isinstance(layer, nn.LeakyReLU):
        return leakyrelu_reach.leakyrelu_box(input_sets, gamma=layer.negative_slope)

    elif _is_sigmoid_layer(layer):
        return sigmoid_reach.sigmoid_box(input_sets)

    elif _is_tanh_layer(layer):
        return tanh_reach.tanh_box(input_sets)

    elif _trig_kind(layer) is not None:
        return trig_reach.trig_box(input_sets, _trig_kind(layer))

    elif isinstance(layer, nn.Conv1d):
        return conv1d_reach.conv1d_box(layer, input_sets, **kwargs)

    elif isinstance(layer, _ONNX_FLATTEN_TYPES):
        return flatten_reach.flatten_box(layer, input_sets)

    elif isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
        return batchnorm_reach.batchnorm_box(layer, input_sets)

    elif isinstance(layer, _ONNX_REDUCE_TYPES):
        return reduce_reach.reduce_box(layer, input_sets)

    elif isinstance(layer, _ONNX_NEG_TYPES):
        return _neg_sets_box(input_sets)

    elif isinstance(layer, _ONNX_ROUND_TYPES):
        return round_reach.round_box(layer, input_sets)

    elif isinstance(layer, nn.Softmax):
        return softmax_reach.softmax_box(layer, input_sets)

    elif isinstance(layer, _ONNX_CAST_TYPES):
        return input_sets

    elif isinstance(layer, _ONNX_TRANSPOSE_TYPES):
        return _transpose_sets_box(layer, input_sets)

    elif _is_sign_layer(layer):
        return sign_reach.sign_box(input_sets)

    elif isinstance(layer, _SHAPE_IDENTITY_TYPES):
        return input_sets

    elif isinstance(layer, _PASSTHROUGH_TYPES):
        return input_sets

    elif isinstance(layer, KANLinear):
        return kan_reach.kan_box(layer, input_sets)

    elif isinstance(layer, nn.Sequential):
        current_sets = input_sets
        for sublayer in layer:
            current_sets = reach_layer(sublayer, current_sets, method, **kwargs)
        return current_sets

    else:
        raise NotImplementedError(
            f"Box reachability not implemented for layer type: {type(layer).__name__}"
        )


def _reach_layer_hexatope(layer: nn.Module, input_sets: List, method: str, **kwargs) -> List:
    """Hexatope reachability through a layer."""

    if isinstance(layer, nn.Linear):
        return linear_reach.linear_hexatope(layer, input_sets)

    elif isinstance(layer, nn.ReLU):
        verbose = kwargs.get('verbose', False)
        solver = kwargs.get('solver', None)
        return relu_reach.relu_hexatope_approx(input_sets, verbose=verbose, solver=solver)

    elif isinstance(layer, _ONNX_FLATTEN_TYPES):
        return flatten_reach.flatten_hexatope(layer, input_sets)

    elif isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
        scale, shift = batchnorm_reach._get_bn_params(layer)
        dummy = nn.Linear(len(scale), len(scale), bias=True)
        with torch.no_grad():
            dummy.weight.copy_(torch.from_numpy(np.diag(scale)).float())
            dummy.bias.copy_(torch.from_numpy(shift).float())
        return linear_reach.linear_hexatope(dummy, input_sets)

    elif isinstance(layer, _ONNX_NEG_TYPES):
        return _neg_sets_hexatope(input_sets)

    elif isinstance(layer, _ONNX_CAST_TYPES):
        return input_sets

    elif isinstance(layer, _SHAPE_IDENTITY_TYPES):
        return input_sets

    elif isinstance(layer, _PASSTHROUGH_TYPES):
        return input_sets

    elif isinstance(layer, nn.Sequential):
        current_sets = input_sets
        for sublayer in layer:
            current_sets = reach_layer(sublayer, current_sets, method, **kwargs)
        return current_sets

    else:
        raise NotImplementedError(
            f"Hexatope reachability not implemented for layer type: {type(layer).__name__}"
        )


def _reach_layer_octatope(layer: nn.Module, input_sets: List, method: str, **kwargs) -> List:
    """Octatope reachability through a layer."""

    if isinstance(layer, nn.Linear):
        return linear_reach.linear_octatope(layer, input_sets)

    elif isinstance(layer, nn.ReLU):
        verbose = kwargs.get('verbose', False)
        solver = kwargs.get('solver', None)
        return relu_reach.relu_octatope_approx(input_sets, verbose=verbose, solver=solver)

    elif isinstance(layer, _ONNX_FLATTEN_TYPES):
        return flatten_reach.flatten_octatope(layer, input_sets)

    elif isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
        scale, shift = batchnorm_reach._get_bn_params(layer)
        dummy = nn.Linear(len(scale), len(scale), bias=True)
        with torch.no_grad():
            dummy.weight.copy_(torch.from_numpy(np.diag(scale)).float())
            dummy.bias.copy_(torch.from_numpy(shift).float())
        return linear_reach.linear_octatope(dummy, input_sets)

    elif isinstance(layer, _ONNX_NEG_TYPES):
        return _neg_sets_octatope(input_sets)

    elif isinstance(layer, _ONNX_CAST_TYPES):
        return input_sets

    elif isinstance(layer, _SHAPE_IDENTITY_TYPES):
        return input_sets

    elif isinstance(layer, _PASSTHROUGH_TYPES):
        return input_sets

    elif isinstance(layer, nn.Sequential):
        current_sets = input_sets
        for sublayer in layer:
            current_sets = reach_layer(sublayer, current_sets, method, **kwargs)
        return current_sets

    else:
        raise NotImplementedError(
            f"Octatope reachability not implemented for layer type: {type(layer).__name__}"
        )


# ===========================================================================
# OnnxFunction helpers — detect Sign activation
# ===========================================================================

def _is_sign_layer(layer: nn.Module) -> bool:
    """Check if layer is a Sign activation (OnnxFunction wrapping torch.sign)."""
    if isinstance(layer, _ONNX_FUNCTION_TYPES):
        return getattr(layer, 'function', None) is torch.sign
    return False


def _is_tanh_layer(layer: nn.Module) -> bool:
    """Tanh as nn.Tanh OR an OnnxFunction wrapping torch.tanh (a bare
    ONNX Tanh node converts to the latter)."""
    if isinstance(layer, nn.Tanh):
        return True
    if isinstance(layer, _ONNX_FUNCTION_TYPES):
        return getattr(layer, 'function', None) is torch.tanh
    return False


def _is_sigmoid_layer(layer: nn.Module) -> bool:
    """Sigmoid as nn.Sigmoid OR an OnnxFunction wrapping torch.sigmoid."""
    if isinstance(layer, nn.Sigmoid):
        return True
    if isinstance(layer, _ONNX_FUNCTION_TYPES):
        return getattr(layer, 'function', None) is torch.sigmoid
    return False


def _trig_kind(layer: nn.Module):
    """Return 'sin'/'cos' if layer is an OnnxFunction wrapping
    torch.sin/torch.cos, else None."""
    if isinstance(layer, _ONNX_FUNCTION_TYPES):
        fn = getattr(layer, 'function', None)
        if fn is torch.sin:
            return 'sin'
        if fn is torch.cos:
            return 'cos'
    return None


# ===========================================================================
# OnnxNeg helpers — negate sets (multiply by -1)
# ===========================================================================

def _neg_sets_star(input_sets: List) -> List:
    """Negate Star/ImageStar sets: multiply V matrix by -1."""
    output = []
    for s in input_sets:
        if isinstance(s, ImageStar):
            new_V = -s.V
            output.append(ImageStar(
                new_V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                s.height, s.width, s.num_channels
            ))
        else:
            new_V = -s.V
            output.append(Star(new_V, s.C, s.d, s.predicate_lb, s.predicate_ub))
    return output


def _neg_sets_zono(input_sets: List) -> List:
    """Negate Zono/ImageZono sets: negate center and generators."""
    output = []
    for s in input_sets:
        if isinstance(s, ImageZono):
            output.append(ImageZono(-s.c, -s.V, s.height, s.width, s.num_channels))
        else:
            output.append(Zono(-s.c, -s.V))
    return output


def _neg_sets_box(input_sets: List) -> List:
    """Negate Box sets: swap and negate bounds."""
    output = []
    for s in input_sets:
        output.append(Box(-s.ub, -s.lb))
    return output


def _neg_sets_hexatope(input_sets: List) -> List:
    """Negate Hexatope sets via affine map with -I."""
    import torch
    output = []
    for s in input_sets:
        dummy = nn.Linear(s.dim, s.dim, bias=False)
        with torch.no_grad():
            dummy.weight.copy_(torch.from_numpy(-np.eye(s.dim)).float())
        result = linear_reach.linear_hexatope(dummy, [s])
        output.extend(result)
    return output


def _neg_sets_octatope(input_sets: List) -> List:
    """Negate Octatope sets via affine map with -I."""
    import torch
    output = []
    for s in input_sets:
        dummy = nn.Linear(s.dim, s.dim, bias=False)
        with torch.no_grad():
            dummy.weight.copy_(torch.from_numpy(-np.eye(s.dim)).float())
        result = linear_reach.linear_octatope(dummy, [s])
        output.extend(result)
    return output


# ===========================================================================
# OnnxTranspose helpers — permute tensor AXES of sets
#
# Transpose is a bijection on tensor entries: x = c + V·a implies
# transpose(x) = transpose(c) + transpose(V)·a, so permuting V's rows by
# the same bijection is EXACT; constraints are untouched. ImageStar/
# ImageZono carry their tensor shape, so arbitrary batch-preserving perms
# are supported. Flat sets carry no shape: only perms that provably leave
# the flat layout unchanged (the size-1 batch axis moving) are allowed —
# anything else raises until shape tracking lands, replacing the previous
# silent row-permutation which mis-read axis indices as row indices.
# ===========================================================================

def _flat_perm_is_identity(perm) -> bool:
    """Does the perm only move the (size-1) batch axis? Then the flat
    data layout is unchanged regardless of the unknown tensor shape."""
    if perm is None:
        return False
    non_batch = [p for p in perm if p != 0]
    return all(a < b for a, b in zip(non_batch, non_batch[1:]))


def _transpose_imagestar_perm(layer: nn.Module, rank: int = 4):
    perm = layer.perm
    if perm is None:
        perm = list(range(rank))[::-1]  # ONNX default: reverse all axes
    return [int(p) for p in perm]


def _transpose_sets_star(layer: nn.Module, input_sets: List) -> List:
    output_sets = []
    for s in input_sets:
        if isinstance(s, ImageStar):
            perm = _transpose_imagestar_perm(layer)
            if len(perm) != 4 or perm[0] != 0:
                raise NotImplementedError(
                    f"ImageStar transpose requires a batch-preserving "
                    f"rank-4 perm, got {perm}"
                )
            spatial = [p - 1 for p in perm[1:]]   # over (C, H, W)
            V_chw = np.transpose(s.V, (2, 0, 1, 3))
            V_t = np.transpose(V_chw, spatial + [3])
            c_new, h_new, w_new = V_t.shape[0], V_t.shape[1], V_t.shape[2]
            V_hwc = np.transpose(V_t, (1, 2, 0, 3))
            output_sets.append(ImageStar(
                V_hwc, s.C, s.d, s.predicate_lb, s.predicate_ub,
                h_new, w_new, c_new))
        elif _flat_perm_is_identity(layer.perm):
            output_sets.append(s)
        else:
            raise NotImplementedError(
                f"Transpose with perm={layer.perm} on a flat Star needs "
                f"tensor-shape tracking (only batch-axis moves are safe "
                f"without it)"
            )
    return output_sets


def _transpose_sets_zono(layer: nn.Module, input_sets: List) -> List:
    output_sets = []
    for s in input_sets:
        if isinstance(s, ImageZono):
            perm = _transpose_imagestar_perm(layer)
            if len(perm) != 4 or perm[0] != 0:
                raise NotImplementedError(
                    f"ImageZono transpose requires a batch-preserving "
                    f"rank-4 perm, got {perm}"
                )
            spatial = [p - 1 for p in perm[1:]]
            h, w, c = s.height, s.width, s.num_channels
            # Row mapping via an index tensor (same path as the data).
            idx = np.arange(h * w * c).reshape(h, w, c)      # HWC storage
            idx_chw = np.transpose(idx, (2, 0, 1))
            idx_t = np.transpose(idx_chw, spatial)
            c_new, h_new, w_new = idx_t.shape
            rows = np.transpose(idx_t, (1, 2, 0)).flatten()  # new HWC order
            output_sets.append(ImageZono(
                s.c[rows, :], s.V[rows, :], h_new, w_new, c_new))
        elif _flat_perm_is_identity(layer.perm):
            output_sets.append(s)
        else:
            raise NotImplementedError(
                f"Transpose with perm={layer.perm} on a flat Zono needs "
                f"tensor-shape tracking"
            )
    return output_sets


def _transpose_sets_box(layer: nn.Module, input_sets: List) -> List:
    output_sets = []
    for s in input_sets:
        if _flat_perm_is_identity(layer.perm):
            output_sets.append(s)
        else:
            raise NotImplementedError(
                f"Transpose with perm={layer.perm} on a Box needs "
                f"tensor-shape tracking"
            )
    return output_sets
