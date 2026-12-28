"""
The table of layer rules.

A layer rule maps a list of sets through one operation of a network
(n2v.reachability.rule). The table RULES holds every rule, under the layer
word of the operation, the class of the set and the method: exact for a rule
that returns the image of the set in real arithmetic, approx for a rule that
returns a set holding the image.

A layer word names one operation, whatever class it arrives as: nn.Flatten
and the Flatten of an ONNX file are both Flatten. layer_word gives the word
of a module, and of a layer of a graph network, which is a layer spec of
n2v.utils.gnn_loader and no torch module.
"""

from typing import Callable, Dict, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
from onnx2torch.node_converters.activations import OnnxErf, OnnxSoftmaxV1V11
from onnx2torch.node_converters.binary_math_operations import OnnxBinaryMathOperation
from onnx2torch.node_converters.cast import OnnxCast
from onnx2torch.node_converters.clip import OnnxClip
from onnx2torch.node_converters.comparisons import OnnxCompare
from onnx2torch.node_converters.concat import OnnxConcat
from onnx2torch.node_converters.dropout import OnnxDropoutDynamic
from onnx2torch.node_converters.flatten import OnnxFlatten
from onnx2torch.node_converters.functions import OnnxFunction
from onnx2torch.node_converters.gather import OnnxGather
from onnx2torch.node_converters.identity import OnnxCopyIdentity
from onnx2torch.node_converters.global_average_pool import (
    OnnxGlobalAveragePool,
    OnnxGlobalAveragePoolWithKnownInputShape,
)
from onnx2torch.node_converters.matmul import OnnxMatMul
from onnx2torch.node_converters.neg import OnnxNeg
from onnx2torch.node_converters.pow import OnnxPow, OnnxSqrt
from onnx2torch.node_converters.layer_norm import OnnxLayerNorm
from onnx2torch.node_converters.reciprocal import OnnxReciprocal
from onnx2torch.node_converters.reduce import OnnxReduceStaticAxes, OnnxReduceSumStaticAxes
from onnx2torch.node_converters.reshape import OnnxReshape
from onnx2torch.node_converters.resize import OnnxResize
from onnx2torch.node_converters.roundings import OnnxRound
from onnx2torch.node_converters.slice import OnnxSlice, OnnxSliceV9
from onnx2torch.node_converters.split import OnnxSplit, OnnxSplit13
from onnx2torch.node_converters.squeeze import OnnxSqueezeDynamicAxes, OnnxSqueezeStaticAxes
from onnx2torch.node_converters.transpose import OnnxTranspose
from onnx2torch.node_converters.unsqueeze import OnnxUnsqueezeDynamicAxes, OnnxUnsqueezeStaticAxes
from onnx2torch.node_converters.where import OnnxWhere

from n2v.nn.layer_ops.avgpool2d_reach import avgpool2d_star_exact, avgpool2d_zono_exact
from n2v.nn.layer_ops.bilinear_matmul_reach import (
    matmul_box_approx,
    matmul_hexatope_exact,
    matmul_octatope_exact,
    matmul_star_approx,
    matmul_star_exact,
    matmul_zono_approx,
    matmul_zono_exact,
)
from n2v.nn.layer_ops.batchnorm_reach import (
    batchnorm_box_exact,
    batchnorm_hexatope_exact,
    batchnorm_octatope_exact,
    batchnorm_star_exact,
    batchnorm_zono_exact,
)
from n2v.nn.layer_ops.conv1d_reach import conv1d_box_approx, conv1d_star_exact, conv1d_zono_exact
from n2v.nn.layer_ops.conv2d_reach import conv2d_star_exact, conv2d_zono_exact
from n2v.nn.layer_ops.conv_transpose2d_reach import conv_transpose2d_star_exact, conv_transpose2d_zono_exact
from n2v.nn.layer_ops.flatten_reach import (
    flatten_box_exact,
    flatten_hexatope_exact,
    flatten_octatope_exact,
    flatten_star_exact,
    flatten_zono_exact,
)
from n2v.nn.layer_ops.gcn_reach import gcn_star_exact
from n2v.nn.layer_ops.gine_reach import gine_star_approx
from n2v.nn.layer_ops.global_add_pool_reach import global_add_pool_star_exact
from n2v.nn.layer_ops.global_avgpool_reach import global_avgpool_star_exact, global_avgpool_zono_exact
from n2v.nn.layer_ops.global_mean_pool_reach import global_mean_pool_star_exact
from n2v.nn.layer_ops.leakyrelu_reach import (
    leakyrelu_box_exact,
    leakyrelu_star_approx,
    leakyrelu_star_exact,
    leakyrelu_zono_approx,
)
from n2v.nn.layer_ops.linear_reach import (
    linear_box_approx,
    linear_hexatope_exact,
    linear_octatope_exact,
    linear_star_exact,
    linear_zono_exact,
)
from n2v.nn.layer_ops.maxpool2d_reach import maxpool2d_star_approx, maxpool2d_star_exact, maxpool2d_zono_approx
from n2v.nn.layer_ops.pad_reach import _PAD_TYPES, pad_star_exact, pad_zono_exact
from n2v.nn.layer_ops.pow_reach import (
    pow_box_exact,
    pow_star_approx,
    pow_star_exact,
    pow_zono_approx,
    pow_zono_exact,
)
from n2v.nn.layer_ops.relu_reach import (
    relu_box_exact,
    relu_hexatope_approx,
    relu_octatope_approx,
    relu_star_approx,
    relu_star_exact,
    relu_zono_approx,
)
from n2v.nn.layer_ops.round_reach import round_box_approx, round_star_approx, round_zono_approx
from n2v.nn.layer_ops.sage_reach import sage_star_exact
from n2v.nn.layer_ops.sigmoid_reach import sigmoid_box_exact, sigmoid_star_approx, sigmoid_zono_approx
from n2v.nn.layer_ops.sign_reach import sign_box_approx, sign_star_approx, sign_star_exact, sign_zono_approx
from n2v.nn.layer_ops.softmax_reach import softmax_box_approx, softmax_star_approx, softmax_zono_approx
from n2v.nn.layer_ops.tanh_reach import tanh_box_exact, tanh_star_approx, tanh_zono_approx
from n2v.nn.layer_ops.upsample_reach import upsample_star_exact, upsample_zono_exact
from n2v.reachability.layers._implicit import (
    linear_implicit_exact,
    matmul_implicit_approx,
    neg_implicit_exact,
    reduce_mean_implicit_exact,
    reduce_sum_implicit_exact,
    relu_implicit_approx,
    softmax_implicit_approx,
)
from n2v.reachability.layers._implicit_image import (
    avgpool2d_implicit_exact,
    batchnorm_implicit_exact,
    conv1d_implicit_exact,
    conv2d_implicit_exact,
    conv_transpose2d_implicit_exact,
    global_avgpool_implicit_exact,
    maxpool2d_implicit_approx,
    pad_implicit_exact,
    upsample_implicit_exact,
)
from n2v.reachability.layers.add import (
    add_box_approx,
    add_box_exact,
    add_hexatope_exact,
    add_octatope_exact,
    add_star_approx,
    add_star_exact,
    add_zono_approx,
    add_zono_exact,
)
from n2v.reachability.layers.cast import (
    cast_box_exact,
    cast_hexatope_exact,
    cast_octatope_exact,
    cast_star_exact,
    cast_zono_exact,
)
from n2v.reachability.layers.ceil import ceil_box_approx, ceil_star_approx, ceil_zono_approx
from n2v.reachability.layers.clip import clip_box_exact, clip_star_approx, clip_zono_approx
from n2v.reachability.layers.compare import compare_box_approx, compare_star_approx, compare_zono_approx
from n2v.reachability.layers.concat import (
    concat_box_approx,
    concat_star_approx,
    concat_star_exact,
    concat_zono_approx,
)
from n2v.reachability.layers.cos import cos_box_exact, cos_star_approx, cos_zono_approx
from n2v.reachability.layers.div import (
    div_box_approx,
    div_box_exact,
    div_star_approx,
    div_star_exact,
    div_zono_approx,
    div_zono_exact,
)
from n2v.reachability.layers.dropout import (
    dropout_box_exact,
    dropout_hexatope_exact,
    dropout_octatope_exact,
    dropout_star_exact,
    dropout_zono_exact,
)
from n2v.reachability.layers.erf import erf_box_approx, erf_star_approx, erf_zono_approx
from n2v.reachability.layers.floor import floor_box_approx, floor_star_approx, floor_zono_approx
from n2v.reachability.layers.gather import gather_box_exact, gather_star_exact, gather_zono_exact
from n2v.reachability.layers.gelu import gelu_box_approx, gelu_star_approx, gelu_zono_approx
from n2v.reachability.layers.identity import (
    identity_box_exact,
    identity_hexatope_exact,
    identity_octatope_exact,
    identity_star_exact,
    identity_zono_exact,
)
from n2v.reachability.layers.kan import (
    kan_box_approx, kan_star_approx, kan_zono_approx, piecewise_linear_kan_box_approx,
    piecewise_linear_kan_star_approx, piecewise_linear_kan_star_exact, piecewise_linear_kan_zono_approx)
from n2v.reachability.layers.mul import (
    mul_box_approx,
    mul_box_exact,
    mul_star_approx,
    mul_star_exact,
    mul_zono_approx,
    mul_zono_exact,
)
from n2v.reachability.layers.neg import (
    neg_box_exact,
    neg_hexatope_exact,
    neg_octatope_exact,
    neg_star_exact,
    neg_zono_exact,
)
from n2v.reachability.layers.layer_norm import (
    layer_norm_box_approx,
    layer_norm_star_approx,
    layer_norm_zono_approx,
    rms_norm_box_approx,
    rms_norm_star_approx,
    rms_norm_zono_approx,
)
from n2v.reachability.layers.reciprocal import (
    reciprocal_box_exact,
    reciprocal_star_approx,
    reciprocal_zono_approx,
)
from n2v.reachability.layers.neural_ode import (
    linear_neural_ode_box_approx,
    linear_neural_ode_star_exact,
    linear_neural_ode_zono_exact,
    neural_ode_box_approx,
    neural_ode_star_approx,
    neural_ode_zono_approx,
)
from n2v.reachability.layers.reduce_log_sum_exp import (
    reduce_log_sum_exp_box_exact,
    reduce_log_sum_exp_star_exact,
    reduce_log_sum_exp_zono_exact,
)
from n2v.reachability.layers.reduce_max import reduce_max_box_exact, reduce_max_star_exact, reduce_max_zono_exact
from n2v.reachability.layers.reduce_mean import reduce_mean_box_exact, reduce_mean_star_exact, reduce_mean_zono_exact
from n2v.reachability.layers.reduce_min import reduce_min_box_exact, reduce_min_star_exact, reduce_min_zono_exact
from n2v.reachability.layers.reduce_prod import reduce_prod_box_exact, reduce_prod_star_exact, reduce_prod_zono_exact
from n2v.reachability.layers.reduce_sum import reduce_sum_box_exact, reduce_sum_star_exact, reduce_sum_zono_exact
from n2v.reachability.layers.reshape import (
    TensorReshape,
    reshape_box_exact,
    reshape_hexatope_exact,
    reshape_octatope_exact,
    reshape_star_exact,
    reshape_zono_exact,
)
from n2v.reachability.layers.silu import silu_box_approx, silu_star_approx, silu_zono_approx
from n2v.reachability.layers.sin import sin_box_exact, sin_star_approx, sin_zono_approx
from n2v.reachability.layers.slice import slice_box_exact, slice_star_exact, slice_zono_exact
from n2v.reachability.layers.split import split_box_exact, split_star_exact, split_zono_exact
from n2v.reachability.layers.sqrt import sqrt_box_exact, sqrt_star_approx, sqrt_zono_approx
from n2v.reachability.layers.squeeze import (
    squeeze_box_exact,
    squeeze_hexatope_exact,
    squeeze_octatope_exact,
    squeeze_star_exact,
    squeeze_zono_exact,
)
from n2v.reachability.layers.sub import (
    sub_box_approx,
    sub_box_exact,
    sub_hexatope_exact,
    sub_octatope_exact,
    sub_star_approx,
    sub_star_exact,
    sub_zono_approx,
    sub_zono_exact,
)
from n2v.reachability.layers.transpose import transpose_box_exact, transpose_star_exact, transpose_zono_exact
from n2v.reachability.layers.unsqueeze import (
    unsqueeze_box_exact,
    unsqueeze_hexatope_exact,
    unsqueeze_octatope_exact,
    unsqueeze_star_exact,
    unsqueeze_zono_exact,
)
from n2v.reachability.layers.where import where_box_approx, where_star_approx, where_zono_approx
from n2v.nn.kan import KANLinear
from n2v.nn.neural_ode import NeuralODE
from n2v.sets import Box, GraphStar, Hexatope, ImplicitStar, Octatope, Star, Zono
from n2v.utils import onnx_modules
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.erf_gelu import ErfGELU
from n2v.utils.gnn_loader import (
    GCNLayerSpec,
    GINELayerSpec,
    GlobalAddPoolSpec,
    GlobalMeanPoolSpec,
    SAGELayerSpec,
)
from n2v.utils.rms_norm import RMSNorm

# The function that an OnnxFunction module wraps, and the word of the layer.
_FUNCTION_WORDS = (
    (torch.sigmoid, 'Sigmoid'),
    (torch.tanh, 'Tanh'),
    (torch.sin, 'Sin'),
    (torch.cos, 'Cos'),
    (torch.sign, 'Sign'),
)

# The rounding function that an OnnxRound module carries, by its name, and
# the word of the layer.
_ROUNDING_WORDS = {'round': 'Round', 'floor': 'Floor', 'ceil': 'Ceil'}

# The function that an ONNX node of two operands, entry by entry, carries, by
# its name, and the word of the layer.
_BINARY_WORDS = {'add': 'Add', 'sub': 'Sub', 'mul': 'Mul', '_onnx_div': 'Div'}

# The words of the reductions that a rule answers. ReduceSum and ReduceMean
# are affine maps. The other four are answered only over axes of size 1,
# where each returns its input.
_REDUCE_WORDS = ('ReduceSum', 'ReduceMean', 'ReduceMax', 'ReduceMin', 'ReduceProd', 'ReduceLogSumExp')

# The layer specs of a graph network, and the word of the layer.
_GRAPH_WORDS = (
    (GCNLayerSpec, 'GCNConv'),
    (SAGELayerSpec, 'SAGEConv'),
    (GINELayerSpec, 'GINEConv'),
    (GlobalAddPoolSpec, 'GlobalAddPool'),
    (GlobalMeanPoolSpec, 'GlobalMeanPool'),
)


def layer_word(layer) -> Optional[str]:
    """The layer word of a module or of a layer spec of a graph network, or
    None when no rule knows the layer.

    A subclass of a class listed here has the word of that class.
    """
    for spec, word in _GRAPH_WORDS:
        if isinstance(layer, spec):
            return word
    if isinstance(layer, nn.Linear):
        return 'Linear'
    if isinstance(layer, KANLinear):
        return 'PiecewiseLinearKAN' if layer.is_piecewise_affine else 'KANLinear'
    if isinstance(layer, nn.ReLU):
        return 'ReLU'
    if isinstance(layer, nn.LeakyReLU):
        return 'LeakyReLU'
    if isinstance(layer, nn.Sigmoid):
        return 'Sigmoid'
    if isinstance(layer, nn.Tanh):
        return 'Tanh'
    if isinstance(layer, NeuralODE):
        return 'LinearNeuralODE' if layer.is_linear else 'NeuralODE'
    if isinstance(layer, (nn.GELU, ErfGELU)):
        return 'GELU'
    if isinstance(layer, nn.SiLU):
        return 'SiLU'
    if isinstance(layer, OnnxErf):
        return 'Erf'
    if isinstance(layer, OnnxSqrt):
        return 'Sqrt'
    if isinstance(layer, OnnxReciprocal):
        return 'Reciprocal'
    if isinstance(layer, (nn.LayerNorm, OnnxLayerNorm)):
        return 'LayerNorm'
    if isinstance(layer, RMSNorm):
        return 'RMSNorm'
    if isinstance(layer, (OnnxClip, nn.Hardtanh)):          # nn.ReLU6 is a Hardtanh
        return 'Clip'
    if isinstance(layer, OnnxFunction):
        function = getattr(layer, 'function', None)
        for known, word in _FUNCTION_WORDS:
            if function is known:
                return word
        return None
    if isinstance(layer, nn.Softmax):
        return 'Softmax'
    if isinstance(layer, OnnxSoftmaxV1V11):
        return None if layer.is_log else 'Softmax'
    if isinstance(layer, nn.Conv2d):
        return 'Conv2d'
    if isinstance(layer, nn.Conv1d):
        return 'Conv1d'
    if isinstance(layer, nn.ConvTranspose2d):
        return 'ConvTranspose2d'
    if isinstance(layer, nn.MaxPool2d):
        return 'MaxPool2d'
    if isinstance(layer, nn.AvgPool2d):
        return 'AvgPool2d'
    if isinstance(layer, (nn.AdaptiveAvgPool2d, OnnxGlobalAveragePool, OnnxGlobalAveragePoolWithKnownInputShape)):
        return 'GlobalAvgPool'
    if isinstance(layer, (nn.Flatten, OnnxFlatten, onnx_modules.OnnxFlatten)):
        return 'Flatten'
    if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
        return 'BatchNorm'
    if isinstance(layer, _PAD_TYPES):
        return 'Pad'
    if isinstance(layer, OnnxReduceSumStaticAxes):
        return 'ReduceSum'
    if isinstance(layer, OnnxReduceStaticAxes):
        word = getattr(layer, 'operation_type', None)
        return word if word in _REDUCE_WORDS else None
    if isinstance(layer, (nn.Upsample, OnnxResize)):
        return 'Upsample'
    if isinstance(layer, OnnxNeg):
        return 'Neg'
    if isinstance(layer, OnnxRound):
        return _ROUNDING_WORDS.get(getattr(layer.round_function, '__name__', None))
    if isinstance(layer, OnnxCast):
        # A cast to bool is x != 0, not a change of the number type.
        return 'Compare' if layer.torch_dtype is torch.bool else 'Cast'
    if isinstance(layer, OnnxCompare):
        return 'Compare'
    if isinstance(layer, OnnxWhere):
        return 'Where'
    if isinstance(layer, OnnxTranspose):
        return 'Transpose'
    if isinstance(layer, (OnnxSqueezeStaticAxes, OnnxSqueezeDynamicAxes)):
        return 'Squeeze'
    if isinstance(layer, (OnnxUnsqueezeStaticAxes, OnnxUnsqueezeDynamicAxes)):
        return 'Unsqueeze'
    if isinstance(layer, (nn.Identity, OnnxCopyIdentity)):
        return 'Identity'
    if isinstance(layer, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, OnnxDropoutDynamic)):
        return 'Dropout'
    if isinstance(layer, OnnxBinaryMathOperation):
        return _BINARY_WORDS.get(getattr(getattr(layer, 'math_op_function', None), '__name__', None))
    if isinstance(layer, OnnxMatMul):
        return 'MatMul'
    if isinstance(layer, OnnxPow):
        return 'Pow'
    if isinstance(layer, OnnxConcat):
        return 'Concat'
    if isinstance(layer, (OnnxReshape, TensorReshape)):
        return 'Reshape'
    if isinstance(layer, (OnnxSlice, onnx_modules.OnnxSlice, OnnxSliceV9)):
        return 'Slice'
    if isinstance(layer, OnnxGather):
        return 'Gather'
    if isinstance(layer, (OnnxSplit, OnnxSplit13, onnx_modules.OnnxSplit18)):
        return 'Split'
    return None


# One row per rule: (layer word, class of the set, method) -> the rule. An
# image set and a graph set have rows of their own; where the rule of the
# flat set also answers them, the rows name the same function.
RULES: Dict[Tuple[str, type, str], Callable] = {
    ('Linear', Star, 'exact'): linear_star_exact,
    ('Linear', Zono, 'exact'): linear_zono_exact,
    ('Linear', Box, 'approx'): linear_box_approx,
    ('Linear', Hexatope, 'exact'): linear_hexatope_exact,
    ('Linear', Octatope, 'exact'): linear_octatope_exact,

    ('KANLinear', Star, 'approx'): kan_star_approx,
    ('KANLinear', Zono, 'approx'): kan_zono_approx,
    ('KANLinear', Box, 'approx'): kan_box_approx,

    ('PiecewiseLinearKAN', Star, 'exact'): piecewise_linear_kan_star_exact,
    ('PiecewiseLinearKAN', Star, 'approx'): piecewise_linear_kan_star_approx,
    ('PiecewiseLinearKAN', Zono, 'approx'): piecewise_linear_kan_zono_approx,
    ('PiecewiseLinearKAN', Box, 'approx'): piecewise_linear_kan_box_approx,

    ('ReLU', Star, 'exact'): relu_star_exact,
    ('ReLU', Star, 'approx'): relu_star_approx,
    ('ReLU', ImageStar, 'exact'): relu_star_exact,
    ('ReLU', ImageStar, 'approx'): relu_star_approx,
    ('ReLU', GraphStar, 'exact'): relu_star_exact,
    ('ReLU', GraphStar, 'approx'): relu_star_approx,
    ('ReLU', Zono, 'approx'): relu_zono_approx,
    ('ReLU', ImageZono, 'approx'): relu_zono_approx,
    ('ReLU', Box, 'exact'): relu_box_exact,
    ('ReLU', Hexatope, 'approx'): relu_hexatope_approx,
    ('ReLU', Octatope, 'approx'): relu_octatope_approx,

    ('LeakyReLU', Star, 'exact'): leakyrelu_star_exact,
    ('LeakyReLU', Star, 'approx'): leakyrelu_star_approx,
    ('LeakyReLU', ImageStar, 'exact'): leakyrelu_star_exact,
    ('LeakyReLU', ImageStar, 'approx'): leakyrelu_star_approx,
    ('LeakyReLU', Zono, 'approx'): leakyrelu_zono_approx,
    ('LeakyReLU', ImageZono, 'approx'): leakyrelu_zono_approx,
    ('LeakyReLU', Box, 'exact'): leakyrelu_box_exact,

    ('Sigmoid', Star, 'approx'): sigmoid_star_approx,
    ('Sigmoid', ImageStar, 'approx'): sigmoid_star_approx,
    ('Sigmoid', Zono, 'approx'): sigmoid_zono_approx,
    ('Sigmoid', ImageZono, 'approx'): sigmoid_zono_approx,
    ('Sigmoid', Box, 'exact'): sigmoid_box_exact,

    ('Tanh', Star, 'approx'): tanh_star_approx,
    ('Tanh', ImageStar, 'approx'): tanh_star_approx,
    ('Tanh', Zono, 'approx'): tanh_zono_approx,
    ('Tanh', ImageZono, 'approx'): tanh_zono_approx,
    ('Tanh', Box, 'exact'): tanh_box_exact,
    ('LinearNeuralODE', Star, 'exact'): linear_neural_ode_star_exact,
    ('LinearNeuralODE', Zono, 'exact'): linear_neural_ode_zono_exact,
    ('LinearNeuralODE', Box, 'approx'): linear_neural_ode_box_approx,
    ('NeuralODE', Star, 'approx'): neural_ode_star_approx,
    ('NeuralODE', Zono, 'approx'): neural_ode_zono_approx,
    ('NeuralODE', Box, 'approx'): neural_ode_box_approx,

    ('GELU', Star, 'approx'): gelu_star_approx,
    ('GELU', ImageStar, 'approx'): gelu_star_approx,
    ('GELU', Zono, 'approx'): gelu_zono_approx,
    ('GELU', ImageZono, 'approx'): gelu_zono_approx,
    ('GELU', Box, 'approx'): gelu_box_approx,

    ('SiLU', Star, 'approx'): silu_star_approx,
    ('SiLU', ImageStar, 'approx'): silu_star_approx,
    ('SiLU', Zono, 'approx'): silu_zono_approx,
    ('SiLU', ImageZono, 'approx'): silu_zono_approx,
    ('SiLU', Box, 'approx'): silu_box_approx,

    ('Erf', Star, 'approx'): erf_star_approx,
    ('Erf', ImageStar, 'approx'): erf_star_approx,
    ('Erf', Zono, 'approx'): erf_zono_approx,
    ('Erf', ImageZono, 'approx'): erf_zono_approx,
    ('Erf', Box, 'approx'): erf_box_approx,

    ('Sqrt', Star, 'approx'): sqrt_star_approx,
    ('Sqrt', ImageStar, 'approx'): sqrt_star_approx,
    ('Sqrt', Zono, 'approx'): sqrt_zono_approx,
    ('Sqrt', ImageZono, 'approx'): sqrt_zono_approx,
    ('Sqrt', Box, 'exact'): sqrt_box_exact,

    ('LayerNorm', Star, 'approx'): layer_norm_star_approx,
    ('LayerNorm', ImageStar, 'approx'): layer_norm_star_approx,
    ('LayerNorm', Zono, 'approx'): layer_norm_zono_approx,
    ('LayerNorm', ImageZono, 'approx'): layer_norm_zono_approx,
    ('LayerNorm', Box, 'approx'): layer_norm_box_approx,

    ('RMSNorm', Star, 'approx'): rms_norm_star_approx,
    ('RMSNorm', ImageStar, 'approx'): rms_norm_star_approx,
    ('RMSNorm', Zono, 'approx'): rms_norm_zono_approx,
    ('RMSNorm', ImageZono, 'approx'): rms_norm_zono_approx,
    ('RMSNorm', Box, 'approx'): rms_norm_box_approx,

    ('Reciprocal', Star, 'approx'): reciprocal_star_approx,
    ('Reciprocal', ImageStar, 'approx'): reciprocal_star_approx,
    ('Reciprocal', Zono, 'approx'): reciprocal_zono_approx,
    ('Reciprocal', ImageZono, 'approx'): reciprocal_zono_approx,
    ('Reciprocal', Box, 'exact'): reciprocal_box_exact,

    ('Clip', Star, 'approx'): clip_star_approx,
    ('Clip', ImageStar, 'approx'): clip_star_approx,
    ('Clip', Zono, 'approx'): clip_zono_approx,
    ('Clip', ImageZono, 'approx'): clip_zono_approx,
    ('Clip', Box, 'exact'): clip_box_exact,

    ('Sin', Star, 'approx'): sin_star_approx,
    ('Sin', ImageStar, 'approx'): sin_star_approx,
    ('Sin', Zono, 'approx'): sin_zono_approx,
    ('Sin', ImageZono, 'approx'): sin_zono_approx,
    ('Sin', Box, 'exact'): sin_box_exact,

    ('Cos', Star, 'approx'): cos_star_approx,
    ('Cos', ImageStar, 'approx'): cos_star_approx,
    ('Cos', Zono, 'approx'): cos_zono_approx,
    ('Cos', ImageZono, 'approx'): cos_zono_approx,
    ('Cos', Box, 'exact'): cos_box_exact,

    ('Softmax', Star, 'approx'): softmax_star_approx,
    ('Softmax', Zono, 'approx'): softmax_zono_approx,
    ('Softmax', Box, 'approx'): softmax_box_approx,

    ('Conv2d', ImageStar, 'exact'): conv2d_star_exact,
    ('Conv2d', ImageZono, 'exact'): conv2d_zono_exact,

    ('Conv1d', Star, 'exact'): conv1d_star_exact,
    ('Conv1d', Zono, 'exact'): conv1d_zono_exact,
    ('Conv1d', Box, 'approx'): conv1d_box_approx,

    ('ConvTranspose2d', ImageStar, 'exact'): conv_transpose2d_star_exact,
    ('ConvTranspose2d', ImageZono, 'exact'): conv_transpose2d_zono_exact,

    ('MaxPool2d', ImageStar, 'exact'): maxpool2d_star_exact,
    ('MaxPool2d', ImageStar, 'approx'): maxpool2d_star_approx,
    ('MaxPool2d', ImageZono, 'approx'): maxpool2d_zono_approx,

    ('AvgPool2d', ImageStar, 'exact'): avgpool2d_star_exact,
    ('AvgPool2d', ImageZono, 'exact'): avgpool2d_zono_exact,

    ('GlobalAvgPool', ImageStar, 'exact'): global_avgpool_star_exact,
    ('GlobalAvgPool', ImageZono, 'exact'): global_avgpool_zono_exact,

    ('Flatten', Star, 'exact'): flatten_star_exact,
    ('Flatten', ImageStar, 'exact'): flatten_star_exact,
    ('Flatten', Zono, 'exact'): flatten_zono_exact,
    ('Flatten', ImageZono, 'exact'): flatten_zono_exact,
    ('Flatten', Box, 'exact'): flatten_box_exact,
    ('Flatten', Hexatope, 'exact'): flatten_hexatope_exact,
    ('Flatten', Octatope, 'exact'): flatten_octatope_exact,

    ('BatchNorm', Star, 'exact'): batchnorm_star_exact,
    ('BatchNorm', ImageStar, 'exact'): batchnorm_star_exact,
    ('BatchNorm', Zono, 'exact'): batchnorm_zono_exact,
    ('BatchNorm', ImageZono, 'exact'): batchnorm_zono_exact,
    ('BatchNorm', Box, 'exact'): batchnorm_box_exact,
    ('BatchNorm', Hexatope, 'exact'): batchnorm_hexatope_exact,
    ('BatchNorm', Octatope, 'exact'): batchnorm_octatope_exact,

    ('Pad', ImageStar, 'exact'): pad_star_exact,
    ('Pad', ImageZono, 'exact'): pad_zono_exact,

    ('ReduceSum', Star, 'exact'): reduce_sum_star_exact,
    ('ReduceSum', ImageStar, 'exact'): reduce_sum_star_exact,
    ('ReduceSum', Zono, 'exact'): reduce_sum_zono_exact,
    ('ReduceSum', ImageZono, 'exact'): reduce_sum_zono_exact,
    ('ReduceSum', Box, 'exact'): reduce_sum_box_exact,

    ('ReduceMean', Star, 'exact'): reduce_mean_star_exact,
    ('ReduceMean', ImageStar, 'exact'): reduce_mean_star_exact,
    ('ReduceMean', Zono, 'exact'): reduce_mean_zono_exact,
    ('ReduceMean', ImageZono, 'exact'): reduce_mean_zono_exact,
    ('ReduceMean', Box, 'exact'): reduce_mean_box_exact,

    ('ReduceMax', Star, 'exact'): reduce_max_star_exact,
    ('ReduceMax', ImageStar, 'exact'): reduce_max_star_exact,
    ('ReduceMax', Zono, 'exact'): reduce_max_zono_exact,
    ('ReduceMax', ImageZono, 'exact'): reduce_max_zono_exact,
    ('ReduceMax', Box, 'exact'): reduce_max_box_exact,

    ('ReduceMin', Star, 'exact'): reduce_min_star_exact,
    ('ReduceMin', ImageStar, 'exact'): reduce_min_star_exact,
    ('ReduceMin', Zono, 'exact'): reduce_min_zono_exact,
    ('ReduceMin', ImageZono, 'exact'): reduce_min_zono_exact,
    ('ReduceMin', Box, 'exact'): reduce_min_box_exact,

    ('ReduceProd', Star, 'exact'): reduce_prod_star_exact,
    ('ReduceProd', ImageStar, 'exact'): reduce_prod_star_exact,
    ('ReduceProd', Zono, 'exact'): reduce_prod_zono_exact,
    ('ReduceProd', ImageZono, 'exact'): reduce_prod_zono_exact,
    ('ReduceProd', Box, 'exact'): reduce_prod_box_exact,

    ('ReduceLogSumExp', Star, 'exact'): reduce_log_sum_exp_star_exact,
    ('ReduceLogSumExp', ImageStar, 'exact'): reduce_log_sum_exp_star_exact,
    ('ReduceLogSumExp', Zono, 'exact'): reduce_log_sum_exp_zono_exact,
    ('ReduceLogSumExp', ImageZono, 'exact'): reduce_log_sum_exp_zono_exact,
    ('ReduceLogSumExp', Box, 'exact'): reduce_log_sum_exp_box_exact,

    ('Upsample', ImageStar, 'exact'): upsample_star_exact,
    ('Upsample', ImageZono, 'exact'): upsample_zono_exact,

    ('Neg', Star, 'exact'): neg_star_exact,
    ('Neg', ImageStar, 'exact'): neg_star_exact,
    ('Neg', Zono, 'exact'): neg_zono_exact,
    ('Neg', ImageZono, 'exact'): neg_zono_exact,
    ('Neg', Box, 'exact'): neg_box_exact,
    ('Neg', Hexatope, 'exact'): neg_hexatope_exact,
    ('Neg', Octatope, 'exact'): neg_octatope_exact,

    ('Round', Star, 'approx'): round_star_approx,
    ('Round', ImageStar, 'approx'): round_star_approx,
    ('Round', Zono, 'approx'): round_zono_approx,
    ('Round', ImageZono, 'approx'): round_zono_approx,
    ('Round', Box, 'approx'): round_box_approx,

    ('Floor', Star, 'approx'): floor_star_approx,
    ('Floor', ImageStar, 'approx'): floor_star_approx,
    ('Floor', Zono, 'approx'): floor_zono_approx,
    ('Floor', ImageZono, 'approx'): floor_zono_approx,
    ('Floor', Box, 'approx'): floor_box_approx,

    ('Ceil', Star, 'approx'): ceil_star_approx,
    ('Ceil', ImageStar, 'approx'): ceil_star_approx,
    ('Ceil', Zono, 'approx'): ceil_zono_approx,
    ('Ceil', ImageZono, 'approx'): ceil_zono_approx,
    ('Ceil', Box, 'approx'): ceil_box_approx,

    ('Cast', Star, 'exact'): cast_star_exact,
    ('Cast', ImageStar, 'exact'): cast_star_exact,
    ('Cast', Zono, 'exact'): cast_zono_exact,
    ('Cast', ImageZono, 'exact'): cast_zono_exact,
    ('Cast', Box, 'exact'): cast_box_exact,
    ('Cast', Hexatope, 'exact'): cast_hexatope_exact,
    ('Cast', Octatope, 'exact'): cast_octatope_exact,

    ('Transpose', Star, 'exact'): transpose_star_exact,
    ('Transpose', ImageStar, 'exact'): transpose_star_exact,
    ('Transpose', Zono, 'exact'): transpose_zono_exact,
    ('Transpose', ImageZono, 'exact'): transpose_zono_exact,
    ('Transpose', Box, 'exact'): transpose_box_exact,

    ('Sign', Star, 'exact'): sign_star_exact,
    ('Sign', Star, 'approx'): sign_star_approx,
    ('Sign', ImageStar, 'exact'): sign_star_exact,
    ('Sign', ImageStar, 'approx'): sign_star_approx,
    ('Sign', Zono, 'approx'): sign_zono_approx,
    ('Sign', ImageZono, 'approx'): sign_zono_approx,
    ('Sign', Box, 'approx'): sign_box_approx,

    ('Squeeze', Star, 'exact'): squeeze_star_exact,
    ('Squeeze', Zono, 'exact'): squeeze_zono_exact,
    ('Squeeze', Box, 'exact'): squeeze_box_exact,
    ('Squeeze', Hexatope, 'exact'): squeeze_hexatope_exact,
    ('Squeeze', Octatope, 'exact'): squeeze_octatope_exact,

    ('Unsqueeze', Star, 'exact'): unsqueeze_star_exact,
    ('Unsqueeze', Zono, 'exact'): unsqueeze_zono_exact,
    ('Unsqueeze', Box, 'exact'): unsqueeze_box_exact,
    ('Unsqueeze', Hexatope, 'exact'): unsqueeze_hexatope_exact,
    ('Unsqueeze', Octatope, 'exact'): unsqueeze_octatope_exact,

    ('Identity', Star, 'exact'): identity_star_exact,
    ('Identity', ImageStar, 'exact'): identity_star_exact,
    ('Identity', Zono, 'exact'): identity_zono_exact,
    ('Identity', ImageZono, 'exact'): identity_zono_exact,
    ('Identity', Box, 'exact'): identity_box_exact,
    ('Identity', Hexatope, 'exact'): identity_hexatope_exact,
    ('Identity', Octatope, 'exact'): identity_octatope_exact,

    ('Dropout', Star, 'exact'): dropout_star_exact,
    ('Dropout', ImageStar, 'exact'): dropout_star_exact,
    ('Dropout', Zono, 'exact'): dropout_zono_exact,
    ('Dropout', ImageZono, 'exact'): dropout_zono_exact,
    ('Dropout', Box, 'exact'): dropout_box_exact,
    ('Dropout', Hexatope, 'exact'): dropout_hexatope_exact,
    ('Dropout', Octatope, 'exact'): dropout_octatope_exact,

    ('Reshape', Star, 'exact'): reshape_star_exact,
    ('Reshape', ImageStar, 'exact'): reshape_star_exact,
    ('Reshape', Zono, 'exact'): reshape_zono_exact,
    ('Reshape', ImageZono, 'exact'): reshape_zono_exact,
    ('Reshape', Box, 'exact'): reshape_box_exact,
    ('Reshape', Hexatope, 'exact'): reshape_hexatope_exact,
    ('Reshape', Octatope, 'exact'): reshape_octatope_exact,

    ('Slice', Star, 'exact'): slice_star_exact,
    ('Slice', ImageStar, 'exact'): slice_star_exact,
    ('Slice', Zono, 'exact'): slice_zono_exact,
    ('Slice', ImageZono, 'exact'): slice_zono_exact,
    ('Slice', Box, 'exact'): slice_box_exact,

    ('Gather', Star, 'exact'): gather_star_exact,
    ('Gather', ImageStar, 'exact'): gather_star_exact,
    ('Gather', Zono, 'exact'): gather_zono_exact,
    ('Gather', ImageZono, 'exact'): gather_zono_exact,
    ('Gather', Box, 'exact'): gather_box_exact,

    ('Split', Star, 'exact'): split_star_exact,
    ('Split', ImageStar, 'exact'): split_star_exact,
    ('Split', Zono, 'exact'): split_zono_exact,
    ('Split', ImageZono, 'exact'): split_zono_exact,
    ('Split', Box, 'exact'): split_box_exact,

    ('Concat', Star, 'exact'): concat_star_exact,
    ('Concat', Star, 'approx'): concat_star_approx,
    ('Concat', ImageStar, 'exact'): concat_star_exact,
    ('Concat', ImageStar, 'approx'): concat_star_approx,
    ('Concat', Zono, 'approx'): concat_zono_approx,
    ('Concat', ImageZono, 'approx'): concat_zono_approx,
    ('Concat', Box, 'approx'): concat_box_approx,

    ('Add', Star, 'exact'): add_star_exact,
    ('Add', Star, 'approx'): add_star_approx,
    ('Add', ImageStar, 'exact'): add_star_exact,
    ('Add', ImageStar, 'approx'): add_star_approx,
    ('Add', Zono, 'exact'): add_zono_exact,
    ('Add', Zono, 'approx'): add_zono_approx,
    ('Add', ImageZono, 'exact'): add_zono_exact,
    ('Add', ImageZono, 'approx'): add_zono_approx,
    ('Add', Box, 'exact'): add_box_exact,
    ('Add', Box, 'approx'): add_box_approx,
    ('Add', Hexatope, 'exact'): add_hexatope_exact,
    ('Add', Octatope, 'exact'): add_octatope_exact,

    ('Sub', Star, 'exact'): sub_star_exact,
    ('Sub', Star, 'approx'): sub_star_approx,
    ('Sub', ImageStar, 'exact'): sub_star_exact,
    ('Sub', ImageStar, 'approx'): sub_star_approx,
    ('Sub', Zono, 'exact'): sub_zono_exact,
    ('Sub', Zono, 'approx'): sub_zono_approx,
    ('Sub', ImageZono, 'exact'): sub_zono_exact,
    ('Sub', ImageZono, 'approx'): sub_zono_approx,
    ('Sub', Box, 'exact'): sub_box_exact,
    ('Sub', Box, 'approx'): sub_box_approx,
    ('Sub', Hexatope, 'exact'): sub_hexatope_exact,
    ('Sub', Octatope, 'exact'): sub_octatope_exact,

    ('Mul', Star, 'exact'): mul_star_exact,
    ('Mul', Star, 'approx'): mul_star_approx,
    ('Mul', ImageStar, 'exact'): mul_star_exact,
    ('Mul', ImageStar, 'approx'): mul_star_approx,
    ('Mul', Zono, 'exact'): mul_zono_exact,
    ('Mul', Zono, 'approx'): mul_zono_approx,
    ('Mul', ImageZono, 'exact'): mul_zono_exact,
    ('Mul', ImageZono, 'approx'): mul_zono_approx,
    ('Mul', Box, 'exact'): mul_box_exact,
    ('Mul', Box, 'approx'): mul_box_approx,

    ('Div', Star, 'exact'): div_star_exact,
    ('Div', Star, 'approx'): div_star_approx,
    ('Div', ImageStar, 'exact'): div_star_exact,
    ('Div', ImageStar, 'approx'): div_star_approx,
    ('Div', Zono, 'exact'): div_zono_exact,
    ('Div', Zono, 'approx'): div_zono_approx,
    ('Div', ImageZono, 'exact'): div_zono_exact,
    ('Div', ImageZono, 'approx'): div_zono_approx,
    ('Div', Box, 'exact'): div_box_exact,
    ('Div', Box, 'approx'): div_box_approx,

    ('MatMul', Star, 'exact'): matmul_star_exact,
    ('MatMul', Star, 'approx'): matmul_star_approx,
    ('MatMul', Zono, 'exact'): matmul_zono_exact,
    ('MatMul', Zono, 'approx'): matmul_zono_approx,
    ('MatMul', Box, 'approx'): matmul_box_approx,
    ('MatMul', Hexatope, 'exact'): matmul_hexatope_exact,
    ('MatMul', Octatope, 'exact'): matmul_octatope_exact,

    ('Pow', Star, 'exact'): pow_star_exact,
    ('Pow', Star, 'approx'): pow_star_approx,
    ('Pow', ImageStar, 'exact'): pow_star_exact,
    ('Pow', ImageStar, 'approx'): pow_star_approx,
    ('Pow', Zono, 'exact'): pow_zono_exact,
    ('Pow', Zono, 'approx'): pow_zono_approx,
    ('Pow', ImageZono, 'exact'): pow_zono_exact,
    ('Pow', ImageZono, 'approx'): pow_zono_approx,
    ('Pow', Box, 'exact'): pow_box_exact,

    ('Compare', Star, 'approx'): compare_star_approx,
    ('Compare', Zono, 'approx'): compare_zono_approx,
    ('Compare', Box, 'approx'): compare_box_approx,

    ('Where', Star, 'approx'): where_star_approx,
    ('Where', Zono, 'approx'): where_zono_approx,
    ('Where', Box, 'approx'): where_box_approx,

    ('GCNConv', GraphStar, 'exact'): gcn_star_exact,
    ('SAGEConv', GraphStar, 'exact'): sage_star_exact,
    ('GINEConv', GraphStar, 'approx'): gine_star_approx,
    ('GlobalAddPool', GraphStar, 'exact'): global_add_pool_star_exact,
    ('GlobalMeanPool', GraphStar, 'exact'): global_mean_pool_star_exact,

    ('Linear', ImplicitStar, 'exact'): linear_implicit_exact,
    ('MatMul', ImplicitStar, 'approx'): matmul_implicit_approx,
    ('Softmax', ImplicitStar, 'approx'): softmax_implicit_approx,
    ('ReLU', ImplicitStar, 'approx'): relu_implicit_approx,
    ('Neg', ImplicitStar, 'exact'): neg_implicit_exact,
    ('ReduceSum', ImplicitStar, 'exact'): reduce_sum_implicit_exact,
    ('ReduceMean', ImplicitStar, 'exact'): reduce_mean_implicit_exact,
    ('Conv2d', ImplicitStar, 'exact'): conv2d_implicit_exact,
    ('Conv1d', ImplicitStar, 'exact'): conv1d_implicit_exact,
    ('ConvTranspose2d', ImplicitStar, 'exact'): conv_transpose2d_implicit_exact,
    ('MaxPool2d', ImplicitStar, 'approx'): maxpool2d_implicit_approx,
    ('AvgPool2d', ImplicitStar, 'exact'): avgpool2d_implicit_exact,
    ('GlobalAvgPool', ImplicitStar, 'exact'): global_avgpool_implicit_exact,
    ('BatchNorm', ImplicitStar, 'exact'): batchnorm_implicit_exact,
    ('Pad', ImplicitStar, 'exact'): pad_implicit_exact,
    ('Upsample', ImplicitStar, 'exact'): upsample_implicit_exact,
}

# These rules of a Star select, scale and add entries or call the functions of
# _band.py, which take an ImplicitStar as well (n2v.reachability.layers._implicit).
_SHARED_WITH_IMPLICIT_STAR = (
    'Sigmoid', 'Tanh', 'GELU', 'SiLU', 'Erf', 'Clip', 'LayerNorm', 'RMSNorm',
    'Flatten', 'Reshape', 'Transpose', 'Squeeze', 'Unsqueeze', 'Slice', 'Gather', 'Split', 'Concat',
    'Identity', 'Cast', 'Dropout', 'Add', 'Sub', 'Mul', 'Div',
)
RULES.update({(_word, ImplicitStar, 'approx' if (_word, Star, 'approx') in RULES else 'exact'):
              RULES[(_word, Star, 'approx' if (_word, Star, 'approx') in RULES else 'exact')]
              for _word in _SHARED_WITH_IMPLICIT_STAR})


class SupportedCell(NamedTuple):
    """One cell of the support table: a layer word on a set class, with the
    methods that have a rule of their own there."""
    layer: str
    set_class: type
    methods: Tuple[str, ...]


def support_table() -> Tuple[SupportedCell, ...]:
    """Every cell that has a rule, in the order of the table.

    A cell is a layer word and a set class. Its methods are those with a rule
    of their own: exact, approx, or both. A cell with one method answers a
    request for the other method with that one rule. A layer word and a set
    class that form no cell here are refused by reach_layer.
    """
    methods: Dict[Tuple[str, type], Tuple[str, ...]] = {}
    for word, set_class, method in RULES:
        methods[(word, set_class)] = methods.get((word, set_class), ()) + (method,)
    return tuple(SupportedCell(word, set_class, tuple(sorted(found, reverse=True)))
                 for (word, set_class), found in methods.items())
