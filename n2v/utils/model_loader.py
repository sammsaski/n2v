"""
Model loading utilities for PyTorch and ONNX models.
"""

import inspect
import itertools
import math
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Union

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnx import helper, numpy_helper, shape_inference, version_converter
from onnx2torch import convert

from n2v.errors import ModelError, UnsupportedError
from n2v.utils.erf_gelu import fuse_erf_gelu
from n2v.utils.onnx_resize import COORDINATE_RULES, NEAREST_RULES, is_block_copy
from n2v.utils.rms_norm import fuse_rms_norm
from n2v.utils.silu import fuse_silu

# Registers QuantizeLinear/DequantizeLinear converters with onnx2torch (it
# ships none), letting QDQ-quantized models convert. Import for side effect.
from n2v.utils import onnx_modules  # noqa: F401
from n2v.utils import quant_converters  # noqa: F401
from n2v.utils.onnx_rewrites import spell_out
from n2v.utils.onnx_tensors import join_tensors

# Opset to upgrade old models to when onnx2torch lacks a converter for
# their version (onnx2torch's converters target modern opsets, ~9-17).
_ONNX2TORCH_TARGET_OPSET = 13

# Shape-computation ops the set-based reach cannot propagate; folded away
# by onnx-simplifier under a fixed input shape when present.
_SHAPE_SUBGRAPH_OPS = {"Shape", "ConstantOfShape"}
# The largest relative difference from onnxruntime that load_onnx takes as
# the rounding of two float32 runs of one function (check_onnxruntime).
_ONNXRUNTIME_TOLERANCE = 1e-4

# Operations whose result depends on the lengths of the input's axes.
_SHAPE_READING_OPS = {"Shape", "Size"}

# onnx2torch errors the opset-upgrade shim knows how to recover from:
# a missing per-opset converter, or a node-name collision left behind by
# onnx.version_converter (both fixed by upgrade + constant-fold + retry).
_UPGRADEABLE_CONVERSION_ERRORS = (
    "Converter is not implemented",        # NotImplementedError: old opset
    "Got unexpected input value type",     # RuntimeError: ValueType.UNKNOWN
)


def _is_upgradeable_conversion_error(exc) -> bool:
    """True if an onnx2torch conversion failure is one the opset-upgrade
    shim should attempt to recover from (vs. an unrelated error to re-raise)."""
    return any(m in str(exc) for m in _UPGRADEABLE_CONVERSION_ERRORS)


def _domains(onnx_model) -> set:
    """The operator sets that the nodes of the graph are from."""
    return {node.domain or 'ai.onnx' for node in onnx_model.graph.node}


def _simplify(onnx_model):
    """Constant-fold/simplify via onnx-simplifier with the batch axis of
    the first input fixed to 1. Returns the original model unchanged on any
    failure of the simplifier, and where the result uses an operator set that
    the model does not.

    Raises:
        UnsupportedError: The model reads the shape of its input and an
            axis other than the batch axis is symbolic: a fold would fix
            the length of that axis.
    """
    inp = onnx_model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    reads_shape = {n.op_type for n in onnx_model.graph.node} & _SHAPE_READING_OPS
    if reads_shape and any(d.dim_value <= 0 for d in list(dims)[1:]):
        raise UnsupportedError(
            f"the model computes with the shape of its input ({sorted(reads_shape)}) and input "
            f"{inp.name!r} has a symbolic axis other than the batch axis; fix that axis in "
            f"the file")
    import onnxsim  # here, because it takes long to load and few models need it
    # onnx-simplifier 0.9 merges the nodes of an attention block into one node
    # of another operator set (com.microsoft Attention), which has no converter
    # here. Older versions neither do this nor know the argument.
    fusion = 'attention_fusion_backend'
    options = {fusion: 'none'} if fusion in inspect.signature(onnxsim.simplify).parameters else {}
    try:
        shape = [d.dim_value if d.dim_value > 0 else 1 for d in dims]
        simplified, ok = onnxsim.simplify(
            onnx_model, overwrite_input_shapes={inp.name: shape}, **options)
        if ok and _domains(simplified) <= _domains(onnx_model):
            return simplified
    except Exception:  # noqa: BLE001 — fall back to the original model
        pass
    return onnx_model


def _fold_shape_subgraph(onnx_model):
    """If the model computes shapes with Shape/ConstantOfShape, fix the
    input shape (dynamic dims -> 1) and constant-fold via onnx-simplifier
    so the reach never sees those ops. Returns the original model
    unchanged on any failure or when those ops are absent."""
    ops = {n.op_type for n in onnx_model.graph.node}
    if not (ops & _SHAPE_SUBGRAPH_OPS):
        return onnx_model
    simplified = _simplify(onnx_model)
    if not ({n.op_type for n in simplified.graph.node} & _SHAPE_SUBGRAPH_OPS):
        return simplified
    return onnx_model


def _fold_constant_identities(onnx_model) -> None:
    """Replace every Identity of an initializer by an initializer of its own.

    torch writes two equal tensors of a network once and gives the second
    layer the first tensor through an Identity node. The converter takes that
    for a computed value, not for the weight of the layer. The model is
    changed in place. An Identity that gives a graph output stays.
    """
    graph = onnx_model.graph
    constants = {i.name: i for i in graph.initializer}
    outputs = {value.name for value in graph.output}
    kept = []
    for node in graph.node:
        identity = node.op_type == 'Identity' and node.domain in ('', 'ai.onnx')
        source = constants.get(node.input[0]) if identity else None
        if source is None or node.output[0] in outputs:
            kept.append(node)
            continue
        copy = graph.initializer.add()
        copy.CopyFrom(source)
        copy.name = node.output[0]
        constants[copy.name] = copy
    if len(kept) < len(graph.node):
        nodes = [onnx.NodeProto.FromString(node.SerializeToString()) for node in kept]
        del graph.node[:]
        graph.node.extend(nodes)


def _zeros_like_input(model: nn.Module, input_shape: tuple) -> torch.Tensor:
    """One input of zeros with a batch axis, in the floating type and on the
    device of the model's first floating parameter or buffer (float32 on the
    CPU for a model without one)."""
    first = next((t for t in itertools.chain(model.parameters(), model.buffers())
                  if t.is_floating_point()), None)
    if first is None:
        return torch.zeros(1, *input_shape)
    return torch.zeros(1, *input_shape, dtype=first.dtype, device=first.device)


def _load_torchscript(path: Path) -> Optional[nn.Module]:
    """The module of a file written by torch.jit.save, or None for any
    other file."""
    try:
        with warnings.catch_warnings():
            # Newer versions of torch call TorchScript deprecated. As an error, the notice would make this archive
            # look like another file.
            warnings.filterwarnings('ignore', message='.*torch.jit.*deprecated')
            return torch.jit.load(str(path), map_location='cpu')
    except Exception:  # noqa: BLE001 - any other file
        return None


def load_pytorch(
    model_path: Optional[Union[str, Path]] = None,
    model: Optional[nn.Module] = None,
    input_shape: Optional[tuple] = None,
    weights_only: bool = True,
) -> nn.Module:
    """
    Load a PyTorch model and return it in eval mode.

    Three sources are read:

    - `model` alone: the given module.
    - `model` and `model_path`: the file holds a state dict, or a checkpoint
      dict with the key 'state_dict', which is loaded into `model`.
    - `model_path` alone: a TorchScript archive (torch.jit.save), or a
      pickled module. Unpickling a module runs code from the file, so it
      needs `weights_only=False`.

    Args:
        model_path: Path to the saved file (.pt or .pth).
        model: The module, or the architecture a state dict is loaded into.
        input_shape: Shape of one input without the batch axis. When given,
            the model is run once on zeros of that shape, in the model's own
            floating type.
        weights_only: Passed to torch.load. Set it to False only for a file
            from a source you trust.

    Returns:
        The model in eval mode. A given `model` is returned itself.

    Raises:
        ValueError: Neither `model_path` nor `model` is given; the file
            holds a state dict and no `model` is given; the file holds a
            pickled module and `weights_only` is True; the model does not
            take `input_shape`.
        TypeError: `model`, or the object in the file, is not a module.
        FileNotFoundError: `model_path` does not exist.
    """
    if model is None and model_path is None:
        raise ValueError("Either model_path or model must be provided")
    if model is not None and not isinstance(model, nn.Module):
        raise TypeError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    loaded_model = model
    if model_path is not None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        loaded_model = _load_torchscript(model_path) if model is None else model
        if model is not None or loaded_model is None:
            try:
                content = torch.load(model_path, map_location='cpu', weights_only=weights_only)
            except Exception as e:
                if weights_only:
                    raise ValueError(
                        f"{model_path} does not load with weights_only=True ({e}). A pickled "
                        f"module needs weights_only=False, which runs code from the file: use "
                        f"it only for a file from a source you trust") from e
                raise
            if model is not None:
                if isinstance(content, dict) and isinstance(content.get('state_dict'), dict):
                    content = content['state_dict']
                if not isinstance(content, dict):
                    raise TypeError(
                        f"{model_path} holds a {type(content).__name__}, not a state dict to "
                        f"load into the given model")
                model.load_state_dict(content)
            elif isinstance(content, dict):
                raise ValueError(
                    f"{model_path} holds a state dict; give the architecture as model= to "
                    f"load it into")
            elif not isinstance(content, nn.Module):
                raise TypeError(f"{model_path} holds a {type(content).__name__}, not a module")
            else:
                loaded_model = content

    loaded_model.eval()

    if input_shape is not None:
        try:
            with torch.no_grad():
                loaded_model(_zeros_like_input(loaded_model, tuple(input_shape)))
        except Exception as e:
            raise ValueError(f"Model failed with provided input_shape {input_shape}: {e}")

    return loaded_model


def _attributes(node) -> dict:
    """The attributes of an ONNX node by name."""
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _resize_misread(node, attrs: dict, shape, constants: dict):
    """
    Why the converter loads an opset 11 or later Resize node as another map
    than the file states, as a text; None when it loads the node's own map.

    The converter keeps the interpolation mode and drops the two attributes
    that say which input entry an output entry reads. Its nearest mode reads
    entry x // factor, the rule 'asymmetric' with 'floor'. Another pair of
    rules is the same map only where its index map is that block copy on
    every resized axis, which needs the input shape and constant scales or
    sizes to check. 'tf_crop_and_resize' reads a region of interest, which
    the converter does not build.

    Args:
        node: The Resize node.
        attrs: Its attributes by name.
        shape: The inferred shape of its input, 0 for an open axis, or None.
        constants: The initializers of the graph by name.
    """
    def text(name, default):
        value = attrs.get(name, default)
        return value.decode() if isinstance(value, bytes) else value

    def constant(position):
        name = node.input[position] if len(node.input) > position else ''
        value = constants.get(name)
        return None if value is None or value.size == 0 else value

    ctm = text('coordinate_transformation_mode', 'half_pixel')
    nearest = text('nearest_mode', 'round_prefer_floor')
    # Options of opsets 18 and 19.
    if attrs.get('antialias', 0) or 'axes' in attrs or text('keep_aspect_ratio_policy', 'stretch') != 'stretch':
        return "the converter does not read antialias, axes and keep_aspect_ratio_policy"
    if ctm == 'half_pixel_symmetric' and text('mode', 'nearest') != 'nearest':
        return "the converter does not read coordinate_transformation_mode 'half_pixel_symmetric'"
    if ctm == 'tf_crop_and_resize':
        return ("coordinate_transformation_mode 'tf_crop_and_resize' reads a region of "
                "interest, which the converter does not build")
    if text('mode', 'nearest') != 'nearest' or (ctm, nearest) == ('asymmetric', 'floor'):
        return None
    rules = f"coordinate_transformation_mode '{ctm}' with nearest_mode '{nearest}'"
    if ctm not in COORDINATE_RULES or nearest not in NEAREST_RULES:
        return f"{rules} cannot be compared with the converter's nearest rule"
    scales, sizes = constant(2), constant(3)
    if shape is None or (scales is None and sizes is None):
        return (f"{rules}: without the input shape and constant scales or sizes the index "
                f"map cannot be compared with the converter's nearest rule")
    for axis, n_in in enumerate(shape):
        if axis < 2:
            continue                     # the converter resizes no batch or channel axis
        if sizes is None and float(scales[axis]) == 1.0:
            continue
        if n_in <= 0:
            return f"{rules}: axis {axis} of the input has no known length"
        n_out = int(sizes[axis]) if sizes is not None else math.floor(n_in * float(scales[axis]))
        if n_out == n_in:
            continue
        if n_out % n_in or not is_block_copy(ctm, nearest, n_out // n_in, n_in):
            return (f"{rules} from {n_in} to {n_out} entries along axis {axis} reads other "
                    f"input entries than the converter's nearest rule")
    return None


def _is_exact_float32_product(factor: float, values: np.ndarray) -> bool:
    """True when factor times every value is a float32 number, so that the
    product formed in float32 is the product in real arithmetic."""
    exact = np.float64(np.float32(factor)) * values.astype(np.float64)
    with np.errstate(over='ignore'):
        return bool(np.array_equal(exact.astype(np.float32).astype(np.float64), exact))


def _output_shape_is_the_pads(node, attrs: dict, shape, constants: dict) -> bool:
    """True when the output_shape of a ConvTranspose asks for the size that
    the node's pads give, so that a module built from the pads alone is the
    node. ONNX derives the pads from output_shape and ignores the attribute
    pads; the converter does the opposite."""
    weight = constants.get(node.input[1]) if len(node.input) > 1 else None
    kernel = list(attrs.get('kernel_shape', [] if weight is None else weight.shape[2:]))
    n = len(kernel)
    if not shape or n == 0 or len(shape) != n + 2 or min(shape[2:]) <= 0:
        return False
    strides = attrs.get('strides', [1] * n)
    dilations = attrs.get('dilations', [1] * n)
    output_padding = attrs.get('output_padding', [0] * n)
    pads = attrs.get('pads', [0] * (2 * n))
    wanted = list(attrs['output_shape'])[-n:]
    for i in range(n):
        total = (strides[i] * (shape[2 + i] - 1) + output_padding[i]
                 + (kernel[i] - 1) * dilations[i] + 1 - wanted[i])
        begin = total // 2 if attrs.get('auto_pad') == b'SAME_UPPER' else total - total // 2
        if total < 0 or (begin, total - begin) != (pads[i], pads[n + i]):
            return False
    return True


def _refuse_misread_nodes(onnx_model) -> None:
    """Refuse a file with a node that the converter reads as another
    operation than the file states, or builds into a module that cannot run.

    The converter does not read some attributes and misreads a few legal
    forms. A file that holds one would be verified as another network, so it
    is refused here with the node named.

    Raises:
        UnsupportedError: The first such node.
    """
    graph = onnx_model.graph
    opset = next((o.version for o in onnx_model.opset_import if o.domain in ('', 'ai.onnx')), 0)
    constants = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == 'Constant':
            constants.update((node.output[0], numpy_helper.to_array(a.t))
                             for a in node.attribute if a.name == 'value')

    inferred = {}

    def refuse(node, why):
        raise UnsupportedError(
            f"ONNX node {node.name or node.output[0]!r} ({node.op_type}, opset {opset}): {why}")

    def shape_of(name):
        """The inferred shape of a value, 0 for an axis left open; None
        where shape inference gives no shape."""
        if not inferred:
            inferred[''] = None
            try:
                model = shape_inference.infer_shapes(onnx_model)
            except Exception:  # noqa: BLE001 - no shapes; the checks that need one say so
                return None
            for value in itertools.chain(model.graph.input, model.graph.value_info,
                                         model.graph.output):
                if value.type.tensor_type.HasField('shape'):
                    inferred[value.name] = [d.dim_value for d in value.type.tensor_type.shape.dim]
        return inferred.get(name)

    for node in graph.node:
        op, attrs = node.op_type, _attributes(node)
        second = node.input[1] if len(node.input) > 1 else ''
        reduced = list(attrs.get('axes', []))
        if op.startswith('Reduce') and op != 'ReduceSum' and opset >= 18 and second:
            if second not in constants:
                refuse(node, "the axes are computed by the graph; only constant axes are read")
            reduced = constants[second].reshape(-1).tolist()
        if op == 'ReduceSum' and opset >= 13 and not attrs.get('keepdims', 1) \
                and not attrs.get('noop_with_empty_axes', 0) \
                and (not second or (second in constants and constants[second].size == 0)):
            refuse(node, "a reduction over every axis with keepdims=0 has no converter")
        if op in ('ReduceMax', 'ReduceMin', 'ReduceProd') and not attrs.get('keepdims', 1):
            if len(reduced) > 1 and (min(reduced) < 0 or reduced != sorted(set(reduced))):
                refuse(node, f"axes {reduced} with keepdims=0 are reduced in the wrong order "
                             f"by the converter; list them non-negative and ascending")
        if op == 'AveragePool' and any(d != 1 for d in attrs.get('dilations', [])):
            refuse(node, "the converter does not read dilations")
        if op == 'Dropout' and len(node.input) > 2 and node.input[2] \
                and not (node.input[2] in constants and not constants[node.input[2]].any()):
            refuse(node, "training_mode is not the constant false: the node drops entries "
                         "at random, and the converter loads it as the identity")
        if op == 'Resize' and opset >= 11:
            why = _resize_misread(node, attrs, shape_of(node.input[0]), constants)
            if why:
                refuse(node, why)
        if op == 'BatchNormalization' and attrs.get('training_mode', 0):
            refuse(node, "training_mode=1 normalizes by the statistics of the batch, "
                         "which is not a function of one input")
        if op == 'ConvTranspose' and 'output_shape' in attrs \
                and not _output_shape_is_the_pads(node, attrs, shape_of(node.input[0]), constants):
            refuse(node, "the converter does not read output_shape, and the size it asks "
                         "for is not the size the pads give; state the size by pads and "
                         "output_padding")
        if op == 'Split' and opset < 18 and 'split' not in attrs and not second:
            shape, axis = shape_of(node.input[0]), attrs.get('axis', 0)
            if shape and -len(shape) <= axis < len(shape) and shape[axis] % len(node.output):
                refuse(node, f"an axis of length {shape[axis]} cannot be split into "
                             f"{len(node.output)} equal outputs")
        if op == 'Pad' and opset < 11 and attrs.get('value', 0.0) != 0.0:
            refuse(node, "the converter does not read the constant 'value' of this opset")
        if op == 'Pad' and len(node.input) > 3 and node.input[3]:
            refuse(node, "the converter does not read the axes of a Pad; give pads for every axis")
        if op == 'Gemm':
            for name, position in (('alpha', 1), ('beta', 2)):
                factor = attrs.get(name, 1.0)
                operand = node.input[position] if len(node.input) > position else ''
                if factor == 1.0 or not operand:
                    continue
                values = constants.get(operand)
                if values is None or values.dtype != np.float32 \
                        or not _is_exact_float32_product(factor, values):
                    refuse(node, f"{name}={factor} times the stored "
                                 f"{'weight' if position == 1 else 'bias'} is not a float32 "
                                 f"number, and the converter rounds the product")

    produced = {name: node for node in graph.node for name in node.output}
    outputs = [o.name for o in graph.output]
    for name in outputs:
        node = produced.get(name)
        if node is None:
            raise UnsupportedError(
                f"ONNX graph output {name!r} is a graph input or an initializer, which the "
                f"converter cannot return")


# The floating input types an ONNX model can declare, as numpy types.
_ORT_INPUT_TYPES = {'tensor(float)': np.float32, 'tensor(double)': np.float64,
                    'tensor(float16)': np.float16}


def compare_with_onnxruntime(onnx_path: Union[str, Path, bytes], model: nn.Module,
                             n_points: int = 4, seed: int = 0) -> float:
    """
    The largest difference between a loaded module and onnxruntime on
    random inputs of the file.

    Each input is drawn uniformly from [-1, 1) in the shape and the type
    the file declares, a symbolic axis taken as 1. The module and
    onnxruntime (CPU, one thread) run on the same inputs.

    Args:
        onnx_path: The ONNX file the module was loaded from, or its content.
        model: The module load_onnx returned for it.
        n_points: Number of random inputs.
        seed: Seed of the random inputs.

    Returns:
        The largest absolute difference of an output entry, divided by the
        largest absolute onnxruntime output of that input or by 1 when that
        is smaller. Infinity when the two return outputs of different
        sizes or one returns a value that is not finite where the other
        does not.

    Raises:
        UnsupportedError: An input of the file is not a floating tensor, or
            onnxruntime cannot run the file.
        ModelError: The module raises on an input that onnxruntime answers.
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    source = onnx_path if isinstance(onnx_path, bytes) else str(onnx_path)
    if isinstance(onnx_path, bytes):
        onnx_path = "the network with one input and one output"      # for the messages
    try:
        session = ort.InferenceSession(source, options, providers=['CPUExecutionProvider'])
    except Exception as exc:  # noqa: BLE001 — onnxruntime raises classes of its own
        first = str(exc).partition("\n")[0]
        raise UnsupportedError(f"onnxruntime cannot run {onnx_path}: {first}") from exc
    inputs = session.get_inputs()
    for declared in inputs:
        if declared.type not in _ORT_INPUT_TYPES:
            raise UnsupportedError(
                f"input {declared.name!r} of {onnx_path} has type {declared.type} and the "
                f"comparison with onnxruntime draws floating inputs only")
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n_points):
        feeds = {declared.name: rng.uniform(-1.0, 1.0, [d if isinstance(d, int) and d > 0 else 1
                                                        for d in declared.shape]
                                            ).astype(_ORT_INPUT_TYPES[declared.type])
                 for declared in inputs}
        try:
            answers = session.run(None, feeds)
        except Exception as exc:  # noqa: BLE001 — onnxruntime raises classes of its own
            first = str(exc).partition("\n")[0]
            raise UnsupportedError(f"onnxruntime cannot run {onnx_path}: {first}") from exc
        expected = np.concatenate([np.asarray(out, dtype=np.float64).ravel() for out in answers])
        try:
            with torch.no_grad():
                returned = model(*[torch.from_numpy(feeds[declared.name]) for declared in inputs])
        except Exception as exc:  # noqa: BLE001 — whatever the forward of a module raises
            first = str(exc).partition("\n")[0]
            raise ModelError(
                f"the module loaded from {onnx_path} raises {type(exc).__name__} on an input that "
                f"onnxruntime answers: {first}") from exc
        if isinstance(returned, torch.Tensor):
            returned = (returned,)
        got = np.concatenate([out.double().numpy().ravel() for out in returned])
        if got.shape != expected.shape or not np.array_equal(np.isfinite(got), np.isfinite(expected)):
            return float('inf')
        finite = np.isfinite(expected)
        if finite.any():
            scale = max(1.0, float(np.max(np.abs(expected[finite]))))
            worst = max(worst, float(np.max(np.abs(got[finite] - expected[finite]))) / scale)
    return worst


# The operators whose converters look for the weights (every input but the
# first) among the initializers of the graph only.
_WEIGHTED_OPS = frozenset({
    'BatchNormalization', 'Conv', 'ConvTranspose', 'Gemm', 'InstanceNormalization', 'LayerNormalization'})


def _weights_to_initializers(onnx_model) -> None:
    """Turn the Constant nodes that give the weights of a layer into
    initializers of the same name, in place. ONNX allows both forms, and the
    function of the graph stays the same."""
    graph = onnx_model.graph
    weights = {name for node in graph.node if node.op_type in _WEIGHTED_OPS for name in node.input[1:]}
    weights -= {value.name for value in graph.output}
    for node in list(graph.node):
        if node.op_type == 'Constant' and node.output[0] in weights and node.attribute[0].name == 'value':
            tensor = graph.initializer.add()
            tensor.CopyFrom(node.attribute[0].t)
            tensor.name = node.output[0]
            graph.node.remove(node)


# The operators with optional outputs whose converters return the first
# output alone, whatever the node names.
_FIRST_OUTPUT_ONLY = frozenset({'Dropout', 'LayerNormalization', 'MaxPool'})


def _convert(onnx_model) -> nn.Module:
    """The model as a torch module.

    Two forms of a node with several outputs are changed first, in the model
    given. The function of the graph stays the same.

    - Optional outputs that nobody reads (the mask of a Dropout) are dropped.
      The converter's module returns the first output alone, and the graph
      around it would take the first entry of the batch for it.
    - onnx2torch returns the whole tuple of a node (Split) where one of its
      outputs is a graph output. Unless the graph outputs are these outputs,
      all of them and in their order, each one goes through an Identity node,
      which has one output, and gets a new name.

    Raises:
        UnsupportedError: An optional output that is read.
    """
    graph = onnx_model.graph
    outputs = [value.name for value in graph.output]
    read = {name for node in graph.node for name in node.input if name}.union(outputs)
    for node in graph.node:
        if node.op_type in _FIRST_OUTPUT_ONLY and len(node.output) > 1:
            if read.intersection(node.output[1:]):
                raise UnsupportedError(
                    f"ONNX node {node.name or node.output[0]!r} ({node.op_type}): the graph reads an "
                    f"output besides the first, and the converter returns the first one only")
            del node.output[1:]
    pieces = {name for node in graph.node for name in node.output
              if len(node.output) > 1 and list(node.output) != outputs}
    used = {name for node in graph.node for name in (*node.input, *node.output)}
    for value in graph.output:
        if value.name in pieces:
            piece, name = value.name, f"{value.name}_alone"
            while name in used:
                name += "_"
            used.add(name)
            graph.node.append(helper.make_node("Identity", [piece], [name], name=name))
            value.name = name
    return convert(onnx_model)


def load_onnx(
    onnx_path: Union[str, Path],
    check_onnxruntime: bool = True,
    tensors: Optional[dict] = None,
) -> nn.Module:
    """
    Load an ONNX model and convert it to a PyTorch module in eval mode.

    The file is checked by onnx, refused when it holds a node the converter
    is known to misread, and converted. Four steps change the graph before
    the conversion and leave its function as it is: an Identity of a constant
    becomes a constant, a subgraph that computes shapes is folded to constants
    with the batch axis fixed to 1, the Constant nodes of weights become
    initializers, and quantize and dequantize nodes over constants are folded
    into initializers. A file of an opset the converter has no rule for is
    converted to opset 13 first. An RMSNorm or a GELU that the file spells out
    node by node becomes one module (n2v.utils.rms_norm, n2v.utils.erf_gelu).

    Args:
        onnx_path: Path to the ONNX file.
        check_onnxruntime: Compare the loaded module with onnxruntime on
            random inputs (compare_with_onnxruntime) and refuse a module
            that differs by more than float32 rounding. On by default.
        tensors: What load_vnnlib returns under 'tensors', for a property
            over several inputs, several outputs or hidden nodes. The module
            then has one input vector and one output vector
            (n2v.utils.onnx_tensors.join_tensors).

    Returns:
        The module, in eval mode. Its `meta['onnx_input_shape']` is the
        input shape the file declares (None for an open axis) and its
        `meta['onnx_input_dtype']` the number type of that input, such as
        'float32'. Both are None for a file with several inputs.

    Raises:
        FileNotFoundError: The file does not exist.
        UnsupportedError: A node the converter misreads or has no rule for.
        ModelError: With check_onnxruntime, a module that differs from
            onnxruntime or raises where onnxruntime answers.
        UnsupportedError: With check_onnxruntime, a file that onnxruntime
            cannot run or with an input that is not a floating tensor.
        SpecError: `tensors` that the file does not have.
    """
    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")

    # Load ONNX model
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    _fold_constant_identities(onnx_model)
    _refuse_misread_nodes(onnx_model)
    source = onnx_path
    if tensors is not None:
        onnx_model = join_tensors(onnx_model, tensors)
        source = onnx_model.SerializeToString()          # the steps below change the model
    initializers = {init.name for init in onnx_model.graph.initializer}
    inputs = [value for value in onnx_model.graph.input if value.name not in initializers]
    declared = [tuple(d.dim_value if d.dim_value > 0 else None for d in value.type.tensor_type.shape.dim)
                for value in inputs]

    # Transformer-style models (vit) compute reshape/transpose targets
    # with Shape / ConstantOfShape ops that the set-based reach cannot
    # propagate. With a fixed batch they are pure shape arithmetic and
    # constant-fold away; onnx-simplifier does this. Gated on those ops
    # being present so ordinary models are untouched.
    onnx_model = _fold_shape_subgraph(onnx_model)
    _weights_to_initializers(onnx_model)

    # QDQ-quantized models route int weights through DequantizeLinear before
    # Conv/Gemm/MatMul; those consumers need real initializers, so fold the
    # weight-side (all-constant) Q/DQ into float initializers. Activation-side
    # Q/DQ are left for the runtime converters in quant_converters. No-op
    # when the graph has no Q/DQ nodes.
    onnx_model = quant_converters.fold_constant_qdq(onnx_model)

    # Forms without a converter or with a loose rule, such as auto_pad.
    onnx_model = spell_out(onnx_model)

    # Convert to PyTorch. onnx2torch registers converters per opset
    # version; old models (e.g. vgg16-7 is opset 8, but onnx2torch's Gemm
    # only covers 9/11/13) raise "Converter is not implemented (... Gemm,
    # version=8)". Opset-9 cGANs use the deprecated Upsample op, which has
    # no converter either. Upgrade such models to a supported opset and
    # retry — an n2v-side compatibility shim, not a change to the converter.
    try:
        pytorch_model = _convert(onnx_model)
    except (NotImplementedError, RuntimeError) as exc:
        if not _is_upgradeable_conversion_error(exc):
            raise
        try:
            upgraded = version_converter.convert_version(
                onnx_model, _ONNX2TORCH_TARGET_OPSET)
        except Exception as up_exc:  # noqa: BLE001
            raise type(exc)(
                f"{exc}; opset upgrade to {_ONNX2TORCH_TARGET_OPSET} also "
                f"failed: {up_exc}") from exc
        # convert_version rewrites deprecated ops (e.g. Upsample -> Resize)
        # but can emit empty-named Constant nodes whose onnx2torch-generated
        # names collide with existing ones; the dropped node surfaces as a
        # RuntimeError ("Got unexpected input value type (ValueType.UNKNOWN)").
        # Constant-fold the upgraded graph first to remove those bare
        # Constants, then retry the conversion.
        pytorch_model = _convert(_simplify(upgraded))
    pytorch_model = fuse_silu(fuse_erf_gelu(fuse_rms_norm(pytorch_model)))
    pytorch_model.eval()
    # The input shape the file declares, None for an open axis. The reach
    # reads it for the tensor an input set stands for.
    pytorch_model.meta['onnx_input_shape'] = declared[0] if len(declared) == 1 else None
    # The number type of that input, which the record of a run states.
    element = inputs[0].type.tensor_type.elem_type if len(inputs) == 1 else 0
    pytorch_model.meta['onnx_input_dtype'] = (
        helper.tensor_dtype_to_np_dtype(element).name if element else None)

    if check_onnxruntime:
        without = f"load_onnx({str(onnx_path)!r}, check_onnxruntime=False) loads it without the comparison"
        try:
            difference = compare_with_onnxruntime(source, pytorch_model)
        except (UnsupportedError, ModelError) as exc:
            raise type(exc)(f"{exc}. {without}") from exc
        if not difference <= _ONNXRUNTIME_TOLERANCE:
            raise ModelError(
                f"the module loaded from {onnx_path} differs from onnxruntime by {difference:.3g} "
                f"(relative, on random inputs), more than {_ONNXRUNTIME_TOLERANCE:g}. {without}")

    return pytorch_model


def get_model_summary(model: nn.Module, input_shape: tuple) -> dict:
    """
    Get summary information about a PyTorch model.

    Args:
        model: PyTorch model
        input_shape: Input shape (excluding batch dimension)

    Returns:
        Dictionary with one entry per module that ran: its input and output
        shapes, its parameter count and whether its weight is trainable.
        The model is run once in eval mode on zeros of its own floating
        type; its training flags are as before on return.
    """
    summary = OrderedDict()
    hooks = []
    was_training = [module for module in model.modules() if module.training]

    def register_hook(module):
        """Register a forward hook on a module to capture shape info."""
        def hook(module, input, output):
            """Forward hook that records input/output shapes and param counts."""
            class_name = str(module.__class__).split(".")[-1].split("'")[0]
            module_idx = len(summary)

            m_key = f"{class_name}-{module_idx+1}"
            summary[m_key] = OrderedDict()
            summary[m_key]["input_shape"] = list(input[0].size()) if input else []
            summary[m_key]["output_shape"] = list(output.size()) if hasattr(output, 'size') else []

            params = 0
            if hasattr(module, "weight") and hasattr(module.weight, "size"):
                params += torch.prod(torch.LongTensor(list(module.weight.size()))).item()
                summary[m_key]["trainable"] = module.weight.requires_grad
            if hasattr(module, "bias") and hasattr(module.bias, "size"):
                params += torch.prod(torch.LongTensor(list(module.bias.size()))).item()
            summary[m_key]["nb_params"] = params

        if not isinstance(module, nn.Sequential) and not isinstance(module, nn.ModuleList):
            hooks.append(module.register_forward_hook(hook))

    # The forward runs in eval mode, so that it changes no running statistic;
    # the hooks go and the modes come back also when it raises.
    model.apply(register_hook)
    model.eval()
    try:
        with torch.no_grad():
            model(_zeros_like_input(model, tuple(input_shape)))
    finally:
        for h in hooks:
            h.remove()
        for module in was_training:
            module.training = True

    return dict(summary)
