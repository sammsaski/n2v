"""
Pad: the image in a frame of new rows and columns.

A pad of the two spatial axes moves every entry of the image to a new place
and fills the frame around it: with a constant (the mode 'constant'), or
with copies of entries of the image (the modes 'reflect', 'replicate' and
'circular', as torch.nn.functional.pad defines them). Each output entry is
therefore either the constant or one input entry, so the image of an image
star or an image zonotope is the set with the same predicate system whose
center and generators are moved in the same way: the rules are exact.

The rules answer nn.ZeroPad2d, nn.ConstantPad2d, nn.ReflectionPad2d,
nn.ReplicationPad2d, nn.CircularPad2d and the two Pad modules that
onnx2torch builds (OnnxPadStatic, and OnnxPadDynamic, whose pads and constant
are inputs of its node). Which input entry each output entry
copies is found by torch itself: the layer's pad runs on a tensor of the
stored indices. A constant that is not finite (the -inf that onnx2torch puts
in front of an asymmetrically padded MaxPool), a negative amount (torch
crops), and a pad of the channel or batch axis have no rule. A constant that
is not a float32 number (0.1) is written as the network writes it: a float32
network writes its float32 rounding in the frame, a float64 network the
constant itself. The network's number type comes with the node; without it
such a constant has no rule.
"""

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx2torch.node_converters.pad import OnnxPadDynamic, OnnxPadStatic

from n2v.errors import ModelError, UnsupportedError
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono

# The pad classes that the rules answer.
_PAD_TYPES = (nn.ZeroPad2d, nn.ConstantPad2d, nn.ReflectionPad2d, nn.ReplicationPad2d, nn.CircularPad2d,
              OnnxPadDynamic, OnnxPadStatic)

# The mode of each torch pad class (nn.ZeroPad2d is a subclass of nn.ConstantPad2d).
_TORCH_MODES = ((nn.ConstantPad2d, 'constant'), (nn.ReflectionPad2d, 'reflect'),
                (nn.ReplicationPad2d, 'replicate'), (nn.CircularPad2d, 'circular'))

# The modes of torch.nn.functional.pad.
_MODES = ('constant', 'reflect', 'replicate', 'circular')


def _node_constant(node: NodeInputs) -> float:
    """The constant of a Pad node whose constant is an input of the node:
    node.constants['constant_value'], or 0 when the key is absent, which is
    the ONNX default for a node without that input.

    Raises:
        ModelError: The value is not one number.
    """
    value = node.constants.get('constant_value')
    if value is None:
        return 0.0
    value = np.asarray(value, dtype=np.float64)
    if value.size != 1:
        raise ModelError(f"The constant of a Pad node must be one number, got an array of shape {value.shape}")
    return float(value.reshape(-1)[0])


def _extract_padding(layer: nn.Module, node: NodeInputs) -> Tuple[List[int], str, Optional[float]]:
    """
    The arguments of torch.nn.functional.pad that the layer applies to its
    input tensor: the amounts in torch's order (last axis first: left,
    right, top, bottom, then the channel and the batch axis), the mode, and
    the constant (None where the layer gives none).

    Raises:
        UnsupportedError: The layer has no rule: a mode that torch does not
            have, a pad of the channel or batch axis or of more than four
            axes, an odd number of amounts, a negative amount, a constant
            that is not finite or not a float32 number under the mode
            'constant', or an
            OnnxPadDynamic whose node does not give the eight amounts of an
            (N, C, H, W) tensor in node.constants['pads'].
        ModelError: The constant of the node is not one number.
        TypeError: The layer is not a pad (possible only on a direct call).
    """
    name = type(layer).__name__
    torch_mode = next((mode for cls, mode in _TORCH_MODES if isinstance(layer, cls)), None)
    if torch_mode is not None:
        pads, mode = [int(v) for v in layer.padding], torch_mode
        value = float(layer.value) if mode == 'constant' else None
    elif isinstance(layer, OnnxPadStatic):
        # onnx2torch stores these pads in torch's order already. The module
        # it puts in front of an asymmetrically padded Conv1d holds two.
        pads, mode, value = [int(v) for v in layer.pads], layer.mode, float(layer.constant_value)
    elif isinstance(layer, OnnxPadDynamic):
        onnx_pads = node.constants.get('pads')
        if onnx_pads is None or len(onnx_pads) != 8:
            raise UnsupportedError(
                f"Cannot extract pad amounts from {name}; its node does not give the 8 entries of "
                f"an (N, C, H, W) pad in node.constants['pads']")
        # ONNX order, all begins then all ends: [N, C, top, left] then
        # [N, C, bottom, right]. The module hands torch the reverse order and,
        # in the modes reflect and replicate, drops the amounts of the channel
        # and batch axis when they are 0, as its forward does.
        begins, ends = [int(v) for v in onnx_pads[:4]], [int(v) for v in onnx_pads[4:]]
        pads = [amount for pair in zip(begins[::-1], ends[::-1]) for amount in pair]
        mode = layer.mode
        if mode in ('reflect', 'replicate') and not any(pads[4:]):
            pads = pads[:4]
        value = _node_constant(node)
    else:
        raise TypeError(f"Cannot extract padding from {name}")

    if mode not in _MODES:
        raise UnsupportedError(
            f"{name} with mode {mode!r} has no rule; the modes are {', '.join(repr(m) for m in _MODES)}")
    if len(pads) % 2 or len(pads) > 8 or any(pads[4:]):
        raise UnsupportedError(
            f"{name} pads {pads} pad more than the two spatial axes of an (N, C, H, W) tensor")
    if any(v < 0 for v in pads):
        raise UnsupportedError(f"{name} pads {pads} crop the image (a negative amount), which has no rule")
    if mode == 'constant' and not np.isfinite(value):
        raise UnsupportedError(f"{name} pads with the constant {value}, which no set can hold")
    if mode == 'constant':
        with np.errstate(over='ignore'):
            as_float32 = float(np.float32(value))
        if as_float32 != value and node.dtype == 'float32':
            value = as_float32
        elif as_float32 != value and node.dtype != 'float64':
            raise UnsupportedError(
                f"{name} pads with the constant {value!r}, which is not a float32 number: a float32 "
                f"network writes {as_float32!r} in its place, and the rule does not know the network's "
                f"number type")
    return pads, mode, value


def _source_entries(pads: List[int], mode: str, value: Optional[float], height: int, width: int,
                    channels: int) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """For each entry of the padded image, in the stored order (height,
    width, channel), the stored index of the input entry it copies, or -1
    where the pad writes its constant; and the padded (height, width,
    channel) shape. torch.nn.functional.pad runs with the layer's arguments
    on a float64 tensor of the stored indices, so the map is torch's own
    definition of the mode; under the mode 'constant' it writes -1 in place
    of the constant.

    Raises:
        ModelError: torch refuses the pad on an image of this shape.
    """
    index = torch.arange(height * width * channels, dtype=torch.float64)
    index = index.reshape(height, width, channels).permute(2, 0, 1)[None]
    try:
        padded = F.pad(index, pads, mode=mode, value=-1.0 if mode == 'constant' else value)
    except (RuntimeError, NotImplementedError, ValueError) as exc:
        raise ModelError(
            f"torch refuses the pad {pads} in mode {mode!r} on an image of height {height}, width "
            f"{width} and {channels} channels: {exc}") from exc
    image = padded[0].permute(1, 2, 0)
    return image.reshape(-1).numpy().astype(np.int64), tuple(image.shape)


def _moved(rows: np.ndarray, source: np.ndarray, fill: float) -> np.ndarray:
    """The rows of a two-dimensional array in the order that source names
    them; a row whose source is -1 holds fill in every column."""
    new = source < 0
    if rows.shape[0] == 0:
        return np.full((source.size, rows.shape[1]), fill)
    out = rows[np.where(new, 0, source)]
    out[new] = fill
    return out


def pad_star_exact(layer: nn.Module, sets: List, node: NodeInputs,
                   options: RuleOptions) -> List:
    """
    The image of each image star under a pad of its two spatial axes.

    Each entry of the result is the input entry that the pad copies to its
    place (the center and every generator, stored as (height, width,
    channel)), or, in the frame of the mode 'constant', the constant in the
    center and 0 in every generator. The predicate system is the input's.
    The result is the exact image: the pad is a map
    that moves entries and writes a constant. No arithmetic is done, so
    nothing rounds: each moved entry keeps its rounding radius, and a
    constant entry is the layer's constant read exactly, with radius 0.

    Args:
        layer: The pad module (nn.ZeroPad2d, nn.ConstantPad2d,
            nn.ReflectionPad2d, nn.ReplicationPad2d, nn.CircularPad2d,
            OnnxPadStatic, or OnnxPadDynamic). The amounts, the mode and the
            constant are read from it, except the amounts and the constant
            of an OnnxPadDynamic.
        sets: The input ImageStars.
        node: For an OnnxPadDynamic, node.constants['pads'] holds the
            amounts in ONNX order and node.constants['constant_value'] the
            constant; when that key is absent the constant is 0. Nothing
            else is read.
        options: Not read.

    Returns:
        One padded ImageStar per input set, in order.

    Raises:
        UnsupportedError: A set is not an ImageStar, or the pad has no rule
            (see _extract_padding).
        ModelError: torch refuses the pad on the image of a set (a reflect
            amount not below the size of its axis, a circular amount above
            it, a constant given to a mode that copies entries), or the
            constant of the node is not one number.
    """
    pads, mode, value = _extract_padding(layer, node)
    fill = value if mode == 'constant' else 0.0

    output_sets = []
    for s in sets:
        if not isinstance(s, ImageStar):
            raise UnsupportedError(
                f"pad_star_exact pads an ImageStar, not a {type(s).__name__}")
        source, (h, w, c) = _source_entries(pads, mode, value, s.height, s.width, s.num_channels)
        V = _moved(s.V.reshape(-1, s.num_generators + 1), source, 0.0)
        V[source < 0, 0] = fill
        radius = _moved(s.rounding_radius.reshape(-1, 1), source, 0.0)
        output_sets.append(ImageStar._trusted(
            V.reshape(h, w, c, s.num_generators + 1), s.C, s.d, s.predicate_lb, s.predicate_ub,
            rounding_radius=radius.reshape(h, w, c)))

    return output_sets


def pad_zono_exact(layer: nn.Module, sets: List, node: NodeInputs,
                   options: RuleOptions) -> List:
    """
    The image of each image zonotope under a pad of its two spatial axes.

    Each entry of the result is the input entry that the pad copies to its
    place (its row of the center and of the generators, stored as (height,
    width, channel)), or, in the frame of the mode 'constant', the constant
    in the center and 0 in every generator. The result is the exact image:
    the pad is a map that moves entries and writes a constant. No arithmetic
    is done, so nothing rounds: each moved entry keeps its rounding radius,
    and a constant entry is the layer's constant read exactly, with radius
    0.

    Args:
        layer: The pad module, as for pad_star_exact.
        sets: The input ImageZonos.
        node: For an OnnxPadDynamic, node.constants['pads'] holds the
            amounts in ONNX order and node.constants['constant_value'] the
            constant; when that key is absent the constant is 0. Nothing
            else is read.
        options: Not read.

    Returns:
        One padded ImageZono per input set, in order.

    Raises:
        UnsupportedError: A set is not an ImageZono, or the pad has no rule.
        ModelError: torch refuses the pad on the image of a set, or the
            constant of the node is not one number.
    """
    pads, mode, value = _extract_padding(layer, node)
    fill = value if mode == 'constant' else 0.0

    output_sets = []
    for z in sets:
        if not isinstance(z, ImageZono):
            raise UnsupportedError(
                f"pad_zono_exact pads an ImageZono, not a {type(z).__name__}")
        source, (h, w, c) = _source_entries(pads, mode, value, z.height, z.width, z.num_channels)
        radius = _moved(z.rounding_radius.reshape(-1, 1), source, 0.0)
        flat = z.to_zono()
        output_sets.append(ImageZono._trusted(
            _moved(flat.center[:, np.newaxis], source, fill),
            _moved(flat.generators, source, 0.0), h, w, c,
            rounding_radius=radius.reshape(h, w, c)))

    return output_sets
