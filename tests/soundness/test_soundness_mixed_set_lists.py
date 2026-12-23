"""Soundness cell of ``reach_layer`` on a list whose sets are of two families.

Component: ``n2v/nn/layer_ops/dispatcher.py::reach_layer``. A list of sets of
two families (Star and ImageStar; Zono and ImageZono; Box; Hexatope;
Octatope), which only a direct call can build, must not reach a kernel written
for one family. The promise this file checks, for every layer branch the
dispatcher has: such a list is refused (``NotImplementedError`` or
``ValueError``), or it is answered with sets that hold every true output of
every set of the list, in the tensor's own layout. Anything else fails: an
exception of another type (a crash where a refusal is due) and an answer that
leaves true outputs out.

Oracle. Each set of the list is the box of its own (dyadic) bounds in the
layer's input tensor; 64 points of each box (its two extreme corners, then
corners and quarter-grid points) are replayed through the layer in torch
float64 (``replay_torch``), and every output must be a member of some
returned set by the LP oracle on that set's own rows (``assert_covered``). An
image output is compared with an image set in its stored (height, width,
channel) order and with a flat set in the tensor's own row-major order
(``out_chw``); an image set returned for an output that is not an image fails,
because nothing says how its entries line up. ``reach_one_layer`` also fails
an empty result and a reach that changed an input set.

Inputs. One small instance per layer branch of the five lanes: an element-wise
tensor of 2 channels, height 1 and width 2; an image of 2 channels, height 2
and width 3; flat tensors of 4 entries, a (2, 3) signal for Conv1d and a
(4, 1, 1) tensor for Softmax over the channels. Every coordinate of the first
set has its own interval of width 9/4 to 3 that straddles zero, lies above it
or lies below it (in turn), so bounds go well beyond plus and minus 1; the
second set cycles the regimes the other way, so its outputs differ from the
first set's and a result that drops or merges a set misses outputs. Seven set
kinds (Star, ImageStar, Zono, ImageZono, Box, Hexatope, Octatope) where the
tensor is an image, the five flat kinds where it is not.

Two exclusions keep the cell on REACH-6. A kind that the layer already fails
on alone is left out for that layer, because the defect is registered and
marked in the layer's own file: a flat Star or Zono for the pooling layers
and Pad (POOL-6, CONV-2). A Hexatope
or Octatope in the first position gets a box with no coordinate that crosses
zero, which keeps its own ReLU split out of the cell; the second set is given
in a crossing and a non-crossing variant,
since the Hexatope and Octatope ReLU kernels take another path for each.

What is kept. The full grid (every layer, every ordered pair of two families,
both methods where the Star lane reads the method; 986 triples) was run
once. Its triples were grouped by the kernel line that the list reaches
without a check at the entry; each group keeps one order. Lanes that hand the
list back by the same statement as a kept lane (Cast, Identity, Squeeze and Unsqueeze, the pass-through of a flat
set by Flatten and by the identity Transpose, the affine maps of Linear and
Conv1d) are represented by the kept lanes. Marked cases of the same defect
in the per-layer files are duplicates of these and are listed in the change
requests of that work.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
from onnx2torch.node_converters.cast import OnnxCast
from onnx2torch.node_converters.functions import OnnxFunction
from onnx2torch.node_converters.neg import OnnxNeg
from onnx2torch.node_converters.reduce import (OnnxReduceStaticAxes,
                                               OnnxReduceSumStaticAxes)
from onnx2torch.node_converters.roundings import OnnxRound
from onnx2torch.node_converters.transpose import OnnxTranspose
from onnx2torch.node_converters.unsqueeze import OnnxUnsqueezeStaticAxes

from tests.cell_support import (assert_covered, flat_set, image_set,
                                reach_one_layer, replay_torch, samples)

N_POINTS = 64
FAMILY = {"Star": "Star", "ImageStar": "Star", "Zono": "Zono",
          "ImageZono": "Zono", "Box": "Box", "Hexatope": "Hexatope",
          "Octatope": "Octatope"}
ALL_KINDS = ("Star", "ImageStar", "Zono", "ImageZono", "Box", "Hexatope",
             "Octatope")
FLAT_KINDS = ("Star", "Zono", "Box", "Hexatope", "Octatope")
_EL = (2, 1, 2)       # element-wise: 2 channels, height 1, width 2
_IM = (2, 2, 3)       # image: 2 channels, height 2, width 3


# --------------------------------------------------------------------------- #
# One small instance per layer branch of the dispatcher                       #
# --------------------------------------------------------------------------- #
def _dyadic(shape, seed, scale=8):
    """Nonzero dyadic numbers (multiples of 1/scale in [-1, 1]), the same
    whatever the test's seed: float32, float64 and the replay agree."""
    rng = np.random.default_rng(seed)
    values = rng.integers(1, scale + 1, size=shape) / scale
    return torch.tensor(values * rng.choice([-1.0, 1.0], size=shape),
                        dtype=torch.float32)


def _with_params(layer, seed):
    with torch.no_grad():
        for k, p in enumerate(layer.parameters()):
            p.copy_(_dyadic(tuple(p.shape), seed + k))
    return layer.eval()


def _batchnorm():
    layer = nn.BatchNorm1d(4)
    with torch.no_grad():
        layer.running_mean.copy_(torch.tensor([0.25, -0.5, 1.0, 0.0]))
        layer.running_var.copy_(torch.tensor([1.0, 4.0, 0.25, 1.0]))
        layer.weight.copy_(torch.tensor([1.5, -0.5, 2.0, 1.0]))
        layer.bias.copy_(torch.tensor([0.25, 1.0, -1.0, 0.5]))
    return layer.eval()


# name: (factory, input tensor shape without the batch axis, kinds, the
# methods of a list led by a Star or an ImageStar). The other lanes do not
# read the method (REACH-8), so their lists run under "approx" only.
_NO_FLAT_STAR_ZONO = ("ImageStar", "ImageZono", "Box", "Hexatope",
                      "Octatope")                               # POOL-6, CONV-2
_BOTH = ("exact", "approx")
_APPROX = ("approx",)
LAYERS = {
    "linear": (lambda: _with_params(nn.Linear(4, 3), 10), (4,), FLAT_KINDS,
               _APPROX),
    "relu": (nn.ReLU, _EL, ALL_KINDS, _BOTH),
    "leakyrelu": (lambda: nn.LeakyReLU(0.25), _EL, ALL_KINDS, _BOTH),
    "sigmoid": (nn.Sigmoid, _EL, ALL_KINDS, _APPROX),
    "tanh": (nn.Tanh, _EL, ALL_KINDS, _APPROX),
    "sin": (lambda: OnnxFunction("Sin"), _EL, ALL_KINDS, _APPROX),
    "sign": (lambda: OnnxFunction("Sign"), _EL, ALL_KINDS, _BOTH),
    "round": (lambda: OnnxRound("Round"), _EL, ALL_KINDS, _APPROX),
    "neg": (OnnxNeg, _EL, ALL_KINDS, _APPROX),
    "cast": (lambda: OnnxCast(1), _EL, ALL_KINDS, _APPROX),
    "identity": (nn.Identity, _EL, ALL_KINDS, _APPROX),
    "softmax": (lambda: nn.Softmax(dim=1), (4, 1, 1), ALL_KINDS, _APPROX),
    "conv2d": (lambda: _with_params(nn.Conv2d(2, 2, 2), 20), _IM, ALL_KINDS,
               _BOTH),
    "conv1d": (lambda: _with_params(nn.Conv1d(2, 1, 2), 30), (2, 3),
               FLAT_KINDS, _APPROX),
    "conv_transpose2d": (lambda: _with_params(nn.ConvTranspose2d(2, 1, 2), 40),
                         _IM, ALL_KINDS, _BOTH),
    "batchnorm": (_batchnorm, (4,), FLAT_KINDS, _APPROX),
    "maxpool2d": (lambda: nn.MaxPool2d(2, 1), _IM, _NO_FLAT_STAR_ZONO, _BOTH),
    "avgpool2d": (lambda: nn.AvgPool2d(2, 1), _IM, _NO_FLAT_STAR_ZONO,
                  _APPROX),
    "global_avgpool": (lambda: nn.AdaptiveAvgPool2d(1), _IM,
                       _NO_FLAT_STAR_ZONO, _APPROX),
    "flatten": (nn.Flatten, _IM, ALL_KINDS, _APPROX),
    "pad": (lambda: nn.ZeroPad2d((1, 0, 0, 1)), _IM, _NO_FLAT_STAR_ZONO,
            _APPROX),
    "upsample": (lambda: nn.Upsample(scale_factor=2, mode="nearest"), _IM,
                 ALL_KINDS, _APPROX),
    "reduce": (lambda: OnnxReduceSumStaticAxes([2, 3], 1), _IM, ALL_KINDS,
               _APPROX),
    # axis 1 of a (1, 4) tensor, which every flat set answers alone
    "reduce_flat": (lambda: OnnxReduceStaticAxes("ReduceMean", [1], 1), (4,),
                    FLAT_KINDS, _APPROX),
    "transpose": (lambda: OnnxTranspose([0, 1, 3, 2]), _IM, ALL_KINDS,
                  _APPROX),
    "transpose_identity": (lambda: OnnxTranspose([0, 1, 2, 3]), _IM,
                           ALL_KINDS, _APPROX),
    "unsqueeze": (lambda: OnnxUnsqueezeStaticAxes([1]), _IM, ALL_KINDS,
                  _APPROX),
    "sequential": (lambda: nn.Sequential(nn.Identity(), nn.ReLU()), _EL,
                   ALL_KINDS, _BOTH),
}


# --------------------------------------------------------------------------- #
# The two input boxes                                                         #
# --------------------------------------------------------------------------- #
def _box(shape, regime, seed):
    """Dyadic bounds of a tensor of ``shape``: coordinate i straddles zero
    (regime 0), lies above it (1) or below it (2) by ``regime(i)``, with a
    width of 9/4 to 3 and ends up to 4.5 away from zero."""
    n = int(np.prod(shape))
    rng = np.random.default_rng(seed)
    lo, hi = np.zeros(n), np.zeros(n)
    for i in range(n):
        width = rng.integers(9, 13) / 4.0
        r = regime(i)
        if r == 0:
            lo[i] = -rng.integers(3, 9) / 4.0
            hi[i] = lo[i] + width
        elif r == 1:
            lo[i] = rng.integers(1, 7) / 4.0
            hi[i] = lo[i] + width
        else:
            hi[i] = -rng.integers(1, 7) / 4.0
            lo[i] = hi[i] - width
    return lo.reshape(shape), hi.reshape(shape)


def _boxes(shape, first, crossing):
    """The boxes of the first and the second set. A Hexatope or Octatope in
    the first position crosses zero nowhere (its own split stays out of the
    cell); the second set crosses zero in some coordinate
    when ``crossing``, and in none otherwise."""
    lead = (lambda i: 1 + i % 2) if first in ("Hexatope", "Octatope") \
        else (lambda i: i % 3)
    second = (lambda i: (i + 1) % 3) if crossing else (lambda i: 1 + i % 2)
    return [_box(shape, lead, 1), _box(shape, second, 2)]


def _build(kind, lo, hi):
    if kind.startswith("Image"):
        return image_set(kind, lo, hi)
    return flat_set(kind, lo, hi)


def _out_chw(layer, shape):
    """(C, H, W) of the output when it is one image, else None."""
    with torch.no_grad():
        y = layer.double()(torch.zeros((1,) + tuple(shape),
                                       dtype=torch.float64))
    return tuple(y.shape[1:]) if y.dim() == 4 and y.shape[0] == 1 else None


def check_mixed_list(name, first, second, method, crossing=True):
    """Reach ``[first set, second set]`` through layer ``name`` and demand a
    refusal or every true output of both boxes in some returned set."""
    factory, shape, _, _ = LAYERS[name]
    layer = factory()
    boxes = _boxes(shape, first, crossing)
    sets = [_build(kind, lo, hi) for kind, (lo, hi) in zip((first, second),
                                                            boxes)]
    what = (f"{name} {method} on a list of a {first} and a {second}"
            f"{'' if crossing else ' (no crossing coordinate)'}")
    try:
        out = reach_one_layer(layer, sets, method, what)
    except (NotImplementedError, ValueError):
        return "refused"
    outputs = []
    for k, (lo, hi) in enumerate(boxes):
        outputs += replay_torch(layer, samples(lo, hi, N_POINTS, seed=k),
                                (1,) + tuple(shape))
    assert_covered(out, outputs, what, out_chw=_out_chw(factory(), shape))
    return "answered"


def all_triples():
    """Every (layer, first, second, method, crossing) of the full grid."""
    for name, (_, _, kinds, star_methods) in LAYERS.items():
        for first in kinds:
            for second in kinds:
                if FAMILY[first] == FAMILY[second]:
                    continue
                methods = star_methods if FAMILY[first] == "Star" else _APPROX
                for method in methods:
                    yield name, first, second, method, True
                    if first in ("Hexatope", "Octatope") and name in (
                            "relu", "sequential"):
                        yield name, first, second, method, False


# --------------------------------------------------------------------------- #
# The kept orders                                                             #
# --------------------------------------------------------------------------- #
# (layer, first, second, method, crossing): the orders kept from the full
# grid, one per kernel path that a list of two families reached.
_KEPT = [
    # Linear: every lane maps each set by its own affine map (the Hexatope
    # lane calls the same affine_map of the set as the others).
    ("linear", "Star", "Zono", "approx", True),
    ("linear", "Zono", "Box", "approx", True),
    ("linear", "Box", "Hexatope", "approx", True),
    ("linear", "Octatope", "Star", "approx", True),
    # ReLU (the Sequential's ReLU child takes the same lines).
    ("relu", "ImageStar", "ImageZono", "exact", True),
    ("relu", "Star", "Zono", "approx", True),
    ("relu", "Star", "Box", "exact", True),
    ("relu", "ImageStar", "Octatope", "approx", True),
    ("relu", "ImageZono", "ImageStar", "approx", True),
    ("relu", "Zono", "Hexatope", "approx", True),
    ("relu", "Box", "ImageZono", "approx", True),
    # A Star or ImageStar that follows a Hexatope or an Octatope has every
    # method their kernels call, and is split as a Star.
    ("relu", "Hexatope", "Star", "approx", True),
    ("relu", "Hexatope", "Box", "approx", True),
    ("relu", "Octatope", "ImageStar", "approx", True),
    ("relu", "Octatope", "Box", "approx", True),
    ("relu", "Hexatope", "ImageZono", "approx", False),
    ("relu", "Octatope", "ImageZono", "approx", False),
    ("relu", "Hexatope", "Octatope", "approx", False),
    ("relu", "Octatope", "ImageStar", "approx", False),
    # LeakyReLU.
    ("leakyrelu", "Star", "ImageZono", "exact", True),
    ("leakyrelu", "ImageStar", "Zono", "approx", True),
    ("leakyrelu", "ImageStar", "Box", "exact", True),
    ("leakyrelu", "Star", "Hexatope", "approx", True),
    ("leakyrelu", "ImageZono", "Star", "approx", True),
    ("leakyrelu", "Zono", "Octatope", "approx", True),
    ("leakyrelu", "Box", "ImageStar", "approx", True),
    ("leakyrelu", "Hexatope", "Zono", "approx", True),
    # Sigmoid; its Star and Zono kernels are Tanh's as well.
    ("sigmoid", "Star", "Box", "approx", True),
    ("sigmoid", "ImageZono", "ImageStar", "approx", True),
    ("sigmoid", "Zono", "Hexatope", "approx", True),
    ("sigmoid", "Box", "Zono", "approx", True),
    ("sigmoid", "ImageStar", "Hexatope", "approx", True),
    # Tanh.
    ("tanh", "Box", "ImageStar", "approx", True),
    ("tanh", "Star", "Octatope", "approx", True),
    # Sin (Cos takes the same code).
    ("sin", "ImageStar", "ImageZono", "approx", True),
    ("sin", "ImageZono", "Octatope", "approx", True),
    ("sin", "Box", "Star", "approx", True),
    ("sin", "Zono", "ImageStar", "approx", True),
    ("sin", "ImageZono", "Box", "approx", True),
    # Sign.
    ("sign", "ImageStar", "Zono", "exact", True),
    ("sign", "Star", "Box", "approx", True),
    ("sign", "Star", "Octatope", "exact", True),
    ("sign", "Zono", "ImageStar", "approx", True),
    ("sign", "Zono", "Hexatope", "approx", True),
    ("sign", "Box", "Zono", "approx", True),
    ("sign", "Octatope", "ImageStar", "approx", True),
    # Round (Floor and Ceil take the same code).
    ("round", "ImageStar", "Box", "approx", True),
    ("round", "Zono", "Star", "approx", True),
    ("round", "Box", "Octatope", "approx", True),
    ("round", "ImageStar", "Octatope", "approx", True),
    # Neg.
    ("neg", "ImageStar", "ImageZono", "approx", True),
    ("neg", "Star", "Hexatope", "approx", True),
    ("neg", "ImageZono", "Box", "approx", True),
    ("neg", "Box", "ImageStar", "approx", True),
    ("neg", "Hexatope", "ImageZono", "approx", True),
    ("neg", "Octatope", "ImageZono", "approx", True),
    ("neg", "Hexatope", "ImageStar", "approx", True),
    ("neg", "Octatope", "Star", "approx", True),
    # Cast and the pass-through layers: every lane hands the list back by the
    # same statement; the Star lane and one other lane are kept for each.
    ("cast", "Star", "ImageZono", "approx", True),
    ("cast", "Octatope", "Zono", "approx", True),
    ("identity", "Star", "Octatope", "approx", True),
    ("identity", "Zono", "ImageStar", "approx", True),
    # Softmax.
    ("softmax", "ImageStar", "ImageZono", "approx", True),
    ("softmax", "Box", "Zono", "approx", True),
    ("softmax", "Zono", "Star", "approx", True),
    # Conv2d.
    ("conv2d", "ImageStar", "ImageZono", "exact", True),
    ("conv2d", "ImageZono", "ImageStar", "approx", True),
    # Conv1d: the Star, Zono and Box lanes answer a set of another family by
    # its own affine_map, as Linear does.
    ("conv1d", "Star", "Box", "approx", True),
    ("conv1d", "Box", "Hexatope", "approx", True),
    # ConvTranspose2d: its kernels refuse a set of another family.
    ("conv_transpose2d", "ImageStar", "ImageZono", "exact", True),
    ("conv_transpose2d", "ImageZono", "Box", "approx", True),
    # BatchNorm.
    ("batchnorm", "Star", "Zono", "approx", True),
    ("batchnorm", "Zono", "Box", "approx", True),
    ("batchnorm", "Box", "Hexatope", "approx", True),
    ("batchnorm", "Hexatope", "Star", "approx", True),
    ("batchnorm", "Octatope", "Zono", "approx", True),
    # MaxPool2d.
    ("maxpool2d", "ImageStar", "ImageZono", "exact", True),
    ("maxpool2d", "ImageStar", "Box", "approx", True),
    ("maxpool2d", "ImageZono", "ImageStar", "approx", True),
    ("maxpool2d", "ImageZono", "Octatope", "approx", True),
    ("maxpool2d", "Box", "ImageStar", "approx", True),
    # AvgPool2d.
    ("avgpool2d", "ImageStar", "Hexatope", "approx", True),
    ("avgpool2d", "ImageZono", "ImageStar", "approx", True),
    ("avgpool2d", "ImageZono", "Box", "approx", True),
    ("avgpool2d", "Box", "ImageZono", "approx", True),
    # Global average pooling.
    ("global_avgpool", "ImageStar", "ImageZono", "approx", True),
    ("global_avgpool", "ImageZono", "Box", "approx", True),
    ("global_avgpool", "Octatope", "ImageStar", "approx", True),
    # Flatten: the flat sets are answered, an image set of another family is
    # handed back unflattened.
    ("flatten", "ImageStar", "ImageZono", "approx", True),
    ("flatten", "Zono", "ImageStar", "approx", True),
    ("flatten", "Box", "ImageZono", "approx", True),
    ("flatten", "Hexatope", "ImageStar", "approx", True),
    ("flatten", "Octatope", "ImageZono", "approx", True),
    ("flatten", "ImageStar", "Zono", "approx", True),
    ("flatten", "ImageZono", "Box", "approx", True),
    ("flatten", "Hexatope", "Star", "approx", True),
    # Pad.
    ("pad", "ImageStar", "ImageZono", "approx", True),
    ("pad", "ImageZono", "Hexatope", "approx", True),
    ("pad", "Hexatope", "ImageZono", "approx", True),
    # Upsample.
    ("upsample", "ImageStar", "ImageZono", "approx", True),
    ("upsample", "ImageZono", "ImageStar", "approx", True),
    # Reduce.
    ("reduce", "ImageStar", "Zono", "approx", True),
    ("reduce", "ImageZono", "ImageStar", "approx", True),
    ("reduce", "Box", "ImageStar", "approx", True),
    ("reduce_flat", "Box", "Star", "approx", True),
    # Transpose: an axis permutation refuses every set it cannot place; the
    # identity permutation hands every set back.
    ("transpose", "ImageStar", "ImageZono", "approx", True),
    ("transpose", "ImageZono", "Star", "approx", True),
    ("transpose", "Box", "ImageStar", "approx", True),
    ("transpose_identity", "Star", "ImageZono", "approx", True),
    ("transpose_identity", "ImageZono", "Star", "approx", True),
    # Squeeze and Unsqueeze: an image set must be refused (the dispatcher
    # refuses one that leads the list), and only the leading one is.
    ("unsqueeze", "Star", "ImageZono", "approx", True),
    ("unsqueeze", "Zono", "ImageStar", "approx", True),
    ("unsqueeze", "Box", "ImageStar", "approx", True),
    ("unsqueeze", "Hexatope", "ImageZono", "approx", True),
    ("unsqueeze", "Octatope", "ImageStar", "approx", True),
    ("unsqueeze", "Star", "Box", "approx", True),
    ("unsqueeze", "Box", "Octatope", "approx", True),
    ("unsqueeze", "Hexatope", "Star", "approx", True),
    ("unsqueeze", "ImageStar", "Box", "approx", True),
    ("unsqueeze", "ImageZono", "Star", "approx", True),
    # Sequential: each child gets the list as it is.
    ("sequential", "Box", "ImageStar", "approx", True),
    ("sequential", "Hexatope", "Octatope", "approx", False),
]


def _id(name, first, second, method, crossing):
    return (f"{name}-{first}-then-{second}-{method}"
            f"{'' if crossing else '-nocross'}")


_PARAMS = [pytest.param(*row, id=_id(*row)) for row in _KEPT]


@pytest.mark.parametrize("name,first,second,method,crossing", _PARAMS)
def test_reach_layer_on_a_list_of_two_set_families_refuses_or_holds_every_output(  # noqa: E501
        name, first, second, method, crossing):
    """One ``reach_layer`` call on a list of two sets of two families must
    refuse (``NotImplementedError`` or ``ValueError``) or return sets holding
    every true output of 64 points of each set's box, in the tensor's own
    layout (module docstring). Catches a kernel that is handed a set of
    another family and crashes on it, answers it as if it were of its own
    family (an image set returned unflattened or as a flat set in its stored
    order), drops it or merges it with the first set."""
    check_mixed_list(name, first, second, method, crossing)
