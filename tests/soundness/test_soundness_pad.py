"""
Soundness cells for Pad reachability (``n2v/nn/layer_ops/pad_reach.py``, the
Pad branches of the dispatcher and the ONNX Pad handling of the graph walk in
``n2v/nn/reach.py``).

Rows: (method, set type) for the seven set types and the two methods. The
kernels read no option and run the same code for both methods. ImageStar
(exact and approx) and ImageZono (approx) answer: every entry of the padded
image is an input entry moved to its place or copied by the mode (reflect,
replicate, circular), or the constant, so the result is the exact image. A
constant that is not finite, a negative amount or a pad of the channel or
batch axis is refused with ``NotImplementedError``. A flat Star or Zono, a
Box, a Hexatope and an Octatope have no rule and are refused with
``NotImplementedError``. The model
entry refuses ``method='exact'`` on Zono, ImageZono, Box, Hexatope and
Octatope with ``ValueError`` before the walk (held by
``tests/soundness/test_soundness_graph_walk.py``).

Oracles: torch in float64, or onnxruntime for an ONNX Pad, on member points
(corners included) with membership decided by one LP on the returned set's
own rows (``tests/_oracles/membership.py``); and the exact image in rationals
(``tests/_oracles/rational.py``) from the definition of the pad below, which
reads torch's documented (left, right, top, bottom) order and shares no code
with n2v. Layout: a tensor is (C, H, W); an image set stores (H, W, C); every
comparison converts explicitly (``out_chw``, ``hwc_index``). Every image has
two channels and height different from width, and the four pad amounts
differ. The exact-image helpers live in ``test_soundness_conv2d.py``.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
from onnx import helper
from onnx2torch.node_converters.pad import OnnxPadDynamic, OnnxPadStatic

from n2v.errors import UnsupportedError
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.rule import NodeInputs
from n2v.sets import ImageStar, ImageZono, Zono
from n2v.utils.model_loader import load_onnx
from tests._oracles import rational as R
from tests.cell_support import (
    assert_covered, constrained_image_star, flat_box, flat_set, hwc_index,
    image_set, pixel_box, reach_model, reach_one_layer, replay_onnx,
    replay_torch, samples, save_onnx)
from tests.known_bugs import known_bug
from tests.soundness.test_soundness_conv2d import (
    _assert_exact_image, _chain, _distinct, _few_var_inputs, _inputs,
    _out_chw, _piece, _source, _two_straddlers)

# id: ((C, H, W) of the input, a function that builds the layer). torch's
# 4-tuple is (left, right, top, bottom). In "same-sums" left + right equals
# top + bottom, so a pad read with the two axes exchanged keeps the output
# shape and only the placement shows it; in "tuple" every amount differs
# and the sums too, and the layer is a ConstantPad2d with the constant 0
# (ZeroPad2d is its subclass). torch stores an int padding as the same
# 4-tuple, so ZeroPad2d(2) runs the tuple code with equal amounts.
_PAD = {
    "same-sums": ((2, 3, 5), lambda: nn.ZeroPad2d((0, 3, 2, 1))),
    "tuple": ((2, 4, 3), lambda: nn.ConstantPad2d((1, 0, 3, 2), 0.0)),
}


def _make_pad(cfg):
    chw, build = _PAD[cfg]
    return build(), chw


def _exact_pad(chw, lrtb, value=0):
    """``f(x) -> (y, (C, Ho, Wo))``: the pad by its definition on a flat
    (C, H, W) list of Fractions: entry (c, h, w) goes to (c, h + top,
    w + left) of a frame filled with ``value``."""
    C, H, W = chw
    left, right, top, bottom = lrtb
    Ho, Wo = H + top + bottom, W + left + right
    fill = R.frac(value)

    def f(x):
        y = [fill] * (C * Ho * Wo)
        for c in range(C):
            for h in range(H):
                for w in range(W):
                    y[(c * Ho + h + top) * Wo + w + left] = x[(c * H + h) * W + w]
        return y, (C, Ho, Wo)
    return f


def _pad_cells():
    out = []
    for cfg in _PAD:
        for v in [("ImageStar", "exact", "split"),
                  ("ImageZono", "approx", "split"),
                  ("ImageStar", "approx", "row")]:
            out.append(pytest.param(cfg, *v, id=f"{cfg}-{v[0]}-{v[1]}-{v[2]}"))
    return out


@pytest.mark.parametrize("cfg,kind,method,variant", _pad_cells())
def test_pad_layer_holds_every_torch_output(cfg, kind, method, variant):
    """ZeroPad2d and ConstantPad2d(value 0) through ``reach_layer`` on three
    sets at once or on an ImageStar with a binding row, against torch in
    float64, membership by LP on the rows. Catches a result that keeps only
    the first or only the last of several input sets, the torch 4-tuple read
    as (top, bottom, left, right), top and bottom (or left and right)
    exchanged, padding that copies the border instead of zeros, the padded
    generators flattened in another order than the centre, and an image set
    stored with its height and width exchanged."""
    layer, chw = _make_pad(cfg)
    sets, points = _inputs(kind, variant, chw)
    what = f"{layer} on {kind} ({variant}, {method})"
    result = reach_one_layer(layer, sets, method, what)
    assert_covered(result, replay_torch(layer, points, (1,) + chw), what,
                   out_chw=_out_chw(layer, chw))


@pytest.mark.parametrize("kind,method", [("ImageStar", "exact"),
                                         ("ImageStar", "approx"),
                                         ("ImageZono", "approx")])
@pytest.mark.parametrize("cfg", list(_PAD))
def test_pad_layer_is_the_exact_image_in_rationals(cfg, kind, method):
    """Two input sets at once on three predicate variables each (the
    ImageStar cut by a binding row), centre and generators dense over every
    pixel with 30 significant bits (not representable in float32), the
    second star on an asymmetric predicate box. The exact image is the pad's
    definition in rationals; every vertex of it must be in one returned set
    and, for the exact method, every vertex of a returned set must have a
    preimage. Catches a generator placed at the wrong offset even when
    sampled points are inside, a lost input set, predicate bounds or rows
    not passed on as they are (rebuilt as the unit box, or the first set's
    given to every set), and a copy made in float32."""
    layer, chw = _make_pad(cfg)
    f = _exact_pad(chw, tuple(layer.padding))
    sets, pieces = [], []
    # 30 significant bits: a float32 round trip of the copied entries
    # moves them, so the exact check sees it
    for star, zono, c, G, star_rows, zono_rows in _few_var_inputs(
            chw, seed=3, bits=30):
        sets.append(star if kind == "ImageStar" else zono)
        piece, out_chw = _piece(f, c, G, star_rows if kind == "ImageStar"
                                else zono_rows)
        pieces.append(piece)
    what = f"{layer} on {kind} ({method}), exact image"
    result = reach_one_layer(layer, sets, method, what)
    # The reverse check enumerates the vertices of every returned set; a
    # result on many more variables than the three given would not finish.
    many = [getattr(s, "nVar", s.V.shape[-1]) for s in result
            if getattr(s, "nVar", s.V.shape[-1]) > 6]
    if many:
        pytest.fail(f"{what}: returned sets on {many} predicate variables, "
                    f"the exact check enumerates at most 6")
    _assert_exact_image(pieces, result, what, exact=(method == "exact"),
                        out_chw=out_chw)


def _wide_set(kind, chw, seed=11, extra=10):
    """``(set, points)``: an image set on more predicate variables than
    entries (``extra`` more: the shape a ReLU relaxation leaves), centre in
    [-8, 8] and generators in [-2, 2] (multiples of 1/8), so every entry
    ranges far beyond [-1, 1] over an interval much wider than 2. The
    ImageStar's predicate box is [-1, 3] on every other variable and
    [-1, 1] on the rest, cut by one binding row over three variables; the
    ImageZono's is the cube [-1, 1]. ``points`` are at least 128 member
    points in (C, H, W): predicate corners and quarter-grid points that keep
    the row, mapped through the basis without n2v (exact, dyadic)."""
    C, H, W = chw
    n = C * H * W
    m = n + extra
    rng = np.random.default_rng(seed)
    c = rng.integers(-64, 65, n) / 8.0
    G = rng.integers(-16, 17, (n, m)) / 8.0
    order = hwc_index(C, H, W)
    if kind == "ImageZono":
        lb, ub = -np.ones(m), np.ones(m)
        A, b = np.vstack([np.eye(m), -np.eye(m)]), np.concatenate([ub, -lb])
        s = ImageZono(c[order].reshape(-1, 1), G[order].copy(), H, W, C)
    else:
        lb = -np.ones(m)
        ub = np.where(np.arange(m) % 2 == 0, 3.0, 1.0)
        row = np.zeros(m)
        row[[0, 5, m - 1]] = [1.0, -0.5, 1.0]
        rhs = float(np.sum(np.maximum(row * lb, row * ub))) - 1.0
        A = np.vstack([np.eye(m), -np.eye(m), row])
        b = np.concatenate([ub, -lb, [rhs]])
        V = np.hstack([c[order][:, None], G[order]])
        s = ImageStar(V, A, b.reshape(-1, 1), lb.reshape(-1, 1),
                      ub.reshape(-1, 1), height=H, width=W, num_channels=C)
    points = []
    for attempt in range(100000):
        if len(points) >= 128:
            break
        if attempt % 2:
            a = np.where(rng.integers(0, 2, m) == 1, ub, lb)
        else:
            a = lb + (ub - lb) * rng.integers(0, 5, m) / 4.0
        if np.all(A @ a <= b):
            points.append((c + G @ a).reshape(C, H, W))
    if len(points) < 128:
        pytest.fail("could not draw 128 member points")
    return s, points


@pytest.mark.parametrize("kind,method", [("ImageStar", "exact"),
                                         ("ImageStar", "approx"),
                                         ("ImageZono", "approx")])
def test_pad_of_a_wide_set_with_more_variables_than_entries_holds_every_torch_output(
        kind, method):
    """ZeroPad2d((0, 3, 2, 1)) on a (2, 3, 5) ImageStar with 40 predicate
    variables (a binding row, a predicate box that is not [-1, 1]) or an
    ImageZono with 40 generators, entries far beyond [-1, 1]: the input
    shape that a ReLU relaxation leaves, which ``from_bounds`` never builds.
    torch in float64 on 128 member points, membership by LP on the rows.
    Catches the padded generators flattened in another order than the
    centre or padded on exchanged axes, and predicate bounds rebuilt as
    [-1, 1], which a unit predicate box and data inside [-1, 1] hide."""
    layer = nn.ZeroPad2d((0, 3, 2, 1))
    chw = (2, 3, 5)
    start, points = _wide_set(kind, chw)
    what = f"{layer} on a {kind} with more variables than entries ({method})"
    result = reach_one_layer(layer, [start], method, what)
    assert_covered(result, replay_torch(layer, points, (1,) + chw), what,
                   out_chw=_out_chw(layer, chw))


@pytest.mark.parametrize("cfg,kind,method,variant", [
    ("same-sums", "ImageStar", "exact", "split"),
    ("tuple", "ImageZono", "approx", "split"),
    ("same-sums", "ImageStar", "approx", "row"),
])
def test_pad_inside_a_model_holds_every_torch_output(cfg, kind, method,
                                                     variant):
    """Pad between a channel-mixing 1x1 convolution and Flatten > Linear,
    through ``reach_pytorch_model``. Catches padded rows or a layout that
    only the downstream affine map and the Flatten conversion expose."""
    op, chw = _make_pad(cfg)
    model = _chain(op, chw)
    sets, points = _inputs(kind, variant, chw)
    what = f"conv > {op} > flatten > linear on {kind} ({method})"
    result = reach_model(model, sets, method, what)
    assert_covered(result, replay_torch(model, points, (1,) + chw), what)


def test_pad_after_an_exact_relu_split_holds_every_torch_output():
    """ReLU > ZeroPad2d > Flatten > Linear with the exact method on a box
    with two pixels that straddle zero: the pad receives the four sets of the
    exact split together. Catches a pad that returns the image of only the
    first or only the last of several input sets."""
    op, chw = _make_pad("same-sums")
    model = _chain(op, chw, head=nn.ReLU())
    lo, hi = _two_straddlers(chw)
    what = f"relu > {op} > flatten > linear, exact"
    result = reach_model(model, image_set("ImageStar", lo, hi), "exact", what)
    assert_covered(result, replay_torch(model, samples(lo, hi), (1,) + chw),
                   what)


# --------------------------------------------------------------------------- #
# Constants other than 0, and the modes that copy entries                       #
# --------------------------------------------------------------------------- #
class _PadsAsInput(nn.Module):
    """An OnnxPadDynamic called as the graph calls it, with its pads (ONNX
    order) and its constant as inputs, so that torch can replay it."""

    def __init__(self, pad, pads, value):
        super().__init__()
        self.pad, self.pads, self.value = pad, list(pads), value

    def forward(self, x):
        return self.pad(x, torch.tensor(self.pads), self.value)


def _onnx_dynamic(pads, mode):
    """An OnnxPadDynamic with its pads (ONNX order) stored on the module as
    the graph walk stores them."""
    layer = OnnxPadDynamic(mode=mode)
    layer.pads = list(pads)
    return layer


# id: (build, (left, right, top, bottom), mode, constant, constant of the
# node). Every input is (C, H, W) = (2, 3, 5); the four amounts differ, and
# the amounts reach torch's limits: a reflect amount of the size minus 1
# (top 2, right 4) and a circular amount equal to the size (left 5, top 3).
_MODES = {
    "constant-0.5": (lambda: nn.ConstantPad2d((1, 0, 3, 2), 0.5),
                     (1, 0, 3, 2), "constant", 0.5, None),
    "constant-minus-2.25": (lambda: nn.ConstantPad2d((2, 3, 0, 1), -2.25),
                            (2, 3, 0, 1), "constant", -2.25, None),
    "reflect": (lambda: nn.ReflectionPad2d((1, 4, 2, 0)),
                (1, 4, 2, 0), "reflect", 0, None),
    "replicate": (lambda: nn.ReplicationPad2d((0, 6, 1, 4)),
                  (0, 6, 1, 4), "replicate", 0, None),
    "circular": (lambda: nn.CircularPad2d((5, 2, 3, 1)),
                 (5, 2, 3, 1), "circular", 0, None),
    # the modules load_onnx builds for a Pad of opset 2 to 10; ONNX pads
    # [batch, channel, top, left, batch, channel, bottom, right]
    "onnx-static-reflect": (
        lambda: OnnxPadStatic.create_from_onnx_params(
            onnx_pads=[0, 0, 2, 1, 0, 0, 1, 3], onnx_mode="reflect"),
        (1, 3, 2, 1), "reflect", 0, None),
    "onnx-static-edge": (
        lambda: OnnxPadStatic.create_from_onnx_params(
            onnx_pads=[0, 0, 1, 4, 0, 0, 3, 0], onnx_mode="edge"),
        (4, 0, 1, 3), "replicate", 0, None),
    "onnx-static-constant-0.5": (
        lambda: OnnxPadStatic.create_from_onnx_params(
            onnx_pads=[0, 0, 2, 0, 0, 0, 1, 3], onnx_mode="constant",
            constant_value=0.5),
        (0, 3, 2, 1), "constant", 0.5, None),
    # the module of opset 11 and 13: pads and constant are inputs of the node
    "onnx-dynamic-reflect": (
        lambda: _onnx_dynamic([0, 0, 1, 2, 0, 0, 2, 4], "reflect"),
        (2, 4, 1, 2), "reflect", 0, None),
    "onnx-dynamic-replicate": (
        lambda: _onnx_dynamic([0, 0, 3, 0, 0, 0, 1, 2], "replicate"),
        (0, 2, 3, 1), "replicate", 0, None),
    "onnx-dynamic-constant-0.75": (
        lambda: _onnx_dynamic([0, 0, 1, 2, 0, 0, 2, 0], "constant"),
        (2, 0, 1, 2), "constant", 0.75, 0.75),
}


@pytest.mark.parametrize("kind,method,variant", [
    ("ImageStar", "exact", "split"), ("ImageStar", "approx", "row"),
    ("ImageZono", "approx", "split")])
@pytest.mark.parametrize("cfg", list(_MODES))
def test_pad_with_a_constant_or_a_copy_mode_is_the_exact_image(
        cfg, kind, method, variant):
    """Soundness: a pad with a constant other than 0, or in a mode that
    copies entries (reflect, replicate, circular), through ``reach_layer``,
    must be answered (no refusal is accepted). (1) Two input sets on three
    predicate variables, center and generators dense over every pixel with
    30 significant bits: every vertex of the exact image, computed in
    rationals from the definition of the mode (``_padded``), lies in one
    returned set, and under the exact method every vertex of a returned set
    has a preimage, with no slack. (2) torch in float64 on member points of
    three sets (or of an ImageStar with a binding row), membership by LP on
    the rows. The constant of an OnnxPadDynamic is an input of its node and
    is handed over in ``node.constants['value']``. Catches the constant
    written as 0, the constant written into the generators too, reflect
    computed as replicate, circular computed as reflect, left and right or
    top and bottom exchanged, and a constant or a mode reached as zero
    padding."""
    build, lrtb, mode, value, node_value = _MODES[cfg]
    layer, chw = build(), (2, 3, 5)
    node = (NodeInputs() if node_value is None
            else NodeInputs(constants={"value": node_value}))
    what = f"{cfg} on {kind} ({method})"

    def reach(sets):
        if node_value is None:
            return reach_one_layer(layer, sets, method, what)
        return reach_layer(layer, sets, method, node=node)

    f = _padded(chw, lrtb, mode, value)
    sets, pieces = [], []
    for star, zono, c, G, star_rows, zono_rows in _few_var_inputs(
            chw, seed=3, bits=30):
        sets.append(star if kind == "ImageStar" else zono)
        piece, out_chw = _piece(f, c, G, star_rows if kind == "ImageStar"
                                else zono_rows)
        pieces.append(piece)
    _assert_exact_image(pieces, reach(sets), f"{what}, exact image",
                        exact=(method == "exact"), out_chw=out_chw)

    sets, points = _inputs(kind, variant, chw)
    module = (_PadsAsInput(layer, layer.pads, float(value))
              if isinstance(layer, OnnxPadDynamic) else layer)
    assert_covered(reach(sets), replay_torch(module, points, (1,) + chw),
                   what, out_chw=out_chw)


@pytest.mark.parametrize("build", [
    pytest.param(lambda: nn.ZeroPad2d((1, 0, 2, 1)), id="zero"),
    pytest.param(lambda: nn.ReflectionPad2d((1, 0, 2, 1)), id="reflect")])
def test_pad_of_an_image_zonotope_without_generators_holds_the_torch_output(
        build):
    """Soundness: an ImageZono with no generators is one image, and the
    padded set must hold torch's output on it. Catches a rule that cannot
    reshape an empty generator matrix and crashes where an answer is due."""
    layer, chw = build(), (2, 3, 5)
    lo, _ = pixel_box(*chw)
    start = ImageZono(lo.reshape(-1)[hwc_index(*chw)].reshape(-1, 1),
                      np.zeros((lo.size, 0)), chw[1], chw[2], chw[0])
    what = f"{layer} on an ImageZono without generators"
    result = reach_one_layer(layer, [start], "approx", what)
    assert_covered(result, replay_torch(layer, [lo], (1,) + chw), what,
                   out_chw=_out_chw(layer, chw))


# --------------------------------------------------------------------------- #
# The rounding radius                                                           #
# --------------------------------------------------------------------------- #
def _padded(chw, lrtb, mode, value=0):
    """``f(x) -> (y, (C, Ho, Wo))``: the pad by its definition on a flat
    (C, H, W) list of Fractions, for torch's four modes: output (c, h, w)
    reads input (c, h - top, w - left) where that lies in the image, and
    outside it the entry that ``_source`` names (mirrored without repeating
    the edge, clamped to the edge, wrapped around), or ``value`` for the
    mode 'constant'."""
    C, H, W = chw
    left, right, top, bottom = lrtb
    Ho, Wo = H + top + bottom, W + left + right
    fill = R.frac(value)
    rule = "zeros" if mode == "constant" else mode

    def f(x):
        y = []
        for c in range(C):
            for h in range(Ho):
                for w in range(Wo):
                    sh = _source(h - top, H, rule)
                    sw = _source(w - left, W, rule)
                    y.append(fill if sh is None or sw is None
                             else x[(c * H + sh) * W + sw])
        return y, (C, Ho, Wo)
    return f


def _rounded_input(kind):
    """``(set, exact, chw)``: an image set of (H, W, C) = (3, 4, 2) on one
    predicate variable in [-1, 1], center in [-1, 1] and generator in
    [0.25, 1], mapped entry by entry by the factor 1/3 and the bias 1e8 + 0.1
    on the pixels with h + w even and 0.1 on the others. The map rounds, so
    the set carries a rounding radius, and the checkerboard bias makes the
    radius differ along both spatial axes. ``exact(a)`` is the image of the
    predicate value ``a`` in rationals, flat in (C, H, W) order."""
    H, W, C = 3, 4, 2
    n = H * W * C
    rng = np.random.default_rng(23)
    c = rng.uniform(-1.0, 1.0, n)              # stored (H, W, C) order
    g = rng.uniform(0.25, 1.0, n)
    f = np.full(n, 1.0 / 3.0)
    hh, ww, _ = np.meshgrid(np.arange(H), np.arange(W), np.arange(C),
                            indexing="ij")
    b = np.where((hh + ww) % 2 == 0, 1.0e8 + 0.1, 0.1).reshape(-1)
    if kind == "ImageStar":
        V = np.stack([c, g], axis=1).reshape(H, W, C, 2)
        s = ImageStar(V, np.zeros((0, 1)), np.zeros((0, 1)),
                      np.array([[-1.0]]), np.array([[1.0]])).affine_map(f, b)
    else:
        s = Zono(c.reshape(-1, 1), g.reshape(-1, 1)).affine_map(
            np.diag(f), b).to_image_zono(H, W, C)
    order = hwc_index(C, H, W)

    def exact(a):
        stored = [R.frac(f[i]) * (R.frac(c[i]) + R.frac(g[i]) * a)
                  + R.frac(b[i]) for i in range(n)]
        x = [None] * n
        for k, i in enumerate(order):
            x[i] = stored[k]
        return x
    return s, exact, (C, H, W)


@pytest.mark.parametrize("kind,method", [("ImageStar", "exact"),
                                         ("ImageStar", "approx"),
                                         ("ImageZono", "approx")])
@pytest.mark.parametrize("build,mode", [
    pytest.param(lambda: nn.ZeroPad2d((2, 1, 1, 3)), "constant", id="zero"),
    pytest.param(lambda: nn.ReflectionPad2d((1, 2, 2, 0)), "reflect",
                 id="reflect"),
    pytest.param(lambda: nn.ReplicationPad2d((0, 2, 1, 3)), "replicate",
                 id="replicate"),
    pytest.param(lambda: nn.CircularPad2d((3, 2, 0, 1)), "circular",
                 id="circular"),
])
def test_pad_holds_the_exact_image_of_a_set_with_a_rounding_radius(
        build, mode, kind, method):
    """Soundness: the input set carries a rounding radius (an entrywise map
    that rounds), and every exact corner value of every entry, in
    rationals, must lie in ``bounds()`` of the result at its padded place,
    with no slack. ``bounds()`` is widened by the result's radius, so this
    reads the radius. Catches a pad that drops the radius of its input
    (zero padding with today's arrays and the radius 0), a radius padded
    with top and bottom or left and right exchanged, a radius placed in a
    corner of the frame, and, in the modes that copy entries (reflect,
    replicate, circular), a copied entry that does not carry the radius of
    the entry it copies."""
    layer = build()
    start, exact, chw = _rounded_input(kind)
    assert np.max(start.rounding_radius) > 0
    what = f"{layer} on a {kind} with a rounding radius ({method})"
    result = reach_one_layer(layer, [start], method, what)
    f = _padded(chw, tuple(layer.padding), mode)
    boxes = [tuple(np.ravel(v) for v in s.bounds()) for s in result]
    outside, total = 0, 0
    for a in (R.frac(-1), R.frac(1)):
        y, out_chw = f(exact(a))
        stored = [y[i] for i in hwc_index(*out_chw)]
        total += len(stored)
        outside += min(sum(1 for v, lo, hi in zip(stored, lb, ub)
                           if not R.frac(lo) <= v <= R.frac(hi))
                       for lb, ub in boxes)
    assert outside == 0, (f"{what}: {outside} of {total} exact corner values "
                          f"lie outside bounds() of the result")


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_pad_of_a_set_whose_radius_varies_by_column_holds_the_exact_image(
        kind):
    """Soundness test: an image star, or an image zonotope, of height 2,
    width 3 and one channel on one variable in [-1, 1], mapped entry by
    entry by the factor 1/3 and the bias 1e8 + 0.1 on the first column and
    0.1 on the others, so that its rounding radius is large in the first
    column and small elsewhere. Through ZeroPad2d((1, 2, 0, 3)), the exact
    image of each end of the interval, in rationals, must be a member of a
    returned set widened by its radius (exact membership, no slack). Catches
    a rule reading the radius of its input with height and width exchanged:
    the second pixel of the first column then carries the small radius of a
    pixel of the second column, and the exact image escapes."""
    H, W, C = 2, 3, 1
    n = H * W * C
    rng = np.random.default_rng(23)
    c = rng.uniform(-1.0, 1.0, n)              # stored (H, W, C) order
    g = rng.uniform(0.25, 1.0, n)
    f = np.full(n, 1.0 / 3.0)
    _, ww, _ = np.meshgrid(np.arange(H), np.arange(W), np.arange(C),
                           indexing="ij")
    b = np.where(ww == 0, 1.0e8 + 0.1, 0.1).reshape(-1)
    if kind == "ImageStar":
        V = np.stack([c, g], axis=1).reshape(H, W, C, 2)
        start = ImageStar(
            V, np.zeros((0, 1)), np.zeros((0, 1)), np.array([[-1.0]]),
            np.array([[1.0]])).affine_map(f, b)
    else:
        start = Zono(c.reshape(-1, 1), g.reshape(-1, 1)).affine_map(
            np.diag(f), b).to_image_zono(H, W, C)
    radius = start.rounding_radius
    assert radius[:, 0].min() > radius[:, 1:].max(), (
        "the input must carry a larger radius in the first column")
    layer = nn.ZeroPad2d((1, 2, 0, 3))
    what = f"{layer} on an {kind} whose radius differs between columns"
    result = reach_one_layer(layer, [start], "exact", what)
    pad = _padded((C, H, W), tuple(layer.padding), "constant")
    order = hwc_index(C, H, W)
    members = [R.Membership(R.star(s)) for s in result]
    escaped = []
    for a in (R.frac(-1), R.frac(1)):
        x = [None] * n
        for k, i in enumerate(order):
            x[i] = (R.frac(f[k]) * (R.frac(c[k]) + R.frac(g[k]) * a)
                    + R.frac(b[k]))
        y, out_chw = pad(x)
        stored = [y[i] for i in hwc_index(*out_chw)]
        if not any(member(stored) for member in members):
            escaped.append(a)
    assert not escaped, (f"{what}: the exact image at the predicate values "
                         f"{[str(a) for a in escaped]} is in no returned set "
                         f"widened by its radius")


# --------------------------------------------------------------------------- #
# Pad layers n2v does not reach as zero padding: refused, or sound            #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("build", [
    pytest.param(lambda: nn.ConstantPad2d((1, 0, 2, 1), 0.5),
                 id="constant-0.5"),
    pytest.param(lambda: nn.ConstantPad2d((0, 2, 1, 0), -2.0),
                 id="constant-minus-2"),
    pytest.param(lambda: nn.ReflectionPad2d((1, 2, 2, 0)), id="reflect"),
    pytest.param(lambda: nn.ReplicationPad2d((0, 2, 1, 3)), id="replicate"),
    pytest.param(lambda: nn.CircularPad2d((1, 2, 0, 1)), id="circular"),
    pytest.param(lambda: nn.ZeroPad2d((-1, 0, 1, 2)), id="negative"),
    # the module the converter builds for a Pad of opset 2 to 10 (and, with
    # -inf, in front of an asymmetrically padded MaxPool), built directly
    # because the converter loses a non-zero constant (marked below)
    pytest.param(lambda: OnnxPadStatic(pads=[0, 3, 2, 1], mode="constant",
                                       constant_value=0.5),
                 id="onnx-static-constant-0.5"),
])
def test_pad_that_is_not_zero_padding_refuses_or_is_sound(build, kind):
    """A pad with a non-zero constant, a border-copying mode, or a negative
    amount (torch crops): the reach must refuse (NotImplementedError) or
    answer with sets that hold every torch output. Catches a constant value
    or a mode that is not passed to the zero-padding check (of a torch
    ConstantPad2d or of an OnnxPadStatic), so the layer is reached as zero
    padding, and a negative amount read as 0."""
    layer = build()
    chw = (2, 3, 5)
    lo, hi = pixel_box(*chw, seed=1)
    what = f"{layer} on {kind}"
    try:
        result = reach_one_layer(layer, [image_set(kind, lo, hi)], "approx",
                                 what)
    except NotImplementedError:
        return
    assert_covered(result, replay_torch(layer, samples(lo, hi), (1,) + chw),
                   what, out_chw=_out_chw(layer, chw))


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("value,must_answer", [(0.1, False), (0.5, True)],
                         ids=["constant-0.1", "constant-0.5"])
def test_constant_pad_in_a_float32_network_refuses_or_holds_the_float32_output(
        kind, value, must_answer):
    """Soundness test. `nn.ConstantPad2d(1, value)` on a float32 image writes
    the float32 rounding of its constant in the frame: 0.10000000149011612
    for 0.1, and 0.5 for 0.5. On a point image of float32 numbers the reach
    must refuse with `UnsupportedError` or return a set that holds torch's
    float32 output exactly (membership in rationals, no slack), and for 0.5,
    which float32 holds, it must answer. Catches a rule that writes the
    layer's Python constant where the network writes another number."""
    C, H, W = 1, 2, 2
    x = np.array([0.25, -0.5, 0.75, 1.5]).reshape(C, H, W)
    layer = nn.ConstantPad2d(1, value)
    y = layer(torch.tensor(x[None], dtype=torch.float32))
    out_chw = tuple(y.shape[1:])
    y = y.double().numpy().reshape(-1)
    what = f"{layer} on a float32 point {kind}"
    try:
        result = reach_one_layer(layer, [image_set(kind, x, x)], "exact",
                                 what)
    except UnsupportedError:
        assert not must_answer, (
            f"{what}: refused, although float32 holds the constant")
        return
    stored = [R.frac(y[i]) for i in hwc_index(*out_chw)]
    assert any(R.Membership(R.star(s))(stored) for s in result), (
        f"{what}: torch's float32 output, with {float(y[0])!r} in the frame, "
        f"is in none of the {len(result)} returned sets")


# --------------------------------------------------------------------------- #
# ONNX Pad: OnnxPadDynamic (opset 11 and 13) and OnnxPadStatic (opset 10)       #
# --------------------------------------------------------------------------- #
# ONNX order of a pads vector, all begins then all ends:
# [batch, channel, top, left, batch, channel, bottom, right].
# top 2, left 0, bottom 1, right 3: all four differ and top + bottom equals
# left + right, so heights and widths read exchanged keep the output shape.
_ONNX_PADS = [0, 0, 2, 0, 0, 0, 1, 3]


def _onnx_pad_chain(tmp_path, name, opset, pads, mode=None, value=None,
                    value_from_input=False, chw=(2, 3, 5)):
    """X -> Conv 1x1 -> Pad -> Conv 1x1 -> Y with dyadic float32 weights.
    From opset 11 the pads (and the value, when given) are inputs, before
    that attributes. ``mode=None`` leaves the mode attribute out (its
    default is 'constant'); ``value_from_input`` gives the constant as the
    scalar ReduceMean(X), which depends on the input. Returns ``(path, chw,
    out_chw)``; the output shape is the definition of the pad."""
    rng = np.random.default_rng(7)
    C, H, W = chw
    C2 = C + pads[1] + pads[5]
    out_chw = (2, H + pads[2] + pads[6], W + pads[3] + pads[7])
    f32 = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    inits = {"a_w": f32(_distinct(rng, (C, C, 1, 1))),
             "a_b": f32(_distinct(rng, (C,))),
             "z_w": f32(_distinct(rng, (2, C2, 1, 1))),
             "z_b": f32(_distinct(rng, (2,)))}
    attrs = {} if mode is None else {"mode": mode}
    nodes = []
    if opset >= 11:
        inputs = ["T0", "pads"]
        inits["pads"] = np.asarray(pads, dtype=np.int64)
        if value is not None:
            inputs.append("value")
            inits["value"] = f32(value)
        elif value_from_input:
            inputs.append("value")
            nodes.append(helper.make_node("ReduceMean", ["X"], ["value"],
                                          keepdims=0))
        pad = helper.make_node("Pad", inputs, ["T1"], **attrs)
    else:
        if value is not None:
            attrs["value"] = float(value)
        pad = helper.make_node("Pad", ["T0"], ["T1"], pads=pads, **attrs)
    nodes += [helper.make_node("Conv", ["X", "a_w", "a_b"], ["T0"]), pad,
              helper.make_node("Conv", ["T1", "z_w", "z_b"], ["Y"])]
    path = save_onnx(tmp_path, nodes, [1, C, H, W], [1, *out_chw], inits,
                     name=name, opset=opset)
    return path, chw, out_chw


def _onnx_inputs(kind, method, chw, seed=8):
    lo, hi = pixel_box(*chw, seed=seed)
    if kind == "ImageStar" and method == "approx":
        star, points = constrained_image_star(lo, hi, seed=seed)
        return star, points
    return image_set(kind, lo, hi), samples(lo, hi)


@pytest.mark.parametrize("opset,value,kind,method", [
    # OnnxPadDynamic, the constant input left out
    (13, None, "ImageStar", "exact"),
    (11, None, "ImageZono", "approx"),
    # OnnxPadDynamic, the constant 0 given as an input and checked
    (13, 0.0, "ImageStar", "exact"),
    (13, 0.0, "ImageStar", "approx"),
    (13, 0.0, "ImageZono", "approx"),
    # OnnxPadStatic, the attribute 'value' left out, or given as 0
    (10, None, "ImageZono", "approx"),
    (10, 0.0, "ImageStar", "exact"),
    (10, 0.0, "ImageZono", "approx"),
])
def test_onnx_pad_holds_every_onnxruntime_output(tmp_path, opset, value, kind,
                                                 method):
    """An ONNX Pad with top 2, left 0, bottom 1, right 3 and its mode
    attribute left out (default 'constant') between two 1x1 Convs, loaded
    with ``load_onnx`` (OnnxPadDynamic from opset 11, OnnxPadStatic before),
    replayed on onnxruntime. Catches the resolved pads read with the height
    and width entries exchanged or in the wrong order, an image placed at
    the wrong offset in the padded frame, a zero constant refused, and a
    padded ImageZono stored with its height and width exchanged (the Conv
    after the pad reads them)."""
    path, chw, out_chw = _onnx_pad_chain(
        tmp_path, f"pad{opset}", opset, _ONNX_PADS, value=value)
    start, points = _onnx_inputs(kind, method, chw)
    what = f"ONNX Pad opset {opset} value {value} on {kind} ({method})"
    result = reach_model(load_onnx(path), start, method, what)
    assert_covered(result, replay_onnx(path, points, [1, *chw]), what,
                   out_chw=out_chw)


_PAD_VALUE_ATTRIBUTE_LOST = known_bug(
    12, "an ONNX Pad of opset 2 to 10 keeps its constant in the attribute "
        "'value', which the onnx2torch converter does not read (it reads "
        "'constant_value'), so the loaded module pads with 0 and n2v reaches "
        "zero padding: every output at a padded position lies outside")


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
@pytest.mark.parametrize("case", [
    pytest.param(dict(opset=13, mode="edge"), id="opset13-edge"),
    pytest.param(dict(opset=13, mode="reflect"), id="opset13-reflect"),
    pytest.param(dict(opset=10, mode="edge"), id="opset10-edge"),
    pytest.param(dict(opset=10, mode="reflect"), id="opset10-reflect"),
    pytest.param(dict(opset=13, value=0.5), id="opset13-value-0.5"),
    pytest.param(dict(opset=10, value=0.5), id="opset10-value-0.5",
                 marks=_PAD_VALUE_ATTRIBUTE_LOST),
    pytest.param(dict(opset=13, value_from_input=True),
                 id="opset13-value-from-input"),
    pytest.param(dict(opset=13, pads=[0, 1, 0, 0, 0, 0, 0, 0]),
                 id="opset13-channel-pad"),
    pytest.param(dict(opset=10, pads=[0, 1, 0, 0, 0, 0, 0, 0]),
                 id="opset10-channel-pad"),
    pytest.param(dict(opset=13, pads=[0, 0, 1, -1, 0, 0, 0, 2]),
                 id="opset13-negative"),
])
def test_onnx_pad_that_is_not_zero_padding_refuses_or_is_sound(tmp_path, case,
                                                               kind):
    """An ONNX Pad in edge or reflect mode, with a non-zero constant, with a
    constant computed from the input (ReduceMean of X), padding the channel
    axis, or with a negative amount (onnxruntime crops): the reach must
    refuse (NotImplementedError) or answer with sets that hold every
    onnxruntime output. The same loaded model is reached twice: the graph
    walk stores the pads on the module at the first visit, so a check made
    only then is skipped by the second reach. Catches a mode check that
    compares against the ONNX spelling while the loaded module stores
    torch's ('replicate'), a mode or a value not passed to the check, a
    value input that is not checked or is checked at the first reach only,
    a constant that cannot be resolved taken as 0, and a channel pad or a
    crop reached as something else."""
    opset = case["opset"]
    pads = case.get("pads", _ONNX_PADS)
    path, chw, out_chw = _onnx_pad_chain(
        tmp_path, "padx", opset, pads, mode=case.get("mode", "constant"),
        value=case.get("value"),
        value_from_input=case.get("value_from_input", False))
    lo, hi = pixel_box(*chw, seed=9)
    model = load_onnx(path)
    for visit in (1, 2):
        what = f"ONNX Pad {case} on {kind}, reach {visit} of one model"
        try:
            result = reach_model(model, image_set(kind, lo, hi), "approx",
                                 what)
        except NotImplementedError:
            continue
        assert_covered(result, replay_onnx(path, samples(lo, hi), [1, *chw]),
                       what, out_chw=out_chw)


# --------------------------------------------------------------------------- #
# Refusals                                                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", [
    "Star", "Zono", "Box", "Hexatope", "Octatope"])
def test_pad_on_a_flat_set_is_refused(kind):
    """A flat set carries no height, width or channel count, so no rule pads
    it: ``reach_layer`` must refuse (NotImplementedError), never answer.
    Catches a lane that passes the pad through as the identity and a kernel
    that skips a set it cannot pad (an empty result)."""
    lo, hi = flat_box(30)
    method = "exact" if kind == "Star" else "approx"
    with pytest.raises(NotImplementedError):
        reach_layer(nn.ZeroPad2d((0, 3, 2, 1)), [flat_set(kind, lo, hi)],
                    method)


@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_onnx_pad_whose_pads_were_not_resolved_is_refused(kind):
    """An OnnxPadDynamic whose pads input was never resolved from the graph
    (a direct ``reach_layer`` call) has no pad amounts: the reach must
    refuse, never pad by zero amounts."""
    lo, hi = pixel_box(2, 3, 5)
    with pytest.raises(NotImplementedError):
        reach_layer(OnnxPadDynamic(mode="constant"),
                    [image_set(kind, lo, hi)], "approx")


class _DoubledPad(nn.ZeroPad2d):
    """A ZeroPad2d subclass whose forward is not the stock one: twice the
    padded image."""

    def forward(self, x):
        return 2.0 * super().forward(x)


class _NamedPad(nn.ZeroPad2d):
    """A ZeroPad2d subclass that keeps the stock forward (a user's own name
    for the layer)."""


@pytest.mark.parametrize("subclass", [
    pytest.param(_DoubledPad, id="own-forward"),
    pytest.param(_NamedPad, id="stock-forward")])
@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_pad_subclass_refuses_or_holds_every_torch_output(kind, subclass):
    """A ZeroPad2d subclass handed to ``reach_layer`` on a (2, 3, 5) pixel
    box: the reach must refuse it (``NotImplementedError``) or hold every
    output of the subclass's own forward (torch in float64 on 128 corners
    and grid points, membership by LP on the rows). Catches a subclass
    answered by the stock rule whatever its forward computes; the subclass
    with the stock forward is the passing neighbour of the one with its own
    forward."""
    layer = subclass((0, 3, 2, 1))
    chw = (2, 3, 5)
    lo, hi = pixel_box(*chw, seed=26)
    what = f"{subclass.__name__} on {kind}"
    try:
        result = reach_one_layer(layer, [image_set(kind, lo, hi)], "approx",
                                 what)
    except NotImplementedError:
        return
    assert_covered(result, replay_torch(layer, samples(lo, hi), (1,) + chw),
                   what, out_chw=_out_chw(layer, chw))


@pytest.mark.parametrize("first,second", [
    ("ImageStar", "ImageZono"),
    ("ImageZono", "ImageStar")])
def test_pad_on_a_list_of_mixed_set_types_refuses_or_is_sound(first, second):
    """An ImageStar and an ImageZono in one ``reach_layer`` call (only a
    direct call can build such a list). The call must refuse it
    (``ValueError`` for an input it cannot read, ``NotImplementedError`` for
    an unsupported combination), or answer with sets that hold the outputs
    of both. Catches a kernel that skips a set of the wrong type. The
    passing neighbours are the several-set items of
    ``test_pad_layer_holds_every_torch_output`` on the same layer
    (``[tuple-ImageStar-exact-split]``, ``[tuple-ImageZono-approx-split]``)."""
    layer, chw = _make_pad("tuple")
    lo, hi = pixel_box(*chw)
    try:
        result = reach_layer(layer, [image_set(first, lo, hi),
                                     image_set(second, lo + 4, hi + 4)],
                             "approx")
    except (ValueError, NotImplementedError):
        return
    points = samples(lo, hi, 32) + samples(lo + 4, hi + 4, 32)
    assert_covered(result, replay_torch(layer, points, (1,) + chw),
                   f"{layer} on a mixed list", out_chw=_out_chw(layer, chw))
