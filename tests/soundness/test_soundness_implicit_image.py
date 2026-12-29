"""Soundness and precision of the image layers on an ImplicitStar: convolutions,
pooling, batch normalization, padding and nearest upsampling
(`n2v/reachability/layers/_implicit_image.py`).

The oracle is the layer itself on exact numbers. The weights are multiples of
1/8 and so are the inputs, so torch's float64 output has no rounding, and
linear functions of the pair (x, y) must keep their bounds. A linear layer is
its matrix, which the answers to the unit vectors give, so there the bounds must
also be the exact ends of the function over the box, up to rounding. The maps
themselves are compared with fractions, for weights of very different sizes.
"""

from __future__ import annotations

import copy
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.errors import ModelError, UnsupportedError
from n2v.reachability.registry import RULES, layer_word
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import ImplicitStar
from n2v.sets.structured_maps import ConvMap
from n2v.utils.model_loader import load_onnx
from n2v.utils.ns_certificate import _gamma
from tests.soundness.test_soundness_band import MP

BAND = RuleOptions(smooth_method='band')


def _fractions(M):
    return np.vectorize(Fraction, otypes=[object])(np.asarray(M, dtype=np.float64))


def _eighths(shape, seed, most=16):
    return np.random.default_rng(seed).integers(-most, most + 1, shape) / 8.0


def _with_eighths(layer, seed=0):
    """The layer in float64 whose weights are multiples of 1/8, none of them 0."""
    layer = layer.double().eval()
    with torch.no_grad():
        for k, parameter in enumerate(layer.parameters()):
            values = _eighths(tuple(parameter.shape), seed + k)
            parameter.copy_(torch.from_numpy(np.where(values == 0.0, 0.125, values)))
    return layer


# --------------------------------------------------------------------------- #
# The map of a convolution                                                      #
# --------------------------------------------------------------------------- #
# in channels, out channels, groups, kernel, stride, padding, dilation, height, width
_GEOMETRIES = [
    (1, 1, 1, (1, 1), (1, 1), (0, 0), (1, 1), 2, 3),
    (2, 3, 1, (3, 3), (1, 1), (1, 1), (1, 1), 4, 5),
    (2, 3, 1, (3, 2), (2, 1), (1, 0), (1, 1), 5, 4),
    (2, 2, 1, (2, 2), (3, 3), (0, 0), (1, 1), 7, 6),       # rows and columns that no window reads
    (4, 2, 2, (3, 3), (2, 2), (1, 1), (1, 1), 6, 5),
    (3, 6, 3, (3, 1), (1, 2), (2, 0), (2, 1), 5, 5),
    (2, 1, 1, (2, 3), (1, 2), (0, 2), (3, 2), 5, 6),
]


def _conv_matrix(weight, image, stride, padding, dilation, groups):
    """The matrix of a convolution by its definition, a sum over the kernel, as fractions."""
    C, H, W = image
    out, per_group, kh, kw = weight.shape
    rows = (H + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    columns = (W + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    M = np.full((out, rows, columns, C, H, W), Fraction(0), dtype=object)
    for o in range(out):
        first = o // (out // groups) * per_group
        for r, c, i, j, k in np.ndindex(rows, columns, per_group, kh, kw):
            y, x = r * stride[0] - padding[0] + j * dilation[0], c * stride[1] - padding[1] + k * dilation[1]
            if 0 <= y < H and 0 <= x < W:
                M[o, r, c, first + i, y, x] += Fraction(float(weight[o, i, j, k]))
    return M.reshape(out * rows * columns, C * H * W)


@pytest.mark.parametrize("images", [1, 2])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("geometry", _GEOMETRIES)
def test_the_map_is_the_convolution_up_to_the_stated_rounding(geometry, transposed, images):
    """dense() is the matrix of the definition, back(G) is G W and absolute(v)
    is |W| v, with an error of at most gamma(terms) of the sizes."""
    C, out, groups, kernel, stride, padding, dilation, H, W = geometry
    rng = np.random.default_rng(3)
    weight = rng.normal(size=(out, C // groups) + kernel) * 10.0 ** rng.integers(-4, 5, (out, C // groups) + kernel)
    map_ = ConvMap(weight, (C, H, W), stride, padding, dilation, groups, images)
    exact = _conv_matrix(weight, (C, H, W), stride, padding, dilation, groups)
    if transposed:
        map_, exact = map_.transposed(), exact.T
    exact = np.block([[exact if i == k else np.full(exact.shape, Fraction(0), dtype=object)
                       for k in range(images)] for i in range(images)])
    assert map_.shape == exact.shape
    assert np.array_equal(_fractions(map_.dense()), exact)
    G = rng.normal(size=(3, map_.shape[0])) * 10.0 ** rng.integers(-5, 6, (3, map_.shape[0]))
    v = np.abs(rng.normal(size=map_.shape[1])) * 10.0 ** rng.integers(-5, 6, map_.shape[1])
    back, size, g, x = map_.back(G), map_.absolute(v), _fractions(G), _fractions(v)
    assert back.shape == (3, map_.shape[1]) and size.shape == (map_.shape[0],)
    room = Fraction(float(_gamma(map_.back_terms)))
    assert np.all(abs(_fractions(back) - g @ exact) <= room * (abs(g) @ abs(exact)))
    room = Fraction(float(_gamma(map_.forward_terms)))
    assert np.all(abs(_fractions(size) - abs(exact) @ x) <= room * (abs(exact) @ x))


@pytest.mark.parametrize("geometry", _GEOMETRIES)
def test_the_terms_are_at_least_those_of_the_longest_sum(geometry):
    """The rounding grows with the length of a sum, so a count that is too small is unsound."""
    C, out, groups, kernel, stride, padding, dilation, H, W = geometry
    map_ = ConvMap(np.ones((out, C // groups) + kernel), (C, H, W), stride, padding, dilation, groups)
    used = map_.dense() != 0.0
    assert map_.back_terms > used.sum(0).max() and map_.forward_terms > used.sum(1).max()
    other = map_.transposed()
    assert (other.back_terms, other.forward_terms) == (map_.forward_terms, map_.back_terms)


def test_a_map_of_a_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="channels"):
        ConvMap(np.ones((2, 3, 1, 1)), (2, 4, 4), (1, 1), (0, 0), (1, 1), 1)
    with pytest.raises(ValueError, match="kernel"):
        ConvMap(np.ones((1, 1, 5, 5)), (1, 3, 3), (1, 1), (0, 0), (1, 1), 1)


# --------------------------------------------------------------------------- #
# The layers                                                                    #
# --------------------------------------------------------------------------- #
def _normalization(affine):
    """A batch normalization with exact scales: the variance plus eps is 1/4 or 4."""
    layer = nn.BatchNorm2d(2, eps=0.125, affine=affine).double().eval()
    layer.running_mean.copy_(torch.tensor([0.5, -1.25]))
    layer.running_var.copy_(torch.tensor([0.125, 3.875]))
    return _with_eighths(layer) if affine else layer


# The layer and the shape of its input. Every one of them is linear.
_LINEAR = {
    "conv": (nn.Conv2d(2, 3, 3, padding=1), (1, 2, 4, 4)),
    "conv, no bias": (nn.Conv2d(2, 3, 2, bias=False), (1, 2, 3, 4)),
    "conv, stride": (nn.Conv2d(2, 3, (3, 2), stride=(2, 3), padding=(1, 0)), (1, 2, 5, 6)),
    "conv, dilation": (nn.Conv2d(1, 2, 2, dilation=(2, 3), padding=1), (1, 1, 4, 5)),
    "conv, groups": (nn.Conv2d(4, 2, 3, padding=1, groups=2), (1, 4, 3, 3)),
    "conv, same": (nn.Conv2d(2, 2, (2, 4), padding='same'), (1, 2, 3, 5)),
    "conv, reflect": (nn.Conv2d(2, 2, 3, padding=(1, 2), padding_mode='reflect'), (1, 2, 3, 4)),
    "conv, replicate": (nn.Conv2d(2, 2, 3, padding=2, padding_mode='replicate'), (1, 2, 3, 3)),
    "conv, circular": (nn.Conv2d(1, 2, 3, padding=1, padding_mode='circular'), (1, 1, 3, 3)),
    "conv, two images": (nn.Conv2d(2, 3, 2), (2, 2, 3, 3)),
    "conv, no batch axis": (nn.Conv2d(2, 3, 2), (2, 3, 3)),
    "conv 1d": (nn.Conv1d(2, 3, 3, stride=2, padding=1), (1, 2, 7)),
    "conv 1d, circular": (nn.Conv1d(2, 2, 3, padding=1, padding_mode='circular'), (1, 2, 4)),
    "transposed": (nn.ConvTranspose2d(3, 2, 3, stride=2, padding=1, output_padding=1), (1, 3, 3, 2)),
    "transposed, groups": (nn.ConvTranspose2d(4, 2, 2, stride=(1, 2), groups=2, bias=False), (1, 4, 3, 3)),
    "transposed, dilation": (nn.ConvTranspose2d(1, 2, 2, dilation=3, output_padding=2), (1, 1, 3, 3)),
    "average": (nn.AvgPool2d(2), (1, 2, 4, 5)),
    "average, padding": (nn.AvgPool2d(3, stride=2, padding=1), (1, 2, 5, 4)),
    "average, padding not counted": (nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False), (1, 2, 5, 4)),
    "average, divisor": (nn.AvgPool2d(2, divisor_override=3), (1, 1, 4, 4)),
    "average, ceil": (nn.AvgPool2d(2, stride=2, ceil_mode=True, count_include_pad=False), (1, 2, 5, 3)),
    "average, ceil, divisor": (nn.AvgPool2d(2, ceil_mode=True, divisor_override=3), (1, 2, 5, 3)),
    "global average": (nn.AdaptiveAvgPool2d(1), (1, 3, 3, 5)),
    "adaptive average": (nn.AdaptiveAvgPool2d((2, 1)), (1, 2, 4, 3)),
    "normalization": (_normalization(True), (1, 2, 3, 2)),
    "normalization, no weight": (_normalization(False), (1, 2, 3, 2)),
    "padding": (nn.ConstantPad2d((1, 0, 2, 1), 0.75), (1, 2, 2, 3)),
    "padding, reflect": (nn.ReflectionPad2d((1, 2, 1, 0)), (1, 2, 3, 3)),
    "padding, replicate": (nn.ReplicationPad2d(2), (1, 1, 2, 3)),
    "upsampling": (nn.Upsample(scale_factor=(2, 3), mode='nearest'), (1, 2, 2, 3)),
}
_WITH_WEIGHTS = (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)


def _rule(layer):
    word = layer_word(layer)
    return next(rule for (w, set_class, _), rule in RULES.items() if w == word and set_class is ImplicitStar)


def _apply(layer, x, shape):
    """The layer on rows x of flat inputs, each a tensor of the shape."""
    with torch.no_grad():
        return np.stack([layer(torch.from_numpy(np.array(row).reshape(shape))).numpy().ravel() for row in x])


def _reached(layer, shape, half, seed=0):
    """A box of eighths, and the image under the rule of the layer."""
    center = _eighths(int(np.prod(shape)), seed)
    box = ImplicitStar.from_box(center - half, center + half)
    (out,) = _rule(layer)(layer, [box], NodeInputs(shapes=(shape,)), BAND)
    return box, out, center


def _points(center, half, seed=1):
    """The middle, corners, and points between, all of them multiples of 1/64 for a half width of 1/8 or 1."""
    rng = np.random.default_rng(seed)
    steps = np.vstack([np.zeros((1, center.size)), rng.choice([-1.0, 1.0], (12, center.size)),
                       rng.integers(-8, 9, (12, center.size)) / 8.0])
    return center + half * steps


@pytest.mark.filterwarnings("ignore:Using padding='same'")
@pytest.mark.parametrize("half", [0.0, 0.125, 1.0])
@pytest.mark.parametrize("name", list(_LINEAR))
def test_a_linear_layer_is_exact(name, half):
    """The bounds of functions of x and y hold their values at points of the box,
    and are the least and the largest value of the function, up to rounding."""
    layer, shape = _LINEAR[name]
    if isinstance(layer, _WITH_WEIGHTS):
        layer = _with_eighths(layer)
    layer = layer.double().eval()
    box, out, center = _reached(layer, shape, half)
    zero = _apply(layer, np.zeros((1, center.size)), shape)[0]
    M = (_apply(layer, np.eye(center.size), shape) - zero).T
    assert out.dim == M.shape[0]
    C = np.vstack([np.eye(center.size + out.dim),
                   np.random.default_rng(0).integers(-8, 9, (20, center.size + out.dim)) / 8.0])
    low, high = ImplicitStar.stacked([box, out]).function_bounds(C)
    x = _points(center, half)
    values = np.hstack([x, _apply(layer, x, shape)]) @ C.T
    slack = 1e-13 * (1.0 + np.abs(values).max())
    assert np.all(low <= values + slack) and np.all(values <= high + slack)
    joint = C[:, :center.size] + C[:, center.size:] @ M
    middle, reach = joint @ center + C[:, center.size:] @ zero, half * np.abs(joint).sum(1)
    assert np.allclose(low, middle - reach, rtol=0, atol=1e-11)
    assert np.allclose(high, middle + reach, rtol=0, atol=1e-11)


@pytest.mark.parametrize("name", ["conv", "conv, stride", "conv, reflect", "transposed", "average, padding",
                                  "average, padding not counted", "average, ceil, divisor", "global average"])
def test_a_point_and_its_image_with_every_digit(name):
    """For a box that is one point nothing but rounding is left, and the exact
    image must lie inside: with weights that are not eighths, as fractions."""
    layer, shape = _LINEAR[name]
    layer = layer.double().eval()
    if isinstance(layer, _WITH_WEIGHTS):
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(_eighths(tuple(layer.weight.shape), 5)) / 3.0)
            layer.bias.copy_(torch.from_numpy(_eighths(tuple(layer.bias.shape), 6)) / 7.0)
    n = int(np.prod(shape))
    x = np.random.default_rng(2).normal(size=n) * 10.0 ** np.random.default_rng(3).integers(-3, 6, n)
    (out,) = _rule(layer)(layer, [ImplicitStar.from_box(x, x)], NodeInputs(shapes=(shape,)), BAND)
    low, high = out.ranges()
    zero = _apply(layer, np.zeros((1, n)), shape)[0]
    if isinstance(layer, nn.Conv2d) and layer.padding_mode != 'zeros':
        # A unit vector may meet several weights, whose sum is rounded: thirds of eighths, as fractions.
        index = torch.arange(n, dtype=torch.float64).reshape(shape)
        read = nn.functional.pad(index, layer._reversed_padding_repeated_twice, mode=layer.padding_mode).numpy()[0]
        C, H, W = read.shape
        M = _conv_matrix(layer.weight.detach().numpy(), (C, H, W), layer.stride, (0, 0), layer.dilation, layer.groups)
        y = M @ _fractions(x[read.astype(int)].ravel())
    else:
        unit = np.stack([_apply(_no_bias(layer), row[None], shape)[0] for row in np.eye(n)], axis=1)
        if not isinstance(layer, _WITH_WEIGHTS):         # 1 / d of an average, whose float is not exact
            M = np.vectorize(lambda w: Fraction(float(w)).limit_denominator(1000), otypes=[object])(unit)
        else:
            M = _fractions(unit)
        y = M @ _fractions(x)
    y = y + _fractions(zero)
    assert all(Fraction(a) <= v <= Fraction(b) for a, v, b in zip(low, y, high))
    assert np.all(high - low <= 1e-11 * np.abs(x).max())


def test_the_divisors_that_differ_carry_their_rounding():
    """1 / 6 and 1 / 9 are no floats, and the set knows how far the stored factors are from them."""
    layer = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)
    (out,) = _rule(layer)(layer, [ImplicitStar.from_box(np.ones(25), np.ones(25))],
                          NodeInputs(shapes=((1, 1, 5, 5),)), BAND)
    entries = np.outer([2, 3, 2], [2, 3, 2]).ravel()
    lost = [abs(Fraction(1, int(n)) - Fraction(1.0 / n)) * int(n) for n in entries]
    assert any(lost) and all(Fraction(float(e)) >= v for e, v in zip(out._step.error, lost))


def _no_bias(layer):
    """The layer without its bias."""
    if getattr(layer, 'bias', None) is None:
        return layer
    layer = copy.deepcopy(layer)
    with torch.no_grad():
        layer.bias.zero_()
    return layer


@pytest.mark.parametrize("half", [0.0, 0.25])
def test_a_normalization_whose_scale_is_not_a_float(half):
    """gamma / sqrt(var + eps) is irrational: the image by 60 digits lies in the bounds."""
    layer = nn.BatchNorm2d(2, eps=1e-5).double().eval()
    with torch.no_grad():
        for values, target in (([0.3, -0.7], layer.running_mean), ([2.0, 0.013], layer.running_var),
                               ([1.7, -0.9], layer.weight), ([0.1, 0.2], layer.bias)):
            target.copy_(torch.tensor(values, dtype=torch.float64))
    box, out, center = _reached(layer, (1, 2, 2, 2), half)
    low, high = out.ranges()
    for x in _points(center, half):
        for k, value in enumerate(x):
            mean, var, gamma, beta = (MP.mpf(float(p[k // 4])) for p in (
                layer.running_mean, layer.running_var, layer.weight.detach(), layer.bias.detach()))
            y = (MP.mpf(float(value)) - mean) / MP.sqrt(var + MP.mpf(layer.eps)) * gamma + beta
            assert MP.mpf(float(low[k])) <= y <= MP.mpf(float(high[k]))
    assert np.all(high - low <= 2.0 * half * 8.0 + 1e-12)


# --------------------------------------------------------------------------- #
# Max pooling                                                                   #
# --------------------------------------------------------------------------- #
_POOLS = {
    "2 x 2": (nn.MaxPool2d(2), (1, 2, 4, 5)),
    "overlap": (nn.MaxPool2d(3, stride=1, padding=1), (1, 2, 4, 3)),
    "dilation": (nn.MaxPool2d(2, stride=1, dilation=2), (1, 1, 4, 5)),
    "ceil": (nn.MaxPool2d((2, 3), stride=2, ceil_mode=True), (1, 2, 5, 4)),
    "two images": (nn.MaxPool2d(2), (2, 1, 4, 4)),
    "one entry": (nn.MaxPool2d(1), (1, 2, 2, 2)),
}


@pytest.mark.parametrize("half", [0.0, 0.125, 1.0, 4.0])
@pytest.mark.parametrize("name", list(_POOLS))
def test_the_largest_entry_of_every_window(name, half):
    """Points of the box, among them corners, and functions of x and y together."""
    layer, shape = _POOLS[name]
    box, out, center = _reached(layer, shape, half)
    C = np.vstack([np.eye(center.size + out.dim),
                   np.random.default_rng(0).integers(-8, 9, (40, center.size + out.dim)) / 8.0])
    low, high = ImplicitStar.stacked([box, out]).function_bounds(C)
    x = np.vstack([_points(center, half, seed) for seed in range(8)])
    values = np.hstack([x, _apply(layer, x, shape)]) @ C.T
    slack = 1e-13 * (1.0 + np.abs(values).max())
    assert np.all(low <= values + slack) and np.all(values <= high + slack)
    least, most = out.ranges()
    # The entries of a box are independent, so the ends of a window are known.
    assert np.allclose(least, _apply(layer, [center - half], shape)[0], rtol=0, atol=1e-12)
    assert np.allclose(most, _apply(layer, [center + half], shape)[0], rtol=0, atol=1e-12)


def test_a_window_with_a_sure_winner_is_that_entry():
    """Entry 2 is the largest for every point of the box, so y - x_2 is 0."""
    box = ImplicitStar.from_box([0.0, 0.5, 2.0, 1.0], [1.0, 1.5, 3.0, 2.0])
    (out,) = _rule(nn.MaxPool2d(2))(nn.MaxPool2d(2), [box], NodeInputs(shapes=((1, 1, 2, 2),)), BAND)
    low, high = ImplicitStar.stacked([box, out]).function_bounds(np.array([[0.0, 0.0, -1.0, 0.0, 1.0]]))
    assert -1e-14 <= low[0] <= 0.0 <= high[0] <= 1e-14


def test_a_window_without_one_follows_an_entry():
    """x_0 in [0, 3] and the others in [0, 1]: y - x_0 lies in [0, 1], which the
    interval of y alone would not show."""
    box = ImplicitStar.from_box([0.0, 0.0, 0.0, 0.0], [3.0, 1.0, 1.0, 1.0])
    (out,) = _rule(nn.MaxPool2d(2))(nn.MaxPool2d(2), [box], NodeInputs(shapes=((1, 1, 2, 2),)), BAND)
    low, high = ImplicitStar.stacked([box, out]).function_bounds(np.array([[-1.0, 0.0, 0.0, 0.0, 1.0]]))
    assert -1e-12 <= low[0] <= 0.0 and 1.0 <= high[0] <= 1.0 + 1e-12


def test_the_interval_of_a_window_is_that_of_its_ends():
    """The window follows x_0 in [0, 10], but it is at least x_1 in [1, 2]."""
    box = ImplicitStar.from_box([0.0, 1.0, 0.0, 0.0], [10.0, 2.0, 0.5, 0.5])
    (out,) = _rule(nn.MaxPool2d(2))(nn.MaxPool2d(2), [box], NodeInputs(shapes=((1, 1, 2, 2),)), BAND)
    low, high = out.ranges()
    assert 1.0 - 1e-12 <= low[0] <= 1.0 and 10.0 <= high[0] <= 10.0 + 1e-11


# --------------------------------------------------------------------------- #
# Networks                                                                      #
# --------------------------------------------------------------------------- #
class _Residual(nn.Module):
    """A block of a residual network, two pools, and a branch that is upsampled and joined."""

    def __init__(self):
        super().__init__()
        self.first, self.norm = nn.Conv2d(2, 4, 3, padding=1), nn.BatchNorm2d(4)
        self.second, self.act = nn.Conv2d(4, 4, 3, padding=1), nn.SiLU()
        self.pool, self.up = nn.MaxPool2d(2), nn.Upsample(scale_factor=2, mode='nearest')
        self.last, self.head = nn.Conv2d(8, 3, 1), nn.Linear(3 * 16, 3)

    def forward(self, x):
        x = self.act(self.norm(self.first(x)))
        x = x + torch.relu(self.second(x))
        x = torch.cat([x, self.up(self.pool(x))], dim=1)
        return self.head(torch.flatten(self.last(x), 1))


@pytest.fixture(scope="module")
def network(tmp_path_factory):
    """The network from an ONNX file, the middle of a box of its inputs, and a
    function that runs the loaded network in float64 on rows x."""
    torch.manual_seed(0)
    net, path = _Residual(), tmp_path_factory.mktemp("image") / "m.onnx"
    with torch.no_grad():
        net.norm.running_mean.uniform_(-0.2, 0.2), net.norm.running_var.uniform_(0.5, 2.0)
    net = net.eval()
    torch.onnx.export(net, (torch.zeros(1, 2, 4, 4),), str(path), opset_version=17, dynamo=False,
                      do_constant_folding=False,
                      training=torch.onnx.TrainingMode.PRESERVE)            # keeps the normalization a layer of its own
    loaded = load_onnx(str(path)).double()

    def run(x):
        with torch.no_grad():
            return np.vstack([loaded(torch.from_numpy(row.reshape(1, 2, 4, 4))).numpy() for row in np.atleast_2d(x)])
    return str(path), np.random.default_rng(0).uniform(-1.0, 1.0, 32), run


@pytest.mark.parametrize("half", [0.0, 0.01, 0.2])
def test_a_network_with_branches(network, half):
    """The public functions on a network of all kinds of image layers: the
    outputs of many points lie in the bounds, which for a small box are not much wider."""
    path, center, run = network
    model = load_onnx(path)
    report = n2v.check_support(model, set_type=ImplicitStar)
    assert report.supported
    words = {layer[1] for layer in report.layers}
    assert {"Conv2d", "BatchNorm", "SiLU", "ReLU", "MaxPool2d", "Upsample", "Concat"} <= words
    low, high = n2v.reach(model, ImplicitStar.from_box(center - half, center + half), "approx").bounds()
    y = run(center + half * np.random.default_rng(1).choice([-1.0, -0.5, 0.5, 1.0], (2000, 32)))
    assert np.all(low <= y.min(0) + 1e-13) and np.all(y.max(0) <= high + 1e-13)
    if half == 0.01:
        assert np.all(high - low < 4.0 * np.ptp(y, axis=0))


@pytest.mark.parametrize("half, verdict", [(1e-3, "UNSAT"), (50.0, "UNKNOWN")])
def test_verify_with_backward_on_a_convolutional_network(network, half, verdict):
    path, center, run = network
    y = run(center)[0]
    second, best = np.argsort(y)[-2:]
    unsafe = np.zeros((1, 3))
    unsafe[0, best], unsafe[0, second] = 1.0, -1.0           # y_best <= y_second
    spec = n2v.Spec.from_box(center - half, center + half, n2v.HalfSpace(unsafe, np.zeros((1, 1))))
    result = n2v.verify(path, spec, methods=('backward',))
    assert result.verdict == verdict, result.reason


# --------------------------------------------------------------------------- #
# Refusals                                                                      #
# --------------------------------------------------------------------------- #
class _OtherConvolution(nn.Conv2d):
    def _conv_forward(self, x, weight, bias):
        return 2.0 * super()._conv_forward(x, weight, bias)


@pytest.mark.parametrize("layer, shape, error", [
    (nn.Conv2d(2, 1, 3), (1, 32), UnsupportedError),                          # no image
    (nn.Conv2d(3, 1, 3), (1, 2, 4, 4), ModelError),                           # another number of channels
    (nn.Conv2d(2, 1, 5), (1, 2, 4, 4), ModelError),                           # a kernel larger than the image
    (_OtherConvolution(2, 1, 3), (1, 2, 4, 4), UnsupportedError),
    (nn.Conv1d(2, 1, 9), (1, 2, 4), ModelError),
    (nn.ConvTranspose2d(3, 1, 3), (1, 2, 4, 4), ModelError),
    (nn.MaxPool2d(2), (1, 32), UnsupportedError),
    (nn.MaxPool2d(9), (1, 2, 4, 4), ModelError),
    (nn.AvgPool2d(2), (1, 32), UnsupportedError),
    (nn.AvgPool2d(9), (1, 2, 4, 4), ModelError),
    (nn.AvgPool2d(2, stride=3, ceil_mode=True), (1, 2, 4, 6), NotImplementedError),   # torch and ONNX differ
    (nn.AdaptiveAvgPool2d(3), (1, 2, 4, 4), UnsupportedError),
    (nn.ZeroPad2d(1), (1, 32), UnsupportedError),
    (nn.ReflectionPad2d(4), (1, 2, 4, 4), ModelError),
    (nn.Upsample(scale_factor=2), (1, 32), UnsupportedError),
    (nn.Upsample(scale_factor=1.5), (1, 2, 4, 4), NotImplementedError),
    (nn.BatchNorm2d(3), (1, 2, 4, 4), ModelError),
])
def test_what_has_no_answer_is_refused(layer, shape, error):
    n = int(np.prod(shape))
    with pytest.raises(error):
        _rule(layer)(layer.double().eval(), [ImplicitStar.from_box(np.zeros(n), np.ones(n))],
                     NodeInputs(shapes=(shape,)), BAND)


@pytest.mark.parametrize("layer", [nn.Conv2d(1, 1, 1), nn.MaxPool2d(2), nn.AvgPool2d(2), nn.AdaptiveAvgPool2d(1),
                                   nn.ZeroPad2d(1), nn.Upsample(scale_factor=2)])
def test_a_set_without_a_known_shape_is_refused(layer):
    with pytest.raises(UnsupportedError, match="shape"):
        _rule(layer)(layer.double().eval(), [ImplicitStar.from_box(np.zeros(16), np.ones(16))], NodeInputs(), BAND)


def test_a_shape_of_another_number_of_entries_is_refused():
    with pytest.raises(UnsupportedError, match="16 entries"):
        _rule(nn.MaxPool2d(2))(nn.MaxPool2d(2), [ImplicitStar.from_box(np.zeros(16), np.ones(16))],
                               NodeInputs(shapes=((1, 1, 2, 4),)), BAND)


@pytest.mark.parametrize("name", ["weight", "bias"])
@pytest.mark.parametrize("value", ["inf", "nan"])
def test_a_parameter_that_is_not_finite_is_refused(name, value):
    layer = nn.Conv2d(1, 1, 1).double().eval()
    with torch.no_grad():
        getattr(layer, name).fill_(float(value))
    with pytest.raises(UnsupportedError, match="finite"):
        _rule(layer)(layer, [ImplicitStar.from_box(np.zeros(4), np.ones(4))], NodeInputs(shapes=((1, 1, 2, 2),)), BAND)
