"""LayerNorm: the reach set holds the image (n2v/reachability/layers/layer_norm.py).

Three references, none of which uses the steps of the rule:

- A proof in interval arithmetic (``tests/_oracles/interval_proof.py``) for a
  group of three entries that moves along a segment, with the derivative of
  the whole layer. For a Star it is about pairs (x, y): the rows that tie the
  output to the input are part of what is proved.
- onnxruntime on a file with one LayerNormalization node, for every layout.
- torch in float64 on inputs that are a point or nearly one. The reach set
  is then nearly a point as well, so a wrong divisor of the variance, an eps
  outside the root or a group along the wrong axis cannot hide in the width
  of the set.
"""

from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
from onnx import helper

import n2v
from n2v.errors import ModelError, UnsupportedError
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.nn.reach import reach_pytorch_model
from n2v.reachability.layers.layer_norm import _Norm, _eps, _quotient_range
from n2v.reachability.rule import NodeInputs
from n2v.sets import Box, Star, Zono
from n2v.utils.model_loader import load_onnx
from n2v.utils.rms_norm import RMSNorm
from tests._oracles import interval_proof as proof
from tests._oracles import rational
from tests.cell_support import (assert_covered, flat_set, image_set, replay_onnx, replay_torch, samples,
                                save_onnx)
from tests.contracts.test_smooth_rounding import _with_its_input

IV = proof.IV
KINDS = ("Star", "Zono", "Box")


def _layer(shape, eps=2.0 ** -4, weight=None, bias=None):
    layer = nn.LayerNorm(shape, eps=eps).double()
    with torch.no_grad():
        if weight is not None:
            layer.weight.copy_(torch.as_tensor(weight, dtype=torch.float64))
        if bias is not None:
            layer.bias.copy_(torch.as_tensor(bias, dtype=torch.float64))
    return layer


# --------------------------------------------------------------------------- #
# The proof on a segment                                                        #
# --------------------------------------------------------------------------- #
def _layer_norm_stage(eps, weight, bias):
    """The layer on one group in interval arithmetic, by the mean value
    theorem with the derivative
    dy_i / dx_j = ((i = j) - 1 / k - y_i y_j / k) / s   (before w and b)."""
    def parts(x):
        k = len(x)
        mean = sum(x) / k
        c = [v - mean for v in x]
        s = IV.sqrt(sum(v ** 2 for v in c) / k + _iv(eps))
        return k, [v / s for v in c], s

    def stage(box, forms):
        radii = proof._radii(box)
        taken = [f.bounds(radii) for f in forms]
        wide = [proof._interval(min(lo, f.centre), max(hi, f.centre)) for (lo, hi), f in zip(taken, forms)]
        k, y, s = parts(wide)
        _, at, _ = parts([proof._interval(f.centre, f.centre) for f in forms])
        cap = proof._endpoints(IV.sqrt(IV.mpf(k - 1)))[1]
        out = []
        for i in range(k):
            w, b = weight[i], bias[i]
            slopes, low, high = [Fraction(0)] * len(box), Fraction(0), Fraction(0)
            for j, f in enumerate(forms):
                d_lo, d_hi = proof._endpoints((int(i == j) - IV.mpf(1) / k - y[i] * y[j] / k) / s)
                d_lo, d_hi = sorted((w * d_lo, w * d_hi))
                slope = (d_lo + d_hi) / 2
                rest = proof._times((d_lo - slope, d_hi - slope), (
                    min(taken[j][0], f.centre) - f.centre, max(taken[j][1], f.centre) - f.centre))
                carried = proof._times((slope, slope), (f.low, f.high))
                slopes = [a + slope * v for a, v in zip(slopes, f.slopes)]
                low, high = low + rest[0] + carried[0], high + rest[1] + carried[1]
            here = sorted(w * v + b for v in proof._endpoints(at[i]))
            ends = proof._endpoints(y[i])
            span = sorted(w * v + b for v in (max(ends[0], -cap), min(ends[1], cap)))
            out.append(proof.Form(here[0], slopes, low, high + here[1] - here[0], tuple(span)))
        return out
    return stage


def _iv(x):
    return proof._interval(Fraction(x), Fraction(x))


# start, direction: the segment is start + t direction with t in [-1, 1]
_SEGMENTS = {
    "one entry moves": ([0.5, -0.25, 1.0], [0.25, 0.0, 0.0]),
    "an entry crosses the mean": ([0.0, 1.0, -1.0], [1.0, 0.0, 0.0]),
    "the group shrinks to a point": ([0.0, 0.0, 0.0], [1.0, -0.5, -0.5]),
    "all move, wide": ([0.0, 0.5, -1.0], [4.0, -2.0, 1.0]),
    "tiny": ([0.5, -0.25, 1.0], [2.0 ** -20, -2.0 ** -20, 0.0]),
}


@pytest.mark.parametrize("segment", list(_SEGMENTS))
@pytest.mark.parametrize("kind", KINDS)
def test_the_image_of_a_segment_is_proved_to_be_held(kind, segment):
    """Soundness test. Catches a range of the quotient taken at the wrong end
    of the variance, a row of the square, the root or the quotient on the
    wrong side, a numerator tied to variables of its own in the wrong place,
    and a weight with a negative entry that swaps no bounds."""
    start, direction = (np.array(v) for v in _SEGMENTS[segment])
    weight, bias = [1.5, -0.5, 1.0], [0.25, 0.0, -1.0]
    layer = _layer(3, weight=weight, bias=bias)
    # x = start + direction t: one variable for all entries, except for a Box
    if kind == "Star":
        input_set = Star(np.column_stack([start, direction]), np.zeros((0, 1)), np.zeros((0, 1)),
                         np.array([[-1.0]]), np.array([[1.0]]))
    elif kind == "Zono":
        input_set = Zono(start.reshape(-1, 1), direction.reshape(-1, 1))
    else:
        input_set = Box(start - np.abs(direction), start + np.abs(direction))
    (out,) = reach_layer(layer, [input_set], "approx")
    if kind == "Star":
        computed = _with_its_input(input_set, out)
    elif kind == "Zono":
        computed = rational.star(out)
    else:
        computed = rational.interval(out.lb.ravel(), out.ub.ravel())
    line = proof.linear([[d] for d in direction], start)
    stage = _layer_norm_stage(2.0 ** -4, [Fraction(w) for w in weight], [Fraction(b) for b in bias])

    def enclose(box):
        x = line(box, proof._inputs(box))
        y = stage(box, x)
        return x + y if kind == "Star" else y
    result = proof.prove(enclose, [-1], [1], computed, max_boxes=3000)
    assert result.proved, f"{segment} on {kind}: {result}"


# --------------------------------------------------------------------------- #
# The range of one entry                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("centered", [True, False], ids=["LayerNorm", "RMSNorm"])
def test_the_range_of_an_entry_is_attained_or_close(centered):
    """The range holds the quotient at 20000 points of random boxes, and a
    the points with the corners spread over at least a quarter of its width:
    a range that is only the cap sqrt(k - 1) fails. Catches the two ends of the sum
    of the other squares swapped."""
    rng = np.random.default_rng(5)
    norm = _Norm(4, centered, (2.0 ** -4, 2.0 ** -4), np.ones(4), np.zeros(4))
    for scale in (0.01, 0.3, 2.0):
        middle = rng.normal(size=4)
        lo, hi = middle - scale * rng.uniform(size=4), middle + scale * rng.uniform(size=4)
        x = np.vstack([rng.uniform(lo, hi, size=(20000, 4)),
                       [[(lo, hi)[(i >> j) & 1][j] for j in range(4)] for i in range(16)]])
        c = x - x.mean(1, keepdims=True) if centered else x
        y = c / np.sqrt((c ** 2).mean(1, keepdims=True) + norm.eps[0])
        low, high = (end[0] for end in _quotient_range(c.min(0)[None], c.max(0)[None], norm))
        assert np.all(low <= y.min(0) + 1e-12) and np.all(high >= y.max(0) - 1e-12)
        assert np.all(np.abs(low) <= np.sqrt(3.0 + (not centered)) + 1e-12)
        assert np.all(y.max(0) - y.min(0) >= 0.25 * (high - low)), (scale, (y.max(0) - y.min(0)) / (high - low))


# --------------------------------------------------------------------------- #
# Every layout, against onnxruntime                                             #
# --------------------------------------------------------------------------- #
# tensor shape, axis: the entries of a group
_LAYOUTS = {
    "one group": ([1, 4], -1, [4]),
    "three groups": ([1, 3, 4], -1, [4]),
    "two axes": ([1, 2, 2, 3], -2, [2, 3]),
    "all axes": ([1, 2, 3], 1, [2, 3]),
}


def _file(tmp_path, layout, with_bias=True, eps=1e-5):
    shape, axis, group = _LAYOUTS[layout]
    rng = np.random.default_rng(2)
    inits = {"scale": rng.normal(size=group).astype(np.float32)}
    if with_bias:
        inits["bias"] = rng.normal(size=group).astype(np.float32)
    node = helper.make_node("LayerNormalization", ["X", *inits], ["Y"], axis=axis, epsilon=eps)
    return save_onnx(tmp_path, [node], shape, shape, inits=inits, opset=17), shape


@pytest.mark.parametrize("width", ["point", "near", "small", "wide"])
@pytest.mark.parametrize("layout", list(_LAYOUTS))
@pytest.mark.parametrize("kind", KINDS)
def test_a_layer_normalization_node_is_held(tmp_path, kind, layout, width):
    """The node through ``load_onnx``: every onnxruntime output is in the
    reach set, and on a point or nearly one the set is nearly one as well.
    Catches a group along the wrong axis, the variance divided by k - 1, eps
    added after the root, and a scale or bias laid out along another axis.
    The wide box holds groups of equal entries, where the variance is 0."""
    path, shape = _file(tmp_path, layout, with_bias=layout != "two axes")
    n = int(np.prod(shape))
    middle = np.random.default_rng(4).normal(size=n).astype(np.float32).astype(np.float64)
    half = {"point": 0.0, "near": 2.0 ** -12, "small": 0.05, "wide": 3.0}[width]
    lo, hi = middle - half, middle + half
    points = np.array(samples(lo, hi))
    if width == "wide":
        points = np.vstack([points, np.zeros(n), np.full(n, 0.5)])
    sets = reach_pytorch_model(load_onnx(path), flat_set(kind, lo, hi), method="approx", input_shape=tuple(shape))
    outputs = replay_onnx(path, points.astype(np.float32), shape)
    # onnxruntime computes in float32
    assert_covered(sets, outputs, f"{layout}, {width}, {kind}", tol=2e-5)
    if width in ("point", "near"):
        low, high = sets[0].bounds()
        assert np.max(high - low) <= 60 * half + 1e-6, "the set is wider than the input allows"


@pytest.mark.parametrize("kind", KINDS)
def test_small_groups_near_eps(kind):
    """Entries of the size of sqrt(eps), where eps decides the value, as a
    point. Catches eps left out, squared, or added to the root."""
    layer = _layer(4, eps=1e-5)
    x = np.array([1e-3, -2e-3, 4e-3, 0.5e-3])
    (out,) = reach_layer(layer, [flat_set(kind, x, x)], "approx")
    want = layer(torch.from_numpy(x)).detach().numpy()
    low, high = (np.ravel(end) for end in out.bounds())
    np.testing.assert_allclose(low, want, atol=1e-7)
    np.testing.assert_allclose(high, want, atol=1e-7)


# --------------------------------------------------------------------------- #
# RMSNorm, spelled out in a file, and image sets                                #
# --------------------------------------------------------------------------- #
def _chain(form, axes, eps=1e-5):
    """The nodes of an RMSNorm of X in one of the forms files have."""
    square = helper.make_node("Pow", ["X", "two"], ["s"]) if form != "x * x" else \
        helper.make_node("Mul", ["X", "X"], ["s"])
    nodes = [square, helper.make_node("ReduceMean", ["s"], ["m"], axes=axes, keepdims=1),
             helper.make_node("Add", ["m", "eps"], ["a"]), helper.make_node("Sqrt", ["a"], ["r"])]
    if form == "x / root":
        nodes.append(helper.make_node("Div", ["X", "r"], ["Y"]))
    else:
        inverse = helper.make_node("Div", ["one", "r"], ["i"]) if form == "1 / root" else \
            helper.make_node("Reciprocal", ["r"], ["i"])
        nodes += [inverse, helper.make_node("Mul", ["i", "X"] if form == "x * x" else ["X", "i"], ["Y"])]
    used = {name for node in nodes for name in node.input}
    inits = {"two": np.float32(2), "eps": np.float32(eps), "one": np.float32(1)}
    return nodes, {k: v for k, v in inits.items() if k in used}


@pytest.mark.parametrize("width", ["near", "small", "wide"])
@pytest.mark.parametrize("form, shape, axes", [
    ("x / root", [1, 3, 4], [-1]), ("1 / root", [1, 3, 4], [2]), ("reciprocal", [1, 3, 4], [1]),
    ("x * x", [1, 2, 3, 2], [1, 3])], ids=["quotient", "one over", "other axis", "two axes apart"])
@pytest.mark.parametrize("kind", KINDS)
def test_an_rms_norm_that_is_spelled_out_is_one_layer(tmp_path, kind, form, shape, axes, width):
    """Every form becomes one module, which is held against onnxruntime, also
    where the mean gathers entries that are not next to each other. Catches a
    group along the wrong axis, the entries not put back in their order, and
    a quotient without the cap sqrt(k)."""
    nodes, inits = _chain(form, axes)
    path = save_onnx(tmp_path, nodes, shape, shape, inits=inits, opset=16)
    model = load_onnx(path)
    assert [type(m) for m in model.children()] == [RMSNorm], [type(m).__name__ for m in model.children()]
    n = int(np.prod(shape))
    middle = np.random.default_rng(4).normal(size=n).astype(np.float32).astype(np.float64)
    half = {"near": 2.0 ** -12, "small": 0.05, "wide": 3.0}[width]
    lo, hi = middle - half, middle + half
    points = np.array(samples(lo, hi))
    sets = reach_pytorch_model(model, flat_set(kind, lo, hi), method="approx", input_shape=tuple(shape))
    assert_covered(sets, replay_onnx(path, points.astype(np.float32), shape), f"{form}, {width}, {kind}", tol=2e-5)
    low, high = sets[0].bounds()
    cap = np.sqrt(np.prod([shape[a] for a in axes])) + 1e-6
    assert np.all(high <= cap) and np.all(low >= -cap)
    if width == "near":
        assert np.max(high - low) <= 60 * half


def _changed(change):
    """The chain x * (1 / root) with one thing changed."""
    nodes, inits = _chain("reciprocal", [-1])
    if change == "a third power":
        inits["two"] = np.float32(3)
    elif change == "a sum":
        nodes[1] = helper.make_node("ReduceSum", ["s", "axes"], ["m"], keepdims=1)
        inits["axes"] = np.array([-1])
    elif change == "a maximum":
        nodes[1] = helper.make_node("ReduceMax", ["s"], ["m"], axes=[-1], keepdims=1)
    elif change == "another numerator":
        nodes[-1:] = [helper.make_node("Neg", ["X"], ["n"]), helper.make_node("Mul", ["n", "i"], ["Y"])]
    elif change == "an eps per entry":
        inits["eps"] = np.float32([[[1e-5]] * 3 + [[1e-3]]])
    elif change == "two over the root":
        nodes, inits = _chain("1 / root", [-1])
        inits["one"] = np.float32(2)
    elif change == "the mean without its axis":
        nodes[1] = helper.make_node("ReduceMean", ["s"], ["m"], axes=[-1], keepdims=0)
    return nodes, inits


@pytest.mark.parametrize("change", ["a third power", "a sum", "a maximum", "another numerator", "an eps per entry",
                                    "two over the root", "the mean without its axis"])
def test_what_is_not_an_rms_norm_is_left_alone(tmp_path, change):
    """Near misses keep their nodes. The tensor is square, so that a mean
    without its axis broadcasts along the other one. The third power has no
    root at some inputs, so that file is not compared with onnxruntime."""
    nodes, inits = _changed(change)
    path = save_onnx(tmp_path, nodes, [1, 4, 4], [1, 4, 4], inits=inits, opset=16)
    model = load_onnx(path, check_onnxruntime=change != "a third power")
    assert not any(isinstance(m, RMSNorm) for m in model.modules())


def test_a_part_of_the_chain_that_is_read_elsewhere_stays(tmp_path):
    """Y + root: the root is still computed for its second reader."""
    nodes, inits = _chain("x / root", [-1])
    nodes[-1] = helper.make_node("Div", ["X", "r"], ["q"])
    nodes.append(helper.make_node("Add", ["q", "r"], ["Y"]))
    path = save_onnx(tmp_path, nodes, [1, 2, 4], [1, 2, 4], inits=inits, opset=16)
    model = load_onnx(path)                       # compares with onnxruntime
    assert sum(isinstance(m, RMSNorm) for m in model.modules()) == 1


@pytest.mark.parametrize("layer, axes", [("LayerNorm", (3,)), ("LayerNorm", (1, 2, 3)), ("RMSNorm", (1,)),
                                         ("RMSNorm", (2, 3))])
@pytest.mark.parametrize("kind", ["ImageStar", "ImageZono"])
def test_an_image_set_is_normalized_in_its_own_order(kind, layer, axes):
    """An image is stored as (H, W, C) and named as (1, C, H, W). Catches a
    group read in the stored order."""
    chw = (2, 3, 4)
    middle = np.random.default_rng(6).normal(size=chw)
    lo, hi = middle - 0.02, middle + 0.02
    module = _layer([(1, *chw)[a] for a in axes], weight=np.random.default_rng(1).normal(
        size=[(1, *chw)[a] for a in axes])) if layer == "LayerNorm" else RMSNorm(axes, 2.0 ** -4)
    sets = reach_layer(module, [image_set(kind, lo, hi)], "approx")
    assert type(sets[0]).__name__ == kind
    points = np.array(samples(lo.reshape(-1), hi.reshape(-1)))
    outputs = replay_torch(module, points, (1, *chw))
    assert_covered(sets, outputs, f"{layer} over {axes} on an {kind}", out_chw=chw)


# --------------------------------------------------------------------------- #
# Limits                                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("size", [10.0, 1e6, 1e12])
@pytest.mark.parametrize("kind", KINDS)
def test_no_entry_leaves_the_cap(kind, size):
    """|y| <= sqrt(k - 1) = sqrt(3) however wide the input is, also where the
    rounding of the squares is larger than eps. Catches a quotient bounded by
    |c| / sqrt(eps), and a refusal of large entries."""
    layer = _layer(4, eps=1e-5)
    lo, hi = np.full(4, -size), np.full(4, size)
    sets = reach_layer(layer, [flat_set(kind, lo, hi)], "approx")
    low, high = (np.ravel(end) for end in sets[0].bounds())
    assert np.all(high <= np.sqrt(3.0) + 1e-6) and np.all(low >= -np.sqrt(3.0) - 1e-6)
    points = np.array(samples(lo, hi))
    assert_covered(sets, layer(torch.from_numpy(points)).detach().numpy(), f"{kind} up to {size}")


def test_the_star_ties_the_quotient_to_the_input():
    """For a small input y is nearly linear in x, and the star knows it: the
    width of y - J x is a small part of the width of y. Catches a numerator
    that is put over variables of its own."""
    layer = _layer(4, eps=1e-5)
    x = np.array([0.4, -0.9, 0.1, 1.0])
    star = flat_set("Star", x - 0.01, x + 0.01)
    (out,) = reach_layer(layer, [star], "approx")
    J = torch.autograd.functional.jacobian(layer, torch.from_numpy(x)).numpy()
    n = star.num_generators
    joint = Star._trusted(np.hstack([out.V[:, :1] - J @ star.V[:, :1],
                                     out.V[:, 1:n + 1] - J @ star.V[:, 1:], out.V[:, n + 1:]]),
                          out.C, out.d, out.predicate_lb, out.predicate_ub, rounding_radius=out.rounding_radius)
    low, high = joint.bounds()
    wide_low, wide_high = out.bounds()
    assert np.all(high - low <= 0.25 * (wide_high - wide_low)), np.ravel((high - low) / (wide_high - wide_low))


@pytest.mark.parametrize("kind", KINDS)
def test_a_group_of_one_entry_gives_the_bias(kind):
    """x - mean(x) is 0 there."""
    layer = _layer(1, weight=[2.0], bias=[0.75])
    (out,) = reach_layer(layer, [flat_set(kind, np.array([-1.0, 2.0]), np.array([3.0, 5.0]))], "approx")
    for end in out.bounds():
        np.testing.assert_array_equal(np.ravel(end), [0.75, 0.75])


@pytest.mark.parametrize("kind", ["Star", "Zono"])
def test_a_shift_of_the_whole_group_changes_nothing(kind):
    """x + t (1, 1, 1, 1) with t in [-2, 2] has the same image for every t: a
    set that knows that the entries move together returns a point."""
    layer = _layer(4)
    x, ones = np.array([[0.5], [-0.25], [1.0], [0.0]]), np.full((4, 1), 2.0)
    input_set = Zono(x, ones) if kind == "Zono" else Star(
        np.hstack([x, ones]), np.zeros((0, 1)), np.zeros((0, 1)), np.array([[-1.0]]), np.array([[1.0]]))
    (out,) = reach_layer(layer, [input_set], "approx")
    for end in out.bounds():
        np.testing.assert_allclose(np.ravel(end), layer(torch.from_numpy(x[:, 0])).detach().numpy(), atol=1e-6)


def test_a_group_that_does_not_move_adds_no_variable():
    """Two groups, of which the first is a point: only the second one gets
    variables, 4 for the squares, 1 for the root and 4 for the quotients."""
    x, half = np.arange(8.0) / 8, np.repeat([0.0, 0.25], 4)
    star = flat_set("Star", x - half, x + half)
    (out,) = reach_layer(_layer(4), [star], "approx")
    assert out.num_generators == star.num_generators + 9
    assert not np.any(out.V[:4, 1:])


def test_eps_is_the_number_of_the_network():
    """torch adds eps in the type of the tensor. float32(1e-5) is not 1e-5;
    where the type is not known both are covered."""
    single = float(np.float32(1e-5))
    assert _eps(1e-5, NodeInputs(dtype="float32")) == (single, single)
    assert _eps(1e-5, NodeInputs(dtype="float64")) == (1e-5, 1e-5)
    assert _eps(1e-5, NodeInputs()) == (min(single, 1e-5), max(single, 1e-5))


@pytest.mark.parametrize("source,target", [(torch.float32, torch.float64), (torch.float64, torch.float32)])
def test_eps_follows_the_activation_after_a_cast(source, target):
    """The variance of (x, -x) is x². Compare squares so no rounded root
    enters the reference. The cast can be several nodes before the norm."""
    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(1, 2, bias=False, dtype=source)
            with torch.no_grad():
                self.linear.weight[:, 0] = torch.tensor([1., -1.])
            self.norm = nn.LayerNorm(2, elementwise_affine=False)

        def forward(self, x):
            return self.norm(self.linear(x).to(target).reshape(1, 2))

    net = Pair().eval()
    x = float(np.nextafter(2.0 ** -8, 0.0))
    eps = torch.tensor(net.norm.eps, dtype=target).item()
    square = Fraction(x)**2 / (Fraction(x)**2 + Fraction(eps))
    (out,) = n2v.reach(net, Box([x], [x]), "approx")
    lo, hi = (float(end.flat[0]) for end in out.bounds())
    assert 0 < lo <= hi and Fraction(lo)**2 <= square <= Fraction(hi)**2
    if target == torch.float64:
        # No float32 witness fits the singleton. The proof still covers x.
        limit = 0.777237547
        assert square < Fraction(limit)**2
        spec = n2v.Spec.from_box([x], [x], n2v.HalfSpace([[1, 0]], [limit]))
        assert n2v.verify(net, spec).verdict == "UNKNOWN"
        assert n2v.verify(net, spec, methods="backward").verdict == "UNKNOWN"


@pytest.mark.parametrize("eps", [1e-50, 1e40])
def test_eps_must_stay_positive_and_finite_in_the_tensor_type(eps):
    with pytest.raises(UnsupportedError, match="eps"):
        _eps(eps, NodeInputs(dtype="float32"))
    assert _eps(eps, NodeInputs(dtype="float64")) == (eps, eps)


def test_what_has_no_rule_is_refused(tmp_path):
    """eps = 0, a set of another size, and a computed scale."""
    with pytest.raises(UnsupportedError, match="eps"):
        reach_layer(_layer(2, eps=0.0), [flat_set("Star", -np.ones(2), np.ones(2))], "approx")
    with pytest.raises(ModelError, match="dimension 3"):
        reach_layer(_layer(2), [flat_set("Star", -np.ones(3), np.ones(3))], "approx")
    nodes = [helper.make_node("Neg", ["X"], ["S"]),
             helper.make_node("LayerNormalization", ["X", "S"], ["Y"], axis=-1)]
    path = save_onnx(tmp_path, nodes, [4], [4], opset=17)
    with pytest.raises(NotImplementedError, match="scale"):
        reach_pytorch_model(load_onnx(path), flat_set("Star", -np.ones(4), np.ones(4)), method="approx",
                            input_shape=(4,))


def test_rms_norm_names_its_axes():
    """Without axes the mean of torch goes over all entries, and the rule took
    each entry alone. No file gives a chain without axes."""
    with pytest.raises(ModelError, match="axes"):
        RMSNorm((), 1e-5)
