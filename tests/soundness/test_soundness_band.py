"""Soundness and precision of the star rules under smooth_method 'band'
(`n2v/reachability/layers/_band.py`): an affine map around the middle of the
input ranges plus a bound of the rest, for the smooth layers of a transformer.

The rules under test: Sigmoid, Tanh, GELU (both forms), SiLU, Erf, Clip,
Softmax, LayerNorm, RMSNorm, and Mul and MatMul of two computed sets.

Oracle of the cells on one layer. The input is x = c + G a over predicate
variables a. For chosen values of a the exact output y is computed with 60
digits (mpmath), and the pair (x, y) must be a member of the result read
over its own variables, which start with a: decided in rational arithmetic
with no slack (`rational.Membership`). The pair, and not y alone, because the
band claims to keep the tie between the two. The inputs cover ranges from a
single point over 2^-40 to 16, a set cut by a row, and entries far from 0,
where a function is flat or steep.

Oracle of the cells on a network: onnxruntime on member points, decided by
one LP on the rows of the result.
"""

from __future__ import annotations

from fractions import Fraction

import mpmath
import numpy as np
import pytest
import torch.nn as nn
from onnx import helper
from onnx2torch.node_converters.clip import OnnxClip

import n2v
from n2v.nn import NeuralNetwork
from n2v.nn.layer_ops.sigmoid_reach import _SMOOTH as _SMOOTH_SIGMOID
from n2v.nn.layer_ops.tanh_reach import _SMOOTH as _SMOOTH_TANH
from n2v.nn.reach import _graph_joins_branches
from n2v.reachability.layers._band import _CUT, _shifted, band_star
from n2v.reachability.layers.layer_norm import _INVERSE_ROOT
from n2v.reachability.registry import RULES
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Star
from n2v.sets.image_star import ImageStar
from n2v.utils.rms_norm import RMSNorm
from tests._oracles import rational
from tests.cell_support import assert_covered, flat_set, replay_onnx, samples, save_onnx
from tests.contracts.test_smooth_rounding import _with_its_input

MP = mpmath.mp.clone()
MP.dps = 60
_EPS = 2.0 ** -20
BAND = RuleOptions(smooth_method='band')


# --------------------------------------------------------------------------- #
# The functions, with 60 digits                                                 #
# --------------------------------------------------------------------------- #
def _sigmoid(x):
    return 1 / (1 + MP.exp(-x))


def _gelu(x):
    return x * MP.ncdf(x)


def _gelu_tanh(x):
    return x / 2 * (1 + MP.tanh(MP.sqrt(2 / MP.pi) * (x + MP.mpf('0.044715') * x ** 3)))


def _each(f):
    return lambda x: [f(v) for v in x]


def _groups(f, size):
    return lambda x: [v for i in range(0, len(x), size) for v in f(x[i:i + size])]


def _softmax(x):
    top = max(x)
    e = [MP.exp(v - top) for v in x]
    return [v / sum(e) for v in e]


def _norm(centered):
    def f(x):
        mean = sum(x) / len(x) if centered else MP.mpf(0)
        c = [v - mean for v in x]
        s = MP.sqrt(sum(v * v for v in c) / len(x) + MP.mpf(_EPS))
        return [v / s for v in c]
    return f


# The two operands of a product are affine maps of the input.
_A = np.array([[1.0, 0.5, 0.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.25, 0.0, 0.0, 0.0],
               [0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.5, 1.0, 0.0]])
_B = np.array([[0.0, 1.0, 0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, -0.5],
               [0.0, 0.0, -1.0, 0.0, 0.0, 1.0], [0.0, 0.5, 0.0, 1.0, 0.0, 0.0]])


def _operands(x):
    return [[sum(MP.mpf(w) * v for w, v in zip(row, x)) for row in M] for M in (_A, _B)]


def _mul(x):
    a, b = _operands(x)
    return [p * q for p, q in zip(a, b)]


def _matmul(x):
    a, b = _operands(x)
    return [sum(a[2 * i + k] * b[2 * k + j] for k in range(2)) for i in range(2) for j in range(2)]


def _one(word, layer, **node):
    def reach(star, options):
        return RULES[(word, type(star), 'approx')](layer, [star], NodeInputs(**node), options)
    return reach


def _two(word, left=_A, right=_B, **node):
    def reach(star, options):
        return RULES[(word, type(star), 'approx')](None, [star.affine_map(left)], NodeInputs(
            operands=([star.affine_map(right)],), **node), options)
    return reach


_FLAT, _PAIRS = ((6,),), ((2, 3),)
_OPS = {
    "Sigmoid": (_one('Sigmoid', nn.Sigmoid(), shapes=_FLAT), _each(_sigmoid)),
    "Tanh": (_one('Tanh', nn.Tanh(), shapes=_FLAT), _each(MP.tanh)),
    "GELU": (_one('GELU', nn.GELU(), shapes=_FLAT), _each(_gelu)),
    "GELU tanh": (_one('GELU', nn.GELU('tanh'), shapes=_FLAT), _each(_gelu_tanh)),
    "SiLU": (_one('SiLU', nn.SiLU(), shapes=_FLAT), _each(lambda x: x * _sigmoid(x))),
    "Erf": (_one('Erf', None, shapes=_FLAT), _each(MP.erf)),
    "Clip": (_one('Clip', OnnxClip(-1.0, 2.0), shapes=_FLAT), _each(lambda x: min(max(x, MP.mpf(-1)), MP.mpf(2)))),
    "Softmax": (_one('Softmax', nn.Softmax(-1), shapes=_PAIRS), _groups(_softmax, 3)),
    "LayerNorm": (_one('LayerNorm', nn.LayerNorm(3, eps=_EPS, elementwise_affine=False), shapes=_PAIRS,
                       dtype='float64'), _groups(_norm(True), 3)),
    "RMSNorm": (_one('RMSNorm', RMSNorm([-1], _EPS), shapes=_PAIRS, dtype='float64'), _groups(_norm(False), 3)),
    "Mul": (_two('Mul', shapes=((4,), (4,))), _mul),
    "MatMul": (_two('MatMul', shapes=((2, 2), (2, 2))), _matmul),
}

_CENTER = np.array([0.3, -1.1, 0.7, 2.3, -0.4, 0.1])
# center, half widths, and a row over the predicate variables or None
_INPUTS = {
    "a point": (_CENTER, np.zeros(6), None),
    "2^-40": (_CENTER, np.full(6, 2.0 ** -40), None),
    "0.01": (_CENTER, np.full(6, 0.01), None),
    "some entries fixed": (_CENTER, np.array([0.0, 0.25, 0.0, 0.0, 0.5, 0.125]), None),
    "0.5": (_CENTER, np.full(6, 0.5), None),
    "0.5, cut": (_CENTER, np.full(6, 0.5), ([1.0, -1.0, 0.5, 0.0, 1.0, 0.0], 0.5)),
    "8": (_CENTER, np.full(6, 8.0), None),
    "far": (np.array([30.0, -30.0, 5.0, -5.0, 40.0, -9.0]), np.full(6, 0.75), None),
    "around 0": (np.zeros(6), np.full(6, 0.1), None),
    # From just above 0 to far out, and very narrow around the inflection points of GELU and SiLU
    "beside a bend": (np.array([2.5 + 2.0 ** -14, 1.4142135, -1.4142135, 2.3993573, -2.3993573, 2.0025]),
                      np.array([2.5 - 2.0 ** -14, 2.0 ** -10, 2.0 ** -10, 2.0 ** -10, 2.0 ** -10, 1.9975]), None),
}


def _star(center, half, row):
    wide = np.flatnonzero(half)
    V = np.zeros((6, 1 + wide.size))
    V[:, 0] = center
    V[wide, 1 + np.arange(wide.size)] = half[wide]
    k = wide.size
    C, d = (np.zeros((0, k)), np.zeros((0, 1))) if row is None else (np.array([row[0]]), np.array([[row[1]]]))
    return Star(V, C, d, -np.ones((k, 1)), np.ones((k, 1)))


def _points(star, rng, n=14):
    """Values of the predicate variables that keep the row of the star:
    corners, points of a grid and float64 points."""
    k = star.num_generators
    raw = np.vstack([np.zeros((1, k)), rng.choice([-1.0, 1.0], (n, k)), rng.integers(-4, 5, (n, k)) / 4.0,
                     rng.uniform(-1.0, 1.0, (n, k))])
    return [a for a in raw if np.all(star.C @ a <= star.d.ravel() - 1e-9)]


def _exact_x(star, a):
    return [sum((Fraction(v) * Fraction(w) for v, w in zip(row[1:], a)), Fraction(row[0])) for row in star.V]


def _exact_y(f, x):
    values = f([MP.mpf(v.numerator) / MP.mpf(v.denominator) for v in x])
    return [Fraction(int(MP.floor(v * MP.mpf(2) ** 180 + MP.mpf(1) / 2)), 2 ** 180) for v in values]


@pytest.mark.parametrize("given, ranges", [(given, "estimate") for given in _INPUTS] + [
    ("2^-40", "lp"), ("0.5, cut", "lp")])
@pytest.mark.parametrize("op", list(_OPS))
def test_the_band_holds_every_input_with_its_output(op, given, ranges):
    reach, f = _OPS[op]
    star = _star(*_INPUTS[given])
    (out,) = reach(star, RuleOptions(smooth_method='band', ranges=ranges))
    holds = rational.Membership(_with_its_input(star, out))
    for a in _points(star, np.random.default_rng(0)):
        x = _exact_x(star, a)
        y = _exact_y(f, x)
        assert holds(x + y), f"{op} on {given}: x = {[float(v) for v in x]}, y = {[float(v) for v in y]}"


@pytest.mark.parametrize("op", [op for op in _OPS if op != "Clip"])          # Clip: the next test
def test_the_band_is_first_order_exact(op):
    """At half widths h the output width differs from that of the linear map of
    the derivative by a term of order h^2 or higher. From h = 2^-12 to 2^-13
    the difference must fall to about a quarter or less, and it must be below
    5 % of the width. An error of first order, as a box over new variables
    has, falls to a half."""
    reach, f = _OPS[op]
    center = [Fraction(c) for c in _CENTER]
    step = Fraction(1, 2 ** 40)
    columns = []
    for j in range(6):
        up, down = ([c + s * step * (i == j) for i, c in enumerate(center)] for s in (1, -1))
        columns.append([float((p - q) / (2 * step)) for p, q in zip(_exact_y(f, up), _exact_y(f, down))])
    slope = np.abs(np.array(columns)).sum(axis=0)
    excess = []
    for h in (2.0 ** -12, 2.0 ** -13):
        (out,) = reach(_star(_CENTER, np.full(6, h), None), BAND)
        low, high = (np.ravel(end) for end in out.estimate_bounds())
        excess.append(np.sum(high - low) - 2.0 * h * np.sum(slope))
        assert excess[-1] < 0.05 * 2.0 * h * np.sum(slope), (op, h)
    assert abs(excess[1]) < 0.3 * abs(excess[0]), (op, excess)


def test_a_clip_without_a_kink_in_range_adds_nothing():
    """OLMo 0724 clips queries, keys and values at bounds that are rarely
    reached. Entries inside the bounds stay as they are and entries outside
    become the bound, without a variable or a row: a new variable per entry
    would cut what ties the queries to the keys."""
    star = _star(*_INPUTS["0.5"])
    (out,) = _one('Clip', OnnxClip(-8.0, 8.0), shapes=_FLAT)(star, BAND)
    assert np.array_equal(out.V, star.V) and out.C.shape == star.C.shape
    (out,) = _one('Clip', OnnxClip(1.25, 1.5), shapes=_FLAT)(star, BAND)      # below, or above, or 0.2 .. 1.2
    assert np.array_equal(out.V[:, 0], [1.25, 1.25, 1.25, 1.5, 1.25, 1.25]) and not np.any(out.V[:, 1:])


@pytest.mark.parametrize("given", list(_INPUTS))
@pytest.mark.parametrize("op", ["Softmax", "MatMul"])
def test_the_band_is_hardly_wider_than_the_box(op, given):
    """The rules under 'standard' return the box of the ranges. The band
    passes an end of it by at most the share _CUT of its width, below which
    no row cuts it."""
    reach, _ = _OPS[op]
    star = _star(*_INPUTS[given])
    (box,), (out,) = reach(star, RuleOptions()), reach(star, BAND)
    (l, u), (low, high) = ([np.ravel(end) for end in s.bounds()] for s in (box, out))
    slack = _CUT * (u - l) + 1e-7 * (1.0 + np.abs(l) + np.abs(u))
    assert np.all(low >= l - slack) and np.all(high <= u + slack)


@pytest.mark.parametrize("excess, rows", [(0.9 * _CUT, 0), (1.1 * _CUT, 2)])
def test_a_row_cuts_only_what_passes_the_interval_by_a_share_of_it(excess, rows):
    """A line of width 2 around an interval that is a little narrower. For a
    small input set nearly every entry of a layer is of this kind, and a row
    for each filled the memory of a run."""
    line = Star._trusted(np.array([[0.0, 1.0]]), np.zeros((0, 1)), np.zeros((0, 1)), -np.ones((1, 1)),
                         np.ones((1, 1)), rounding_radius=np.zeros(1))
    end = np.array([1.0 / (1.0 + 2.0 * excess)])       # 1 is past it by the share `excess` of the width 2 end
    out = band_star(line, np.zeros(1), -end, end)
    assert out.C.shape[0] == rows


def test_a_wide_input_gives_the_range_of_the_function():
    """Sigmoid over [-60, 60] stays in [0, 1] and Softmax too, although the
    affine form alone would leave the interval."""
    for op in ("Sigmoid", "Softmax", "Erf", "LayerNorm"):
        (out,) = _OPS[op][0](_star(np.zeros(6), np.full(6, 60.0), None), BAND)
        low, high = (np.ravel(end) for end in out.bounds())
        least, most = {"Sigmoid": (0, 1), "Softmax": (0, 1), "Erf": (-1, 1),
                       "LayerNorm": (-np.sqrt(2), np.sqrt(2))}[op]
        assert np.all(low >= least - 1e-6) and np.all(high <= most + 1e-6), op


@pytest.mark.parametrize("scale", [-0.5, 3.0, 0.1])
def test_a_scaled_product(scale):
    """The factor that a MatMul rule takes from the graph, here with 0.1 as a
    float64 number."""
    star = _star(*_INPUTS["0.5"])
    (out,) = _two('MatMul', shapes=((2, 2), (2, 2)), constants={"scale": scale})(star, BAND)
    holds = rational.Membership(_with_its_input(star, out))
    for a in _points(star, np.random.default_rng(1)):
        x = _exact_x(star, a)
        assert holds(x + [Fraction(scale) * v for v in _exact_y(_matmul, x)])


def test_the_curvature_bounds_of_sigmoid_and_tanh():
    """|f''| at 60 digits on a grid of each interval is below the bound of the
    interval, and the bound is taken where the interval is a point far out."""
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(-6, 6, 60), [-1.3170, 1.3169, 0.6584, 0.0, -40.0, 3.0, 20.0]])
    q = p + np.concatenate([10.0 ** rng.uniform(-6, 1, 60), [0.0, 1e-3, 1e-3, 0.0, 1.0, 0.0, 0.0]])
    second = {"Sigmoid": lambda x: MP.tanh(abs(x) / 2) / (4 * MP.cosh(x / 2) ** 2),
              "Tanh": lambda x: 2 * MP.tanh(abs(x)) / MP.cosh(x) ** 2}
    for name, smooth in (("Sigmoid", _SMOOTH_SIGMOID), ("Tanh", _SMOOTH_TANH)):
        bound = smooth.curvature(p, q)
        for k in range(p.size):
            size = max(second[name](MP.mpf(p[k]) + (MP.mpf(q[k]) - MP.mpf(p[k])) * t / 40) for t in range(41))
            assert size <= MP.mpf(bound[k]) * (1 + MP.mpf(2) ** -20), (name, p[k], q[k])
        assert bound[-1] <= 1.0001 * second[name](MP.mpf(20))


@pytest.mark.parametrize("half", [0.5, 2.0, 6.0])
def test_a_softmax_of_two_classes_whose_probability_crosses_one_half(half):
    """The slope p (1 - p) is 1/4 at p = 1/2, above its values at both ends
    of the range of p. With one logit fixed and the other in [-half, half] the
    two ends agree, so a bound from the ends alone leaves no rest at all."""
    star = Star(np.array([[0.0, half], [0.0, 0.0]]), np.zeros((0, 1)), np.zeros((0, 1)),
                -np.ones((1, 1)), np.ones((1, 1)))
    (out,) = _one('Softmax', nn.Softmax(-1), shapes=((1, 2),))(star, BAND)
    holds = rational.Membership(_with_its_input(star, out))
    for t in np.linspace(-1.0, 1.0, 17):
        x = _exact_x(star, [t])
        assert holds(x + _exact_y(_softmax, x)), t


def test_the_lines_around_the_inverse_root_touch_the_graph():
    """The chord of 1 / sqrt(x) on [l, u] lies above the graph, and the lower
    line has to stay below it at the point where the graph has the slope of
    the chord, which is no knot of the lines. On the widest ranges the curvature
    at the two ends of a step differs so much that the wrong end is noticed."""
    l = np.array([1e-6, 0.3, 1.0, 5.0, 1e4])
    for u in (l * (1 + 2.0 ** -20), 1.5 * l, 100.0 * l, 1e9 * l):
        lines = _INVERSE_ROOT.lines(l, u)
        (slope, below, _), (_, above, _) = lines.lower[0], lines.upper[0]
        for k in range(l.size):
            s, a, b = (MP.mpf(float(v[k])) for v in (slope, below, above))
            touch = (-2 * s) ** (MP.mpf(-2) / 3)
            for p in (MP.mpf(float(l[k])), MP.mpf(float(u[k])), touch):
                rest = 1 / MP.sqrt(p) - s * p
                assert a <= rest <= b, (l[k], u[k], p)
            if u[k] > 1.5 * l[k]:
                continue            # the knots are too far apart to be close
            p = MP.mpf(float(l[k]))
            gap = (1 / MP.sqrt(p) - s * p) - (1 / MP.sqrt(touch) - s * touch)
            assert b - a <= MP.mpf('1.01') * gap + MP.mpf('1e-14') / MP.sqrt(p)


@pytest.mark.parametrize("given", ["2^-40", "0.5", "0.5, cut"])
@pytest.mark.parametrize("left, right", [((2, 1, 2, 3), (2, 3, 1)), ((3, 2), (2, 2, 4)), ((1, 4), (3, 4, 2))])
def test_a_product_with_batch_axes_and_three_different_sizes(left, right, given):
    """Rows, inner size, columns and batch differ, so an index of one axis
    that is used for another gives a wrong entry. The operands are random
    affine maps of the input with entries that are multiples of 1/4."""
    rng = np.random.default_rng(3)
    maps = [rng.integers(-4, 5, (int(np.prod(shape)), 6)) / 4.0 for shape in (left, right)]
    star = _star(*_INPUTS[given])
    (out,) = _two('MatMul', *maps, shapes=(left, right))(star, BAND)
    holds = rational.Membership(_with_its_input(star, out))
    for a in _points(star, np.random.default_rng(0), n=5):
        x = _exact_x(star, a)
        p, q = (np.array([sum(Fraction(w) * v for w, v in zip(row, x)) for row in M], dtype=object).reshape(shape)
                for M, shape in zip(maps, (left, right)))
        assert holds(x + list(np.matmul(p, q).ravel()))


def test_the_shift_to_the_middle_of_the_ranges_keeps_its_rounding():
    """x - c for 200 centers v whose difference to c is not a float64 number.
    The exact difference lies within the radius of the shifted star, and the
    radius of the star itself is not enough. The softmax cells do not show
    a missing term: the bound on the affine map that follows hides it."""
    rng = np.random.default_rng(6)
    v, c, radius = rng.uniform(1e6, 1e8, 200), rng.uniform(-1.0, 1.0, 200), np.full(200, 2.0 ** -60)
    out = _shifted(Star._trusted(v[:, None], np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((0, 1)), np.zeros((0, 1)),
                                 rounding_radius=radius), c)
    off = [abs(Fraction(a) - Fraction(b) - Fraction(s)) for a, b, s in zip(v, c, out.V[:, 0])]
    assert all(o + Fraction(r) <= Fraction(w) for o, r, w in zip(off, radius, out.rounding_radius.ravel()))
    assert sum(o > Fraction(2.0 ** -60) for o in off) > 100


@pytest.mark.parametrize("op", list(_OPS))
def test_a_predicate_box_far_from_zero(op):
    """x = v + 2^-20 a with a in 2^46 -+ 1. The stored center v is about
    -2^26 and lies far outside the set. Every rounding of the center, about
    2^-27, is then far above the second-order rest, about 2^-40."""
    reach, f = _OPS[op]
    rng = np.random.default_rng(2)
    for _ in range(8):
        center = rng.uniform(-2.0, 2.0, 6)
        V = np.hstack([(center - 2.0 ** 26)[:, None], np.eye(6) * 2.0 ** -20])
        star = Star(V, np.zeros((0, 6)), np.zeros((0, 1)), np.full((6, 1), 2.0 ** 46 - 1), np.full((6, 1), 2.0 ** 46 + 1))
        (out,) = reach(star, BAND)
        holds = rational.Membership(_with_its_input(star, out))
        for a in 2.0 ** 46 + np.vstack([rng.choice([-1.0, 1.0], (6, 6)), rng.integers(-4, 5, (6, 6)) / 4.0]):
            x = _exact_x(star, a)
            assert holds(x + _exact_y(f, x))


@pytest.mark.parametrize("given", ["2^-40", "0.01", "0.5", "0.5, cut", "8"])
@pytest.mark.parametrize("ranges", ["estimate", "lp"])
def test_a_softmax_under_a_causal_mask(given, ranges):
    """An attention mask adds the least float32 number, -3.4e38, to the logits
    of later tokens. The rounding radius of such a logit is about 4e22, far
    above everything else, and its probability is 0. The other entries must
    keep the tie to their logits."""
    star = _star(*_INPUTS[given])
    mask = np.array([0.0, -1.0, -1.0, 0.0, 0.0, -1.0]) * float(np.finfo(np.float32).max)
    masked = star.affine_map(np.eye(6), mask)
    assert masked.rounding_radius[1] > 1e20
    reach, f = _OPS["Softmax"]
    (out,) = reach(masked, RuleOptions(smooth_method='band', ranges=ranges))
    holds = rational.Membership(_with_its_input(masked, out))
    for a in _points(star, np.random.default_rng(0)):
        x = [v + Fraction(m) for v, m in zip(_exact_x(star, a), mask)]
        assert holds(x + _exact_y(f, x))
    low, high = (np.ravel(end) for end in out.estimate_bounds())
    assert np.all(np.abs([low[[1, 2, 5]], high[[1, 2, 5]]]) < 1e-9)
    if given == "0.01":
        p = 1 / (1 + np.exp(_CENTER[4] - _CENTER[3]))
        assert high[3] - low[3] < 1.03 * 2 * 0.02 * p * (1 - p)          # 1.0 is the linear map


@pytest.mark.parametrize("given", list(_INPUTS))
@pytest.mark.parametrize("layer, a, b", [
    (OnnxClip(min_val=-0.5), -0.5, None), (OnnxClip(max_val=0.25), None, 0.25),
    (nn.Hardtanh(-0.5, 0.25), -0.5, 0.25), (nn.ReLU6(), 0.0, 6.0)], ids=["no upper", "no lower", "Hardtanh", "ReLU6"])
def test_the_other_forms_of_a_clip(layer, a, b, given):
    star = _star(*_INPUTS[given])
    (out,) = _one('Clip', layer, shapes=_FLAT)(star, BAND)
    holds = rational.Membership(_with_its_input(star, out))
    for point in _points(star, np.random.default_rng(0)):
        x = _exact_x(star, point)
        y = [v if a is None else max(v, Fraction(a)) for v in x]
        assert holds(x + [v if b is None else min(v, Fraction(b)) for v in y])


@pytest.mark.parametrize("given", ["2^-40", "0.5, cut", "8"])
@pytest.mark.parametrize("op", ["Sigmoid", "Tanh", "GELU", "SiLU", "Erf", "Clip", "LayerNorm", "RMSNorm"])
def test_an_image_set(op, given):
    """An ImageStar stores height, width, channel; the tensor of the layer is
    batch, channel, height, width, here (1, 2, 1, 3), and the norms run over the width."""
    star = _star(*_INPUTS[given])
    layer = {"Sigmoid": nn.Sigmoid(), "Tanh": nn.Tanh(), "GELU": nn.GELU(), "SiLU": nn.SiLU(), "Clip": OnnxClip(-1.0, 2.0),
             "LayerNorm": nn.LayerNorm(3, eps=_EPS, elementwise_affine=False), "RMSNorm": RMSNorm([-1], _EPS)}.get(op)
    (out,) = RULES[(op, ImageStar, 'approx')](layer, [ImageStar._from_star(star, 1, 3, 2)], NodeInputs(
        shapes=((1, 2, 1, 3),), dtype='float64'), BAND)
    assert isinstance(out, ImageStar)
    holds = rational.Membership(_with_its_input(star, out.to_star()))
    for a in _points(star, np.random.default_rng(0), n=8):
        x = _exact_x(star, a)
        y = _exact_y(_OPS[op][1], x[0::2] + x[1::2])            # channel 0, then channel 1
        assert holds(x + [y[c * 3 + w] for w in range(3) for c in range(2)])


# --------------------------------------------------------------------------- #
# band_star                                                                     #
# --------------------------------------------------------------------------- #
def test_band_star_holds_every_value_within_error_and_interval():
    """Each entry is of one kind: inside its interval, cut above, cut below,
    cut on both sides, an error above half the interval, an error that is not
    finite, an error of 0, and an interval of one point. For a value x of the
    affine part, every y with |y - x| <= error in [low, high] is held, and a
    y outside of [low, high] is not."""
    n = 8
    line = Star._trusted(np.column_stack([np.zeros(n), np.ones(n)]), np.zeros((0, 1)), np.zeros((0, 1)),
                         -np.ones((1, 1)), np.ones((1, 1)), rounding_radius=np.full(n, 2.0 ** -30))
    error = np.array([0.25, 0.25, 0.25, 0.25, 4.0, np.inf, 0.0, 0.25])
    low = np.array([-2.0, -2.0, -0.5, -0.5, -1.0, -1.0, -2.0, 0.5])
    high = np.array([2.0, 0.5, 2.0, 0.5, 1.0, 1.0, 2.0, 0.5])
    out = band_star(line, error, low, high)
    assert out.C.shape[0] == 4                       # one row per cut
    assert np.all(out.rounding_radius[[0, 1, 2, 3, 4, 5]] == 0.0)          # in the new variables
    holds = rational.Membership(rational.star(out))
    for t in np.linspace(-1.0, 1.0, 9):
        least = np.maximum(low, t - np.minimum(error, 100.0))
        most = np.minimum(high, t + np.minimum(error, 100.0))
        if np.any(least > most):
            # A value of the affine part this far from [low, high] belongs to no y.
            keep = least <= most
            least, most = np.where(keep, least, np.clip(t, low, high)), np.where(keep, most, np.clip(t, low, high))
            if not np.all(keep[:7]):
                continue
        for y in (least, most, 0.5 * (least + most)):
            assert holds([Fraction(v) for v in y]), (t, y)
    ends = [np.ravel(end) for end in out.bounds()]
    assert np.all(ends[0] >= low - 1e-6) and np.all(ends[1] <= high + 1e-6)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_cut_of_an_entry_without_a_variable_leaves_room_for_its_radius(side):
    """An error of 0 and a line with the radius 2^-45: the entry keeps the
    radius. The exact value 1/2 has a stored value up to 2^-45 further out,
    which the row that cuts the entry to [-1/2, 1/2] must not exclude. A
    second entry, the variable itself, pins that stored value."""
    radius = 2.0 ** -45
    line = Star._trusted(np.array([[0.0, 1.0], [0.0, 1.0]]), np.zeros((0, 1)), np.zeros((0, 1)),
                         -np.ones((1, 1)), np.ones((1, 1)), rounding_radius=np.array([radius, 0.0]))
    out = band_star(line, np.zeros(2), np.array([-0.5, -2.0]), np.array([0.5, 2.0]))
    assert out.num_generators == 1 and out.C.shape[0] == 2 and out.rounding_radius[0] == radius
    holds = rational.Membership(rational.star(out))
    assert holds([Fraction(side) / 2, Fraction(side) * (Fraction(1, 2) + Fraction(radius))])
    assert not holds([Fraction(side) / 2, Fraction(side) * (Fraction(1, 2) + 3 * Fraction(radius))])


# --------------------------------------------------------------------------- #
# The option                                                                    #
# --------------------------------------------------------------------------- #
def test_an_unknown_method_is_refused_and_the_default_is_unchanged():
    for make in (RuleOptions, lambda **k: n2v.ReachConfig(method='approx', **k)):
        assert make().smooth_method == 'standard'
        with pytest.raises(ValueError, match="smooth_method"):
            make(smooth_method='bands')
    star = _star(*_INPUTS["0.5"])
    for op in ("Softmax", "MatMul"):                 # new variables only
        (out,) = _OPS[op][0](star, RuleOptions())
        assert not np.any(out.V[:, 1]) and out.num_generators != star.num_generators


def test_ranges_without_an_end():
    """A star without a predicate box and without rows has no finite range.
    The curves fall back to their rows and Softmax to the box; a product of
    such stars is refused, as under 'standard'."""
    star = Star(np.column_stack([_CENTER, np.eye(6)[:, :2]]), np.zeros((0, 2)), np.zeros((0, 1)))
    for op in ("Sigmoid", "GELU", "Softmax", "LayerNorm"):
        reach, f = _OPS[op]
        (out,) = reach(star, BAND)
        x = _exact_x(star, [3.0, -7.0])
        assert rational.Membership(rational.star(out))(_exact_y(f, x)), op
    with pytest.raises(ValueError):
        _OPS["MatMul"][0](star, BAND)


# --------------------------------------------------------------------------- #
# An attention block                                                            #
# --------------------------------------------------------------------------- #
def _block(tmp_path, seed=0, tokens=3, width=4, layers=1):
    """x -> h = x + softmax(Q K^T / 2) V W, y = h + (g A * sigmoid(g B)) C with
    g = LayerNorm(h): a transformer layer with one head and a gated MLP. (No
    SiLU: onnxruntime fuses it to an operator without a float64 kernel.)"""
    rng = np.random.default_rng(seed)
    inits, nodes, h = {"half": np.array(0.5), "one": np.ones(width), "zero": np.zeros(width)}, [], "X"
    for k in range(layers):
        inits.update({f"{name}{k}": rng.normal(size=(width, width)) / np.sqrt(width) for name in "QKVWABC"})
        out = "Y" if k == layers - 1 else f"x{k}"
        for op, given, name, more in (
                ("MatMul", [h, f"Q{k}"], "q", {}), ("MatMul", [h, f"K{k}"], "k", {}), ("MatMul", [h, f"V{k}"], "v", {}),
                ("Transpose", ["k"], "kt", {"perm": [0, 2, 1]}), ("MatMul", ["q", "kt"], "s0", {}),
                ("Mul", ["s0", "half"], "s", {}), ("Softmax", ["s"], "p", {"axis": -1}), ("MatMul", ["p", "v"], "a0", {}),
                ("MatMul", ["a0", f"W{k}"], "a", {}), ("Add", [h, "a"], "h", {}),
                ("LayerNormalization", ["h", "one", "zero"], "g", {"axis": -1, "epsilon": 1e-5}),
                ("MatMul", ["g", f"A{k}"], "m0", {}), ("MatMul", ["g", f"B{k}"], "m1", {}), ("Sigmoid", ["m1"], "m2", {}),
                ("Mul", ["m0", "m2"], "m3", {}), ("MatMul", ["m3", f"C{k}"], "m", {}), ("Add", ["h", "m"], out, {})):
            local = {"q", "k", "v", "kt", "s0", "s", "p", "a0", "a", "h", "g", "m0", "m1", "m2", "m3", "m"}
            names = [f"{g}_{k}" if g in local else g for g in given]
            nodes.append(helper.make_node(op, names, [name if name == out else f"{name}_{k}"], **more))
        h = out
    shape = [1, tokens, width]
    return save_onnx(tmp_path, nodes, shape, shape, inits=inits, in_type="DOUBLE", out_type="DOUBLE",
                     opset=17), shape


def test_two_branches_that_meet_in_a_product_do_not_share_their_new_variables(tmp_path):
    """Y = f(X) g(X)^T with f = X (6 - X), g = X (X - 6) = -f and X in
    3 -+ 1/2. Around 3 both are flat, so the band of either branch is a
    constant plus a new variable in [-1, 1] times 1/4 per entry, without a row:
    the two predicate systems look the same. The errors of f and g have
    opposite signs at every X and add up in the product, up to 18 per entry
    of Y. Read as one set of variables they would cancel, and what remains is
    the rest of the product, 1/4 per entry."""
    node = helper.make_node
    nodes = [node("Sub", ["six", "X"], ["a"]), node("Mul", ["X", "a"], ["f"]), node("Sub", ["X", "six"], ["b"]),
             node("Mul", ["X", "b"], ["g"]), node("Transpose", ["g"], ["t"], perm=[0, 2, 1]),
             node("MatMul", ["f", "t"], ["Y"])]
    path = save_onnx(tmp_path, nodes, [1, 2, 4], [1, 2, 2], inits={"six": np.array(6.0)}, in_type="DOUBLE",
                     out_type="DOUBLE")
    lo, hi = np.full(8, 2.5), np.full(8, 3.5)
    (out,) = NeuralNetwork.from_onnx(path).reach(flat_set("Star", lo, hi), method="approx", smooth_method="band")
    assert_covered([out], replay_onnx(path, samples(lo, hi), [1, 2, 4]), "a product of two branches")


def test_a_matrix_product_counts_as_a_node_that_joins_branches(tmp_path):
    """The default rule returns new variables, so it holds whatever its
    operands share. The band reads the systems of its operands, so a graph
    whose only node with two computed operands is a MatMul needs the tags."""
    node = helper.make_node
    nodes = [node("Sigmoid", ["X"], ["f"]), node("Tanh", ["X"], ["g"]), node("Transpose", ["g"], ["t"], perm=[0, 2, 1]),
             node("MatMul", ["f", "t"], ["Y"])]
    path = save_onnx(tmp_path, nodes, [1, 2, 4], [1, 2, 2], inits={}, in_type="DOUBLE", out_type="DOUBLE")
    assert _graph_joins_branches(NeuralNetwork.from_onnx(path).graph, set())


def _linear_width(path, shape, center, eps):
    """The output widths of the linearized network, by central differences."""
    steps = [center + s * 1e-5 * row for row in np.eye(center.size) for s in (1, -1)]
    y = np.array([np.ravel(v) for v in replay_onnx(path, steps, shape)])
    return 2 * eps * np.abs((y[::2] - y[1::2]) / 2e-5).sum(axis=0)


def _width(s):
    low, high = s.estimate_bounds()
    return float(np.mean(high - low))


@pytest.mark.parametrize("eps", [1e-3, 0.03, 1.0])
def test_a_transformer_layer_is_held_and_tight(tmp_path, eps):
    """Every output of a member point is held. At the small radius the mean
    output width is within 5 % of that of the linearized layer, where the
    rules under 'standard' are at least three times as wide."""
    path, shape = _block(tmp_path)
    center = np.random.default_rng(1).normal(size=int(np.prod(shape)))
    given = flat_set("Star", center - eps, center + eps)
    net = NeuralNetwork.from_onnx(path)
    (out,) = net.reach(given, method="approx", smooth_method="band")
    assert_covered([out], replay_onnx(path, samples(center - eps, center + eps), shape), f"transformer layer, eps {eps}")
    if eps == 1e-3:
        linear = np.mean(_linear_width(path, shape, center, eps))
        assert _width(out) < 1.05 * linear
        assert _width(net.reach(given, method="approx")[0]) > 3.0 * linear


def test_rounding_does_not_build_up_with_depth(tmp_path):
    """Six layers on a set so small that nothing but rounding can make the
    result wider than the linearized network. A rounding radius that every
    linear map carries on in absolute value grows by a factor of 100 to 1000
    per layer here and ends above the width of the output."""
    path, shape = _block(tmp_path, layers=6)
    center = np.random.default_rng(1).normal(size=int(np.prod(shape)))
    eps = 1e-8
    (out,) = NeuralNetwork.from_onnx(path).reach(
        flat_set("Star", center - eps, center + eps), method="approx", smooth_method="band")
    assert _width(out) < 1.1 * np.mean(_linear_width(path, shape, center, eps))
    assert np.max(out.rounding_radius) < 1e-3 * eps
