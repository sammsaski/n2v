"""GELU, SiLU, Erf, Sqrt, Reciprocal and Clip: the reach set of one entry holds the graph
of the function (rules of n2v/reachability/layers/_curve.py).

The reference is ``tests/_oracles/interval_proof.py``, a proof in rationals
for every point of a range, with the functions enclosed by mpmath intervals
at 100 bits. mpmath has no interval erf; ``_erf_at`` below sums the series of
positive terms of erf and adds a bound of its tail. For a Star the proof is
about the rows: every point (x, f(x)) satisfies them over the predicate
variables that the output shares with its input.

GELU-erf is GELU as a file spells it, 0.5 x (1 + erf(x / c)) with c the float32
number next to the square root of 2. It differs from GELU by up to 5e-9, which
the proof on one value tells apart.

GELU and SiLU fall and then rise. Their families hold ranges with the
minimum inside, at an end and outside, ranges around the two inflection
points (wide and very narrow), ranges in both tails, wide ones, and wide ones that
begin or end just beside 0: a tangent from the bent end must hold down to there.

Sqrt is proved over x where the range is away from 0. The lowest quarter of a
range that starts at 0 is proved over the value y, on the curve (y^2, y): the
slope of the square root has no bound at 0, that of the square does. Clip is linear
between its kinks, so its graph lies in a convex set when the points at the
ends and at the kinks do, and those are checked in rationals.
"""

import math
from fractions import Fraction
from functools import lru_cache

import mpmath
import numpy as np
import pytest
import torch
import torch.nn as nn
from onnx2torch.node_converters.activations import OnnxErf
from onnx2torch.node_converters.clip import OnnxClip
from onnx2torch.node_converters.pow import OnnxSqrt
from onnx2torch.node_converters.reciprocal import OnnxReciprocal

from n2v.errors import UnsupportedError
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.nn.reach import reach_pytorch_model
from n2v.reachability.layers.erf import ERF
from n2v.reachability.layers.gelu import GELU, GELU_TANH, _function, _scaled_gelu
from n2v.reachability.layers.silu import SILU
from n2v.sets import Box, Star, Zono
from n2v.utils.erf_gelu import ErfGELU
from tests._oracles import interval_proof as proof
from tests._oracles import rational
from tests.cell_support import assert_covered, replay_torch, samples
from tests.contracts.test_smooth_rounding import _ends, _input, _with_its_input

IV = proof.IV
KINDS = ("Star", "Zono", "Box")
BOXES = 6000


# --------------------------------------------------------------------------- #
# The functions in interval arithmetic                                          #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def _erf_at(raw):
    """erf at one binary number, as an interval:
    2 / sqrt(pi) exp(-x^2) sum_n 2^n x^(2n+1) / (1 3 5 ... (2n+1)). The ratio
    of a term to the one before is 2 x^2 / (2n + 1); once it is below 1/2, the
    tail is less than the last term added."""
    x = IV.make_mpf(raw)
    if x == 0:
        return IV.mpf(0)
    term = total = abs(x)
    square, n = x * x, 0
    while True:
        n += 1
        ratio = 2 * square / (2 * n + 1)
        term = term * ratio
        total = total + term
        if ratio.b < 0.5 and term.b < total.a * mpmath.mpf(2) ** -110:
            break
    total = IV.mpf([total.a, (total + term).b])
    value = 2 / IV.sqrt(IV.pi) * IV.exp(-square) * total
    return value if x.a > 0 else -value


def _increasing(at):
    """The interval function of an increasing one, from its values at points."""
    def on(t):
        t = IV.mpf(t)
        return IV.mpf([at(IV.mpf(t.a)).a, at(IV.mpf(t.b)).b])
    return on


_erf = _increasing(lambda t: _erf_at(t._mpi_))
_sigmoid = _increasing(lambda t: 1 / (1 + IV.exp(-t)))


def _density(t):
    """exp(-t^2 / 2) / sqrt(2 pi)."""
    return IV.exp(-t ** 2 / 2) / IV.sqrt(2 * IV.pi)


def _probability(t):
    """The distribution function of the standard normal distribution."""
    return (1 + _erf(t / IV.sqrt(2))) / 2


_C = IV.mpf(44715) / 10 ** 6


def _inner(t):
    """2 g(t) of the tanh approximation of GELU."""
    return 2 * IV.sqrt(2 / IV.pi) * (t + _C * t ** 3)


def _inner_slope(t):
    return 2 * IV.sqrt(2 / IV.pi) * (1 + 3 * _C * t ** 2)


def _bell(z):
    """The derivative of the sigmoid."""
    return _sigmoid(z) * _sigmoid(-z)


_ROOT_32 = float(np.float32(2.0 ** 0.5))
_K = IV.sqrt(2) / IV.mpf(_ROOT_32)

FUNCTIONS = {
    "GELU": (nn.GELU, lambda t: t * _probability(t),
             lambda t: _probability(t) + t * _density(t)),
    "GELU-erf": (lambda: ErfGELU(_ROOT_32, divides=True), lambda t: t * _probability(_K * t),
                 lambda t: _probability(_K * t) + _K * t * _density(_K * t)),
    "GELU-tanh": (lambda: nn.GELU(approximate="tanh"), lambda t: t * _sigmoid(_inner(t)),
                  lambda t: _sigmoid(_inner(t)) + t * _bell(_inner(t)) * _inner_slope(t)),
    "SiLU": (nn.SiLU, lambda t: t * _sigmoid(t), lambda t: _sigmoid(t) + t * _bell(t)),
    "Erf": (OnnxErf, _erf, lambda t: 2 / IV.sqrt(IV.pi) * IV.exp(-t ** 2)),
}
# The second derivatives, for the bounds the rules rely on.
SECOND = {
    "GELU": (GELU, lambda t: _density(t) * (2 - t ** 2)),
    "GELU-erf": (_function(ErfGELU(_ROOT_32, divides=True)), lambda t: _K * _density(_K * t) * (2 - (_K * t) ** 2)),
    "GELU-tanh": (GELU_TANH, lambda t: (
        2 * _bell(_inner(t)) * _inner_slope(t)
        + t * (_bell(_inner(t)) * (1 - 2 * _sigmoid(_inner(t))) * _inner_slope(t) ** 2
               + _bell(_inner(t)) * 12 * IV.sqrt(2 / IV.pi) * _C * t))),
    "SiLU": (SILU, lambda t: _bell(t) * (2 + t * (1 - 2 * _sigmoid(t)))),
    "Erf": (ERF, lambda t: -4 / IV.sqrt(IV.pi) * t * IV.exp(-t ** 2)),
}
_LOWEST = {"GELU": -0.7517915246935645, "GELU-erf": -0.7517915118, "GELU-tanh": -0.7524614220710163,
           "SiLU": -1.278464542761074, "Erf": 0.0}
_BENDS = {"GELU": 2.0 ** 0.5, "GELU-erf": _ROOT_32, "GELU-tanh": 1.45, "SiLU": 2.399357280520, "Erf": 0.0}


def _ranges_of(name):
    """The family of ranges (module docstring)."""
    m, k = _LOWEST[name], _BENDS[name]
    return [
        (m - 0.5, m + 0.5), (m - 2.0, m + 0.1), (m - 0.01, m + 3.0), (m, m + 1.0), (m - 1.0, m),
        (m - 2.0 ** -20, m + 2.0 ** -20),
        (-k - 0.5, -k + 0.5), (k - 0.5, k + 0.5), (-k, k), (-2.0 ** -20, 2.0 ** -20),
        (0.0, 1.0), (-1.0, 0.0), (0.1, 0.3), (-0.5, 0.25),
        (3.0, 6.0), (-6.0, -3.0), (-5.0, 5.0),
        (2.0 ** -13, 5.0), (-5.0, -2.0 ** -13), (k - 2.0 ** -20, k + 2.0 ** -20), (-k - 2.0 ** -20, -k + 2.0 ** -20),
        # where a function is closer to its asymptote than the 100 bits of the
        # proof tell, no proof is possible
        *{"Erf": [(-6.0, 6.0)], "GELU-tanh": [(-9.0, -7.0), (-9.0, 5.0)]}.get(
            name, [(-9.0, -7.0), (-9.0, 30.0)]),
    ]


def _unproved(module, pieces, kind, lo, hi):
    """None when the reach set of the module on [lo, hi] is proved to hold the
    function, else what the proof found. ``pieces`` maps the exact ends of the
    input to the proofs that together cover it: triples (enclosure of the
    value and of the graph, low, high)."""
    input_set = _input(kind, lo, hi)
    method = "exact" if kind == "Box" and isinstance(module, (OnnxSqrt, OnnxReciprocal)) else "approx"
    sets = reach_layer(module, [input_set], method)
    assert sets, "no reach sets"
    if kind == "Star":
        computed = [_with_its_input(input_set, s) for s in sets]
    elif kind == "Zono":
        computed = [rational.star(s) for s in sets]
    else:
        computed = [rational.interval(s.lb.ravel(), s.ub.ravel()) for s in sets]
    for enclose, low, high in pieces(*_ends(input_set)):
        result = proof.prove(enclose[kind == "Star"], [low], [high], *computed, max_boxes=BOXES,
                             min_width=max(high - low, Fraction(1, 2 ** 60)) / 2 ** 45)
        if not result.proved:
            return f"[{lo!r}, {hi!r}]: {result}"
    return None


def _whole(name):
    """One proof over the whole range, for a function of FUNCTIONS."""
    f = proof.chain(proof.smooth(*FUNCTIONS[name][1:]))
    return lambda low, high: [((f, proof.graph(f)), low, high)]


# --------------------------------------------------------------------------- #
# GELU, SiLU and Erf                                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", list(FUNCTIONS))
def test_a_curve_is_held_on_every_range(name, kind):
    """Soundness test. Catches an end of the range taken for the minimum of
    GELU or SiLU, a tangent used on the side where the function bends the
    other way, an intercept that leaves out what the function does between
    two knots, and a bound rounded inward."""
    make = FUNCTIONS[name][0]
    found = [_unproved(make(), _whole(name), kind, lo, hi) for lo, hi in _ranges_of(name)]
    assert not any(found), f"{name} on {kind}: " + "; ".join(filter(None, found))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", list(FUNCTIONS))
def test_a_curve_on_one_value_holds_the_value(name, kind):
    """Soundness test. An entry with no generator gets f of its value, with
    a radius for the rounding. Catches the value itself, or a value without
    the radius."""
    make = FUNCTIONS[name][0]
    points = (_LOWEST[name], 0.0, 0.1, 1.5, -3.0, 5.0)
    found = [_unproved(make(), _whole(name), kind, x, x) for x in points]
    assert not any(found), f"{name} on {kind}: " + "; ".join(filter(None, found))


@pytest.mark.parametrize("name", list(SECOND))
def test_the_curvature_bound_holds(name):
    """The rules rely on ``curvature(p, q)`` being at least |f''| on [p, q].
    The intervals tile [-12, 12]; each is cut until the interval arithmetic is
    sharp enough. Also checks that wider intervals get no smaller bound."""
    curve, second = SECOND[name]

    def largest(lo, hi, bound, depth=0):
        size = abs(second(IV.mpf([lo, hi]))).b
        if size <= bound:
            return True
        mid = 0.5 * (lo + hi)
        return depth < 40 and largest(lo, mid, bound, depth + 1) and largest(mid, hi, bound, depth + 1)

    ends = np.linspace(-12.0, 12.0, 193)
    bounds = curve.curvature(ends[:-1], ends[1:]) * (1.0 + 2.0 ** -21)
    failed = [(lo, hi) for lo, hi, b in zip(ends[:-1], ends[1:], bounds) if not largest(lo, hi, b)]
    assert not failed, f"{name}: |f''| exceeds the bound on {failed[:3]}"
    rng = np.random.default_rng(0)
    i, j = np.sort(rng.integers(0, 193, size=(2, 500)), axis=0)
    wide = curve.curvature(ends[i], ends[j]) * (1.0 + 2.0 ** -21)
    for a, b, w in zip(i, j, wide):
        assert b == a or w >= np.max(bounds[a:b]) * (1.0 - 2.0 ** -30), (ends[a], ends[b])


def test_the_enclosure_of_a_scaled_gelu_holds_every_scale():
    """x P(k x) for k at both ends and in the middle of a wide range. For the
    constant of a file the range is two units of roundoff wide, less than the
    error allowed for P, so a wrong end shows only here."""
    x = np.linspace(-8.0, 8.0, 65)
    low, high = _scaled_gelu(0.75, 1.25).enclosure(x)
    with mpmath.workprec(300):
        for k in (0.75, 1.0, 1.25):
            exact = [mpmath.mpf(t) * mpmath.erfc(-mpmath.mpf(k) * mpmath.mpf(t) / mpmath.sqrt(2)) / 2 for t in x]
            assert all(l <= y <= h for l, y, h in zip(low, exact, high)), k


@pytest.mark.parametrize("name", list(SECOND))
def test_the_enclosure_of_a_value_holds_it(name):
    """The rules take scipy's erf and ndtr and numpy's exp to be accurate to
    a stated number of digits. Compared with mpmath at 300 bits, on points
    down to where the result underflows."""
    with mpmath.workprec(300):
        c = mpmath.mpf(44715) / 10 ** 6
        exact = {
            "GELU": lambda x: x * mpmath.erfc(-x / mpmath.sqrt(2)) / 2,
            "GELU-erf": lambda x: x * mpmath.erfc(-x / mpmath.mpf(_ROOT_32)) / 2,
            "GELU-tanh": lambda x: x / (1 + mpmath.exp(-2 * mpmath.sqrt(2 / mpmath.pi)
                                                      * (x + c * x ** 3))),
            "SiLU": lambda x: x / (1 + mpmath.exp(-x)),
            "Erf": mpmath.erf,
        }[name]
        rng = np.random.default_rng(1)
        x = np.concatenate([rng.uniform(-45.0, 45.0, 1500), rng.uniform(-2.0, 2.0, 1500),
                            rng.choice([-1.0, 1.0], 300) * 10.0 ** rng.uniform(-300.0, 2.0, 300),
                            [0.0, -800.0, 800.0]])
        low, high = SECOND[name][0].enclosure(x)
        value = SECOND[name][0].value(x)
        for t, a, b, v in zip(x, low, high, value):
            y = exact(mpmath.mpf(float(t)))
            assert mpmath.mpf(float(a)) <= y <= mpmath.mpf(float(b)), (name, t)
            assert a <= v <= b, (name, t)


@pytest.mark.parametrize("name", list(FUNCTIONS))
def test_the_bounds_of_a_curve_are_close(name):
    """Not a soundness test: the bounds of a Box are within 1 % of the width
    of the range of f on a grid, plus 1e-9. Catches a rule that answers with
    the range of the function."""
    make = FUNCTIONS[name][0]
    for lo, hi in _ranges_of(name):
        y = np.array(replay_torch(make(), np.linspace(lo, hi, 4001).reshape(-1, 1), (1, 1)))
        out, = reach_layer(make(), [Box(np.array([[lo]]), np.array([[hi]]))], "approx")
        slack = 0.01 * (y.max() - y.min()) + 1e-9
        assert out.lb.item() >= y.min() - slack and out.ub.item() <= y.max() + slack, (lo, hi)


# --------------------------------------------------------------------------- #
# Sqrt                                                                          #
# --------------------------------------------------------------------------- #
def _root(x, side):
    """A rational at most (side -1) or at least (side 1) the square root."""
    scale = 2 ** 200
    root = Fraction(math.isqrt((x * scale * scale).__floor__()), scale)
    return root if side < 0 or root * root == x else root + Fraction(1, scale)


_SQUARE = proof.chain(proof.power(2))
_VALUE = proof.chain()
_OVER_Y = (_VALUE, lambda box: _SQUARE(box) + _VALUE(box))
_ROOT = proof.chain(proof.smooth(lambda t: IV.sqrt(t), lambda t: 1 / (2 * IV.sqrt(t))))
_OVER_X = (_ROOT, proof.graph(_ROOT))


def _sqrt_pieces(low, high):
    """The proofs that cover [low, high] (module docstring)."""
    if low > 0:
        return [(_OVER_X, low, high)]
    if high == 0:
        return [(_OVER_Y, low, high)]
    y = _root(high / 4, 1)
    return [(_OVER_Y, Fraction(0), y), (_OVER_X, high / 4, high)]


_SQRT_RANGES = [(0.0, 1.0), (0.0, 1e-12), (0.0, 1e6), (1e-6, 1.0), (0.1, 0.3), (1.0, 4.0),
                (2.0, 2.0 + 2.0 ** -20), (1e-10, 3e-10), (100.0, 1e4), (0.0, 0.0), (0.5, 0.5),
                (4.0, 4.0)]


@pytest.mark.parametrize("kind", KINDS)
def test_sqrt_is_held_on_every_range(kind):
    """Soundness test (module docstring). Catches a chord taken for the upper line, a tangent at 0, where there is none, and
    a bound rounded inward."""
    found = [_unproved(OnnxSqrt(), _sqrt_pieces, kind, lo, hi) for lo, hi in _SQRT_RANGES
             if not (kind != "Box" and _below_0(kind, lo, hi))]
    assert not any(found), f"Sqrt on {kind}: " + "; ".join(filter(None, found))


def _below_0(kind, lo, hi):
    """Whether the bounds of the input set reach below 0 by rounding."""
    return np.min(_input(kind, lo, hi).bounds()[0]) < 0.0


@pytest.mark.parametrize("kind", KINDS)
def test_sqrt_refuses_a_negative_number(kind):
    """Catches a rule that clips the range at 0 and answers for a network
    that returns nan."""
    with pytest.raises(UnsupportedError, match="negative"):
        reach_layer(OnnxSqrt(), [_input(kind, -0.1, 1.0)], "approx" if kind != "Box" else "exact")


# --------------------------------------------------------------------------- #
# Reciprocal                                                                    #
# --------------------------------------------------------------------------- #
_RECIPROCAL = proof.chain(proof.smooth(lambda t: 1 / t, lambda t: -1 / t ** 2))
# At 1 the quotient is exact and a line may touch the graph there, which no
# interval enclosure can decide; so 1 is not an end of a range.
_RIGHT = [(0.1, 0.3), (1.1, 4.3), (2.0, 2.0 + 2.0 ** -20), (1e-3, 1.1), (0.7, 0.7), (3.0, 300.0)]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("side", ["positive", "negative"])
def test_reciprocal_is_held_on_every_range(side, kind):
    """Soundness test on both branches of 1 / x. Catches lines of the branch
    x > 0 used below 0 without turning them, a chord taken for the lower
    line, and a bound rounded inward."""
    ranges = _RIGHT if side == "positive" else [(-hi, -lo) for lo, hi in _RIGHT]
    pieces = lambda low, high: [((_RECIPROCAL, proof.graph(_RECIPROCAL)), low, high)]  # noqa: E731
    found = [_unproved(OnnxReciprocal(), pieces, kind, lo, hi) for lo, hi in ranges]
    assert not any(found), f"Reciprocal on {kind}: " + "; ".join(filter(None, found))


@pytest.mark.parametrize("kind", ["Star", "Zono"])
def test_reciprocal_keeps_the_radius_of_an_entry_whose_square_underflows(kind):
    """Soundness test. An entry near 3e-184 that carries a rounding radius, from a difference that cancels. Catches a
    radius divided by a square that is rounded to 0 or below it, which loses the radius and with it the exact value."""
    x, weights = 1.25, np.array([[0.1 + 60 * 2.0 ** -56], [0.1]])
    input_set = _input(kind, x, x).affine_map(weights).affine_map(np.array([[1.0, -1.0]]) * 2.0 ** -560)
    out, = reach_layer(OnnxReciprocal(), [input_set], "approx")
    exact = 1 / ((Fraction(weights[0, 0]) - Fraction(weights[1, 0])) * Fraction(x) * Fraction(2) ** -560)
    low, high = (Fraction(float(np.ravel(end)[0])) for end in out.bounds())
    assert low <= exact <= high


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("lo,hi", [(-0.1, 1.0), (0.0, 1.0), (-1.0, 0.0)])
def test_reciprocal_refuses_a_range_that_holds_0(lo, hi, kind):
    """Catches an answer for a set whose image has no bound."""
    with pytest.raises(UnsupportedError, match="holds 0"):
        reach_layer(OnnxReciprocal(), [_input(kind, lo, hi)], "approx" if kind != "Box" else "exact")


# --------------------------------------------------------------------------- #
# Clip                                                                          #
# --------------------------------------------------------------------------- #
_CLIPS = [(-1.0, 0.5), (0.1, None), (None, -0.3), (0.25, 0.25), (None, None)]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("low,high", _CLIPS)
def test_clip_is_held_on_every_range(low, high, kind):
    """Soundness test. The points of the graph at the ends of the range and
    at the kinks inside it are in the set, decided in rationals."""
    def clip(x):
        x = x if low is None else max(x, Fraction(low))
        return x if high is None else min(x, Fraction(high))

    for lo, hi in [(-2.0, 2.0), (-2.0, 0.0), (0.0, 2.0), (-0.3, 0.1), (1.0, 3.0), (-3.0, -2.0),
                   (-1.0, 0.5), (0.7, 0.7), (-1e5, 1e5)]:
        input_set = _input(kind, lo, hi)
        out, = reach_layer(OnnxClip(low, high), [input_set], "exact" if kind == "Box" else "approx")
        first, last = _ends(input_set)
        kinks = [Fraction(k) for k in (low, high) if k is not None and first < Fraction(k) < last]
        points = [(x, clip(x)) for x in [first, last] + kinks]
        if kind == "Star":
            holds = rational.Membership(_with_its_input(input_set, out))
            missed = [x for x, y in points if not holds([x, y])]
        else:
            computed = rational.star(out) if kind == "Zono" else rational.interval(
                out.lb.ravel(), out.ub.ravel())
            holds = rational.Membership(computed)
            missed = [x for x, y in points if not holds([y])]
        assert not missed, f"Clip({low}, {high}) on {kind} [{lo}, {hi}] misses x = {missed}"


def test_clip_with_crossed_bounds_is_refused():
    """min above max: ONNX and torch then disagree with max(min(x, b), a)."""
    with pytest.raises(UnsupportedError):
        reach_layer(OnnxClip(1.0, 0.0), [_input("Star", -1.0, 2.0)], "approx")


# --------------------------------------------------------------------------- #
# The exact rules of a Box                                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("layer,lo,hi,low,high", [
    (OnnxSqrt(), 4.0, np.inf, 2.0, np.inf), (OnnxReciprocal(), 4.0, np.inf, 0.0, 0.25),
    (OnnxReciprocal(), -np.inf, -4.0, -0.25, 0.0), (OnnxClip(0.0, 10.0), 4.0, np.inf, 4.0, 10.0),
    (OnnxClip(0.0, 10.0), -np.inf, 3.0, 0.0, 3.0)],
    ids=["Sqrt", "Reciprocal", "Reciprocal below 0", "Clip", "Clip to the left"])
def test_an_exact_box_rule_gives_the_image_of_a_half_line(layer, lo, hi, low, high):
    """Exactness test. Catches a rule that is registered as exact and gives the whole range of the function to an
    entry without a finite end. The ends are those of the image up to one step of float64 outward."""
    out, = reach_layer(layer, [_input("Box", lo, hi)], "exact")
    assert np.nextafter(low, -np.inf) <= out.lb.item() <= low
    assert high <= out.ub.item() <= np.nextafter(high, np.inf)


# --------------------------------------------------------------------------- #
# Several entries, a radius on the input, and composition                       #
# --------------------------------------------------------------------------- #
class _Block(nn.Module):
    """x + W2 act(W1 norm(x)) with norm(x) = x / sqrt(mean(x^2) + eps): the
    feed-forward block of a transformer, with the RMSNorm spelled out as an
    ONNX file has it: as a quotient, or as a product with 1 / sqrt(...)."""

    def __init__(self, act, quotient, width=4, hidden=6):
        super().__init__()
        self.quotient = quotient
        self.up, self.act, self.down = nn.Linear(width, hidden), act, nn.Linear(hidden, width)

    def forward(self, x):
        scale = torch.sqrt(torch.mean(x.pow(2), dim=-1, keepdim=True) + 1e-5)
        normed = x / scale if self.quotient else x * (1.0 / scale)
        return x + self.down(self.act(self.up(normed)))


@pytest.mark.parametrize("name", ["GELU", "GELU-erf", "GELU-tanh", "SiLU"])
@pytest.mark.parametrize("kind", ["Star", "Zono", "Box"])
@pytest.mark.parametrize("quotient", [True, False], ids=["quotient", "product"])
def test_a_transformer_block_is_held(name, kind, quotient, tmp_path):
    """The feed-forward block through ``load_onnx``: the outputs of sampled
    inputs are in the reach set. Catches a rule that does not carry the
    rounding radius or the predicate variables of its input, and an entry
    order that differs between rules."""
    from n2v.utils.model_loader import load_onnx
    torch.manual_seed(3)
    block = _Block(FUNCTIONS[name][0](), quotient).eval()
    path = str(tmp_path / "block.onnx")
    torch.onnx.export(block, (torch.ones(1, 4),), path, opset_version=17, dynamo=False)
    model = load_onnx(path)
    lo, hi = np.array([0.4, -0.9, 0.1, 1.0]), np.array([0.6, -0.7, 0.2, 1.1])
    input_set = Box(lo, hi) if kind == "Box" else {"Star": Star, "Zono": Zono}[kind].from_bounds(
        lo.reshape(-1, 1), hi.reshape(-1, 1))
    sets = reach_pytorch_model(model, input_set, method="approx", input_shape=(1, 4))
    outputs = replay_torch(block, samples(lo, hi), (1, 4))
    assert_covered(sets, outputs, f"{name} block on {kind}")
