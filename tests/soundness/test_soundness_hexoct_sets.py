"""Soundness cells for the Hexatope and Octatope set operations.

What the file covers: ``from_bounds``; ``affine_map`` through the Linear
kernel (``reach_layer`` and the model entry); the range queries
(``get_range``, ``get_ranges``, ``get_bounds``, ``get_box``,
``optimize_linear``, ``estimate_range(s)``) with the solvers
'lp' (the certified LP layer) and 'mcf' (min-cost flow on the constraint
graph, through ``UTVPIConstraintSystem.to_dcs`` for an Octatope), each
against the exact range in both directions, on kernels with
and without a negative edge, with two rows on one pair of variables, with no
row, and with a row of infinite bound; their refusals (an unknown solver,
an index outside the set, a constraint system given an index outside it or
a UTVPI row it cannot hold); ``intersect_half_space`` on each kind of row
(a row that is already a difference or UTVPI row, a
scaled one, a general one, two rows, coefficients equal only up to a
tolerance); the ReLU split those cuts serve (``reach_layer`` with and
without a phase solver, and the model entry); ``contains``,
``is_empty_set`` and
``Octatope.sample``. ``to_star`` is in ``test_soundness_to_star.py``. ReLU
cells of other shapes (coupled families, several input sets, a kernel
variable beyond one) belong to ``test_soundness_hexoct_relu.py``.

Oracle. A set means what its stored arrays say, read by ``tests/_oracles``
(``membership.rows``, ``rational.star``) and never by a method of the set:
a Hexatope is ``center + generators x`` for every ``x`` that satisfies each
stored difference row (``x_i - x_j <= b``, ``x_i <= b`` or ``-x_j <= b``);
an Octatope is ``center + generators x`` for every ``x`` that satisfies each
stored UTVPI row. Exact vertices come from ``rational.set_vertices``, exact
ranges are the extremes over them, exact images of piecewise-linear maps from
``rational.affine`` and ``rational.relu``, exact membership from
``rational.Membership`` with zero slack. Every input is dyadic, so the float
arithmetic of the library is exact wherever it has no solver in it.

Slack. A range holds the exact range with zero slack for both solvers: 'lp'
is a bound of the certified LP layer, on the outward side of the optimum,
and 'mcf' is checked on dyadic data. A set returned by a cut or by a ReLU
split holds the exact image with zero slack as well (exact membership): its
rows come from the same LP layer. The other side of an exactness check (a
range no wider than the exact one) allows ``_OUTWARD``: 1e-12 relative for
'mcf', 1e-6 for 'lp'. Only a float64 point that the library computes (a
sample, a point of ``to_star``) is checked by the LP oracle
(``membership.distance``) with the slack ``LP_TOL``.

The 'mcf' option is experimental and not certified, and no reach reads it.
Its registered defects (a query that does not end, a value moved by the
cost shift, a system without rows) carry ``flow_path_bug``.

Layout: all sets are flat; entries are in the network's own order.
"""

import itertools
import multiprocessing
import queue as queue_module
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.sets import Hexatope, Octatope
from n2v.sets.hexatope import DifferenceConstraintSystem
from n2v.sets.octatope import UTVPIConstraint, UTVPIConstraintSystem
from tests._oracles import rational as R
from tests._oracles.membership import LP_TOL, distance
from tests.cell_support import (assert_covered, flat_box, flat_set,
                                reach_model, reach_one_layer, replay_torch,
                                samples, split_cover)
from tests.known_bugs import flow_path_bug

KINDS = ("Hexatope", "Octatope")
SOLVERS = ("lp", "mcf")


# --------------------------------------------------------------------------- #
# Building sets with the public constructors                                    #
# --------------------------------------------------------------------------- #
def _hexatope(center, generators, rows):
    """A Hexatope from its centre, generators (one column per variable) and
    difference rows ``(i, j, b)`` meaning ``x_i - x_j <= b``, with ``None``
    in the place of a variable for the constant 0."""
    generators = np.asarray(generators, dtype=np.float64)
    dcs = DifferenceConstraintSystem(generators.shape[1])
    for i, j, b in rows:
        dcs.add_constraint(i, j, b)
    return Hexatope(np.asarray(center, dtype=np.float64), generators, dcs)


def _octatope(center, generators, rows):
    """An Octatope from its centre, generators and UTVPI rows
    ``(i, j, ai, aj, b)`` meaning ``ai x_i + aj x_j <= b`` (both
    coefficients on ``x_i`` when ``i == j``)."""
    generators = np.asarray(generators, dtype=np.float64)
    utvpi = UTVPIConstraintSystem(generators.shape[1])
    for row in rows:
        utvpi.add_constraint(*row)
    return Octatope(np.asarray(center, dtype=np.float64), generators, utvpi)


def _box_rows(n):
    """Difference rows that give each of the n kernel variables the
    interval [-1, 1]."""
    return [r for i in range(n) for r in ((i, None, 1.0), (None, i, 1.0))]


# The Hexatope kernel of the range cells: the box plus rows that are not
# mirror-symmetric (x0 - x1 <= 1/4, x2 <= 1/2, x0 >= -3/4, x1 - x2 <= 1/2).
# Every bound is non-negative: a negative difference bound with these
# generators makes the min-cost-flow query hang (HEXOCT-10, cell below).
_HEX_ROWS = _box_rows(3) + [(0, 1, 0.25), (2, None, 0.5), (None, 0, 0.75),
                            (1, 2, 0.5)]
_CENTER = [-0.375, 0.5, -1.25]
_HEX_G = [[0.5, -0.25, 0.75],
          [-1.0, 0.5, 0.25],
          [0.25, 0.25, -0.5]]
# The Octatope kernel: the box plus two-variable rows of every sign pattern
# (-x0 - x1 <= 1/2, x1 + x2 <= 3/4, x0 - x2 <= 1/4, -x2 + x1 <= 1) and
# one-variable rows written with ai == 0 (-x2 <= 3/4, x0 <= 1/2).
_OCT_ROWS = ([r for i in range(3) for r in ((i, i, 1, 0, 1.0),
                                            (i, i, -1, 0, 1.0))]
             + [(0, 1, -1, -1, 0.5), (1, 2, 1, 1, 0.75), (0, 2, 1, -1, 0.25),
                (2, 1, -1, 1, 1.0), (0, 2, 0, -1, 0.75), (1, 0, 0, 1, 0.5)])
_OCT_G = [[0.5, -0.25, 0.75],
          [-1.0, 0.5, 0.25],
          [0.25, 0.25, -0.5]]


def _kernel_set(kind, extra=()):
    """The cut set of ``kind`` used by the range and membership cells, with
    the rows ``extra`` after its own."""
    if kind == "Hexatope":
        return _hexatope(_CENTER, _HEX_G, _HEX_ROWS + list(extra))
    return _octatope(_CENTER, _OCT_G, _OCT_ROWS + list(extra))


# --------------------------------------------------------------------------- #
# The exact reference                                                           #
# --------------------------------------------------------------------------- #
def _given_polytope(kind, n, rows):
    """``(A, b)`` of ``A x <= b`` over n variables, written out from rows as
    they are given to a constraint system, by the meaning its
    ``add_constraint`` documents: ``(i, j, b)`` is ``x_i - x_j <= b`` with
    ``None`` for the constant 0, and ``(i, j, ai, aj, b)`` is
    ``ai x_i + aj x_j <= b``. A row with an infinite bound is no row."""
    A, b = [], []
    for row in rows:
        line = [Fraction(0)] * n
        if kind == "Hexatope":
            i, j, bound = row
            if i is not None:
                line[i] += 1
            if j is not None:
                line[j] -= 1
        else:
            i, j, ai, aj, bound = row
            line[i] += ai
            line[j] += aj
        if bound != np.inf:
            A.append(line)
            b.append(Fraction(bound))
    return A, b


def _polytope(s):
    """``(c, G, A, b)``: the set ``{c + G a : A a <= b}`` read from its stored
    arrays by ``rational.star``. A pinned predicate variable (``lb == ub``)
    is replaced by its value; ``A`` holds the stored
    rows and every other finite predicate bound."""
    c, G, C, d, lb, ub = R.star(s)
    n = len(lb)
    pinned = {j: lb[j] for j in range(n)
              if lb[j] is not None and ub[j] is not None and lb[j] == ub[j]}
    free = [j for j in range(n) if j not in pinned]
    c = [ci + sum((row[j] * v for j, v in pinned.items()), Fraction(0))
         for ci, row in zip(c, G)]
    G = [[row[j] for j in free] for row in G]
    A = [[row[j] for j in free] for row in C]
    b = [di - sum((row[j] * v for j, v in pinned.items()), Fraction(0))
         for di, row in zip(d, C)]
    for k, j in enumerate(free):
        unit = [Fraction(int(m == k)) for m in range(len(free))]
        if ub[j] is not None:
            A.append(unit)
            b.append(ub[j])
        if lb[j] is not None:
            A.append([-v for v in unit])
            b.append(-lb[j])
    return c, G, A, b


def _vertices(s):
    """Points whose hull is the set, exact; a test-setup failure when the set
    is empty or unbounded."""
    c, G, A, b = _polytope(s)
    if not A or not R.is_bounded(A):
        pytest.fail("test setup: the set is unbounded")
    found = sorted({tuple(R.dot(row, a) + ci for row, ci in zip(G, c))
                    for a in R.vertices(A, b)})
    if not found:
        pytest.fail("test setup: the set is empty")
    return found


def _exact_ranges(s):
    verts = _vertices(s)
    return ([min(v[i] for v in verts) for i in range(len(verts[0]))],
            [max(v[i] for v in verts) for i in range(len(verts[0]))])


def _pieces(s):
    """The set as one exact piece of ``rational`` (its predicate polytope
    mapped by its own centre and generators)."""
    c, G, A, b = _polytope(s)
    return R.affine(R.polytope(A, b), G, c)


def _assert_range(lo, hi, exact_lo, exact_hi, slack, what):
    """``[lo, hi]`` holds ``[exact_lo, exact_hi]`` entry by entry, one-sided,
    with ``slack`` relative to the size of the exact value (0: exact)."""
    lo = np.asarray(lo, dtype=np.float64).reshape(-1)
    hi = np.asarray(hi, dtype=np.float64).reshape(-1)
    assert lo.size == len(exact_lo) and hi.size == len(exact_hi), (
        f"{what}: {lo.size} and {hi.size} bounds for {len(exact_lo)} entries")
    for i, (a, b, ea, eb) in enumerate(zip(lo, hi, exact_lo, exact_hi)):
        pad_lo = Fraction(slack) * max(1, abs(ea))
        pad_hi = Fraction(slack) * max(1, abs(eb))
        assert np.isfinite(a) and Fraction(float(a)) <= ea + pad_lo, (
            f"{what}: lower bound {a!r} of entry {i} is above the exact "
            f"minimum {float(ea)!r}")
        assert np.isfinite(b) and Fraction(float(b)) >= eb - pad_hi, (
            f"{what}: upper bound {b!r} of entry {i} is below the exact "
            f"maximum {float(eb)!r}")


# How far a range may lie outside the exact range. 'mcf' is network simplex on
# dyadic data: exact up to the float64 class (1e-12 relative, room for a value
# recomputed and rounded outward by one unit in the last place). 'lp' is a
# bound of the certified LP layer, which moves an optimum outward by the
# library's LP pad (1e-7 relative, ``_LP_PAD`` of ``n2v/utils/lpsolver.py``):
# ten times that. Neither forgives a bound inside the exact range.
_OUTWARD = {"mcf": 1e-12, "lp": 1e-6}


def _assert_exact_range(lo, hi, exact_lo, exact_hi, solver, what):
    """``[lo, hi]`` is the exact range: it holds it (zero slack) and lies
    outside it by no more than ``_OUTWARD[solver]``."""
    _assert_range(lo, hi, exact_lo, exact_hi, 0, what)
    lo = np.asarray(lo, dtype=np.float64).reshape(-1)
    hi = np.asarray(hi, dtype=np.float64).reshape(-1)
    out = Fraction(_OUTWARD[solver])
    for i, (a, b, ea, eb) in enumerate(zip(lo, hi, exact_lo, exact_hi)):
        assert Fraction(float(a)) >= ea - out * max(1, abs(ea)), (
            f"{what}: lower bound {a!r} of entry {i} is below the exact "
            f"minimum {float(ea)!r}: the range is not the exact range")
        assert Fraction(float(b)) <= eb + out * max(1, abs(eb)), (
            f"{what}: upper bound {b!r} of entry {i} is above the exact "
            f"maximum {float(eb)!r}: the range is not the exact range")


def _maximal(pieces):
    """The pieces whose image is not inside another piece's image, with the
    vertices of those images (a piece on a kink is a face of a neighbour)."""
    images = [frozenset(p.image()) for p in pieces]
    keep = [i for i, im in enumerate(images)
            if not any(im < other or (im == other and j < i)
                       for j, other in enumerate(images) if j != i)]
    return [sorted(images[i]) for i in keep]


def _assert_image_held(pieces, sets, what):
    """All vertices of each exact piece lie in one returned set, exactly
    (``rational.Membership``, zero slack). A convex set holding the vertices
    of a polytope holds the polytope; a piece spread over several sets
    proves nothing and fails."""
    readers = [R.Membership(R.star(s)) for s in sets]
    images = _maximal(pieces)
    escaped, spread = [], []
    for k, image in enumerate(images):
        if any(all(member(y) for y in image) for member in readers):
            continue
        outside = [y for y in image if not any(m(y) for m in readers)]
        if outside:
            escaped.append((k, [float(v) for v in outside[0]]))
        else:
            spread.append(k)
    assert not escaped, (
        f"{what}: {len(escaped)} of {len(images)} pieces of the exact image "
        f"have a vertex in none of the {len(sets)} returned sets; first: "
        f"piece {escaped[0][0]}, vertex {escaped[0][1]}")
    assert not spread, (
        f"{what}: pieces {spread} of the exact image are spread over several "
        f"returned sets and held by no single one")


def _linear(W, b):
    layer = nn.Linear(len(W[0]), len(W))
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(W, dtype=torch.float32))
        layer.bias.copy_(torch.tensor(b, dtype=torch.float32))
    return layer


def _in_child(fn, limit):
    """``fn()`` computed in a forked child process. ``TimeoutError`` when it
    gives no answer within ``limit`` seconds (the child is killed); a
    ``RuntimeError`` naming the child's exception when it raised."""
    ctx = multiprocessing.get_context("fork")
    answers = ctx.Queue()

    def target():
        try:
            answers.put(("value", fn()))
        except BaseException as error:              # reported to the parent
            answers.put(("error", f"{type(error).__name__}: {error}"))

    process = ctx.Process(target=target, daemon=True)
    process.start()
    try:
        kind, value = answers.get(timeout=limit)
    except queue_module.Empty:
        process.kill()
        process.join()
        raise TimeoutError(f"no answer within {limit} s") from None
    process.join()
    if kind == "error":
        raise RuntimeError(f"the call raised in the child: {value}")
    return value


# --------------------------------------------------------------------------- #
# from_bounds                                                                   #
# --------------------------------------------------------------------------- #
def _corners(lo, hi):
    return [list(p) for p in itertools.product(
        *[sorted({Fraction(float(a)), Fraction(float(b))})
          for a, b in zip(lo, hi)])]


@pytest.mark.parametrize("kind", KINDS)
def test_from_bounds_is_the_box_of_dyadic_bounds(kind):
    """``from_bounds`` on dyadic bounds (four coordinates: straddling,
    positive, negative and one of zero width) is the box itself: every corner
    is a member, exactly, and every vertex of the set lies in the box.
    Catches a generator placed in the column of another variable (that
    coordinate loses its width), a centre computed as (ub - lb) / 2, a half-width halved, and
    a lost or doubled kernel row."""
    lo, hi = flat_box(4, seed=3, zero_width=True)
    s = flat_set(kind, lo, hi)
    member = R.Membership(R.star(s))
    missed = [p for p in _corners(lo, hi) if not member(p)]
    assert not missed, (f"{kind}.from_bounds: {len(missed)} corners of its own "
                        f"box are not members; first {[float(v) for v in missed[0]]}")
    low = [Fraction(float(v)) for v in lo]
    high = [Fraction(float(v)) for v in hi]
    outside = [v for v in _vertices(s)
               if not all(a <= x <= b for a, x, b in zip(low, v, high))]
    assert not outside, (f"{kind}.from_bounds: the set has the vertex "
                         f"{[float(x) for x in outside[0]]} outside the box")


@pytest.mark.parametrize("kind", KINDS)
def test_from_bounds_holds_every_corner_of_a_non_dyadic_box(kind):
    """The promise of ``from_bounds`` for any finite bounds: the set holds the
    box, so every corner is a member, decided exactly. Forty random 3-dimensional
    boxes with float64 ends (seed 0). Catches a centre (lb + ub) / 2 and
    half-widths (ub - lb) / 2 taken by round to nearest, which can leave out
    a corner (registry HEXOCT-8)."""
    rng = np.random.default_rng(0)
    missed = []
    for k in range(40):
        lo = rng.uniform(-3, 3, 3)
        hi = lo + rng.uniform(0.01, 2, 3)
        s = flat_set(kind, lo, hi)
        member = R.Membership(R.star(s))
        missed += [(k, p) for p in _corners(lo, hi) if not member(p)]
    assert not missed, (f"{kind}.from_bounds: {len(missed)} corners of 40 "
                        f"non-dyadic boxes are not members of the set built "
                        f"from them (first in box {missed[0][0]})")


# --------------------------------------------------------------------------- #
# estimate_range(s) on a kernel in [-1, 1]                                      #
# --------------------------------------------------------------------------- #
def _generator_sets(kind, data):
    """Sets on the kernel box [-1, 1]^3 with coupled generators: dyadic
    (multiples of 1/8) or random float64."""
    rng = np.random.default_rng(1)
    out = []
    for _ in range(12):
        if data == "dyadic":
            c = rng.integers(-16, 17, 3) / 8.0
            G = rng.integers(-8, 9, (3, 3)) / 8.0
        else:
            c = rng.uniform(-2, 2, 3)
            G = rng.uniform(-1, 1, (3, 3))
        if kind == "Hexatope":
            out.append(_hexatope(c, G, _box_rows(3)))
        else:
            out.append(_octatope(c, G, [r for i in range(3) for r in
                                        ((i, i, 1, 0, 1.0),
                                         (i, i, -1, 0, 1.0))]))
    return out


@pytest.mark.parametrize("data", ["dyadic", "float64"])
@pytest.mark.parametrize("kind", KINDS)
def test_estimate_ranges_hold_the_exact_range(kind, data):
    """``estimate_range`` and ``estimate_ranges`` (the bounds the ReLU split
    uses when no solver is given) hold the exact range of a set whose kernel
    is the box [-1, 1]^3, zero slack. Catches a sum of signed generator
    entries instead of magnitudes (a neuron whose generators are mostly
    negative gets an upper bound below its maximum), an absolute value of the
    sum, a centre left out; with float64 data, a sum rounded to nearest,
    which can lie inside the exact range (registry HEXOCT-8)."""
    for k, s in enumerate(_generator_sets(kind, data)):
        exact_lo, exact_hi = _exact_ranges(s)
        lo, hi = s.estimate_ranges()
        _assert_range(lo, hi, exact_lo, exact_hi, 0,
                      f"{kind}.estimate_ranges set {k} ({data})")
        for i in range(s.dim):
            a, b = s.estimate_range(i)
            _assert_range([a], [b], exact_lo[i:i + 1], exact_hi[i:i + 1], 0,
                          f"{kind}.estimate_range({i}) set {k} ({data})")


# --------------------------------------------------------------------------- #
# A kernel variable beyond [-1, 1] (HEXOCT-11)                                #
# --------------------------------------------------------------------------- #
def _single_variable(kind, low, high):
    """The set ``(t, 2 t)`` for the kernel variable t in [low, high], built
    with the public constructor (``None`` for an end leaves it open)."""
    if kind == "Hexatope":
        rows = []
        if high is not None:
            rows.append((0, None, high))
        if low is not None:
            rows.append((None, 0, -low))
        return _hexatope([0.0, 0.0], [[1.0], [2.0]], rows)
    rows = []
    if high is not None:
        rows.append((0, 0, 1, 0, high))
    if low is not None:
        rows.append((0, 0, -1, 0, -low))
    return _octatope([0.0, 0.0], [[1.0], [2.0]], rows)


@pytest.mark.parametrize("bounds", [
    pytest.param((-0.5, 1.0), id="t-in-[-1/2,1]"),
    pytest.param((-3.0, 3.0), id="t-in-[-3,3]")])
@pytest.mark.parametrize("kind", KINDS)
def test_estimate_ranges_of_a_kernel_variable_beyond_one(kind, bounds):
    """A legal set ``(t, 2 t)`` whose rows give the kernel variable t the
    interval ``bounds``: ``estimate_ranges`` and ``estimate_range`` hold its
    exact range. Catches an estimate that assumes every kernel variable lies
    in [-1, 1] (t in [-3, 3] then gets (-1, 1); registry HEXOCT-11). The
    ReLU kernel on such a set is in ``test_soundness_hexoct_relu.py``."""
    s = _single_variable(kind, *bounds)
    exact_lo, exact_hi = _exact_ranges(s)
    lo, hi = s.estimate_ranges()
    _assert_range(lo, hi, exact_lo, exact_hi, 0,
                  f"{kind}.estimate_ranges, t in {bounds}")
    for i in range(2):
        a, b = s.estimate_range(i)
        _assert_range([a], [b], exact_lo[i:i + 1], exact_hi[i:i + 1], 0,
                      f"{kind}.estimate_range({i}), t in {bounds}")


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("case", [
    pytest.param("t-in-[-3,3]", id="bounded"),
    pytest.param("t<=3", id="open-below")])
@pytest.mark.parametrize("kind", KINDS)
def test_get_ranges_hold_every_member(kind, case, solver):
    """``get_ranges`` returns a range that holds every member of the set,
    with an infinite end where the set has none. Members: t = -100 (only for
    the set open below), -3, 0 and 3, with outputs ``(t, 2 t)``; zero slack.
    The bounded set gets finite ends. Catches an entry answered by a [-1, 1]
    estimate when the solver finds no optimum (an unbounded objective), and
    for the bounded neighbour a solver that assumes the kernel box [-1, 1]
    or gives up on a bounded set."""
    s = _single_variable(kind, -3.0 if case == "t-in-[-3,3]" else None, 3.0)
    members = [-3.0, 0.0, 3.0] + ([-100.0] if case == "t<=3" else [])
    lo, hi = s.get_ranges(solver=solver)
    lo, hi = np.asarray(lo).reshape(-1), np.asarray(hi).reshape(-1)
    what = f"{kind}.get_ranges(solver={solver!r}) on the set with {case}"
    for t in members:
        y = np.array([t, 2 * t])
        assert np.all(lo <= y) and np.all(y <= hi), (
            f"{what} returns [{lo.tolist()}, {hi.tolist()}], which leaves "
            f"out the member {y.tolist()}")
    if case == "t-in-[-3,3]":
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)), (
            f"{what} returns [{lo.tolist()}, {hi.tolist()}] for a bounded set")


# --------------------------------------------------------------------------- #
# affine_map through the Linear kernel                                          #
# --------------------------------------------------------------------------- #
_W1 = [[0.5, -1.0, 0.25, 0.0],
       [-0.75, 0.0, 1.0, -0.5],
       [0.0, 0.25, -0.5, 1.0],
       [1.0, 0.5, 0.0, -0.25],
       [-0.25, -0.5, -0.75, 0.5]]
_B1 = [0.25, -0.5, 0.0, 0.75, -0.125]
_W2 = [[1.0, -0.5, 0.0, 0.25, -1.0],
       [-0.25, 0.75, 0.5, 0.0, 0.5]]
_B2 = [-0.25, 0.5]


def _linear_family(kind, family):
    """Input sets of four entries: the box of ``flat_box`` (with a zero-width
    coordinate), the cut kernel sets mapped to four entries, or three sets
    that cover a box."""
    lo, hi = flat_box(4, seed=7, zero_width=True)
    if family == "box":
        return [flat_set(kind, lo, hi)]
    if family == "rows":
        s = _kernel_set(kind)
        return [s.affine_map(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                       [0.0, 0.0, 1.0], [0.5, -0.5, 0.25]]),
                             np.array([[0.0], [0.0], [0.0], [0.125]]))]
    if family == "several":
        return split_cover(kind, lo, hi, parts=3)
    raise ValueError(family)


@pytest.mark.parametrize("entry", ["layer", "model"])
@pytest.mark.parametrize("family", ["box", "rows", "several"])
@pytest.mark.parametrize("kind", KINDS)
def test_linear_is_the_exact_affine_image(kind, family, entry):
    """Linear (4 -> 5, negative weights, bias) through ``reach_layer``, or
    Linear then Linear (5 -> 2) through ``reach_pytorch_model``: the result
    is exactly the affine image of each input set. Every vertex of the image
    of each input set is in the set returned for it (zero slack), and every
    vertex of every returned set has a preimage. Catches generators stored as
    absolute values (a mirrored parallelotope with the same per-entry
    ranges), the bias overwriting or missing from the centre, the kernel rows
    of a cut set dropped, and one set of a list used for another."""
    sets = _linear_family(kind, family)
    what = f"Linear on the {kind} family {family!r} through the {entry}"
    first = _linear(_W1, _B1)
    if entry == "layer":
        out = reach_one_layer(first, sets, "approx", what)
        maps = [(_W1, _B1)]
    else:
        model = nn.Sequential(first, _linear(_W2, _B2))
        out = reach_model(model, sets, "approx", what)
        maps = [(_W1, _B1), (_W2, _B2)]
    assert len(out) == len(sets), (
        f"{what}: {len(out)} sets returned for {len(sets)} input sets")
    for k, (s, o) in enumerate(zip(sets, out)):
        pieces = _pieces(s)
        for W, b in maps:
            pieces = R.affine(pieces, W, b)
        _assert_image_held(pieces, [o], f"{what}, input set {k}")
        extra = R.unreached(pieces, _vertices(o))
        assert not extra, (f"{what}, input set {k}: the returned set has the "
                           f"vertex {[float(v) for v in extra[0][1]]}, which "
                           f"is not the image of an input point")


# --------------------------------------------------------------------------- #
# Range queries with the 'lp' and 'mcf' solvers                                 #
# --------------------------------------------------------------------------- #
_OBJECTIVES = [[1.0, -2.0, 0.5], [-0.25, 0.75, 1.0]]


def _query(s, query, solver):
    """``(lo, hi)`` per entry from one of the range queries."""
    if query == "get_ranges":
        return s.get_ranges(solver=solver)
    if query == "get_bounds":
        return s.get_bounds(solver=solver)
    if query == "get_box":          # takes no solver: the certified LP
        box = s.get_box()
        return box.lb, box.ub
    if query == "get_range":
        pairs = [s.get_range(i, solver=solver) for i in range(s.dim)]
        return [p[0] for p in pairs], [p[1] for p in pairs]
    raise ValueError(query)


_RANGE_QUERIES = [(solver, query) for solver in SOLVERS
                  for query in ("get_ranges", "get_bounds", "get_range")
                  ] + [("lp", "get_box")]


@pytest.mark.parametrize("solver,query", _RANGE_QUERIES)
@pytest.mark.parametrize("kind", KINDS)
def test_range_queries_hold_the_exact_range(kind, solver, query):
    """The range of every entry of a set with non-zero centres and a kernel
    cut by rows that are not mirror-symmetric (Hexatope: one-sided
    difference rows; Octatope: two-variable rows of every sign pattern and
    one-variable rows written with a zero first coefficient), against the
    exact range from the vertices, in both directions. Holding it: zero
    slack (an 'lp' bound without its outward step is registry HEXOCT-4).
    Being it: at most ``_OUTWARD`` outside. ``get_box`` takes no solver and
    is checked as 'lp'. Every edge of
    these kernels has a non-negative cost, so the min-cost flow takes no cost
    shift. Catches a constraint-graph edge pointing the wrong way (the
    min-cost flow then optimises over the mirror image of the kernel), a
    minimisation that negates the objective and not its constant, a
    single-variable row x_i <= b converted to x+ - x- <= b instead of 2 b,
    the row -x_i - x_j <= b converted as x_i + x_j <= b, an LP objective
    without its constant, lower and upper bounds exchanged; and, by the
    second direction, a range that is sound and too wide: an Octatope flow
    objective not halved for the split variables, a row dropped on the way
    to the solver, an entry answered by an interval estimate."""
    s = _kernel_set(kind)
    exact_lo, exact_hi = _exact_ranges(s)
    lo, hi = _query(s, query, solver)
    _assert_exact_range(lo, hi, exact_lo, exact_hi, solver,
                        f"{kind}.{query}(solver={solver!r})")


# An Octatope whose rows put both coefficients on one variable: (0, 0, 1, 1)
# is 2 x0 <= 1, (0, 0, -1, -1) is -2 x0 <= 1, and (1, 1, 1, -1) is 0 <= 1/2,
# which binds nothing; x1 has its box rows. Coupled generators.
_SAME_VARIABLE_ROWS = [(0, 0, 1, 1, 1.0), (0, 0, -1, -1, 1.0),
                       (1, 1, 1, 0, 1.0), (1, 1, -1, 0, 1.0),
                       (1, 1, 1, -1, 0.5)]


@pytest.mark.parametrize("solver", SOLVERS)
def test_octatope_rows_with_both_coefficients_on_one_variable(solver):
    """``get_ranges`` of an Octatope with rows ``(i, i, ai, aj, b)`` whose two
    coefficients are both nonzero, which ``UTVPIConstraintSystem`` reads as
    ``(ai + aj) x_i <= b``: the exact range in both directions
    (``_assert_exact_range``). Catches a row that keeps only the first
    coefficient (2 x0 <= 1 read as x0 <= 1, and the vacuous 0 <= 1/2 read as
    x1 <= 1/2, which cuts the set) and a conversion to difference rows that
    drops the second coefficient."""
    center, generators = [0.25, -0.5], [[1.0, 0.5], [-0.5, 1.0]]
    s = _octatope(center, generators, _SAME_VARIABLE_ROWS)
    # the exact range from the rows as given: the system stores other rows
    verts = [[Fraction(c) + R.dot([Fraction(g) for g in row], x)
              for c, row in zip(center, generators)]
             for x in R.vertices(*_given_polytope("Octatope", 2,
                                                  _SAME_VARIABLE_ROWS))]
    exact_lo = [min(v[i] for v in verts) for i in range(2)]
    exact_hi = [max(v[i] for v in verts) for i in range(2)]
    lo, hi = _in_child(lambda: s.get_ranges(solver=solver), _MCF_LIMIT)
    _assert_exact_range(lo, hi, exact_lo, exact_hi, solver,
                        f"Octatope with two coefficients on one variable: "
                        f"get_ranges({solver!r})")


# The exact reference of every other cell of this file is read from the rows a
# system stores, and a system does not store a row as it was given: it keeps
# one bound per row direction, an Octatope keeps 2 x_i <= b as x_i <= b / 2
# and orders the two variables of a row, and a row that binds nothing is not
# kept. The cells below write the polytope out from the rows as given.
_OCT_BOX = [r for i in range(3) for r in ((i, i, 1, 0, 1.0),
                                          (i, i, -1, 0, 1.0))]
_GIVEN_ROWS = {
    # a difference, both rows on one variable, a second difference, and a
    # difference whose variables are given in descending order
    ("Hexatope", "every-form"): _box_rows(3) + [
        (0, 1, 0.25), (2, None, 0.5), (None, 0, 0.75), (1, 2, 0.5),
        (2, 0, 0.75)],
    ("Hexatope", "tighter-first"): _box_rows(3) + [
        (0, 1, 0.25), (0, 1, 0.5), (2, None, 0.5), (2, None, 0.75),
        (None, 1, 0.25), (None, 1, 0.5)],
    ("Hexatope", "tighter-last"): _box_rows(3) + [
        (0, 1, 0.5), (0, 1, 0.25), (2, None, 0.75), (2, None, 0.5),
        (None, 1, 0.5), (None, 1, 0.25)],
    # x1 - x1 <= 1/2, x2 - x2 <= 0 and the infinite bounds bind nothing
    ("Hexatope", "rows-that-bind-nothing"): _box_rows(3) + [
        (0, 1, 0.25), (1, 1, 0.5), (2, 2, 0.0), (0, 2, np.inf),
        (1, None, np.inf)],
    # every sign pattern on two variables, in ascending and descending
    # order, and a row on one variable in each way of writing it
    ("Octatope", "every-form"): _OCT_BOX + [
        (0, 1, 1, 1, 0.5), (1, 0, 1, -1, 0.25), (2, 0, -1, 1, 0.75),
        (1, 2, -1, -1, 1.0), (2, 1, 1, 0, 0.5), (0, 1, 0, -1, 0.75),
        (0, 0, 0, -1, 0.5)],
    # 2 x0 <= 1 and -2 x1 <= 1/2
    ("Octatope", "both-coefficients-on-one-variable"): _OCT_BOX + [
        (0, 0, 1, 1, 1.0), (1, 1, -1, -1, 0.5), (0, 2, 1, 1, 0.75)],
    # one row direction given twice, the second time with its variables in
    # the other order
    ("Octatope", "tighter-first"): _OCT_BOX + [
        (0, 1, 1, -1, 0.25), (1, 0, -1, 1, 0.5), (2, 2, 1, 0, 0.5),
        (2, 0, 1, 0, 0.75)],
    ("Octatope", "tighter-last"): _OCT_BOX + [
        (0, 1, 1, -1, 0.5), (1, 0, -1, 1, 0.25), (2, 2, 1, 0, 0.75),
        (2, 0, 1, 0, 0.5)],
    # x1 - x1 <= 1/2, -x2 + x2 <= 0 and the infinite bound bind nothing
    ("Octatope", "rows-that-bind-nothing"): _OCT_BOX + [
        (0, 1, 1, 1, 0.5), (1, 1, 1, -1, 0.5), (2, 2, -1, 1, 0.0),
        (0, 2, 1, -1, np.inf)],
}


@pytest.mark.parametrize("kind, case", sorted(_GIVEN_ROWS))
def test_a_constraint_system_stores_the_rows_it_was_given(kind, case):
    """Soundness: the set of a Hexatope or an Octatope built from a
    constraint system is the set of the rows given to that system. The
    vertices of the polytope written out from the rows as given
    (``_given_polytope``) are the vertices of the stored system, exactly.
    Catches a row stored with another meaning than the one it was given
    with: 2 x_i <= b kept as x_i <= b, a coefficient moved to the other
    variable when the two are ordered, the looser of two bounds on one row
    direction kept, a row on one variable written against the wrong side of
    the constant 0, and a row that binds nothing stored as a bound."""
    rows = _GIVEN_ROWS[(kind, case)]
    build = _hexatope if kind == "Hexatope" else _octatope
    s = build(np.zeros(3), np.eye(3), rows)
    given = R.vertices(*_given_polytope(kind, 3, rows))
    if len(given) < 4:
        pytest.fail("test setup: the rows as given do not bound a solid set")
    _, _, A, b = _polytope(s)
    assert R.vertices(A, b) == given, (
        f"{kind} {case}: the stored system is not the set of the rows given")


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("kind", KINDS)
def test_optimize_linear_is_outward_of_the_exact_optimum(kind, solver):
    """``optimize_linear`` of two objectives that mix every entry, both
    senses: a maximum not below the exact maximum and a minimum not above the
    exact minimum (zero slack). Catches the
    objective composed with the generators in the wrong order, the sense
    ignored, and the centre term dropped."""
    s = _kernel_set(kind)
    verts = _vertices(s)
    for f in _OBJECTIVES:
        values = [R.dot([Fraction(v) for v in f], y) for y in verts]
        for maximize, exact in ((True, max(values)), (False, min(values))):
            got = s.optimize_linear(np.array(f), maximize=maximize,
                                    solver=solver)
            what = (f"{kind}.optimize_linear({f}, maximize={maximize}, "
                    f"solver={solver!r})")
            assert got is not None and np.isfinite(got), f"{what}: {got!r}"
            if maximize:
                assert Fraction(float(got)) >= exact, (
                    f"{what} = {got!r} is below the exact {float(exact)!r}")
            else:
                assert Fraction(float(got)) <= exact, (
                    f"{what} = {got!r} is above the exact {float(exact)!r}")


# --------------------------------------------------------------------------- #
# The min-cost-flow query that does not terminate (HEXOCT-10)                   #
# --------------------------------------------------------------------------- #
# Seconds. The answering neighbour of the range cell needs milliseconds, that
# of the ReLU cell about a second (its split solves LPs in the child).
_MCF_LIMIT = 3.0
_MCF_RELU_LIMIT = 6.0


def _difference_bound_set(bound):
    """The box kernel of three variables with generators that couple them,
    cut by the difference row x0 - x1 <= ``bound``."""
    return _hexatope(_CENTER, _HEX_G, _box_rows(3) + [(0, 1, bound)])


_MCF_HANG = flow_path_bug(
    "the min-cost-flow optimisation of a Hexatope (networkx network_simplex "
    "on float costs and demands, after a cost shift of |min cost| + 1e-10) "
    "does not terminate when the kernel has a negative difference bound "
    "(x0 - x1 <= -1/4 with coupled generators): get_ranges(solver='mcf') "
    "never answers (registry HEXOCT-10)",
    raises=TimeoutError)

_COST_SHIFT_ROUNDED = flow_path_bug(
    "the min-cost-flow optimum of a set whose constraint graph has a negative "
    "edge is computed with every cost shifted by |min cost| + 1e-10 and "
    "corrected by shift * total flow in round to nearest, so a bound can land "
    "inside the range (Octatope [-1, 1]^2 cut by y0 - y1 <= -1/4: lower bound "
    "-0.9999999999999999 of entry 0 for the minimum -1; Octatope with coupled "
    "generators cut by x0 - x2 <= -1/2: upper bound 1.2499999999999998 of "
    "entry 1, while the member kernel point (-1, 1, 1) gives 5/4)")


@pytest.mark.parametrize("bound", [
    pytest.param(0.25, id="x0-x1<=1/4"),
    pytest.param(-0.25, id="x0-x1<=-1/4", marks=_MCF_HANG)])
def test_min_cost_flow_ranges_answer_and_hold_the_exact_range(bound):
    """``get_ranges(solver='mcf')`` run in a child process with a time limit
    of 3 s: it answers, and the range holds the exact range (zero slack).
    The neighbour with a non-negative bound answers in milliseconds with the
    same harness and reference."""
    s = _difference_bound_set(bound)
    exact_lo, exact_hi = _exact_ranges(s)
    lo, hi = _in_child(lambda: s.get_ranges(solver="mcf"), _MCF_LIMIT)
    _assert_range(lo, hi, exact_lo, exact_hi, 0,
                  f"Hexatope.get_ranges(solver='mcf'), x0 - x1 <= {bound}")


@pytest.mark.parametrize("bound", [
    pytest.param(0.25, id="y0-y1<=1/4"),
    pytest.param(-0.25, id="y0-y1<=-1/4", marks=_COST_SHIFT_ROUNDED)])
def test_octatope_min_cost_flow_ranges_answer_and_hold_the_exact_range(bound):
    """The Octatope [-1, 1]^2 cut by y0 - y1 <= ``bound`` through
    ``intersect_half_space``: ``get_ranges(solver='mcf')``, run in a child
    process with a time limit of 3 s, answers and holds the exact range
    (zero slack). The negative bound gives the constraint graph a negative
    edge, and the flow takes its cost shift (marked). The neighbour
    with a positive bound has the same harness and reference."""
    s = Octatope.from_bounds(np.full(2, -1.0), np.full(2, 1.0))
    s = s.intersect_half_space(np.array([[1.0, -1.0]]), np.array([[bound]]))
    exact_lo, exact_hi = _exact_ranges(s)
    lo, hi = _in_child(lambda: s.get_ranges(solver="mcf"), _MCF_LIMIT)
    _assert_range(lo, hi, exact_lo, exact_hi, 0,
                  f"Octatope.get_ranges(solver='mcf'), y0 - y1 <= {bound}")


@pytest.mark.parametrize("bound", [
    pytest.param(0.25, id="x0-x1<=1/4"),
    pytest.param(-0.25, id="x0-x1<=-1/4")])
def test_relu_with_min_cost_flow_phases_answers_and_holds_the_image(bound):
    """ReLU on the same sets through ``reach_layer`` with ``solver='mcf'``,
    in a child process with a time limit of 6 s: it answers, and every piece
    of the exact image is in one returned set, exactly. The reach takes its phases from the
    certified LP whichever solver is named, so the set on which the flow's
    own range query does not end (the cell above) is answered here."""
    s = _difference_bound_set(bound)
    out = _in_child(lambda: reach_one_layer(
        nn.ReLU(), [s], "approx", "ReLU with solver='mcf'", solver="mcf"),
        _MCF_RELU_LIMIT)
    _assert_image_held(R.relu(_pieces(s)), out,
                       f"ReLU(solver='mcf') on x0 - x1 <= {bound}")


_OCT_BOX_ROWS = [r for i in range(3) for r in ((i, i, 1, 0, 1.0),
                                                (i, i, -1, 0, 1.0))]
_COUPLED = [[0.5, -0.25, 0.75], [-1.0, 0.5, 0.25], [0.25, 0.25, -0.5]]
_IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
_SMALL_C = [0.25, -0.5, 0.125]


def _negative_bound_set(case):
    """Sets whose constraint graph has an edge of negative cost, on which the
    min-cost flow shifts every cost by |min cost| + 1e-10 and corrects the
    total afterwards."""
    if case == "hex-identity":
        return _hexatope(_SMALL_C, _IDENTITY, _box_rows(3) + [(0, 1, -0.25)])
    if case == "hex-identity-two-rows":
        return _hexatope(_SMALL_C, _IDENTITY,
                         _box_rows(3) + [(0, 1, -0.25), (2, 0, -0.5)])
    if case == "oct-identity-sum":
        return _octatope(_SMALL_C, np.eye(3),
                         _OCT_BOX_ROWS + [(0, 1, 1, 1, -0.25)])
    if case == "oct-coupled-sum":
        return _octatope(_SMALL_C, _COUPLED,
                         _OCT_BOX_ROWS + [(0, 1, 1, 1, -0.25)])
    if case == "oct-coupled-difference":
        return _octatope(_SMALL_C, _COUPLED,
                         _OCT_BOX_ROWS + [(0, 2, 1, -1, -0.5)])
    raise ValueError(case)


@pytest.mark.parametrize("case", [
    "hex-identity", "hex-identity-two-rows", "oct-identity-sum",
    "oct-coupled-sum",
    pytest.param("oct-coupled-difference", marks=_COST_SHIFT_ROUNDED)])
def test_min_cost_flow_with_a_negative_edge_holds_the_exact_range(case):
    """``get_ranges(solver='mcf')`` on sets with a negative difference bound
    or a negative UTVPI bound (the cost-shift branch of
    ``flow_optimum``), run in a child process with a time limit of 3 s:
    the range holds the exact range, zero slack. These sets answer; the
    hanging ones are the HEXOCT-10 cells above. Catches a shift correction
    with the wrong flow total (a bound moved inward), and the negative-bound
    row of an Octatope converted with the wrong pair of split variables."""
    s = _negative_bound_set(case)
    exact_lo, exact_hi = _exact_ranges(s)
    lo, hi = _in_child(lambda: s.get_ranges(solver="mcf"), _MCF_LIMIT)
    _assert_range(lo, hi, exact_lo, exact_hi, 0,
                  f"get_ranges(solver='mcf') on the {case} set")


# --------------------------------------------------------------------------- #
# The min-cost-flow range is documented as exact                                #
# --------------------------------------------------------------------------- #
_COST_SHIFT_NOT_EXACT = flow_path_bug(
    "get_ranges(solver='mcf') shifts every edge cost by |min cost| + 1e-10 "
    "when the constraint graph has a negative edge, which changes which flow "
    "is cheapest (a path of fewer edges gains); the value is that of a worse "
    "flow, sound and up to 0.25 wider than the exact range here (Hexatope box "
    "cut by x0 - x1 <= -1/4: upper bound 1.25 of entry 0 for the maximum 1)")


def _identity_cut_set(kind, bound):
    """The kernel box [-1, 1]^3 with identity generators and centre
    ``_SMALL_C``, cut by one two-variable row of bound ``bound``: Hexatope
    x0 - x1 <= bound, Octatope x0 + x1 <= bound. A negative bound gives the
    constraint graph a negative edge (the cost-shift branch of
    ``flow_optimum``); a positive one does not."""
    if kind == "Hexatope":
        return _hexatope(_SMALL_C, _IDENTITY, _box_rows(3) + [(0, 1, bound)])
    return _octatope(_SMALL_C, np.eye(3),
                     _OCT_BOX_ROWS + [(0, 1, 1, 1, bound)])


@pytest.mark.parametrize("bound", [
    pytest.param(0.25, id="positive-bound"),
    pytest.param(-0.25, id="negative-bound", marks=_COST_SHIFT_NOT_EXACT)])
@pytest.mark.parametrize("kind", KINDS)
def test_min_cost_flow_range_is_the_exact_range(kind, bound):
    """``get_ranges(solver='mcf')``, run in a child process with a time limit
    of 3 s (HEXOCT-10), is the exact range of the set in both directions
    (``_assert_exact_range``: no slack inside, 1e-12 outside). The neighbour
    with a positive bound has no negative edge and passes with the same
    reference. Catches a min-cost-flow value that is not the optimum: the
    value of the flow found after the cost shift (marked), a flow objective
    not halved for an Octatope's split variables, a centre term dropped."""
    s = _identity_cut_set(kind, bound)
    exact_lo, exact_hi = _exact_ranges(s)
    lo, hi = _in_child(lambda: s.get_ranges(solver="mcf"), _MCF_LIMIT)
    _assert_exact_range(lo, hi, exact_lo, exact_hi, "mcf",
                        f"{kind}.get_ranges(solver='mcf'), cut bound {bound}")


# --------------------------------------------------------------------------- #
# Two rows on the same ordered pair of variables                                #
# --------------------------------------------------------------------------- #
_MCF_HANG_AFTER_A_CUT = flow_path_bug(
    "the min-cost-flow optimisation of a Hexatope (networkx network_simplex "
    "on float costs) does not terminate on the box [-1, 1]^2 mapped to "
    "(x0 - x1, x0 + x1) and cut by y0 <= 1/2: the cut stores its bound "
    "rounded up, 0.5000000000000085, and the simplex cycles on that cost, "
    "where it answers for a hand-built row of bound 1/2 "
    "(registry HEXOCT-10)",
    raises=TimeoutError)


def _two_cuts_on_one_difference(kind, bounds):
    """The box [-1, 1]^2 as ``kind`` mapped to (x0 - x1, x0 + x1), then cut by
    y0 <= b for each b of ``bounds`` in turn. Each cut is the generator-space
    row x_0 - x_1 <= b, a row the system holds as it is, and both cuts fall
    on the same ordered pair of variables."""
    s = flat_set(kind, [-1.0, -1.0], [1.0, 1.0]).affine_map(
        np.array([[1.0, -1.0], [1.0, 1.0]]))
    for b in bounds:
        s = s.intersect_half_space(np.array([[1.0, 0.0]]), np.array([[b]]))
    return s


def _two_cut_cells():
    return [pytest.param(
                kind, consumer, order, id=f"{kind}-{consumer}-{order}",
                marks=(_MCF_HANG_AFTER_A_CUT
                       if (kind, consumer) == ("Hexatope", "get_ranges-mcf")
                       else ()))
            for kind in KINDS
            for consumer in ("get_ranges-mcf", "get_ranges-lp", "is_empty_set")
            for order in ("tighter-last", "tighter-first")]


@pytest.mark.parametrize("kind,consumer,order", _two_cut_cells())
def test_two_cuts_on_one_difference_are_both_read(kind, consumer, order):
    """Two cuts on the same difference, a tight one and a loose one, in either
    order: the set is the intersection of both, whatever the order.
    ``get_ranges-mcf`` and ``get_ranges-lp`` (cuts 1/2 and 3/2): the range
    is the exact range (``_assert_exact_range``; the flow in a child process
    with the 3 s limit, and marked for the Hexatope, where it does not end).
    ``is_empty_set`` (cuts -3 and 3, empty by the exact feasibility
    of the rows): it says True. Catches a system, or a constraint graph,
    that keeps one row per ordered pair by position, the last or the first,
    and not the tighter (after y0 <= 1/2 and then y0 <= 3/2 the upper bound
    of y0 becomes 3/2)."""
    tight, loose = (-3.0, 3.0) if consumer == "is_empty_set" else (0.5, 1.5)
    bounds = (loose, tight) if order == "tighter-last" else (tight, loose)
    s = _two_cuts_on_one_difference(kind, bounds)
    what = f"{kind} cut by y0 <= {bounds[0]} and then by y0 <= {bounds[1]}"
    if consumer == "is_empty_set":
        _, _, A, b = _polytope(s)
        if R.feasible((), (), A, b) is not None:
            pytest.fail("test setup: the cut set is not empty")
        assert s.is_empty_set() is True, f"{what}: is_empty_set() is not True"
        return
    solver = consumer.split("-")[1]
    exact_lo, exact_hi = _exact_ranges(s)
    lo, hi = _in_child(lambda: s.get_ranges(solver=solver), _MCF_LIMIT)
    _assert_exact_range(lo, hi, exact_lo, exact_hi, solver,
                        f"{what}: get_ranges(solver={solver!r})")


# --------------------------------------------------------------------------- #
# A row of infinite bound, and a set without rows                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("kind", KINDS)
def test_get_ranges_with_a_row_of_infinite_bound_hold_every_member(kind, solver):
    """The set ``(t, 2 t)`` for t in [-3, 3] built with one more row of
    infinite bound (Hexatope x_0 <= inf, Octatope x_0 <= inf), which binds
    nothing. ``get_ranges`` holds the members t = -3, 0, 3 (outputs
    ``(t, 2 t)``, zero slack) and stays inside [-4, 4] x [-8, 8]. Catches a
    row of infinite bound read as a cut, one that replaces the finite bound
    on the same variable (the range becomes infinite), and one handed to the
    min-cost flow as an edge of infinite cost with no answer afterwards."""
    if kind == "Hexatope":
        s = _hexatope([0.0, 0.0], [[1.0], [2.0]],
                      [(0, None, 3.0), (None, 0, 3.0), (0, None, np.inf)])
    else:
        s = _octatope([0.0, 0.0], [[1.0], [2.0]],
                      [(0, 0, 1, 0, 3.0), (0, 0, -1, 0, 3.0),
                       (0, 0, 1, 0, np.inf)])
    lo, hi = s.get_ranges(solver=solver)
    lo, hi = np.asarray(lo).reshape(-1), np.asarray(hi).reshape(-1)
    what = f"{kind}.get_ranges(solver={solver!r}) with a row of infinite bound"
    for t in (-3.0, 0.0, 3.0):
        y = np.array([t, 2 * t])
        assert np.all(lo <= y) and np.all(y <= hi), (
            f"{what} returns [{lo.tolist()}, {hi.tolist()}], which leaves "
            f"out the member {y.tolist()}")
    assert np.all(lo >= [-4.0, -8.0]) and np.all(hi <= [4.0, 8.0]), (
        f"{what} returns [{lo.tolist()}, {hi.tolist()}] for the set "
        f"[-3, 3] x [-6, 6]")


_NO_EDGE = flow_path_bug(
    "flow_optimum (n2v/sets/_constraints.py) takes min() over the edges of "
    "the constraint graph before its try, so for a set with no rows (a "
    "point: its one kernel variable has a zero generator) "
    "get_ranges(solver='mcf') raises 'ValueError: min() iterable argument is "
    "empty' where 'lp' answers the point; an Octatope reaches the same line "
    "through to_dcs",
    raises=ValueError)


@pytest.mark.parametrize("solver", ["lp", pytest.param("mcf", marks=_NO_EDGE)])
@pytest.mark.parametrize("kind", KINDS)
def test_ranges_of_a_point_set_without_rows(kind, solver):
    """The point (3/2, -1/2) built with the public constructor: one kernel
    variable with a zero generator and no row.
    ``get_ranges`` is [3/2, 3/2] x [-1/2, -1/2] in both directions
    (``_assert_exact_range``); the 'lp' neighbour passes. Catches a crash of
    the min-cost flow on a graph with no edge (marked) and a centre term
    dropped by either solver."""
    build = _hexatope if kind == "Hexatope" else _octatope
    s = build([1.5, -0.5], [[0.0], [0.0]], [])
    lo, hi = s.get_ranges(solver=solver)
    point = [Fraction(3, 2), Fraction(-1, 2)]
    _assert_exact_range(lo, hi, point, point, solver,
                        f"{kind} point without rows: get_ranges({solver!r})")


# --------------------------------------------------------------------------- #
# Refusals                                                                       #
# --------------------------------------------------------------------------- #
def _refused_call(kind, call):
    """Run the call named ``call`` on the cut kernel set of ``kind``, on the
    box [-1, 1]^3 of ``kind`` (the cuts: the row y0 - y1 is a difference row
    there, so no solver runs) or on an empty constraint system of three
    variables."""
    s = _kernel_set(kind)
    n = s.dim
    cube = flat_set(kind, -np.ones(3), np.ones(3))
    queries = {
        "get_ranges-unknown-solver": lambda: s.get_ranges(solver="highs"),
        "get_range-unknown-solver": lambda: s.get_range(0, solver="highs"),
        "get_bounds-unknown-solver": lambda: s.get_bounds(solver="highs"),
        "optimize_linear-unknown-solver": lambda: s.optimize_linear(
            np.ones(n), solver="highs"),
        "get_range-index-dim": lambda: s.get_range(n, solver="lp"),
        "get_range-index-minus-1": lambda: s.get_range(-1, solver="lp"),
        "optimize_linear-objective-too-long": lambda: s.optimize_linear(
            np.ones(n + 1), solver="lp"),
        "estimate_range-index-dim": lambda: s.estimate_range(n),
        "estimate_range-index-minus-1": lambda: s.estimate_range(-1),
        "intersect_half_space-row-of-another-width": lambda: (
            cube.intersect_half_space(np.array([[1.0, -1.0, 0.0, 0.0]]),
                                      np.array([[0.5]]))),
        "intersect_half_space-bound-of-another-length": lambda: (
            cube.intersect_half_space(np.array([[1.0, -1.0, 0.0]]),
                                      np.array([[0.5], [-0.5]]))),
    }
    if kind == "Hexatope":
        system = DifferenceConstraintSystem(3)
        rows = {"first-index-3": (3, 0, 1.0), "second-index-3": (0, 3, 1.0),
                "first-index-minus-1": (-1, 0, 1.0)}
    else:
        system = UTVPIConstraintSystem(3)
        rows = {"first-index-3": (3, 0, 1, -1, 1.0),
                "second-index-3": (0, 3, 1, -1, 1.0),
                "first-index-minus-1": (-1, 0, 1, -1, 1.0)}
    for name, row in rows.items():
        queries[f"add_constraint-{name}"] = (
            lambda row=row: system.add_constraint(*row))
    queries["utvpi-coefficient-2"] = lambda: UTVPIConstraint(0, 1, 2, 0, 1.0)
    queries["utvpi-both-coefficients-0"] = lambda: UTVPIConstraint(
        0, 1, 0, 0, 1.0)
    return queries[call]()


def _refusal_cells():
    cells = []
    calls = ["get_ranges-unknown-solver",
             "get_range-unknown-solver", "get_bounds-unknown-solver",
             "optimize_linear-unknown-solver",
             "get_range-index-dim", "get_range-index-minus-1",
             "optimize_linear-objective-too-long",
             "estimate_range-index-dim", "estimate_range-index-minus-1",
             "intersect_half_space-row-of-another-width",
             "intersect_half_space-bound-of-another-length",
             "add_constraint-first-index-3", "add_constraint-second-index-3",
             "add_constraint-first-index-minus-1"]
    for kind in KINDS:
        for call in calls + (["utvpi-coefficient-2", "utvpi-both-coefficients-0"]
                             if kind == "Octatope" else []):
            cells.append(pytest.param(kind, call, id=f"{kind}-{call}"))
    return cells


@pytest.mark.parametrize("kind,call", _refusal_cells())
def test_queries_and_constraint_systems_refuse_what_they_cannot_read(kind,
                                                                     call):
    """Every range query given a solver name other than 'lp' and 'mcf', an
    index outside the set (the index dim, and -1, which numpy would read as
    the last entry), or an objective of the wrong size,
    ``intersect_half_space`` given a row of another width or a bound vector
    of another length than its rows, and every constraint system given a
    variable index outside it or a UTVPI row with a coefficient outside
    {-1, 0, 1} or with both coefficients 0, raises ``ValueError``. Catches an
    index check off by one (an ``IndexError`` later, or a stored row on no
    variable), a query that drops its solver argument, a bound vector cut to
    the number of rows, and a UTVPI row validation that lets a row
    through."""
    with pytest.raises(ValueError):
        _refused_call(kind, call)


# --------------------------------------------------------------------------- #
# A difference row on one variable (HEXOCT-13)                                #
# --------------------------------------------------------------------------- #
def _one_variable_row_set(b):
    """t in [-1, 1], generator 2, plus the hand-built row (0, 0, b), which
    reads x_0 - x_0 <= b, that is 0 <= b (the oracle's reading). The library
    never builds such a row itself. ``None`` when the constructor refuses
    it, which also keeps the promise."""
    dcs = DifferenceConstraintSystem(1)
    dcs.add_constraint(0, None, 1.0)
    dcs.add_constraint(None, 0, 1.0)
    try:
        dcs.add_constraint(0, 0, b)
    except ValueError:
        return None
    return Hexatope(np.array([0.0]), np.array([[2.0]]), dcs)


@pytest.mark.parametrize("consumer", [
    "get_ranges-mcf", "is_empty_set", "get_ranges-lp", "contains", "to_star"])
def test_a_one_variable_difference_row_keeps_every_member(consumer):
    """The set [-2, 2] built with the vacuous row (0, 0, 1/2), which reads
    0 <= 1/2: every consumer of the stored rows keeps the members -2, -3/2,
    0 and 2. Catches a row with both places on one variable written as
    -x_0 <= b in the matrix form (the +1 overwritten by the -1), which makes
    the LP range [-1, 2] and drops members from ``contains`` and
    ``to_star`` (registry HEXOCT-13)."""
    s = _one_variable_row_set(0.5)
    if s is None:
        return
    members = [-2.0, -1.5, 0.0, 2.0]
    what = f"Hexatope with the row (0, 0, 1/2): {consumer}"
    if consumer.startswith("get_ranges"):
        lo, hi = s.get_ranges(solver=consumer.split("-")[1])
        _assert_range(lo, hi, [Fraction(-2)], [Fraction(2)], 0, what)
    elif consumer == "is_empty_set":
        assert s.is_empty_set() is False, f"{what}: a non-empty set is empty"
    elif consumer == "contains":
        missed = [t for t in members if not s.contains(np.array([t]))]
        assert not missed, f"{what}: members {missed} reported outside"
    else:
        star = s.to_star()
        missed = [t for t in members if distance(star, [t]) > LP_TOL]
        assert not missed, f"{what}: members {missed} are not in to_star()"


@pytest.mark.parametrize("consumer", ["is_empty_set", "contains"])
def test_an_infeasible_one_variable_difference_row_empties_the_set(consumer):
    """Rows t in [-5, 5] and (0, 0, -1): the oracle reads the last as
    0 <= -1, so the set is empty. ``is_empty_set`` must say True and
    ``contains`` must reject every point; the two answers agree. Catches a
    reader that takes the row for -x_0 <= -1 and accepts the point 2."""
    dcs = DifferenceConstraintSystem(1)
    dcs.add_constraint(0, None, 5.0)
    dcs.add_constraint(None, 0, 5.0)
    try:
        dcs.add_constraint(0, 0, -1.0)
    except ValueError:
        return
    s = Hexatope(np.array([0.0]), np.array([[1.0]]), dcs)
    if distance(s, [2.0]) != float("inf"):
        pytest.fail("test setup: the oracle does not read the set as empty")
    if consumer == "is_empty_set":
        assert s.is_empty_set() is True, "an empty Hexatope is not empty"
    else:
        accepted = [t for t in (-5.0, 0.0, 2.0, 5.0)
                    if s.contains(np.array([t]))]
        assert not accepted, (f"an empty Hexatope contains {accepted}")


# --------------------------------------------------------------------------- #
# intersect_half_space, each kind of row                                      #
# --------------------------------------------------------------------------- #
def _cut_reference(s, H, g):
    """Vertices of the exact intersection of ``s`` with ``H y <= g``: the
    stored rows, the finite bounds and ``H (c + G a) <= g`` on the predicate
    variables, solved in rationals and mapped."""
    c, G, A, b = _polytope(s)
    for row, rhs in zip(H, g):
        row = [Fraction(float(v)) for v in row]
        A = A + [[R.dot(row, [G[i][j] for i in range(len(G))])
                  for j in range(len(G[0]))]]
        b = b + [Fraction(float(rhs)) - R.dot(row, c)]
    verts = R.vertices(A, b)
    if not verts:
        pytest.fail("test setup: the intersection is empty")
    return [tuple(R.dot(row, a) + ci for row, ci in zip(G, c)) for a in verts]


# Half-spaces on the box [-1/2, 3/2] x [-3/4, 5/4] x [0, 1/2] (half-widths 1,
# 1, 1/4): the generator-space row of each is named in the id.
_LO_CUT, _HI_CUT = np.array([-0.5, -0.75, 0.0]), np.array([1.5, 1.25, 0.5])
_CUTS = {
    "difference": ([[1.0, -1.0, 0.0]], [0.25]),            # x1 - x2
    "scaled-difference": ([[-2.0, 2.0, 0.0]], [0.5]),       # 2 (x2 - x1)
    # Scale 1/2 with a positive bound and scale 2 with a negative bound: a
    # bound not divided by its scale is then below the true one.
    "difference-half-scale": ([[0.5, -0.5, 0.0]], [0.25]),  # (x1 - x2) / 2
    "difference-double-scale-negative": ([[-2.0, 2.0, 0.0]], [-1.5]),
    "one-variable-scaled": ([[0.0, 0.0, 4.0]], [1.5]),      # x3
    "sum-scaled": ([[-0.5, -0.5, 0.0]], [-0.125]),          # -(x1 + x2) / 2
    "general": ([[1.0, 0.5, -2.0]], [0.75]),
    "two-rows": ([[1.0, -1.0, 0.0], [0.5, 0.0, 4.0]], [0.25, 1.0]),
    # The same two rows in the other order: the later row's own bound in
    # generator space (0) is now above the first one's (-1/4), so a later
    # row read with the first row's bound drops members.
    "two-rows-reversed": ([[0.5, 0.0, 4.0], [1.0, -1.0, 0.0]], [1.0, 0.25]),
}


@pytest.mark.parametrize("cut", list(_CUTS))
@pytest.mark.parametrize("kind", KINDS)
def test_intersect_half_space_holds_the_exact_intersection(kind, cut):
    """``intersect_half_space`` of a box with one or two half-spaces: every
    vertex of the exact intersection is a member of the result, exactly: a
    row the system holds as it is (a difference row, scaled or not;
    for an Octatope also a scaled one-variable row and a scaled sum) is
    added with no solver, and a general row gives bounds of the LP layer, on
    the outward side. Catches a
    difference row added with its variables exchanged (the piece keeps the
    wrong side), a scaled row not divided by its scale (seen where the
    division loosens nothing: scale 1/2 with a positive bound, scale 2 with
    a negative one), H c added instead of subtracted, an LP of the cut that
    minimises when asked to maximise, a two-variable bound stored on the
    exchanged pair or with its two signs exchanged, a half-space imposed as
    >=, and a later row cut with the bound of the first (``two-rows-reversed``:
    the order matters). A later row that is ignored only loosens the result
    (an outer approximation, as documented) and is not caught here."""
    H, g = _CUTS[cut]
    s = flat_set(kind, _LO_CUT, _HI_CUT)
    out = s.intersect_half_space(np.array(H), np.array(g).reshape(-1, 1))
    verts = _cut_reference(s, H, g)
    member = R.Membership(R.star(out))
    missed = [v for v in verts if not member(v)]
    assert not missed, (
        f"{kind}.intersect_half_space({cut}): {len(missed)} of {len(verts)} "
        f"vertices of the exact intersection are not in the result; first "
        f"{[float(x) for x in missed[0]]}")


@pytest.mark.parametrize("row", [
    pytest.param([1.0, -1.0], id="equal"),
    pytest.param([1.0, -(1.0 + 8e-6)], id="relative-8e-6"),
    pytest.param([(1.0 - 8e-6) / 8, -(1.0 + 8e-6) / 8],
                 id="both-8e-6-off-one")])
@pytest.mark.parametrize("kind", KINDS)
def test_intersect_half_space_with_nearly_equal_coefficients(kind, row):
    """The square [-8, 8]^2 (half-width 8) cut by ``row y <= 0``: every vertex
    of the exact intersection (rationals) is in the result, exactly.
    ``equal`` is a difference row. ``relative-8e-6``
    has two generator coefficients whose sizes differ by a relative 8e-6;
    ``both-8e-6-off-one`` has the coefficients 1 - 8e-6 and -(1 + 8e-6).
    Neither is a difference row. Catches a cut that takes coefficients
    equal up to a tolerance (``np.isclose``, relative 1e-5) for a difference
    row and divides by one of them, which drops part of the intersection:
    the member (8, 8 / (1 + 8e-6)) is 3.2e-5 away, the vertex near (8, 8)
    6.4e-5 (registry HEXOCT-14)."""
    s = flat_set(kind, np.full(2, -8.0), np.full(2, 8.0))
    H, g = [row], [0.0]
    out = s.intersect_half_space(np.array(H), np.array([[0.0]]))
    verts = _cut_reference(s, H, g)
    member = R.Membership(R.star(out))
    missed = [v for v in verts if not member(v)]
    assert not missed, (
        f"{kind}: {len(missed)} vertices of the square cut by "
        f"{row} y <= 0 are not in the result; first "
        f"{[float(x) for x in missed[0]]}")


# A neuron y0 = a x0 - b x1 on the box [-1, 1]^2 (half-width 1, so its
# generator-space row is (a, -b)) and y1 = x0 + 2, which pins x0.
_NEARLY_DIFFERENCE = {"equal": (1.0, 1.0), "relative-8e-6": (1.0, 1.0 + 8e-6),
                      "both-8e-6-off-one": (1.0 - 8e-6, 1.0 + 8e-6)}


@pytest.mark.parametrize("coefficients", [
    "equal", "relative-8e-6", "both-8e-6-off-one"])
def test_relu_of_a_nearly_difference_neuron_keeps_every_model_output(
        coefficients):
    """Linear (y0 = a x0 - b x1, y1 = x0 + 2, float32 weights) then ReLU on
    the Hexatope [-1, 1]^2 through ``reach_pytorch_model``: 128 sampled
    member points, and three points just on the active side of y0 = 0 where
    x0 - x1 < 0 (x1 = -3/4, -1/2, -1/4 and x0 halfway between b x1 / a and
    x1), replayed on torch in float64, are covered. With ``equal`` the cut
    is exact. Catches a split that takes the neuron of the other two cases
    for x0 - x1 >= 0: the outputs of those points, which pin the input, are
    then lost by about 2e-6 and 4e-6 (registry HEXOCT-14), the consequence
    on the model entry of the set-level cell above."""
    a, b = (float(np.float32(v)) for v in _NEARLY_DIFFERENCE[coefficients])
    W1, b1 = [[a, -b], [1.0, 0.0]], [0.0, 2.0]
    model = nn.Sequential(_linear(W1, b1), nn.ReLU())
    lo, hi = np.full(2, -1.0), np.full(2, 1.0)
    what = f"Linear-ReLU of a nearly-difference neuron ({coefficients})"
    out = reach_model(model, Hexatope.from_bounds(lo, hi), "approx", what)
    edge = [np.array([(b * x1 / a + x1) / 2, x1]) for x1 in (-0.75, -0.5, -0.25)]
    assert_covered(out, replay_torch(model, samples(lo, hi) + edge, (2,)), what)


# --------------------------------------------------------------------------- #
# ReLU: the split by difference rows (Hexatope) and by general rows             #
# --------------------------------------------------------------------------- #
# Hexatope input [-1/2, 1/2] x [1/4, 5/4] x [-1, 0], half-widths 1/2 each.
# Neuron 0 = x0 - x1 + 1/2 in [-5/4, 3/4] and neuron 3 = -x0 + x2 + 1/4 in
# [-5/4, 3/4] cross zero with generator rows of two opposite equal entries,
# so each split adds a difference row as it is; neuron 1 is stably active,
# neuron 2 stably inactive.
_DIFF_LO, _DIFF_HI = np.array([-0.5, 0.25, -1.0]), np.array([0.5, 1.25, 0.0])
_DIFF_W1 = [[1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0],
            [-1.0, 0.0, 1.0]]
_DIFF_B1 = [0.5, 0.0, -1.5, 0.25]
_DIFF_W2 = [[1.0, -0.5, 0.25, -1.0], [-0.5, 1.0, 0.5, 0.75]]
_DIFF_B2 = [0.125, -0.25]


def _relu_reference(lo, hi, W1, b1, W2=None, b2=None):
    pieces = R.relu(R.affine(R.box(lo, hi), W1, b1))
    return pieces if W2 is None else R.affine(pieces, W2, b2)


@pytest.mark.parametrize("entry", ["layer", "model"])
def test_relu_split_by_difference_rows_holds_the_exact_image(entry):
    """Linear then ReLU on a Hexatope through ``reach_layer``, and Linear,
    ReLU, Linear through ``reach_pytorch_model``: two crossing neurons whose
    generator rows are +w and -w on inputs of equal width, so both splits add
    a difference row directly, with no solver. Every piece of the exact image
    is in one returned set, exactly (zero slack); member points replayed on
    torch in float64 are covered. Catches the difference row added with its
    two variables exchanged (the active piece keeps the negative side), the
    half-space moved by +H c, a cut moved inward, and a second split that
    reads the first split's row in mirror image. A bound not divided by its
    scale is not caught here (the outputs the inactive
    piece loses lie in the active one); the cell that pins the outputs,
    ``test_relu_split_by_a_scaled_difference_row_keeps_every_pinned_output``,
    catches it."""
    lo, hi = _DIFF_LO, _DIFF_HI
    s = Hexatope.from_bounds(lo, hi)
    what = f"Linear-ReLU on a Hexatope split by difference rows ({entry})"
    if entry == "layer":
        mid = reach_one_layer(_linear(_DIFF_W1, _DIFF_B1), [s], "approx", what)
        out = reach_one_layer(nn.ReLU(), mid, "approx", what)
        pieces = _relu_reference(lo, hi, _DIFF_W1, _DIFF_B1)
        model = nn.Sequential(_linear(_DIFF_W1, _DIFF_B1), nn.ReLU())
    else:
        model = nn.Sequential(_linear(_DIFF_W1, _DIFF_B1), nn.ReLU(),
                              _linear(_DIFF_W2, _DIFF_B2))
        out = reach_model(model, s, "approx", what)
        pieces = _relu_reference(lo, hi, _DIFF_W1, _DIFF_B1, _DIFF_W2,
                                 _DIFF_B2)
    _assert_image_held(pieces, out, what)
    assert_covered(out, replay_torch(model, samples(lo, hi, n=48), (3,)), what)


# Neuron 0 = x0 - x1 + 1/4 on the box of the cell above crosses zero with the
# generator row (1/2, -1/2), a difference row of scale 1/2 whose inactive cut
# has a positive bound (1/2, stored as 1 after the division). Neurons 1 to 3
# are the inputs moved to be positive, stably active: the outputs pin the
# input, so an output of the inactive piece that a cut loses is in no other
# piece.
_PIN_W1 = [[1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
           [0.0, 0.0, 1.0]]
_PIN_B1 = [0.25, 1.0, 0.0, 2.0]


@pytest.mark.parametrize("entry", ["layer", "model"])
@pytest.mark.parametrize("kind", KINDS)
def test_relu_split_by_a_scaled_difference_row_keeps_every_pinned_output(
        kind, entry):
    """Linear then ReLU through ``reach_layer`` (one layer at a time) and
    through ``reach_pytorch_model``: one crossing neuron that is a difference
    of two inputs with generator coefficients 1/2 and -1/2, and three outputs
    that are the inputs. Every piece of the exact image is in one returned
    set, exactly (zero slack: the split adds the row with no solver), and 128
    member points replayed on torch in float64 are covered. Catches the bound
    of a scaled difference row not divided by its scale (without outputs that
    pin the input, the outputs the inactive piece loses lie in the active
    one), the row's variables exchanged, and H c added instead of
    subtracted."""
    lo, hi = _DIFF_LO, _DIFF_HI
    s = flat_set(kind, lo, hi)
    model = nn.Sequential(_linear(_PIN_W1, _PIN_B1), nn.ReLU())
    what = (f"Linear-ReLU on a {kind} split by a scaled difference row, "
            f"outputs pinned ({entry})")
    if entry == "layer":
        mid = reach_one_layer(model[0], [s], "approx", what)
        out = reach_one_layer(model[1], mid, "approx", what)
    else:
        out = reach_model(model, s, "approx", what)
    _assert_image_held(_relu_reference(lo, hi, _PIN_W1, _PIN_B1), out, what)
    assert_covered(out, replay_torch(model, samples(lo, hi), (3,)), what)


# Input [-1, 1] x [-1/2, 3/2] x [1/4, 3/4]. Neurons 0 = x0 + x1/2 + 1/4 and
# 1 = x0/2 - x1 cross zero with generator rows of two entries of different
# size (a general row, cut with LPs); the second split reads the first
# split's two-variable rows. Neuron 2 = x2 is stably active; neuron 3 =
# -x0/2 + 2 x2 - 5/4 crosses with a scaled UTVPI row.
_GEN_LO, _GEN_HI = np.array([-1.0, -0.5, 0.25]), np.array([1.0, 1.5, 0.75])
_GEN_W1 = [[1.0, 0.5, 0.0], [0.5, -1.0, 0.0], [0.0, 0.0, 1.0],
           [-0.5, 0.0, 2.0]]
_GEN_B1 = [0.25, 0.0, 0.0, -1.25]
_GEN_W2 = [[1.0, -1.0, 0.5, 0.25], [-0.5, 0.5, 0.0, 1.0]]
_GEN_B2 = [0.0, 0.125]


@pytest.mark.parametrize("entry", ["layer", "model"])
@pytest.mark.parametrize("kind", KINDS)
def test_relu_split_by_general_rows_holds_the_exact_image(kind, entry):
    """Linear then ReLU (``reach_layer``) and Linear, ReLU, Linear (model
    entry) with two crossing neurons that mix two inputs with different
    weights and one that is a scaled UTVPI row: every piece of the exact
    image is in one returned set, exactly, and member points
    replayed on torch in float64 are covered. Catches an LP of the cut that
    minimises when asked to maximise (pieces far too small), the two-variable
    bounds stored on the exchanged pair of variables, the matrix row of a
    two-variable constraint written into the wrong column (the second split
    then works on a wrong kernel), the cut imposed as >=, and the half-space
    moved by +H c."""
    lo, hi = _GEN_LO, _GEN_HI
    s = flat_set(kind, lo, hi)
    what = f"Linear-ReLU on a {kind} split by general rows ({entry})"
    if entry == "layer":
        mid = reach_one_layer(_linear(_GEN_W1, _GEN_B1), [s], "approx", what)
        out = reach_one_layer(nn.ReLU(), mid, "approx", what)
        pieces = _relu_reference(lo, hi, _GEN_W1, _GEN_B1)
        model = nn.Sequential(_linear(_GEN_W1, _GEN_B1), nn.ReLU())
    else:
        model = nn.Sequential(_linear(_GEN_W1, _GEN_B1), nn.ReLU(),
                              _linear(_GEN_W2, _GEN_B2))
        out = reach_model(model, s, "approx", what)
        pieces = _relu_reference(lo, hi, _GEN_W1, _GEN_B1, _GEN_W2, _GEN_B2)
    _assert_image_held(pieces, out, what)
    assert_covered(out, replay_torch(model, samples(lo, hi, n=48), (3,)), what)


@pytest.mark.parametrize("kind", KINDS)
def test_relu_with_lp_phases_holds_the_image(kind):
    """Linear then ReLU of the cell above through ``reach_layer``, the ReLU
    with ``solver='lp'``: each neuron's phase then comes from
    ``get_ranges(solver='lp')`` (in ``_kernel_phase_ranges``) and
    not from the interval estimate. Every piece of the exact image is in one
    returned set, exactly, and 128 member points replayed on
    torch in float64 are covered. Catches an 'lp' range that is too narrow
    on the public route that uses it: a crossing neuron taken for a stable
    one loses the outputs on its other side."""
    lo, hi = _GEN_LO, _GEN_HI
    s = flat_set(kind, lo, hi)
    what = f"Linear-ReLU on a {kind}, ReLU phases from get_ranges('lp')"
    mid = reach_one_layer(_linear(_GEN_W1, _GEN_B1), [s], "approx", what)
    out = reach_one_layer(nn.ReLU(), mid, "approx", what, solver="lp")
    model = nn.Sequential(_linear(_GEN_W1, _GEN_B1), nn.ReLU())
    _assert_image_held(_relu_reference(lo, hi, _GEN_W1, _GEN_B1), out, what)
    assert_covered(out, replay_torch(model, samples(lo, hi), (3,)), what)


# --------------------------------------------------------------------------- #
# contains, is_empty_set, Octatope.sample                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", KINDS)
def test_contains_agrees_with_the_rows(kind):
    """``contains`` on the cut kernel set: True for every vertex and for the
    midpoints of pairs of vertices (members, exactly), False for points
    pushed 1/4 beyond a vertex along the direction away from the set's
    centroid that the exact oracle puts outside by at least 1/16. Catches a
    membership test that ignores a cut row (a bounding-box test) or reads a
    row with the wrong sign (the matrix form of a difference or UTVPI row
    written into the wrong columns), and one that drops the rows on one
    variable (x2 <= 1/2 and x0 >= -3/4 of the Hexatope kernel)."""
    s = _kernel_set(kind)
    verts = _vertices(s)
    member = R.Membership(R.star(s))
    inside = [list(v) for v in verts] + [
        [(a + b) / 2 for a, b in zip(u, w)]
        for u, w in itertools.combinations(verts, 2)][:20]
    for p in inside:
        if not member(p):
            pytest.fail("test setup: a midpoint of vertices is not a member")
    missed = [p for p in inside
              if not s.contains(np.array([float(v) for v in p]))]
    assert not missed, (f"{kind}.contains rejects {len(missed)} members; "
                        f"first {[float(v) for v in missed[0]]}")
    centroid = [sum(v[i] for v in verts) / len(verts) for i in range(s.dim)]
    outside = []
    for v in verts:
        step = [x - m for x, m in zip(v, centroid)]
        size = max(abs(x) for x in step)
        p = [float(x + Fraction(1, 4) * d / size) for x, d in zip(v, step)]
        if distance(s, p) >= 1 / 16:
            outside.append(p)
    if len(outside) < 3:
        pytest.fail("test setup: too few points outside the set")
    accepted = [p for p in outside if s.contains(np.array(p))]
    assert not accepted, (f"{kind}.contains accepts {len(accepted)} points "
                          f"at least 1/16 outside the set; first {accepted[0]}")


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_is_empty_set_agrees_with_the_rows(kind, empty):
    """``is_empty_set`` on the cut kernel set, and on the same set with one
    more row that contradicts the others (Hexatope x0 <= -7/8 against
    x0 >= -3/4; Octatope -x0 - x1 <= -2 against the box): the exact
    feasibility of the rows decides. Catches a test that never finds a
    negative cycle or always finds one, and the row -x_i - x_j <= b converted
    to the constraint graph as x_i + x_j <= b (the Octatope's contradiction
    then disappears). A contradiction among variables with no upper bound,
    and a cycle of cost 0, are in
    ``test_is_empty_set_away_from_variable_zero_and_on_a_flat_set``."""
    contradiction = {"Hexatope": (0, None, -0.875),
                     "Octatope": (0, 1, -1, -1, -2.0)}[kind]
    s = _kernel_set(kind, [contradiction] if empty else [])
    _, _, A, b = _polytope(s)
    truth = R.feasible((), (), A, b) is None
    if truth != empty:
        pytest.fail("test setup: the exact feasibility is not as intended")
    assert s.is_empty_set() is truth, (
        f"{kind}.is_empty_set() is {s.is_empty_set()} for a set that is "
        f"{'empty' if truth else 'not empty'}")


def _empty_away_from_variable_zero(kind):
    """An empty set whose contradicting rows involve only variables that a
    search of the constraint graph from one start node does not reach.
    Hexatope: x0 >= -1 and x1 >= -1 (no upper bound: edges into the node of
    the constant only), x0 - x1 <= -1 and x1 - x0 <= 0. Octatope: x0 in
    [-1, 1], x1 <= -1 and -x1 <= 0."""
    if kind == "Hexatope":
        return _hexatope([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]],
                         [(None, 0, 1.0), (None, 1, 1.0), (0, 1, -1.0),
                          (1, 0, 0.0)])
    return _octatope([0.0, 0.0], np.eye(2),
                     [(0, 0, 1, 0, 1.0), (0, 0, -1, 0, 1.0),
                      (1, 1, 1, 0, -1.0), (1, 1, -1, 0, 0.0)])


def _set_on_a_line(kind):
    """The box [-1, 1]^2 cut by y0 - y1 <= 0 and by y1 - y0 <= 0: the
    diagonal, not empty, with a cycle of cost 0 in its constraint graph."""
    s = flat_set(kind, [-1.0, -1.0], [1.0, 1.0])
    for H in ([[1.0, -1.0]], [[-1.0, 1.0]]):
        s = s.intersect_half_space(np.array(H), np.array([[0.0]]))
    return s


@pytest.mark.parametrize("case", ["contradiction-away-from-variable-0",
                                  "two-variables-forced-equal"])
@pytest.mark.parametrize("kind", KINDS)
def test_is_empty_set_away_from_variable_zero_and_on_a_flat_set(kind, case):
    """``is_empty_set`` (``DifferenceConstraintSystem.is_feasible``, for an
    Octatope through ``UTVPIConstraintSystem.is_feasible`` and ``to_dcs``)
    against the exact feasibility of the rows: an empty set whose
    contradiction a search from one start node does not reach, and a
    set flattened onto a line by two cuts, whose rows form a cycle of cost
    0. Catches a negative-cycle search from one node only (an empty set called
    non-empty), and one that counts a cycle of cost 0 as negative (a set
    that is not empty called empty: the soundness direction)."""
    empty = case == "contradiction-away-from-variable-0"
    s = _empty_away_from_variable_zero(kind) if empty else _set_on_a_line(kind)
    _, _, A, b = _polytope(s)
    truth = R.feasible((), (), A, b) is None
    if truth != empty:
        pytest.fail("test setup: the exact feasibility is not as intended")
    assert s.is_empty_set() is truth, (
        f"{kind}.is_empty_set() is {s.is_empty_set()} for a set that is "
        f"{'empty' if truth else 'not empty'} ({case})")


@pytest.mark.parametrize("bound", [
    pytest.param(np.inf, id="plus-infinity"),
    pytest.param(-np.inf, id="minus-infinity")])
@pytest.mark.parametrize("kind", KINDS)
def test_is_empty_set_of_a_cut_with_an_infinite_bound(kind, bound):
    """``is_empty_set`` after ``intersect_half_space`` of the box [-1, 1]^2
    with y0 - y1 <= ``bound``. The truth is read off the row by hand (the
    rational oracle reads no infinite bound): with +inf it binds nothing and
    the set is the box, not empty; with -inf no point
    satisfies it and the set is empty. Catches an emptiness test that drops
    or misreads a row of infinite bound (the input regime of a missing or
    infinite bound): a search for a negative cycle does not report one
    through an edge of cost -inf."""
    s = flat_set(kind, np.full(2, -1.0), np.full(2, 1.0))
    s = s.intersect_half_space(np.array([[1.0, -1.0]]), np.array([[bound]]))
    empty = bound < 0
    assert s.is_empty_set() is empty, (
        f"{kind} cut by y0 - y1 <= {bound}: is_empty_set() is "
        f"{s.is_empty_set()} for a set that is {'empty' if empty else 'the box'}")


def test_octatope_sample_returns_members():
    """``Octatope.sample`` on the cut kernel set (two-variable rows of every
    sign pattern): every sample is a member by the LP oracle (``LP_TOL``: a
    sample is a float64 sum). Catches a
    sampler that ignores two-variable rows or reads them with the
    wrong sign. The samplers of both types on other families are in
    ``test_soundness_hexoct_operations.py``."""
    s = _kernel_set("Octatope")
    points = s.sample(64)
    if len(points) == 0:
        pytest.fail("test setup: no samples")
    outside = [p for p in points if distance(s, p) > LP_TOL]
    assert not outside, (f"{len(outside)} of {len(points)} samples are not in "
                         f"the Octatope; first {np.asarray(outside[0]).tolist()}")
