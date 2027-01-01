"""Verification of a property that is kept as expression trees.

A VNN-LIB 2.0 property outside the linear half-space fragment, such as a
product or a quotient of variables, is read by `load_vnnlib` with
`format='nonlinear'`: the trees of its assertions, whose conjunction is the
unsafe region. This module answers for such a property.

`verify_nonlinear_reach` answers UNSAT or UNKNOWN from computed reach sets.
Each star gives the input `x` and the output `y` as affine functions of
predicate variables in a box, and every assertion is evaluated over that
box. UNSAT means that the conjunction is false at every point of every
star. Two things make the region that is tested larger than the reach set,
never smaller: the rows `C a <= d` of a star are not read, and a product or
a quotient of two variables is bounded by intervals.

By default `x` ranges over the predicate box of the input set and `y` over
that of the output star, as if they were independent. That holds for any
reach set. Where the caller states that the input's predicate variables are
the first variables of every output star (`network_keeps_input_predicates`),
`x` and `y` share them, and a relation between input and output is decided
with the shared variables canceled.

The arithmetic is rigorous in float64 (the assumptions of
`n2v.utils.ns_certificate`, section "Rounding"). An affine value carries a
bound on what the rounding of its own coefficients lost, every interval end
is rounded outward, and the rounding radius of a star is part of each of its
coordinates. A comparison is therefore decided with no margin.

The proof speaks of the assertions over the real numbers. A checker that
evaluates an assertion in float32 can accept a point at which the assertion
is false over the reals.

`falsify_nonlinear` searches a counterexample by sampling the input box.
"""

import functools
import itertools
import logging
from typing import NamedTuple, Optional

import numpy as np
import torch

from n2v._budget import check_time
from n2v.sets import Star
from n2v.sets._rounding import abs_times, sum_rounding_error
from n2v.utils.model_preprocessing import model_number_type
from n2v.utils.ns_certificate import (_add_dir_scalar, _div_dir, _mul_dir,
                                      outward_interval_bounds,
                                      require_gradual_underflow, rounded_sum_error)
from n2v.utils.onnx_validate import check_witness
from n2v.utils.verify_specification import _reach_sets
from n2v.utils.vnnlib2 import _COMPARE, evaluate_nonlinear

logger = logging.getLogger(__name__)


class _Box(NamedTuple):
    """The predicate box of one evaluation."""
    lb: np.ndarray
    ub: np.ndarray
    reach: np.ndarray    # the largest magnitude of each variable
    weight: float        # 1 + the sum of the finite entries of reach


def _box(lb: np.ndarray, ub: np.ndarray) -> _Box:
    reach = np.maximum(np.abs(lb), np.abs(ub))
    return _Box(lb, ub, reach, 1.0 + float(np.sum(reach[np.isfinite(reach)])))


class _Value:
    """The value of an arithmetic expression at every point of a predicate box.

    `lo <= value <= hi` holds at every point. While the expression is affine
    in the predicate variables `a`, the value is also `c + lin a + e` with
    `|e| <= err`: `c` and `lin` are the float64 numbers the arithmetic
    computed, and `err` bounds what their rounding lost. The difference of
    two such values is bounded with their shared variables canceled, which
    two intervals cannot do. `lin` is None once a product or a quotient of
    two variables has left the interval only.
    """

    __slots__ = ("c", "lin", "err", "lo", "hi", "box")

    def __init__(self, c: float, lin: Optional[np.ndarray], err: float,
                 lo: float, hi: float, box: _Box):
        self.c = c
        self.lin = lin
        self.err = err
        self.lo = lo
        self.hi = hi
        self.box = box

    @property
    def is_constant(self) -> bool:
        """Whether the value is the number `c` exactly."""
        return self.lin is not None and self.err == 0.0 and not self.lin.any()


def _interval(lo: float, hi: float, box: _Box) -> _Value:
    """A value known by its interval only."""
    return _Value(0.0, None, 0.0, float(lo), float(hi), box)


def _constant(number: float, box: _Box) -> _Value:
    number = float(number)
    return _Value(number, np.zeros(len(box.lb)), 0.0, number, number, box)


def _affine(c: float, lin: np.ndarray, err: float, box: _Box) -> _Value:
    """The value `c + lin a + e`, `|e| <= err`, with its interval over the
    box. A variable with coefficient 0 never meets its bound, so an unbounded
    variable that the value does not read leaves the interval finite."""
    if not (np.isfinite(c) and np.isfinite(err) and np.all(np.isfinite(lin))):
        return _interval(-np.inf, np.inf, box)
    lo, hi = outward_interval_bounds(np.float64(c), lin, box.lb, box.ub)
    return _Value(float(c), lin, float(err), _add_dir_scalar(lo, -err, -1.0),
                  _add_dir_scalar(hi, err, 1.0), box)


def _sum(a: _Value, b: _Value) -> _Value:
    """`a + b`. Two affine values add coefficient by coefficient, so shared
    variables cancel, and the exact rounding error of each addition goes to
    the error bound."""
    if a.lin is None or b.lin is None:
        return _interval(_add_dir_scalar(a.lo, b.lo, -1.0),
                         _add_dir_scalar(a.hi, b.hi, 1.0), a.box)
    with np.errstate(over='ignore', invalid='ignore'):
        c, lin = a.c + b.c, a.lin + b.lin
    if not (np.isfinite(c) and np.all(np.isfinite(lin))):
        return _interval(-np.inf, np.inf, a.box)
    lost = abs_times(sum_rounding_error(a.lin, b.lin)[None, :], a.box.reach,
                     plus=sum_rounding_error(np.float64(a.c), np.float64(b.c))[None])[0]
    return _affine(c, lin, _add_dir_scalar(_add_dir_scalar(a.err, b.err, 1.0), lost, 1.0), a.box)


def _negated(a: _Value) -> _Value:
    return _Value(-a.c, None if a.lin is None else -a.lin, a.err, -a.hi, -a.lo, a.box)


def _scaled(v: _Value, k: float, quotient: bool) -> _Value:
    """`k v`, or `v / k` for `quotient`, with a number `k` that is not 0.

    An interval is scaled with each end rounded outward. An affine value
    keeps its form: every coefficient is one rounded product or quotient, off
    by at most one unit roundoff of its size plus the loss of an underflow,
    and the sum of those over the box goes to the error bound.
    """
    if k == 1.0:
        return v
    if k == -1.0:
        return _negated(v)
    rounded = _div_dir if quotient else _mul_dir
    if v.lin is None:
        ends = np.array([v.lo, v.hi])
        return _interval(rounded(ends, k, -1.0).min(), rounded(ends, k, 1.0).max(), v.box)
    with np.errstate(over='ignore', invalid='ignore'):
        c, lin = (v.c / k, v.lin / k) if quotient else (k * v.c, k * v.lin)
    magnitude = abs_times(v.lin[None, :], v.box.reach, plus=np.array([abs(v.c)]))
    own = rounded_sum_error(rounded(magnitude, abs(k), 1.0), v.box.weight, 1)
    err = _add_dir_scalar(float(rounded(v.err, abs(k), 1.0)), float(own[0]), 1.0)
    return _affine(c, lin, err, v.box)


def _interval_product(a_lo: float, a_hi: float, b_lo: float, b_hi: float, box: _Box) -> _Value:
    """The product of two intervals, each end rounded outward. Zero times an
    infinite end is zero: the end stands for unbounded real numbers."""
    x = np.array([a_lo, a_lo, a_hi, a_hi])
    y = np.array([b_lo, b_hi, b_lo, b_hi])
    return _interval(_mul_dir(x, y, -1.0).min(), _mul_dir(x, y, 1.0).max(), box)


def _product(a: _Value, b: _Value) -> _Value:
    if a.is_constant or b.is_constant:
        k, v = (a.c, b) if a.is_constant else (b.c, a)
        # Zero times any real number is zero, also where v is unbounded.
        return _constant(0.0, v.box) if k == 0.0 else _scaled(v, k, quotient=False)
    return _interval_product(a.lo, a.hi, b.lo, b.hi, a.box)


def _quotient(a: _Value, b: _Value) -> _Value:
    """`a / b`. A divisor whose interval holds 0 leaves the quotient
    unbounded, so the comparison that reads it stays undecided."""
    if b.lo <= 0.0 <= b.hi:
        return _interval(-np.inf, np.inf, a.box)
    if b.is_constant:
        return _scaled(a, b.c, quotient=True)
    return _interval_product(a.lo, a.hi, float(_div_dir(1.0, b.hi, -1.0)),
                             float(_div_dir(1.0, b.lo, 1.0)), a.box)


_OPERATIONS = {"+": _sum, "-": lambda a, b: _sum(a, _negated(b)),
               "*": _product, "/": _quotient}


def _value(node, variable, box: _Box) -> _Value:
    """The value of an arithmetic tree. A sum, a difference, a product and a
    quotient of several operands are taken from left to right, as
    `n2v.utils.vnnlib2.evaluate_ast` takes them."""
    op = node[0]
    if op == "const":
        if len(node) == 3:                # a decimal within node[2] of the float
            return _affine(node[1], np.zeros(len(box.lb)), node[2], box)
        return _constant(node[1], box)
    if op == "var":
        return variable(node[1], node[2])
    if op not in _OPERATIONS:
        raise ValueError(f"unsupported arithmetic op in nonlinear spec: {op!r}")
    operands = [_value(child, variable, box) for child in node[1:]]
    if op == "-" and len(operands) == 1:
        return _negated(operands[0])
    return functools.reduce(_OPERATIONS[op], operands)


def _never_holds(node, variable, box: _Box) -> bool:
    """Whether a formula is proved false at every point of the box.

    A conjunction is false where one part is, and a disjunction where every
    part is. A comparison is false where the interval of left minus right
    lies on the other side of zero, and a strict comparison also where it
    ends at zero. `!=` is never proved false.
    """
    op = node[0]
    if op == "and":
        return any(_never_holds(part, variable, box) for part in node[1:])
    if op == "or":
        return all(_never_holds(part, variable, box) for part in node[1:])
    if op not in _COMPARE:
        raise ValueError(f"unsupported boolean node in nonlinear spec: {op!r}")
    difference = _sum(_value(node[1], variable, box), _negated(_value(node[2], variable, box)))
    lo, hi = difference.lo, difference.hi
    return {"<=": lo > 0.0, "<": lo >= 0.0, ">=": hi < 0.0, ">": hi <= 0.0,
            "==": lo > 0.0 or hi < 0.0, "!=": False}[op]


def _coordinates(out: Star, input_rows, in_off: int, box: _Box):
    """The reader of the variables of a property over one output star.

    A coordinate of the input or of the output is a row of its set over the
    predicate variables of the box, with the rounding radius of the set as
    its error bound. The input's variables start at `in_off`. A property
    reads a variable several times, so each value is built once.
    """
    in_center, in_basis, in_radius = input_rows

    @functools.lru_cache(maxsize=None)
    def variable(kind: str, index: int) -> _Value:
        lin = np.zeros(len(box.lb))
        if kind == "in":
            lin[in_off:in_off + in_basis.shape[1]] = in_basis[index]
            return _affine(in_center[index], lin, in_radius[index], box)
        lin[:out.num_generators] = out.V[index, 1:]
        return _affine(out.V[index, 0], lin, out.rounding_radius[index], box)
    return variable


def _variables(node):
    """Every `(kind, index)` that a tree reads."""
    if node[0] == "var":
        yield node[1], node[2]
    elif node[0] != "const":
        for child in node[1:]:
            yield from _variables(child)


def _input_affine(input_set):
    """Recover ``x = center + basis @ alpha_in`` from a flat box-derived input
    ``Star``. Returns ``(center, basis, n_in, n_pred)`` -- ``center`` is the
    per-dim midpoint (length ``n_in``), ``basis`` is ``(n_in, n_pred)``, and
    ``n_pred`` is the number of input predicates -- or ``None`` if the set is
    not a flat per-coordinate box (e.g. an ImageStar, or a rotated/coupled
    star).

    ``n_pred`` may be SMALLER than ``n_in`` when some input dims are pinned
    (``lb == ub``): ``Box.to_zono`` drops the zero-width generator, so a pinned
    dim contributes an all-zero basis row (``x_i == center_i``) and no
    predicate column. The canonical-box guard (every generator column scales
    exactly one coordinate) rejects any input whose predicates are not the bare
    input coordinates, so reading the output star predicate-wise stays sound."""
    if not isinstance(input_set, Star) or input_set.V.size == 0:
        return None
    V = np.asarray(input_set.V, dtype=np.float64)
    n_in = V.shape[0]
    n_pred = V.shape[1] - 1
    if n_pred > n_in:
        return None  # more predicates than dims -> not a plain coordinate box
    basis = V[:, 1:]
    if basis.size and not np.all((basis != 0).sum(axis=0) == 1):
        return None  # a generator couples >1 coordinate -> not a box
    return V[:, 0], basis, n_in, n_pred


def network_keeps_input_predicates(network):
    """True iff a flat-``Star`` ``'approx'``/``'exact'`` reach of ``network``
    keeps the input predicates as an aligned prefix of every output star, so
    that :func:`verify_nonlinear_reach` may share them between ``x`` and ``y``
    (``input_predicates_shared=True``).

    Decided from the traced graph: every node must be the input, the output,
    or an ``nn.Linear``, ``nn.ReLU`` or ``nn.Identity`` layer (``F.relu(x)`` is
    a ReLU layer in the traced graph). Their
    star kernels only rewrite the basis ``V`` (affine map), add rows to
    ``C``/``d`` (exact ReLU split), append one predicate per unstable neuron
    (ReLU relaxation) or return the set unchanged. Any other node (a call
    without a layer, a constant, another layer type) returns False: a kernel such as
    softmax re-encodes its output with ``Star.fresh_from_bounds`` and mints
    fresh predicates in the prefix. ``network`` is an ``n2v.nn.NeuralNetwork`` or a
    ``torch.nn.Module``; an untraceable model returns False."""
    import torch.nn as nn
    from n2v.nn import NeuralNetwork
    from n2v.nn.reach import trace_model

    # Unwrap only a real NeuralNetwork. A plain torch module may have its own
    # submodule called ``model``; vetting just that submodule would skip the
    # rest of its forward (e.g. a softmax head after it).
    model = network.model if isinstance(network, NeuralNetwork) else network
    if not isinstance(model, nn.Module):
        return False
    try:
        model = trace_model(model)
    except Exception:  # noqa: BLE001
        return False
    modules = dict(model.named_modules())
    for node in model.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        if node.op != "call_module" or not isinstance(
                modules.get(node.target), (nn.Linear, nn.ReLU, nn.Identity)):
            return False
    return True


def verify_nonlinear_reach(reach_sets, input_set, result, *,
                           input_predicates_shared=False):
    """The verdict of a property kept as expression trees over reach sets.

    Args:
        reach_sets: What the reach function returned for `input_set`.
        input_set: The input set of that reach.
        result: The property as `load_vnnlib` read it, with the trees under
            `'assertions'`.
        input_predicates_shared: The caller's statement that the predicate
            variables of `input_set` are the first variables of every output
            star (`network_keeps_input_predicates`). `x` and `y` then share
            them. A star whose first bounds are not those of the input set
            is read with independent variables.

    Returns:
        `'UNSAT'` when the conjunction of the assertions is proved false at
        every point of every reach set, otherwise `'UNKNOWN'`. `'UNKNOWN'` is
        also the answer for a set this function does not read: a reach set
        that is not a Star, or an input set that is not a Star with one
        predicate variable per coordinate that is not fixed.

    Raises:
        ValueError: `result` has no assertions, `reach_sets` is an empty list
            that the reach function did not return, or an assertion reads an
            entry that the input set or a reach set does not have.
    """
    require_gradual_underflow()
    assertions = result.get("assertions")
    if assertions is None:
        raise ValueError("the property has no 'assertions'. Pass a property that "
                         "load_vnnlib read with format='nonlinear'")
    sets = _reach_sets(reach_sets)
    aff = _input_affine(input_set)
    if aff is None:
        logger.debug("nonlinear verify: input set is not a flat box Star -> unknown")
        return "UNKNOWN"
    if input_set.predicate_lb is None or input_set.predicate_ub is None:
        logger.debug("nonlinear verify: input set has no predicate box -> unknown")
        return "UNKNOWN"
    in_center, in_basis, n_in, n_pred = aff
    in_plb = np.asarray(input_set.predicate_lb, dtype=np.float64).ravel()
    in_pub = np.asarray(input_set.predicate_ub, dtype=np.float64).ravel()

    read = {"in": -1, "out": -1}
    for kind, index in itertools.chain.from_iterable(map(_variables, assertions)):
        read[kind] = max(read[kind], index)
    if read["in"] >= n_in:
        raise ValueError(f"the property reads X[{read['in']}] and the input set has {n_in} entries")
    for out in sets:
        if isinstance(out, Star) and read["out"] >= out.dim:
            raise ValueError(
                f"the property reads Y[{read['out']}] and the reach set has {out.dim} entries")
    input_rows = (in_center, in_basis, input_set.rounding_radius)

    for out in sets:
        if not isinstance(out, Star) or out.predicate_lb is None \
                or out.predicate_ub is None:
            return "UNKNOWN"
        nVar = out.num_generators
        out_plb = np.asarray(out.predicate_lb, dtype=np.float64).ravel()
        out_pub = np.asarray(out.predicate_ub, dtype=np.float64).ravel()

        # Sharing the input predicates with this star needs the caller's
        # guarantee: equal bounds alone prove nothing, since a star rebuilt
        # from bounds (e.g. by Star.from_bounds) has [-1, 1] predicates
        # whatever it came from, and reading them as the input would invent an
        # x<->y correlation (a false UNSAT). Equal prefix bounds stay a
        # necessary condition on top of the guarantee.
        shared = input_predicates_shared and nVar >= n_pred and (
            np.allclose(out_plb[:n_pred], in_plb)
            and np.allclose(out_pub[:n_pred], in_pub))
        if shared:
            box = _box(out_plb, out_pub)
            in_off = 0
        else:
            if input_predicates_shared:
                logger.debug("nonlinear verify: input-prefix mismatch -> "
                             "disjoint input predicates")
            # x over its own predicate columns appended after the star's.
            box = _box(np.concatenate([out_plb, in_plb]), np.concatenate([out_pub, in_pub]))
            in_off = nVar

        # The unsafe region is the conjunction of the assertions: this star
        # is free of it where one assertion is false at every point.
        variable = _coordinates(out, input_rows, in_off, box)
        if not any(_never_holds(a, variable, box) for a in assertions):
            return "UNKNOWN"

    return "UNSAT"


def _torch_forward(model, input_shape):
    """The torch model as a batched forward `(N, d) -> (N, out)` in the
    model's own number type, which its attribute `input_type` names. A model
    that refuses a batch, such as a graph with a fixed Reshape, gets one
    input at a time."""
    dtype = model_number_type(model)

    def forward(X):
        check_time()
        X = np.atleast_2d(np.asarray(X))
        batch = torch.as_tensor(X, dtype=dtype).reshape((X.shape[0],) + tuple(input_shape))
        with torch.no_grad():
            try:
                return model(batch).detach().cpu().numpy().reshape(X.shape[0], -1)
            except Exception:  # noqa: BLE001 - whatever a module raises
                if X.shape[0] == 1:
                    raise
                return np.concatenate([model(one[None]).detach().cpu().numpy().reshape(1, -1) for one in batch])

    forward.input_type = torch.zeros((), dtype=dtype).numpy().dtype.type
    return forward


def falsify_nonlinear(model, lb, ub, result, input_shape, *,
                      n_samples=2000, seed=42, forward=None, box='as_written'):
    """Search the box `[lb, ub]` for a counterexample of a property that is
    stated by its assertions. Returns the accepted `x` (a flat float64
    vector) or None.

    The candidates are the corners of a box of at most 12 inputs, then
    uniform draws. One batched forward screens them. A candidate whose row
    satisfies the assertions goes to `check_witness`, which replays it
    alone, and the search goes on after a rejection. A non-finite output is
    never accepted.

    Args:
        model: The torch model, run in its own number type when `forward`
            is None.
        lb: The lower bounds of the box, finite.
        ub: The upper bounds, finite.
        result: The reader's result with its `assertions`.
        input_shape: The shape of one input of the model.
        n_samples: The count of uniform draws.
        seed: The seed of the draws.
        forward: A batched callable `(N, d) -> (N, out)` that runs the
            network in place of the torch model, for example the forward
            of `make_onnx_forward`. Its attribute `input_type` names the
            numpy type it feeds, float32 when it has none.
        box: The box rule of `check_witness`.

    Raises:
        ValueError: A bound is not finite.
    """
    lb = np.asarray(lb, dtype=np.float64).ravel()
    ub = np.asarray(ub, dtype=np.float64).ravel()
    if not (np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))):
        raise ValueError("falsify_nonlinear needs finite bounds")
    rng = np.random.default_rng(seed)
    if forward is None:
        forward = _torch_forward(model, input_shape)
    input_type = getattr(forward, 'input_type', np.float32)

    # Box corners first (cheap, often decisive), then uniform interior draws.
    corners = []
    if lb.size <= 12:
        for bits in itertools.product((0, 1), repeat=lb.size):
            corners.append(np.where(np.asarray(bits), ub, lb))
    interior = lb + (ub - lb) * rng.random((n_samples, lb.size))
    candidates = np.vstack(corners + [interior]) if corners else interior

    # One batched forward over all candidates (the backend batches in a single
    # session call when the model's batch dim is dynamic).
    Y = np.asarray(forward(candidates.copy()), dtype=np.float64)
    if Y.ndim == 1:
        Y = Y.reshape(candidates.shape[0], -1)
    for x, y in zip(candidates, Y):
        if np.all(np.isfinite(y)) and evaluate_nonlinear(result, x, y):
            checked = check_witness(lambda fed: forward(fed.reshape(1, -1))[0], x, lb, ub,
                                    assertions=result, input_type=input_type, box=box)
            if checked is not None:
                return checked[0]
    return None
