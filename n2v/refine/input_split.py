"""
Input-space branch and bound for low-input-dimension problems (e.g. ACAS Xu:
5 inputs), with batched CROWN bounds.

Instead of splitting ReLU *activations*, ``verify_refine_input_crown`` bisects
the INPUT box along one input dimension. A tighter input range tightens every
neuron's bound, so more neurons stabilise and the relaxation tightens -- often
deciding a sub-box outright with zero activation splits. This attacks **tree
size** (the wall on hard ACAS Xu instances that per-node speedups could not
move), and is the standard approach for input-dim < ~20 (alpha-beta-CROWN uses
input branching there, naming ACAS Xu specifically). Each wave of sub-boxes is
bounded by one batched CROWN pass (``n2v.refine.crown_bounds``) with no LPs.

Soundness mirrors the activation-split engine: a box is pruned only when a
sound CROWN bound (float64, widened outward by a rigorous rounding bound)
proves every point of it violates some unsafe-region row; SAT requires an
*exact* forward pass landing in the closed unsafe region at a candidate whose
predicate coordinates satisfy the input star's predicate box and ``C`` rows
at zero tolerance; a box that can be neither decided nor split further (it
hit ``min_width``) degrades the verdict to UNKNOWN rather than a
possibly-false UNSAT.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from n2v.sets.star import Star
from n2v.refine.bab import (_eval_mode_model, _finite_input_star,
                            _require_float64_model)
from n2v.refine.reach_relaxed import extract_layers
from n2v.refine.types import LinearSpec, RefineResult, Status
from n2v.refine.witness import clip_to_raw_box
from n2v.utils.ns_certificate import require_gradual_underflow

logger = logging.getLogger(__name__)


def _largest_effect(smear, width, eligible):
    """The input to halve in every box: the eligible one with the largest
    effect on the bound, |coefficient| times width."""
    return np.where(eligible, smear, -np.inf).argmax(axis=1)


def _split_dimension(smear, width, eligible):
    """As ``_largest_effect``, but no coefficient counts as less than 1 % of
    the largest one.

    Without this floor (alpha-beta-CROWN has an absolute one) the search can
    halve thin inputs without end, while a wide input with a small coefficient
    keeps the ReLUs undecided. Without any usable coefficient the widest input
    is halved.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = smear / width
    slope = np.where(np.isfinite(slope), slope, 0.0)
    floor = np.maximum(0.01 * slope.max(axis=1, keepdims=True), 1e-300)
    return np.where(eligible, np.maximum(slope, floor) * width, -np.inf).argmax(axis=1)


# The boxes of the first tree before the second one starts. Most problems are
# decided earlier, with one tree.
_ONE_TREE = 8192


class _Tree:
    """The open boxes of one search. The rule for the input to halve decides
    how large the tree gets, never whether an answer is right."""

    def __init__(self, rule: Callable, lb: np.ndarray, ub: np.ndarray, regions: int):
        self.rule, self.pending = rule, 1
        self.slivers = False                # a box was too thin to halve
        # One chunk per wave avoids a tuple object per box at a million boxes:
        # LB (K, n), UB (K, n), depth (K,) and the regions that are still
        # open on the box (K, regions). The boxes of `bounds` have their
        # state as a fifth part, all but the first box.
        self._chunks = [(lb[None, :], ub[None, :], np.zeros(1, dtype=np.int64), np.ones((1, regions), dtype=bool))]

    def take(self, count: int) -> Tuple[np.ndarray, ...]:
        """The ``count`` newest open boxes: (LB, UB, depth, open regions)."""
        got, parts = 0, []
        while got < count:
            chunk = self._chunks.pop()
            extra = chunk[0].shape[0] - (count - got)
            if extra > 0:
                self._chunks.append(tuple(part[:extra] for part in chunk))
                chunk = tuple(part[extra:] for part in chunk)
            parts.append(chunk)
            got += chunk[0].shape[0]
        self.pending -= count
        return tuple(np.concatenate(part) for part in zip(*parts))

    def halve(self, lb: np.ndarray, ub: np.ndarray, depth: np.ndarray, regions: np.ndarray, smear: np.ndarray,
              min_width: float, state: Optional[np.ndarray] = None) -> None:
        """Halve every given box along the input that the rule picks. Both
        halves get the state of the box."""
        width = ub - lb
        eligible = width > min_width
        splittable = eligible.any(axis=1)
        if not splittable.all():
            self.slivers = True             # stay sound: no proof from this tree
        if not splittable.any():
            return
        lb, ub, depth, regions = lb[splittable], ub[splittable], depth[splittable] + 1, regions[splittable]
        d = self.rule(smear[splittable], width[splittable], eligible[splittable])
        rows = np.arange(d.size)
        mid = 0.5 * (lb[rows, d] + ub[rows, d])
        left, right = ub.copy(), lb.copy()
        left[rows, d] = right[rows, d] = mid
        self._chunks.append((np.concatenate([lb, right]), np.concatenate([left, ub]),
                             np.concatenate([depth, depth]), np.concatenate([regions, regions]),
                             *([] if state is None else [np.tile(state[splittable], (2, 1))])))
        self.pending += 2 * d.size


def verify_refine_input_crown(
    input_star: Star,
    model,
    spec: Union[LinearSpec, Sequence[LinearSpec]],
    *,
    layers=None,
    node_budget: int = 2_000_000,
    time_budget: Optional[float] = None,
    min_width: float = 1e-6,
    wave: int = 1024,
    device: str = "cpu",
    row_rule: str = "argmax",
    bounds=None,
) -> RefineResult:
    """Input-space BaB with batched-CROWN bounds — the cheap-bounds-in-bulk
    recipe the low-input-dimension regime rewards (what alpha-beta-CROWN runs
    below ~20 inputs), natively in this engine.

    Per iteration a WAVE of input sub-boxes is processed with no LPs at all:
    one batched CROWN pass bounds every box's spec margins in closed form with
    last-layer elision (prune), every box's driving-row vertex is checked by
    one batched EXACT forward pass (SAT), and survivors bisect on the
    CROWN-smear dimension (vectorized; children pushed as one chunk).

    ``spec`` is one unsafe region or a list of them (unsafe is an output in
    ANY of the list, as in ``verify_refine``). One tree serves the whole list:
    a box is bounded once, a region refuted on a box is refuted on its parts,
    and the box is dropped when every region is.

    Soundness mirrors the other drivers: a box is pruned only when a sound
    CROWN bound (float64, widened outward by a rigorous rounding bound)
    proves every point violates some row of every unsafe region; a box that
    cannot be split further degrades the verdict to UNKNOWN, never a false UNSAT. The
    search runs over the input star's outward bounding box, which
    over-approximates constrained input sets (sound on the UNSAT side; the
    LP-grade drivers may be needed to DECIDE genuinely constrained inputs).

    SAT candidates are box vertices projected into the input star's predicate
    set: each vertex is mapped back to predicate coordinates (diagonal input
    maps only; candidates on non-diagonal maps are discarded), clipped into
    the predicate box, and kept only if it satisfies the ``C alpha <= d``
    rows at zero tolerance -- the same contract as
    ``is_true_counterexample``. Membership is checked on those predicate
    coordinates; the rebuilt point ``x = c + alpha * diag`` is not mapped
    back and re-checked, because that round trip can move a corner one ulp
    back outside the predicate box and reject exactly the corner
    counterexamples the projection exists to accept. For box-derived stars
    (``Box.to_star``, which carries raw bounds) the rebuilt point is snapped
    into the user's raw float64 box (``clip_to_raw_box``), which is what a
    zero-tolerance replay checks. Every candidate is then confirmed by a
    single-input exact forward pass into the closed unsafe region.

    ``model`` must be float64 (``TypeError`` otherwise). The counterexample
    checks run on an eval-mode model: a model with a submodule in training
    mode is deep-copied and switched to eval mode first, and the caller's
    model is never modified. A non-finite predicate box is finitized first,
    as in ``verify_refine``; an input set reported empty returns UNSAT only
    when ``Star.is_empty`` confirms the emptiness, and UNKNOWN otherwise.
    If the predicate box cannot be finitized at all (the finitizer raises
    ``ValueError``, e.g. an unconfirmed-infeasible polytope), the result is
    UNKNOWN.

    Known limitation: only the vertex minimizing the driving row is tried per
    box, so a counterexample that exists only at a corner jointly minimizing
    several spec rows (e.g. ``G = -I`` with the unsafe region at one corner)
    can stay UNKNOWN.

    ``bounds`` makes the bounds of a wave: called with the lower and the upper
    ends ``(B, n)`` of the boxes and with a state, it returns an object with
    the ``margin_report`` of ``CrownBatch``, which it replaces, and with its
    own ``state``, an array with one row per box. The parts of a box get the
    row of their box, and the first box None. Its bounds must hold for
    ``model``, rounding included; every prune rests on them.

    ``time_budget`` is checked per wave: wall clock can overshoot by at most
    one wave's processing (~fraction of a second at default sizes);
    ``node_budget`` is exact (waves shrink to the remaining budget).
    """
    import torch

    from n2v.refine.crown_bounds import CrownBatch, prepare_layers

    several = not isinstance(spec, LinearSpec)
    specs: List[LinearSpec] = list(spec) if several else [spec]
    if not specs or not all(isinstance(s, LinearSpec) for s in specs):
        raise TypeError("spec must be a LinearSpec or a non-empty list of LinearSpec")
    if any(s.g.size == 0 for s in specs):
        raise ValueError("an unsafe region without a row holds every output")
    _require_float64_model(model, "verify_refine_input_crown")
    require_gradual_underflow()
    model = _eval_mode_model(model)
    # Interval bounds (the CROWN search box) are undefined on infinite
    # predicate intervals: finitize first, exactly as verify_refine does
    # (an unconfirmed emptiness report gives UNKNOWN, never a vacuous UNSAT).
    input_star, decided = _finite_input_star(input_star, None,
                                             "verify_refine_input_crown")
    if decided is not None:
        return RefineResult(decided, 0, 0)

    if layers is None:
        layers = extract_layers(model)
    prepared = prepare_layers(layers, device=device)
    model_device = next(model.parameters()).device

    # The rows of all regions, stacked. Region s owns the rows of_row == s.
    G = np.vstack([s.G for s in specs])
    g = np.concatenate([s.g for s in specs])
    of_row = np.repeat(np.arange(len(specs)), [s.g.size for s in specs])
    first_row = np.flatnonzero(np.diff(of_row, prepend=-1))
    # The initial box must also cover error from earlier Star operations.
    lb0, ub0 = input_star.estimate_bounds()
    if not (np.isfinite(lb0).all() and np.isfinite(ub0).all()):
        return RefineResult(Status.UNKNOWN, 0, 0)

    # SAT candidates. The search box is the input star's OUTWARD interval (a
    # sound cover for pruning), so its vertices can sit a few ulps outside
    # the input set -- exactly where corner-only counterexamples live. Map
    # each vertex back to predicate coordinates (diagonal input maps only),
    # clip it into the predicate box, require the C rows at zero tolerance,
    # and rebuild the input point; the per-point check below snaps it into
    # the user's raw box like every other witness (clip_to_raw_box).
    c_in = input_star.V[:, 0]
    V_in = input_star.V[:, 1:]
    diag = np.diag(V_in).copy() if V_in.shape[0] == V_in.shape[1] else None
    if diag is not None and not np.array_equal(V_in, np.diag(diag)):
        diag = None
    # A star without predicate variables (a point) has no predicate box and
    # no diagonal map, so the box is read only when the vertices are mapped.
    plb = pub = None
    if diag is not None:
        plb = input_star.predicate_lb.flatten()
        pub = input_star.predicate_ub.flatten()

    def _to_members(X):
        if diag is None:
            return X, np.zeros(X.shape[0], dtype=bool)
        nz = diag != 0.0
        A = np.zeros_like(X)
        A[:, nz] = (X[:, nz] - c_in[nz]) / diag[nz]
        A = np.clip(A, plb, pub)
        member = np.ones(X.shape[0], dtype=bool)
        if input_star.C.size > 0:
            member &= np.all(A @ input_star.C.T <= input_star.d.flatten(),
                             axis=1)
        return c_in + A * diag, member

    # No rule for the input to halve is best everywhere: on some problems one
    # of the two needs more than ten times the boxes of the other. After
    # _ONE_TREE boxes a second tree starts, and the two take turns. Each tree
    # covers the whole input box, so the first one without open boxes decides.
    # `bounds` of the caller come with a smear of their own, which goes first.
    first, second = (_split_dimension, _largest_effect) if bounds is None else (_largest_effect, _split_dimension)
    trees = [_Tree(first, lb0, ub0, len(specs))]
    nodes = max_depth = turn = 0
    start = time.perf_counter()

    while True:
        if any(not tree.pending and not tree.slivers for tree in trees):
            return RefineResult(Status.UNSAT, nodes, max_depth)
        trees = [tree for tree in trees if tree.pending]
        if (not trees or nodes >= node_budget
                or (time_budget is not None and time.perf_counter() - start > time_budget)):
            return RefineResult(Status.UNKNOWN, nodes, max_depth)
        if turn == 0 and len(trees) == 1 and nodes >= _ONE_TREE:
            trees.append(_Tree(second, lb0, ub0, len(specs)))
            turn = 1
        elif turn:
            turn += 1
        tree = trees[turn % len(trees)]
        LB, UB, DEPTH, OPEN, *STATE = tree.take(min(wave, tree.pending, node_budget - nodes))
        nodes += DEPTH.size
        max_depth = max(max_depth, int(DEPTH.max()))

        cb = CrownBatch(prepared, LB, UB, device=device) if bounds is None else bounds(LB, UB, *(STATE or [None]))
        kw = dict(spec_of_row=of_row, open_specs=OPEN) if several else {}
        margin_lo, vertices, smear = cb.margin_report(G, g, row_rule=row_rule, **kw)
        # a region is refuted where one of its rows is violated everywhere
        OPEN = OPEN & ~np.logical_or.reduceat(margin_lo > 0.0, first_row, axis=1)
        undecided = np.flatnonzero(OPEN.any(axis=1))

        if undecided.size:
            # batched EXACT forward on every undecided box's candidate vertex,
            # projected into the input set (only members can decide SAT)
            X, member = _to_members(vertices[undecided])
            with torch.no_grad():
                Y = model(torch.as_tensor(X, dtype=torch.float64)
                          .to(model_device)).cpu().numpy()
            unsafe = np.logical_and.reduceat(G @ Y.T - g[:, None] <= 0.0, first_row, axis=0)
            hits = np.flatnonzero(unsafe.any(axis=0) & member)
            for h in hits:
                x = clip_to_raw_box(X[int(h)], input_star)
                # SOUNDNESS OF THE WITNESS: the batched GEMM margin rounds
                # differently from the per-point path the replay uses;
                # re-validate with a single-input forward at zero tolerance.
                with torch.no_grad():
                    y1 = (model(torch.as_tensor(x, dtype=torch.float64)
                                .unsqueeze(0).to(model_device))
                          .cpu().numpy().flatten())
                if any(bool(np.all(s.G @ y1 - s.g <= 0.0)) for s in specs):
                    return RefineResult(Status.SAT, nodes, max_depth,
                                        counterexample_x=x)

            tree.halve(LB[undecided], UB[undecided], DEPTH[undecided], OPEN[undecided], smear[undecided], min_width,
                       None if bounds is None else cb.state[undecided])
