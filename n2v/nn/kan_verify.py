"""
Verify a property of a Kolmogorov-Arnold network.

:func:`verify_kan` puts every KAN method in n2v behind one call.  Specifications
are the usual n2v ones: a :class:`~n2v.sets.HalfSpace` (or list, or loaded
VNN-LIB property) describing the *unsafe* outputs.
"""

import copy
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import lil_matrix

from n2v.nn.kan_crown import KANBounder, _Linear, branch_and_bound
from n2v.specs.types import unsafe_groups
from n2v.utils.lpsolver import lp_bounds

__all__ = ["verify_kan", "KANVerifyResult", "KAN_METHODS"]

KAN_METHODS = ("auto", "ibp", "crown", "alpha-crown", "beta-crown",
               "star-approx", "star-split", "star-exact", "milp")
_EXACT = ("star-exact", "milp")
#: Slack for the margin proposed by the MILP solver.
_MILP_TOL = 1e-6


@dataclass
class KANVerifyResult:
    """Outcome of :func:`verify_kan`.

    Attributes:
        verdict: ``'VERIFIED'`` (no input in the box is unsafe), ``'FALSIFIED'``
            (``counterexample`` is unsafe, checked by running the network) or
            ``'UNKNOWN'``.
        margin: Certified distance to the unsafe region in the units of the
            specification: positive iff verified. ``None`` when falsified.
        counterexample: Input of an unsafe output, or ``None``.
        method: Method that produced the verdict.
        time_s: Wall time.
        nodes: Stars, or subdomains checked by branch and bound.
        reason: Why a verdict is ``'UNKNOWN'``.
    """

    verdict: str
    margin: Optional[float] = None
    counterexample: Optional[np.ndarray] = None
    method: str = ""
    time_s: float = 0.0
    nodes: int = 0
    reason: str = ""


class _Spec:
    """Unsafe region ``AND_groups OR_halfspaces AND_rows (G_i y <= g_i)``."""

    def __init__(self, spec, n_out):
        self.groups = unsafe_groups(spec)
        self.G, self.g, self.index = [], [], []
        for group in self.groups:
            ids = []
            for hs in group:
                if hs.dim != n_out:
                    raise ValueError(f"specification is over {hs.dim} outputs, "
                                     f"the network has {n_out}")
                ids.append(range(len(self.g), len(self.g) + len(hs.g)))
                self.G.extend(hs.G)
                self.g.extend(hs.g.ravel())
            self.index.append(ids)
        self.G, self.g = np.array(self.G), np.array(self.g)

    def margin(self, rows: np.ndarray) -> np.ndarray:
        """From values of ``G y - g`` along axis 0: positive iff safe."""
        return np.max([np.min([np.max(rows[list(r)], axis=0) for r in ids], axis=0)
                       for ids in self.index], axis=0)

    def margin_torch(self, y: torch.Tensor) -> torch.Tensor:
        """:meth:`margin` of a batch of outputs ``(B, n_out)``, differentiable."""
        rows = y @ torch.as_tensor(self.G).T - torch.as_tensor(self.g)
        return torch.stack([torch.stack([rows[:, list(r)].amax(1) for r in ids]).amin(0)
                            for ids in self.index]).amax(0)


def verify_kan(
    model: nn.Module,
    lb: np.ndarray,
    ub: np.ndarray,
    spec,
    method: str = "auto",
    *,
    timeout_s: float = 60.0,
    attack: bool = True,
    seed: int = 0,
    **options,
) -> KANVerifyResult:
    """
    Decide whether a KAN can reach an unsafe output from an input box.

    Args:
        model: ``nn.Sequential`` of ``KANLinear`` and ``nn.Linear`` layers, such
            as a :class:`~n2v.nn.KAN`. It is verified as the float64 function its
            stored parameters define.
        lb, ub: Input box.
        spec: Unsafe output region: ``HalfSpace``, list of them (any), or a
            property loaded with :func:`n2v.utils.load_vnnlib`.
        method: One of

            - ``'auto'``: CROWN first, then a complete method -- MILP for a
              piecewise-affine KAN, branch and bound otherwise.
            - ``'ibp'``, ``'crown'``, ``'alpha-crown'``: fast, incomplete.
            - ``'beta-crown'``: branch and bound; refines until ``timeout_s``.
            - ``'star-approx'``, ``'star-split'``: star reachability without and
              with knot splitting.
            - ``'star-exact'``, ``'milp'``: exact, for order-1 KANs without base
              branch. Branch and bound checks a positive margin of the MILP, since
              the solver works with tolerances. If the time ends during this check,
              the margin is what has been proved so far.
        timeout_s: Budget for ``'beta-crown'`` and ``'milp'``. The other methods
            run to completion.
        attack: Search for a counterexample first.
        seed: Seed of the attack.
        **options: ``max_nodes`` and ``branch`` for ``'beta-crown'`` (see
            :func:`~n2v.nn.kan_crown.branch_and_bound`); ``kan_max_stars`` and
            ``kan_tighten`` for the star methods.

    Returns:
        :class:`KANVerifyResult`.

    Example:
        >>> # is the output positive on the whole box?
        >>> r = verify_kan(net, [-0.1, -0.1], [0.1, 0.1], HalfSpace([[1.0]], [[0.0]]))
        >>> r.verdict, r.margin
    """
    unknown = set(options) - {"max_nodes", "branch", "kan_max_stars", "kan_tighten"}
    if unknown:
        raise TypeError(f"unknown option(s) {sorted(unknown)}")
    if method not in KAN_METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {KAN_METHODS}")
    t0 = time.monotonic()
    lb, ub = (np.asarray(v, dtype=np.float64).ravel() for v in (lb, ub))
    if lb.shape != ub.shape or np.any(lb > ub):
        raise ValueError("need lb <= ub of equal length")
    net = KANBounder(model)
    if len(lb) != net.n_in:
        raise ValueError(f"the network has {net.n_in} inputs, the box {len(lb)}")
    if method in _EXACT and not net.is_piecewise_affine:
        raise ValueError(
            f"method={method!r} needs a piecewise affine KAN (spline_order=1, "
            f"use_base=False); use 'beta-crown' or 'star-split'")
    prop = _Spec(spec, net.n_out)
    exact64 = copy.deepcopy(model).cpu().double().eval()

    def unsafe(x):
        """Whether the network itself, run in float64, gives an unsafe output for ``x``."""
        with torch.no_grad():
            y = exact64(torch.as_tensor(x[None], dtype=torch.float64))
        return float(prop.margin_torch(y)[0]) <= 0.0

    def finish(r, used):
        """Add the method and the time to a result."""
        r.method, r.time_s = used, time.monotonic() - t0
        return r

    if attack:
        x = _attack(exact64, lb, ub, prop, seed)
        if x is not None and unsafe(x):
            return finish(KANVerifyResult("FALSIFIED", counterexample=x), "attack")

    deadline = t0 + timeout_s
    if method == "auto":
        r = _by_bounds(net, lb, ub, prop, unsafe, "crown")
        if r.verdict != "UNKNOWN":
            return finish(r, "crown")
        method = "milp" if net.is_piecewise_affine else "beta-crown"
    if method in ("ibp", "crown", "alpha-crown"):
        return finish(_by_bounds(net, lb, ub, prop, unsafe, method), method)
    if method == "beta-crown":
        o = branch_and_bound(net, lb, ub, prop.G, -prop.g,
                             lambda v: float(prop.margin(v)), unsafe, deadline,
                             max_nodes=options.get("max_nodes", 100_000),
                             branch=options.get("branch", "auto"))
        return finish(KANVerifyResult(o.verdict, o.margin, o.counterexample,
                                      nodes=o.nodes, reason=o.reason), method)
    if method == "milp":
        return finish(_by_milp(net, lb, ub, prop, unsafe, deadline), method)
    return finish(_by_stars(model, lb, ub, prop, unsafe, method, options), method)


def _attack(model, lb, ub, prop, seed, n=2000, restarts=16, steps=60):
    """Uniform samples, then sign-gradient descent on the safety margin."""
    rng = np.random.default_rng(seed)
    X = np.vstack([0.5 * (lb + ub), rng.uniform(lb, ub, size=(n, len(lb)))])
    lo, hi = torch.as_tensor(lb), torch.as_tensor(ub)
    x = torch.as_tensor(X)
    with torch.no_grad():
        m = prop.margin_torch(model(x))
    if m.min() > 0:
        x = x[torch.argsort(m)[:restarts]].clone()
        for k in range(steps):
            x.requires_grad_(True)
            m = prop.margin_torch(model(x))
            if m.min() <= 0:
                break
            g, = torch.autograd.grad(m.sum(), x)
            step = 0.25 * (1 - k / steps) * (hi - lo)
            x = torch.clamp(x.detach() - step * g.sign(), lo, hi)
        with torch.no_grad():
            m = prop.margin_torch(model(x))
    return x.detach()[int(m.argmin())].numpy() if m.min() <= 0 else None


def _decide(margin, candidates, unsafe, nodes=0) -> KANVerifyResult:
    """A verdict from a certified margin, or from a candidate that the network confirms."""
    if margin > 0:
        return KANVerifyResult("VERIFIED", float(margin), nodes=nodes)
    for x in candidates:
        if unsafe(x):
            return KANVerifyResult("FALSIFIED", counterexample=x, nodes=nodes)
    return KANVerifyResult("UNKNOWN", float(margin), nodes=nodes,
                           reason="the bound is not tight enough to decide")


def _by_bounds(net, lb, ub, prop, unsafe, method):
    """Bound every row of the specification once, without branching."""
    r = net.lower_bounds(lb, ub, prop.G, -prop.g, method=method)
    return _decide(prop.margin(r.lb), np.unique(r.x, axis=0), unsafe)


def _by_stars(model, lb, ub, prop, unsafe, method, options):
    """Margin of the specification over the output stars of :meth:`NeuralNetwork.reach`."""
    from n2v.nn.neural_network import NeuralNetwork
    from n2v.sets import Star
    start = Star.from_bounds(lb, ub)
    stars = NeuralNetwork(model).reach(
        start, method="exact" if method == "star-exact" else "approx",
        kan_split=method != "star-approx",
        kan_max_stars=options.get("kan_max_stars"),
        kan_tighten=options.get("kan_tighten"))
    candidates, per_group = [], []
    for group in prop.groups:
        worst = np.inf
        for hs in group:
            for s in stars:
                if _star_margin_estimate(s, hs) >= worst:
                    continue                     # cannot lower the minimum
                m, a = _star_margin(s, hs)
                if m < worst:
                    worst = m
                if m <= 0 and a is not None:
                    # the first predicate variables are still the input box's
                    x = start.V[:, 0] + start.V[:, 1:] @ a[:start.num_generators]
                    candidates.append(np.clip(x, lb, ub))
        per_group.append(worst)
    return _decide(max(per_group), candidates, unsafe, len(stars))


def _star_margin_estimate(star, hs):
    """Cheap lower bound of :func:`_star_margin` from the interval bounds."""
    low, _ = star.affine_map(hs.G, -hs.g).estimate_bounds()
    return float(np.max(low))


def _star_margin(star, hs):
    """A lower bound of ``min_y max_i (G_i y - g_i)`` over a star, and the
    minimiser that the solver found.

    The bound is the certified one of the LP layer.  Only a proof of
    infeasibility makes a star count as empty, and any other failure gives
    ``-inf`` (nothing proved).
    """
    rows = star.affine_map(hs.G, -hs.g)              # G y - g, with its rounding radius
    if star.num_generators == 0:
        return float(np.max(rows.estimate_bounds()[0])), np.zeros(0)
    m = star.num_generators
    # minimise t with rows_i(a) <= t
    A = np.vstack([np.hstack([rows.V[:, 1:], -np.ones((rows.dim, 1))]),
                   np.hstack([star.C, np.zeros((star.C.shape[0], 1))])])
    b = np.concatenate([-rows.V[:, 0], star.d.ravel()])
    low, high = rows.estimate_bounds()
    lb = np.append(star.predicate_lb.ravel(), low.min() - 1.0)
    ub = np.append(star.predicate_ub.ravel(), high.max() + 1.0)
    cost = np.zeros(m + 1)
    cost[-1] = 1.0
    bound, = lp_bounds([cost], A, b, lb, ub)
    if bound.status == "optimal":
        r = linprog(cost, A_ub=A, b_ub=b, bounds=np.column_stack([lb, ub]), method="highs")
        return float(bound.value - rows.rounding_radius.max()), None if r.x is None else r.x[:m]
    if bound.status == "infeasible" and star.is_empty():
        return np.inf, None
    return -np.inf, None


def _by_milp(net, lb, ub, prop, unsafe, deadline):
    """Exact optimum over a piecewise-affine KAN as a mixed-integer program.

    One binary per input coordinate and knot cell selects the cell, and a copy of
    the coordinate lives in each cell.  This "multiple choice" encoding has no
    big-M constants, and its linear relaxation is the convex hull of all edges
    leaving a coordinate.
    """
    # Variables: the inputs, then per KAN layer a binary "pick" and a copy "part" of the
    # coordinate per cell, and the outputs of the hidden layers.
    boxes = net._forward_boxes(lb, ub, {})[0]
    n_var = len(lb)
    v_lo, v_hi = [lb], [ub]
    integer = [np.zeros(n_var)]
    rows = []                                    # (cols, vals, lo, hi)
    current = [([p], [1.0], 0.0) for p in range(n_var)]     # affine expressions

    def new(lo, hi, is_int=0):
        """Add variables with the given bounds, and return their indices."""
        nonlocal n_var
        ids = np.arange(n_var, n_var + len(lo))
        n_var += len(lo)
        v_lo.append(np.asarray(lo, float))
        v_hi.append(np.asarray(hi, float))
        integer.append(np.full(len(lo), is_int))
        return ids

    def combine(weights, exprs, const=0.0):
        """The weighted sum of affine expressions ``(columns, values, constant)``."""
        cols, vals = [], []
        for w, (c, v, k) in zip(weights, exprs):
            if w != 0.0:
                cols += list(c)
                vals += [w * u for u in v]
                const += w * k
        return cols, vals, const

    for i, layer in enumerate(net.layers):
        if isinstance(layer, _Linear):
            current = [combine(w, current, b) for w, b in zip(layer.W, layer.b)]
            continue
        lo, hi = boxes[i]
        if i:                                    # keep propagated bounds slack
            pad = 1e-7 * (1.0 + np.abs(lo) + np.abs(hi))
            lo, hi = lo - pad, hi + pad
        out = [([], [], 0.0) for _ in range(layer.n_out)]
        pc = layer.pieces(lo[None], hi[None])
        for p in range(layer.n_in):
            mine = np.nonzero(pc.p == p)[0]
            a, b, cell = pc.a[mine], pc.b[mine], pc.cell[mine]
            pick = new(np.zeros(len(mine)), np.ones(len(mine)), 1)
            part = new(np.minimum(a, 0), np.maximum(b, 0))
            # Exactly one cell is picked. l pick <= part <= h pick: a copy lies in its cell
            # if the cell is picked, and is 0 otherwise.
            rows.append((pick, np.ones(len(mine)), 1.0, 1.0))
            for c, x, l, h in zip(pick, part, a, b):
                rows.append(([x, c], [1.0, -h], -np.inf, 0.0))
                rows.append(([x, c], [1.0, -l], 0.0, np.inf))
            cols, vals, const = current[p]       # sum of copies == coordinate
            rows.append((list(part) + list(cols), [1.0] * len(part)
                         + [-v for v in vals], const, const))
            coef = np.where((cell >= 0)[None, :, None],
                            layer.poly[:, p, np.maximum(cell, 0), :2], 0.0)
            # On cell [l, h] the edge is c0 + c1 (x - left), linear in part and pick.
            left = layer.knots[p, np.maximum(cell, 0)]
            for q in range(layer.n_out):
                sl = coef[q, :, 1]
                out[q][0].extend(part)
                out[q][1].extend(sl)
                out[q][0].extend(pick)
                out[q][1].extend(coef[q, :, 0] - sl * left)
        if i < len(net.layers) - 1:
            # name the outputs, so that deeper rows stay sparse
            z = new(np.full(layer.n_out, -np.inf), np.full(layer.n_out, np.inf))
            for zq, (cols, vals, const) in zip(z, out):
                rows.append(([zq] + cols, [1.0] + [-v for v in vals], const, const))
            out = [([zq], [1.0], 0.0) for zq in z]
        current = out
    # The objective: t is at least every row of a half-space, and is minimised.
    t = new([-np.inf], [np.inf])[0]

    # The network's rows are the same for every half-space, so they are built once.
    base = lil_matrix((len(rows), n_var))
    lo_r, hi_r = np.empty(len(rows)), np.empty(len(rows))
    for k, (cols, vals, l, h) in enumerate(rows):
        for c, v in zip(cols, vals):
            base[k, c] += v
        lo_r[k], hi_r[k] = l, h
    base = LinearConstraint(base.tocsr(), lo_r, hi_r)
    bounds = Bounds(np.concatenate(v_lo), np.concatenate(v_hi))
    integer = np.concatenate(integer)
    cost = np.zeros(n_var)
    cost[t] = 1.0

    per_group, reason = [], ""
    for group in prop.groups:
        worst = np.inf
        for hs in group:
            left = deadline - time.monotonic()
            if left <= 0:
                worst, reason = -np.inf, "timeout"
                break
            A, top = lil_matrix((len(hs.g), n_var)), np.empty(len(hs.g))
            for k, (w, g) in enumerate(zip(hs.G, hs.g.ravel())):
                cols, vals, const = combine(w, current)
                for c, v in zip(cols, vals):
                    A[k, c] += v
                A[k, t] = -1.0
                top[k] = g - const
            res = milp(cost, integrality=integer, bounds=bounds,
                       constraints=[base, LinearConstraint(A.tocsr(), -np.inf, top)],
                       options={"time_limit": left, "mip_rel_gap": 1e-6})
            if res.x is not None:
                x = np.clip(res.x[:len(lb)], lb, ub)
                if unsafe(x):
                    return KANVerifyResult("FALSIFIED", counterexample=x)
            dual = getattr(res, "mip_dual_bound", None)
            ok = res.status in (0, 1) and dual is not None and np.isfinite(dual)
            worst = min(worst, float(dual) - _MILP_TOL if ok else -np.inf)
            if res.status != 0:
                reason = res.message
        per_group.append(worst)
    proposed = max(per_group)
    if time.monotonic() >= deadline:
        return KANVerifyResult("UNKNOWN", reason="timeout")
    if proposed <= 0:
        return KANVerifyResult("UNKNOWN", reason=reason or "no positive MILP margin")
    # The solver may drop small coefficients. Certify its proposed margin
    # on the original network within the remaining time.
    check = branch_and_bound(net, lb, ub, prop.G, -prop.g,
                             lambda v: float(prop.margin(v)) - proposed,
                             unsafe, deadline, root_iters=0, child_iters=0)
    verdict, margin = check.verdict, None
    if verdict == "VERIFIED":
        margin = proposed
    elif verdict == "UNKNOWN" and check.margin + proposed > 0:
        # The search stopped before it reached the proposed margin, but what it has proved
        # so far is enough for the property.
        verdict, margin = "VERIFIED", check.margin + proposed
    return KANVerifyResult(verdict, margin, check.counterexample, nodes=check.nodes,
                           reason="" if verdict == "VERIFIED" else check.reason)
