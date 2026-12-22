"""
Linear bound propagation (CROWN) for Kolmogorov-Arnold networks.

Three bounds of increasing strength on ``C @ f(x) + d`` over a box, all sound:

``crown``
    Every edge is replaced by two parallel lines at its chord slope, and the
    lines are substituted backwards from the output to the input box.
``alpha-crown``
    The slope of every line is a free parameter, tuned by gradient ascent.  The
    offsets of :class:`~n2v.nn.kan_bounds.EdgeFunctions` are certified for *any*
    slope, so each iterate is itself a valid bound.
``beta-crown``
    Branch and bound on input and hidden nodes.  A hidden split ``z <= t`` enters
    the bound through a Lagrange multiplier ``beta >= 0``; any such multiplier is
    sound on the subdomain.  See :func:`branch_and_bound`.

In all of them the last KAN layer is bounded through its *combined* edges
``sum_q C[k,q] phi_{q,p}``, which keeps the correlation between outputs.

Networks are sequences of ``KANLinear`` and ``nn.Linear`` layers.
"""

import heapq
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from n2v.nn.kan import KANLinear
from n2v.nn.kan_bounds import EdgeFunctions

__all__ = ["KANBounder", "crown_bounds", "branch_and_bound", "BaBOutcome"]

_IGNORED = (nn.Identity, nn.Flatten, nn.Dropout)
#: Hidden layers whose slope table would exceed this many floats keep the chord.
_MAX_TABLE = 20_000_000
#: Up to this many inputs, branch and bound splits the input box only.
INPUT_SPLIT_MAX_DIM = 6


@dataclass
class _Linear:
    W: np.ndarray
    b: np.ndarray


@dataclass
class _Bounds:
    """Result of bounding ``C f + d`` from below on one (sub)domain."""

    lb: np.ndarray                              # (K,), +inf if infeasible
    x: np.ndarray                               # (K, n) minimisers of the bound
    boxes: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    gaps: Dict[tuple, np.ndarray] = field(default_factory=dict)
    params: Dict[tuple, np.ndarray] = field(default_factory=dict)
    infeasible: bool = False


def _flatten(model: nn.Module) -> List[nn.Module]:
    if isinstance(model, nn.Sequential):
        return [m for child in model for m in _flatten(child)]
    return [model]


class KANBounder:
    """Bounds for one network, with its edge polynomials prepared once.

    Args:
        model: ``nn.Sequential`` (nesting allowed) of ``KANLinear`` and
            ``nn.Linear`` layers with at least one ``KANLinear``.
    """

    def __init__(self, model: nn.Module) -> None:
        self.layers: list = []
        for m in _flatten(model):
            if isinstance(m, KANLinear):
                self.layers.append(EdgeFunctions(m))
            elif isinstance(m, nn.Linear):
                W = m.weight.detach().cpu().double().numpy()
                b = (np.zeros(W.shape[0]) if m.bias is None
                     else m.bias.detach().cpu().double().numpy())
                self.layers.append(_Linear(W, b))
            elif not isinstance(m, _IGNORED):
                raise NotImplementedError(
                    f"KAN bound propagation supports KANLinear and nn.Linear "
                    f"layers, got {type(m).__name__}. NeuralNetwork.reach "
                    f"handles mixed networks.")
        #: Positions of the KAN layers.
        self.kan = [i for i, m in enumerate(self.layers) if isinstance(m, EdgeFunctions)]
        if not self.kan:
            raise ValueError("the network has no KANLinear layer")
        first = self.layers[0]
        self.n_in = first.n_in if isinstance(first, EdgeFunctions) else first.W.shape[1]
        last = self.layers[-1]
        self.n_out = last.n_out if isinstance(last, EdgeFunctions) else last.W.shape[0]

    @property
    def is_piecewise_affine(self) -> bool:
        return all(self.layers[i].is_piecewise_affine for i in self.kan)

    # ----------------------------------------------------- intermediate boxes

    def _forward_boxes(self, lo, hi, splits, use_crown=True):
        """Certified input box and relaxation of every layer.

        Every box is the intersection of interval propagation, a CROWN pass and
        the split constraints, each valid on the subdomain.  Returns ``None`` if
        the constraints are contradictory, i.e. the subdomain is empty.
        """
        boxes, relax = [(lo, hi)], []
        for i, layer in enumerate(self.layers):
            lo, hi = boxes[i]
            if isinstance(layer, _Linear):
                relax.append(None)
                mid, rad = 0.5 * (lo + hi), 0.5 * (hi - lo)
                c, r = layer.W @ mid + layer.b, np.abs(layer.W) @ rad
                nlo, nhi = c - r, c + r
            else:
                r = layer.relax(lo, hi)
                relax.append(r)
                nlo, nhi = r.lo.sum(axis=1), r.hi.sum(axis=1)
            if i == len(self.layers) - 1:
                boxes.append((nlo, nhi))
                break
            if use_crown and any(j < i for j in self.kan):
                eye = np.eye(len(nlo))
                clo = self._substitute(eye, i, boxes[0], relax)[0]
                chi = -self._substitute(-eye, i, boxes[0], relax)[0]
                nlo, nhi = np.maximum(nlo, clo), np.minimum(nhi, chi)
            if i + 1 in splits:
                nlo = np.maximum(nlo, splits[i + 1][0])
                nhi = np.minimum(nhi, splits[i + 1][1])
            slack = 1e-9 * (1.0 + np.abs(nlo) + np.abs(nhi))
            if np.any(nlo > nhi + slack):
                return None
            nlo, nhi = np.minimum(nlo, nhi), np.maximum(nlo, nhi)
            boxes.append((nlo, nhi))
        return boxes, relax

    def _substitute(self, C, last, box, relax):
        """Lower bound of ``C @ z``, ``z`` the output of layer ``last``, using
        the parallel lines in ``relax``.  Returns ``(lb, x)``."""
        Lam, const = np.array(C, dtype=np.float64), np.zeros(len(C))
        for i in range(last, -1, -1):
            layer = self.layers[i]
            if isinstance(layer, _Linear):
                const = const + Lam @ layer.b
                Lam = Lam @ layer.W
            else:
                r = relax[i]
                const = const + (np.maximum(Lam, 0) @ r.off_lo.sum(axis=1)
                                 + np.minimum(Lam, 0) @ r.off_hi.sum(axis=1))
                Lam = Lam @ r.slope
        x = np.where(Lam >= 0, box[0], box[1])
        return const + (Lam * x).sum(axis=1), x

    def _fold_tail(self, C, d):
        """Absorb the linear layers after the last KAN layer into ``(C, d)``."""
        C, d = np.atleast_2d(np.asarray(C, np.float64)), np.asarray(d, np.float64)
        for layer in reversed(self.layers[self.kan[-1] + 1:]):
            d = d + C @ layer.b
            C = C @ layer.W
        return C, d

    # ------------------------------------------------------------------ bounds

    def lower_bounds(self, lo, hi, C, d=None, method="crown", iters=40,
                     splits=None, warm=None) -> _Bounds:
        """Certified lower bounds of ``C @ f(x) + d`` over ``lo <= x <= hi``.

        Args:
            method: ``'ibp'``, ``'crown'`` or ``'alpha-crown'``. Each is at least
                as tight as the one before.
            iters: Gradient steps for ``'alpha-crown'``.
            splits: ``{i: (lo, hi)}`` extra bounds on the input of layer ``i``.
            warm: Slopes and multipliers to start from (``_Bounds.params``).
        """
        lo, hi = (np.asarray(v, dtype=np.float64).ravel() for v in (lo, hi))
        C = np.atleast_2d(np.asarray(C, dtype=np.float64))
        d = np.zeros(len(C)) if d is None else np.asarray(d, np.float64).ravel()
        splits = splits or {}
        done = self._forward_boxes(lo, hi, splits, use_crown=method != "ibp")
        if done is None:
            return _Bounds(np.full(len(C), np.inf), np.tile(lo, (len(C), 1)),
                           infeasible=True)
        boxes, relax = done
        Ct, dt = self._fold_tail(C, d)
        top = self.kan[-1]
        g = self.layers[top].combine(Ct)
        r = g.relax(*boxes[top])
        ibp = r.lo.sum(axis=1) + dt
        centre = np.tile(0.5 * (lo + hi), (len(C), 1))
        if method == "ibp":
            return _Bounds(ibp, centre, boxes)
        if top:
            lb, x = self._substitute(r.slope, top - 1, boxes[0], relax)
        else:
            x = np.where(r.slope >= 0, lo, hi)
            lb = (r.slope * x).sum(axis=1)
        out = _Bounds(lb + r.off_lo.sum(axis=1) + dt, x, boxes)
        if method == "alpha-crown":
            tuned = self._tune(g, r, dt, boxes, relax, splits, warm, iters)
            better = tuned.lb > out.lb
            out.lb = np.where(better, tuned.lb, out.lb)
            out.x = np.where(better[:, None], tuned.x, out.x)
            out.gaps, out.params = tuned.gaps, tuned.params
        elif method != "crown":
            raise ValueError(f"unknown bound method {method!r}")
        out.lb = np.maximum(out.lb, ibp)
        return out

    def _tune(self, g, r, d, boxes, relax, splits, warm, iters) -> _Bounds:
        """Gradient ascent on slopes and multipliers; every iterate is certified."""
        T = lambda v: torch.as_tensor(v, dtype=torch.float64)      # noqa: E731
        K, top = g.n_out, self.kan[-1]
        params, table = {}, {}

        def start(i, side, shape):
            old = None if warm is None else warm.get((i, side))
            if old is None or old.shape != tuple(shape):
                return torch.zeros(shape, dtype=torch.float64)
            return T(old).clone()

        def add(i, edges, slope, shape):
            X, low, high = edges.table(*boxes[i])
            width = np.maximum(boxes[i][1] - boxes[i][0], 1e-12)
            # natural unit of a slope: how much the edge varies per input width
            unit = (high.max(axis=-1) - low.min(axis=-1)) / width
            table[i] = tuple(T(v) for v in (X, low, high, slope, unit))
            for side in ("lo", "hi")[:1 if i == top else 2]:
                params[i, side] = start(i, side, shape)

        add(top, g, r.slope, (K, g.n_in))
        for i in self.kan[:-1]:
            e = self.layers[i]
            n = int(np.bincount(e.pieces(*(b[None] for b in boxes[i])).p).max()) * 33
            if K * e.n_out * e.n_in * n <= _MAX_TABLE:
                add(i, e, relax[i].slope, (K, e.n_out, e.n_in))
        for i, (slo, shi) in splits.items():
            for side, t in (("up", shi), ("dn", slo)):
                if np.isfinite(t).any():
                    params[i, side] = start(i, side, (K, len(t)))
        for v in params.values():
            v.requires_grad_(True)
        lo0, hi0 = T(boxes[0][0]), T(boxes[0][1])

        def multipliers(i, Lam, const):
            for side, sign, t in (("up", 1.0, 1), ("dn", -1.0, 0)):
                if (i, side) in params:
                    limit = splits[i][t]
                    use = np.isfinite(limit)
                    b = params[i, side].clamp(min=0) * T(use.astype(float))
                    Lam = Lam + sign * b
                    const = const - sign * (b * T(np.where(use, limit, 0.0))).sum(-1)
            return Lam, const

        def bound(record=False):
            gaps = {}
            X, low, high, base, unit = table[top]
            a = base + unit * params[top, "lo"]
            res = low - a[..., None] * X
            Lam, const = a, res.amin(-1).sum(-1)
            if record:
                gaps[top] = ((high - a[..., None] * X).amax(-1) - res.amin(-1))
            Lam, const = multipliers(top, Lam, const)
            for i in range(top - 1, -1, -1):
                layer = self.layers[i]
                if isinstance(layer, _Linear):
                    const = const + Lam @ T(layer.b)
                    Lam = Lam @ T(layer.W)
                elif i in table:
                    X, low, high, base, unit = table[i]
                    pos = Lam >= 0
                    a = base + unit * torch.where(
                        pos[..., None], params[i, "lo"], params[i, "hi"])
                    line = a[..., None] * X
                    dn, up = (low - line).amin(-1), (high - line).amax(-1)
                    const = const + (Lam[..., None] * torch.where(
                        pos[..., None], dn, up)).sum((-1, -2))
                    if record:
                        gaps[i] = (Lam.abs()[..., None] * (up - dn)).sum(1)
                    Lam = (Lam[..., None] * a).sum(1)
                else:
                    q = relax[i]
                    const = const + (Lam.clamp(min=0) @ T(q.off_lo.sum(1))
                                     + Lam.clamp(max=0) @ T(q.off_hi.sum(1)))
                    if record:
                        gaps[i] = Lam.abs() @ T(q.off_hi - q.off_lo)
                    Lam = Lam @ T(q.slope)
                Lam, const = multipliers(i, Lam, const)
            x = torch.where(Lam >= 0, lo0, hi0)
            return const + (Lam * x).sum(-1) + T(d), x, gaps

        best = torch.full((K,), -np.inf, dtype=torch.float64)
        best_x = torch.zeros(K, len(lo0), dtype=torch.float64)
        kept = {k: v.detach().clone() for k, v in params.items()}
        opt = torch.optim.Adam(params.values(), lr=0.1)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.97)
        for it in range(iters + 1):
            lb, x, _ = bound()
            with torch.no_grad():
                up = lb > best
                best = torch.where(up, lb, best)
                best_x[up] = x[up]
                for k, v in params.items():
                    kept[k][up] = v[up]
            if it == iters:
                break
            opt.zero_grad()
            (-lb.sum()).backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for (_, side), v in params.items():
                    if side in ("up", "dn"):
                        v.clamp_(min=0)
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(kept[k])
            gaps = bound(record=True)[2]
        return _Bounds(best.numpy(), best_x.numpy(), boxes,
                       {i: v.numpy() for i, v in gaps.items()},
                       {k: v.numpy() for k, v in kept.items()})


def crown_bounds(model, lb, ub, C=None, method="crown", iters=40):
    """Certified lower and upper bounds on the outputs of a KAN over a box.

    Args:
        model: ``nn.Sequential`` of ``KANLinear`` / ``nn.Linear`` layers.
        lb, ub: Input box.
        C: Optional matrix; bounds are then on ``C @ f(x)``.
        method: ``'ibp'``, ``'crown'`` or ``'alpha-crown'``.
        iters: Gradient steps for ``'alpha-crown'``.

    Returns:
        ``(lo, hi)``, each of length ``n_out`` (or the number of rows of ``C``).

    Example:
        >>> lo, hi = crown_bounds(KAN([2, 5, 1]), [-0.1, -0.1], [0.1, 0.1])
    """
    net = KANBounder(model)
    C = np.eye(net.n_out) if C is None else np.atleast_2d(np.asarray(C, np.float64))
    r = net.lower_bounds(lb, ub, np.vstack([C, -C]), method=method, iters=iters)
    return r.lb[:len(C)], -r.lb[len(C):]


# ---------------------------------------------------------------------------
# Branch and bound
# ---------------------------------------------------------------------------

@dataclass
class BaBOutcome:
    verdict: str                                # VERIFIED | FALSIFIED | UNKNOWN
    margin: Optional[float]                     # certified, over the whole box
    counterexample: Optional[np.ndarray]
    nodes: int
    reason: str = ""


def _split_point(knots: np.ndarray, lo: float, hi: float) -> float:
    """The knot nearest the middle, unless it sits too close to an end."""
    mid = 0.5 * (lo + hi)
    inner = knots[(knots > lo + 0.1 * (hi - lo)) & (knots < hi - 0.1 * (hi - lo))]
    return float(inner[np.argmin(np.abs(inner - mid))]) if len(inner) else mid


def branch_and_bound(
    net: KANBounder,
    lo: np.ndarray,
    hi: np.ndarray,
    C: np.ndarray,
    d: np.ndarray,
    margin: Callable[[np.ndarray], float],
    violates: Callable[[np.ndarray], bool],
    deadline: float,
    max_nodes: int = 100_000,
    root_iters: int = 40,
    child_iters: int = 5,
    branch: str = "auto",
) -> BaBOutcome:
    """beta-CROWN for KANs: best-first search over input and hidden splits.

    Args:
        C, d: Rows whose lower bounds decide the property.
        margin: Turns lower bounds of ``C f + d`` into one number that is
            positive only if the property holds on the subdomain.  Must be
            non-decreasing in every row.
        violates: Re-executes a candidate input on the network.
        deadline: ``time.monotonic()`` value at which to stop.
        branch: ``'input'`` splits only the input box, ``'node'`` also splits
            hidden nodes. ``'auto'`` picks ``'input'`` up to
            :data:`INPUT_SPLIT_MAX_DIM` inputs: each such split tightens every
            layer, but their number grows exponentially with the dimension.
    """
    if branch not in ("auto", "input", "node"):
        raise ValueError(f"branch must be 'auto', 'input' or 'node', got {branch!r}")
    input_only = branch == "input" or (
        branch == "auto" and net.n_in <= INPUT_SPLIT_MAX_DIM)
    lo, hi = (np.asarray(v, np.float64).ravel() for v in (lo, hi))
    heap, tick, nodes = [], 0, 0
    closed = np.inf                              # smallest margin among closed

    def visit(a, b, splits, warm, iters, floor):
        """Bound one subdomain; returns a counterexample or None."""
        nonlocal tick, nodes, closed
        nodes += 1
        r = net.lower_bounds(a, b, C, d, "alpha-crown", iters, splits, warm)
        if r.infeasible:
            return None
        # a child inherits its parent's bound, which also holds on it
        r.lb = np.maximum(r.lb, floor)
        m = margin(r.lb)
        if m > 0:
            closed = min(closed, m)
            return None
        for x in np.unique(np.clip(r.x, a, b), axis=0):
            if violates(x):
                return x
        tick += 1
        heapq.heappush(heap, (m, tick, a, b, splits, r))
        return None

    cex = visit(lo, hi, {}, None, root_iters, np.full(len(C), -np.inf))
    reason = ""
    while cex is None and heap:
        if nodes >= max_nodes:
            reason = f"node budget {max_nodes} exhausted"
            break
        if time.monotonic() > deadline:
            reason = "timeout"
            break
        m, _, a, b, splits, r = heap[0]
        choice = _branch(net, a, b, r, input_only)
        if choice is None:
            reason = "no node left to split at working precision"
            break
        heapq.heappop(heap)
        i, p, t = choice
        for side in (0, 1):
            a2, b2, s2 = a, b, dict(splits)
            if i == 0:
                a2, b2 = a.copy(), b.copy()
                (b2 if side == 0 else a2)[p] = t
            else:
                n = len(r.boxes[i][0])
                l, h = splits.get(i, (np.full(n, -np.inf), np.full(n, np.inf)))
                l, h = l.copy(), h.copy()
                (h if side == 0 else l)[p] = t
                s2[i] = (l, h)
            cex = visit(a2, b2, s2, r.params, child_iters, r.lb)
            if cex is not None:
                break
    if cex is not None:
        return BaBOutcome("FALSIFIED", None, cex, nodes)
    if heap:
        return BaBOutcome("UNKNOWN", float(min(heap[0][0], closed)), None, nodes, reason)
    return BaBOutcome("VERIFIED", float(closed), None, nodes)


def _branch(net, lo, hi, r, input_only=False) -> Optional[Tuple[int, int, float]]:
    """Node whose relaxation costs the open bounds most: ``(layer, p, value)``.

    Layer 0 means splitting the input box itself, which tightens everything
    downstream; deeper splits only cut that layer's range.
    """
    first = net.kan[0]
    open_rows = r.lb <= 0
    best, score = None, 1e-9
    for i, gap in r.gaps.items():
        if input_only and i != first:
            continue
        s = gap[open_rows].sum(axis=0) if open_rows.any() else gap.sum(axis=0)
        a, b = r.boxes[i]
        if i == first:
            if first > 0:
                # Leading linear layers: charge each input for its share of the
                # width of the KAN inputs it feeds.
                W = np.eye(net.n_in)
                for layer in net.layers[:first]:
                    W = layer.W @ W
                share = np.abs(W) * (hi - lo)
                s = s @ (share / np.maximum(share.sum(axis=1, keepdims=True), 1e-300))
            i, a, b = 0, lo, hi
        s = np.where(b - a > 1e-9 * (1.0 + np.abs(a) + np.abs(b)), s, 0.0)
        p = int(np.argmax(s))
        if s[p] > score:
            knots = (net.layers[i].knots[p] if i in net.kan else np.empty(0))
            best, score = (i, p, _split_point(knots, a[p], b[p])), s[p]
    if best is None:
        p = int(np.argmax(hi - lo))
        if hi[p] - lo[p] > 1e-9 * (1.0 + abs(lo[p]) + abs(hi[p])):
            best = 0, p, 0.5 * (lo[p] + hi[p])
    return best
