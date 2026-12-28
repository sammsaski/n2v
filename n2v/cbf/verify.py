"""
Verification of neural control barrier functions.

For ``x' = f(x) + g(x) u`` on a box domain ``X`` and a network ``h``, write
``C = {x in X : h(x) >= 0}`` for the candidate safe set.  :func:`verify_cbf`
checks, by batched branch and bound over ``X``:

===============  ===========================================================
``initial``      ``h >= 0`` on the initial set
``unsafe``       ``h < 0`` on the unsafe set
``derivative``   ``dh/dt + alpha(h) >= 0`` on ``{h >= -band}``, or with
                 ``alpha=None`` ``dh/dt >= 0`` on ``{-band <= h <= 0}``
``containment``  ``h < 0`` on the faces of ``X``, so ``C`` cannot be left
                 through the edge of the region that was checked
``input``        the controller respects the input limits on ``{h >= -band}``
===============  ===========================================================

Together they imply that trajectories from the initial set never reach the
unsafe set.  Checking the derivative on an open neighbourhood of ``C`` rather
than on ``{h = 0}`` alone is deliberate: the argument then needs no regularity
of the gradient of ``h`` on the boundary.
"""

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch.nn as nn

from n2v.cbf.crown import Dual, NoDerivativeRule, minimum_on_box, _parts
from n2v.cbf.enclosure import NetworkEnclosure
from n2v.cbf.interval import Interval, _iv
from n2v.cbf.state_tracer import MixedStates, check_states_stay_apart
from n2v.sets import Box, HalfSpace

__all__ = ["ControlAffineSystem", "verify_cbf", "CBFResult", "ConditionResult"]

CONDITIONS = ("initial", "unsafe", "derivative", "containment", "input")
Region = Union[Box, HalfSpace, Callable, Sequence]

_BATCH = 2048
#: A concrete violation has to exceed this to count as a counterexample.
_VIOLATION = 1e-10
#: Boxes are not split below this fraction of the domain width.
_MIN_WIDTH = 1e-10


@dataclass
class ControlAffineSystem:
    """
    Plant ``x' = f(x) + g(x) u`` on the box ``lb <= x <= ub``.

    ``f`` and ``g`` are ordinary NumPy functions of a state array whose *first*
    axis is the state, so ``x[0]`` is the first coordinate of every point in a
    batch; reduce over coordinates with ``np.sum(..., axis=0)``, since a plain
    ``np.sum`` would add up different states. They are evaluated on numbers and on :class:`~n2v.cbf.Interval`
    boxes; return a list or ``np.stack([...])`` rather than ``np.array([...])``.

    Args:
        f: Drift, returning ``n`` components.
        g: Input matrix ``n x m``, or ``None`` for an autonomous system.
        lb, ub: Domain of the analysis.
        u_lb, u_ub: Input limits.

    Example:
        >>> pendulum = ControlAffineSystem(
        ...     f=lambda x: [x[1], 9.8 * np.sin(x[0])],
        ...     g=lambda x: [[0.0], [1.0]],
        ...     lb=[-0.8, -0.8], ub=[0.8, 0.8], u_lb=[-14.0], u_ub=[14.0])
    """

    f: Callable
    g: Optional[Callable] = None
    lb: np.ndarray = None
    ub: np.ndarray = None
    u_lb: Optional[np.ndarray] = None
    u_ub: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.lb is None or self.ub is None:
            raise ValueError("ControlAffineSystem needs the domain lb, ub")
        for name in ("lb", "ub", "u_lb", "u_ub"):
            v = getattr(self, name)
            if v is not None:
                v = np.asarray(v, dtype=np.float64).ravel()
                if not np.all(np.isfinite(v)):
                    raise ValueError(f"{name} must be finite")
                setattr(self, name, v)
        if self.lb.shape != self.ub.shape or not np.all(self.lb < self.ub):
            raise ValueError("the domain needs lb < ub in every dimension")
        if (self.u_lb is None) != (self.u_ub is None):
            raise ValueError("give both u_lb and u_ub, or neither")
        if self.u_lb is not None and (self.u_lb.shape != self.u_ub.shape
                                      or np.any(self.u_lb > self.u_ub)):
            raise ValueError("need u_lb <= u_ub of equal length")

    @property
    def dim(self) -> int:
        return len(self.lb)

    def drift(self, x):
        """``f`` as a list of ``n`` components."""
        out = self.f(x)
        if len(out) != self.dim:
            raise ValueError(f"f returned {len(out)} components for {self.dim} states")
        return [out[i] for i in range(self.dim)]

    def input_matrix(self, x):
        """``g`` as ``n`` rows of ``m`` entries."""
        if self.g is None:
            return [[] for _ in range(self.dim)]
        out = self.g(x)
        if len(out) != self.dim:
            raise ValueError(f"g returned {len(out)} rows for {self.dim} states")
        rows = [[row[j] for j in range(len(row))] for row in out]
        if len({len(r) for r in rows}) != 1:
            raise ValueError("g must return a rectangular n x m matrix")
        return rows


@dataclass
class ConditionResult:
    """Outcome for one condition.

    Attributes:
        verdict: ``'VERIFIED'``, ``'FALSIFIED'`` or ``'UNKNOWN'``.
        counterexample: State violating the condition, re-evaluated in plain
            floating point.
        margin: Certified lower bound of the condition's slack when verified.
        boxes: Boxes examined.
        time_s: Wall time.
        reason: Why the verdict is ``'UNKNOWN'``.
    """

    verdict: str
    counterexample: Optional[np.ndarray] = None
    margin: Optional[float] = None
    boxes: int = 0
    time_s: float = 0.0
    reason: str = ""


@dataclass
class CBFResult:
    """Outcome of :func:`verify_cbf`: an overall verdict and one per condition."""

    verdict: str
    conditions: Dict[str, ConditionResult] = field(default_factory=dict)

    def summary(self) -> str:
        """Readable table of all conditions."""
        lines = [f"CBF verification: {self.verdict}"]
        for name, c in self.conditions.items():
            note = c.reason
            if c.counterexample is not None:
                note = "at x = " + np.array2string(c.counterexample, precision=5)
            lines.append(f"  {name:<12} {c.verdict:<10} {c.boxes:>8} boxes "
                         f"{c.time_s:7.2f} s  {note}".rstrip())
        return "\n".join(lines)

    __str__ = summary


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------

class _Region:
    """A region as a list of start boxes, each with an optional constraint."""

    def __init__(self, spec: Region, system: ControlAffineSystem, name: str,
                 must_fit: bool) -> None:
        parts = list(spec) if isinstance(spec, (list, tuple)) else [spec]
        if not parts:
            raise ValueError(f"the {name} region is empty")
        self.parts = [self._part(p, system, name, must_fit) for p in parts]

    @staticmethod
    def _part(p, system, name, must_fit):
        """The part as ``(lo, hi, rows)``.

        ``lo`` and ``hi`` bound its box within the domain. ``rows`` gives functions that are
        ``<= 0`` inside the part, or is ``None`` if the box is the part.
        """
        if isinstance(p, Box):
            lo, hi = p.lb.ravel().astype(float), p.ub.ravel().astype(float)
            if len(lo) != system.dim:
                raise ValueError(f"the {name} region has {len(lo)} dimensions, "
                                 f"the system {system.dim}")
            a, b = np.maximum(lo, system.lb), np.minimum(hi, system.ub)
            if np.any(a > b):
                raise ValueError(f"the {name} region {lo}..{hi} lies outside the "
                                 f"system's domain, so checking it would prove nothing")
            if must_fit and (np.any(lo < system.lb) or np.any(hi > system.ub)):
                raise ValueError(f"the {name} region {lo}..{hi} is not contained in "
                                 f"the system's domain; enlarge the domain")
            return a, b, None
        if isinstance(p, HalfSpace):
            if p.dim != system.dim:
                raise ValueError(f"the {name} region has {p.dim} dimensions, "
                                 f"the system {system.dim}")
            G, g = np.asarray(p.G, float), np.asarray(p.g, float).reshape(-1, 1)

            def rows(x):                         # <= 0 inside, one row at a time
                return [G[i] @ x - g[i, 0] for i in range(len(g))]
            # The corner where each row is smallest. If a row is positive there, no state
            # fits.
            corner = np.where(G > 0, system.lb, system.ub)
            if np.any((G * corner).sum(1) > g[:, 0]):
                raise ValueError(f"the {name} region lies outside the system's domain")
            return system.lb, system.ub, rows
        if callable(p):
            return system.lb, system.ub, lambda x: [p(x)]
        raise TypeError(f"the {name} region must be a Box, a HalfSpace, a function "
                        f"r with r(x) <= 0 inside, or a list of these; got "
                        f"{type(p).__name__}")


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

@dataclass
class _Budget:
    max_boxes: int
    deadline: float


def _search(starts, margin, violated, scale, budget, rng) -> ConditionResult:
    """
    Prove ``margin > 0`` on every start box, or find a violation.

    Args:
        starts: List of ``(lo, hi)`` boxes.
        margin: ``(lo, hi) -> (m, weight)``: certified lower bounds of the slack
            (``inf`` where the condition does not apply), and per-dimension
            weights for choosing the split.
        violated: ``(X, lo, hi) -> index or None`` checks concrete points; it may
            move them within their box first, and returns the point itself.
    """
    t0 = time.monotonic()
    queue = [(np.array([lo]), np.array([hi])) for lo, hi in starts]
    boxes, worst = 0, np.inf

    def done(verdict, x=None, reason=""):
        return ConditionResult(verdict, x, float(worst) if verdict == "VERIFIED" else None,
                               boxes, time.monotonic() - t0, reason)

    for lo, hi in queue:                                   # cheap attack first
        X = rng.uniform(lo, hi, size=(4096, lo.shape[1]))
        x = violated(X, np.broadcast_to(lo, X.shape), np.broadcast_to(hi, X.shape))
        if x is not None:
            return done("FALSIFIED", x)

    head = 0                                     # breadth first, merged to batches
    while head < len(queue):
        if time.monotonic() > budget.deadline:
            return done("UNKNOWN", reason="timeout")
        los, his, n = [], [], 0
        while head < len(queue) and n < _BATCH:
            lo, hi = queue[head]
            queue[head] = None
            head += 1
            take = _BATCH - n
            if len(lo) > take:
                queue.append((lo[take:], hi[take:]))
                lo, hi = lo[:take], hi[:take]
            los.append(lo)
            his.append(hi)
            n += len(lo)
        lo, hi = np.concatenate(los), np.concatenate(his)
        if boxes + n > budget.max_boxes:
            return done("UNKNOWN", reason=f"budget of {budget.max_boxes} boxes "
                                          f"exhausted; raise max_boxes")
        boxes += n
        m, weight = margin(lo, hi)
        m = np.where(np.isnan(m), -np.inf, m)
        ok = m > 0
        if ok.any():
            worst = min(worst, float(m[ok].min()))
        if ok.all():
            continue
        # Try the centres of the open boxes, then split each one in half where it is wide
        # and the condition is uncertain.
        lo, hi, weight = lo[~ok], hi[~ok], weight[~ok]
        x = violated(0.5 * (lo + hi), lo, hi)
        if x is not None:
            return done("FALSIFIED", x)
        width = hi - lo
        can = width > _MIN_WIDTH * scale
        if not can.any(axis=1).all():
            return done("UNKNOWN", reason="undecided at working precision: the "
                                          "condition holds with almost no slack")
        score = np.where(can, width / scale * (1e-3 + weight), -1.0)
        k = np.argmax(score, axis=1)
        i = np.arange(len(lo))
        mid = 0.5 * (lo[i, k] + hi[i, k])
        lo2, hi2 = lo.copy(), hi.copy()
        hi2[i, k], lo2[i, k] = mid, mid
        queue.append((np.concatenate([lo, lo2]), np.concatenate([hi2, hi])))
    return done("VERIFIED")


def _refuse_outside(regions, system, budget, rng) -> None:
    """Raise if a region given by functions lies outside the domain.

    Every box would then be dismissed as outside the region, and the condition
    would count as verified although nothing was checked.
    """
    for name, region in regions.items():
        for lo0, hi0, rows in region.parts:
            if rows is None:
                continue                         # a box, compared with the domain already

            def outside(lo, hi):
                m = np.max([_iv(r).lo + np.zeros(len(lo)) for r in rows(Interval(lo.T, hi.T))], axis=0)
                return m, np.ones_like(lo)

            def member(X, lo, hi):
                inside = np.all([np.asarray(r) + np.zeros(len(X)) <= 0 for r in rows(X.T)], axis=0)
                return X[np.argmax(inside)] if inside.any() else None

            # A proof that no state of the domain is in the region. A region that is
            # merely hard to find ends this search without one, and is accepted.
            if _search([(lo0, hi0)], outside, member, system.ub - system.lb, budget, rng).verdict == "VERIFIED":
                raise ValueError(f"the {name} region lies outside the system's domain, so "
                                 f"checking it would prove nothing")


class _Problem:
    """Interval and pointwise evaluation of every quantity in the conditions."""

    def __init__(self, h, system, controller, alpha, sign, band, linear=True,
                 steps=0) -> None:
        self.system, self.sign, self.band, self.alpha = system, sign, band, alpha
        self.linear, self.steps = linear, steps
        # A best input is chosen per box. On a kink at the edge of the box it can
        # lead to the other side, so the gradients there count too. In a closed
        # loop the vector field is continuous, and the box on that side is enough.
        self.h = NetworkEnclosure(h, both_sides=controller is None
                                  and system.u_lb is not None)
        if self.h.n_out != 1:
            raise ValueError(f"the barrier must be a scalar network, it has "
                             f"{self.h.n_out} outputs")
        if self.h.n_in != system.dim:
            raise ValueError(f"the barrier has {self.h.n_in} inputs, the system "
                             f"{system.dim} states")
        # One evaluation of g shows the number of inputs.
        probe = self.system.input_matrix(0.5 * (system.lb + system.ub)[:, None])
        self.n_u = len(probe[0])
        self.controller = controller
        if controller is not None:
            if self.n_u == 0:
                raise ValueError("a controller needs a system with an input matrix g")
            if isinstance(controller, nn.Module):
                self.controller = NetworkEnclosure(controller)
                if (self.controller.n_in, self.controller.n_out) != (system.dim, self.n_u):
                    raise ValueError(f"the controller maps {self.controller.n_in} -> "
                                     f"{self.controller.n_out}, the system needs "
                                     f"{system.dim} -> {self.n_u}")
        elif self.n_u and system.u_lb is None:
            raise ValueError("a system with inputs needs limits u_lb, u_ub or a controller")
        if system.u_lb is not None and len(system.u_lb) != self.n_u:
            raise ValueError(f"g has {self.n_u} inputs, u_lb has {len(system.u_lb)}")

    # ------------------------------------------------------------- intervals

    def barrier(self, lo, hi):
        """``h`` and its gradient in the ``h >= 0 is safe`` convention."""
        e = self.h.bounds(lo, hi)
        return self._oriented(e.value_lo[:, 0], e.value_hi[:, 0],
                              e.jac_lo[:, 0], e.jac_hi[:, 0])

    def value(self, lo, hi, sign, steps=0):
        """Lower bound of ``sign * h``, and the gradient, on boxes."""
        s = self.sign * sign
        if self.linear:
            c = 0.5 * (lo + hi)
            e, p, q = self.h._with_lines(lo, hi, np.zeros(lo.shape + (1,)),
                                         [[s, 0.0]], steps)
            low = minimum_on_box(p[:, 0], q[:, 0], np.maximum(hi - c, c - lo))
        else:
            e, low = self.h.bounds(lo, hi), -np.inf
        plain = e.value_lo[:, 0] if s > 0 else -e.value_hi[:, 0]
        return np.maximum(low, plain), Interval(e.jac_lo[:, 0], e.jac_hi[:, 0])

    def control(self, lo, hi):
        """Interval of the controller output, one entry per input."""
        if isinstance(self.controller, NetworkEnclosure):
            e = self.controller.bounds(lo, hi)
            return [Interval(e.value_lo[:, j], e.value_hi[:, j]) for j in range(self.n_u)]
        return self._user_control(Interval(lo.T, hi.T))

    def _user_control(self, x):
        u = self.controller(x)
        if len(u) != self.n_u:
            raise ValueError(f"the controller returned {len(u)} inputs, g has {self.n_u}")
        return [u[j] for j in range(self.n_u)]

    def slack(self, lo, hi, boundary=False):
        """``h``, a certified lower bound of ``dh/dt + alpha(h)`` on boxes, over the
        states with ``h >= -band`` (and ``h <= 0`` if ``boundary``), and weights for
        the split."""
        h, low, weight = self._slack(lo, hi, boundary, 0)
        # Optimise the slopes only on the boxes that are relevant and still open.
        again = (low < 0) & (h.hi >= -self.band)
        if self.linear and self.steps and again.any():
            low = low.copy()
            low[again] = np.maximum(low[again], self._slack(
                lo[again], hi[again], boundary, self.steps)[1])
        return h, low, weight

    def _field(self, lo, hi, u):
        """The closed-loop vector field as ``F(c) + A (x - c) + e``.

        Returns ``F(c)``, ``A`` and the bound of ``|e|``, or ``None`` if the
        dynamics use a function without a derivative rule.  ``u`` is the input per
        box, or ``None`` with a controller.
        """
        (B, n), c = lo.shape, 0.5 * (lo + hi)

        def closed(x, u):
            f, G = self.system.drift(x), self.system.input_matrix(x)
            return [fi + sum((g * uj for g, uj in zip(row, u)), 0.0)
                    for fi, row in zip(f, G)]
        try:
            # The partial derivatives of the closed loop over the box give A and its error.
            x = Dual.variable(Interval(lo.T, hi.T))
            if u is not None:
                box = u.T
            elif isinstance(self.controller, NetworkEnclosure):
                e = self.controller.bounds(lo, hi)
                box = [Dual(Interval(e.value_lo[:, j], e.value_hi[:, j]),
                            Interval(e.jac_lo[:, j], e.jac_hi[:, j]))
                       for j in range(self.n_u)]
            else:
                box = self._user_control(x)
            slopes = [_parts(v, n)[1] for v in closed(x, box)]
        except NoDerivativeRule:
            return None
        # F(c) is computed in intervals as well, so that its rounding goes into e.
        point = u.T if u is not None else self.control(c, c)
        at_c = [_full(v, B) for v in closed(Interval(c.T, c.T), point)]
        Fc = np.stack([_middle(v) for v in at_c], 1)
        D = [Interval(np.broadcast_to(d.lo, (B, n)), np.broadcast_to(d.hi, (B, n)))
             for d in slopes]
        A = np.stack([_middle(d) for d in D], 1)                       # (B, n, n)
        rad = np.stack([np.maximum(d.hi - m, m - d.lo)
                        for d, m in zip(D, np.moveaxis(A, 1, 0))], 1)
        r = np.maximum(hi - c, c - lo)
        err = np.einsum("bij,bj->bi", rad, r)
        err = err + np.stack([v.hi - v.lo for v in at_c], 1) + 1e-13 * (1.0 + np.abs(Fc))
        return Fc, A, err

    def _linear_slack(self, p, q, J, JA, err, r, h, boundary):
        """Minimum over the box of the linear bound of the whole condition.

        ``J F = J F(c) + (J A) (x - c) + J e``.  The backward pass bounds the first
        term, ``JA`` encloses the products of the gradient with the columns of
        ``A``, and the last two leave errors that are quadratic in the box.
        """
        mid, size = _middle(JA), np.maximum(np.abs(J.lo), np.abs(J.hi))
        rad = np.maximum(JA.hi - mid, mid - JA.lo) + 1e-13 * (1.0 + np.abs(mid))
        slope = p[:, 0] + mid
        offset = q[:, 0] - (rad * r + size * err).sum(1)
        if self.alpha is not None and callable(self.alpha):
            offset = offset + _iv(self._alpha(h)).lo
        low = minimum_on_box(slope, offset, r, p[:, 1], q[:, 1] - self.band)
        if boundary:
            low = np.maximum(low, minimum_on_box(slope, offset, r, p[:, 2], q[:, 2]))
        return np.where(np.isnan(low), -np.inf, low)

    def _slack(self, lo, hi, boundary, steps):
        """
        The vector field is split into a fixed vector per box and a remainder.
        The derivative along the fixed one is propagated as such; the remainder,
        which vanishes with the box, is multiplied by the bounds of the gradient.
        """
        B = len(lo)
        x = Interval(lo.T, hi.T)
        f, G = self.system.drift(x), self.system.input_matrix(x)

        def closed(u):
            return [_full(fi + sum((_iv(gij) * uj for gij, uj in zip(row, u)), _iv(0.0)), B)
                    for fi, row in zip(f, G)]

        # The vector fields whose derivatives are needed: the closed loop, or, if the input is
        # free, the loop under one fixed input, the drift and the columns of g.
        if self.controller is not None or not self.n_u:
            u = None if self.n_u else np.zeros((B, 0))
            fields = [closed(self.control(lo, hi) if self.n_u else [])]
        else:
            # The best input at the centre is a valid choice for the whole box,
            # and combining it with the drift keeps their correlation. The bound
            # below, which optimises the input per gradient, covers the rest.
            c = 0.5 * (lo + hi)
            _, Jc = self.point(c)
            v = np.einsum("bi,bij->bj", Jc, self._matrix(c))
            u = np.where(v >= 0, self.system.u_ub, self.system.u_lb)
            fields = [closed([u[:, j] for j in range(self.n_u)]),
                      [_full(_iv(fi), B) for fi in f]]
            fields += [[_full(_iv(row[j]), B) for row in G] for j in range(self.n_u)]
        mid = np.stack([np.stack([_middle(c) for c in field], 1) for field in fields], 2)
        # mid holds the fixed vector of every field. The linear bound also needs the
        # products of the gradient with the columns of A, and its direction F(c) comes last.
        plant = self._field(lo, hi, u) if self.linear else None
        if plant is None:
            e = self.h.bounds(lo, hi, directions=mid)
        else:
            a = 0.0 if self.alpha is None or callable(self.alpha) else float(self.alpha)
            s = self.sign
            # Rows (value, derivative) to bound from below: the condition, the constraint
            # -h <= band, and for the boundary h <= 0. An alpha given as a function is added
            # later.
            queries = [[s * a, s], [-s, 0.0]] + ([[s, 0.0]] if boundary else [])
            e, p, q = self.h._with_lines(lo, hi, np.concatenate(
                [mid, plant[1], plant[0][..., None]], 2), queries, steps)
        h, J = self._oriented(e.value_lo[:, 0], e.value_hi[:, 0],
                              e.jac_lo[:, 0], e.jac_hi[:, 0])
        along = self._oriented(None, None, e.dir_lo[:, 0], e.dir_hi[:, 0])[1]

        # Per field: the derivative along its fixed vector plus the gradient times the
        # remainder.
        total = []
        for k, field in enumerate(fields):
            t = along[:, k]
            for i, c in enumerate(field):
                t = t + J[:, i] * (c - mid[:, i, k])
            total.append(t)
        low = total[0].lo
        if len(fields) > 1:
            # Second choice of the input: the best one for every gradient, input by input.
            t = total[1]
            for j in range(self.n_u):
                t = t + self._best(total[2 + j], self.system.u_lb[j], self.system.u_ub[j])
            low = np.maximum(low, t.lo)
        if self.alpha is not None:
            low = (Interval(low, low) + self._alpha(h)).lo
        if plant is not None:
            c = 0.5 * (lo + hi)
            low = np.maximum(np.where(np.isnan(low), -np.inf, low), self._linear_slack(
                p, q, J, along[:, mid.shape[2]:-1], plant[2],
                np.maximum(hi - c, c - lo), h, boundary))
            # Split where the products of the gradient are most uncertain.
            JA = along[:, mid.shape[2]:-1]
            weight = self.system.ub - self.system.lb
            weight = weight * (JA.hi - JA.lo + J.hi - J.lo)
            weight = weight / np.maximum(weight.max(1, keepdims=True), 1e-300)
            return h, low, 0.1 + weight
        return h, low, np.ones_like(lo)

    def _oriented(self, vlo, vhi, Jlo, Jhi):
        """The bounds of ``h`` and its gradient, negated if ``{h <= 0}`` is the safe set."""
        if self.sign < 0:
            Jlo, Jhi = -Jhi, -Jlo
            if vlo is not None:
                vlo, vhi = -vhi, -vlo
        return (None if vlo is None else Interval(vlo, vhi)), Interval(Jlo, Jhi)

    @staticmethod
    def _best(v, a, b):
        """Interval of ``max(v a, v b)``, which is convex in ``v`` with its only
        kink at zero."""
        ends = [np.maximum(e * a, e * b) for e in (v.lo, v.hi)]
        low = np.minimum(*ends)
        low = np.where((v.lo < 0) & (v.hi > 0), np.minimum(low, 0.0), low)
        high = np.maximum(*ends)
        # outward by a rounding unit of the products involved
        pad = 1e-15 * np.maximum(np.abs(v.lo), np.abs(v.hi)) * max(abs(a), abs(b))
        return Interval(low - pad, high + pad)

    def _alpha(self, h):
        return self.alpha(h) if callable(self.alpha) else self.alpha * h

    # -------------------------------------------------------------- concrete

    # These evaluate the conditions at single states, to confirm counterexamples.
    def point(self, X):
        y, J = self.h.value_and_jacobian(X)
        return self.sign * y[:, 0], self.sign * J[:, 0]

    def point_control(self, X):
        if isinstance(self.controller, NetworkEnclosure):
            return self.controller.value(X)
        return np.stack([np.broadcast_to(u, len(X)) for u in self._user_control(X.T)], 1)

    def _matrix(self, X):
        """``g`` at points, ``(B, n, m)``."""
        return np.stack([np.stack([np.broadcast_to(v, len(X)) for v in row], 1)
                         for row in self.system.input_matrix(X.T)], 1)

    def point_slack(self, X, h, J):
        """``dh/dt + alpha(h)`` at the rows of ``X``, for the controller or the best input."""
        F = np.stack([np.broadcast_to(v, len(X)) for v in self.system.drift(X.T)], 1)
        total = (J * F).sum(1)
        if self.n_u:
            v = np.einsum("bi,bij->bj", J, self._matrix(X))
            if self.controller is not None:
                total = total + (v * self.point_control(X)).sum(1)
            else:
                # The derivative is linear in every input, so the best input is at a limit.
                total = total + np.maximum(v * self.system.u_lb, v * self.system.u_ub).sum(1)
        return total if self.alpha is None else total + self._alpha(h)

    def to_boundary(self, X, lo, hi, steps=30):
        """Move points onto ``h = -band/2`` along the gradient, inside their box."""
        X, target = X.copy(), -0.5 * self.band
        for _ in range(steps):
            h, J = self.point(X)
            todo = np.abs(h - target) > 0.4 * self.band
            if not todo.any():
                break
            step = (h - target)[:, None] * J / np.maximum((J ** 2).sum(1), 1e-300)[:, None]
            X[todo] = np.clip(X - step, lo, hi)[todo]
        return X


def _full(x, B: int) -> Interval:
    """A component of the vector field as an interval per box."""
    x = _iv(x)
    return Interval(np.broadcast_to(x.lo, B), np.broadcast_to(x.hi, B))


def _middle(x: Interval) -> np.ndarray:
    """The midpoint, or 0 for an unbounded interval, whose remainder is then unbounded."""
    with np.errstate(invalid="ignore"):
        m = 0.5 * (x.lo + x.hi)
    return np.where(np.isfinite(m), m, 0.0)


def _weight(J: Interval) -> np.ndarray:
    """Share of each dimension in the uncertainty of ``h``."""
    w = np.maximum(np.abs(J.lo), np.abs(J.hi))
    return w / np.maximum(w.max(axis=1, keepdims=True), 1e-300)


def _region_search(prob, part, sign, budget, rng, strict):
    """``sign * h > 0`` (or ``>= 0`` unless strict) on one part of a region."""
    lo0, hi0, rows = part

    def margin(lo, hi):
        m, J = prob.value(lo, hi, sign)
        if not strict:                           # equality is allowed: h >= 0
            # The search proves m > 0. The smallest positive number turns h = 0 into a
            # proof.
            m = np.where(m >= 0, np.maximum(m, 5e-324), m)
        if rows is not None:
            for r in rows(Interval(lo.T, hi.T)):
                # The box is outside the region, so the condition does not apply.
                m = np.where(_iv(r).lo > 0, np.inf, m)
        return m, _weight(J)

    def violated(X, lo, hi):
        h, _ = prob.point(X)
        bad = h < -_VIOLATION if sign > 0 else h >= 0
        if rows is not None:
            for r in rows(X.T):
                bad &= np.asarray(r) <= 0
        return X[np.argmax(bad)] if bad.any() else None

    return _search([(lo0, hi0)], margin, violated,
                   prob.system.ub - prob.system.lb, budget, rng)


def _domain_search(prob, budget, rng, slack, violation, boundary=False):
    """``slack >= 0`` on ``{h >= -band}``, or on ``{-band <= h <= 0}``.

    ``slack(lo, hi)`` returns the interval of ``h``, a lower bound, and weights
    for choosing the dimension to split.
    """
    def margin(lo, hi):
        h, s, weight = slack(lo, hi)
        skip = h.hi < -prob.band
        if boundary:
            skip |= h.lo > 0
        s = np.where(s >= 0, np.maximum(s, 5e-324), s)       # equality is allowed
        return np.where(skip, np.inf, s), weight

    def violated(X, lo, hi):
        if prob.h.has_kinks:
            # Autograd's value on a kink need not be a limit of nearby gradients,
            # and box centres and faces often lie on one: stay just inside the box.
            t = 1e-3 * rng.uniform(0.5, 1.0, (2,) + X.shape)
            lo, hi = lo + t[0] * (hi - lo), hi - t[1] * (hi - lo)
            X = np.clip(X + t[0] * (lo - X), lo, hi)
        if boundary:
            X = prob.to_boundary(X, lo, hi)
        h, J = prob.point(X)
        inside = (h >= -prob.band) & (h <= 0) if boundary else h >= 0
        v = np.where(inside, violation(X, h, J), 0.0)
        k = int(np.argmax(v))
        return X[k] if v[k] > _VIOLATION else None

    return _search([(prob.system.lb, prob.system.ub)], margin, violated,
                   prob.system.ub - prob.system.lb, budget, rng)


def _check_pointwise(function, system, name, rng, scalar=False) -> None:
    """Raise if ``function`` computes the value at one state from other states of
    the batch, which would silently invalidate every bound.

    Values at a few random states show wrong shapes and most mistakes. The trace of the
    operations also shows a mistake that is not active at these states.
    """
    size = 3 if scalar else system.dim + 3             # no accidental broadcasting
    X = (rng.uniform(0.0, 1.0, size) if scalar else
         rng.uniform(system.lb, system.ub, (size, system.dim)).T)

    def entries(x, n):                                 # nested lists -> (entries, n)
        """The entries of ``function(x)`` as an array ``(entries, n)``."""
        def flat(v):
            return [e for w in v for e in flat(w)] if isinstance(v, (list, tuple)) else [v]
        rows = [np.asarray(v, dtype=np.float64) for v in flat(function(x))]
        return np.concatenate([np.broadcast_to(r, r.shape[:-1] + (n,) if r.ndim else (n,))
                               .reshape(-1, n) for r in rows])
    try:
        together = entries(X, size)
        alone = np.concatenate([entries(X[..., i:i + 1], 1) for i in range(size)], axis=1)
        same = together.shape == alone.shape and np.allclose(
            together, alone, rtol=1e-6, atol=1e-9, equal_nan=True)
        if same:
            check_states_stay_apart(function, None if scalar else system.dim)
    except MixedStates:
        same = False
    except ValueError as e:
        raise ValueError(f"{name} cannot be evaluated on a batch of states: {e}") from e
    if not same:
        raise ValueError(
            f"{name} gives other values for a batch of states than for each state "
            f"alone. The first axis is the state and the second one the batch: use "
            f"np.sum(..., axis=0) rather than np.sum(...), and return g as n rows "
            f"of m entries, [[g11], [g21]] for a single input")


def _merge(results: List[ConditionResult]) -> ConditionResult:
    """One result for the parts of a union, every one of which must hold."""
    order = {"FALSIFIED": 0, "UNKNOWN": 1, "VERIFIED": 2}
    worst = min(results, key=lambda r: order[r.verdict])
    margin = (min(r.margin for r in results) if worst.verdict == "VERIFIED" else None)
    return ConditionResult(worst.verdict, worst.counterexample, margin,
                           sum(r.boxes for r in results),
                           sum(r.time_s for r in results), worst.reason)


def verify_cbf(
    h: nn.Module,
    system: ControlAffineSystem,
    initial: Optional[Region] = None,
    unsafe: Optional[Region] = None,
    controller: Union[nn.Module, Callable, None] = None,
    alpha: Union[float, Callable, None] = 1.0,
    safe_when: str = "nonnegative",
    conditions: Optional[Sequence[str]] = None,
    band: float = 1e-6,
    bounds: str = "crown",
    slope_steps: int = 0,
    max_boxes: int = 1_000_000,
    timeout_s: float = 300.0,
    seed: int = 0,
) -> CBFResult:
    """
    Verify a neural control barrier function (or barrier certificate).

    Works for any barrier that :class:`~n2v.cbf.NetworkEnclosure` supports: MLPs
    with ReLU, tanh, sigmoid, SiLU or softplus units, KANs, and mixtures.

    Args:
        h: Scalar network. ``{h >= 0}`` is the safe set, see ``safe_when``.
        system: Dynamics, domain and input limits.
        initial: Region where ``h >= 0`` must hold: a ``Box``, a ``HalfSpace``, a
            function ``r`` with ``r(x) <= 0`` inside, or a list of these (union).
        unsafe: Region where ``h < 0`` must hold.
        controller: Closes the loop: a network, or a NumPy function like
            ``system.f``. Without one, the derivative condition asks that *some*
            admissible input works at every state.
        alpha: Class-K function of the derivative condition: a number for
            ``alpha * h``, a Lipschitz function that is 0 at 0 (or negative there,
            which asks for more), or ``None`` to require ``dh/dt >= 0`` near
            the boundary only (barrier certificates).
        safe_when: ``'nonnegative'``, or ``'nonpositive'`` for barriers ``B`` that
            are negative on the safe set.
        conditions: Subset of ``'initial', 'unsafe', 'derivative', 'containment',
            'input'``. Default: every one that applies.
        band: Width of the neighbourhood of the safe set that is also checked.
        bounds: ``'crown'`` bounds each condition as a whole by a linear function
            of the state, propagated backwards through the barrier and its
            derivative. ``'interval'`` bounds its parts separately, which is
            cheaper per box and needs more boxes. Both are sound.
        slope_steps: Gradient steps that optimise the slopes of the linear bounds
            (alpha-CROWN), on the boxes that the default slopes leave open.
        max_boxes: Box budget per condition (per part of a region).
        timeout_s: Time budget for the whole call.
        seed: Seed of the random search for counterexamples.

    Returns:
        :class:`CBFResult`. The overall verdict covers the conditions that were
        checked, no others.

    Note:
        * For a barrier with kinks (ReLU, order-1 KAN) the derivative condition
          is checked for every limit of nearby gradients. Without a controller,
          one input must satisfy it for all of them. If the two sides of a kink
          need different inputs, the result is UNKNOWN.
        * Without a controller, whether the inputs can be chosen as a Lipschitz
          feedback is a separate question.
        * Bounds are padded for floating-point rounding but do not use directed
          rounding.

    Example:
        >>> r = verify_cbf(h, pendulum, initial=Box([-.1, -.1], [.1, .1]),
        ...                unsafe=lambda x: 0.25 - x[0] ** 2, controller=policy)
        >>> print(r.summary())
    """
    if safe_when not in ("nonnegative", "nonpositive"):
        raise ValueError(f"safe_when must be 'nonnegative' or 'nonpositive', got {safe_when!r}")
    if bounds not in ("crown", "interval"):
        raise ValueError(f"bounds must be 'crown' or 'interval', got {bounds!r}")
    if not band > 0:
        raise ValueError("band must be positive")
    if alpha is not None and not callable(alpha) and not alpha >= 0:
        raise ValueError("alpha must be >= 0, a function, or None")
    given = {"initial": initial is not None, "unsafe": unsafe is not None,
             "input": controller is not None and system.u_lb is not None}
    if conditions is not None and not len(conditions):
        raise ValueError("conditions is empty, so nothing would be checked")
    if conditions is None:
        names = [c for c in CONDITIONS if given.get(c, True)]
    else:
        names = list(conditions)
        for c in names:
            if c not in CONDITIONS:
                raise ValueError(f"unknown condition {c!r}; choose from {CONDITIONS}")
            if not given.get(c, True):
                need = ("a controller and u_lb, u_ub" if c == "input"
                        else f"the {c} region")
                raise ValueError(f"condition {c!r} needs {need}")
    rng = np.random.default_rng(seed)
    functions = [("f", system.drift), ("g", system.g and system.input_matrix),
                 ("the controller", controller)]
    for c, spec in (("initial", initial), ("unsafe", unsafe)):
        functions += [(f"the {c} region", r)
                      for r in (spec if isinstance(spec, (list, tuple)) else [spec])]
    for name, function in functions:
        if callable(function) and not isinstance(function, nn.Module):
            _check_pointwise(function, system, name, rng)
    if callable(alpha):
        _check_pointwise(alpha, system, "alpha", rng, scalar=True)
        with np.errstate(all="ignore"):
            at_zero = float(np.asarray(alpha(np.zeros(1)), dtype=np.float64).ravel()[0])
        if not at_zero <= 0:
            raise ValueError(f"alpha must be 0 at 0 (a class-K function), got alpha(0) = "
                             f"{at_zero:g}. With a positive value the barrier may decrease "
                             f"at h = 0, and trajectories may leave the safe set")
    regions = {c: _Region(r, system, c, must_fit=c == "initial")
               for c, r in (("initial", initial), ("unsafe", unsafe)) if r is not None}
    _refuse_outside({c: r for c, r in regions.items() if c in names}, system,
                    _Budget(10_000, time.monotonic() + min(5.0, timeout_s)), rng)
    prob = _Problem(h, system, controller, alpha,
                    1.0 if safe_when == "nonnegative" else -1.0, band,
                    bounds == "crown", slope_steps)
    budget = _Budget(max_boxes, time.monotonic() + timeout_s)

    out: Dict[str, ConditionResult] = {}
    for c in names:
        if c in ("initial", "unsafe"):
            out[c] = _merge([_region_search(prob, part, 1 if c == "initial" else -1,
                                            budget, rng, strict=c == "unsafe")
                             for part in regions[c].parts])
        elif c == "containment":
            faces = []
            # Every face is the domain with one coordinate fixed at its limit.
            for i in range(system.dim):
                for end in (system.lb, system.ub):
                    lo, hi = system.lb.copy(), system.ub.copy()
                    lo[i] = hi[i] = end[i]
                    faces.append(_region_search(prob, (lo, hi, None), -1, budget,
                                                rng, strict=True))
                    if faces[-1].verdict == "FALSIFIED":
                        break
            out[c] = _merge(faces)
        elif c == "derivative":
            out[c] = _domain_search(
                prob, budget, rng,
                slack=lambda lo, hi: prob.slack(lo, hi, alpha is None),
                violation=lambda X, h_, J: -prob.point_slack(X, h_, J),
                boundary=alpha is None)
        else:
            u_lb, u_ub = system.u_lb, system.u_ub

            def slack(lo, hi):
                """``h``, and the distance of the controller output to the nearest input limit."""
                return prob.barrier(lo, hi)[0], np.min(
                    [np.minimum(_iv(u).lo - a, b - _iv(u).hi) + 0.0 * lo[:, 0]
                     for u, a, b in zip(prob.control(lo, hi), u_lb, u_ub)], axis=0), np.ones_like(lo)

            def excess(X, h_, J):
                """How far the controller output is beyond an input limit."""
                u = prob.point_control(X)
                return np.maximum(u_lb - u, u - u_ub).max(1)

            out[c] = _domain_search(prob, budget, rng, slack, excess)
    verdicts = [r.verdict for r in out.values()]
    overall = ("FALSIFIED" if "FALSIFIED" in verdicts else
               "UNKNOWN" if "UNKNOWN" in verdicts else "VERIFIED")
    return CBFResult(overall, out)
