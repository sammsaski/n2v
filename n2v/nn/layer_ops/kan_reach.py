"""
KAN layer reachability operations.

A KAN layer ``y_q = sum_p phi_{q,p}(x_p)`` has one nonlinear function per *edge*.
Two observations make star sets work well for it:

* **Shared branching.** All ``n_out`` edges leaving input ``p`` read the same
  scalar ``x_p`` and have their pieces at the same knots.  Splitting ``x_p`` at
  the knots therefore resolves all of them together, and the number of stars
  depends on the layer's input width and grid, never on its output width.
* **The sum is linear**, so aggregation is an exact affine map.

Star modes, selected by ``method`` and the ``kan_*`` options:

===============================  ==============================================
order 1, no base branch, exact   Split at the knots; every edge is affine in its
                                 cell. The union of stars is the exact image.
``kan_split=True``               Split at the knots, then relax each edge inside
                                 its cell (default for smooth KANs under
                                 ``method='exact'``).
``kan_split=False``              One star out: relax each edge over the whole
                                 range of its input (default for
                                 ``method='approx'``).
===============================  ==============================================

Reference: Wooding and Johnson, "Formal Verification of Kolmogorov-Arnold
Networks", ICLR 2027.
"""

import warnings
from typing import List, Optional, Tuple

import numpy as np

from n2v.nn.kan import KANLinear
from n2v.nn.kan_bounds import EdgeFunctions, EdgeRelaxation
from n2v.nn.layer_ops._profiling import record_layer_neurons
from n2v.sets import Box, Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.lp_solver_enum import LPSolver

#: Star budget of the split-and-relax mode when ``kan_max_stars`` is not given.
DEFAULT_MAX_STARS = 4096
#: ``kan_tighten=None`` adds per-edge constraints up to this many relaxed edges.
TIGHTEN_LIMIT = 256
#: LP optima are trusted to this relative accuracy when an edge is relaxed.
_LP_SLACK = 1e-9


def validate_options(kan_split, kan_max_stars, kan_tighten) -> None:
    """Shared by :class:`n2v.nn.ReachConfig` and the bare-keyword path."""
    for name, value in (("kan_split", kan_split), ("kan_tighten", kan_tighten)):
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{name} must be True, False or None, got {value!r}")
    if kan_max_stars is not None and (
            isinstance(kan_max_stars, bool) or int(kan_max_stars) != kan_max_stars
            or kan_max_stars < 1):
        raise ValueError(f"kan_max_stars must be an integer >= 1, got {kan_max_stars!r}")


# ---------------------------------------------------------------------------
# Star
# ---------------------------------------------------------------------------

def kan_star(
    layer: KANLinear,
    input_stars: List[Star],
    method: str = 'exact',
    lp_solver: "LPSolver | str" = LPSolver.DEFAULT,
    kan_split: Optional[bool] = None,
    kan_max_stars: Optional[int] = None,
    kan_tighten: Optional[bool] = None,
    precomputed_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> List[Star]:
    """
    Star reachability through a KAN layer.

    Args:
        layer: The KAN layer.
        input_stars: Input Stars over the layer's inputs.
        method: ``'exact'`` or ``'approx'``. A layer that is not piecewise affine
            has no exact star image; ``'exact'`` then warns and uses knot
            splitting with relaxation, which is sound but not exact.
        lp_solver: LP solver for input ranges.
        kan_split: Force knot splitting on or off (see the module docstring).
        kan_max_stars: Largest number of stars one input star may be split into.
            Exact mode raises when it is not enough. Otherwise the remaining
            inputs are relaxed over their whole range, which stays sound.
        kan_tighten: Also bound every relaxed edge by its certified range, at one
            predicate variable and four constraints per relaxed edge. ``None``
            does so for layers small enough to afford it.
        precomputed_bounds: Sound ``(lb, ub)`` on the layer input, if known.

    Returns:
        List of output Stars whose union contains the layer's image.
    """
    validate_options(kan_split, kan_max_stars, kan_tighten)
    record_layer_neurons(input_stars)
    edges = EdgeFunctions(layer)
    exact = method == 'exact' and edges.is_piecewise_affine
    if exact:
        kan_split = True
    elif method == 'exact':
        warnings.warn(
            "This KAN layer is not piecewise affine (that needs spline_order=1 "
            "and use_base=False), so it has no exact star image; splitting at "
            "the knots and relaxing inside each cell instead.", stacklevel=2)
        kan_split = True if kan_split is None else kan_split

    out = []
    for star in input_stars:
        if isinstance(star, ImageStar):
            raise TypeError("KANLinear expects a flat Star; add nn.Flatten() "
                            "before the first KAN layer")
        lo, hi = _input_ranges(star, edges, lp_solver, precomputed_bounds)
        if kan_split:
            cap = kan_max_stars
            if cap is None and not exact:
                cap = DEFAULT_MAX_STARS
            leaves = _split(star, lo, hi, edges, lp_solver, cap, exact)
        else:
            leaves = [(star, lo, hi)]
        # relax all leaves together: one vectorised call instead of one per star
        L, H = np.array([l for _, l, _ in leaves]), np.array([h for _, _, h in leaves])
        relaxed = edges.relax(L, H)
        if not relaxed.is_exact:
            # An LP optimum can be short of the true one by the solver's
            # tolerance. Edges affine on the cell do not care; relaxed ones do.
            pad = _LP_SLACK * (1.0 + np.maximum(np.abs(L), np.abs(H)))
            wider = edges.relax(L - pad, H + pad)
            keep = relaxed.off_lo == relaxed.off_hi
            relaxed = EdgeRelaxation(*(
                np.where(keep, getattr(relaxed, f), getattr(wider, f))
                for f in ("slope", "off_lo", "off_hi", "lo", "hi")))
        for i, (s, _, _) in enumerate(leaves):
            out.append(_apply(s, EdgeRelaxation(
                relaxed.slope[i], relaxed.off_lo[i], relaxed.off_hi[i],
                relaxed.lo[i], relaxed.hi[i]), kan_tighten))
    return out


def _constraints_are_redundant(star: Star) -> bool:
    """True when the predicate box alone implies ``C a <= d``.

    Interval estimates are then exact, and no LP is needed.
    """
    if star.predicate_lb is None or star.predicate_ub is None:
        return False
    if star.C.size == 0:
        return True
    top = (np.maximum(star.C, 0) @ star.predicate_ub
           + np.minimum(star.C, 0) @ star.predicate_lb)
    return bool(np.all(top <= star.d + 1e-12 * (1.0 + np.abs(star.d))))


def _needs_lp(edges: EdgeFunctions, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Inputs whose exact range could change the result.

    Edges that are affine over a whole estimated range are already exact.
    """
    if not edges.is_piecewise_affine:
        return hi > lo
    pc = edges.pieces(lo[None], hi[None])
    return np.bincount(pc.p, minlength=edges.n_in) > 1


def _input_ranges(star, edges, lp_solver, precomputed=None):
    lo, hi = (v.ravel().copy() for v in star.estimate_ranges())
    if precomputed is not None:
        plo, phi = (np.asarray(v, dtype=np.float64).ravel() for v in precomputed)
        lo, hi = np.maximum(lo, plo), np.minimum(hi, phi)
        hi = np.maximum(lo, hi)
    if not _constraints_are_redundant(star):
        idx = np.nonzero(_needs_lp(edges, lo, hi))[0]
        if len(idx):
            sub = Star(star.V[idx], star.C, star.d, star.predicate_lb, star.predicate_ub)
            # get_ranges falls back to the interval estimate if a solve fails
            slo, shi = (v.ravel() for v in sub.get_ranges(lp_solver=lp_solver))
            lo[idx], hi[idx] = np.maximum(lo[idx], slo), np.minimum(hi[idx], shi)
            hi = np.maximum(lo, hi)
    return lo, hi


def _split(star, lo, hi, edges, lp_solver, cap, exact):
    """Split a star at the knots of one input after another.

    Returns ``(star, lo, hi)`` leaves.  Later ranges are recomputed after a cut,
    since inputs of a deeper layer are correlated.  The range ``[lo, hi]`` of an
    input is attained by the star, so by convexity every piece it overlaps is
    reached and no emptiness check is needed.
    """
    leaves = [(star, lo, hi)]
    for p in range(edges.n_in):
        nxt = []
        for k, (s, l, h) in enumerate(leaves):
            pc = edges.pieces(l[None], h[None])
            mine = np.nonzero(pc.p == p)[0]
            if cap is not None and len(nxt) + len(mine) + len(leaves) - k - 1 > cap:
                if exact:
                    raise RuntimeError(
                        f"exact KAN reachability needs more than "
                        f"kan_max_stars={cap} stars (input {p + 1} of "
                        f"{edges.n_in}). Raise kan_max_stars, or use "
                        f"method='approx' with kan_split=True, which stays "
                        f"sound within the budget.")
                nxt.append((s, l, h))
                continue
            if len(mine) == 1:
                nxt.append((s, l, h))
                continue
            for i in mine:
                a, b = float(pc.a[i]), float(pc.b[i])
                cut = _restrict(s, p, a if a > l[p] else None, b if b < h[p] else None)
                l2, h2 = l.copy(), h.copy()
                l2[p], h2[p] = a, b
                if p + 1 < edges.n_in and not _constraints_are_redundant(cut):
                    l3, h3 = _input_ranges(cut, edges, lp_solver)
                    l2 = np.maximum(l2, l3)
                    h2 = np.maximum(l2, np.minimum(h2, h3))
                nxt.append((cut, l2, h2))
        leaves = nxt
    return leaves


def _restrict(star: Star, p: int, a: Optional[float], b: Optional[float]) -> Star:
    """Intersect with ``a <= x_p <= b``; ``None`` drops that side."""
    unit = np.zeros((1, star.dim))
    unit[0, p] = 1.0
    H, g = [], []
    if b is not None:
        H.append(unit)
        g.append([b])
    if a is not None:
        H.append(-unit)
        g.append([-a])
    out = star.intersect_half_space(np.vstack(H), np.array(g))
    # When x_p is a scaled copy of one predicate variable, as for any input box,
    # move the cut into the predicate bounds too. Interval estimates then stay
    # exact and the first layer needs no LPs at all.
    row = star.V[p, 1:]
    nz = np.nonzero(row)[0]
    if len(nz) == 1 and star.predicate_lb is not None and star.predicate_ub is not None:
        j, c, r = nz[0], star.V[p, 0], row[nz[0]]
        ends = [(-np.inf if a is None else a) - c, (np.inf if b is None else b) - c]
        lo_j, hi_j = sorted(e / r for e in ends)
        plb, pub = star.predicate_lb.copy(), star.predicate_ub.copy()
        plb[j, 0], pub[j, 0] = max(plb[j, 0], lo_j), min(pub[j, 0], hi_j)
        if plb[j, 0] <= pub[j, 0]:
            out = Star(out.V, out.C, out.d, plb, pub)
    return out


def _apply(star: Star, r: EdgeRelaxation, tighten: Optional[bool]) -> Star:
    """Output star of one leaf from the linear bounds of its edges.

    An exact edge joins the affine map.  A relaxed edge contributes a fresh
    predicate variable ``delta = phi(x) - slope*x`` in ``[off_lo, off_hi]``.
    """
    relaxed = r.off_lo != r.off_hi
    n_relaxed = int(relaxed.sum())
    const = np.where(relaxed, 0.0, r.off_lo).sum(axis=1, keepdims=True)
    if n_relaxed == 0:
        return star.affine_map(r.slope, const)

    per_edge = n_relaxed <= TIGHTEN_LIMIT if tighten is None else tighten
    if per_edge:
        q, p = np.nonzero(relaxed)
        lo, hi = r.off_lo[q, p], r.off_hi[q, p]
    else:
        # Without per-edge constraints the variables of one output only ever
        # appear as their sum, so a single variable per output loses nothing.
        q = np.nonzero(relaxed.any(axis=1))[0]
        lo = np.where(relaxed, r.off_lo, 0.0).sum(axis=1)[q]
        hi = np.where(relaxed, r.off_hi, 0.0).sum(axis=1)[q]
    n_new, m = len(q), star.nVar
    pick = np.zeros((r.slope.shape[0], n_new))
    pick[q, np.arange(n_new)] = 1.0

    V = np.hstack([r.slope @ star.V, pick])
    V[:, :1] += const
    eye, zero = np.eye(n_new), np.zeros((n_new, m))
    C = [np.hstack([zero, eye]), np.hstack([zero, -eye])]
    d = [hi, -lo]
    if star.C.size:
        C.insert(0, np.hstack([star.C, np.zeros((star.C.shape[0], n_new))]))
        d.insert(0, star.d.ravel())
    if per_edge:                                  # lo <= slope*x_p + delta <= hi
        rows = np.hstack([r.slope[q, p][:, None] * star.V[p, 1:], eye])
        shift = r.slope[q, p] * star.V[p, 0]
        C += [rows, -rows]
        d += [r.hi[q, p] - shift, shift - r.lo[q, p]]
    elif tighten is None:                         # the same, summed per output
        rows = V[q, 1:]
        C += [rows, -rows]
        d += [r.hi.sum(axis=1)[q] - V[q, 0], V[q, 0] - r.lo.sum(axis=1)[q]]

    plb = pub = None
    if star.predicate_lb is not None and star.predicate_ub is not None:
        plb = np.concatenate([star.predicate_lb.ravel(), lo])
        pub = np.concatenate([star.predicate_ub.ravel(), hi])
    return Star(V, np.vstack(C), np.concatenate(d), plb, pub)


# ---------------------------------------------------------------------------
# Zono and Box
# ---------------------------------------------------------------------------

def kan_zono(layer: KANLinear, input_zonos: List[Zono]) -> List[Zono]:
    """Sound KAN layer transform for Zonotopes: the chord slope of every edge,
    plus one new generator per output for the summed relaxation error."""
    record_layer_neurons(input_zonos)
    edges = EdgeFunctions(layer)
    out = []
    for z in input_zonos:
        if isinstance(z, ImageZono):
            raise TypeError("KANLinear expects a flat Zono; add nn.Flatten() "
                            "before the first KAN layer")
        lo, hi = (v.ravel() for v in z.get_bounds())
        r = edges.relax(lo, hi)
        lo, hi = r.off_lo.sum(axis=1), r.off_hi.sum(axis=1)
        mapped = z.affine_map(r.slope, 0.5 * (lo + hi))
        radius = 0.5 * (hi - lo)
        new = np.diag(radius)[:, radius > 0]
        out.append(Zono(mapped.c, np.hstack([mapped.V, new])))
    return out


def kan_box(layer: KANLinear, input_boxes: List[Box]) -> List[Box]:
    """Interval propagation. Each edge range is certified and the inputs of a
    box are independent, so one layer alone loses nothing."""
    record_layer_neurons(input_boxes)
    edges = EdgeFunctions(layer)
    out = []
    for box in input_boxes:
        lo, hi = edges.range(box.lb.ravel(), box.ub.ravel())
        out.append(Box(lo.sum(axis=1), hi.sum(axis=1)))
    return out
