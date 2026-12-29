"""
The rules of ReLU, y = max(x, 0) entry by entry, for every set type.

The star rules take a Star, an ImageStar or a GraphStar; an ImageStar or a
GraphStar goes through the flat star over the same arrays and comes back in
its shape, a GraphStar with its graph data. The exact
rule splits a star at every neuron that crosses 0; the approximate rules keep
one star per input star and bound each crossing neuron by the triangle of
ReLU over its range. The zonotope rule bounds a crossing neuron by a band
along the slope u / (u - l). The Box rule clips the bounds. The rule of the
Hexatope and the Octatope splits each crossing neuron into an active and an
inactive piece.

The rounding radius: ReLU has slope at most 1, so ReLU(x + e) lies within
`|e|` of ReLU(x) in every entry. Every rule decides the phases on the stored
set and returns sets that carry the rounding radius of their input, entry by
entry, a zeroed entry included; the zonotope rule adds the rounding of its
own arithmetic and keeps less in a zeroed entry (see `relu_zono_approx`). A
Box carries no radius.
"""

import logging
import multiprocessing
import warnings

import numpy as np
from typing import List, Optional
from concurrent.futures import ProcessPoolExecutor
from n2v._budget import TimeIsUp, check_time
from n2v.config import get_config, resolve_lp_solver
from n2v.sets import Box, GraphStar, Star, Zono, Hexatope, Octatope
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.reachability.rule import NodeInputs, RuleOptions

# Profiler hooks (no-op when profiling is disabled)
from n2v.profiling import count, is_enabled
from n2v.nn.layer_ops._profiling import (
    record_layer_neurons,
    record_classification,
    record_relax_outcome,
)
from n2v.reachability.layers._phases import (
    get_maxs,
    get_mins,
    intersect_precomputed,
    phase_range,
    phase_sliver_star,
    thin_neuron_side,
)
from n2v.sets._rounding import radius_after_scaling, widened
from n2v.utils.ns_certificate import _add_dir, _mul_dir, outward_interval_slack
from n2v.utils.predicate_cone import append_rows

logger = logging.getLogger(__name__)

# The values of option solver for the rule of a Hexatope or an Octatope.
_PHASE_QUERIES = (None, 'lp')


def _in_shape_of(original, new_star: Star):
    """`new_star`, a flat star, in the shape of `original`: an ImageStar or
    a GraphStar when `original` is one, with the rounding radius of
    `new_star`; otherwise `new_star` itself. A GraphStar keeps the graph
    data of `original`: the rules add predicate variables only at the end."""
    if isinstance(original, ImageStar):
        return ImageStar._from_star(new_star, original.height, original.width, original.num_channels)
    if isinstance(original, GraphStar):
        graph_star = GraphStar._from_star(new_star, original.num_nodes, original.num_features)
        return graph_star._with_graph_of(original)
    return new_star


def _flat(s) -> Star:
    """The flat star over the arrays of a Star, an ImageStar or a
    GraphStar."""
    return s if isinstance(s, Star) else s.to_star()


def relu_star_exact(
    layer,
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Star]:
    """
    The exact rule of ReLU on stars: each star is split at every neuron that
    crosses 0 (`_relu_single_star_exact`).

    The result is exact up to documented slivers: a neuron with one LP bound
    within the LP pad of 0 and the other outside it is kept in one star with
    an extra predicate variable of width at most about `2e-7 * (1 + |bound|)`
    (`_step_relu`). The phases are decided on the stored star, from LP
    ranges moved outward by their pad. Every returned star carries the
    rounding radius of its input star, entry by entry; that holds the exact
    image because ReLU moves no value by more than it moves its argument. A
    piece is dropped only when the LP layer proves it empty, and a star of
    dimension 0 is returned unchanged.

    Args:
        layer: The ReLU module of the node, or None. Not read.
        sets: Stars, ImageStars or GraphStars.
        node: Reads `node.bounds`, an optional (lb, ub) of the
            pre-activations from the bound pre-pass. Each is widened by the
            LP pad before it may decide a phase, so they only save LPs here.
            Reads nothing else of `node`.
        options: Reads `lp_solver` (resolved first; the phase LPs use HiGHS,
            see `_bound_lp_solver`), `verbose` (log each neuron that is
            split, or, when the stars go to worker processes, their number
            and the number of workers), `parallel` (process two or more
            stars in a pool of worker processes; None leaves the choice to
            the setting `parallel_lp`) and `n_workers` (the number of worker
            processes, at most one per star; None for the setting). Ignores
            the other fields.

    Returns:
        The pieces of every input star, in input order; the pieces of an
        ImageStar are ImageStars, those of a GraphStar GraphStars.

    Raises:
        Whatever a worker process raises on its star.
    """
    lp_solver = resolve_lp_solver(options.lp_solver)

    # Profiler: static neuron count, once per layer (no-op when disabled)
    record_layer_neurons(sets)

    flat = [_flat(s) for s in sets]
    workers = _get_star_workers(len(sets), options.n_workers)
    if _should_use_star_parallel(len(sets), options.parallel) and workers > 1:
        pieces = _relu_star_exact_parallel(flat, lp_solver, workers, node.bounds, options.verbose)
    else:
        pieces = [_relu_single_star_exact(s, lp_solver, options.verbose, node.bounds) for s in flat]

    output_stars = []
    for star, star_pieces in zip(sets, pieces):
        output_stars.extend(_in_shape_of(star, p) for p in star_pieces)
    return output_stars


def _relu_single_star_exact(
    I: Star,
    lp_solver: Optional[str] = None,
    verbose: bool = False,
    precomputed_bounds: tuple = None,
) -> List[Star]:
    """
    The exact rule of ReLU on one star.

    Zeroes the neurons whose interval estimate is at most 0, then splits
    each neuron whose estimate crosses 0, one after the other
    (`_step_relu`). A star of dimension 0 is returned unchanged.

    Args:
        I: The star.
        lp_solver: The LP solver, resolved.
        verbose: Log each neuron that is split.
        precomputed_bounds: Optional (lb, ub) from the bound pre-pass. They
            only save LPs here: each is widened by the LP pad first (see
            below), so a neuron they leave near 0 goes to `_step_relu`.

    Returns:
        The pieces of the star.
    """
    if I.dim == 0:
        return [I]

    lb, ub = I._stored_estimate()
    stored_ub = ub

    if precomputed_bounds is not None:
        # SOUNDNESS: bounds of a pre-pass rounded to nearest can lie a few
        # ulps inside the true range; they are widened by the LP pad before
        # they may decide a phase.
        lb, ub = intersect_precomputed(lb, ub, precomputed_bounds, pad=True)

    # Neurons whose estimate is at most 0 are zeroed; those that cross 0 are split.
    reset_map = np.where(ub <= 0)[0]
    current_stars = [_reset_star_rows(I, reset_map, stored_ub[reset_map])]
    split_map = np.where((lb < 0) & (ub > 0))[0]

    # Profiler: neuron stability classification, summed across the per-star
    # population. reset_map = always inactive (ub<=0); split_map = unstable
    # (lb<0<ub); the remainder active. n_neurons (static) is at the layer level.
    record_classification(I.dim, len(reset_map), len(split_map))

    for i, neuron_idx in enumerate(split_map):
        if verbose:
            logger.debug(f'Exact ReLU_{neuron_idx} ({i+1}/{len(split_map)})')

        new_stars = []
        for star in current_stars:
            split_result = _step_relu(star, neuron_idx, lp_solver)
            new_stars.extend(split_result)

        current_stars = new_stars

    return current_stars


def _step_relu(I: Star, index: int, lp_solver: Optional[str] = None) -> List[Star]:
    """
    The exact rule of ReLU for the neuron `index` of the star `I`.

    The phase comes from the padded LP range of the stored star
    (`phase_range`):

    - padded min >= 0 / padded max <= 0: stable, one exact star;
    - one raw bound within its pad of 0 (the LP cannot tell the sign of a
      band that thin) and the other outside its pad: one star with a sliver
      variable covering the band (`phase_sliver_star`), not a split -- a
      bound of exactly 0 is common (stacked ReLUs, identity layers, zero
      biases) and splitting on it doubled the star count per such neuron;
    - otherwise two stars, x <= 0 (zeroed) and x >= 0, which cover `I`.
      This includes a neuron whose whole range lies within the pads: the
      sliver there would be decoupled from x and many times wider than the
      range (a loss of exactness that shows on small-scale layers), while
      the split is exact. If the raw range is on one side of 0, the side is
      kept without a split when the other child is certified empty
      (`thin_neuron_side`).

    Every returned star carries the rounding radius of `I`.

    Args:
        I: The star.
        index: The neuron.
        lp_solver: The LP solver (the phase LPs use HiGHS, see
            `_bound_lp_solver`).

    Returns:
        0, 1 or 2 stars (0 only when `I` is certified empty).
    """
    rng = phase_range(I, index, lp_solver)
    if rng is None:
        return []
    xmin, xmax, pad_lo, pad_hi = rng
    max_in_band = xmax <= 2.0 * pad_hi
    min_in_band = -xmin <= 2.0 * pad_lo

    if xmin >= 0:
        # Always active (the exact LP resolved an estimated-unstable neuron)
        count("n_resolved", 1)
        return [I]

    elif xmax <= 0:
        # Always inactive - zero out (estimated-unstable resolved by exact LP)
        count("n_resolved", 1)
        return [_reset_star_rows(I, np.array([index]))]

    side = None
    if max_in_band and min_in_band:
        side = thin_neuron_side(I, index, xmin, xmax, pad_lo, pad_hi, lp_solver)

    if side == 1:
        count("n_resolved", 1)
        return [I]

    elif side == -1:
        count("n_resolved", 1)
        return [_reset_star_rows(I, np.array([index]))]

    elif max_in_band and not min_in_band:
        # Raw max within its pad of 0: zero the row and add y in [0, xmax],
        # which covers relu(x) whatever the sign of the true max.
        count("n_resolved", 1)
        return [_with_radius(phase_sliver_star(I, index, 0.0, xmax), I.rounding_radius)]

    elif min_in_band and not max_in_band:
        # Raw min within its pad of 0: y = x + t with t in [0, -xmin], which
        # covers relu(x) - x = max(0, -x) whatever the sign of the true min.
        count("n_resolved", 1)
        return [_with_radius(phase_sliver_star(I, index, 1.0, -xmin), I.rounding_radius)]

    else:
        # Split into two pieces by the row of the neuron, x = c + row a.
        count("n_split", 1)
        c = I.V[index, 0]
        row = I.V[index, 1:I.num_generators + 1].reshape(1, -1)

        # The piece x <= 0, where the output entry is 0.
        new_C1 = append_rows(np.vstack([I.C, row]), I)
        new_d1 = np.vstack([I.d, -c * np.ones((1, 1))])
        new_V1 = I.V.copy()
        new_V1[index, :] = 0

        S1 = Star._trusted(new_V1, new_C1, new_d1, I.predicate_lb, I.predicate_ub,
                           rounding_radius=I.rounding_radius)

        # The piece x >= 0, where the output entry is x.
        new_C2 = append_rows(np.vstack([I.C, -row]), I)
        new_d2 = np.vstack([I.d, c * np.ones((1, 1))])
        S2 = Star._trusted(I.V, new_C2, new_d2, I.predicate_lb, I.predicate_ub,
                           rounding_radius=I.rounding_radius)

        return [S1, S2]


def relu_star_approx(
    layer,
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Star]:
    """
    The approximate rule of ReLU on stars: the triangle relaxation of every
    neuron that crosses 0, one star per input star.

    A neuron whose upper bound is at most 0 is zeroed, one whose lower bound
    is at least 0 is kept, and a crossing neuron with ends l < 0 < u gets a
    new predicate variable y with the rows y >= 0, y >= x and
    y <= a (x - l), a = u / (u - l). `relax_method` 'standard' takes the
    ends from the interval estimate and solves no LP
    (`_relu_single_star_approx`); 'range', 'area' and 'bound' solve LPs for
    a share of the crossing neurons (`_relu_single_star_relaxed`).

    Sound in floating point: the ends hold the stored star (the interval
    estimate is rounded outward, an LP bound is moved outward by its pad);
    the slope a is raised by 2^-50 relative, which keeps the face on or
    above the vertex (u, u); and the right-hand side of the face is moved
    out by a bound on the rounding of its stored row over the predicate box
    (`_apply_triangle_approx_multi`). Every star carries the rounding radius
    of its input star, entry by entry.

    Args:
        layer: The ReLU module of the node, or None. Not read.
        sets: Stars, ImageStars or GraphStars.
        node: Reads `node.bounds`, an optional (lb, ub) of the
            pre-activations, which must hold the exact set. Unlike the exact
            path, the approximate paths use them as given to decide a
            phase; nn/bab.py relies on this to pin a forced neuron's bound
            to exactly 0. The ends of a triangle take them moved outward by
            the rounding radius of the star. See `intersect_precomputed` for
            bounds that cannot belong to the layer (another size raises;
            missing the star's enclosure drops them). Reads nothing else of
            `node`.
        options: Reads `lp_solver` (resolved first; LPs that decide a phase
            use HiGHS, see `_bound_lp_solver`), `relax_method` ('standard',
            'range', 'area' or 'bound') and, with the last three,
            `relax_factor` (in (0, 1]; 1 solves no LP). Ignores the other
            fields.

    Returns:
        One star per input star (an ImageStar for an ImageStar, a GraphStar
        for a GraphStar); a star of dimension 0 unchanged.

    Raises:
        ValueError: a crossing neuron has no finite end (a star whose
            predicate box is not finite; `with_finite_predicate_box` gives
            it one).
    """
    lp_solver = resolve_lp_solver(options.lp_solver)

    # Profiler: static neuron count, once per layer (no-op when disabled).
    record_layer_neurons(sets)

    output_stars = []

    for star in sets:
        star_2d = _flat(star)

        if options.relax_method != 'standard':
            result = _relu_single_star_relaxed(star_2d, options.relax_factor, options.relax_method,
                                               lp_solver, node.bounds)
        else:
            result = _relu_single_star_approx(star_2d, node.bounds)

        output_stars.append(_in_shape_of(star, result))

    return output_stars


def _approx_prologue(I: Star, precomputed_bounds):
    """What every approximate star rule starts with.

    The phases are decided on the interval estimate of each neuron over the
    stored star, intersected with the given bounds of the layer when there
    are some. The given bounds hold the exact set, whose every point lies
    within the rounding radius of a point of the stored star; the rows of a
    triangle are written over the stored star, so the ends of a triangle
    are the estimate intersected with the given bounds moved outward by the
    radius. A stored point beyond those ends stands for no exact point.

    Returns:
        (star, lb, ub, ends, crossing): the star with the neurons whose
        upper bound is at most 0 zeroed; the bounds that decide the phases,
        as flat arrays; the bounds for the ends of a triangle, (lb, ub) as
        flat arrays, the same as the first where the radius is 0; and the
        indices of the crossing neurons in increasing order.
    """
    est_lb, est_ub = I._stored_estimate()
    lb, ub = est_lb, est_ub
    ends = (lb, ub)
    if precomputed_bounds is not None:
        lb, ub = intersect_precomputed(lb, ub, precomputed_bounds)
        wide_lb, wide_ub = widened(lb, ub, I.rounding_radius)
        ends = (np.fmax(est_lb, wide_lb), np.fmin(est_ub, wide_ub))
    inactive = np.where(ub <= 0)[0]
    crossing = np.where((lb < 0) & (ub > 0))[0]
    # Profiler: per-star classification (no-op when disabled)
    record_classification(I.dim, len(inactive), len(crossing))
    return _reset_star_rows(I, inactive, est_ub[inactive]), lb, ub, ends, crossing


def _relu_single_star_approx(I: Star, precomputed_bounds: tuple = None) -> Star:
    """
    The triangle relaxation of every crossing neuron of one star, on the
    ranges of the interval estimate (relax_method 'standard').

    A neuron whose upper end is at most 0 is zeroed, one whose lower end is
    at least 0 is kept, and a crossing neuron with ends l < 0 < u gets a new
    predicate variable y with the rows y >= 0, y >= x and
    y <= u (x - l) / (u - l). The ends come from the interval estimate over
    the predicate box, intersected with the given bounds (`_approx_prologue`);
    this rule solves no LP.

    Args:
        I: Input Star.
        precomputed_bounds: Optional (lb, ub) of the layer.

    Returns:
        One star; a star of dimension 0 unchanged.
    """
    if I.dim == 0:
        return I
    In, _, _, (end_lb, end_ub), crossing = _approx_prologue(I, precomputed_bounds)
    count("n_relaxed", len(crossing))
    if len(crossing) == 0:
        return In
    return _apply_triangle_approx_multi(In, crossing, end_lb[crossing], end_ub[crossing],
                                        own_bounds=precomputed_bounds is None)


def _relu_single_star_relaxed(
    I: Star,
    relax_factor: float,
    relax_method: str,
    lp_solver: Optional[str] = None,
    precomputed_bounds: tuple = None,
) -> Star:
    """
    The triangle relaxation of one star, with LP bounds for a share of the
    crossing neurons (relax_method 'range', 'area' or 'bound').

    Of the k neurons that the interval estimate finds crossing,
    n = round((1 - relax_factor) k) are chosen for LPs (Python's round, half
    to even):

    - 'range': the n with the widest estimate u - l get an LP maximum, and
      those of them still crossing an LP minimum;
    - 'area': the same, ranked by the area |u| |l| / 2 of their triangle;
    - 'bound': the 2n largest of the 2k ends u and |l| get an LP each, the
      maximum for an upper end, the minimum for a lower end (the minimum
      only of a neuron that the maxima did not show inactive).

    A neuron with an LP maximum at most 0 is zeroed, one with an LP minimum
    at least 0 is kept, and every other crossing neuron gets the triangle on
    its best ends (the LP bound where one was solved, the ends of
    `_approx_prologue` otherwise; an LP bound is capped by those ends). For
    'range' and 'area' the triangles come in the order of the ranking, the
    neurons without an LP first; for 'bound' in the order of the neurons.

    Args:
        I: Input Star
        relax_factor: The share of the crossing neurons relaxed on the
            interval estimate alone, in [0, 1]
        relax_method: 'range', 'area' or 'bound'
        lp_solver: LP solver
        precomputed_bounds: Optional (lb, ub) of the layer

    Returns:
        One star; a star of dimension 0 unchanged.

    Raises:
        ValueError: relax_factor is outside [0, 1].
    """
    if I.dim == 0:
        return I

    if relax_factor < 0 or relax_factor > 1:
        raise ValueError(f"Invalid relax_factor: {relax_factor}, must be in [0,1]")

    In, lb, ub, (end_lb, end_ub), crossing = _approx_prologue(I, precomputed_bounds)
    if len(crossing) == 0:
        return In

    n_lp = round((1 - relax_factor) * len(crossing))
    if relax_method == 'bound':
        ends = np.concatenate([ub[crossing], np.abs(lb[crossing])])
        chosen = np.argsort(-ends)[:2 * n_lp]
        max_lp = crossing[chosen[chosen < len(crossing)]]
        min_lp = crossing[chosen[chosen >= len(crossing)] - len(crossing)]
        order = crossing
    else:
        if relax_method == 'range':
            rank = ub[crossing] - lb[crossing]
        else:
            rank = 0.5 * np.abs(ub[crossing]) * np.abs(lb[crossing])
        ranked = np.argsort(-rank)
        max_lp = min_lp = crossing[ranked[:n_lp]]
        order = crossing[np.concatenate([ranked[n_lp:], ranked[:n_lp]])]

    # LP maxima: a neuron whose maximum is at most 0 is zeroed.
    upper = get_maxs(I, max_lp, lp_solver, end_ub[max_lp]) if len(max_lp) > 0 else np.array([])
    inactive = max_lp[upper <= 0]
    if len(inactive) > 0:
        In = _reset_star_rows(In, inactive)

    # LP minima of the neurons not shown inactive: one at least 0 is kept.
    min_lp = min_lp[~np.isin(min_lp, inactive)]
    lower = get_mins(I, min_lp, lp_solver, end_lb[min_lp]) if len(min_lp) > 0 else np.array([])
    active = min_lp[lower >= 0]

    refined_ub = {int(i): float(v) for i, v in zip(max_lp, upper)}
    refined_lb = {int(i): float(v) for i, v in zip(min_lp, lower)}
    relaxed = order[~np.isin(order, np.concatenate([inactive, active]))]

    # Profiler: relaxed vs LP-resolved (no-op when disabled)
    record_relax_outcome(len(crossing), len(relaxed))

    if len(relaxed) == 0:
        return In

    lbs = np.array([refined_lb.get(int(i), end_lb[i]) for i in relaxed])
    ubs = np.array([refined_ub.get(int(i), end_ub[i]) for i in relaxed])
    return _apply_triangle_approx_multi(In, relaxed, lbs, ubs, own_bounds=precomputed_bounds is None)


def relu_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """
    The approximate rule of ReLU on zonotopes: the band relaxation of every
    neuron that crosses 0 (`_relu_single_zono`), one zonotope per input.

    Args:
        layer: The ReLU module of the node, or None. Not read.
        sets: Zonos or ImageZonos.
        node: Not read.
        options: Not read.

    Returns:
        One zonotope per input, an ImageZono for an ImageZono, with the
        rounding radius of its input plus the rounding of the band.

    Raises:
        ValueError: a crossing neuron has an infinite bound, or the result
            is not finite.
    """
    record_layer_neurons(sets)  # static neuron count, once per layer

    output_zonos = []

    for zono in sets:
        result = _relu_single_zono(zono.to_zono() if isinstance(zono, ImageZono) else zono)
        # SOUNDNESS: ReLU is element-wise, so the rows stay in the input's
        # (H, W, C) order, and the result is an ImageZono again so that a
        # following Flatten reorders it as an image.
        if isinstance(zono, ImageZono):
            shape = (zono.height, zono.width, zono.num_channels)
            result = ImageZono._trusted(result.center, result.generators, *shape,
                                        rounding_radius=result.rounding_radius.reshape(shape))
        output_zonos.append(result)

    return output_zonos


def _relu_single_zono(I: Zono) -> Zono:
    """
    The band relaxation of ReLU on one zonotope.

    The phases are decided on the bounds of the stored zonotope, rounded
    outward. A neuron with upper end u <= 0 is zeroed and one with lower end
    l >= 0 is kept. For a crossing neuron, l < 0 < u, the float64 slope
    s = u / (u - l) lies in [0, 1], and for every x in [l, u]
    relu(x) - s x lies in [0, E] with E = max((1 - s) u, s (-l)), computed
    rounded up. The entry becomes s x + h + h e with h = E / 2 and a new
    generator h for it. The rounding of s c + h and of s V is bounded and
    added to the rounding radius of the entry.

    A kept or a crossing entry keeps the rounding radius r of the input:
    ReLU moves no value by more than it moves its argument. A zeroed entry
    keeps max(u + r, 0), rounded up: the exact value is at most u + r, so
    its ReLU lies that close to the stored 0. An entry that is inactive for
    the exact values too thus hands no radius to the next layer, where the
    weights would multiply it.

    Args:
        I: Input Zonotope

    Returns:
        Output Zonotope

    Raises:
        ValueError: a crossing neuron has an infinite bound, or the result
            is not finite.
    """
    lbf, ubf = I._stored_bounds()
    inactive = ubf <= 0
    crossing = (~inactive) & (lbf < 0)

    if is_enabled():
        n_inactive = int(inactive.sum())
        n_unstable = int(crossing.sum())
        record_classification(I.dim, n_inactive, n_unstable)
        count("n_relaxed", n_unstable)

    new_c = I.center.copy()
    new_V = I.generators.copy()
    radius = I.rounding_radius.copy()

    if inactive.any():
        new_c[inactive] = 0.0
        new_V[inactive, :] = 0.0
        radius[inactive] = np.maximum(_add_dir(ubf[inactive], radius[inactive], 1.0), 0.0)

    ci = np.flatnonzero(crossing)
    if ci.size:
        li, ui = lbf[ci], ubf[ci]
        unbounded = ci[~(np.isfinite(li) & np.isfinite(ui))]
        if unbounded.size:
            raise ValueError(
                f"ReLU on a Zono: entry {int(unbounded[0])} crosses 0 with the bounds "
                f"[{float(lbf[unbounded[0]])}, {float(ubf[unbounded[0]])}]; its band needs finite bounds")
        slope = ui / (ui - li)
        E = np.maximum(_mul_dir(_add_dir(1.0, -slope, 1.0), ui, 1.0), _mul_dir(slope, -li, 1.0))
        h = _mul_dir(0.5, E, 1.0)
        new_c[ci] = slope * I.center[ci] + h
        new_V[ci, :] = slope[:, None] * I.generators[ci, :]
        own = radius_after_scaling(slope, h, I._term_magnitude()[ci], 1.0 + I.num_generators,
                                   np.zeros(ci.size))
        radius[ci] = _add_dir(radius[ci], own, 1.0)
        keep = h > 0.0
        if keep.any():
            k = int(keep.sum())
            new_gens = np.zeros((I.dim, k))
            new_gens[ci[keep], np.arange(k)] = h[keep]
            new_V = np.hstack([new_V, new_gens])

    if not (np.all(np.isfinite(new_c)) and np.all(np.isfinite(new_V))
            and np.all(np.isfinite(radius))):
        raise ValueError("ReLU on a Zono: the relaxed zonotope overflows float64")
    return Zono._trusted(new_c, new_V, rounding_radius=radius)


def relu_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """
    The ReLU of boxes: each bound clipped at 0, which is exact.

    Args:
        layer: The ReLU module of the node, or None. Not read.
        sets: Boxes.
        node: Not read.
        options: Not read.

    Returns:
        One Box per input box.
    """
    output_boxes = []

    for box in sets:
        new_lb = np.maximum(box.lb, 0)
        new_ub = np.maximum(box.ub, 0)
        output_boxes.append(Box(new_lb, new_ub))

    return output_boxes


def _reset_star_rows(I: Star, indices: np.ndarray, upper: Optional[np.ndarray] = None) -> Star:
    """The star `I` with the entries `indices` set to 0 (their rows of the
    center and the generators). The predicate system is that of `I`.

    A zeroed entry keeps the rounding radius r of `I`: an entry is zeroed
    where its exact value is at most r, so the ReLU of the exact value lies
    within r of 0. With `upper`, a proven upper end u of the stored value
    of each zeroed entry, the entry keeps max(u + r, 0), rounded up, and at
    most r: the exact value is at most u + r. An entry that is inactive for
    the exact values too thus hands no radius to the next layer, where the
    weights would multiply it."""
    V = I.V.copy()
    V[indices, :] = 0
    radius = I.rounding_radius
    if upper is not None and len(indices) > 0 and np.any(radius[indices]):
        radius = radius.copy()
        radius[indices] = np.minimum(
            radius[indices], np.maximum(_add_dir(upper, radius[indices], 1.0), 0.0))
    return Star._trusted(V, I.C, I.d, I.predicate_lb, I.predicate_ub,
                         rounding_radius=radius)


def _with_radius(star: Star, radius: np.ndarray) -> Star:
    """`star` with the rounding radius `radius`; its arrays are kept."""
    return Star._trusted(star.V, star.C, star.d, star.predicate_lb, star.predicate_ub,
                         rounding_radius=radius)


def _apply_triangle_approx_multi(
    I: Star,
    indices: np.ndarray,
    lbs: np.ndarray,
    ubs: np.ndarray,
    own_bounds: bool = True,
) -> Star:
    """
    The triangle relaxation of the crossing neurons `indices` of `I`.

    Each neuron of `indices` gets a new predicate variable that stands for
    its output, in the order of `indices`, with its three triangle rows.

    Args:
        I: The star.
        indices: The neurons, each with lbs < 0 < ubs.
        lbs: A lower bound of each neuron over the stored star.
        ubs: An upper bound of each neuron over the stored star.
        own_bounds: Whether the bounds were computed on `I`. Bounds from
            elsewhere can cut `I` (see predicate_cone.append_rows).

    Returns:
        The star with the new variables and rows and the rounding radius
        of `I`.

    Raises:
        ValueError: a bound is not finite.
    """
    if len(indices) == 0:
        return I

    lbs = np.asarray(lbs, dtype=np.float64).reshape(-1)
    ubs = np.asarray(ubs, dtype=np.float64).reshape(-1)
    unbounded = np.flatnonzero(~(np.isfinite(lbs) & np.isfinite(ubs)))
    if unbounded.size:
        k = int(unbounded[0])
        raise ValueError(
            f"ReLU: entry {int(indices[k])} crosses 0 with the bounds [{float(lbs[k])}, {float(ubs[k])}]; "
            f"its triangle needs finite bounds. Give the star a finite predicate box first "
            f"(with_finite_predicate_box).")

    N = I.dim
    m = len(indices)  # Number of neurons to approximate
    n = I.num_generators  # Number of existing predicate variables

    # Construct new basis array
    V1 = I.V.copy()
    V1[indices, :] = 0  # Zero out original representations
    check_time()        # on a large layer each of these arrays takes seconds

    # Create basis for new predicates (one per neuron)
    V2 = np.zeros((N, m))
    for i, idx in enumerate(indices):
        V2[idx, i] = 1

    new_V = np.hstack([V1, V2])
    check_time()

    # The rows of I, with no coefficient on the new variables.
    C0 = np.hstack([I.C, np.zeros((I.C.shape[0], m))])
    d0 = I.d

    # Case 1: y[i] >= 0 for all i
    C1 = np.hstack([np.zeros((m, n)), -np.eye(m)])
    d1 = np.zeros((m, 1))

    # Case 2: y[i] >= x[i] for all i
    C2 = np.hstack([I.V[indices, 1:n+1], -np.eye(m)])
    d2 = -I.V[indices, 0:1]
    check_time()

    # Case 3: y[i] <= a[i]*(x[i]-lb[i]), a[i] = ub[i]/(ub[i]-lb[i])
    # SOUNDNESS: the face must pass on or above the vertex (u, u). Any slope
    # a >= u/(u-l) does (a(u-l) >= u at x=u, and a(x-l) >= 0 for x >= l), so
    # the rounded quotient is raised by 8 units of roundoff (2^-50 relative),
    # which covers the rounding of u - l and of the division. Callers pass
    # only crossing neurons (l < 0 < u), so u - l > 0 needs no guard; a
    # denominator moved up by a constant would lower the face below (u, u)
    # and cut true outputs off.
    a = (ubs / (ubs - lbs)) * (1.0 + 2.0 ** -50)
    b = a * lbs
    G3 = a.reshape(-1, 1) * I.V[indices, 1:n+1]
    C3 = np.hstack([-G3, np.eye(m)])
    # The row is stored rounded (a*c - a*l and each a*v_j): move its right-hand
    # side out by a rigorous bound on that rounding over the predicate box.
    d3 = a * I.V[indices, 0] - b
    if I.predicate_lb is not None and I.predicate_ub is not None:
        d3 = d3 + outward_interval_slack(np.abs(a * I.V[indices, 0]) + np.abs(b),
                                         G3, I.predicate_lb, I.predicate_ub)
    d3 = d3.reshape(-1, 1)
    check_time()

    new_C = append_rows(np.vstack([C0, C1, C2, C3]), I, local=own_bounds)
    new_d = np.vstack([d0, d1, d2, d3])

    # Update predicate bounds
    new_pred_lb = np.vstack([I.predicate_lb, np.zeros((m, 1))]) if I.predicate_lb is not None else None
    new_pred_ub = np.vstack([I.predicate_ub, ubs.reshape(-1, 1)]) if I.predicate_ub is not None else None

    return Star._trusted(new_V, new_C, new_d, new_pred_lb, new_pred_ub,
                         rounding_radius=I.rounding_radius)


# ============================================================================
# Star-Level Parallelization Functions
# ============================================================================

def _should_use_star_parallel(n_stars: int, parallel: Optional[bool] = None) -> bool:
    """Whether the exact rule sends its stars to worker processes: never for
    fewer than two stars; otherwise `parallel`, or the setting `parallel_lp`
    when `parallel` is None."""
    if n_stars < 2:
        return False
    if parallel is not None:
        return parallel
    return get_config()['parallel_lp']


def _get_star_workers(n_stars: int, n_workers: Optional[int] = None) -> int:
    """The number of worker processes for `n_stars` stars: `n_workers`, or
    the setting `n_workers` when it is None, at most one per star and at
    least one."""
    if n_workers is None:
        n_workers = get_config()['n_workers']
    return max(1, min(n_workers, n_stars))


def _relu_star_exact_parallel(
    stars: List[Star],
    lp_solver: Optional[str],
    workers: int,
    precomputed_bounds: Optional[tuple],
    verbose: bool = False,
) -> List[List[Star]]:
    """
    The exact rule of each star in a pool of `workers` processes, started by
    fork. Without fork (Windows) the stars are split here, one by one: a
    process started another way would run the user's script a second time.

    Each worker receives its star, the resolved LP solver and the bounds as
    plain values; it reads no setting of n2v. A failure in a worker cancels
    the work not yet started and is raised here.

    Returns:
        The pieces of each star, in the order of `stars`.
    """
    # Profiler caveat: worker PROCESSES can't share the parent's region tree, so
    # their counts (n_split/n_lp_solves/classification) are lost — totals read
    # low here. Warn once so the numbers aren't silently CPU-count-dependent.
    # Run n_workers=1 for accuracy.
    if is_enabled():
        warnings.warn(
            "Profiler: exact-ReLU ProcessPool path active; per-worker counters "
            "are not captured (totals will read low). Use n_workers=1 for "
            "accurate profiling.",
            RuntimeWarning, stacklevel=2,
        )

    if 'fork' not in multiprocessing.get_all_start_methods():
        return [_relu_single_star_exact(star, lp_solver, verbose, precomputed_bounds) for star in stars]

    if verbose:
        logger.info(f'  Processing {len(stars)} Stars in parallel ({workers} workers)')

    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context('fork')) as executor:
        futures = [executor.submit(_relu_single_star_exact, star, lp_solver, False, precomputed_bounds)
                   for star in stars]
        pieces = []
        for future in futures:
            try:
                pieces.append(future.result())
            except (Exception, TimeIsUp) as e:
                # SOUNDNESS: a failed star (an exception in the worker, or a
                # worker process that died: BrokenProcessPool) has no output.
                # Skipping it would drop every state it reaches. Cancel the
                # pending work and re-raise, as the sequential path does.
                if isinstance(e, Exception):
                    logger.error(f'Exact ReLU failed on a star in a worker: {e!r}')
                for pending in futures:
                    pending.cancel()
                raise
    return pieces


def _zero_entries(T, indices):
    """The Hexatope or Octatope `T` with the entries `indices` set to 0 (their
    rows of the center and the generators); the rows of the variables and
    the rounding radius are kept."""
    center = T.center.copy()
    generators = T.generators.copy()
    center[indices] = 0.0
    generators[indices, :] = 0.0
    rows = T.dcs if isinstance(T, Hexatope) else T.utvpi
    return type(T)._trusted(center, generators, rows, rounding_radius=T.rounding_radius,
                            variable_box=T._variable_box)


def _relu_single_hexoct(I, solver: Optional[str]) -> list:
    """The ReLU of one Hexatope or Octatope: the pieces of every sign
    pattern of its crossing neurons.

    A neuron whose upper end is at most 0 is zeroed, one whose lower end is
    at least 0 is kept, and each crossing neuron splits every piece in two:
    the piece cut by x >= 0, and the piece cut by x <= 0 with the entry
    zeroed. The cut is `intersect_half_space` of the set, which keeps every
    point of the exact set on its side; a piece that `is_empty` proves empty
    is dropped. The ends come from the stored set: the interval estimate
    over the bounds that the rows give each variable (`solver` None) or the
    certified LP ranges (`solver` 'lp'). Every piece carries the rounding
    radius of `I`.
    """
    if solver == 'lp':
        lb, ub = I._stored_ranges('lp')
    else:
        lb, ub = I._stored_estimate()
    n = I.dim

    inactive = np.where(ub <= 0)[0]
    if len(inactive) > 0:
        I = _zero_entries(I, inactive)

    crossing = np.where((lb < 0) & (ub > 0))[0]

    # Profiler: per-set neuron classification (no-op when disabled)
    record_classification(n, len(inactive), len(crossing))

    if len(crossing) == 0:
        return [I]

    current_sets = [I]
    for idx in crossing:
        new_sets = []
        for s in current_sets:
            H_active = np.zeros((1, n))
            H_active[0, idx] = -1.0  # -x_i <= 0 means x_i >= 0
            active = s.intersect_half_space(H_active, np.array([[0.0]]))
            if not active.is_empty():
                new_sets.append(active)

            H_inactive = np.zeros((1, n))
            H_inactive[0, idx] = 1.0  # x_i <= 0
            inactive_set = s.intersect_half_space(H_inactive, np.array([[0.0]]))
            if not inactive_set.is_empty():
                new_sets.append(_zero_entries(inactive_set, [idx]))
        # n_split = branches added this neuron: P sets each double (P->2P).
        count("n_split", len(current_sets))
        current_sets = new_sets

    return current_sets


def _relu_hexoct(sets: list, options: RuleOptions) -> list:
    """The rule of the Hexatope and the Octatope, for a list of one of them."""
    if options.solver not in _PHASE_QUERIES:
        raise ValueError(
            f"Unknown solver {options.solver!r} for the phases of ReLU on a Hexatope or an "
            f"Octatope. Valid values: {', '.join(repr(v) for v in _PHASE_QUERIES)}.")
    record_layer_neurons(sets)  # static neuron count, once per layer
    output_sets = []
    for s in sets:
        output_sets.extend(_relu_single_hexoct(s, options.solver))
    return output_sets


def relu_hexatope_approx(
    layer,
    sets: List[Hexatope],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Hexatope]:
    """
    Approximate reachability for ReLU using Hexatope sets.

    Splits every crossing neuron into an active and an inactive piece
    (`_relu_single_hexoct`).

    Args:
        layer: The ReLU module of the node, or None. Not read.
        sets: Hexatopes.
        node: Not read.
        options: Reads `solver`, the range query that decides the side of a
            neuron: None (the default) for the interval estimate over the
            box of each variable that the rows give, 'lp' for the certified
            LP ranges over the rows themselves. 'lp' costs two LPs per entry
            and can show a crossing neuron stable where the rows couple the
            variables; on the inputs measured it changed no phase. Ignores
            the other fields.

    Returns:
        The pieces of every input set, in input order.

    Raises:
        ValueError: `solver` is another value.
    """
    return _relu_hexoct(sets, options)


def relu_octatope_approx(
    layer,
    sets: List[Octatope],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Octatope]:
    """Approximate reachability for ReLU using Octatope sets, as
    `relu_hexatope_approx` for Hexatopes.

    Args:
        layer: The ReLU module of the node, or None. Not read.
        sets: Octatopes.
        node: Not read.
        options: Reads `solver`, as `relu_hexatope_approx` does. Ignores the
            other fields.

    Returns:
        The pieces of every input set, in input order.

    Raises:
        ValueError: `solver` is not None or 'lp'.
    """
    return _relu_hexoct(sets, options)
