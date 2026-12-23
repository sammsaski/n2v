"""
The reach rules of LeakyReLU.

LeakyReLU(x) = x for x >= 0 and gamma x for x < 0, entry by entry, where
gamma is the layer's negative_slope, any finite number. For gamma <= 1 the
function is max(x, gamma x), convex; for gamma >= 1 it is min(x, gamma x),
concave. It is `max(1, |gamma|)`-Lipschitz.

- leakyrelu_star_exact: the image of a Star or ImageStar, split at 0 in
  each neuron whose range crosses 0.
- leakyrelu_star_approx: an enclosure of the image of a Star or ImageStar,
  one star per input, with three rows and a new variable per crossing
  neuron.
- leakyrelu_zono_approx: an enclosure of the image of a Zono or ImageZono,
  with a band around the secant and a new generator per crossing entry.
- leakyrelu_box_exact: the image of a Box.

An image set is processed as its flat view and returned as an image set of
the same shape. Every star and zonotope that a rule returns carries a
rounding radius: `max(1, |gamma|)` times the radius of its input, plus the
rounding of the rule's own products (the term of a diagonal affine map,
n2v.sets._rounding). The phase of a neuron is decided on the stored set; the
factor `max(1, |gamma|)` also covers an exact input across 0 from a decided
range.
"""

import logging

import numpy as np
from typing import List, Optional
from n2v.sets import Box, Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.config import resolve_lp_solver
from n2v.errors import ModelError
from n2v.reachability.rule import NodeInputs, RuleOptions

# Profiler hooks (no-op when profiling is disabled)
from n2v.profiling import count
from n2v.nn.layer_ops._profiling import (
    record_layer_neurons,
    record_classification,
)
from n2v.reachability.layers._phases import (
    get_maxs,
    get_mins,
    intersect_precomputed,
    phase_range,
    phase_sliver_star,
    thin_neuron_side,
    within_proof_error,
)
from n2v.sets._rounding import radius_after_scaling
from n2v.utils.ns_certificate import (_add_dir, _div_dir, _mul_dir, outward_center_radius,
                                      stored_row_slack)
from n2v.utils.predicate_cone import append_rows

logger = logging.getLogger(__name__)


def _slope(layer) -> float:
    """The slope of the negative side, layer.negative_slope.

    Raises:
        ModelError: the slope is NaN or infinite.
    """
    gamma = layer.negative_slope
    if not np.isfinite(gamma):
        raise ModelError(f"The LeakyReLU slope {gamma} is not finite; n2v has no rule for it")
    return gamma


def _carried_radius(radius: np.ndarray, gamma: float) -> np.ndarray:
    """max(1, |gamma|) times a rounding radius, rounded up: LeakyReLU is
    max(1, |gamma|)-Lipschitz, so an exact input within r of a stored one
    has its output within that of the stored one's output."""
    return _mul_dir(max(1.0, abs(gamma)), radius, 1.0)


def _preserve_imagestar_type(original: Star, new_star: Star) -> Star:
    """If original was ImageStar, convert new_star back."""
    if isinstance(original, ImageStar):
        return ImageStar._from_star(new_star, original.height, original.width, original.num_channels)
    return new_star


def leakyrelu_star_exact(
    layer,
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Star]:
    """
    The image of each input star under LeakyReLU, as a list of stars.

    A neuron whose range over a star lies at or below 0 is scaled by gamma
    and one at or above 0 is kept; a neuron whose range crosses 0 splits the
    star into the part where it is at most 0, scaled, and the part where it
    is at least 0. In real arithmetic the union of the returned stars is the
    image. In floating point an LP range can end at 0 with a bound just past
    0. An end that is proven within the error of its proof of 0 is taken as
    0, and what that can move an output, `|1 - gamma|` times that end, goes
    into the rounding radius of the entry (`_step_leakyrelu`). Where an end
    within its LP pad of 0 has no proof, the neuron is kept in one star with
    a new variable over a band, and the result can then hold points within
    `|1 - gamma|` times that end of the image. A piece is dropped only where
    it is proven empty.

    Args:
        layer: The LeakyReLU module. Its negative_slope is the slope gamma
            of the negative side.
        sets: List of input Star or ImageStar sets
        node: Reads bounds, an optional (lb, ub) of the layer's input from
            the bounds pass; ignores the other fields.
        options: Reads lp_solver (None for the solver of the settings) and
            verbose (report the progress of the splits); ignores the other
            fields.

    Returns:
        The output stars, each of its input's type, in the order of the
        inputs (may be more than the inputs due to splitting). A star of
        dimension 0 is returned as it is.

    Raises:
        ModelError: the slope is NaN or infinite.
        ValueError: a scaled entry overflows; or, on a direct call, the star
            has neither rows nor a predicate box and a neuron's LP range has
            no optimum (the LP layer refuses the emptiness check).

    Sound in floating point: the rows of a split copy stored numbers, the
    products by gamma are rounded to nearest and their error goes into the
    rounding radius, and the radius of the input is carried times
    `max(1, |gamma|)`. Any other star without a finite predicate box, which
    only a direct call can hand over, is answered the same way; the radius
    is then infinite in a scaled entry that an unbounded variable enters.
    """
    gamma = _slope(layer)
    lp_solver = resolve_lp_solver(options.lp_solver)
    # Profiler: static neuron count, once per layer (no-op when disabled)
    record_layer_neurons(sets)

    output_stars = []
    for star in sets:
        star_2d = star.to_star() if isinstance(star, ImageStar) else star
        result = _leakyrelu_single_star_exact(star_2d, gamma, lp_solver, options.verbose, node.bounds)
        result = [_preserve_imagestar_type(star, s) for s in result]
        output_stars.extend(result)
    return output_stars


def _leakyrelu_single_star_exact(
    I: Star,
    gamma: float,
    lp_solver: Optional[str] = None,
    verbose: bool = False,
    precomputed_bounds: tuple = None,
) -> List[Star]:
    """Exact LeakyReLU for a single Star. Split on crossing neurons."""
    if I.dim == 0:
        return [I]

    lb, ub = I._stored_estimate()
    # Refine bounds with precomputed pre-pass bounds if available. As in
    # relu_reach._relu_single_star_exact, these round-to-nearest bounds only
    # save LPs here: they are widened by the LP pad before they may decide
    # a phase.
    if precomputed_bounds is not None:
        lb, ub = intersect_precomputed(lb, ub, precomputed_bounds, pad=True)

    # Scale neurons that are always inactive (ub <= 0)
    inactive_map = np.where(ub <= 0)[0]
    # Split on neurons crossing zero
    split_map = np.where((lb < 0) & (ub > 0))[0]

    if gamma in (0.0, 1.0, -1.0) or len(inactive_map) + len(split_map) == 0:
        own = np.zeros(I.dim)
    else:
        own = _scaling_rounding(gamma, *I._term_magnitude())
    I = _with_carried_radius(I, gamma)
    current_stars = [_scale_rows(I, inactive_map, gamma, own)]

    # Profiler: classification, summed across the per-star population (inactive =
    # always-negative-slope; unstable = crossing). n_neurons at the layer level.
    record_classification(I.dim, len(inactive_map), len(split_map))

    for i, neuron_idx in enumerate(split_map):
        if verbose:
            logger.debug(f'Exact LeakyReLU_{neuron_idx} ({i+1}/{len(split_map)})')
        new_stars = []
        for star in current_stars:
            split_result = _step_leakyrelu(star, neuron_idx, gamma, own, lp_solver)
            new_stars.extend(split_result)
        current_stars = new_stars

    return current_stars


def _step_leakyrelu(I: Star, index: int, gamma: float, own: np.ndarray,
                    lp_solver: Optional[str] = None) -> List[Star]:
    """The pieces of the star `I` for the neuron `index`: one step of the
    exact rule.

    The phase is decided on the LP range of the stored star, each end moved
    outward by its LP pad (`phase_range`); a star is dropped only when it is
    proven empty. A range at or above 0 keeps `I`, one at or below 0 scales
    the entry by gamma, and one that crosses 0 splits `I` into two stars by
    the rows x <= 0 (scaled) and x >= 0.

    When one end lies within its pad of 0 and the other does not, the padded
    range does not say on which side of 0 that end is, and the proven bound
    of that end is asked for (`Star._stored_proven_bound`):

    - proven on the side of the other end, the neuron has one phase;
    - proven within the error of its proof of 0 (`within_proof_error`), the
      end may be 0 itself, as where a row of the star ends the range at 0.
      The neuron keeps the phase of its other end in one star, and
      |1 - gamma| times the proven end, which bounds what the other phase
      could move an output, is added to the rounding radius of the entry
      (`_with_band_in_radius`);
    - proven further across 0, the star is split;
    - with no proof, the neuron is kept in one star with a new variable t
      (`phase_sliver_star`): f(x) = gamma x + t with t in
      (1 - gamma) [0, xmax] for a maximum within its pad, f(x) = x + t with
      t in (1 - gamma) [0, -xmin] for a minimum within its pad. That star
      can hold points within |1 - gamma| times that end of the image, a
      band sized by the LP pad.

    A range with both ends within their pads is split, unless one side is
    proven empty (`thin_neuron_side`).

    `own` is the rounding of the product by gamma per entry
    (`_scaling_rounding`), added to the radius of an entry the step scales.
    """
    rng = phase_range(I, index, lp_solver)
    if rng is None:
        return []
    xmin, xmax, pad_lo, pad_hi = rng
    max_in_band = xmax <= 2.0 * pad_hi
    min_in_band = -xmin <= 2.0 * pad_lo

    if xmin >= 0:
        count("n_resolved", 1)
        return [I]

    elif xmax <= 0:
        # Always inactive — scale by gamma
        count("n_resolved", 1)
        return [_scale_rows(I, [index], gamma, own)]

    side = None
    if max_in_band and min_in_band:
        side = thin_neuron_side(I, index, xmin, xmax, pad_lo, pad_hi, lp_solver)

    if side == 1:
        count("n_resolved", 1)
        return [I]

    elif side == -1:
        count("n_resolved", 1)
        return [_scale_rows(I, [index], gamma, own)]

    elif max_in_band and not min_in_band:
        # Raw max within its pad of 0
        end = I._stored_proven_bound(index, False, lp_solver)
        if end is None:
            # gamma*x + t, t in (1-gamma)*[0, xmax]
            count("n_resolved", 1)
            sliver = phase_sliver_star(I, index, gamma, (1.0 - gamma) * xmax)
            return [_with_radius_of(sliver, I, [index], own)]
        if end <= 0 or within_proof_error(end, xmin):
            count("n_resolved", 1)
            scaled = _scale_rows(I, [index], gamma, own)
            return [scaled if end <= 0 else _with_band_in_radius(scaled, index, gamma, end)]

    elif min_in_band and not max_in_band:
        # Raw min within its pad of 0
        end = I._stored_proven_bound(index, True, lp_solver)
        if end is None:
            # x + t, t in (1-gamma)*[0, -xmin]
            count("n_resolved", 1)
            sliver = phase_sliver_star(I, index, 1.0, (1.0 - gamma) * (-xmin))
            return [_with_radius_of(sliver, I, [], own)]
        if end >= 0 or within_proof_error(end, xmax):
            count("n_resolved", 1)
            return [I if end >= 0 else _with_band_in_radius(I, index, gamma, -end)]

    # Split into two cases
    count("n_split", 1)
    c = I.V[index, 0]
    V_row = I.V[index, 1:I.num_generators + 1].reshape(1, -1)

    # Case 1: x[index] < 0 (inactive) — add constraint V*alpha <= -c, scale by gamma
    new_C1 = append_rows(np.vstack([I.C, V_row]), I)
    new_d1 = np.vstack([I.d, -c * np.ones((1, 1))])
    scaled = _scale_rows(I, [index], gamma, own)

    S1 = Star._trusted(scaled.V, new_C1, new_d1, I.predicate_lb, I.predicate_ub,
                       rounding_radius=scaled.rounding_radius)

    # Case 2: x[index] >= 0 (active) — add constraint -V*alpha <= c, keep V
    new_C2 = append_rows(np.vstack([I.C, -V_row]), I)
    new_d2 = np.vstack([I.d, c * np.ones((1, 1))])
    S2 = Star._trusted(I.V, new_C2, new_d2, I.predicate_lb, I.predicate_ub,
                       rounding_radius=I.rounding_radius)

    return [S1, S2]


def _with_band_in_radius(star: Star, index: int, gamma: float, width: float) -> Star:
    """`star` with |1 - gamma| * `width` added to the rounding radius of the
    entry `index`, rounded upward.

    The entry was given one phase over its whole range although an end of
    the range may lie `width` on the other side of 0. The two phases differ
    by |1 - gamma| |x| at x, so no output is further from the star than
    that product."""
    band = np.nextafter(abs(1.0 - gamma) * width * (1.0 + 2.0 ** -50), np.inf)
    radius = star.rounding_radius.copy()
    radius[index] = _add_dir(radius[index:index + 1], np.array([band]), 1.0)[0]
    return Star._trusted(star.V, star.C, star.d, star.predicate_lb, star.predicate_ub,
                         rounding_radius=radius)


def _scale_rows(I: Star, rows, gamma: float, own: np.ndarray) -> Star:
    """`I` with the entries `rows` scaled by gamma (center and generators),
    over the same predicate system. The rounding
    of the products, `own` per entry (`_scaling_rounding`), is added to the
    radius of those entries.

    Raises:
        ValueError: a scaled entry overflows.
    """
    new_V = I.V.copy()
    with np.errstate(over='ignore'):
        new_V[rows, :] = gamma * new_V[rows, :]
    if not np.all(np.isfinite(new_V[rows, :])):
        raise ValueError("The LeakyReLU image of the star has an entry that overflows")
    radius = I.rounding_radius.copy()
    radius[rows] = _add_dir(radius[rows], own[rows], 1.0)
    return Star._trusted(new_V, I.C, I.d, I.predicate_lb, I.predicate_ub,
                         rounding_radius=radius)


def _scaling_rounding(gamma: float, magnitude: np.ndarray, weight: float) -> np.ndarray:
    """What multiplying an entry of a star (its center and generators) by
    gamma adds to the rounding radius of that entry, per entry, given the
    star's term magnitude and weight (`Star._term_magnitude`): the term of a
    diagonal affine map (`radius_after_scaling`), 0 for the slopes 0, 1 and
    -1, whose products are exact."""
    dim = magnitude.shape[0]
    return radius_after_scaling(np.full(dim, gamma), None, magnitude, weight, np.zeros(dim))


def _with_carried_radius(I: Star, gamma: float) -> Star:
    """`I` with its radius multiplied by max(1, |gamma|) (`_carried_radius`),
    over the same arrays: the radius every entry of
    the result starts from."""
    return Star._trusted(I.V, I.C, I.d, I.predicate_lb, I.predicate_ub,
                         rounding_radius=_carried_radius(I.rounding_radius, gamma))


def _with_radius_of(sliver: Star, I: Star, rows, own: np.ndarray) -> Star:
    """The star `sliver` that `phase_sliver_star` built from `I` (radius 0),
    with the radius of `I` and the rounding `own` of the entries `rows` it
    scaled by gamma."""
    radius = I.rounding_radius.copy()
    radius[rows] = _add_dir(radius[rows], own[rows], 1.0)
    return Star._trusted(sliver.V, sliver.C, sliver.d, sliver.predicate_lb, sliver.predicate_ub,
                         rounding_radius=radius)


def leakyrelu_star_approx(
    layer,
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Star]:
    """
    An enclosure of the image of each input star under LeakyReLU: one star
    per input.

    A neuron whose range over the star lies at or below 0 is scaled by
    gamma and one at or above 0 is kept. A neuron whose range [l, u] crosses
    0 (the LP range of the stored star moved outward by its LP pad, cut by
    the given bounds) becomes a new predicate variable y, its output, with
    three rows. With s = 1 for gamma <= 1 (convex) and s = -1 for gamma > 1
    (concave)::

      s (gamma x - y) <= 0
      s (x - y) <= 0
      s (y - a (x - l) - gamma l) <= 0

    where a is the slope (u - gamma l) / (u - l) of the secant through
    (l, gamma l) and (u, u), rounded up for s = 1 and down for s = -1. When
    the star has a predicate box, y is also bounded by the range of the
    function on [l, u], [min(gamma l, 0), max(gamma l, u)].

    Args:
        layer: The LeakyReLU module. Its negative_slope is the slope gamma
            of the negative side.
        sets: List of input Star or ImageStar sets
        node: Reads bounds, an optional (lb, ub) of the layer's input from
            the bounds pass, taken as bounds of every point of the star;
            ignores the other fields.
        options: Reads lp_solver (None for the solver of the settings);
            ignores the other fields.

    Returns:
        One star per input, of the input's type, in the order of the
        inputs. A star of dimension 0 is returned as it is.

    Raises:
        ModelError: the slope is NaN or infinite.
        ValueError: a crossing neuron has no finite bounds on the star,
            which only a direct call with a star without a finite predicate
            box can hand over (the message names the entry and the remedy
            Star.with_finite_predicate_box), or a stored number of the
            result overflows.

    Sound in floating point: the first and the third row hold products, and
    their right-hand sides get the slack of `stored_row_slack` over the
    star's predicate box; the bounds of y are rounded outward; the products
    of the scaled entries go into the rounding radius, and the radius of
    the input is carried times `max(1, |gamma|)`.
    """
    gamma = _slope(layer)
    lp_solver = resolve_lp_solver(options.lp_solver)
    # Profiler: static neuron count, once per layer (no-op when disabled)
    record_layer_neurons(sets)

    output_stars = []
    for star in sets:
        star_2d = star.to_star() if isinstance(star, ImageStar) else star
        result = _leakyrelu_single_star_approx(star_2d, gamma, lp_solver, node.bounds)
        output_stars.append(_preserve_imagestar_type(star, result))
    return output_stars


def _leakyrelu_single_star_approx(
    I: Star,
    gamma: float,
    lp_solver: Optional[str] = None,
    precomputed_bounds: tuple = None,
) -> Star:
    """Approximate LeakyReLU for a single Star."""
    if I.dim == 0:
        return I

    lb_est, ub_est = I._stored_estimate()

    # Refine bounds with precomputed Zono pre-pass bounds if available
    if precomputed_bounds is not None:
        lb_est, ub_est = intersect_precomputed(lb_est, ub_est, precomputed_bounds)

    # Scale definitely inactive neurons (ub <= 0)
    inactive_map = np.where(ub_est <= 0)[0]
    crossing_map_est = np.where((lb_est < 0) & (ub_est > 0))[0]

    magnitude = weight = None
    own = np.zeros(I.dim)
    if len(inactive_map) + len(crossing_map_est) > 0:
        magnitude, weight = I._term_magnitude()
        own = _scaling_rounding(gamma, magnitude, weight)
    I = _with_carried_radius(I, gamma)
    current_star = _scale_rows(I, inactive_map, gamma, own)
    if len(crossing_map_est) == 0:
        return current_star

    # Get tight bounds via LP for crossing neurons (padded outward; the
    # estimate where the LP returns no optimum)
    ub_tight = get_maxs(current_star, crossing_map_est, lp_solver,
                         ub_est[crossing_map_est])

    # Neurons LP confirmed inactive
    still_positive = ub_tight > 0
    actually_inactive = ~still_positive

    if np.any(actually_inactive):
        current_star = _scale_rows(current_star, crossing_map_est[actually_inactive], gamma, own)

    crossing_indices = crossing_map_est[still_positive]
    ub_for_crossing = ub_tight[still_positive]

    if len(crossing_indices) == 0:
        return current_star

    lb_for_crossing = get_mins(current_star, crossing_indices, lp_solver,
                                lb_est[crossing_indices])

    actually_crossing = lb_for_crossing < 0
    final_indices = crossing_indices[actually_crossing]
    final_lb = lb_for_crossing[actually_crossing]
    final_ub = ub_for_crossing[actually_crossing]

    if len(final_indices) == 0:
        return current_star

    unbounded = ~(np.isfinite(final_lb) & np.isfinite(final_ub))
    if np.any(unbounded):
        raise ValueError(
            f"LeakyReLU entry {int(final_indices[np.argmax(unbounded)])} has no finite bounds "
            f"on the star, and its relaxation needs them; give the star a finite predicate box "
            f"first (Star.with_finite_predicate_box)")

    return _apply_leakyrelu_approx_multi(current_star, final_indices, final_lb, final_ub, gamma,
                                         magnitude, weight, own_bounds=precomputed_bounds is None)


def _secant_slope(lbs: np.ndarray, ubs: np.ndarray, gamma: float, s: float) -> np.ndarray:
    """The slope of the secant face for entries with lbs < 0 < ubs, rounded
    so that the face holds the graph: at least (u - gamma l) / (u - l) for
    s = 1 (gamma <= 1, where the secant bounds the output from above), at
    most that for s = -1. The numerator and the denominator are taken as
    intervals rounded outward, so a width u - l that overflows still gives a
    finite slope on the right side."""
    gl_lo, gl_hi = _mul_dir(gamma, lbs, -1.0), _mul_dir(gamma, lbs, 1.0)
    d_lo, d_hi = _add_dir(ubs, -lbs, -1.0), _add_dir(ubs, -lbs, 1.0)
    if s > 0:
        n_hi = _add_dir(ubs, -gl_lo, 1.0)
        return _div_dir(n_hi, np.where(n_hi >= 0.0, d_lo, d_hi), 1.0)
    n_lo = _add_dir(ubs, -gl_hi, -1.0)
    return _div_dir(n_lo, np.where(n_lo >= 0.0, d_hi, d_lo), -1.0)


def _apply_leakyrelu_approx_multi(
    I: Star,
    indices: np.ndarray,
    lbs: np.ndarray,
    ubs: np.ndarray,
    gamma: float,
    magnitude: np.ndarray,
    weight: float,
    own_bounds: bool = True,
) -> Star:
    """
    The relaxation of LeakyReLU at the entries `indices` of `I`, whose
    stored values lie in [lbs, ubs] with lbs < 0 < ubs.

    Each entry gets a new predicate variable y, its output, and three rows.
    For gamma <= 1 LeakyReLU is max(x, gamma x), convex:
      y >= gamma x     (the line of the negative side)
      y >= x           (the line of the positive side)
      y <= a (x - l) + gamma l     (the secant, a >= (u - gamma l) / (u - l))
    For gamma > 1 it is min(x, gamma x), concave, and every inequality flips
    (the secant becomes the lower face, with a <= (u - gamma l) / (u - l)).
    y is also boxed to the function's range on [l, u],
    [min(gamma l, 0), max(gamma l, u)], when `I` has a predicate box.

    The rows are computed in float64. The slope a is rounded in the
    direction that keeps the face on the graph; the rows that hold products
    (the line of the negative side and the secant) get the slack of
    `stored_row_slack` on their right-hand side, so that no point of the
    exact rows is lost. `magnitude` and `weight` are the term magnitude of
    `I` and its weight (`Star._term_magnitude`), which size that slack.

    Raises:
        ValueError: a stored number of the rows overflows.
    """
    N = I.dim
    m = len(indices)
    n = I.num_generators

    # New basis matrix: zero out original, add new pred vars
    V1 = I.V.copy()
    V1[indices, :] = 0

    V2 = np.zeros((N, m))
    for i, idx in enumerate(indices):
        V2[idx, i] = 1

    new_V = np.hstack([V1, V2])

    # Old constraints extended with zeros for new vars
    C0 = np.hstack([I.C, np.zeros((I.C.shape[0], m))])
    d0 = I.d

    # +1: the two lines bound y from below and the secant from above
    # (convex, gamma <= 1); -1: the reverse (concave, gamma > 1)
    s = 1.0 if gamma <= 1.0 else -1.0
    lbs = np.asarray(lbs, dtype=np.float64).reshape(-1)
    ubs = np.asarray(ubs, dtype=np.float64).reshape(-1)
    T = magnitude[indices]
    reach = weight - 1.0

    with np.errstate(over='ignore', invalid='ignore'):
        # Row 1, y >= gamma x: s (gamma V alpha - y) <= -s gamma c. Each
        # stored coefficient and the right-hand side is one product, exact
        # for the slopes 0, 1 and -1.
        G1 = gamma * I.V[indices, 1:n+1]
        C1 = s * np.hstack([G1, -np.eye(m)])
        d1 = -s * gamma * I.V[indices, 0]
        products = 0 if gamma in (0.0, 1.0, -1.0) else 1
        d1 = d1 + stored_row_slack(_mul_dir(abs(gamma), T, 1.0), products, 1, reach)
        d1 = d1.reshape(-1, 1)

        # Row 2, y >= x: s (V alpha - y) <= -s c, copied from the star, exact
        C2 = s * np.hstack([I.V[indices, 1:n+1], -np.eye(m)])
        d2 = -s * I.V[indices, 0:1]

        # Row 3, the secant y <= a (x - l) + gamma l:
        # s (y - a V alpha) <= s (a c - b), b = a l - gamma l. The coefficients
        # are one product each; the right-hand side sums three products.
        a = _secant_slope(lbs, ubs, gamma, s)
        b = a * lbs - gamma * lbs
        G3 = a.reshape(-1, 1) * I.V[indices, 1:n+1]
        C3 = s * np.hstack([-G3, np.eye(m)])
        d3 = s * (a * I.V[indices, 0] - b)
        row_size = _add_dir(_add_dir(_mul_dir(np.abs(a), T, 1.0),
                                     _mul_dir(np.abs(a), np.abs(lbs), 1.0), 1.0),
                            _mul_dir(abs(gamma), np.abs(lbs), 1.0), 1.0)
        d3 = d3 + stored_row_slack(row_size, 3, 3, reach)
        d3 = d3.reshape(-1, 1)

        # Predicate bounds: the range of LeakyReLU on [lb, ub], attained at
        # lb, 0 or ub (the product gamma*lb rounded outward)
        g_lo = np.nextafter(gamma * lbs, -np.inf)
        g_hi = np.nextafter(gamma * lbs, np.inf)
    y_lb = np.minimum(g_lo, 0.0)
    y_ub = np.maximum(g_hi, ubs)

    for part in (C1, d1, C3, d3, y_lb, y_ub):
        bad = ~np.all(np.isfinite(part.reshape(m, -1)), axis=1)
        if np.any(bad):
            raise ValueError(
                f"The LeakyReLU relaxation of entry {int(indices[np.argmax(bad)])} overflows "
                f"(its input lies in [{lbs[np.argmax(bad)]}, {ubs[np.argmax(bad)]}])")

    new_C = append_rows(np.vstack([C0, C1, C2, C3]), I, local=own_bounds)
    new_d = np.vstack([d0, d1, d2, d3])

    new_pred_lb = np.vstack([I.predicate_lb, y_lb.reshape(-1, 1)]) if I.predicate_lb is not None else None
    new_pred_ub = np.vstack([I.predicate_ub, y_ub.reshape(-1, 1)]) if I.predicate_ub is not None else None

    return Star._trusted(new_V, new_C, new_d, new_pred_lb, new_pred_ub,
                         rounding_radius=I.rounding_radius)


def leakyrelu_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """An enclosure of the image of each input zonotope under LeakyReLU.

    An entry whose range lies at or below 0 is scaled by gamma and one at
    or above 0 is kept. An entry whose range [l, u] crosses 0 becomes
    A x + m plus a new error generator h, where A is the slope of the secant
    through (l, gamma l) and (u, u) and [m - h, m + h] holds f(x) - A x for
    every x in [l, u] (`_zono_band`).

    Args:
        layer: The LeakyReLU module. Its negative_slope is the slope gamma
            of the negative side.
        sets: List of input Zono or ImageZono sets
        node: Not read.
        options: Not read.

    Returns:
        One zonotope per input, of the input's type, in the order of the
        inputs.

    Raises:
        ModelError: the slope is NaN or infinite.
        ValueError: an entry of the result overflows.

    Sound in floating point: the band is computed for the stored slope A
    with its ends rounded outward; the rounding of the products and of the
    sum A c + m of every crossing entry, also one whose A is 1, goes into
    the rounding radius, and the radius of the input is carried times
    `max(1, |gamma|)`.
    """
    gamma = _slope(layer)

    output = []
    for z in sets:
        if isinstance(z, ImageZono):
            result = _leakyrelu_single_zono(z.to_zono(), gamma)
            result = ImageZono._from_zono(result, z.height, z.width, z.num_channels)
        else:
            result = _leakyrelu_single_zono(z, gamma)
        output.append(result)
    return output


def _zono_band(l: np.ndarray, u: np.ndarray, gamma: float):
    """For entries with l < 0 < u: a slope A and a band [m - h, m + h] that
    holds f(x) - A x for every x in [l, u], in exact arithmetic.

    f(x) - A x is piecewise linear with its kink at 0, so its range on
    [l, u] is spanned by its values (gamma - A) l, 0 and (1 - A) u; these
    are taken with the stored A and rounded outward, so any finite A gives
    a band that holds the graph. A is the secant's slope (u - gamma l) /
    (u - l), from the halves of l and u where u - l overflows, and 1 where
    that is not finite either.
    """
    with np.errstate(over='ignore', invalid='ignore'):
        A = (u - gamma * l) / (u - l)
        wide = ~(np.isfinite(u - l) & np.isfinite(u - gamma * l))
        if np.any(wide):
            A = np.where(wide, (0.5 * u - gamma * (0.5 * l)) / (0.5 * u - 0.5 * l), A)
        A = np.where(np.isfinite(A), A, 1.0)
    slope_lo, slope_hi = _add_dir(gamma, -A, -1.0), _add_dir(gamma, -A, 1.0)
    one_lo, one_hi = _add_dir(1.0, -A, -1.0), _add_dir(1.0, -A, 1.0)
    low = np.minimum(np.minimum(_mul_dir(slope_hi, l, -1.0), _mul_dir(one_lo, u, -1.0)), 0.0)
    high = np.maximum(np.maximum(_mul_dir(slope_lo, l, 1.0), _mul_dir(one_hi, u, 1.0)), 0.0)
    m, h = outward_center_radius(low, high)
    return A, m, h


def _leakyrelu_single_zono(I: Zono, gamma: float) -> Zono:
    """Approximate LeakyReLU for a single Zonotope.

    An entry whose stored range is [l, u] with u <= 0 is scaled by gamma;
    one with l >= 0 is kept. A crossing entry becomes A x + m plus a new
    error generator h (`_zono_band`). The rounding of the products and of
    the sum A c + m goes into the rounding radius (`radius_after_scaling`),
    beside max(1, |gamma|) times the input's radius.
    """
    l, u = I._stored_bounds()
    negative = u <= 0
    crossing = np.flatnonzero((l < 0) & (u > 0))

    factor = np.ones(I.dim)
    offset = None
    new_c = I.center.copy()
    new_V = I.generators.copy()
    with np.errstate(over='ignore', invalid='ignore'):
        # Always inactive: scale by gamma
        factor[negative] = gamma
        new_c[negative] = gamma * I.center[negative]
        new_V[negative, :] = gamma * I.generators[negative, :]

        if crossing.size:
            A, m, h = _zono_band(l[crossing], u[crossing], gamma)
            factor[crossing] = A
            offset = np.zeros(I.dim)
            offset[crossing] = m
            new_c[crossing] = A * I.center[crossing] + m
            new_V[crossing, :] = A.reshape(-1, 1) * I.generators[crossing, :]
            kept = crossing[h != 0.0]
            if kept.size:
                error_gens = np.zeros((I.dim, kept.size))
                error_gens[kept, np.arange(kept.size)] = h[h != 0.0]
                new_V = np.hstack([new_V, error_gens])

    if not (np.all(np.isfinite(new_c)) and np.all(np.isfinite(new_V))):
        raise ValueError("The LeakyReLU image of the zonotope has an entry that overflows")

    radius = _carried_radius(I.rounding_radius, gamma)
    # A crossing entry adds the offset m to its center even where its slope
    # A rounds to exactly 1, so that sum is charged whatever the factors.
    if crossing.size or np.any(factor != 1.0):
        own = radius_after_scaling(factor, offset, I._term_magnitude(), 1.0 + I.num_generators,
                                   np.zeros(I.dim))
        radius = _add_dir(radius, own, 1.0)
    return Zono._trusted(new_c, new_V, rounding_radius=radius)


def leakyrelu_box_exact(layer, sets: List, node: NodeInputs, options: RuleOptions) -> List:
    """The image of each input box under LeakyReLU.

    LeakyReLU is piecewise linear with its kink at 0, so on [lb, ub] its
    range is spanned by f(lb), f(ub) and, when lb < 0 < ub, f(0) = 0, for any
    slope (for gamma < 0, f(lb) = gamma lb can exceed ub). An infinite end is
    mapped by the function's limit there.

    Args:
        layer: The LeakyReLU module. Its negative_slope is the slope gamma
            of the negative side.
        sets: List of input Boxes
        node: Not read.
        options: Not read.

    Returns:
        List of output Boxes, one per input box

    Raises:
        ModelError: the slope is NaN or infinite.

    Sound in floating point: each product gamma x is rounded outward; a Box
    carries no rounding radius.
    """
    gamma = _slope(layer)
    output = []
    for box in sets:
        lb = np.asarray(box.lb, dtype=np.float64)
        ub = np.asarray(box.ub, dtype=np.float64)
        f_lo, f_hi = [], []
        for v in (lb, ub):
            neg = v < 0
            # With the slope 0 every product is 0, also at an infinite end,
            # where 0 * inf would be NaN: 0 is the limit of the function there.
            product = gamma * v if gamma != 0.0 else np.zeros_like(v)
            f_lo.append(np.where(neg, np.nextafter(product, -np.inf), v))
            f_hi.append(np.where(neg, np.nextafter(product, np.inf), v))
        new_lb = np.minimum(f_lo[0], f_lo[1])
        new_ub = np.maximum(f_hi[0], f_hi[1])
        crossing = (lb < 0) & (ub > 0)
        new_lb = np.where(crossing, np.minimum(new_lb, 0.0), new_lb)
        new_ub = np.where(crossing, np.maximum(new_ub, 0.0), new_ub)
        output.append(Box(new_lb, new_ub))
    return output
