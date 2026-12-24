"""
Sign activation reachability.

Sign is piecewise constant: sign(x) = -1 for x < 0, 0 for x = 0 and +1 for
x > 0 (used in binarized networks). It is not continuous, so every sign is
decided on bounds that hold the rounding radius of the input, and every entry
of a result is a constant or a new variable, with radius 0.

Box and Zono: the sign of each entry's interval. Star approx: a new predicate
variable in [-1, 1] (or [0, 1] / [-1, 0] when a bound is 0) for each entry
whose sign is open, tied to the entry by two rows. Star exact: a split at
x = 0 into x <= 0 (-1), x = 0 (0) and x >= 0 (+1).
"""

import numpy as np
from typing import List, Optional

from n2v.sets import Box, ImageStar, ImageZono, Star, Zono
from n2v.sets._rounding import widened
from n2v.reachability.layers._phases import phase_range, proven_on_side, within_pad_of_zero
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.utils.ns_certificate import _add_dir
from n2v.utils.predicate_cone import append_rows


def sign_box_approx(layer, sets: List[Box], node: NodeInputs, options: RuleOptions) -> List[Box]:
    """The sign of each entry's interval, one box per input box.

    An entry gets [1, 1] where lb > 0, [-1, -1] where ub < 0, [0, 0] where
    both bounds are 0, [0, 1] or [-1, 0] where one bound is 0, and [-1, 1]
    otherwise: the smallest box that holds the image. Reads nothing from
    `layer`, `node` or `options` and raises nothing of its own. Sound in
    floating point: the comparisons with 0 are exact and the results are the
    constants -1, 0 and 1.
    """
    output_sets = []
    for s in sets:
        out_lb, out_ub = _sign_interval(s.lb.reshape(-1), s.ub.reshape(-1))
        output_sets.append(Box._trusted(out_lb.reshape(-1, 1), out_ub.reshape(-1, 1)))
    return output_sets


def sign_zono_approx(layer, sets: List[Zono], node: NodeInputs, options: RuleOptions) -> List[Zono]:
    """The sign of each entry's interval, as a zonotope per input zonotope.

    The interval of `sign_box_approx` over the bounds of the input, written
    as a zonotope: the center is the midpoint of each interval, and each entry
    that is not a constant has one generator of its own, its half width. An
    ImageZono gives an ImageZono of its shape. Reads nothing from `layer`,
    `node` or `options` and raises nothing of its own. Sound in floating
    point: `Zono.bounds` holds the input's rounding radius, and the result's
    numbers (0, 1/2 and 1 with their signs) are exact, so its radius is 0.
    """
    output_sets = []
    for s in sets:
        flat = s.to_zono() if isinstance(s, ImageZono) else s
        lb, ub = flat.bounds()
        sign_lb, sign_ub = _sign_interval(lb.reshape(-1), ub.reshape(-1))
        N = len(sign_lb)
        new_c = ((sign_lb + sign_ub) / 2).reshape(-1, 1)
        half_widths = (sign_ub - sign_lb) / 2
        nonzero = np.flatnonzero(half_widths > 0)
        new_V = np.zeros((N, max(len(nonzero), 1)))
        new_V[nonzero, np.arange(len(nonzero))] = half_widths[nonzero]
        result = Zono._trusted(new_c, new_V, rounding_radius=np.zeros(N))
        output_sets.append(_in_shape_of(s, result))
    return output_sets


def _sign_interval(lb: np.ndarray, ub: np.ndarray):
    """The bounds of sign(x) for x in [lb, ub], entry by entry (vectors)."""
    out_lb = np.select([lb > 0, ub < 0, lb == 0], [1.0, -1.0, 0.0], -1.0)
    out_ub = np.select([lb > 0, ub < 0, ub == 0], [1.0, -1.0, 0.0], 1.0)
    return out_lb, out_ub


def sign_star_approx(
    layer,
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Star]:
    """An enclosure of the image of each star.

    An entry whose sign the bounds decide becomes its constant, and every
    other entry a new predicate variable y in [-1, 1] (in [0, 1] or [-1, 0]
    when a bound is 0) with the rows y >= -1 + 2x/u and y <= 1 - 2x/l, which
    hold on the graph of Sign over the entry's bounds [l, u]. An ImageStar is
    reached flat and its result returned in its shape.

    Args:
        layer: Not read.
        sets: The input stars, each a Star or an ImageStar.
        node: Not read.
        options: Only `lp_solver` is read, and passed on as given to the range
            LPs that decide a sign (None for the solver of the settings;
            these LPs run on HiGHS unless a HiGHS variant is named).

    Returns:
        One star per input star; an input certified empty gives none. Raises
        nothing of its own; on a star with neither rows nor predicate bounds
        the emptiness test of the LP layer raises ValueError. Any other star
        without a finite predicate box is answered soundly: its bounds come
        from the LP ranges, and a row whose bound is not finite is left out.

    Sound in floating point: each sign is decided on bounds that hold the
    input's rounding radius (the interval bound of the star, and the padded
    LP range widened by the radius), the rows are written with the radius on
    the safe side and their right-hand sides rounded upward, and the entries
    of the result are constants or new variables, so its radius is 0.
    """
    output_stars = []
    for s in sets:
        flat = s.to_star() if isinstance(s, ImageStar) else s
        result = _sign_single_star_approx(flat, options.lp_solver)
        if result is not None:
            output_stars.append(_in_shape_of(s, result))
    return output_stars


def sign_star_exact(
    layer,
    sets: List[Star],
    node: NodeInputs,
    options: RuleOptions,
) -> List[Star]:
    """The image of each star by splitting at x = 0.

    Every entry whose sign the bounds leave open splits each piece into
    x <= 0 (output -1), x = 0 (output 0) and x >= 0 (output +1), so one input
    star may give several output stars, each with a constant output. The
    outputs hold the image. A piece x <= 0 (or x >= 0) that meets x = 0 only
    on its face would keep a constant -1 (or +1) that no input has, so it is
    left out where exact arithmetic proves that the entry is never below 0
    (or above 0) on the star (`_step_sign`). Where a range ends at 0 and no
    such proof is found, the piece stays. An ImageStar is reached flat and
    every piece returned in its shape.

    Args:
        layer: Not read.
        sets: The input stars, each a Star or an ImageStar.
        node: Not read.
        options: Only `lp_solver` is read, and passed on as given to the range
            LPs that decide a sign (None for the solver of the settings;
            these LPs run on HiGHS unless a HiGHS variant is named).

    Returns:
        The pieces of every input star in order; an input certified empty
        gives none. Raises nothing of its own; on a star with neither rows
        nor predicate bounds the emptiness test of the LP layer raises
        ValueError. Any other star without a finite predicate box is answered
        soundly: the split needs no finite range.

    Sound in floating point: each sign is decided on bounds that hold the
    rounding radius of the piece (the interval bound, and the padded LP range
    widened by the radius), the rows of a split are written with the radius on
    the safe side and rounded upward, the pieces keep the input's radius, and
    each output is a constant, with radius 0.
    """
    output_stars = []
    for s in sets:
        flat = s.to_star() if isinstance(s, ImageStar) else s
        output_stars.extend(_in_shape_of(s, r)
                            for r in _sign_exact_single(flat, options.lp_solver))
    return output_stars


def _in_shape_of(s, result):
    """`result`, reached from the flat form of the input `s`, in the shape of
    `s`: a flat set in an image's (height, width, channel) order would make a
    following Flatten skip its reorder."""
    if isinstance(s, ImageStar):
        return ImageStar._from_star(result, s.height, s.width, s.num_channels)
    if isinstance(s, ImageZono):
        return ImageZono._from_zono(result, s.height, s.width, s.num_channels)
    return result


def _sign_ranges(I: Star, lp_solver: Optional[str] = None):
    """Bounds `(lo, hi)` of every neuron of `I` over the exact set behind `I`,
    for deciding its sign, or None when `I` is certified empty.

    Each is the interval bound of the star (`estimate_bounds`, which holds the
    rounding radius), tightened by the padded LP range widened by the radius
    (`_widened_phase_range`) where the interval bound leaves the sign open.
    Sign is a step, so an LP error of 5e-10 at the boundary flips the output:
    the raw optimum never decides a sign.
    """
    lo, hi = I.estimate_bounds()
    decided = (lo > 0) | (hi < 0) | ((lo == 0) & (hi == 0))
    for i in np.flatnonzero(~decided):
        rng = _widened_phase_range(I, int(i), lp_solver)
        if rng is None:
            return None
        lo[i] = np.fmax(lo[i], rng[0])
        hi[i] = np.fmin(hi[i], rng[1])
    return lo, hi


def _widened_phase_range(I: Star, index: int, lp_solver: Optional[str]):
    """`(lo, hi)` of entry `index` over the exact set behind `I`: the range of
    the stored arrays (`phase_range`) moved outward by the rounding radius of
    the entry, or None when `phase_range` shows `I` empty."""
    rng = phase_range(I, index, lp_solver)
    if rng is None:
        return None
    lo, hi = widened(np.array([rng[0]]), np.array([rng[1]]),
                     I.rounding_radius[index:index + 1])
    return lo[0], hi[0]


def _sign_single_star_approx(I: Star, lp_solver: Optional[str] = None) -> Optional[Star]:
    """The star of `sign_star_approx` for one flat star `I`.

    For each neuron with sound bounds [l, u] (`_sign_ranges`), as in
    `sign_box_approx`:
      - l > 0: output = +1 (constant)
      - u < 0: output = -1 (constant)
      - l = u = 0: output = 0 (constant)
      - otherwise: a new predicate variable y_i in [lo, hi], lo = -1 if
        l < 0 else 0, hi = +1 if u > 0 else 0, so sign(0) = 0 is kept
        whenever 0 is reachable, tied to x_i by the rows of `_tie_rows`
        (y_i >= -1 + 2 x_i / u and y_i <= 1 - 2 x_i / l), which hold on the
        graph of Sign over [l, u].

    Returns None only when `I` is certified empty.
    """
    N = I.dim
    n = I.num_generators

    ranges = _sign_ranges(I, lp_solver)
    if ranges is None:
        return None
    lbs, ubs = ranges

    # Partition neurons (l = u = 0 is the constant 0: its row stays zero)
    constant_pos = np.where(lbs > 0)[0]
    constant_neg = np.where(ubs < 0)[0]
    varying_map = np.where(~((lbs > 0) | (ubs < 0) | ((lbs == 0) & (ubs == 0))))[0]

    m = len(varying_map)

    # Build new basis matrix
    V1 = np.zeros((N, n + 1))
    V1[constant_pos, 0] = 1.0
    V1[constant_neg, 0] = -1.0

    if m == 0:
        # All constant -- apply sign directly
        return Star._trusted(V1, I.C, I.d, I.predicate_lb, I.predicate_ub,
                             rounding_radius=np.zeros(N))

    V2 = np.zeros((N, m))
    for i, idx in enumerate(varying_map):
        V2[idx, i] = 1.0

    new_V = np.hstack([V1, V2])

    y_lo = np.where(lbs[varying_map] < 0, -1.0, 0.0)
    y_hi = np.where(ubs[varying_map] > 0, 1.0, 0.0)

    # Old constraints padded, then -y_i <= -y_lo_i and y_i <= y_hi_i
    C0 = np.hstack([I.C, np.zeros((I.C.shape[0], m))])
    C_new = np.zeros((2 * m, n + m))
    C_new[0::2, n:] = -np.eye(m)
    C_new[1::2, n:] = np.eye(m)
    d_new = np.empty((2 * m, 1))
    d_new[0::2, 0] = -y_lo
    d_new[1::2, 0] = y_hi
    tie_C, tie_d = _tie_rows(I, varying_map, lbs, ubs)
    new_C = append_rows(np.vstack([C0, C_new, tie_C]), I)
    new_d = np.vstack([I.d, d_new, tie_d])

    new_pred_lb = np.vstack([I.predicate_lb, y_lo.reshape(-1, 1)]) if I.predicate_lb is not None else None
    new_pred_ub = np.vstack([I.predicate_ub, y_hi.reshape(-1, 1)]) if I.predicate_ub is not None else None

    return Star._trusted(new_V, new_C, new_d, new_pred_lb, new_pred_ub,
                         rounding_radius=np.zeros(N))


def _tie_rows(I: Star, varying: np.ndarray, lbs: np.ndarray, ubs: np.ndarray):
    """The rows that tie the new variable y_k of entry i = varying[k] to the
    entry, over the predicate variables (a, y) of the approximate result.

    With [l, u] bounds of the entry over the exact set, sign(x) >= -1 + 2x/u
    on [l, u] where u > 0, and sign(x) <= 1 - 2x/l where l < 0. A point x of
    the exact set lies within the radius r of a stored point c + V a, so the
    rows are written for the stored entry with r on the safe side, and
    multiplied by u (by -l) so that every coefficient is exact:

        2 V a - u y_k <= u + 2r - 2c        (where 0 < u < inf)
        -2 V a - l y_k <= -l + 2r + 2c      (where -inf < l < 0)

    The right-hand sides are rounded upward. A row whose numbers do not stay
    finite is left out; the rows only tighten the result.

    Returns:
        (C, d): the rows, (k, nVar + len(varying)), and their right-hand
        sides, (k, 1), entry by entry in the order of `varying`, the row with
        u before the row with l.
    """
    n, m = I.num_generators, len(varying)
    columns = np.arange(m)
    lo, hi = lbs[varying], ubs[varying]
    with np.errstate(over='ignore', invalid='ignore'):
        G2 = 2.0 * I.V[varying, 1:n + 1]
        c2 = 2.0 * I.V[varying, 0]
        r2 = 2.0 * I.rounding_radius[varying]
    usable = np.isfinite(c2) & np.isfinite(r2) & np.all(np.isfinite(G2), axis=1)
    upper_d = _add_dir(_add_dir(hi, r2, 1.0), -c2, 1.0)
    lower_d = _add_dir(_add_dir(-lo, r2, 1.0), c2, 1.0)
    with_upper = usable & (hi > 0) & np.isfinite(hi) & np.isfinite(upper_d)
    with_lower = usable & (lo < 0) & np.isfinite(lo) & np.isfinite(lower_d)

    by_upper = np.zeros((m, n + m))
    by_upper[:, :n] = G2
    by_upper[columns, n + columns] = np.where(with_upper, -hi, 0.0)
    by_lower = np.zeros((m, n + m))
    by_lower[:, :n] = -G2
    by_lower[columns, n + columns] = np.where(with_lower, -lo, 0.0)
    keep = np.stack([with_upper, with_lower], axis=1).reshape(-1)
    C = np.stack([by_upper, by_lower], axis=1).reshape(2 * m, n + m)[keep]
    d = np.stack([upper_d, lower_d], axis=1).reshape(-1)[keep]
    return C, d.reshape(-1, 1)


def _sign_exact_single(I: Star, lp_solver: Optional[str] = None) -> List[Star]:
    """The pieces of `I` for `sign_star_exact`, each with its constant output,
    or none when `I` is certified empty.

    A neuron whose sign is open is split three ways (`_step_sign`); the
    children cover the input. sign(0) = 0 needs its own child: the two
    constant halves alone give {-1, +1}, which misses the value 0. Each branch
    carries the sign it assigns to every neuron, fixed when the neuron is
    decided (by the sound bounds, or by the side of the split the branch was
    made on); the outputs are never re-derived from LP ranges after the
    split.
    """
    N = I.dim

    ranges = _sign_ranges(I, lp_solver)
    if ranges is None:
        return []
    lbs, ubs = ranges

    signs = np.zeros(N)
    signs[lbs > 0] = 1.0
    signs[ubs < 0] = -1.0
    open_neurons = np.where(~((lbs > 0) | (ubs < 0) | ((lbs == 0) & (ubs == 0))))[0]

    # Split on each neuron whose sign is open
    branches = [(I, signs)]
    for neuron_idx in open_neurons:
        new_branches = []
        for star, star_signs in branches:
            new_branches.extend(_step_sign(
                star, int(neuron_idx), star_signs, lp_solver,
                lbs[neuron_idx], ubs[neuron_idx]))
        branches = new_branches

    # Each branch is a constant output
    output = []
    for star, star_signs in branches:
        new_V = np.zeros_like(star.V)
        new_V[:, 0] = star_signs
        output.append(Star._trusted(new_V, star.C, star.d, star.predicate_lb,
                                    star.predicate_ub, rounding_radius=np.zeros(N)))

    return output


def _step_sign(
    I: Star,
    index: int,
    signs: np.ndarray,
    lp_solver: Optional[str],
    bound_lo: float,
    bound_hi: float,
) -> List[tuple]:
    """Decide or split neuron `index` of `I` for Sign.

    Returns `(star, signs)` pairs: `I` itself when the sound bounds (the
    padded LP range widened by the radius, tightened by `bound_lo` and
    `bound_hi`, sound bounds of this neuron over a star containing `I`)
    decide the sign; otherwise the children x <= 0 (-1), x = 0 (0) and
    x >= 0 (+1) that the bounds allow, each over the rows of `I` and the
    radius of `I`. An empty list only when `I` is certified empty.

    A range that ends at 0 itself has a padded bound just past 0, and the
    child on that side would be the face x = 0 with a sign that no input
    has. Where a bound lies within its LP pad of 0 and the entry has no
    rounding radius, exact arithmetic is asked whether the entry stays on
    one side (`proven_on_side`). On a proof the bound is 0 and that child
    is not made.
    """
    rng = _widened_phase_range(I, index, lp_solver)
    if rng is None:
        return []
    lo = np.fmax(rng[0], bound_lo)
    hi = np.fmin(rng[1], bound_hi)
    if I.rounding_radius[index] == 0:
        if lo < 0 and within_pad_of_zero(lo) and proven_on_side(I, index, 1):
            lo = 0.0
        elif hi > 0 and within_pad_of_zero(hi) and proven_on_side(I, index, -1):
            hi = 0.0

    def _with(star, value):
        new_signs = signs.copy()
        new_signs[index] = value
        return star, new_signs

    if lo > 0:
        return [_with(I, 1.0)]
    if hi < 0:
        return [_with(I, -1.0)]

    # A point of the exact set with x <= 0 has a stored point with
    # c + V a <= r (r the radius of the entry), and one with x >= 0 a stored
    # point with c + V a >= -r: the rows are widened by r, rounded upward.
    c = I.V[index, 0]
    r = I.rounding_radius[index]
    V = I.V[index, 1:I.num_generators + 1].reshape(1, -1)
    le_C, le_d = V, (-c if r == 0 else _add_dir(-c, r, 1.0)) * np.ones((1, 1))
    ge_C, ge_d = -V, (c if r == 0 else _add_dir(c, r, 1.0)) * np.ones((1, 1))

    def _cut(rows_C, rows_d):
        # A row whose right-hand side is infinite cuts nothing.
        kept = [k for k, rhs in enumerate(rows_d) if np.isfinite(rhs[0, 0])]
        if not kept:
            return I
        return Star._trusted(I.V, append_rows(np.vstack([I.C] + [rows_C[k] for k in kept]), I),
                             np.vstack([I.d] + [rows_d[k] for k in kept]),
                             I.predicate_lb, I.predicate_ub,
                             rounding_radius=I.rounding_radius)

    children = []
    if lo < 0:
        # x <= 0 -> -1 (when hi == 0 the whole star already has x <= 0)
        children.append(_with(I if hi == 0 else _cut([le_C], [le_d]), -1.0))
    # x = 0 -> 0 (lo <= 0 <= hi): add each of x <= 0, x >= 0 not already
    # implied by the bounds
    zero_C, zero_d = [], []
    if hi != 0:
        zero_C.append(le_C)
        zero_d.append(le_d)
    if lo != 0:
        zero_C.append(ge_C)
        zero_d.append(ge_d)
    children.append(_with(_cut(zero_C, zero_d), 0.0))
    if hi > 0:
        # x >= 0 -> +1 (when lo == 0 the whole star already has x >= 0)
        children.append(_with(I if lo == 0 else _cut([ge_C], [ge_d]), 1.0))
    return children
