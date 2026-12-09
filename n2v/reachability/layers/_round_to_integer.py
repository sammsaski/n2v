"""
What the rules of Round, Floor and Ceil share.

Each of the three maps every entry y to an integer f(y). f is monotone, and
the error f(y) - y lies in a fixed interval [e_lo, e_hi]: Round [-1/2, 1/2],
Floor [-1, 0], Ceil [0, 1]. On a range [l, u] of y the result lies in
[f(l), f(u)]. A rule file names its function and its interval and calls the
functions here.

Each rule returns a set that holds the image, in real arithmetic:

Star
    The range [l, u] of every entry by LP. An entry with f(l) = f(u) becomes
    that integer. Every other entry y_i becomes a new predicate variable z_i
    with the rows z_i - y_i <= e_hi and y_i - z_i <= -e_lo and the box
    [f(l), f(u)]. The rows and the box of the input are kept, and the new
    variables come after the old ones.
Zono
    An entry whose bounds round to one integer becomes that integer, with no
    generator. Every other entry gets the center c + m and a new generator
    h, with [m - h, m + h] holding [e_lo, e_hi].
Box
    [f(lb), f(ub)].

In floating point, the LP ranges are padded outward, the bounds of the rows
and the half-widths are rounded upward (n2v.utils.ns_certificate), and the
rounding of the center c + m adds to its generator. f of a float64 number is
an exact integer. The input's rounding radius r widens every range, and
where the stored entry is read the error interval becomes
[e_lo - r, e_hi + r]. So every result holds the exact image of the exact
input, and its rounding radius is 0.
"""

from typing import Callable, List, Optional, Tuple

import numpy as np

from n2v.errors import UnsupportedError
from n2v.sets import Box, Star, Zono
from n2v.sets._rounding import widened
from n2v.sets.base import next_token
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.lpsolver import LPFailure, _bound_lp_solver, _outward_lp_ranges
from n2v.utils.ns_certificate import _add_dir, outward_center_radius


def check_rounding_layer(layer, name: str, word: str) -> None:
    """Refuse a layer whose rounding function is not the one of the rule.

    The rule of `word` computes the function called `name` (onnx2torch's
    OnnxRound carries torch.round, torch.floor or torch.ceil as its
    `round_function`). The table of rules gives each layer the rule of its
    own function; a direct call with another layer would return the image
    under the wrong function.

    Raises:
        UnsupportedError: the layer's rounding function is not `name`.
    """
    function = getattr(layer, 'round_function', None)
    got = getattr(function, '__name__', None)
    if got != name:
        raise UnsupportedError(
            f"The {word} rule needs a layer whose rounding function is {name}, "
            f"got {got!r} from {type(layer).__name__}")


def _proven_empty(star: Star, solver: str) -> bool:
    """Whether `star` is proven to have no point. A solve that decides
    nothing (LPFailure) proves nothing."""
    try:
        return star.is_empty(lp_solver=solver)
    except LPFailure:
        return False


def _entry_ranges(star: Star, solver: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The range of every entry of `star` by LP, padded outward, or None
    when a range LP has no optimum and the star is proven empty.

    The ranges are HiGHS optima padded outward (_bound_lp_solver,
    _outward_lp_ranges): a maximum that stops just below an integer would
    round to the integer below it.

    Raises:
        ValueError: a range LP has no optimum and the star is not proven
            empty: the entry is unbounded, or the solve failed.
    """
    lbs = np.zeros(star.dim)
    ubs = np.zeros(star.dim)
    for i in range(star.dim):
        l_val, u_val = star.get_range(i, solver)
        if l_val is None or u_val is None:
            if _proven_empty(star, solver):
                return None
            raise ValueError(
                f"The range LP of entry {i} has no optimum: the entry is unbounded "
                f"or the solve failed, and the star is not proven empty. A star "
                f"with a finite predicate box (Star.with_finite_predicate_box) "
                f"has a finite range in every entry.")
        lbs[i], ubs[i] = l_val, u_val
    return _outward_lp_ranges(lbs, ubs, star.V)


def _require_finite(lbs: np.ndarray, ubs: np.ndarray) -> None:
    """Refuse bounds that are not finite: the result of such an entry
    would overflow.

    Raises:
        ValueError: an entry has a bound that is not finite.
    """
    bad = np.flatnonzero(~(np.isfinite(lbs) & np.isfinite(ubs)))
    if bad.size:
        raise ValueError(
            f"Entry {int(bad[0])} has no finite bounds once the rounding radius of the "
            f"input is added (the radius overflows); its rounded value would overflow")


def star_relaxation(sets: List, function: Callable, error: Tuple[float, float],
                    lp_solver) -> List:
    """The star rule of a rounding function (module docstring).

    A star whose range LP has no optimum is passed on as it is when it is
    proven empty: its image is empty too.

    Args:
        sets: The input sets, each a Star or an ImageStar. An ImageStar
            comes back as an ImageStar of the same shape.
        function: The rounding function on float64 arrays (numpy.round,
            numpy.floor or numpy.ceil).
        error: (e_lo, e_hi), the interval of function(y) - y.
        lp_solver: The solver of the range LPs, as the caller was given it.

    Returns:
        One output set per input set, in the order of the input.

    Raises:
        ValueError: an entry has no finite range: a range LP has no optimum
            and the star is not proven empty, or the rounding radius
            overflows.
    """
    e_lo, e_hi = error
    output_sets = []
    for s in sets:
        star = s.to_star() if isinstance(s, ImageStar) else s
        N, n = star.dim, star.nVar

        ranges = _entry_ranges(star, _bound_lp_solver(lp_solver))
        if ranges is None:
            # The star has no point, and neither has its image.
            output_sets.append(s)
            continue
        # The ranges hold the stored star. The exact set that it stands for
        # lies within its rounding radius, entry by entry.
        radius = star.rounding_radius.reshape(-1)
        lbs, ubs = widened(*ranges, radius)
        _require_finite(lbs, ubs)

        z_lb = function(lbs)
        z_ub = function(ubs)
        const_mask = np.abs(z_ub - z_lb) < 1e-12
        vary_idx = np.where(~const_mask)[0]
        m = len(vary_idx)

        V1 = np.zeros((N, n + 1))
        V1[const_mask, 0] = z_lb[const_mask]
        V2 = np.zeros((N, m))
        V2[vary_idx, np.arange(m)] = 1.0
        new_V = np.hstack([V1, V2])

        C_old = (np.asarray(star.C, dtype=np.float64).reshape(-1, n)
                 if np.asarray(star.C).size else np.zeros((0, n)))
        d_old = (np.asarray(star.d, dtype=np.float64).reshape(-1, 1)
                 if np.asarray(star.d).size else np.zeros((0, 1)))
        blocks_C = []
        blocks_d = []
        if C_old.shape[0]:
            blocks_C.append(
                np.hstack([C_old, np.zeros((C_old.shape[0], m))]))
            blocks_d.append(d_old)

        # z_i - y_i <= e_hi and y_i - z_i <= -e_lo for varying dims, with
        # y_i = c_i + Vy_i a the stored entry. The exact entry lies within
        # r_i of it, so the bounds are e_hi + c_i + r_i and -e_lo - c_i + r_i,
        # each step rounded upward, so that neither row cuts into the exact
        # relation
        Vy = star.V[vary_idx, 1:n + 1]
        cy = star.V[vary_idx, 0]
        upper = _add_dir(_add_dir(e_hi, cy, 1.0), radius[vary_idx], 1.0)
        lower = _add_dir(_add_dir(-e_lo, -cy, 1.0), radius[vary_idx], 1.0)
        rows = []
        rhs = []
        for j in range(m):
            r = np.zeros(n + m)
            r[:n] = -Vy[j]
            r[n + j] = 1.0
            rows.append(r)
            rhs.append(upper[j])
            r = np.zeros(n + m)
            r[:n] = Vy[j]
            r[n + j] = -1.0
            rows.append(r)
            rhs.append(lower[j])
        if rows:
            blocks_C.append(np.array(rows))
            blocks_d.append(np.array(rhs).reshape(-1, 1))

        new_C = np.vstack(blocks_C) if blocks_C else np.zeros((0, n + m))
        new_d = np.vstack(blocks_d) if blocks_d else np.zeros((0, 1))

        if star.predicate_lb is not None:
            old_lb = np.asarray(
                star.predicate_lb, dtype=np.float64).reshape(-1, 1)
            old_ub = np.asarray(
                star.predicate_ub, dtype=np.float64).reshape(-1, 1)
        else:
            old_lb = np.full((n, 1), -np.inf)
            old_ub = np.full((n, 1), np.inf)
        new_pred_lb = np.vstack([old_lb, z_lb[vary_idx].reshape(-1, 1)])
        new_pred_ub = np.vstack([old_ub, z_ub[vary_idx].reshape(-1, 1)])

        # Every entry is now a new variable or an integer constant: the
        # radius is 0. Without a new variable the predicate system is the
        # input's.
        result = Star._trusted(new_V, new_C, new_d, new_pred_lb, new_pred_ub,
                               rounding_radius=np.zeros(N),
                               token=next_token() if m else star.token)
        if isinstance(s, ImageStar):
            result = result.to_image_star(
                s.height, s.width, s.num_channels)
        output_sets.append(result)
    return output_sets


def zono_relaxation(sets: List, function: Callable, error: Tuple[float, float]) -> List:
    """The zonotope rule of a rounding function (module docstring): z = y + e
    as a new generator per entry, and the one value of an entry whose bounds
    round to one value.

    Args:
        sets: The input sets, each a Zono or an ImageZono. An ImageZono
            comes back as an ImageZono of the same shape.
        function: The rounding function on float64 arrays.
        error: (e_lo, e_hi), the interval of the rounding error e.

    Returns:
        One output set per input set, in the order of the input.

    Raises:
        ValueError: the rounding radius overflows, so an entry has no
            finite bounds.
    """
    e_lo, e_hi = error
    output_sets = []
    for z in sets:
        flat = z.to_zono() if isinstance(z, ImageZono) else z
        # The bounds hold the radius. An entry whose two bounds round to the
        # same integer is that integer for every point of the exact set.
        lbs, ubs = flat.bounds()
        _require_finite(lbs, ubs)
        z_lb = function(lbs)
        const = z_lb == function(ubs)
        vary = np.flatnonzero(~const)
        # The exact entry lies within the rounding radius r of the stored
        # one, so its image lies in the stored entry plus [e_lo - r, e_hi + r],
        # written as a center and a half-width that hold it.
        radius = flat.rounding_radius.reshape(-1)
        mid, rad = outward_center_radius(_add_dir(e_lo, -radius, -1.0),
                                         _add_dir(e_hi, radius, 1.0))
        c = np.asarray(flat.c, dtype=np.float64).reshape(-1)
        c_out = np.where(const, z_lb, c + mid)
        # c + mid is stored rounded to nearest: the exact sum lies between
        # the sum rounded down and the sum rounded up, and the generator of
        # the entry grows by that gap.
        shift = _add_dir(_add_dir(c, mid, 1.0), -_add_dir(c, mid, -1.0), 1.0)
        generator = _add_dir(rad, shift, 1.0)
        _require_finite(c_out, np.where(const, 0.0, generator))
        old = flat.V.copy()
        old[const] = 0.0
        new = np.zeros((c.size, vary.size))
        new[vary, np.arange(vary.size)] = generator[vary]
        # A constant entry is an integer, and every other entry is covered
        # by its generator: the radius is 0.
        result = Zono._trusted(c_out.reshape(-1, 1), np.hstack([old, new]),
                               rounding_radius=np.zeros(c.size))
        if isinstance(z, ImageZono):
            result = result.to_image_zono(z.height, z.width, z.num_channels)
        output_sets.append(result)
    return output_sets


def box_image(sets: List, function: Callable) -> List:
    """The box rule of a rounding function: the function is monotone, so it
    maps the bounds of a box to the bounds of the image. A box carries no
    rounding radius, and the function of a float64 bound is exact.

    Args:
        sets: The input boxes.
        function: The rounding function on float64 arrays.

    Returns:
        One output box per input box, in the order of the input.
    """
    return [Box._trusted(function(b.lb), function(b.ub)) for b in sets]
