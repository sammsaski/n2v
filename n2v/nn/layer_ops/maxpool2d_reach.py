"""
The rules of MaxPool2d.

The rules work on the stored image (height, width, channel) of an ImageStar
or an ImageZono. The bounds of a window's entries, widened by the rounding
radius of the set, decide which entries can be the window's largest; a
padding position never can (torch pads with -inf). A window with one such
entry takes that entry, with its radius. At every other window the exact
rule splits the star into one star per entry that can be the largest, the
approximate rule adds one predicate variable for the window instead, and the
ImageZono rule puts the box of the window's bounds in its place.
"""

import logging

import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple
from n2v.sets import ImageStar, ImageZono, Hexatope, Octatope
from n2v.config import resolve_lp_solver
from n2v.errors import ModelError, UnsupportedError
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets._rounding import abs_times, sum_rounding_error, widened
from n2v.sets.base import next_token
from n2v.utils.ns_certificate import _add_dir, outward_center_radius

# Profiler hooks (no-op when profiling is disabled)
from n2v.profiling import count, is_enabled

logger = logging.getLogger(__name__)


def maxpool2d_star_exact(
    layer: nn.MaxPool2d,
    sets: List[ImageStar],
    node: NodeInputs,
    options: RuleOptions,
) -> List[ImageStar]:
    """
    The exact rule of MaxPool2d for ImageStars: the exact image, as pieces.

    The bounds of each window's entries are their interval bounds over the
    predicate box, or their LP enclosure when the star has no predicate box,
    widened by the rounding radius. A window with one entry that can be its
    largest takes that entry; entries with equal rows count once. At every
    other window each star is split into one star per entry that can be the
    largest, with rows that say it is at least each of the others. The rule
    needs no finite range: a window whose bounds are infinite splits on all
    its entries. No piece is dropped.

    Args:
        layer: The nn.MaxPool2d layer; the rule reads its kernel size,
            stride, padding, dilation and ceil mode.
        sets: The input ImageStars.
        node: Not read.
        options: The rule reads verbose, to log its splits at debug level,
            and lp_solver, which it resolves against the settings (None
            stands for the solver of the settings), so a name that is no
            solver is refused; no step of the rule passes it to an LP. It
            ignores the other fields.

    Returns:
        The pieces of each input star, in the order of the input. A piece
        without a new row keeps the input's provenance token; the others get
        a new one.

    Raises:
        UnsupportedError: a set is not an ImageStar.
        ModelError: torch cannot apply the pool to the image (a padding of
            more than half the kernel, or no window that fits).
        NotImplementedError: the pool has a dilation other than 1, or a
            ceil mode that adds windows.
        ValueError: options.lp_solver names no solver.

    Soundness in floating point: windows are decided on bounds that hold
    the radius, and the pieces are decided on the stored set. Each split
    row is moved outward, rounded up, by the exact rounding of its
    coefficients over the predicate box and of its center difference, so
    the pieces cover the predicate set. The maximum moves by at most the
    largest change of its entries, so the exact largest entry of a window
    is within the largest radius of its candidates of the stored one: an
    output entry is a stored entry with that radius. A row whose rounding
    cannot be bounded (a variable without a finite bound) is left out,
    which only makes its piece larger.
    """
    _check_set_classes(layer, sets, ImageStar)
    resolve_lp_solver(options.lp_solver)
    for star in sets:
        _check_geometry(layer, star.height, star.width)
        _check_supported(layer, star.height, star.width)
    out = []
    for star in sets:
        out.extend(_star_exact(layer, star, options.verbose))
    _count_windows(out)
    return out


def maxpool2d_star_approx(
    layer: nn.MaxPool2d,
    sets: List[ImageStar],
    node: NodeInputs,
    options: RuleOptions,
) -> List[ImageStar]:
    """
    The approximate rule of MaxPool2d for ImageStars: an enclosure.

    The windows are decided as in the exact rule. Every window with more
    than one entry that can be its largest gets a new predicate variable y
    instead of a split: the output entry is y, its bounds are the largest
    lower bound and the largest upper bound of the window's entries, and a
    row for each entry x_p of the window says x_p <= y. Without upper
    predicate bounds in the input, the upper bound of y is a row as well.

    Args:
        layer: The nn.MaxPool2d layer; the rule reads its kernel size,
            stride, padding, dilation and ceil mode.
        sets: The input ImageStars.
        node: Not read.
        options: The rule reads verbose, to log the number of new variables
            at debug level, and lp_solver, which it resolves against the
            settings (None stands for the solver of the settings), so a name
            that is no solver is refused; no step of the rule passes it to an
            LP. It ignores the other fields.

    Returns:
        One output ImageStar per input star, in the order of the input. It
        keeps the input's provenance token when no window adds a variable;
        otherwise it gets a new one.

    Raises:
        UnsupportedError: a set is not an ImageStar.
        ModelError: torch cannot apply the pool to the image (a padding of
            more than half the kernel, or no window that fits).
        NotImplementedError: the pool has a dilation other than 1, or a
            ceil mode that adds windows.
        ValueError: a window that needs a new variable has no finite bounds
            (give the star a finite predicate box first,
            with_finite_predicate_box), or options.lp_solver names no
            solver.

    Soundness in floating point: windows are decided on bounds that hold
    the radius; the new variable has center 0 and coefficient 1, its bounds
    are outward bounds, and its rows only negate stored numbers, so nothing
    of the relaxation is rounded; the output entry of a new variable carries
    the largest radius of its window's entries, and a decided entry its
    own.
    """
    _check_set_classes(layer, sets, ImageStar)
    resolve_lp_solver(options.lp_solver)
    for star in sets:
        _check_geometry(layer, star.height, star.width)
        _check_supported(layer, star.height, star.width)
    out = []
    for star in sets:
        out.append(_star_approx(layer, star, options.verbose))
    _count_windows(out)
    return out


def _count_windows(out: List[ImageStar]) -> None:
    """Profiler: the number of pooling windows (the entries of an output
    star), once per layer; the MaxPool analog of n_neurons (no-op when
    profiling is disabled)."""
    if is_enabled() and out:
        o = out[0]
        count("n_pool_windows", o.height * o.width * o.num_channels)


def _star_exact(layer: nn.MaxPool2d, input_star: ImageStar, verbose: bool) -> List[ImageStar]:
    """The exact rule on one ImageStar: its pieces, one per choice of the
    largest entry in each contested window."""
    pad_star, valid = _apply_padding_4d(layer, input_star)
    V = pad_star.V
    c_in, n_cols = V.shape[2], V.shape[3]
    h_out, w_out = _output_size(layer, pad_star)
    V_out = np.zeros((h_out, w_out, c_in, n_cols))
    radius = pad_star.rounding_radius
    radius_out = np.zeros((h_out, w_out, c_in))
    lb_4d, ub_4d = _window_bounds_4d(pad_star, valid)
    candidates = _window_candidates(layer, lb_4d, ub_4d, valid, h_out, w_out)
    candidates = {pos: _distinct_candidates(V, radius, pos[2], cands)
                  for pos, cands in candidates.items()}

    split_positions = []
    for (i, j, k), max_idx in candidates.items():
        if len(max_idx) == 1:
            # The window's largest entry is decided: copy its row and its
            # radius.
            idx_h, idx_w = max_idx[0]
            V_out[i, j, k, :] = V[idx_h, idx_w, k, :]
            radius_out[i, j, k] = radius[idx_h, idx_w, k]
        else:
            split_positions.append((i, j, k))

    # Profiler: windows whose largest entry is not decided by the bounds and
    # therefore need splitting, summed over the stars (no-op when disabled).
    count("n_uncertain", len(split_positions))

    # Until a split, the predicate system is the input's: its token stays.
    output_stars = [ImageStar._trusted(
        V_out, pad_star.C, pad_star.d, pad_star.predicate_lb, pad_star.predicate_ub,
        rounding_radius=radius_out, token=pad_star.token)]

    if verbose and len(split_positions) > 0:
        logger.debug(f'There are splits at {len(split_positions)} local regions')

    box_size = _predicate_box_size(pad_star)
    for pos in split_positions:
        new_stars = []
        for star in output_stars:
            split_stars = _step_split_4d(star, pad_star, pos, candidates[pos], box_size)
            # n_split = branch operations = population growth (no-op when off)
            count("n_split", len(split_stars) - 1)
            new_stars.extend(split_stars)

        if verbose:
            logger.debug(f'Split {len(output_stars)} images into {len(new_stars)} images')

        output_stars = new_stars

    return output_stars


def _star_approx(layer: nn.MaxPool2d, input_star: ImageStar, verbose: bool) -> ImageStar:
    """The approximate rule on one ImageStar: one new predicate variable per
    contested window, coupled to the window's entries by rows."""
    pad_star, valid = _apply_padding_4d(layer, input_star)
    V = pad_star.V
    c_in, n_cols = V.shape[2], V.shape[3]
    n_pred_orig = n_cols - 1
    kernel_size, stride, _ = _pool_pairs(layer)
    h_out, w_out = _output_size(layer, pad_star)
    lb_4d, ub_4d = _window_bounds_4d(pad_star, valid)
    candidates = _window_candidates(layer, lb_4d, ub_4d, valid, h_out, w_out)

    new_pred_count = sum(1 for max_idx in candidates.values() if len(max_idx) > 1)

    # Profiler: classification + relaxation, summed across the per-star
    # population (approx never splits; no-op when disabled). Each uncertain
    # window introduces one new predicate variable instead of branching.
    count("n_uncertain", new_pred_count)
    count("n_relaxed", new_pred_count)

    if verbose and new_pred_count > 0:
        logger.debug(f'{new_pred_count} new variables are introduced')

    n_pred_new = n_pred_orig + new_pred_count
    V_out = np.zeros((h_out, w_out, c_in, n_pred_new + 1))
    radius = pad_star.rounding_radius
    radius_out = np.zeros((h_out, w_out, c_in))
    # Without upper predicate bounds the bound of a new variable is a row.
    bound_rows = pad_star.predicate_ub is None
    C_rows, d_rows = [], []
    new_pred_lb = np.zeros((new_pred_count, 1))
    new_pred_ub = np.zeros((new_pred_count, 1))

    t = 0
    for (i, j, k), max_idx in candidates.items():
        if len(max_idx) == 1:
            # The window's largest entry is decided: copy its row and its
            # radius.
            idx_h, idx_w = max_idx[0]
            V_out[i, j, k, :n_pred_orig + 1] = V[idx_h, idx_w, k, :]
            radius_out[i, j, k] = radius[idx_h, idx_w, k]
            continue
        # A new predicate variable y_t is the window's largest entry: the
        # output entry is y_t itself (center 0, coefficient 1), y_t lies in
        # [L, U], and y_t is at least every input entry x_p of the window.
        start_h, start_w = i * stride[0], j * stride[1]
        L, U = _get_local_bounds_4d(lb_4d, ub_4d, valid, start_h, start_w, kernel_size, k)
        if not (np.isfinite(L) and np.isfinite(U)):
            raise ValueError(
                f"The window at row {i}, column {j}, channel {k} of the output of {layer} "
                f"has no finite bounds ({L}, {U}), so its new variable has no range; give "
                f"the star a finite predicate box first (with_finite_predicate_box)")
        y = n_pred_orig + t
        V_out[i, j, k, 1 + y] = 1.0
        # y_t is tied to the stored entries; the exact largest entry is
        # within the largest radius of the window's entries of theirs.
        radius_out[i, j, k] = max(radius[p][k] for p in _get_local_points(start_h, start_w, kernel_size)
                                  if valid[p])
        new_pred_lb[t] = L
        new_pred_ub[t] = U
        if bound_rows:
            row = np.zeros(n_pred_new)
            row[y] = 1.0
            C_rows.append(row)
            d_rows.append(U)
        # x_p - y_t <= 0, written V_p . a - y_t <= -c_p: only a negation, so
        # no number of the row is rounded.
        for ph, pw in _get_local_points(start_h, start_w, kernel_size):
            if not valid[ph, pw]:
                continue
            row = np.zeros(n_pred_new)
            row[:n_pred_orig] = V[ph, pw, k, 1:]
            row[y] = -1.0
            C_rows.append(row)
            d_rows.append(-V[ph, pw, k, 0])
        t += 1

    if new_pred_count == 0:
        # No window adds a variable or a row: the input's predicate system
        # and its token stay.
        return ImageStar._trusted(V_out, pad_star.C, pad_star.d, pad_star.predicate_lb,
                                  pad_star.predicate_ub, rounding_radius=radius_out,
                                  token=pad_star.token)
    C_new = np.vstack(C_rows)
    d_new = np.array(d_rows, dtype=np.float64).reshape(-1, 1)
    C_combined = np.vstack([np.hstack([pad_star.C, np.zeros((pad_star.C.shape[0], new_pred_count))]),
                            C_new])
    d_combined = np.vstack([pad_star.d, d_new])
    # Predicate bounds are stacked only where the input has them.
    pred_lb_combined = (None if pad_star.predicate_lb is None
                        else np.vstack([pad_star.predicate_lb, new_pred_lb]))
    pred_ub_combined = (None if pad_star.predicate_ub is None
                        else np.vstack([pad_star.predicate_ub, new_pred_ub]))

    return ImageStar._trusted(V_out, C_combined, d_combined, pred_lb_combined, pred_ub_combined,
                              rounding_radius=radius_out, token=next_token())


def maxpool2d_zono_approx(layer: nn.MaxPool2d, sets: List[ImageZono], node: NodeInputs,
                          options: RuleOptions) -> List[ImageZono]:
    """
    The approximate rule of MaxPool2d for ImageZonos: an enclosure.

    The windows are torch's, for any kernel, stride, padding, dilation and
    ceil mode. The bounds of each window's entries (bounds() of the set,
    which hold the rounding radius) decide which entries can be its largest.
    A window with one such entry copies that entry's center, generator row
    and radius. Every other window becomes the box of its bounds (the
    largest lower and the largest upper bound of its entries), as one new
    generator.

    Args:
        layer: The nn.MaxPool2d layer; the rule reads its kernel size,
            stride, padding, dilation and ceil mode.
        sets: The input ImageZonos.
        node: Not read.
        options: Not read.

    Returns:
        One output ImageZono per input set, in the order of the input.

    Raises:
        UnsupportedError: a set is not an ImageZono.
        ModelError: torch cannot apply the pool to the image (a padding of
            more than half the kernel, or no window that fits).
        ValueError: a window holds only padding (torch's output there is
            -inf), or a window that becomes a box has no finite bounds.

    Soundness in floating point: windows are decided on bounds that hold
    the radius, a copied entry keeps its radius, and the center and
    half-width of a box are rounded outward (outward_center_radius), so the
    box holds the exact largest entry and has radius 0.
    """
    _check_set_classes(layer, sets, ImageZono)
    for zono in sets:
        _check_geometry(layer, zono.height, zono.width)
    return [_zono_approx(layer, zono) for zono in sets]


def _zono_approx(layer: nn.MaxPool2d, zono: ImageZono) -> ImageZono:
    """The approximate rule on one ImageZono: a decided window copies the
    center entry, the generator row and the radius of its largest entry; a
    contested window becomes the box of its bounds, as one new generator."""
    height, width, n_ch = zono.height, zono.width, zono.num_channels
    n_gen = zono.V.shape[1]
    # Bounds that hold the rounding radius: a window decided on them is
    # decided for the exact set, and their box holds the exact maximum.
    lb, ub = zono.bounds()
    windows = _windows(layer, height, width)
    h_out, w_out = len(windows), len(windows[0])
    center = zono.c.reshape(height, width, n_ch)
    gens = zono.V.reshape(height, width, n_ch, n_gen)
    radius = zono.rounding_radius

    decided, contested = [], []
    for k in range(n_ch):
        for i in range(h_out):
            for j in range(w_out):
                points = windows[i][j]
                if not points:
                    raise ValueError(
                        f"The window at row {i}, column {j} of the output of {layer} holds "
                        f"no entry of the image of height {height} and width {width}, only "
                        f"padding, so torch's output there is -inf")
                lbs = [lb[p][k] for p in points]
                ubs = [ub[p][k] for p in points]
                best = _largest_candidates(lbs, ubs)
                if len(best) == 1:
                    decided.append((i, j, k, points[best[0]]))
                else:
                    contested.append((i, j, k, max(lbs), max(ubs)))

    c_out = np.zeros((h_out, w_out, n_ch))
    V_out = np.zeros((h_out, w_out, n_ch, n_gen + len(contested)))
    radius_out = np.zeros((h_out, w_out, n_ch))
    for i, j, k, (h, w) in decided:
        c_out[i, j, k] = center[h, w, k]
        V_out[i, j, k, :n_gen] = gens[h, w, k]
        radius_out[i, j, k] = radius[h, w, k]
    if contested:
        L = np.array([c[3] for c in contested])
        U = np.array([c[4] for c in contested])
        if not (np.all(np.isfinite(L)) and np.all(np.isfinite(U))):
            i, j, k = next(c[:3] for c in contested if not (np.isfinite(c[3]) and np.isfinite(c[4])))
            raise ValueError(
                f"The window at row {i}, column {j}, channel {k} of the output of {layer} "
                f"has no finite bounds")
        # [mid - half, mid + half] holds [L, U] in exact arithmetic.
        mid, half = outward_center_radius(L, U)
        for t, (i, j, k, _, _) in enumerate(contested):
            c_out[i, j, k] = mid[t]
            V_out[i, j, k, n_gen + t] = half[t]
    dim = h_out * w_out * n_ch
    return ImageZono._trusted(c_out.reshape(dim, 1), V_out.reshape(dim, n_gen + len(contested)),
                              h_out, w_out, n_ch, rounding_radius=radius_out)


# Helper functions

def _pair(value) -> Tuple[int, int]:
    """An int, a tuple or a list (the forms a layer of torch or of a
    converted ONNX file holds) as a tuple of two entries."""
    if isinstance(value, int):
        return (value, value)
    return tuple(value)


def _pool_pairs(layer: nn.MaxPool2d) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """The kernel size, the stride and the padding of the layer, each as a
    pair (height, width)."""
    return _pair(layer.kernel_size), _pair(layer.stride), _pair(layer.padding)


def _check_set_classes(layer: nn.MaxPool2d, sets: List, set_class: type) -> None:
    """Refuse every set that is not of the rule's own class (by exact
    class), before any set is read: a flat set carries no image shape on
    which to place the windows.

    Raises:
        UnsupportedError: a set of the list is not of set_class.
    """
    for s in sets:
        if type(s) is not set_class:
            raise UnsupportedError(
                f"The {set_class.__name__} rule of {layer} has no answer for a "
                f"{type(s).__name__}; MaxPool2d is answered for an ImageStar or an ImageZono")


def _output_length(n: int, k: int, s: int, p: int, d: int, ceil_mode: bool) -> int:
    """torch's number of windows along one axis of length n: kernel k,
    stride s, padding p on each side, dilation d. In ceil mode a last,
    partial window counts when it starts inside the input or its left
    padding."""
    out = (n + 2 * p - d * (k - 1) - 1 + (s - 1 if ceil_mode else 0)) // s + 1
    if ceil_mode and (out - 1) * s >= n + p:
        out -= 1
    return out


def _axis_fits(n: int, k: int, s: int, p: int, d: int, ceil_mode: bool) -> bool:
    """Whether torch applies the pool along an axis of length n: positive
    kernel, stride and dilation, a padding of at most half the kernel, and
    at least one window."""
    return (k >= 1 and s >= 1 and d >= 1 and 0 <= p <= k // 2
            and _output_length(n, k, s, p, d, ceil_mode) >= 1)


def _check_geometry(layer: nn.MaxPool2d, height: int, width: int) -> None:
    """Refuse a pool that torch cannot apply to an image of this height and
    width, before any arithmetic.

    Raises:
        ModelError: along one axis the kernel, the stride or the dilation
            is not positive, the padding is negative or more than half the
            kernel, or no window fits.
    """
    kernel_size, stride, padding = _pool_pairs(layer)
    dilation = _pair(layer.dilation)
    ceil_mode = bool(layer.ceil_mode)
    for n, k, s, p, d in zip((height, width), kernel_size, stride, padding, dilation):
        if not _axis_fits(n, k, s, p, d, ceil_mode):
            raise ModelError(
                f"{layer} cannot be applied to an image of height {height} and width "
                f"{width}: torch refuses it (a padding of more than half the kernel, or "
                f"no window that fits)")


def _check_supported(layer: nn.MaxPool2d, height: int, width: int) -> None:
    """The star paths build floor-mode windows from kernel size, stride and
    padding only. A dilated pool, or a ceil-mode pool whose extra windows
    change the output shape, has other windows, so it is refused instead of
    reached as a different function. The pool must fit the image
    (_check_geometry)."""
    dilation = getattr(layer, 'dilation', 1)
    dilation = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
    if dilation != (1, 1):
        raise NotImplementedError(
            f"MaxPool2d star reach supports dilation 1 (got {layer.dilation})")
    if getattr(layer, 'ceil_mode', False):
        kernel_size, stride, padding = _pool_pairs(layer)
        for n, k, s, p in zip((height, width), kernel_size, stride, padding):
            if _output_length(n, k, s, p, 1, True) != _output_length(n, k, s, p, 1, False):
                raise NotImplementedError(
                    "MaxPool2d star reach does not build the extra ceil_mode "
                    "windows")


def _windows(layer: nn.MaxPool2d, height: int, width: int) -> List[List[List[Tuple[int, int]]]]:
    """The input positions (h, w) of each window of the layer on an image of
    this height and width, as windows[i][j], in torch's geometry: kernel,
    stride, padding, dilation and ceil mode. Positions in the padding are
    left out (torch pads with -inf, so they are never the largest)."""
    kernel_size, stride, padding = _pool_pairs(layer)
    dilation = _pair(layer.dilation)
    ceil_mode = bool(layer.ceil_mode)
    axes = []
    for n, k, s, p, d in zip((height, width), kernel_size, stride, padding, dilation):
        out = _output_length(n, k, s, p, d, ceil_mode)
        axes.append([[x for x in (o * s - p + t * d for t in range(k)) if 0 <= x < n]
                     for o in range(out)])
    rows, cols = axes
    return [[[(h, w) for h in r for w in c] for c in cols] for r in rows]


def _apply_padding_4d(layer: nn.MaxPool2d, input_star: ImageStar):
    """Pad an ImageStar with 4D V for the pooling windows.

    Returns ``(padded_star, valid)``: ``valid`` is an ``(H, W)`` boolean mask
    of the positions that hold input entries. MaxPool pads with -inf (torch
    and ONNX), so a padding position is never a window's max. Its rows in
    the padded star are zero only as placeholders; callers must keep them
    out of the max candidates (see ``_window_bounds_4d``), or a window over
    negative inputs would get a max of at least 0.
    """
    _, _, padding = _pool_pairs(layer)

    h, w = input_star.V.shape[:2]
    if padding == (0, 0):
        return input_star, np.ones((h, w), dtype=bool)

    # V is 4D: (H, W, C, nVar+1)
    V = input_star.V
    h, w, c, n_cols = V.shape
    pad_h, pad_w = padding
    h_pad = h + 2 * pad_h
    w_pad = w + 2 * pad_w

    V_pad = np.zeros((h_pad, w_pad, c, n_cols))
    V_pad[pad_h:pad_h + h, pad_w:pad_w + w, :, :] = V
    radius_pad = np.zeros((h_pad, w_pad, c))
    radius_pad[pad_h:pad_h + h, pad_w:pad_w + w, :] = input_star.rounding_radius
    valid = np.zeros((h_pad, w_pad), dtype=bool)
    valid[pad_h:pad_h + h, pad_w:pad_w + w] = True

    # The entries are copied, the predicate system is the input's: the
    # radius goes with each entry and the token stays.
    return ImageStar._trusted(
        V_pad, input_star.C, input_star.d, input_star.predicate_lb, input_star.predicate_ub,
        rounding_radius=radius_pad, token=input_star.token), valid


def _window_bounds_4d(pad_star: ImageStar, valid: np.ndarray):
    """Per-entry bounds ``(lb_4d, ub_4d)`` of a padded ImageStar, shaped
    ``(H, W, C)``, with -inf at padding positions. The bounds are the
    outward interval bounds over the predicate box, or the LP enclosure of a
    star without one, as estimate_ranges returns them (ranges kept on the
    set are never read), widened by the rounding radius, so they bound the
    exact set."""
    h_in, w_in, c_in = pad_star.V.shape[:3]
    lb, ub = pad_star.estimate_ranges()
    lb, ub = widened(np.asarray(lb, dtype=np.float64).reshape(-1),
                     np.asarray(ub, dtype=np.float64).reshape(-1),
                     pad_star.rounding_radius.reshape(-1))
    lb_4d = np.array(lb, dtype=np.float64).reshape(h_in, w_in, c_in)
    ub_4d = np.array(ub, dtype=np.float64).reshape(h_in, w_in, c_in)
    lb_4d[~valid] = -np.inf
    ub_4d[~valid] = -np.inf
    return lb_4d, ub_4d


def _output_size(layer: nn.MaxPool2d, pad_star: ImageStar) -> Tuple[int, int]:
    """The height and the width of the output: the number of windows of
    the kernel, moved by the stride, that fit in the padded image."""
    kernel_size, stride, _ = _pool_pairs(layer)
    h_in, w_in = pad_star.V.shape[:2]
    return ((h_in - kernel_size[0]) // stride[0] + 1,
            (w_in - kernel_size[1]) // stride[1] + 1)


def _window_candidates(layer: nn.MaxPool2d, lb_4d: np.ndarray, ub_4d: np.ndarray, valid: np.ndarray,
                       h_out: int, w_out: int) -> Dict[Tuple[int, int, int], List[Tuple[int, int]]]:
    """The entries that can be the largest in each window of the padded
    star, from the bounds of its entries (_window_bounds_4d).

    Returns:
        candidates[(i, j, k)] lists the positions (h, w) of the
        padded image that can hold the largest entry of window (i, j) in
        channel k (one position when it is decided), keyed in the order
        channel, row, column.
    """
    kernel_size, stride, _ = _pool_pairs(layer)
    c_in = lb_4d.shape[2]
    candidates = {}
    for k in range(c_in):
        for i in range(h_out):
            for j in range(w_out):
                candidates[(i, j, k)] = _get_local_max_index_4d(
                    lb_4d, ub_4d, valid, i * stride[0], j * stride[1], kernel_size, k)
    return candidates


def _distinct_candidates(V: np.ndarray, radius: np.ndarray, channel: int,
                         candidates: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """The candidates of a window with equal rows V[p, channel, :] counted
    once: they are the same function of the predicate variables, so their
    pieces would differ only in the radius. The one with the largest radius
    is kept; its piece holds the pieces of the others."""
    if len(candidates) < 2:
        return candidates
    kept = []
    for p in candidates:
        same = next((q for q in kept if np.array_equal(V[q][channel], V[p][channel])), None)
        if same is None:
            kept.append(p)
        elif radius[p][channel] > radius[same][channel]:
            kept[kept.index(same)] = p
    return kept


def _get_local_points(start_h: int, start_w: int, kernel_size: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Get all pixel indices in a pooling window."""
    points = []
    for i in range(kernel_size[0]):
        for j in range(kernel_size[1]):
            points.append((start_h + i, start_w + j))
    return points


def _get_local_max_index_4d(
    lb_4d: np.ndarray,
    ub_4d: np.ndarray,
    valid: np.ndarray,
    start_h: int, start_w: int,
    kernel_size: Tuple[int, int],
    channel: int
) -> List[Tuple[int, int]]:
    """
    Find the pixel(s) with maximum value in a local pooling window.

    Uses pre-computed 4D bounds arrays. Only the input positions of the
    window (valid) are candidates: MaxPool pads with -inf, so a padding
    position is never the largest entry, also where the bounds of every
    pixel of the window are infinite. Every window holds an input position
    (_check_geometry).

    Returns:
        List of (h, w) indices. If len == 1, unique max. If len > 1, uncertain.
    """
    points = [p for p in _get_local_points(start_h, start_w, kernel_size) if valid[p]]
    lbs = [lb_4d[ph, pw, channel] for ph, pw in points]
    ubs = [ub_4d[ph, pw, channel] for ph, pw in points]
    return [points[i] for i in _largest_candidates(lbs, ubs)]


def _largest_candidates(lbs: List[float], ubs: List[float]) -> List[int]:
    """The indices of the entries of a window that can be its largest, from
    the bounds of the entries: one index when the largest is decided."""
    max_lb_val = max(lbs)
    max_lb_idx = lbs.index(max_lb_val)

    # An entry other than max_lb_idx can be the largest only if it can
    # strictly exceed max_lb_val, which the window's largest reaches anyway:
    # an entry with ub <= max_lb_val never does. A test with >= would make
    # every window of equal constant entries (the zeros after a ReLU) a
    # contested one, with a split or a new variable for nothing.
    contenders = [i for i, ub in enumerate(ubs) if ub > max_lb_val]

    if not contenders:
        # No entry exceeds the largest lower bound: its holder is the
        # largest entry.
        return [max_lb_idx]
    return sorted(set(contenders) | {max_lb_idx})


def _get_local_bounds_4d(
    lb_4d: np.ndarray,
    ub_4d: np.ndarray,
    valid: np.ndarray,
    start_h: int, start_w: int,
    kernel_size: Tuple[int, int],
    channel: int
) -> Tuple[float, float]:
    """Bounds ``(max(lbs), max(ubs))`` on the max over the input pixels in a
    local pooling window (padding positions are skipped). The window max is
    at least every pixel, so at least the largest lower bound."""
    points = [p for p in _get_local_points(start_h, start_w, kernel_size) if valid[p]]
    lbs = [lb_4d[ph, pw, channel] for ph, pw in points]
    ubs = [ub_4d[ph, pw, channel] for ph, pw in points]

    return max(lbs), max(ubs)


def _predicate_box_size(star: ImageStar) -> np.ndarray:
    """max(|lb_j|, |ub_j|) for each predicate variable j: a bound on |a_j|
    over the predicate box, +inf where the box is missing or unbounded."""
    if star.predicate_lb is None or star.predicate_ub is None:
        return np.full(star.nVar, np.inf)
    return np.maximum(np.abs(star.predicate_lb), np.abs(star.predicate_ub)).reshape(-1)


def _step_split_4d(
    current_star: ImageStar,
    original_star: ImageStar,
    pos: Tuple[int, int, int],
    max_indices: List[Tuple[int, int]],
    box_size: np.ndarray,
) -> List[ImageStar]:
    """
    Split an ImageStar into one star per candidate for the largest entry of
    one window.

    In the star of candidate m, the output entry of the window is x_m, and
    for each other candidate o a row says x_o <= x_m for the stored
    entries:

        fl(V_o - V_m) . a <= (c_m - c_o) + sum_j e_j |a_j|,

    where e_j is the rounding error of the coefficient fl(V_o,j - V_m,j)
    (computed exactly, 0 when the difference is exact) and |a_j| is bounded
    by box_size. The right-hand side, rounded up, is at or above the exact
    one: wherever the stored x_m is the largest, the row holds, so the
    pieces cover the predicate set. The rows are moved by their own
    rounding only, never by the radii of the entries: the maximum moves by
    at most the largest change of its entries, so the exact largest entry
    is within the largest radius of the window's candidates of the stored
    largest one. That radius is the radius of the piece's output entry, the
    stored x_m. A row whose right-hand side is not finite (a rounded
    coefficient of a variable without a finite bound) holds everywhere and
    is left out.

    Args:
        current_star: Current output ImageStar being built (4D V)
        original_star: Original padded input ImageStar (4D V)
        pos: (i, j, k) position in output where split occurs
        max_indices: List of (h, w) candidates for max pixel, at least two
        box_size: The bound on |a_j| of each predicate variable
            (_predicate_box_size)

    Returns:
        List of ImageStars, one for each candidate
    """
    i, j, k = pos
    V_curr = current_star.V  # 4D: (H_out, W_out, C, nVar+1)
    V_orig = original_star.V  # 4D: (H_in, W_in, C, nVar+1)
    n_pred = current_star.nVar
    # The radius of the output entry in every piece: the largest radius of
    # the window's candidates.
    r_window = max(original_star.rounding_radius[h, w, k] for h, w in max_indices)

    output_stars = []

    for max_h, max_w in max_indices:
        V_m = V_orig[max_h, max_w, k, :]
        rows, rhs = [], []
        for other_h, other_w in max_indices:
            if (other_h, other_w) == (max_h, max_w):
                continue
            V_o = V_orig[other_h, other_w, k, :]
            bound = _add_dir(V_m[0], -V_o[0], 1.0)
            error = sum_rounding_error(V_o[1:], -V_m[1:])
            if np.any(error):
                if not np.all(np.isfinite(error)):
                    continue
                bound = _add_dir(bound, abs_times(error[None, :], box_size)[0], 1.0)
            if not np.isfinite(bound):
                continue
            row = np.zeros(n_pred)
            row[:original_star.nVar] = V_o[1:] - V_m[1:]
            rows.append(row)
            rhs.append(float(bound))

        if rows:
            new_C = np.vstack([current_star.C, np.vstack(rows)])
            new_d = np.vstack([current_star.d, np.array(rhs).reshape(-1, 1)])
            token = next_token()
        else:
            new_C, new_d, token = current_star.C, current_star.d, current_star.token

        # The output entry of the window is the candidate's value, with the
        # largest radius of the window's candidates.
        V_out = V_curr.copy()
        V_out[i, j, k, :original_star.nVar + 1] = V_m
        radius_out = current_star.rounding_radius.copy()
        radius_out[i, j, k] = r_window

        output_stars.append(ImageStar._trusted(
            V_out, new_C, new_d, current_star.predicate_lb, current_star.predicate_ub,
            rounding_radius=radius_out, token=token))

    return output_stars


def maxpool2d_hexatope_approx(layer: nn.MaxPool2d, sets: List[Hexatope], node: NodeInputs,
                              options: RuleOptions) -> List[Hexatope]:
    """
    MaxPool2d for Hexatopes: a slot for a rule that is not written.

    The rule would be the interval rule: per window, the largest lower
    bound and the largest upper bound of its entries, an enclosure. It
    needs the image shape of the flat set, so it is not written, and the
    function refuses every call.

    Args:
        layer: The nn.MaxPool2d layer.
        sets: The input Hexatopes.
        node: Not read.
        options: Not read.

    Raises:
        UnsupportedError: always.
    """
    raise UnsupportedError(
        f"No rule of {layer} for a Hexatope is written; use an ImageStar or an ImageZono")


def maxpool2d_octatope_approx(layer: nn.MaxPool2d, sets: List[Octatope], node: NodeInputs,
                              options: RuleOptions) -> List[Octatope]:
    """
    MaxPool2d for Octatopes: a slot for a rule that is not written.

    The rule would be the interval rule: per window, the largest lower
    bound and the largest upper bound of its entries, an enclosure. It
    needs the image shape of the flat set, so it is not written, and the
    function refuses every call.

    Args:
        layer: The nn.MaxPool2d layer.
        sets: The input Octatopes.
        node: Not read.
        options: Not read.

    Raises:
        UnsupportedError: always.
    """
    raise UnsupportedError(
        f"No rule of {layer} for an Octatope is written; use an ImageStar or an ImageZono")
