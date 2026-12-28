"""
Softmax reachability: the range of each entry of a softmax over one axis of
a tensor, over a box of logits.

The softmax groups the entries along its axis that share every other index.
Over a box of logits, an entry is increasing in its own logit and decreasing
in every other logit of its group, so its greatest value is taken with its
own logit at the top of its range and the rest of its group at the bottom,
and its least value the other way round. Both corners lie in the box, so in
real arithmetic each bound is the exact range of its entry. Every step of
the computation is rounded outward, so every softmax of a logit vector in
the box lies inside the bounds. The result is a set shaped like a box: the
correlations between the inputs and the outputs are dropped.

Logit ranges. A Box gives its own bounds and a Zono the bounds of its center
and generators. A Star gives the interval estimate over its predicate box
(padded LP ranges where it has none), or, with `options.ranges` 'lp', the LP
range of each entry, padded outward.
Each range holds the input's rounding radius. A logit with an infinite end
gives every entry of its group the bounds [0, 1], and a group of one entry
gets [1, 1]. Crossed or NaN ranges, which only an empty set gives, are read
as unbounded. The returned set has the rounding radius 0.

The sum. The entries of a group add up to 1. A star states this with two rows
per group over the variables of its box; a zonotope and a box cannot.

The tensor. Where `node.shapes` is given, `node.shapes[0]` is the shape of
the logit tensor, which the set holds in row-major order, and the axis is
`node.arguments['axis']`, else the layer's own: the `dim` of an nn.Softmax
(without one, the axis torch chooses by the rank of the tensor), or the
`axis` of the Softmax of ONNX opsets 1 to 11, which normalizes over all axes
from that one on, taken as one. A layer that names no axis has -1. A set without a
shape is the logit vector of a (1, N) tensor, and only its last axis (`dim`
-1, 1 or None) is accepted. An image set stores its entries in height,
width, channel order, which is not the order of the tensor, and is refused.

Floating point. The bounds assume that, for an argument of at most 0,
`np.exp` returns a value within the relative error `_EXP_RELATIVE` of the
exact one, relative to the returned value, where that value is at least the
smallest normal number, and within `_EXP_SUBNORMAL` of the exact one
otherwise; and that subnormal numbers are not flushed to zero. NumPy does
not document a bound on the error of `np.exp`, so this is an assumption.
"""

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch.nn as nn
from onnx2torch.node_converters.activations import OnnxSoftmaxV1V11

from n2v.errors import UnsupportedError
from n2v.reachability.layers._band import softmax_band
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Star, Zono
from n2v.sets._rounding import widened
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.lpsolver import _bound_lp_solver, _outward_lp_ranges
from n2v.utils.ns_certificate import _SAFETY, _add_dir, _div_dir, _gamma, _mul_dir

# The assumed accuracy of np.exp for an argument of at most 0: a relative
# error of eight units of 2**-53 for a normal result, and an absolute error
# of two of the smallest subnormal number below the smallest normal number.
_EXP_RELATIVE = 2.0 ** -50
_EXP_SUBNORMAL = float(np.array([2], dtype=np.uint64).view(np.float64)[0])  # 2 * ns_certificate._ETA


def _exp_up(z: np.ndarray) -> np.ndarray:
    """An upper bound of exp(z), for z at most 0 or +inf."""
    with np.errstate(under='ignore', over='ignore'):
        e = np.exp(z)
    return _add_dir(_mul_dir(e, 1.0 + _EXP_RELATIVE, 1.0), _EXP_SUBNORMAL, 1.0)


def _exp_down(z: np.ndarray) -> np.ndarray:
    """A lower bound of exp(z), at least 0, for z at most 0 or -inf."""
    with np.errstate(under='ignore'):
        e = np.exp(z)
    return np.maximum(0.0, _add_dir(_mul_dir(e, 1.0 - _EXP_RELATIVE, -1.0),
                                    -_EXP_SUBNORMAL, -1.0))


def _finite_group_bounds(lo: np.ndarray, hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The bounds of the softmax of the groups of finite logit ranges
    `[lo, hi]`, each of shape (groups, n) with n at least 2, rounded outward.

    The sums of n nonnegative terms are taken by NumPy and widened by the
    error bound `gamma_n` of any order of summation (with the factor
    `_SAFETY`); a sum carries no error from underflow.
    """
    n = lo.shape[1]
    g = _SAFETY * _gamma(n)
    lower = np.empty_like(lo)
    upper = np.empty_like(hi)
    for j in range(n):
        # Greatest value of entry j: its own logit at the top, the rest at
        # the bottom. With m the largest logit of the corner, entry j is
        # e_j / (e_j + R), e_k = exp(c_k - m), R the sum over k != j; it
        # increases with e_j and decreases with R, and the sum of all e_k is
        # at least exp(0) = 1.
        c = lo.copy()
        c[:, j] = hi[:, j]
        m = c.max(axis=1, keepdims=True)
        own = np.minimum(1.0, _exp_up(_add_dir(c[:, j], -m[:, 0], 1.0)))
        rest = _exp_down(_add_dir(c, -m, -1.0))
        rest[:, j] = 0.0
        rest_low = _div_dir(rest.sum(axis=1), 1.0 + g, -1.0)
        total = np.maximum(1.0, _add_dir(own, rest_low, -1.0))
        upper[:, j] = np.minimum(1.0, _div_dir(own, total, 1.0))
        # Least value of entry j: its own logit at the bottom, the rest at
        # the top.
        c = hi.copy()
        c[:, j] = lo[:, j]
        m = c.max(axis=1, keepdims=True)
        own = _exp_down(_add_dir(c[:, j], -m[:, 0], -1.0))
        rest = _exp_up(_add_dir(c, -m, 1.0))
        rest[:, j] = 0.0
        rest_high = _div_dir(rest.sum(axis=1), 1.0 - g, 1.0)
        lower[:, j] = np.maximum(0.0, _div_dir(own, _add_dir(own, rest_high, 1.0), -1.0))
    return lower, upper


def correlated_row_softmax_bounds(
    s_lo: np.ndarray, s_hi: np.ndarray, axis: int = -1,
) -> Tuple[np.ndarray, np.ndarray]:
    """The range of each entry of `softmax(S)` along `axis` over the logit box
    `[s_lo, s_hi]`, rounded outward.

    For each index j along `axis`, the greatest value of entry j is its
    softmax at `s_lo` with `s_hi` at j, and the least value its softmax at
    `s_hi` with `s_lo` at j. A group with an infinite end gets [0, 1] for
    every entry, and a group of one entry [1, 1].

    Args:
        s_lo: The lower ends of the logits. An end may be -inf or +inf.
        s_hi: The upper ends of the logits, of the shape of `s_lo`.
        axis: The axis of the softmax.

    Returns:
        (lower, upper): float64 arrays of the shape of the logits, with
        0 <= lower <= upper <= 1 and no NaN, such that every softmax of a
        logit tensor in the box lies between them.

    Raises:
        ValueError: The two ends differ in shape, an end is NaN, or a lower
            end is above its upper end.
    """
    lo = np.moveaxis(np.asarray(s_lo, dtype=np.float64), axis, -1)
    hi = np.moveaxis(np.asarray(s_hi, dtype=np.float64), axis, -1)
    if lo.shape != hi.shape:
        raise ValueError(f"softmax bounds: the lower ends have the shape {lo.shape} "
                         f"and the upper ends {hi.shape}")
    if np.isnan(lo).any() or np.isnan(hi).any() or (lo > hi).any():
        raise ValueError("softmax bounds: an end is NaN or a lower end is above "
                         "its upper end")
    shape = lo.shape
    n = shape[-1]
    lower = np.zeros(shape)
    upper = np.ones(shape)
    if lo.size == 0:
        return np.moveaxis(lower, -1, axis), np.moveaxis(upper, -1, axis)
    if n == 1:
        lower[...] = 1.0
        return np.moveaxis(lower, -1, axis), np.moveaxis(upper, -1, axis)
    lo2, hi2 = lo.reshape(-1, n), hi.reshape(-1, n)
    lower2, upper2 = lower.reshape(-1, n), upper.reshape(-1, n)
    finite = np.isfinite(lo2).all(axis=1) & np.isfinite(hi2).all(axis=1)
    if finite.any():
        lower2[finite], upper2[finite] = _finite_group_bounds(lo2[finite], hi2[finite])
    return (np.moveaxis(lower2.reshape(shape), -1, axis),
            np.moveaxis(upper2.reshape(shape), -1, axis))


def _check_dim(layer) -> None:
    """Accept only the last axis of a (1, N) tensor for a set without a
    shape: `dim` -1, 1 or None, or a layer without `dim`."""
    dim = getattr(layer, 'dim', None)
    if dim not in (-1, 1, None):
        raise NotImplementedError(
            f"Softmax over axis {dim} of a set without a tensor shape: the set is "
            f"read as the logits of a (1, N) tensor, whose softmax is over its "
            f"last axis. Give the tensor shape in node.shapes.")


def _resolve_axis(axis: int, ndim: int) -> int:
    a = axis if axis >= 0 else axis + ndim
    if not (0 <= a < ndim):
        raise ValueError(f"softmax axis {axis} out of range for ndim {ndim}")
    return a


def _tensor(layer, node: NodeInputs) -> Tuple[Optional[Tuple[int, ...]], int]:
    """The shape of the logit tensor, None for a set without a shape, and the
    axis of the softmax."""
    if node.shapes:
        shape = tuple(int(v) for v in node.shapes[0])
        if 'axis' in node.arguments:
            return shape, node.arguments['axis']
        if isinstance(layer, OnnxSoftmaxV1V11):
            # Opsets 1 to 11: the tensor is read as rows [0, axis) by columns
            # [axis, end), and the softmax runs over the columns.
            a = _resolve_axis(layer.axis, len(shape))
            return (int(np.prod(shape[:a])), int(np.prod(shape[a:]))), -1
        axis = getattr(layer, 'dim', None)
        if axis is None and isinstance(layer, nn.Softmax):
            # torch gives an nn.Softmax built without dim an axis by the rank
            # of its input: axis 0 for rank 0, 1 or 3, axis 1 otherwise.
            axis = 0 if len(shape) in (0, 1, 3) else 1
        return shape, (-1 if axis is None else axis)
    _check_dim(layer)
    return None, -1


def _check_sets(sets: Sequence, family: type) -> None:
    """Refuse every set that is not exactly of `family`."""
    for i, s in enumerate(sets):
        if type(s) is family:
            continue
        if isinstance(s, (ImageStar, ImageZono)):
            raise UnsupportedError(
                f"Softmax has no approx rule for an {type(s).__name__} (set {i}): an "
                f"image set stores its entries in height, width, channel order, and "
                f"Softmax normalizes along one axis of the tensor. Flatten the set in "
                f"channel, height, width order (flatten_to_star, flatten_to_zono) and "
                f"give the tensor shape in node.shapes, or reach the model from a flat "
                f"input set with its input shape.")
        raise UnsupportedError(
            f"the Softmax rule for a {family.__name__} takes {family.__name__} sets "
            f"only; set {i} is a {type(s).__name__}")


def _bounds(lo, hi, shape: Optional[Tuple[int, ...]], axis: int) -> Tuple[np.ndarray, np.ndarray]:
    """The softmax bounds of the flat logit ranges `[lo, hi]`, as two vectors
    in the tensor's row-major order."""
    lo = np.asarray(lo, dtype=np.float64).reshape(-1)
    hi = np.asarray(hi, dtype=np.float64).reshape(-1)
    crossed = np.isnan(lo) | np.isnan(hi) | (lo > hi)
    lo = np.where(crossed, -np.inf, lo)
    hi = np.where(crossed, np.inf, hi)
    shape = (1, lo.size) if shape is None else shape
    if int(np.prod(shape)) != lo.size:
        raise ValueError(
            f"softmax shape {shape} (prod={int(np.prod(shape))}) does not match "
            f"logit dim {lo.size}")
    a = _resolve_axis(axis, len(shape))
    a_lb, a_ub = correlated_row_softmax_bounds(lo.reshape(shape), hi.reshape(shape), axis=a)
    return a_lb.reshape(-1), a_ub.reshape(-1)


def _adds_up_to_one(star: Star, shape: Optional[Tuple[int, ...]], axis: int) -> Star:
    """A star of `Star.fresh_from_bounds` over the softmax tensor, with the
    rows that every group along `axis` adds up to 1.

    An entry of the star is c + r a, with a stored center c, a stored width r
    and a variable a of its own (or r = 0). So a group adds up to 1 exactly
    where sum(r a) = 1 - sum(c). The coefficients are the stored widths, and
    the right-hand side is the correctly rounded sum (math.fsum) moved up by
    one number, in each of the two directions. No softmax value is cut off.
    Each side gets 2**-52 per entry more, so that softmax values rounded to
    float64, which do not add up to exactly 1, lie in the set as well.
    """
    shape = (1, star.dim) if shape is None else tuple(shape)
    axis = _resolve_axis(axis, len(shape))
    groups = np.moveaxis(np.arange(star.dim).reshape(shape), axis, -1).reshape(-1, shape[axis])
    rows, ends = [], []
    for members in groups:
        # Each column has its one nonzero number in one entry: the sum is exact.
        row = star.V[members, 1:].sum(axis=0)
        if not np.any(row):
            continue
        rest = math.fsum([1.0, *(-star.V[members, 0])])
        room = len(members) * 2.0 ** -52
        rows += [row, -row]
        ends += [np.nextafter(rest, np.inf) + room, np.nextafter(-rest, np.inf) + room]
    if not rows:
        return star
    return Star(star.V, np.vstack([star.C, *rows]), np.vstack([star.d, np.reshape(ends, (-1, 1))]),
                star.predicate_lb, star.predicate_ub)


def softmax_star_approx(
    layer: Any, sets: List[Star], node: NodeInputs, options: RuleOptions,
) -> List[Star]:
    """Star reachability for Softmax: the box of the softmax bounds over the
    logit ranges of each star, on new predicate variables, cut down to the
    points whose groups add up to 1.

    The logit ranges hold the star's rounding radius and every step of the
    bounds is rounded outward, so the box holds the softmax of every member
    of the set the star stands for, and its rounding radius is 0. The rows of
    the sum hold for every softmax in real arithmetic (_adds_up_to_one).

    Args:
        layer: The Softmax module, or None. Its `dim` is the axis where
            `node.arguments` gives none; for a set without a shape it must
            be -1, 1 or None.
        sets: The stars of the logits, each holding the tensor in row-major
            order. Every set must be a Star.
        node: Reads `shapes[0]`, the shape of the logit tensor, where
            `shapes` is not empty, and `arguments['axis']`.
        options: Reads `ranges` and `lp_solver`. `ranges` 'estimate' takes
            the interval estimate over the predicate box (padded LP ranges
            for a star without a predicate box); 'lp' solves one
            pair of range LPs per entry on HiGHS (a HiGHS solver that
            `lp_solver` names is kept, any other is replaced by HiGHS) and
            pads the ranges outward. Either range is widened by the star's
            rounding radius. An unknown solver name is refused under both.
            With `smooth_method` 'band' and finite logit ranges, the result
            is the affine map around their middle plus a bound of the rest
            (_band.softmax_band), over the variables of the star and new
            ones, in place of the box.

    Returns:
        One Star per input star. The box has the rounding radius 0.

    Raises:
        UnsupportedError: A set is not a Star (an image set among them).
        NotImplementedError: A set without a shape has a softmax over
            another axis.
        ValueError: `ranges` is neither 'estimate' nor 'lp', or the shape or
            the axis does not fit the set.
    """
    _check_sets(sets, Star)
    shape, axis = _tensor(layer, node)
    if options.ranges not in ('estimate', 'lp'):
        raise ValueError(f"unknown ranges {options.ranges!r}: the Softmax rule reads "
                         f"'estimate' or 'lp'")
    solver = _bound_lp_solver(options.lp_solver)
    out: List[Star] = []
    for star in sets:
        if options.ranges == 'lp':
            lo, hi = star._stored_ranges(lp_solver=solver)
            lo, hi = _outward_lp_ranges(lo, hi, star.V)
        else:
            lo, hi = star._stored_estimate()
        lo, hi = widened(lo, hi, star.rounding_radius)
        a_lb, a_ub = _bounds(lo, hi, shape, axis)
        if options.smooth_method == 'band' and np.all(np.isfinite(lo) & np.isfinite(hi)):
            tensor = (1, star.dim) if shape is None else tuple(shape)
            out.append(softmax_band(star, tensor, _resolve_axis(axis, len(tensor)), lo, hi, a_lb, a_ub,
                                    correlated_row_softmax_bounds))
        else:
            out.append(_adds_up_to_one(Star.fresh_from_bounds(a_lb, a_ub), shape, axis))
    return out


def softmax_zono_approx(
    layer: Any, sets: List[Zono], node: NodeInputs, options: RuleOptions,
) -> List[Zono]:
    """Zono reachability for Softmax: the zonotope of the box of the softmax
    bounds over the bounds of each zonotope.

    The bounds of the zonotope hold its rounding radius and every step of
    the softmax bounds is rounded outward, so the result holds the softmax
    of every member of the set the zonotope stands for, and its rounding
    radius is 0.

    Args:
        layer: The Softmax module, or None, read as in softmax_star_approx.
        sets: The zonotopes of the logits, each holding the tensor in
            row-major order. Every set must be a Zono.
        node: Read as in softmax_star_approx.
        options: Not read.

    Returns:
        One Zono per input zonotope, with the rounding radius 0.

    Raises:
        UnsupportedError: A set is not a Zono.
        NotImplementedError: A set without a shape has a softmax over
            another axis.
        ValueError: The shape or the axis does not fit the set.
    """
    _check_sets(sets, Zono)
    shape, axis = _tensor(layer, node)
    out: List[Zono] = []
    for z in sets:
        a_lb, a_ub = _bounds(*z.bounds(), shape, axis)
        out.append(Zono.from_bounds(a_lb, a_ub))
    return out


def softmax_box_approx(
    layer: Any, sets: List[Box], node: NodeInputs, options: RuleOptions,
) -> List[Box]:
    """Box reachability for Softmax: the softmax bounds over each box.

    Every step of the bounds is rounded outward, so the returned box holds
    the softmax of every point of the input box.

    Args:
        layer: The Softmax module, or None, read as in softmax_star_approx.
        sets: The boxes of the logits, each holding the tensor in row-major
            order. Every set must be a Box.
        node: Read as in softmax_star_approx.
        options: Not read.

    Returns:
        One Box per input box.

    Raises:
        UnsupportedError: A set is not a Box.
        NotImplementedError: A set without a shape has a softmax over
            another axis.
        ValueError: The shape or the axis does not fit the set.
    """
    _check_sets(sets, Box)
    shape, axis = _tensor(layer, node)
    out: List[Box] = []
    for b in sets:
        a_lb, a_ub = _bounds(b.lb, b.ub, shape, axis)
        out.append(Box._trusted(a_lb.reshape(-1, 1), a_ub.reshape(-1, 1)))
    return out
