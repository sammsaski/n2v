"""
What the rules of the ONNX reductions share.

ReduceSum and ReduceMean sum or average a tensor over some of its axes; both
are linear maps, and their rules return the exact image in real arithmetic.
ReduceMax, ReduceMin, ReduceProd and ReduceLogSumExp are answered only over
axes of size 1, where each returns its input; every other axis is refused.

The tensor of an image set is (1, C, H, W), with ONNX axis 0 the batch axis
of size 1; the set stores its entries in (height, width, channel) order. A
flat set stands for the tensor of `node.shapes[0]` in row-major order.
Without that shape a flat set says nothing about which entries an axis
gathers, so a reduction over named axes is refused; a reduction with no axes
takes every entry and needs no shape.

Rounding. An image set is reduced with numpy: each output entry is the
float64 sum of the k entries it gathers, in an order numpy chooses, and a
mean divides that sum by k once. For one predicate point a, the exact
reduction of the stored input point and the stored output point differ by
the rounding of the center and of each generator column times |a_j|: at most
gamma_k T' + weight * eta / 2, where T' is the same reduction of the term
magnitude T of the input (|c| + |V| max|a| per entry), weight is
1 + sum_j max|a_j| and eta the smallest subnormal (k - 1 additions are
within gamma_(k-1) of the exact sum; the division adds one relative rounding
and, below the normal range, eta / 2 per column). radius_after_linear_map
charges more than that: it counts k terms, k of them products for a mean
with k > 1 and none for a sum, on an upper bound of T', and adds the same
reduction of the input's radius, rounded upward.

A flat Star or Zono is reduced through its own affine map, which carries
its radius. A flat Box is reduced through its affine map when its shape is
given, and without one (the layer then names no axis) by the interval sum
of its entries; both round the bounds outward. In an affine map the weight
1/k of a mean is the float64 number nearest to 1/k; the map's result is
about that weight, and the step from it to 1/k is at most u times the
magnitude the map charges for (u = 2^-53). The map charges four times
gamma_k on that magnitude and its own rounding needs at most gamma_k, so
the remainder covers the weight.
"""

from typing import List, Optional, Tuple, Union

import numpy as np

from n2v.errors import ModelError, UnsupportedError
from n2v.reachability.rule import NodeInputs
from n2v.sets import Box, Star, Zono
from n2v.sets._rounding import radius_after_linear_map
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.ns_certificate import _add_dir, _div_dir, _widen_sum, rounded_sum_error

# The reductions whose value over a single element is that element.
_IDENTITY_ON_ONE_ELEMENT = ('ReduceMax', 'ReduceMin', 'ReduceProd', 'ReduceLogSumExp')

# Matrix elements per row block of the term magnitude of an image zonotope:
# the absolute values of one block of generators are the only temporary, so
# the generators are never copied whole.
_MAGNITUDE_BLOCK_ELEMS = 1 << 14


def _word(layer: object) -> str:
    """The ONNX operation of a reduce layer. OnnxReduceSumStaticAxes has no
    operation_type and is always a sum."""
    return getattr(layer, 'operation_type', 'ReduceSum')


def _check_word(layer: object, word: str) -> None:
    """Refuses a layer of another reduction than the rule's own."""
    if _word(layer) != word:
        raise UnsupportedError(
            f"the {word} rule was given a {_word(layer)} layer")


def _raw_axes(layer: object) -> Optional[List[int]]:
    """The ONNX axes stored on the layer (batch axis included), or None."""
    if getattr(layer, 'axes', None) is not None:
        return [int(a) for a in layer.axes]
    if getattr(layer, '_axes', None) is not None:
        return [int(a) for a in layer._axes]
    return None


def _is_noop(layer: object) -> bool:
    """True for a ReduceSum with no axes and noop_with_empty_axes set, which
    returns its input unchanged (whatever keepdims says)."""
    return (not _raw_axes(layer)
            and bool(getattr(layer, '_noop_with_empty_axes', 0)))


def _tensor_axes(layer: object, rank: int) -> Optional[List[int]]:
    """The layer's axes resolved against a tensor of `rank` axes, sorted and
    without repeats, the batch axis included; None when the layer names no
    axis (every axis is reduced).

    Raises:
        ModelError: an axis outside [-rank, rank), which ONNX rejects.
    """
    raw = _raw_axes(layer)
    if not raw:
        return None
    axes = set()
    for a in raw:
        b = a + rank if a < 0 else a
        if not 0 <= b < rank:
            raise ModelError(
                f"reduce: axis {a} is out of range for a rank-{rank} input")
        axes.add(b)
    return sorted(axes)


def _get_axes(layer: object, rank: int) -> Optional[List[int]]:
    """
    The reduction axes of an image set, without the batch axis.

    The layer stores ONNX axes, which include the batch axis (axis 0) and
    may be negative (counted from the end of the tensor's `rank` axes).
    They are resolved against `rank`, axis 0 is dropped and the others are
    shifted by -1.

    Returns:
        None to reduce every non-batch axis (no axes given), otherwise the
        sorted axes of the (C, H, W) tensor. The list is empty when only the
        batch axis is reduced, which leaves the values unchanged.

    Raises:
        ModelError: an axis out of range.
    """
    axes = _tensor_axes(layer, rank)
    if axes is None:
        return None
    return [a - 1 for a in axes if a != 0]


def _get_reduce_op(layer: object, reduced_sizes: Optional[List[int]] = None) -> str:
    """
    'mean' or 'sum': how the layer's reduction is computed.

    ReduceMax, ReduceMin, ReduceProd and ReduceLogSumExp over axes that all
    have size 1 return their input, the same as a sum over those axes, so
    they are computed as a sum. Over any other axes they are refused.

    Args:
        layer: ONNX reduce layer
        reduced_sizes: Sizes of the reduced tensor axes, or None when they
            are not known (a flat set without its tensor shape).

    Raises:
        UnsupportedError: one of those four over an axis whose size is not
            1, or whose size is not known.
    """
    op = _word(layer)
    if op == 'ReduceMean':
        return 'mean'
    if op == 'ReduceSum':
        return 'sum'
    if reduced_sizes is not None and all(n == 1 for n in reduced_sizes):
        return 'sum'
    sizes = ("are not known" if reduced_sizes is None
             else f"are {list(reduced_sizes)}")
    raise UnsupportedError(
        f"{op} is answered only over axes of size 1, where it returns its "
        f"input; the sizes of the reduced axes {sizes}")


def _image_reduced_sizes(s: Union[ImageStar, ImageZono],
                         axes: Optional[List[int]]) -> List[int]:
    """Sizes of the image set's (C, H, W) axes named by `axes` (as
    returned by `_get_axes`; None means all of them)."""
    sizes = (s.num_channels, s.height, s.width)
    return [sizes[a] for a in (range(3) if axes is None else axes)]


def _get_keepdims(layer: object) -> bool:
    """Whether the layer keeps the reduced axes (OnnxReduceStaticAxes stores
    the flag as keepdims, OnnxReduceSumStaticAxes as _keepdims). A layer
    object with neither attribute keeps them, as the ONNX default
    keepdims=1 does."""
    if hasattr(layer, 'keepdims'):
        return bool(layer.keepdims)
    if hasattr(layer, '_keepdims'):
        return bool(layer._keepdims)
    return True


def _tracked_shape(node: NodeInputs) -> Optional[Tuple[int, ...]]:
    """The tracked shape of the input tensor, or None when it is not known."""
    if not node.shapes or not node.shapes[0]:
        return None
    return tuple(int(n) for n in node.shapes[0])


def _reduce_hwc(T: np.ndarray, axes: Optional[List[int]], op: str,
                keepdims: bool) -> np.ndarray:
    """
    Reduce an (H, W, C, k) array over the given tensor axes.

    `axes` are the non-batch axes of the (C, H, W) tensor, as returned by
    `_get_axes`, and are mapped onto the (H, W, C) layout. With keepdims
    the result stays (H', W', C', k). Without, the reduced axes leave the
    tensor, and the result is (n, k) with its rows in the row-major order of
    the remaining (C, H, W) axes, which is how the following layers read a
    flat set. The reduction is done with keepdims first, so the reduced axes
    have size 1 there and do not change that order.
    """
    chw_to_hwc = (2, 0, 1)
    hwc_axes = (0, 1, 2) if axes is None else tuple(chw_to_hwc[a] for a in axes)
    if hwc_axes:
        reduce_fn = np.mean if op == 'mean' else np.sum
        T = reduce_fn(T, axis=hwc_axes, keepdims=True)
    if keepdims:
        return T
    rows = T.shape[0] * T.shape[1] * T.shape[2]
    return T.transpose(2, 0, 1, 3).reshape(rows, T.shape[-1])


def _image_radius(magnitude: np.ndarray, weight: float, radius: np.ndarray,
                  axes: Optional[List[int]], op: str, keepdims: bool, k: int) -> np.ndarray:
    """The rounding radius of the reduction of an image set (module
    docstring), in the layout of the result.

    Args:
        magnitude: The term magnitude of the input, (H, W, C)
        weight: At least 1 + sum_j max|a_j| over the predicate variables
        radius: The rounding radius of the input, (H, W, C)
        axes, op, keepdims: The reduction, as `_reduce_hwc` takes it
        k: How many input entries each output entry gathers
    """
    def reduced_upward(x):
        # An upper bound of the exact sum (or mean) of the entries of x >= 0
        # that each output gathers: the float64 sum is within gamma_(k-1) of
        # it, which rounded_sum_error bounds from above.
        total = _reduce_hwc(x[..., np.newaxis], axes, 'sum', keepdims)[..., 0]
        total = _add_dir(total, rounded_sum_error(total, 0, k), 1.0)
        return _div_dir(total, float(k), 1.0) if op == 'mean' else total

    scale = reduced_upward(magnitude)
    spread = reduced_upward(radius) if np.any(radius) else None
    products = k if op == 'mean' and k > 1 else 0
    return radius_after_linear_map(scale, spread, k, products, weight)


def _own(a: np.ndarray, source: np.ndarray) -> np.ndarray:
    """`a` as a C-contiguous array that shares no memory with `source`."""
    if np.may_share_memory(a, source):
        return np.array(a, order='C')
    return np.ascontiguousarray(a)


def _check_finite(*arrays: np.ndarray) -> None:
    """Refuses a reduction whose float64 result overflowed."""
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("The reduction of the set has an entry that overflows")


def _check_image_shape(s: Union[ImageStar, ImageZono], node: NodeInputs) -> None:
    """Refuses a tracked input shape that is not the (1, C, H, W) tensor of
    the image set.

    Raises:
        UnsupportedError: a shape of another rank or with a batch other
            than 1, which an image set cannot stand for.
        ModelError: a shape (1, C, H, W) whose sizes are not the set's.
    """
    shape = _tracked_shape(node)
    if shape is None:
        return
    if len(shape) != 4 or shape[0] != 1:
        raise UnsupportedError(
            f"an image set stands for a (1, C, H, W) tensor; the tracked "
            f"shape of the input is {shape}")
    own = (1, s.num_channels, s.height, s.width)
    if shape != own:
        raise ModelError(
            f"the tracked shape {shape} of the input is not that of the "
            f"{type(s).__name__}, {own}")


def _reduce_image(layer, s: Union[ImageStar, ImageZono], node: NodeInputs):
    """The reduction of one image set."""
    _check_image_shape(s, node)
    axes = _get_axes(layer, rank=4)
    sizes = _image_reduced_sizes(s, axes)
    op = _get_reduce_op(layer, sizes)
    k = int(np.prod(sizes))
    keepdims = _get_keepdims(layer)
    if isinstance(s, ImageStar):
        return _reduce_imagestar(s, axes, op, keepdims, k)
    return _reduce_imagezono(s, axes, op, keepdims, k)


def _reduction_matrix(shape: Tuple[int, ...], axes: List[int], op: str) -> np.ndarray:
    """The matrix of the reduction of a tensor of `shape` over `axes` (all
    resolved, the batch axis included) on its row-major entries: entry
    (j, i) is 1 when input entry i goes into output entry j, divided by the
    count for a mean. keepdims does not change the order of the entries, so
    the one matrix serves both."""
    size = int(np.prod(shape))
    kept_shape = tuple(1 if i in axes else n for i, n in enumerate(shape))
    coords = list(np.indices(shape))
    for ax in axes:
        coords[ax] = np.zeros_like(coords[ax])
    out_pos = np.ravel_multi_index(coords, kept_shape).flatten()
    A = np.zeros((int(np.prod(kept_shape)), size), dtype=np.float64)
    A[out_pos, np.arange(size)] = 1.0
    if op == 'mean':
        A /= float(np.prod([shape[i] for i in axes]))
    return A


def _reduce_flat_set(layer, s: Union[Star, Zono, Box], node: NodeInputs, word: str):
    """The reduction of one flat Star, Zono or Box (module docstring)."""
    shape = _tracked_shape(node)
    if shape is None:
        raw = _raw_axes(layer)
        if raw:
            raise UnsupportedError(
                f"{word} over the axes {raw} of a flat {type(s).__name__} "
                f"needs the tensor shape of its input, and the rule was "
                f"given none")
        op = _get_reduce_op(layer)
        return _reduce_flat_box(s, op) if isinstance(s, Box) else _reduce_flat(s, op)
    if int(np.prod(shape)) != s.dim:
        raise ModelError(
            f"the tracked shape {shape} of the input has {int(np.prod(shape))} "
            f"entries, but the flat {type(s).__name__} has {s.dim}")
    axes = _tensor_axes(layer, len(shape))
    if axes is None:
        axes = list(range(len(shape)))
    op = _get_reduce_op(layer, [shape[a] for a in axes])
    if _word(layer) in _IDENTITY_ON_ONE_ELEMENT:
        return s
    return s.affine_map(_reduction_matrix(shape, axes, op))


def _reduce_sets(layer, sets: List, node: NodeInputs, word: str,
                 image_type: Optional[type], flat_type: type) -> List:
    """The reduction `word` of every set of the list, each an `image_type`
    or a `flat_type` (the Box rule has no image type)."""
    _check_word(layer, word)
    if _is_noop(layer):
        return list(sets)
    families = (flat_type,) if image_type is None else (flat_type, image_type)
    for s in sets:
        if not isinstance(s, families):
            raise TypeError(
                f"the {word} rule of {flat_type.__name__} sets takes "
                f"{' or '.join(f.__name__ for f in families)}, got {type(s).__name__}")
    return [_reduce_image(layer, s, node) if isinstance(s, (ImageStar, ImageZono))
            else _reduce_flat_set(layer, s, node, word) for s in sets]


# ---------------------------------------------------------------------------
# Star and ImageStar
# ---------------------------------------------------------------------------

def reduce_stars(layer, sets: List, node: NodeInputs, word: str) -> List:
    """The reduction `word` of every Star or ImageStar of the list."""
    return _reduce_sets(layer, sets, node, word, ImageStar, Star)


def _reduce_imagestar(star: ImageStar, axes: Optional[List[int]], op: str, keepdims: bool,
                      k: int) -> Union[ImageStar, Star]:
    """
    Apply reduce to an ImageStar.

    V is (H, W, C, nVar+1). ONNX axes (after batch removal) are in CHW order:
    0=C, 1=H, 2=W. With keepdims the result is an ImageStar; without, it is
    a flat Star in the (C, H, W) order of the remaining axes. Both keep the
    predicate system of the input.
    """
    if axes == [] and keepdims:
        return star
    V_out = _own(_reduce_hwc(star.V, axes, op, keepdims), star.V)
    _check_finite(V_out)
    magnitude, weight = star.to_star()._term_magnitude()
    radius = _image_radius(magnitude.reshape(star.V.shape[:3]), weight, star.rounding_radius,
                           axes, op, keepdims, k)
    if keepdims:
        return ImageStar._trusted(V_out, star.C, star.d, star.predicate_lb, star.predicate_ub,
                                  rounding_radius=radius)
    return Star._trusted(V_out, star.C, star.d, star.predicate_lb, star.predicate_ub,
                         rounding_radius=radius)


def _reduce_flat(s: Union[Star, Zono], op: str) -> Union[Star, Zono]:
    """The sum or the mean of every entry of a flat Star or Zono, through
    its affine map, which carries the radius."""
    if op == 'mean':
        W = np.ones((1, s.dim), dtype=np.float64) / s.dim
    else:
        W = np.ones((1, s.dim), dtype=np.float64)
    return s.affine_map(W)


# ---------------------------------------------------------------------------
# Zono and ImageZono
# ---------------------------------------------------------------------------

def reduce_zonos(layer, sets: List, node: NodeInputs, word: str) -> List:
    """The reduction `word` of every Zono or ImageZono of the list."""
    return _reduce_sets(layer, sets, node, word, ImageZono, Zono)


def _zono_term_magnitude(c: np.ndarray, V: np.ndarray) -> np.ndarray:
    """The term magnitude |c| + |V| 1 of a zonotope's entries, one row block
    at a time (the generators are not copied whole)."""
    n, n_gen = V.shape
    rows = max(1, _MAGNITUDE_BLOCK_ELEMS // max(1, n_gen))
    magnitude = np.empty(n)
    for start in range(0, n, rows):
        block = slice(start, start + rows)
        part = Zono._trusted(c[block], V[block], rounding_radius=np.zeros(c[block].shape[0]))
        magnitude[block] = part._term_magnitude()
    return magnitude


def _reduce_imagezono(zono: ImageZono, axes: Optional[List[int]], op: str, keepdims: bool,
                      k: int) -> Union[ImageZono, Zono]:
    """Apply reduce to an ImageZono (rows in HWC order). With keepdims the
    result is an ImageZono; without, it is a flat Zono in the (C, H, W)
    order of the remaining axes."""
    if axes == [] and keepdims:
        return zono
    h, w, c = zono.height, zono.width, zono.num_channels
    n_gen = zono.num_generators
    flat = zono.to_zono()

    # The center and the generators go through the same helper, so they are
    # reduced over the same axes and flattened in the same order
    c_out = _reduce_hwc(zono.center[..., np.newaxis], axes, op, keepdims)
    V_out = _reduce_hwc(zono.generators, axes, op, keepdims)
    _check_finite(c_out, V_out)
    magnitude = _zono_term_magnitude(flat.center, flat.generators).reshape(h, w, c)
    radius = _image_radius(magnitude, 1.0 + n_gen, zono.rounding_radius, axes, op, keepdims, k)

    if keepdims:
        h_out, w_out, c_ch_out = c_out.shape[:3]
        rows = h_out * w_out * c_ch_out
        return ImageZono._trusted(_own(c_out.reshape(rows, 1), flat.center),
                                  _own(V_out.reshape(rows, n_gen), flat.generators),
                                  h_out, w_out, c_ch_out, rounding_radius=radius)
    return Zono._trusted(_own(c_out, flat.center), _own(V_out, flat.generators),
                         rounding_radius=radius)


# ---------------------------------------------------------------------------
# Box
# ---------------------------------------------------------------------------

def reduce_boxes(layer, sets: List, node: NodeInputs, word: str) -> List:
    """The reduction `word` of every Box of the list."""
    return _reduce_sets(layer, sets, node, word, None, Box)


def _reduce_flat_box(box: Box, op: str) -> Box:
    """The sum or the mean of every entry of a Box, in interval arithmetic,
    rounded outward."""
    if op == 'mean':
        lb_out = np.mean(box.lb, axis=0, keepdims=True)
        ub_out = np.mean(box.ub, axis=0, keepdims=True)
    else:
        lb_out = np.sum(box.lb, axis=0, keepdims=True)
        ub_out = np.sum(box.ub, axis=0, keepdims=True)
    # Rounded outward: a sum of the nonzero entries (and one division
    # for the mean) over the magnitudes of the entries. Each direction is
    # charged for the endpoints it sums, so an infinite entry on one side
    # leaves the other bound finite, and a sum of exact zeros stays exact.
    reduce_abs = np.mean if op == 'mean' else np.sum

    def _mag_count(x):
        n = np.count_nonzero(x, axis=0, keepdims=True)
        count = n + ((op == 'mean') & (n > 0))
        return reduce_abs(np.abs(x), axis=0, keepdims=True), count

    lb_out = _widen_sum(lb_out, lb_out, *_mag_count(box.lb))[0]
    ub_out = _widen_sum(ub_out, ub_out, *_mag_count(box.ub))[1]
    return Box(lb_out, ub_out)
