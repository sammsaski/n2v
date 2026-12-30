"""
The order of the entries of a set, and the moves between two orders.

A flat set holds the entries of its tensor in row-major order. An image set
stands for the tensor (1, C, H, W) and stores its entries in (height, width,
channel) order. Every function here moves entries between these orders or
selects entries; none computes a number, so each result holds the exact image
over the predicate system of its input, every entry with the rounding radius
it had.
"""

from typing import List, Tuple, Union

import numpy as np

from n2v.sets import Box, ImplicitStar, Star, Zono
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono


def entry_count(input_set) -> int:
    """The number of entries of the tensor a set stands for."""
    if isinstance(input_set, (ImageStar, ImageZono)):
        return input_set.height * input_set.width * input_set.num_channels
    return int(input_set.dim)


def resolve_shape(shape: Tuple[int, ...], total_size: int) -> Tuple[int, ...]:
    """Resolve -1 in a shape tuple given total element count."""
    if -1 not in shape:
        return shape
    known = 1
    neg_idx = -1
    for i, s in enumerate(shape):
        if s == -1:
            neg_idx = i
        else:
            known *= s
    resolved = list(shape)
    resolved[neg_idx] = total_size // known
    return tuple(resolved)


def chw_to_hwc_rows(c: int, h: int, w: int) -> np.ndarray:
    """Row permutation taking CHW-flat ordering to HWC-flat ordering."""
    return np.transpose(
        np.arange(c * h * w).reshape(c, h, w), (1, 2, 0)).flatten()


def in_stored_order(s, constant: np.ndarray) -> np.ndarray:
    """
    One float64 value per entry of the set s, in the set's stored order, from
    a constant of one entry or of one value per entry in tensor order. The
    tensor order of an image set is (C, H, W) and its stored order is
    (H, W, C).

    Raises:
        NotImplementedError: A constant of another number of entries.
    """
    values = np.asarray(constant, dtype=np.float64).reshape(-1)
    if values.size == 1:
        return np.full(s.dim, values[0])
    if values.size != s.dim:
        raise NotImplementedError(
            f"a constant of {values.size} entries against a {type(s).__name__} of {s.dim} entries")
    if isinstance(s, (ImageStar, ImageZono)):
        return values.reshape(s.num_channels, s.height, s.width).transpose(1, 2, 0).reshape(-1)
    return values


def image_tensor_axis(axis: int, what: str) -> int:
    """The axis of the (1, C, H, W) tensor of an image set that an ONNX
    axis names, as 1, 2 or 3. The batch axis is refused."""
    if not -4 <= axis < 4:
        raise ValueError(f"{what}: axis {axis} of a tensor of 4 axes")
    axis = axis % 4
    if axis == 0:
        raise NotImplementedError(f"{what}: the batch axis of an image set")
    return axis


def image_index_tensor(s: Union[ImageStar, ImageZono]) -> np.ndarray:
    """The (1, C, H, W) tensor that holds, at each entry, the position of
    that entry in the stored (H, W, C) order of the image set."""
    h, w, c = s.height, s.width, s.num_channels
    return np.arange(h * w * c).reshape(h, w, c).transpose(2, 0, 1)[None]


def image_from_index_tensor(s: Union[ImageStar, ImageZono], index: np.ndarray,
                             what: str) -> Union[ImageStar, ImageZono]:
    """The image set of the tensor whose entries are the entries of ``s``
    that `index` names (positions in the stored order of ``s``, as
    image_index_tensor gives them): an exact selection over the same
    variables, each entry with its rounding radius."""
    if index.ndim != 4 or index.shape[0] != 1:
        raise NotImplementedError(
            f"{what}: the result of shape {tuple(index.shape)} is not one image")
    if index.size == 0:
        raise NotImplementedError(f"{what}: the result has no entries")
    _, c, h, w = index.shape
    rows = index[0].transpose(1, 2, 0).reshape(-1)
    radius = s.rounding_radius.reshape(-1)[rows].reshape(h, w, c)
    if isinstance(s, ImageStar):
        V = np.ascontiguousarray(
            s.V.reshape(-1, s.V.shape[-1])[rows].reshape(h, w, c, -1))
        return ImageStar._trusted(V, s.C, s.d, s.predicate_lb, s.predicate_ub,
                                  rounding_radius=radius)
    flat = s.to_zono()
    return ImageZono._trusted(flat.center[rows], flat.generators[rows], h, w, c,
                              rounding_radius=radius)


def reshape_image_star(star: 'ImageStar', spatial_shape: Tuple[int, ...]) -> Union['Star', 'ImageStar']:
    """
    Reshape ImageStar. ONNX target is in CHW format.

    If result is flat (1D), return plain Star.
    If result is spatial (3D like C,H,W), return ImageStar.
    """
    V = star.V  # (H, W, C, nVar+1)
    h, w, c, n_cols = V.shape
    total = h * w * c

    resolved = resolve_shape(spatial_shape, total)

    # Transpose V from HWC to CHW for ONNX compatibility
    V_chw = np.transpose(V, (2, 0, 1, 3))  # (C, H, W, nVar+1)
    V_flat = V_chw.reshape(total, n_cols)   # (C*H*W, nVar+1)
    # A reshape moves entries: each keeps its rounding radius, and the set
    # keeps its predicate system.
    radius = np.transpose(star.rounding_radius, (2, 0, 1)).reshape(-1)

    if len(resolved) == 1 or (len(resolved) == 1 and resolved[0] == total):
        # Flat output -> plain Star
        return Star._trusted(V_flat, star.C, star.d, star.predicate_lb, star.predicate_ub,
                             rounding_radius=radius)

    if len(resolved) == 3:
        # 3D output (C, H', W') -> ImageStar
        c_out, h_out, w_out = resolved
        V_chw_new = V_flat.reshape(c_out, h_out, w_out, n_cols)
        V_hwc = np.ascontiguousarray(
            np.transpose(V_chw_new, (1, 2, 0, 3)))  # (H', W', C, nVar+1)
        return ImageStar._trusted(
            V_hwc, star.C, star.d, star.predicate_lb, star.predicate_ub,
            rounding_radius=np.ascontiguousarray(
                radius.reshape(c_out, h_out, w_out).transpose(1, 2, 0)))

    # Default: flatten
    return Star._trusted(V_flat, star.C, star.d, star.predicate_lb, star.predicate_ub,
                         rounding_radius=radius)


def reshape_image_zono(zono: 'ImageZono', spatial_shape: Tuple[int, ...]) -> Union['Zono', 'ImageZono']:
    """Reshape ImageZono. Returns plain Zono if flattened."""
    h, w, c_ch = zono.height, zono.width, zono.num_channels
    n_gen = zono.num_generators
    total = h * w * c_ch

    resolved = resolve_shape(spatial_shape, total)

    # The center and the generators as images, then CHW
    c_img = zono.center
    V_img = zono.generators

    c_chw = np.transpose(c_img, (2, 0, 1))       # (C, H, W)
    V_chw = np.transpose(V_img, (2, 0, 1, 3))     # (C, H, W, n_gen)
    # Each entry keeps its rounding radius.
    radius = np.transpose(zono.rounding_radius, (2, 0, 1)).reshape(-1)

    c_flat = c_chw.reshape(-1, 1)
    V_flat = V_chw.reshape(-1, n_gen)

    if len(resolved) == 3:
        c_out, h_out, w_out = resolved
        c_new = c_flat.reshape(c_out, h_out, w_out).transpose(1, 2, 0).reshape(-1, 1)
        V_new = V_flat.reshape(c_out, h_out, w_out, n_gen).transpose(1, 2, 0, 3).reshape(-1, n_gen)
        return ImageZono._trusted(
            c_new, V_new, h_out, w_out, c_out,
            rounding_radius=np.ascontiguousarray(
                radius.reshape(c_out, h_out, w_out).transpose(1, 2, 0)))

    # Flat output
    return Zono._trusted(c_flat, V_flat, rounding_radius=radius)


def reshape_flat_star(star: 'Star', spatial_shape: Tuple[int, ...],
                  force_flat: bool = False) -> Union['Star', 'ImageStar']:
    """Reshape plain Star.

    Flat-Star rows are in ONNX (CHW-flattened) order — the invariant
    established by :func:`reshape_image_star`'s flatten branch. A 3-D
    target ``(C, H, W)`` therefore produces an ImageStar by the exact
    inverse permutation (CHW -> internal HWC storage). A reshape is a
    bijection on tensor entries, so permuting V's rows is exact:
    ``x = c + V·a`` implies ``reshape(x) = reshape(c) + reshape(V)·a``;
    constraints are untouched.

    1-D targets are the identity on a flat vector (no-op). 2-D targets
    are reinterpretation-only and stay a validated no-op (no spatial
    consumer exists for 2-D star layouts).

    ``force_flat`` keeps the set flat even for a 3-D target. This is for
    non-image reshapes such as the transformer head-split
    ``(tokens, heads, dim_head)``, which must NOT be reinterpreted as a
    ``(C, H, W)`` image (the CHW->HWC permutation would corrupt the layout
    for the downstream attention matmuls). The caller sets it when the
    reshape does not feed a spatial (conv/pool) consumer; a reshape preserves
    ONNX row-major order, so staying flat is exact.
    """
    total = star.dim
    resolved = resolve_shape(spatial_shape, total)
    product = 1
    for s in resolved:
        product *= s
    if product != total:
        raise ValueError(
            f"Cannot reshape Star of dim {total} to shape {resolved}"
        )

    if len(resolved) == 3 and not force_flat:
        c_out, h_out, w_out = resolved
        n_cols = star.V.shape[1]
        V_chw = star.V.reshape(c_out, h_out, w_out, n_cols)
        V_hwc = np.ascontiguousarray(
            np.transpose(V_chw, (1, 2, 0, 3)))  # (H, W, C, nVar+1)
        return ImageStar._trusted(
            V_hwc, star.C, star.d, star.predicate_lb, star.predicate_ub,
            rounding_radius=np.ascontiguousarray(
                star.rounding_radius.reshape(c_out, h_out, w_out).transpose(1, 2, 0)))

    return star


def reshape_flat_zono(zono: 'Zono', spatial_shape: Tuple[int, ...],
                  force_flat: bool = False) -> Union['Zono', 'ImageZono']:
    """Reshape plain Zono. Same convention and exactness argument as
    :func:`reshape_flat_star`; ImageZono stores flat HWC-ordered arrays.
    ``force_flat`` keeps a 3-D target flat (non-image reshape, e.g. the
    transformer head-split)."""
    total = zono.dim
    resolved = resolve_shape(spatial_shape, total)
    product = 1
    for s in resolved:
        product *= s
    if product != total:
        raise ValueError(
            f"Cannot reshape Zono of dim {total} to shape {resolved}"
        )

    if len(resolved) == 3 and not force_flat:
        c_out, h_out, w_out = resolved
        perm = chw_to_hwc_rows(c_out, h_out, w_out)
        return ImageZono._trusted(
            zono.center[perm], zono.generators[perm, :], h_out, w_out, c_out,
            rounding_radius=zono.rounding_radius[perm].reshape(h_out, w_out, c_out))

    return zono


def reshape_box(box: 'Box', spatial_shape: Tuple[int, ...]) -> 'Box':
    """Reshape Box — already flat, validate dims."""
    total = box.dim
    resolved = resolve_shape(spatial_shape, total)
    product = 1
    for s in resolved:
        product *= s
    if product != total:
        raise ValueError(
            f"Cannot reshape Box of dim {total} to shape {resolved}"
        )
    return box


def select_entries(input_sets: List, rows: np.ndarray, expected_size: int) -> List:
    """
    The sets with their entries selected by an index array (rows may repeat
    an entry). A selection copies numbers, so each set keeps its predicate
    system, and each entry keeps the rounding radius it had.

    Raises:
        ValueError: A set whose number of entries is not expected_size: the
            tracked shape is not that of this set.
        NotImplementedError: A set type with no selection.
    """
    output = []
    for s in input_sets:
        if isinstance(s, ImageStar):
            s = reshape_image_star(s, (s.height * s.width * s.num_channels,))
        if isinstance(s, ImageZono):
            s = reshape_image_zono(s, (s.height * s.width * s.num_channels,))
        dim = s.dim
        if dim != expected_size:
            raise ValueError(
                f"shape metadata says {expected_size} elements but the set "
                f"has dim {dim} — refusing to apply index selection"
            )
        if isinstance(s, Star):
            output.append(Star._trusted(
                s.V[rows, :], s.C, s.d, s.predicate_lb, s.predicate_ub,
                rounding_radius=s.rounding_radius[rows]))
        elif isinstance(s, Zono):
            output.append(Zono._trusted(s.center[rows], s.generators[rows, :],
                                        rounding_radius=s.rounding_radius[rows]))
        elif isinstance(s, Box):
            output.append(Box(s.lb[rows, :], s.ub[rows, :]))
        elif isinstance(s, ImplicitStar):
            output.append(s.selected(rows))
        else:
            raise NotImplementedError(
                f"index selection not supported for {type(s).__name__}")
    return output
