"""
The predicate systems of two or more stars, compared and joined.

A node that reads the sets of two nodes (a sum, a product, a concatenation)
needs both operands over one vector of predicate variables. Two stars on one
predicate system share their variables. Two stars on different systems are
put side by side, each on its own variables, which holds every pair of points
and drops what ties the operands together.
"""

from typing import List, Optional, Tuple

import numpy as np

from n2v.sets import Star
from n2v.sets.image_star import ImageStar
from n2v.utils.predicate_cone import stack_blocks


def same_predicate_system(sa, sb) -> bool:
    """Do two stars constrain the IDENTICAL predicate vector?

    True only when predicate counts, constraint systems (C, d), and
    predicate bounds all match exactly — e.g. two branches that applied
    only affine layers to a common ancestor. Predicate COUNT alone is
    not sufficient: two branches can each append one ReLU-relaxation
    predicate (same nVar) with different constraints, and sharing those
    would be unsound.

    Equal systems are read as the same predicate variables. Equal rows
    and bounds alone do not make that true: two different ops can append
    variables with the same rows and bounds for different functions (e.g.
    a box-only Sin and Cos variable). The graph reach makes it hold by
    giving each node's new variables a tag of their own
    (:func:`_tag_new_predicates`), and ops that re-encode their output
    from bounds use ``Star.fresh_from_bounds``, so equal systems come from
    the same node.
    """
    if sa.num_generators != sb.num_generators:
        return False
    Ca = np.asarray(sa.C, dtype=np.float64)
    Cb = np.asarray(sb.C, dtype=np.float64)
    if Ca.shape != Cb.shape or not np.array_equal(Ca, Cb):
        return False
    da = np.asarray(sa.d, dtype=np.float64)
    db = np.asarray(sb.d, dtype=np.float64)
    if da.shape != db.shape or not np.array_equal(da, db):
        return False
    for pa, pb in ((sa.predicate_lb, sb.predicate_lb),
                   (sa.predicate_ub, sb.predicate_ub)):
        if (pa is None) != (pb is None):
            return False
        if pa is not None and not np.array_equal(
                np.asarray(pa, dtype=np.float64),
                np.asarray(pb, dtype=np.float64)):
            return False
    return True


def block_system(stars: List) -> Tuple[
        np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """The predicate system over the variables of every star in turn,
    [alpha_1; alpha_2; ...]: each star's rows on its own variables with their
    right-hand sides, and each star's predicate box (cf. Tran et al., HSCC
    2023, Prop. 2.8; NNV Star.MinkowskiSum).

    A star without variables keeps its rows (0 <= d). A missing side of a
    predicate box is -inf or +inf on its own; the joint box is None only
    when no star has one.

    Returns:
        (C, d, predicate_lb, predicate_ub)

    Raises:
        NotImplementedError: a set of the list is not a Star or an ImageStar.
    """
    for s in stars:
        if not isinstance(s, (Star, ImageStar)):
            raise NotImplementedError(
                f"a {type(s).__name__} has no predicate system to join with a star's")
    sizes = [int(s.num_generators) for s in stars]
    n = sum(sizes)
    C_blocks, d_blocks, lb_parts, ub_parts, blocks = [], [], [], [], []
    offset = 0
    for s, size in zip(stars, sizes):
        d_s = np.asarray(s.d, dtype=np.float64).reshape(-1, 1)
        if d_s.shape[0]:
            block = np.zeros((d_s.shape[0], n))
            block[:, offset:offset + size] = np.asarray(
                s.C, dtype=np.float64).reshape(d_s.shape[0], size)
            C_blocks.append(block)
            blocks.append((s.C, offset))
            d_blocks.append(d_s)
        lb_parts.append(np.full((size, 1), -np.inf) if s.predicate_lb is None
                        else np.asarray(s.predicate_lb, dtype=np.float64).reshape(-1, 1))
        ub_parts.append(np.full((size, 1), np.inf) if s.predicate_ub is None
                        else np.asarray(s.predicate_ub, dtype=np.float64).reshape(-1, 1))
        offset += size
    C = stack_blocks(np.vstack(C_blocks), blocks) if C_blocks else np.zeros((0, n))
    d = np.vstack(d_blocks) if d_blocks else np.zeros((0, 1))
    if all(s.predicate_lb is None and s.predicate_ub is None for s in stars):
        return C, d, None, None
    return C, d, np.vstack(lb_parts), np.vstack(ub_parts)


def join_star_systems(sets: List) -> Tuple[
        List[np.ndarray], np.ndarray, np.ndarray,
        Optional[np.ndarray], Optional[np.ndarray]]:
    """Map a list of Stars/ImageStars onto one joint predicate system.

    Sets whose predicate systems are identical
    (:func:`same_predicate_system`) share variables — exact. Distinct
    systems are composed block-diagonally — sound, over-approximate
    (cross-branch correlation dropped). Zero-padding to a common width
    instead would silently identify UNRELATED predicate variables and
    can under-approximate.

    Returns (V_list, C, d, pred_lb, pred_ub) where V_list[i] is
    sets[i]'s basis flattened to 2-D and re-expressed over the joint
    predicate vector [alpha_g1; alpha_g2; ...].
    """
    group_reps = []
    assign = []
    for s in sets:
        for gi, rep in enumerate(group_reps):
            if same_predicate_system(rep, s):
                assign.append(gi)
                break
        else:
            assign.append(len(group_reps))
            group_reps.append(s)

    joint_C, joint_d, pred_lb, pred_ub = block_system(group_reps)
    sizes = [int(rep.num_generators) for rep in group_reps]
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    n = int(sum(sizes))

    V_list = []
    for s, gi in zip(sets, assign):
        V_flat = s.V.reshape(-1, s.V.shape[-1])
        V = np.zeros((V_flat.shape[0], n + 1))
        V[:, 0] = V_flat[:, 0]
        off = offsets[gi]
        V[:, 1 + off:1 + off + s.num_generators] = V_flat[:, 1:]
        V_list.append(V)
    return V_list, joint_C, joint_d, pred_lb, pred_ub
