"""
The predicate systems of two or more stars, compared and joined.

A node that reads the sets of two nodes (a sum, a product, a concatenation)
needs both operands over one vector of predicate variables. Two stars on one
predicate system share their variables. So do a star and a star computed from
it, whose system starts with that of the first, and two stars computed from
one star by different nodes, whose systems start with the same variables
(shared_system). Any other two stars are put side by side, each on its own
variables, which holds every pair of points and drops what ties the operands
together.
"""

from typing import List, Optional, Tuple

import numpy as np

from n2v.sets import Star
from n2v.sets.image_star import ImageStar
from n2v.sets.star import is_predicate_tag
from n2v.utils.predicate_cone import stack_after_start, stack_blocks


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


def _system_arrays(s: Star) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(C, d, lb, ub) of the shapes (m, n), (m,), (n,), (n,), with infinite
    ends for a missing side of the predicate box."""
    n = int(s.num_generators)
    d = np.asarray(s.d, dtype=np.float64).reshape(-1)
    ends = [np.full(n, fill) if end is None else np.asarray(end, dtype=np.float64).reshape(-1)
            for end, fill in ((s.predicate_lb, -np.inf), (s.predicate_ub, np.inf))]
    return np.asarray(s.C, dtype=np.float64).reshape(d.size, n), d, ends[0], ends[1]


def _starts_with(long: Tuple[np.ndarray, ...], short: Tuple[np.ndarray, ...]) -> bool:
    """Are the first rows and variables of one system the whole other one?
    The later variables must not enter those rows. A system without rows is
    no such start: only its box would identify it, and boxes of new variables
    often agree (compare n2v.nn.reach._lineage_groups)."""
    (C, d, lb, ub), (C0, d0, lb0, ub0) = long, short
    m, n = C0.shape
    return (0 < m <= d.size and n <= lb.size
            and np.array_equal(lb[:n], lb0) and np.array_equal(ub[:n], ub0)
            and np.array_equal(d[:m], d0) and np.array_equal(C[:m, :n], C0)
            and not np.any(C[:m, n:]))


def _shared_start(a: Tuple[np.ndarray, ...], b: Tuple[np.ndarray, ...]) -> int:
    """The number of leading variables that two systems share, 0 for none.

    They share the first k where variable k is the same tag in both and the
    two systems on the first k variables alone, their box and every row
    without a later variable, are identical. A tag marks the end of the
    variables that one node of the graph introduced
    (n2v.nn.reach._tag_new_predicates), so these are two identical systems
    from one node, which same_predicate_system reads as the same variables."""
    (Ca, da, la, ua), (Cb, db, lb, ub) = a, b
    n = min(la.size, lb.size)
    differ = np.flatnonzero((la[:n] != lb[:n]) | (ua[:n] != ub[:n]))
    n = int(differ[0]) if differ.size else n
    tags = [i for i in np.flatnonzero((la[:n] == 0.0) & (ua[:n] >= 1.0) & (ua[:n] < 2.0))
            if is_predicate_tag(float(ua[i]))]
    for k in reversed([int(i) + 1 for i in tags]):
        rows_a, rows_b = ~np.any(Ca[:, k:], axis=1), ~np.any(Cb[:, k:], axis=1)
        if np.array_equal(Ca[rows_a, :k], Cb[rows_b, :k]) and np.array_equal(da[rows_a], db[rows_b]):
            return k
    return 0


def _on(star: Star, V: np.ndarray, system: Tuple) -> Star:
    return Star._trusted(V, *system, rounding_radius=star.rounding_radius)


def shared_system(sa: Star, sb: Star) -> Optional[Tuple[Star, Star]]:
    """The two stars over one predicate system that keeps every variable
    they share once, or None where they share none.

    - Identical systems (same_predicate_system): the stars as they are.
    - The whole system of one star starts that of the other: a star and a
      star computed from it, which appended variables and rows. Both are read
      over the longer system. A residual connection x + f(x) is of this kind.
    - Both systems start with the same tagged variables (_shared_start): two
      stars computed from one star by different nodes. The joint system holds
      the shared variables, the other variables of sa, those of sb, and every
      row of both once.

    An input gives values to the variables of both stars that satisfy every
    row of both, and the shared variables have one value, so the pair of its
    two images is held.

    As with same_predicate_system, variables are identified by their system
    alone. In a graph reach that is right, because every node that adds
    variables marks them with a tag. Two stars of two separate reaches carry
    no such mark: if they start from equal input sets, they are read as two
    images of ONE input. A caller who means two inputs has to give one of
    them variables of its own (Star.fresh_from_bounds). The tags of another
    process are not recognized (is_predicate_tag), so two stars from worker
    processes can fall back to the side-by-side system, which is sound.
    """
    if same_predicate_system(sa, sb):
        return sa, sb
    a, b = _system_arrays(sa), _system_arrays(sb)
    n1, n2 = sa.num_generators, sb.num_generators
    if _starts_with(b, a):
        host = (sb.C, sb.d, sb.predicate_lb, sb.predicate_ub)
        return _on(sa, np.hstack([sa.V, np.zeros((sa.dim, n2 - n1))]), host), sb
    if _starts_with(a, b):
        host = (sa.C, sa.d, sa.predicate_lb, sa.predicate_ub)
        return sa, _on(sb, np.hstack([sb.V, np.zeros((sb.dim, n1 - n2))]), host)
    k = _shared_start(a, b)
    if k == 0:
        return None
    (Ca, da, la, ua), (Cb, db, lb, ub) = a, b
    own = np.any(Cb[:, k:], axis=1)         # the other rows of sb are rows of sa
    C = np.vstack([np.hstack([Ca, np.zeros((da.size, n2 - k))]),
                   np.hstack([Cb[own, :k], np.zeros((np.count_nonzero(own), n1 - k)), Cb[own, k:]])])
    C = stack_after_start(C, sa.C, sb.C, own, k)
    joint = (C, np.concatenate([da, db[own]]).reshape(-1, 1),
             np.concatenate([la, lb[k:]]).reshape(-1, 1), np.concatenate([ua, ub[k:]]).reshape(-1, 1))
    return (_on(sa, np.hstack([sa.V, np.zeros((sa.dim, n2 - k))]), joint),
            _on(sb, np.hstack([sb.V[:, :1 + k], np.zeros((sb.dim, n1 - k)), sb.V[:, 1 + k:]]), joint))


def over_one_system(sa: Star, sb: Star) -> Tuple[Star, Star]:
    """The two stars over one predicate system: shared_system, or the two
    systems side by side (block_system), which holds every pair of points of
    the two stars."""
    shared = shared_system(sa, sb)
    if shared is not None:
        return shared
    joint = block_system([sa, sb])
    n1, n2 = sa.num_generators, sb.num_generators
    return (_on(sa, np.hstack([sa.V, np.zeros((sa.dim, n2))]), joint),
            _on(sb, np.hstack([sb.V[:, :1], np.zeros((sb.dim, n1)), sb.V[:, 1:]]), joint))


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
