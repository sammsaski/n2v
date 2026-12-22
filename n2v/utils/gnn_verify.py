"""
Output properties of a graph network, decided over its output sets.

The output sets of GraphNeuralNetwork.reach are GraphStars over a
(num_nodes, F_out) node feature matrix. A property is written over the flat
output, entry node * F_out + feature, in the row-major order of
GraphStar.to_star, and decided by verify_specification: UNSAT where every
set misses the unsafe set, UNKNOWN otherwise.

The usual property is an output box: every output of the selected nodes
stays in [lb, ub].
"""

from typing import List, Optional, Sequence, Union, TYPE_CHECKING

import numpy as np

from n2v.results import ReachResult
from n2v.sets.halfspace import HalfSpace

if TYPE_CHECKING:  # avoid a circular import at module load (n2v.sets -> n2v.utils)
    from n2v.sets import GraphStar


def graph_output_index(node: int, feature: int, F: int) -> int:
    """Flattened row-major index of output[node, feature] (matches to_star)."""
    return node * F + feature


def box_violation_halfspaces(
    N: int,
    F: int,
    lb: np.ndarray,
    ub: np.ndarray,
    target_nodes: Optional[Sequence[int]] = None,
) -> List[HalfSpace]:
    """
    The unsafe set of an output box over the selected nodes, as half-spaces
    over the flat output (graph_output_index).

    An output leaves the box where one entry of a selected node lies
    strictly below its lower bound or strictly above its upper bound. Each
    such side is one half-space of one strict row: out[idx] < lb[node, f],
    or -out[idx] < -ub[node, f]. An output on the side of the box is safe,
    and a side that is infinite cannot be left and gets no half-space. The
    list, read as one group (an output in one of the half-spaces is unsafe),
    is the unsafe set that verify_graph_output and check_witness take.

    Args:
        N: The number of output nodes.
        F: The number of output features of a node.
        lb: The lower bounds of the outputs, (N, F).
        ub: The upper bounds of the outputs, (N, F).
        target_nodes: The selected nodes; None selects every node.

    Returns:
        The half-spaces over the N * F flat outputs, in the order of the
        nodes and of the features, the lower side first.

    Raises:
        ValueError: lb or ub is not of the shape (N, F).
    """
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    for name, bound in (("lb", lb), ("ub", ub)):
        if bound.shape != (N, F):
            raise ValueError(f"{name} must have the shape ({N}, {F}) of the output, got {bound.shape}")
    nodes = range(N) if target_nodes is None else target_nodes
    dim = N * F

    halfspaces: List[HalfSpace] = []
    for n in nodes:
        for f in range(F):
            idx = graph_output_index(n, f, F)
            e = np.zeros((1, dim))
            e[0, idx] = 1.0
            # out[idx] < lb  (below the lower bound)
            if lb[n, f] != -np.inf:
                halfspaces.append(HalfSpace(e, np.array([lb[n, f]]), strict=[True]))
            # out[idx] > ub  ->  -out[idx] < -ub  (above the upper bound)
            if ub[n, f] != np.inf:
                halfspaces.append(HalfSpace(-e, np.array([-ub[n, f]]), strict=[True]))
    return halfspaces


def verify_graph_output(
    reach_sets: Sequence["GraphStar"],
    property: Union[HalfSpace, List[HalfSpace], dict, List[dict]],
) -> str:
    """
    The verdict of a property over the output sets of a graph network, as
    verify_specification gives it.

    Args:
        reach_sets: The output GraphStars: what GraphNeuralNetwork.reach
            returned, or a list of GraphStars.
        property: The unsafe set over the flat output, in one of the shapes
            of n2v.specs.types: a HalfSpace, a list of HalfSpaces (one
            group: an output in one of them is unsafe), or dicts with 'Hg'.

    Returns:
        'UNSAT' where every set misses the unsafe set, so that no output of
        the sets is unsafe, and 'UNKNOWN' otherwise. An empty result of
        GraphNeuralNetwork.reach states that the input set has no point and
        is answered 'UNSAT'.

    Raises:
        TypeError: A set is no GraphStar.
        ValueError: reach_sets is a bare empty list, or the property names no
            unsafe set or is over another number of outputs than the sets.
    """
    # n2v.sets and verify_specification import n2v.utils, whose package init imports this module.
    from n2v.sets import GraphStar
    from n2v.utils.verify_specification import verify_specification

    if not all(isinstance(s, GraphStar) for s in reach_sets):
        raise TypeError("verify_graph_output expects a sequence of GraphStars")
    return verify_specification(reach_sets, property).verdict


def verify_node_bounds(
    reach_sets: Sequence["GraphStar"],
    lb: np.ndarray,
    ub: np.ndarray,
    target_nodes: Optional[Sequence[int]] = None,
) -> str:
    """
    The verdict of an output box over the output sets of a graph network:
    whether every output of the selected nodes stays in [lb, ub].

    The unsafe set is that of box_violation_halfspaces: an output entry of a
    selected node strictly below its lower bound or strictly above its
    upper bound.

    Args:
        reach_sets: The output GraphStars: what GraphNeuralNetwork.reach
            returned, or a list of GraphStars. The shape of the output,
            (N, F), is read from the first set.
        lb: The lower bounds of the outputs, (N, F); -inf where an output
            has no lower bound.
        ub: The upper bounds, (N, F); inf where an output has no upper bound.
        target_nodes: The selected nodes; None selects every node.

    Returns:
        'UNSAT' where every set is proven to stay in the box on the selected
        nodes (verify_graph_output), 'UNKNOWN' otherwise. A box with no
        finite side on the selected nodes cannot be left, and an empty
        result of GraphNeuralNetwork.reach states that the input set has no
        point: both are answered 'UNSAT'.

    Raises:
        ValueError: reach_sets is a bare empty list, or lb or ub is not of
            the shape (N, F).
    """
    if len(reach_sets) == 0:
        if isinstance(reach_sets, ReachResult):
            return "UNSAT"
        raise ValueError("reach_sets is an empty list, pass what GraphNeuralNetwork.reach returned")
    N, F = reach_sets[0].num_nodes, reach_sets[0].num_features
    hs = box_violation_halfspaces(N, F, lb, ub, target_nodes)
    if not hs:
        return "UNSAT"
    return verify_graph_output(reach_sets, hs)
