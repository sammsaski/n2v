"""
What the rules of the graph layers share: the refusal of a set that is no
graph star, and the adjacency matrix of a node.
"""

from typing import List

import numpy as np

from n2v.errors import UnsupportedError
from n2v.reachability.rule import NodeInputs
from n2v.sets import GraphStar


def require_graph_stars(sets: List, rule: str) -> None:
    """Refuse a list with a set that is no GraphStar: a graph layer reads the
    nodes and the features of its sets.

    Raises:
        UnsupportedError: A set of the list is no GraphStar.
    """
    for position, s in enumerate(sets):
        if not isinstance(s, GraphStar):
            raise UnsupportedError(
                f"{rule} maps graph stars, and set {position} of the list is of type "
                f"{type(s).__name__}")


def adjacency_of(s: GraphStar, node: NodeInputs, rule: str) -> np.ndarray:
    """The adjacency matrix that a graph layer reads for the set `s`:
    node.constants['adjacency'] where the node gives one, else the adjacency
    of the set.

    Raises:
        ValueError: Neither the node nor the set gives an adjacency matrix,
            or it is not of the shape (num_nodes, num_nodes).
    """
    adjacency = node.constants.get('adjacency')
    if adjacency is None:
        adjacency = s.adjacency
    if adjacency is None:
        raise ValueError(
            f"{rule} needs an adjacency matrix A, given as NodeInputs(constants={{'adjacency': A}}) "
            f"or as GraphStar.from_bounds(lb, ub, adjacency=A)")
    adjacency = np.asarray(adjacency, dtype=np.float64)
    if adjacency.shape != (s.num_nodes, s.num_nodes):
        raise ValueError(
            f"{rule} needs an adjacency matrix of the shape ({s.num_nodes}, {s.num_nodes}), "
            f"got {adjacency.shape}")
    return adjacency
