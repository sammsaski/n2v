"""
The rule of the global add pool of a graph (GlobalAddPool), and its forward
function.

The pool maps the node features X, (N, F), to their sum over the nodes,
(1, F). The sum is linear in X, so the image of a graph star is exact in
real arithmetic: a graph star of one node over the predicate system of the
input.

Translated from AddPoolLayer.m of NNV's MATLAB GNN implementation.
"""

from typing import List

import numpy as np

from n2v.nn.layer_ops._graph import require_graph_stars
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import GraphStar
from n2v.utils.gnn_loader import GlobalAddPoolSpec


def sum_pool_evaluate(X: np.ndarray) -> np.ndarray:
    """Forward pass: g = sum(X, axis=0), shape (1, F)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D (N, F), got shape {X.shape}")
    return X.sum(axis=0, keepdims=True)


def global_add_pool_star_exact(
    layer: GlobalAddPoolSpec,
    sets: List[GraphStar],
    node: NodeInputs,
    options: RuleOptions,
) -> List[GraphStar]:
    """
    The image of each graph star under the global add pool, exact in real
    arithmetic.

    The sum over the nodes is the map X -> 1 X by a row of N ones
    (GraphStar.affine_map_left): the center and every generator are summed
    over the nodes, over the predicate system of the input set.

    Sound in floating point: the map is an operation of the graph star,
    which adds the bound of its own float64 rounding (a sum of N terms that
    are not products) to the rounding radius and carries the radius of its
    input.

    Args:
        layer: The GlobalAddPoolSpec. Not read.
        sets: Graph stars, (N, F).
        node: Not read.
        options: Not read.

    Returns:
        One graph star of shape (1, F) per input set, in order. Only a set
        of one node keeps its graph data.

    Raises:
        UnsupportedError: A set is no GraphStar.
        ValueError: An entry of a sum overflows.
    """
    require_graph_stars(sets, "global_add_pool_star_exact")
    return [s.affine_map_left(np.ones((1, s.num_nodes))) for s in sets]
