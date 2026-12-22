"""
The rule of a GraphSAGE convolution layer (SAGEConv), and its forward
function.

A SAGEConv layer maps the node features X, (N, F_in), to
Y = X W_node + (A X) W_edge + b, with A the aggregation matrix of the graph
(the binary adjacency for a sum over the neighbors) and the bias b added to
every node. For a fixed graph the self term and the neighbor term are linear
in X, so the image of a graph star is exact in real arithmetic: the sum of
the two terms, which share the predicate variables of the set.

Translated from SAGEConvLayer.m of NNV's MATLAB GNN implementation.
"""

from typing import List, Optional, Sequence

import numpy as np

from n2v.nn.layer_ops._graph import adjacency_of, require_graph_stars
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import GraphStar
from n2v.utils.gnn_loader import SAGELayerSpec


def sage_evaluate(
    X: np.ndarray,
    A: np.ndarray,
    W_node: np.ndarray,
    W_edge: np.ndarray,
    b: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Forward pass for a single SAGEConv layer.

    Mirrors SAGEConvLayer.evaluate from the MATLAB GNNV implementation.

    Args:
        X: Node features (N, F_in).
        A: Binary adjacency (N, N), already oriented for ``A @ X`` aggregation.
        W_node: Self (root) weight matrix (F_in, F_out).
        W_edge: Neighbor weight matrix (F_in, F_out).
        b: Optional bias (F_out,) or (F_out, 1).

    Returns:
        Output node features (N, F_out).
    """
    X = np.asarray(X, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    W_node = np.asarray(W_node, dtype=np.float64)
    W_edge = np.asarray(W_edge, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(f"X must be 2D (N, F); got shape {X.shape}")
    if A.shape[0] != A.shape[1] or A.shape[0] != X.shape[0]:
        raise ValueError(f"A shape {A.shape} incompatible with X {X.shape}")
    if W_node.shape != W_edge.shape:
        raise ValueError(
            f"W_node {W_node.shape} and W_edge {W_edge.shape} must match"
        )
    if W_node.shape[0] != X.shape[1]:
        raise ValueError(f"W shape {W_node.shape} incompatible with F_in={X.shape[1]}")

    Y = X @ W_node + (A @ X) @ W_edge
    if b is not None:
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if b.shape[0] != W_node.shape[1]:
            raise ValueError(f"Bias size {b.shape[0]} != output features {W_node.shape[1]}")
        Y = Y + b[np.newaxis, :]
    return Y


def sage_star_exact(
    layer: SAGELayerSpec,
    sets: List[GraphStar],
    node: NodeInputs,
    options: RuleOptions,
) -> List[GraphStar]:
    """
    The image of each graph star under a SAGEConv layer, exact in real
    arithmetic.

    The self term X W_node + b (GraphStar.affine_map_right) and the neighbor
    term (A X) W_edge (GraphStar.affine_map_left, then affine_map_right) are
    images of the set over its own predicate variables, and the result is
    their sum at equal predicate values (GraphStar.add_set). The predicate
    system is that of the input set, and so is the graph data.

    Sound in floating point: the maps and the sum are operations of the
    graph star, and each adds the bound of its own float64 rounding to the
    rounding radius and carries the radii of its inputs. Nothing is
    computed between them.

    Args:
        layer: The SAGELayerSpec: the self weights W_node and the neighbor
            weights W_edge, each (F_in, F_out), and the bias b, F_out
            entries or None.
        sets: Graph stars of F_in features.
        node: constants['adjacency'] is the aggregation matrix A, (N, N),
            where the node gives one; otherwise the adjacency of each set is
            read.
        options: Not read.

    Returns:
        One graph star of F_out features per input set, in order.

    Raises:
        UnsupportedError: A set is no GraphStar.
        ValueError: Neither the node nor a set gives an adjacency matrix, a
            shape does not fit, a weight is not finite, or an entry of the
            image overflows.
    """
    require_graph_stars(sets, "sage_star_exact")
    images = []
    for s in sets:
        self_term = s.affine_map_right(layer.W_node, layer.b)
        neighbor_term = s.affine_map_left(adjacency_of(s, node, "sage_star_exact")).affine_map_right(
            layer.W_edge)
        images.append(self_term.add_set(neighbor_term))
    return images


def sage_stack_evaluate(
    X: np.ndarray,
    A: np.ndarray,
    layers: Sequence,
    has_relu: bool = True,
) -> np.ndarray:
    """Forward pass through a stack of SAGEConv(+ReLU) layers.

    Args:
        X: Node features (N, F_in).
        A: Binary adjacency (N, N).
        layers: Sequence of objects with attributes ``W_node``, ``W_edge``,
            ``b`` (e.g. ``SAGELayerSpec`` from ``gnn_loader``).
        has_relu: If True, apply ReLU after every layer.

    Returns:
        Output node features.
    """
    Y = X
    for layer in layers:
        Y = sage_evaluate(Y, A, layer.W_node, layer.W_edge, layer.b)
        if has_relu:
            Y = np.maximum(Y, 0.0)
    return Y
