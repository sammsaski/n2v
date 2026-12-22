"""
The rule of a graph convolution layer (GCNConv), and its forward function.

A GCN layer maps the node features X, (N, F_in), to Y = (A X) W + b, with A
the normalized adjacency matrix of the graph and the bias b added to every
node. For a fixed graph both maps are linear in X, so the image of a graph
star is exact in real arithmetic: the aggregation over the graph, then the
map of the features of every node.
"""

from typing import List, Optional, Sequence

import numpy as np

from n2v.nn.layer_ops._graph import adjacency_of, require_graph_stars
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import GraphStar
from n2v.utils.gnn_loader import GCNLayerSpec


def gcn_evaluate(
    X: np.ndarray,
    A_norm: np.ndarray,
    W: np.ndarray,
    b: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Forward pass for a single GCN layer.

    Mirrors GCNLayer.evaluate from the MATLAB GNNV implementation.

    Args:
        X: Node features (N, F_in).
        A_norm: Normalized adjacency (N, N).
        W: Weight matrix (F_in, F_out).
        b: Optional bias (F_out,) or (F_out, 1).

    Returns:
        Output node features (N, F_out).
    """
    X = np.asarray(X, dtype=np.float64)
    A_norm = np.asarray(A_norm, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(f"X must be 2D (N, F); got shape {X.shape}")
    if A_norm.shape[0] != A_norm.shape[1] or A_norm.shape[0] != X.shape[0]:
        raise ValueError(f"A_norm shape {A_norm.shape} incompatible with X {X.shape}")
    if W.shape[0] != X.shape[1]:
        raise ValueError(f"W shape {W.shape} incompatible with X feature dim {X.shape[1]}")

    Y = (A_norm @ X) @ W
    if b is not None:
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if b.shape[0] != W.shape[1]:
            raise ValueError(f"Bias size {b.shape[0]} != output features {W.shape[1]}")
        Y = Y + b[np.newaxis, :]
    return Y


def gcn_star_exact(
    layer: GCNLayerSpec,
    sets: List[GraphStar],
    node: NodeInputs,
    options: RuleOptions,
) -> List[GraphStar]:
    """
    The image of each graph star under a GCN layer, exact in real
    arithmetic.

    Each set is aggregated over the graph, X -> A X, and the features of
    every node are mapped, X -> X W + b (GraphStar.affine_map_left, then
    GraphStar.affine_map_right). The predicate system is that of the input
    set, and so is the graph data.

    Sound in floating point: the two maps are operations of the graph star,
    and each adds the bound of its own float64 rounding to the rounding
    radius and carries the radius of its input. Nothing is computed between
    them.

    Args:
        layer: The GCNLayerSpec: the weights W, (F_in, F_out), and the bias
            b, F_out entries or None.
        sets: Graph stars of F_in features.
        node: constants['adjacency'] is the adjacency matrix A, (N, N),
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
    require_graph_stars(sets, "gcn_star_exact")
    images = []
    for s in sets:
        aggregated = s.affine_map_left(adjacency_of(s, node, "gcn_star_exact"))
        images.append(aggregated.affine_map_right(layer.W, layer.b))
    return images


def gcn_stack_evaluate(
    X: np.ndarray,
    A_norm: np.ndarray,
    layers: Sequence,
    has_relu: bool = True,
) -> np.ndarray:
    """Forward pass through a stack of GCN(+ReLU) layers.

    Args:
        X: Node features (N, F_in).
        A_norm: Normalized adjacency (N, N).
        layers: Sequence of objects with attributes ``W`` and ``b`` (e.g.,
            ``GCNLayerSpec`` from ``gnn_loader``).
        has_relu: If True, apply ReLU after every layer (matches the
            MATLAB ``gnn2nnv.m`` default).

    Returns:
        Output node features.
    """
    Y = X
    for layer in layers:
        Y = gcn_evaluate(Y, A_norm, layer.W, layer.b)
        if has_relu:
            Y = np.maximum(Y, 0.0)
    return Y
