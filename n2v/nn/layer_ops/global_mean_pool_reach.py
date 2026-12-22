"""
The rule of the global mean pool of a graph (GlobalMeanPool), and its
forward function.

The pool maps the node features X, (N, F), to their mean over the nodes,
(1, F): the sum over the nodes times 1 / N. The mean is linear in X, so the
image of a graph star is exact in real arithmetic: a graph star of one node
over the predicate system of the input.
"""

from typing import List

import numpy as np

from n2v.nn.layer_ops._graph import require_graph_stars
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import GraphStar
from n2v.sets._rounding import radius_after_linear_map
from n2v.utils.gnn_loader import GlobalMeanPoolSpec


def mean_pool_evaluate(X: np.ndarray) -> np.ndarray:
    """Forward pass: g = mean(X, axis=0), shape (1, F)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D (N, F); got shape {X.shape}")
    return X.mean(axis=0, keepdims=True)


def global_mean_pool_star_exact(
    layer: GlobalMeanPoolSpec,
    sets: List[GraphStar],
    node: NodeInputs,
    options: RuleOptions,
) -> List[GraphStar]:
    """
    The image of each graph star under the global mean pool, exact in real
    arithmetic.

    The center and every generator are averaged over the nodes, over the
    predicate system of the input set.

    Sound in floating point: the mean of N entries is their float64 sum
    divided once by N, and the bound of that rounding is added to the
    rounding radius, which carries the mean of the radius of the input
    (_mean_radius).

    Args:
        layer: The GlobalMeanPoolSpec. Not read.
        sets: Graph stars, (N, F).
        node: Not read.
        options: Not read.

    Returns:
        One graph star of shape (1, F) per input set, in order, without
        graph data.

    Raises:
        UnsupportedError: A set is no GraphStar.
        ValueError: A set has no node, or an entry of a mean overflows.
    """
    require_graph_stars(sets, "global_mean_pool_star_exact")
    return [_mean(s) for s in sets]


def _mean_radius(magnitude: np.ndarray, weight: float, radius: np.ndarray) -> np.ndarray:
    """The rounding radius of the means over the nodes, (1, F).

    magnitude is the term magnitude of the input set and radius its rounding
    radius, both (N, F); weight is that of the term magnitude.

    np.mean adds the N entries of a feature in float64 and divides the sum
    once by N. Against the exact mean its error is at most
    gamma_N M + eta / 2, with M the mean of the magnitudes of the entries;
    at a predicate point the center and the generators times the variables
    add up to gamma_N times the mean of the term magnitude plus weight
    times eta / 2. radius_after_linear_map with N terms that are all
    products, the model of a row of N entries 1 / N, bounds more than that.
    One node is its own mean: no rounding, and the radius passes on.
    """
    n = magnitude.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        scale = np.mean(magnitude, axis=0)
        spread = np.mean(radius, axis=0) if np.any(radius) else None
    products = n if n > 1 else 0
    return radius_after_linear_map(scale, spread, n, products, weight).reshape(1, -1)


def _mean(s: GraphStar) -> GraphStar:
    """The mean of one graph star over its nodes."""
    if s.num_nodes == 0:
        raise ValueError("The mean over the nodes of a graph star without a node has no value")
    with np.errstate(over="ignore", invalid="ignore"):
        V = np.ascontiguousarray(s.V.mean(axis=0, keepdims=True))
    if not np.all(np.isfinite(V)):
        raise ValueError("The mean over the nodes of the graph star has an entry that overflows")
    magnitude, weight = s.to_star()._term_magnitude()
    radius = _mean_radius(magnitude.reshape(s.shape), weight, s.rounding_radius)
    return GraphStar._trusted(V, s.C, s.d, s.predicate_lb, s.predicate_ub, rounding_radius=radius)
