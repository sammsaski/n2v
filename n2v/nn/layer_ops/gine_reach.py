"""
The rule of a GINE layer (GINEConv, a graph isomorphism layer with edge
features), and its forward function.

Two variants are answered, those of NNV's two MATLAB GINE layers and of the
two GINE model types of n2v.utils.load_gnn_mat:

* 'hugine', GIN with edge features after Hu et al. 2020 (model type
  gine_pretrain, HuGINEConvLayer.m). A message is a plain sum, and the self
  loops of the graph are edges of the edge list:

      agg_v = sum over the edges (u, v) of w_uv (x_u + E_uv W_edge + b_edge)
      out_v = ReLU(agg_v W1 + b1) W2 + b2

* 'pyg', GINEConv of PyTorch Geometric (model type gine_conv,
  GINEConvLayer.m). A ReLU acts on every message, and the features of the
  node itself enter scaled by 1 + eps:

      msg_uv     = ReLU(x_u + E_uv W_edge + b_edge)
      combined_v = (1 + eps) x_v + sum over the edges (u, v) of w_uv msg_uv
      out_v      = ReLU(combined_v W1 + b1) W2 + b2

A ReLU can follow the second linear map ('hugine' has one after every layer
but the last).

The edge features E, (m, E_in), one row per edge, are a constant or a graph
star over predicate variables of their own. The ReLUs inside the layer make
the rule approximate: it returns a set that holds the image.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from n2v.nn.layer_ops._graph import require_graph_stars
from n2v.nn.layer_ops.relu_reach import relu_star_approx
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import GraphStar
from n2v.sets._rounding import radius_after_sum
from n2v.utils.gnn_loader import GINELayerSpec
from n2v.utils.predicate_cone import stack_blocks

# The variants of a GINE layer.
_VARIANTS = ("hugine", "pyg")


def _normalize_edges(edge_index, edge_weights, m):
    """Return (src, dst, weights) as 0-indexed int arrays and a float weight vector."""
    edge_index = np.asarray(edge_index)
    if edge_index.shape != (2, m):
        raise ValueError(f"edge_index shape {edge_index.shape} != (2, m={m})")
    src = edge_index[0].astype(np.int64)
    dst = edge_index[1].astype(np.int64)
    if edge_weights is None:
        weights = np.ones(m, dtype=np.float64)
    else:
        weights = np.asarray(edge_weights, dtype=np.float64).reshape(-1)
        if weights.shape[0] != m:
            raise ValueError(f"edge_weights size {weights.shape[0]} != m={m}")
    return src, dst, weights



def _edge_sets(node: NodeInputs, count: int) -> List[GraphStar]:
    """The edge features of each of `count` sets as a graph star: the pieces
    of node.operands[0], or the constant there as a graph star of one point,
    with the rounding radius 0, for every set.

    Raises:
        UnsupportedError: An edge set of the list is no GraphStar.
        ValueError: The node gives no edge features, a list without one
            edge set per set, a single graph star, or a constant that is no
            finite matrix.
    """
    if not node.operands:
        raise ValueError("gine_star_approx needs the edge features E, given as NodeInputs(operands=(E,))")
    edges = node.operands[0]
    if isinstance(edges, GraphStar):
        raise ValueError(
            "gine_star_approx takes the edge sets as a list with one per set, as in "
            "NodeInputs(operands=([edge_set],))")
    if isinstance(edges, list):
        if len(edges) != count:
            raise ValueError(f"gine_star_approx needs one edge set per set, got {len(edges)} for {count} sets")
        require_graph_stars(edges, "gine_star_approx")
        return edges
    edges = np.asarray(edges, dtype=np.float64)
    if edges.ndim != 2:
        raise ValueError(f"The edge features must be a matrix (m, E_in), got an array of shape {edges.shape}")
    return [GraphStar(edges[:, :, np.newaxis])] * count


def _check_nodes(src: np.ndarray, dst: np.ndarray, num_nodes: int) -> None:
    """Refuse an edge list with an index that is no node of the set."""
    for ends in (src, dst):
        if ends.size and (ends.min() < 0 or ends.max() >= num_nodes):
            raise ValueError(f"edge_index must hold node indices from 0 to {num_nodes - 1}")


def _box_side(bound: Optional[np.ndarray], n: int, fill: float) -> np.ndarray:
    """A side of a predicate box, with `fill` for each of the n variables
    where the set has no box."""
    return np.full((n, 1), fill) if bound is None else bound


def _joint_system(s: GraphStar, other: GraphStar) -> Tuple:
    """(C, d, predicate_lb, predicate_ub) of the pairs of a point of s and a
    point of `other`, two sets over predicate variables of their own: the
    variables of s, then those of `other`, the rows of each set on its own
    variables, and the boxes of both. The system of s itself where `other`
    has no variable and no row."""
    if other.num_generators == 0 and other.C.shape[0] == 0:
        return s.C, s.d, s.predicate_lb, s.predicate_ub
    n1, n2 = s.num_generators, other.num_generators
    rows = s.C.shape[0]
    C = np.zeros((rows + other.C.shape[0], n1 + n2))
    C[:rows, :n1] = s.C
    C[rows:, n1:] = other.C
    C = stack_blocks(C, [(s.C, 0), (other.C, n1)])
    d = np.vstack([s.d, other.d])
    lb = np.vstack([_box_side(s.predicate_lb, n1, -np.inf), _box_side(other.predicate_lb, n2, -np.inf)])
    ub = np.vstack([_box_side(s.predicate_ub, n1, np.inf), _box_side(other.predicate_ub, n2, np.inf)])
    return C, d, lb, ub


def _messages(s: GraphStar, projected: GraphStar, src: np.ndarray) -> GraphStar:
    """The message x_u + p_e of every edge e = (u, v), with p the projected
    edge features: a graph star of the shape (m, F_in) over the predicate
    variables of s, then those of the edge features (_joint_system).

    The rows of s at the source nodes are copied, which computes nothing.
    The two sets have predicate variables of their own, so their sum adds
    the centers and places the generators side by side. That is the sum of
    two sets of n2v.sets._rounding: the radius of the sum is the sum of the
    two radii and the rounding error of the sum of the centers, computed
    exactly (radius_after_sum).

    Raises:
        ValueError: The projected edge features do not have the features of
            the nodes, or the sum of two centers overflows.
    """
    if projected.num_features != s.num_features:
        raise ValueError(
            f"The edge projection W_edge maps to {projected.num_features} features, and the nodes "
            f"have {s.num_features}")
    gathered = s.V[src]
    n_node = s.num_generators
    V = np.empty(projected.shape + (1 + n_node + projected.num_generators,))
    with np.errstate(over="ignore", invalid="ignore"):
        V[:, :, 0] = gathered[:, :, 0] + projected.center
    if not np.all(np.isfinite(V[:, :, 0])):
        raise ValueError("The sum of the features of a node and the projected features of an edge overflows")
    V[:, :, 1:1 + n_node] = gathered[:, :, 1:]
    V[:, :, 1 + n_node:] = projected.generators
    radius = radius_after_sum(gathered[:, :, 0], projected.center, s.rounding_radius[src],
                              projected.rounding_radius)
    return GraphStar._trusted(V, *_joint_system(s, projected), rounding_radius=radius)


def _aggregation_matrix(dst: np.ndarray, weights: np.ndarray, num_nodes: int) -> np.ndarray:
    """The matrix M, (num_nodes, m), of the weighted sum of the messages into
    their target nodes: M[v, e] is the weight of the edge e where v is its
    target node, and 0 elsewhere."""
    M = np.zeros((num_nodes, dst.shape[0]))
    M[dst, np.arange(dst.shape[0])] = weights
    return M


def _self_term(s: GraphStar, over: GraphStar, eps: float) -> GraphStar:
    """The self term (1 + eps) X of the set s, over the predicate system of
    `over`, whose first variables are those of s. It is computed as
    X + eps X (GraphStar.affine_map with the factor eps on every entry,
    then GraphStar.add_set), so that 1 + eps is never rounded; the copy of
    the arrays of s into the larger system computes nothing."""
    V = np.zeros(s.shape + (over.num_generators + 1,))
    V[:, :, :s.num_generators + 1] = s.V
    lifted = GraphStar._trusted(V, over.C, over.d, over.predicate_lb, over.predicate_ub,
                                rounding_radius=s.rounding_radius)
    if eps == 0.0:
        return lifted
    return lifted.affine_map(np.full(lifted.dim, float(eps))).add_set(lifted)


def _relu(s: GraphStar, options: RuleOptions) -> GraphStar:
    """The approximate ReLU of a graph star (relu_star_approx): one set."""
    [image] = relu_star_approx(None, [s], NodeInputs(), options)
    return image


# ================================================================ forward eval

def gine_evaluate(
    X: np.ndarray,
    E: np.ndarray,
    edge_index: np.ndarray,
    spec,
    edge_weights: Optional[np.ndarray] = None,
    variant: str = "hugine",
    apply_output_relu: bool = False,
) -> np.ndarray:
    """Forward pass for a single GINE layer (see module docstring for variants)."""
    X = np.asarray(X, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    N, F_in = X.shape
    m = E.shape[0]
    src, dst, w = _normalize_edges(edge_index, edge_weights, m)

    E_proj = E @ spec.W_edge
    if spec.b_edge is not None:
        E_proj = E_proj + np.asarray(spec.b_edge, dtype=np.float64).reshape(-1)[np.newaxis, :]

    edge_msg = X[src, :] + E_proj
    if variant == "pyg":
        edge_msg = np.maximum(edge_msg, 0.0)

    agg = np.zeros((N, F_in), dtype=np.float64)
    np.add.at(agg, dst, w[:, np.newaxis] * edge_msg)

    if variant == "pyg":
        combined = (1.0 + spec.eps) * X + agg
    else:  # hugine: self-loop already in edge_index
        combined = agg

    H = combined @ spec.W1
    if spec.b1 is not None:
        H = H + np.asarray(spec.b1, dtype=np.float64).reshape(-1)[np.newaxis, :]
    H = np.maximum(H, 0.0)
    Y = H @ spec.W2
    if spec.b2 is not None:
        Y = Y + np.asarray(spec.b2, dtype=np.float64).reshape(-1)[np.newaxis, :]

    if apply_output_relu:
        Y = np.maximum(Y, 0.0)
    return Y


# ================================================================ reachability

def gine_star_approx(
    layer: GINELayerSpec,
    sets: List[GraphStar],
    node: NodeInputs,
    options: RuleOptions,
) -> List[GraphStar]:
    """
    A graph star that holds the image of each graph star under a GINE
    layer.

    The pairs of a point of the set and a point of the edge features range
    over the predicate variables of both: those of the set, then those of
    the edge features. Every map of the layer is a map of the graph star:
    the edge projection E W_edge + b_edge and the two linear maps
    (GraphStar.affine_map_right), the weighted sum of the messages into
    their target nodes (GraphStar.affine_map_left by the matrix of the edge
    weights), and the self term (1 + eps) X, as X + eps X
    (GraphStar.affine_map and GraphStar.add_set). Each ReLU of the layer is
    answered by the approximate rule of ReLU (relu_star_approx) with the
    options of the call, which adds a predicate variable for every neuron
    that it relaxes. The ReLUs make the result larger than the image in
    general.

    Sound in floating point: every map is an operation of the graph star,
    which adds the bound of its own float64 rounding to the rounding radius
    and carries the radius of its input, and the ReLU rule keeps the
    radius. A message is the sum of the rows of the set at the source
    nodes, copied, and the projected edge features, two sets over
    predicate variables of their own; its radius follows the rule of the
    sum of two sets (_messages).

    Args:
        layer: The GINELayerSpec: W1 and b1, W2 and b2, the edge projection
            W_edge, (E_in, F_in), and b_edge, and eps.
        sets: Graph stars of the node features, (N, F_in).
        node: operands[0] holds the edge features: a constant array
            (m, E_in), or a list of graph stars of the shape (m, E_in),
            piece k for set k. constants['edge_index'] is the edge list,
            (2, m), with the source node of each edge in row 0 and its
            target node in row 1, and constants['edge_weights'], where
            given, the weight of each edge (1 otherwise).
            arguments['variant'] is 'hugine' or 'pyg', and
            arguments['output_relu'] whether a ReLU follows the second
            linear map (False where not given).
        options: Read by the ReLU rule (relu_star_approx).

    Returns:
        One graph star per input set, in order, with the features of W2
        and the graph data of its input set.

    Raises:
        UnsupportedError: A set or an edge set is no GraphStar.
        ValueError: The node gives no edge features, no edge list or no
            variant of the two, the edge list does not fit the nodes and
            the edges, a shape does not fit, a weight is not finite, an
            entry overflows, or a ReLU meets a neuron that crosses 0
            without a finite range.
    """
    require_graph_stars(sets, "gine_star_approx")
    edge_sets = _edge_sets(node, len(sets))
    variant = node.arguments.get("variant")
    if variant not in _VARIANTS:
        raise ValueError(
            f"gine_star_approx needs arguments={{'variant': 'hugine'}} or "
            f"arguments={{'variant': 'pyg'}} in its node, got {variant!r}")
    output_relu = bool(node.arguments.get("output_relu", False))
    edge_index = node.constants.get("edge_index")
    if edge_index is None:
        raise ValueError(
            "gine_star_approx needs the edge list, given as NodeInputs(constants={'edge_index': edge_index})")
    images = []
    for s, edge_set in zip(sets, edge_sets):
        src, dst, weights = _normalize_edges(edge_index, node.constants.get("edge_weights"),
                                             edge_set.num_nodes)
        _check_nodes(src, dst, s.num_nodes)
        images.append(_gine_image(layer, s, edge_set, src, dst, weights, variant, output_relu, options))
    return images


def _gine_image(layer: GINELayerSpec, s: GraphStar, edge_set: GraphStar, src: np.ndarray,
                dst: np.ndarray, weights: np.ndarray, variant: str, output_relu: bool,
                options: RuleOptions) -> GraphStar:
    """The graph star of one set under the layer (gine_star_approx)."""
    messages = _messages(s, edge_set.affine_map_right(layer.W_edge, layer.b_edge), src)
    if variant == "pyg":
        messages = _relu(messages, options)
    combined = messages.affine_map_left(_aggregation_matrix(dst, weights, s.num_nodes))
    if variant == "pyg":
        combined = _self_term(s, combined, layer.eps).add_set(combined)
    hidden = _relu(combined.affine_map_right(layer.W1, layer.b1), options)
    image = hidden.affine_map_right(layer.W2, layer.b2)
    if output_relu:
        image = _relu(image, options)
    return image._with_graph_of(s)


def gine_stack_evaluate(
    X: np.ndarray,
    E: np.ndarray,
    edge_index: np.ndarray,
    layers: Sequence,
    variant: str = "hugine",
    edge_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Forward pass through a stack of GINE layers.

    For 'hugine', a ReLU is applied after every layer except the last (matching
    PowerFlowGINEPretrain); 'pyg' has no inter-layer ReLU.
    """
    n_layers = len(layers)
    Y = X
    for i, layer in enumerate(layers):
        out_relu = (variant == "hugine") and (i < n_layers - 1)
        Y = gine_evaluate(Y, E, edge_index, layer, edge_weights, variant, out_relu)
    return Y
