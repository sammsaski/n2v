"""
The counterexample search of an output box property of a graph network.

The search looks for an input of an input box whose output leaves an output
box on the selected nodes. It draws random inputs of the box, then climbs
from the best of them and from random corners of the box by coordinate
ascent, which moves one input entry at a time to an end of its interval.
The forward of a network of affine layers and ReLUs is piecewise linear, so
the largest violation over the box lies at a corner, which the ascent
reaches. No gradient is needed.

The search only proposes inputs. An input whose output leaves the box
becomes a counterexample only when check_witness accepts it.
"""

from typing import Callable, Optional, Sequence

import numpy as np

from n2v.results import Counterexample
from n2v.utils.gnn_verify import box_violation_halfspaces
from n2v.utils.onnx_validate import check_witness


def _violation_margin(Y, output_lb, output_ub, node_mask):
    """Max amount any selected output entry escapes [output_lb, output_ub] (>0 = violation)."""
    v = np.maximum(Y - output_ub, output_lb - Y)       # (N, F)
    if node_mask is not None:
        v = v[node_mask]
    return float(v.max()) if v.size else float("-inf")


def falsify_node_bounds(
    forward: Callable[[np.ndarray], np.ndarray],
    input_lb: np.ndarray,
    input_ub: np.ndarray,
    output_lb: np.ndarray,
    output_ub: np.ndarray,
    *,
    target_nodes: Optional[Sequence[int]] = None,
    input_type: type = np.float64,
    n_random: int = 2000,
    n_restarts: int = 8,
    seed: int = 0,
) -> Optional[Counterexample]:
    """
    Search an input of the box [input_lb, input_ub] whose output leaves the
    box [output_lb, output_ub] on the selected nodes.

    An input whose output, as `forward` computes it, leaves the box goes to
    check_witness, with the input box as written and the unsafe set of
    box_violation_halfspaces as one group. It is accepted when the point that
    was fed lies in the input box and its output, replayed once by
    `forward`, lies in the unsafe set at tolerance 0.

    Args:
        forward: The forward of the network as it was given: maps one node
            feature matrix (num_nodes, F_in) in the input type to the output
            (num_nodes, F_out).
        input_lb: The lower bounds of the inputs, (num_nodes, F_in), as
            written.
        input_ub: The upper bounds, of the same shape.
        output_lb: The lower bounds of the outputs, (num_nodes, F_out);
            -inf where an output has no lower bound.
        output_ub: The upper bounds, of the same shape; inf where an output
            has no upper bound.
        target_nodes: The selected nodes; None selects every node.
        input_type: The numpy type of the network's input.
        n_random: The number of random inputs drawn first.
        n_restarts: The number of starts of the coordinate ascent: the best
            input drawn so far and n_restarts - 1 random corners of the box.
        seed: The seed of the draws.

    Returns:
        The Counterexample that check_witness accepted: the flat input and
        the flat output as `forward` computed it. None where the search found
        none, which proves nothing.

    Raises:
        ValueError: output_lb or output_ub is not of the shape of the output.
    """
    input_lb = np.asarray(input_lb, dtype=np.float64)
    input_ub = np.asarray(input_ub, dtype=np.float64)
    rng = np.random.default_rng(seed)
    N, F_in = input_lb.shape

    node_mask = None
    if target_nodes is not None:
        node_mask = np.zeros(N, dtype=bool)
        node_mask[list(target_nodes)] = True

    def run(X):
        return np.asarray(forward(X.astype(input_type)), dtype=np.float64)

    def replay(fed):
        return forward(fed.reshape(N, F_in))

    center = 0.5 * (input_lb + input_ub)
    Y = run(center)
    output_lb = np.asarray(output_lb, dtype=np.float64)
    output_ub = np.asarray(output_ub, dtype=np.float64)
    halfspaces = box_violation_halfspaces(Y.shape[0], Y.shape[1], output_lb, output_ub, target_nodes)
    if not halfspaces:
        return None       # an output box with no finite side cannot be left

    def accepted(X) -> Optional[Counterexample]:
        found = check_witness(replay, X, input_lb, input_ub, [halfspaces],
                              input_type=input_type, box='as_written')
        return None if found is None else Counterexample(*found)

    def margin(X):
        return _violation_margin(run(X), output_lb, output_ub, node_mask)

    # ---- phase 1: the center, then uniform random inputs ------------------
    best_X, best_margin = center, _violation_margin(Y, output_lb, output_ub, node_mask)
    if best_margin > 0:
        found = accepted(center)
        if found is not None:
            return found
    for _ in range(n_random):
        X = input_lb + rng.uniform(size=(N, F_in)) * (input_ub - input_lb)
        m = margin(X)
        if m > best_margin:
            best_X, best_margin = X, m
        if m > 0:
            found = accepted(X)
            if found is not None:
                return found

    # ---- phase 2: coordinate ascent to box vertices -----------------------
    starts = [best_X.copy()]
    for _ in range(n_restarts - 1):
        # random vertex: each coordinate independently at lb or ub
        pick = rng.integers(0, 2, size=(N, F_in)).astype(bool)
        starts.append(np.where(pick, input_ub, input_lb))

    for X0 in starts:
        X = X0.copy()
        improved = True
        while improved:
            improved = False
            for i in range(N):
                for j in range(F_in):
                    cur = margin(X)
                    for val in (input_lb[i, j], input_ub[i, j]):
                        if val == X[i, j]:
                            continue
                        old = X[i, j]
                        X[i, j] = val
                        m = margin(X)
                        if m > cur + 1e-12:
                            cur, improved = m, True
                            if m > 0:
                                found = accepted(X)
                                if found is not None:
                                    return found
                        else:
                            X[i, j] = old

    return None
