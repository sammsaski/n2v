"""The states of a NeuralODE at every time."""

import time

import numpy as np

from n2v.nn.neural_ode import NeuralODE
from n2v.nncs.results import NNCSReachResult
from n2v.reachability.layers.neural_ode import flow_of
from n2v.sets.base import ReachableSet
from n2v.utils.model_preprocessing import refuse_changed_forward


def reach_flow(block: NeuralODE, input_set: ReachableSet) -> NNCSReachResult:
    """Sets that hold the states of a NeuralODE from its input to its output.

    A reach through the layer gives the states at its end only. This gives
    them at every time in between as well, for a property of the whole
    trajectory.

    Args:
        block: The NeuralODE.
        input_set: The states at time 0: a Box, a Star or a Zono.

    Returns:
        An NNCSReachResult of one step. Its `segment_bounds()` gives the
        bounds over each of the `block.substeps` parts of the time, and
        `states[1]` holds the star at the end.

    Raises:
        UnsupportedError: If the block or its dynamics have a forward hook or
            a forward of their own, which the sets would leave out, or if
            nonlinear dynamics have a `tolerance` looser than the default.

    Example:
        >>> times, lb, ub = n2v.nncs.reach_flow(block, n2v.Box([0, 0], [1, 1])).segment_bounds()
    """
    if not isinstance(block, NeuralODE):
        raise TypeError(f"block must be a NeuralODE, got {type(block).__name__}")
    refuse_changed_forward(block)
    if not isinstance(input_set, ReachableSet):
        raise TypeError(f"input_set must be a set such as n2v.Box or n2v.Star, got {type(input_set).__name__}")
    started = time.perf_counter()
    start, _ = input_set.to_star().with_finite_predicate_box()
    flow = flow_of(block, block.substeps)
    if start.dim != flow.num_states:
        raise ValueError(f"The NeuralODE takes {flow.num_states} entries, and the set has {start.dim}")
    end, segments = flow.reach(start)
    return NNCSReachResult(times=np.array([0.0, block.time]), states=((start,), (end,)), controls=(),
                           segments=tuple(segments), method='exact' if block.is_linear else 'approx',
                           exact=block.is_linear, seconds=time.perf_counter() - started)
