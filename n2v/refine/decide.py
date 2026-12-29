"""
Whether a network of Linear and ReLU layers meets a property on one input set,
by splits.

The unsafe set is given in groups of HalfSpaces, as `n2v.specs.types` states
it: an unsafe output lies in at least one HalfSpace of every group. So the
property holds when no choice of one HalfSpace per group has an output in all
of its HalfSpaces, and a counterexample is an output in all HalfSpaces of one
choice.

`split_inputs` halves the box of the inputs, `split_phases` splits ReLUs.
Both return ('UNSAT', None), ('SAT', x) with a candidate `x` that is still to
be run through the network as it is given, or ('UNKNOWN', None). An UNSAT is
that of `verify_refine_input_crown` and `verify_refine_phases`: a proof for
the function of the stored weights over the real numbers.
"""

import itertools
import math
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from n2v.refine.input_split import verify_refine_input_crown
from n2v.refine.phase_split import verify_refine_phases
from n2v.refine.types import LinearSpec, Status
from n2v.sets.halfspace import HalfSpace
from n2v.sets.star import Star

Groups = Sequence[Sequence[HalfSpace]]
Answer = Tuple[str, Optional[np.ndarray]]

# The choices that share one tree of parts, and the most that the splits of ReLUs take, with a tree for each.
CHOICES = 256
# The parts of the box that are bounded at once, and the memory their largest coefficient array may take.
_WAVE, _WAVE_BYTES = 1024, 2**29
# The share of the time left that the input splits may use, up to the given number of inputs. With many inputs a split
# of one of them changes little, and the first bounds decide or nothing does.
_INPUT_SHARE = ((50, 0.5), (float("inf"), 0.1))
# The share for the splits of ReLUs. With one hidden layer they describe the network exactly and run first.
_PHASE_SHARE_SHALLOW, _PHASE_SHARE_DEEP = 0.8, 0.25


def searches(chain: torch.nn.Sequential) -> List[Tuple[str, Callable, float]]:
    """The searches for a chain, in their order: (name, function, share of the time left)."""
    inputs = ("input splits", split_inputs, next(share for most, share in _INPUT_SHARE
                                                 if chain[0].in_features <= most))
    if sum(isinstance(layer, torch.nn.ReLU) for layer in chain) == 1:
        return [("phase splits", split_phases, _PHASE_SHARE_SHALLOW), inputs]
    return [inputs, ("phase splits", split_phases, _PHASE_SHARE_DEEP)]


def wave_size(chain: torch.nn.Sequential, conditions: int = 0) -> int:
    """The number of parts of the box to bound at once. The bounds of one part hold a matrix from the widest layer, or
    from the conditions on the output, to the widest layer or the input."""
    widths = [layer.weight.shape for layer in chain if isinstance(layer, torch.nn.Linear)]
    widest = max(rows for rows, _ in widths)
    entries = max(widest, conditions) * max(widest, widths[0][1])
    return max(1, min(_WAVE, _WAVE_BYTES // (8 * entries)))


def _regions(choices) -> List[LinearSpec]:
    """The unsafe region of each choice of one HalfSpace per group."""
    return [LinearSpec(np.vstack([h.G for h in chosen]), np.concatenate([np.ravel(h.g) for h in chosen]))
            for chosen in choices]


def split_inputs(chain: torch.nn.Sequential, box: Star, groups: Groups, seconds: float, *,
                 bounds: Optional[Callable] = None, wave: Optional[int] = None) -> Answer:
    """Decide by splits of the input box, with linear bounds of the network on each part.

    Args:
        chain: The network, as `n2v.refine.chain.linear_relu_chain` returns it.
        box: The input set. A candidate satisfies its constraints, and a proof holds for its whole box.
        groups: The unsafe set.
        seconds: The time. Up to CHOICES choices share one tree of parts, and each such batch gets an equal share of
            what is left.
        bounds: Replaces the bounds of the parts, see `verify_refine_input_crown`.
        wave: The number of parts that `bounds` takes at once.
    """
    end = time.monotonic() + seconds
    proved = True
    choices = itertools.product(*groups)
    left = math.ceil(math.prod(len(group) for group in groups) / CHOICES)
    while batch := list(itertools.islice(choices, CHOICES)):
        specs = _regions(batch)
        result = verify_refine_input_crown(
            box, chain, specs, time_budget=max(0.0, end - time.monotonic()) / left,
            wave=wave or wave_size(chain, sum(spec.g.size for spec in specs)), bounds=bounds)
        if result.status is Status.SAT:
            return "SAT", np.asarray(result.counterexample_x, dtype=np.float64).reshape(-1)
        proved &= result.status is Status.UNSAT
        left -= 1
        if not proved and time.monotonic() > end:
            break
    return ("UNSAT" if proved else "UNKNOWN"), None


def split_phases(chain: torch.nn.Sequential, box: Star, groups: Groups, seconds: float) -> Answer:
    """Decide by splits of the ReLU phases, with one linear program per node. The arguments are those of
    `split_inputs`. Every choice has its own tree, so more than CHOICES of them are left to `split_inputs`."""
    if math.prod(len(group) for group in groups) > CHOICES:
        return "UNKNOWN", None
    result = verify_refine_phases(box, chain, _regions(itertools.product(*groups)), time_budget=seconds)
    if result.status is Status.SAT:
        return "SAT", np.asarray(result.counterexample_x, dtype=np.float64).reshape(-1)
    return ("UNSAT" if result.status is Status.UNSAT else "UNKNOWN"), None
