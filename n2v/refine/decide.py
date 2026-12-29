"""
Whether a network meets a property on its input sets, by splits.

The unsafe set is given in groups of HalfSpaces, as `n2v.specs.types` states
it: an unsafe output lies in at least one HalfSpace of every group. So the
property holds when no choice of one HalfSpace per group has an output in all
of its HalfSpaces, and a counterexample is an output in all HalfSpaces of one
choice.

`split_inputs` halves the box of the inputs, `split_phases` splits ReLUs.
Both return ('UNSAT', None), ('SAT', x) with a candidate `x` that is still to
be run through the network as it is given, or ('UNKNOWN', None). An UNSAT is
that of `verify_refine_input_crown` and `verify_refine_phases`: a proof for
the function of the stored weights over the real numbers. They take a network of
Linear and ReLU layers in a row.

`graph_of` reads any network as a graph of operations, for the splits of
`n2v.refine.graph_split.verify_regions`, which decide all input sets of a
property at once. `graph_region` states an input set and its unsafe set for it.
`split_formula` decides a property with products of inputs and outputs in the
same way. Two more searches read the same graph. `layers_of` and
`split_layers` split the ReLUs of a network where many inputs change, as in an
image, and `prove_in_ellipsoid` uses the signs of all ReLUs for unsafe inputs
in an ellipsoid. They only prove, and never return a candidate.
"""

import itertools
import math
import time
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from n2v.errors import UnsupportedError
from n2v.nn.conv_bounds import Search, property_rows
from n2v.refine.formula import TooManySets, lower_rows, unsafe_sets
from n2v.refine.graph import GraphNet, agrees, lower_graph
from n2v.refine.graph_split import Region, verify_regions
from n2v.refine.input_split import verify_refine_input_crown
from n2v.refine.layers import conv_net
from n2v.refine.phase_split import verify_refine_phases
from n2v.refine.sign_regions import prove_by_signs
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
# The share for splits over a graph, up to the given number of inputs that change in one region. With few of them
# halving always converges, and the reach methods gain little after it. With many of them the first bounds decide, or
# the splits of a few inputs.
_GRAPH_SHARE = ((8, 0.9), (50, 0.5), (400, 0.2))
# Two steps between numbers of 32 bits are at most a quarter of this share of the number.
_ROUNDING = 2.0 ** -20
# The choices of one region over a graph, and the most entries in the maps of a graph. More are too slow to split.
GRAPH_CHOICES, _GRAPH_ENTRIES = 1024, 2**27
# A chain has its own splits, with dense matrices. It goes over the graph only if its matrices have this many times
# more entries than numbers that are not zero, or from this number of regions on.
_GRAPH_SPARSER, MANY_REGIONS = 2, 10
# After this part of their time splits over a graph stop if they would not end in time and another search follows.
GRAPH_TRIAL = 0.25
# The seconds that splits over a graph get before the signs of the ReLUs, and the share of the time left of those. A
# question that a few parts of the box decide needs no signs.
GRAPH_EASY, SIGNS_SHARE = 2.0, 0.4
# Up to this number of inputs that change halving them always converges, and splits of ReLUs do not follow. With more
# of them than the splits over a graph take, a network with more weights than this is not read.
_HALVES, _LAYER_WEIGHTS = 8, 2**26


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


def graph_region(lb: np.ndarray, ub: np.ndarray, groups: Groups) -> Optional[Region]:
    """A box and its unsafe set, or None when it has more than GRAPH_CHOICES choices."""
    if math.prod(len(group) for group in groups) > GRAPH_CHOICES:
        return None
    return Region(lb, ub, _regions(itertools.product(*groups)))


def layers_of(net: GraphNet, boxes: Sequence[Tuple[np.ndarray, np.ndarray]], device="cpu") -> Search:
    """The search over splits of the ReLUs of a graph, for `split_layers`.

    Raises:
        UnsupportedError: The network has other operations than linear ones and ReLUs, or so few inputs change that
            halving them is better.
    """
    changing = _changing(boxes)
    if changing <= _HALVES:
        raise UnsupportedError(f"{changing} inputs change, and halving them is better")
    return Search(conv_net(net), device)


def split_layers(search: Search, lb: np.ndarray, ub: np.ndarray, groups: Groups, seconds: float) -> Answer:
    """Decide a box by splits of the ReLUs, with bounds from a pass back through the layers. Never SAT."""
    proved = search.prove(lb, ub, *property_rows(_as_property(groups)), seconds=max(0.0, seconds))
    return ("UNSAT" if proved else "UNKNOWN"), None


def prove_in_ellipsoid(net: GraphNet, lb: np.ndarray, ub: np.ndarray, groups: Groups,
                       seconds: float) -> Optional[Answer]:
    """Decide a box by the signs of all ReLUs. None when the unsafe set is not in an ellipsoid of the inputs, or has
    more than GRAPH_CHOICES choices. Never SAT."""
    if math.prod(len(group) for group in groups) > GRAPH_CHOICES:
        return None
    proved = prove_by_signs(net.plain[0] if net.plain else net, lb, ub, _regions(itertools.product(*groups)), seconds)
    return None if proved is None else (("UNSAT" if proved else "UNKNOWN"), None)


def _as_property(groups: Groups) -> List[dict]:
    return [{"Hg": list(group)} for group in groups]


def _changing(boxes: Sequence[Tuple[np.ndarray, np.ndarray]]) -> int:
    """The most inputs that change in one of the boxes, by more than the numbers next to a fixed one in 32 bits. A
    fixed input such as 0.1 is no such number, and the box of a proof then reaches from one to the next."""
    def count(low, high):
        low, high = np.ravel(low), np.ravel(high)
        return int(np.count_nonzero(high - low > _ROUNDING * np.maximum(np.abs(low), np.abs(high))))
    return max((count(low, high) for low, high in boxes), default=0)


def read_graph(model: torch.nn.Module, input_shape: Sequence[int],
               boxes: Sequence[Tuple[np.ndarray, np.ndarray]]) -> GraphNet:
    """The operations of the network, compared with the network in the first and in the last box.

    Args:
        model: A graph as `load_onnx` or `trace_model` returns it, in eval mode and on the processor.
        input_shape: The shape of the input tensor, with its batch axis.
        boxes: The input box (lb, ub) of every region.

    Raises:
        UnsupportedError: A part of the network has no bounds here.
    """
    weights = sum(value.numel() for value in model.state_dict().values())
    if _changing(boxes) > _GRAPH_SHARE[-1][0] and weights > _LAYER_WEIGHTS:
        raise UnsupportedError(f"a network with {weights} weights, of which many inputs change")
    reasons: List[str] = []
    net = lower_graph(model, input_shape, reasons)
    if net is None:
        raise UnsupportedError("; ".join(reasons))
    for low, high in (*boxes[:1], *boxes[-1:]):
        if not (np.isfinite(low).all() and np.isfinite(high).all() and agrees(net, model, input_shape, low, high)):
            raise UnsupportedError("the values of the graph differ from those of the network")
    return net


def graph_share(net: GraphNet, boxes: Sequence[Tuple[np.ndarray, np.ndarray]],
                chain: Optional[torch.nn.Sequential] = None) -> float:
    """The share of the time left that splits of the inputs over the graph get.

    Args:
        net: The graph.
        boxes: The input box (lb, ub) of every region.
        chain: The network as a chain, if it is one. Its own splits are then preferred for a few regions.

    Raises:
        UnsupportedError: These splits would not pay.
    """
    share = _few_enough(boxes)
    if sum(linear.entries for op in net.ops for linear in op.maps) > _GRAPH_ENTRIES:
        raise UnsupportedError("the maps of the network are too large to split")
    if chain is not None and len(boxes) < MANY_REGIONS:
        dense = sum(layer.weight.numel() for layer in chain if isinstance(layer, torch.nn.Linear))
        filled = sum(len(linear.entry_list()[0]) if hasattr(linear, "entry_list") else linear.entries
                     for op in net.ops for linear in op.maps)
        if filled * _GRAPH_SPARSER > dense:
            raise UnsupportedError("the splits of a chain do the same")
    return share


def _few_enough(boxes) -> float:
    changing = _changing(boxes)
    share = next((share for most, share in _GRAPH_SHARE if changing <= most), None)
    if share is None:
        raise UnsupportedError(f"{changing} inputs change in one region, and splits take at most {_GRAPH_SHARE[-1][0]}")
    return share


def graph_of(model: torch.nn.Module, input_shape: Sequence[int], boxes: Sequence[Tuple[np.ndarray, np.ndarray]],
             chain: Optional[torch.nn.Sequential] = None) -> Tuple[GraphNet, float]:
    """`read_graph` and `graph_share` in one call, for a search that has nothing else to do with the graph."""
    _few_enough(boxes)                          # before the network is read
    net = read_graph(model, input_shape, boxes)
    return net, graph_share(net, boxes, chain)


def split_formula(model: torch.nn.Module, input_shape: Sequence[int], assertions: Sequence[tuple], lb: np.ndarray,
                  ub: np.ndarray, seconds: float, device="cpu") -> Tuple[str, Optional[np.ndarray], str]:
    """Decide a property with products by splits of the box over the graph of the network, with the sides of its
    comparisons as outputs (`n2v.refine.formula`).

    Args:
        model: A graph as `load_onnx` or `trace_model` returns it, in eval mode and on the processor.
        input_shape: The shape of the input tensor, with its batch axis.
        assertions: The trees of the assertions. A point is unsafe when all hold.
        lb: The lower bounds of the inputs.
        ub: The upper bounds.
        seconds: The search stops when they are over.
        device: Where the bounds are computed.

    Returns:
        "UNSAT", "SAT" or "UNKNOWN", for "SAT" a candidate, and one line on the outcome. A proof also covers a run of
        the network in 32 bits. The candidate is still to be checked with the formula itself.

    Raises:
        UnsupportedError: The network or the property has a part without bounds here, or too many choices.
    """
    try:
        rows, sets = unsafe_sets(assertions, lb, ub, GRAPH_CHOICES)
    except TooManySets as reason:
        raise UnsupportedError(str(reason)) from reason
    if not sets:
        return "UNSAT", None, "the comparisons of the property contradict each other"
    if not all(sets):
        return "UNKNOWN", None, "a part of the property has no comparison that could be refuted"
    reasons: List[str] = []
    lowered = lower_rows(model, input_shape, rows, reasons)
    if lowered is None:
        raise UnsupportedError("; ".join(reasons))
    net, both = lowered
    if not agrees(net, both, input_shape, lb, ub):
        return "UNKNOWN", None, "the values of the graph differ from those of the network"
    choose = np.eye(len(rows))
    region = Region(lb, ub, [LinearSpec(choose[list(chosen)], np.zeros(len(chosen))) for chosen in sets])
    found = verify_regions(net.on(device), [region], seconds)
    parts = f"{found.boxes} parts of the input box"
    if found.status[0] is Status.UNSAT:
        return "UNSAT", None, f"{parts} are free of unsafe points"
    if found.points[0] is not None:
        return "SAT", found.points[0], f"a counterexample after {parts}"
    return "UNKNOWN", None, parts
