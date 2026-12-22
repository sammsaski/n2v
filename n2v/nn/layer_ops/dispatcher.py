"""
The entry for the reachability of one layer.

reach_layer maps a list of sets through one layer. It finds the layer word
of the layer (a torch module, or a layer spec of a graph network) and looks
up the rule for that word, the class of the sets and the method in the table
of rules (n2v.reachability.registry).
"""

from dataclasses import replace
from typing import List, Optional, Tuple, Union

import numpy as np
import torch.nn as nn

from n2v.errors import UnsupportedError
from n2v.profiling import LAYER, count, is_enabled, region
from n2v.reachability.registry import RULES, layer_word
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, GraphStar, Hexatope, Octatope, Star, Zono
from n2v.sets.base import is_probabilistic
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono

# The reach methods that the entry answers.
_METHODS = ('exact', 'approx')

# The layers whose forward reads the training flag: their rules model the
# evaluation mode.
_TRAINING_WORDS = ('Dropout', 'BatchNorm')

# The set classes of the table, with the name that a refusal gives the set.
_SET_CLASSES = (Star, ImageStar, Zono, ImageZono, Box, Hexatope, Octatope, GraphStar)

# The set classes whose predicate box reach_layer makes finite.
_STAR_CLASSES = (Star, ImageStar, GraphStar)


def _set_nbytes(s) -> int:
    """Total bytes of the arrays a set stores (the memory it carries).

    tracemalloc does not see them (numpy buffers are allocated in C), so the
    profiler measures the memory from the arrays themselves. A star stores
    V, of which its center and its generators are views.
    """
    if isinstance(s, Box):
        arrays = (s.lb, s.ub)
    elif isinstance(s, _STAR_CLASSES):
        arrays = (s.V, s.C, s.d, s.predicate_lb, s.predicate_ub)
    else:
        arrays = (s.center, s.generators)
    return sum(a.nbytes for a in arrays if isinstance(a, np.ndarray))


def _table_class(input_sets: List) -> type:
    """The set class under which the rules are looked up: the exact class of
    the sets of the list. A subclass of a set class is returned as it is and
    has no rule."""
    for item in input_sets:
        if is_probabilistic(item):
            raise TypeError(
                f"{type(item).__name__} is a probabilistic set; sound reach "
                f"does not take one")
    for item in input_sets:
        if not isinstance(item, _SET_CLASSES):
            raise TypeError(
                f"Unsupported set type: {type(item).__name__}. "
                f"Supported: Star, ImageStar, Zono, ImageZono, Box, Hexatope, Octatope, GraphStar"
            )
    set_class = type(input_sets[0])
    for position, item in enumerate(input_sets):
        if type(item) is not set_class:
            raise UnsupportedError(
                f"reach_layer takes one set type per call; set 0 is a "
                f"{set_class.__name__} and set {position} is a {type(item).__name__}")
    return set_class


def _check_layer(layer) -> None:
    """Refuses a layer that computes another function than the one its rule
    models: a subclass whose forward is not the forward of the class it
    derives from; a layer that carries a forward on the instance; a layer
    with a forward hook or a forward pre-hook, or with torch's global hooks
    set; a
    Dropout or a BatchNorm in training mode. A layer that no rule answers is
    left to the table, and so is a layer spec of a graph network, which is
    no torch module: it holds the parameters that its rule reads, and no
    forward."""
    if not isinstance(layer, nn.Module):
        return
    word = layer_word(layer)
    if word is None and not isinstance(layer, nn.Sequential):
        return
    cls = type(layer)
    forwards = [k for k in cls.__mro__ if k is not nn.Module and 'forward' in vars(k)]
    if len(forwards) > 1:
        stock = forwards[-1].forward
        base = next(k for k in cls.__mro__ if getattr(k, 'forward', None) is stock)
        raise UnsupportedError(
            f"{cls.__name__} is a subclass of {base.__name__} that defines its own forward; "
            f"the rule of {base.__name__} models the forward of {base.__name__} only")
    if 'forward' in vars(layer):
        raise UnsupportedError(
            f"this {cls.__name__} carries a forward of its own on the instance; "
            f"the rule of {cls.__name__} models the forward of the class only")
    if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
        raise UnsupportedError(
            "torch's global forward hooks are set; they change the function of every layer, "
            "which no rule models")
    if layer._forward_pre_hooks or layer._forward_hooks:
        raise UnsupportedError(
            f"{type(layer).__name__} has a forward hook; the rule models the layer without it")
    if word in _TRAINING_WORDS and layer.training:
        raise UnsupportedError(
            f"{type(layer).__name__} is in training mode, where it computes another function than "
            f"the rule models; call .eval() on the network first")


def with_finite_predicate_box(s: Union[Star, ImageStar, GraphStar],
                              lp_solver) -> Tuple[Union[Star, ImageStar, GraphStar], bool]:
    """The star over a finite predicate box, or the report that it is proven
    empty, as its method with_finite_predicate_box answers.

    A star that is left out as empty turns into a proof of the property, so
    the report is not taken alone: where a point of the star is found and
    checked, the report is wrong and the call refuses.

    Raises:
        ValueError: The star has no proven finite predicate box, or it is
            reported empty and a point of it is found.
    """
    finite, empty = s.with_finite_predicate_box(lp_solver=lp_solver)
    if empty:
        flat = s if isinstance(s, Star) else s.to_star()
        if flat._has_checked_point():
            raise ValueError(
                "A star was reported empty, and a point of it satisfies every row and bound")
    return finite, empty


def with_finite_predicate_boxes(input_sets: List, lp_solver) -> Tuple[List, List[int]]:
    """The stars of the list (Star, ImageStar, GraphStar), each over a finite
    predicate box (with_finite_predicate_box); a star proven empty is left
    out. A star whose box is finite is kept as it is, with no LP; the sets
    of the other classes are returned as they are.

    Returns:
        The sets, and the place each of them had in input_sets.

    Raises:
        ValueError: A star has no proven finite predicate box, or it is
            reported empty and a point of it is found.
    """
    out, kept = [], []
    for place, s in enumerate(input_sets):
        if isinstance(s, _STAR_CLASSES) and not (
                s.predicate_lb is not None and s.predicate_ub is not None
                and np.isfinite(s.predicate_lb).all() and np.isfinite(s.predicate_ub).all()):
            s, empty = with_finite_predicate_box(s, lp_solver)
            if empty:
                continue
        out.append(s)
        kept.append(place)
    return out, kept


def reach_layer(
    layer,
    input_sets: List,
    method: str = 'exact',
    *,
    node: Optional[NodeInputs] = None,
    options: Optional[RuleOptions] = None,
) -> List:
    """
    Compute the reachable sets of one layer.

    The rule is chosen by the layer, by the class of the input sets and by
    the method. An exact rule holds every output, so it also answers a
    request for approx where the layer has no approximate rule; a request
    for exact where the layer only has an approximate rule is refused.
    Before the rule runs, every Star, ImageStar and GraphStar whose
    predicate box is missing or not finite gets a finite box, found with the
    LP solver of options; a star proven empty is left out, with its piece
    of every operand of node that is paired with the sets, and when every
    star is proven empty the result is the empty list. A Sequential is
    answered child by child: the bounds in node describe the input of the
    container and go to no child, and the walk stops at the first empty
    result.

    Args:
        layer: The layer, a torch module (nn.Linear, nn.ReLU, nn.Conv2d, a
            module of a converted ONNX file, ...) or a layer spec of a graph
            network (GCNLayerSpec, SAGELayerSpec, GINELayerSpec,
            GlobalAddPoolSpec, GlobalMeanPoolSpec of n2v.utils.gnn_loader).
        input_sets: The input sets, all of one class (Star, ImageStar, Zono,
            ImageZono, Box, Hexatope, Octatope or GraphStar).
        method: 'exact' or 'approx'.
        node: What the node of the layer carries besides the sets: its
            other operands, its constants and plain arguments, the tracked
            tensor shapes and the bounds of its input. None means none.
        options: The options of the rules. None means the defaults.

    Returns:
        The output sets.

    The refusals, in the order the entry checks them:

    Raises:
        ValueError: The method is not 'exact' or 'approx', or the list of
            input sets is empty.
        TypeError: An input set is a probabilistic set, or an item of the
            list is no set.
        UnsupportedError: The input sets are not all of one class; the
            layer's class is a subclass that defines its own forward;
            torch's global forward hooks are set, or the layer has a forward
            hook or a forward pre-hook that is not n2v's own; the layer is a
            Dropout or a BatchNorm in training mode.
        ValueError: A star of the list has no proven finite predicate box.
        UnsupportedError: No rule exists for the layer and the set class, or
            the method is 'exact' and the layer's rule is an over-approximation.
    """

    if method not in _METHODS:
        raise ValueError(
            f"Unknown reach method {method!r}. Valid methods: "
            f"{', '.join(repr(name) for name in _METHODS)}.")
    if not input_sets:
        raise ValueError("reach_layer needs at least one input set; got an empty list")

    set_class = _table_class(input_sets)
    _check_layer(layer)
    node = NodeInputs() if node is None else node
    options = RuleOptions() if options is None else options

    # Per-layer profiling region (a true no-op when profiling is disabled).
    with region(type(layer).__name__, LAYER, layer_type=type(layer).__name__):
        count("n_sets_in", len(input_sets))

        given = len(input_sets)
        input_sets, kept = with_finite_predicate_boxes(input_sets, options.lp_solver)
        if len(kept) < given:
            # An operand that is paired with the sets piece by piece loses
            # the pieces of the stars that were left out.
            node = replace(node, operands=tuple(
                [operand[place] for place in kept] if isinstance(operand, list) else operand
                for operand in node.operands))
        out = _apply_rule(layer, input_sets, set_class, method, node, options) if input_sets else []

        count("n_sets_out", len(out))
        # Memory carried out of this layer (the n2v-meaningful peak driver).
        if is_enabled():
            count("set_bytes_out", sum(_set_nbytes(s) for s in out))
        return out


def _find_rule(layer, set_class: type, method: str):
    """The rule of the table for the layer, the set class and the method, or
    None. An exact rule holds every output, so it answers a request for
    approx where the table has no approximate rule."""
    word = layer_word(layer)
    rule = RULES.get((word, set_class, method))
    if rule is None and method == 'approx':
        rule = RULES.get((word, set_class, 'exact'))
    return rule


def rule_name(layer, input_sets: List, method: str) -> Optional[str]:
    """The name of the rule that reach_layer runs for the layer on the sets
    under the method, such as relu_star_exact; None where the table has no
    rule (a container of layers included, whose children each have their
    own)."""
    rule = _find_rule(layer, _table_class(input_sets), method)
    return None if rule is None else getattr(rule, '__name__', repr(rule))


def _apply_rule(layer, input_sets: List, set_class: type, method: str, node: NodeInputs,
                options: RuleOptions) -> List:
    """Find the rule for the layer, the set class and the method, and apply it."""
    word = layer_word(layer)

    if word is None and isinstance(layer, nn.Sequential):
        # The bounds of the call bound the input of the container, which is
        # the input of no later child; no child gets them.
        child_node = replace(node, bounds=None)
        current_sets = input_sets
        for sublayer in layer:
            current_sets = reach_layer(sublayer, current_sets, method, node=child_node, options=options)
            if not current_sets:
                # The input was proven empty; so is the output of every later child.
                return current_sets
        return current_sets

    rule = _find_rule(layer, set_class, method)
    if rule is None:
        if (word, set_class, 'approx') in RULES:
            raise UnsupportedError(
                f"method='exact' has no rule for {type(layer).__name__} on a "
                f"{set_class.__name__}: its rule is an over-approximation. Use method='approx' "
                f"for this layer; in a network, pass layer_methods={{'{word}': 'approx'}}")
        raise UnsupportedError(
            f"{set_class.__name__} reachability not implemented "
            f"for layer type: {type(layer).__name__}"
        )
    return rule(layer, input_sets, node, options)
