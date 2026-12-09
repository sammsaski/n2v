"""
The entry for the reachability of one layer.

reach_layer maps a list of sets through one layer. It finds the layer word
of the module and looks up the rule for that word, the class of the sets and
the method in the table of rules (n2v.reachability.registry).
"""

import warnings
from dataclasses import replace
from typing import List, Optional

import numpy as np
import torch.nn as nn

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.profiling import LAYER, count, is_enabled, region
from n2v.reachability.registry import RULES, layer_word
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Hexatope, Octatope, Star, Zono
from n2v.sets.base import is_probabilistic
from n2v.sets.image_star import ImageStar
from n2v.sets.image_zono import ImageZono
from n2v.utils.model_preprocessing import cast_input_to_weight_dtype, cast_output_to_network_dtype

# The arrays of a set that make up the memory it carries. tracemalloc does not
# see them (numpy buffers are allocated in C), so the profiler measures the
# memory from the arrays themselves. An attribute that a set does not have is
# skipped.
_SET_ARRAY_ATTRS = (
    "V", "C", "d", "c", "lb", "ub", "predicate_lb", "predicate_ub",
    "center", "generators",
)

# The reach methods that the entry answers.
_METHODS = ('exact', 'approx')

# The layers whose forward reads the training flag: their rules model the
# evaluation mode.
_TRAINING_WORDS = ('Dropout', 'BatchNorm')

# The set classes of the table, with the name that a refusal gives the set.
_SET_CLASSES = (Star, ImageStar, Zono, ImageZono, Box, Hexatope, Octatope)

# Where only an approximate rule exists and the exact method is asked for,
# the approximate rule answers. For these layer words on a star, a warning
# says so.
_WARNS_UNDER_EXACT = ('Sigmoid', 'Tanh', 'Softmax')


def _set_nbytes(s) -> int:
    """Total bytes of a set's representation arrays (the memory it carries)."""
    total = 0
    for attr in _SET_ARRAY_ATTRS:
        arr = getattr(s, attr, None)
        if isinstance(arr, np.ndarray):
            total += arr.nbytes
    return total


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
                f"Supported: Star, ImageStar, Zono, ImageZono, Box, Hexatope, Octatope"
            )
    set_class = type(input_sets[0])
    for position, item in enumerate(input_sets):
        if type(item) is not set_class:
            raise UnsupportedError(
                f"reach_layer takes one set type per call; set 0 is a "
                f"{set_class.__name__} and set {position} is a {type(item).__name__}")
    return set_class


def _check_layer(layer: nn.Module) -> None:
    """Refuses a layer that computes another function than the one its rule
    models: a subclass whose forward is not the forward of the class it
    derives from; a layer that carries a forward on the instance; a layer
    with a forward hook or a forward pre-hook other
    than n2v's own two cast hooks, or with torch's global hooks set; a
    Dropout or a BatchNorm in training mode. A layer that no rule answers is
    left to the table."""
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
    if (any(hook is not cast_input_to_weight_dtype for hook in layer._forward_pre_hooks.values())
            or any(hook is not cast_output_to_network_dtype for hook in layer._forward_hooks.values())):
        raise UnsupportedError(
            f"{type(layer).__name__} has a forward hook that is not n2v's own; "
            f"the rule models the layer without it")
    if word in _TRAINING_WORDS and layer.training:
        raise UnsupportedError(
            f"{type(layer).__name__} is in training mode, where it computes another function than "
            f"the rule models; call .eval() on the network first")


def _with_finite_predicate_boxes(input_sets: List, set_class: type, lp_solver) -> List:
    """The stars of the list, each over a finite predicate box; a star proven
    empty is left out. A star whose box is finite is kept as it is, with no
    LP; the sets of the other classes are returned as they are.

    Raises:
        ValueError: A star has no proven finite predicate box.
    """
    if set_class not in (Star, ImageStar):
        return input_sets
    out = []
    for s in input_sets:
        if (s.predicate_lb is not None and s.predicate_ub is not None
                and np.isfinite(s.predicate_lb).all() and np.isfinite(s.predicate_ub).all()):
            out.append(s)
            continue
        star, empty = s.with_finite_predicate_box(lp_solver=lp_solver)
        if not empty:
            out.append(star)
    return out


def reach_layer(
    layer: nn.Module,
    input_sets: List,
    method: str = 'exact',
    *,
    node: Optional[NodeInputs] = None,
    options: Optional[RuleOptions] = None,
) -> List:
    """
    Compute the reachable sets of one layer.

    The rule is chosen by the layer, by the class of the input sets and by
    the method. Where the layer has no rule of the method for that set, its
    other rule answers: an exact rule under approx, and an approximate rule
    under exact. Before the rule runs, every Star and ImageStar whose
    predicate box is missing or not finite gets a finite box, found with the
    LP solver of options; a star proven empty is left out, and when every
    star is proven empty the result is the empty list. A Sequential is
    answered child by child: the bounds in node describe the input of the
    container and go to no child, and the walk stops at the first empty
    result.

    Args:
        layer: The layer, a torch module (nn.Linear, nn.ReLU, nn.Conv2d, a
            module of a converted ONNX file, ...).
        input_sets: The input sets, all of one class (Star, ImageStar, Zono,
            ImageZono, Box, Hexatope or Octatope).
        method: 'exact' or 'approx'.
        node: What the network says about the layer's node: the bounds of
            its input and the constants of an ONNX Resize. None means none.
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
        UnsupportedError: No rule exists for the layer and the set class.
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

        input_sets = _with_finite_predicate_boxes(input_sets, set_class, options.lp_solver)
        out = _apply_rule(layer, input_sets, set_class, method, node, options) if input_sets else []

        count("n_sets_out", len(out))
        # Memory carried out of this layer (the n2v-meaningful peak driver).
        if is_enabled():
            count("set_bytes_out", sum(_set_nbytes(s) for s in out))
        return out


def _apply_rule(layer: nn.Module, input_sets: List, set_class: type, method: str, node: NodeInputs,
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

    rule = RULES.get((word, set_class, method))
    if rule is None:
        rule = RULES.get((word, set_class, 'approx')) or RULES.get((word, set_class, 'exact'))
        if rule is None:
            raise UnsupportedError(
                f"{set_class.__name__} reachability not implemented "
                f"for layer type: {type(layer).__name__}"
            )
        if method == 'exact' and word in _WARNS_UNDER_EXACT and set_class in (Star, ImageStar):
            if word != 'Softmax':
                # The rules of Sigmoid and Tanh refuse an unknown solver. They do so before the warning.
                resolve_lp_solver(options.lp_solver)
            warnings.warn(f"{word} does not support exact method; using approx.")
    return rule(layer, input_sets, node, options)
