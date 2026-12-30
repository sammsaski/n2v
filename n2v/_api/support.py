"""check_support: the rule of every layer of a network, read from its graph."""

from typing import Mapping, Optional

from n2v.nn.neural_network import NeuralNetwork
from n2v.nn.reach import calls_without_rule, layer_methods_and_gaps, layer_references, set_family
from n2v.reachability.registry import RULES
from n2v.results import SupportReport
from n2v.sets import Star


def check_support(model, *, method: str = 'approx', set_type: type = Star,
                  layer_methods: Optional[Mapping[str, str]] = None) -> SupportReport:
    """
    Which rule the sound reach has for each layer of a network, read from
    the graph without a run.

    The report lists every layer with n2v's reference of it, the method
    asked for it and the rule of the table for that method. A layer is a
    gap where the table has no rule for it, and where its method is exact
    while its rule is an over-approximation. Every gap is listed at once,
    where a run stops at the first.

    The rule is looked up for `set_type` and for its image form, since a
    set changes between the two on its way. A function or a method call
    that has a layer with the same meaning is listed as that layer. A call
    that the walk answers itself (a reshape, an identity) is listed without
    a rule and is no gap, and any other call is a gap. A rule can still refuse the sets that reach it.

    Args:
        model: A torch module or a NeuralNetwork.
        method: 'approx' or 'exact', the method of every layer.
        set_type: The class of the input set: Star, Zono, Box, Hexatope or
            Octatope.
        layer_methods: The method of single layers, as in `ReachConfig`.

    Returns:
        The report. Printing it shows the table.

    Raises:
        ValueError: An unknown method, or a key of `layer_methods` that is
            no layer reference of this network and no layer type.
        TypeError: torch.fx cannot trace the model.
    """
    if method not in ('approx', 'exact'):
        raise ValueError(f"method must be 'approx' or 'exact', got {method!r}")
    net = model if isinstance(model, NeuralNetwork) else NeuralNetwork(model)
    graph = net.graph
    references = layer_references(graph)
    methods, exact_gaps = layer_methods_and_gaps(
        graph, references, set_type, method, layer_methods or {})
    family = set_family(set_type)
    modules = {node.name for node in graph.graph.nodes if node.op == 'call_module'}
    refused = calls_without_rule(graph)
    layers, gaps = [], []
    for name, (reference, word) in references.items():
        asked = methods[name]
        # An exact rule holds every output, so it answers a request for approx.
        wanted = (asked, 'exact') if asked == 'approx' else (asked,)
        rule = next((RULES[(word, cls, m)] for m in wanted for cls in family
                     if (word, cls, m) in RULES), None)
        if (reference, word) in exact_gaps:
            rule = None
            gaps.append(
                f"{reference}: the rule of {word} on a {set_type.__name__} is an "
                f"over-approximation. To accept it there, pass "
                f"layer_methods={{'{reference}': 'approx'}}")
        elif rule is None and name in modules:
            gaps.append(f"{reference}: no rule for {word} on a {set_type.__name__}")
        elif name in refused:
            gaps.append(f"{reference}: no rule for the call of {word}{refused[name]}")
        layers.append((reference, word, asked, None if rule is None else rule.__name__))
    return SupportReport(not gaps, tuple(layers), tuple(gaps))
