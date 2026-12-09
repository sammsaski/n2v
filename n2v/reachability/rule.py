"""
What every layer rule receives.

A layer rule (a kernel) maps a list of sets through one operation of a
network. Every rule has the same signature:

    rule(layer, sets, node, options) -> list of sets

layer is the module of the node, or None where the operation has no module.
sets is the list of input sets, the first operand of the node. node is a
NodeInputs: what the node carries besides its first operand. options is a
RuleOptions: the options of the run.

A rule is named <layer>_<set>_<method>. The method word says what the rule
returns in real arithmetic: exact for the image of the set, approx for a set
that holds the image.
"""

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class NodeInputs:
    """What a rule receives from its node besides the sets of the first
    operand.

    Attributes:
        operands: The further operands of the node, in order. Each is a list
            of sets or a constant array.
        shapes: The tracked shape of each operand's tensor, the first
            operand first. Empty when no shape is tracked.
        constants: The constants of the graph that belong to this node, by
            name.
        arguments: The arguments of the call that are not tensors, by name.
        bounds: Bounds of the node's input from the bounds pass, or None.
    """

    operands: Tuple = ()
    shapes: Tuple = ()
    constants: Mapping[str, Any] = field(default_factory=dict)
    arguments: Mapping[str, Any] = field(default_factory=dict)
    bounds: Any = None


@dataclass(frozen=True)
class RuleOptions:
    """The options of a run that a rule can read.

    Attributes:
        lp_solver: Name of the LP solver, or None for the solver of the
            settings (n2v.config).
        parallel: Whether a rule may use worker processes; None leaves the
            choice to the settings.
        n_workers: Number of worker processes; None leaves the choice to the
            settings.
        relax_factor: Share of the crossing neurons that the approximate
            ReLU rule of a star relaxes without an LP, between 0 and 1.
        relax_method: Which crossing neurons that rule relaxes first.
        solver: The range query that the ReLU rule of a Hexatope or an
            Octatope uses to decide the side of a neuron; None for the
            interval estimate.
        ranges: How the rule of a product of two sets and the softmax rule
            of an attention block read the range of each entry of a star:
            'estimate' for the interval estimate over the bounds of the
            star's variables, 'lp' for one pair of LPs per entry.
        verbose: Whether a rule reports its progress.
    """

    lp_solver: Optional[str] = None
    parallel: Optional[bool] = None
    n_workers: Optional[int] = None
    relax_factor: float = 0.5
    relax_method: str = 'standard'
    solver: Optional[str] = None
    ranges: str = 'estimate'
    verbose: bool = False
