"""
What every layer rule receives.

A layer rule (a kernel) maps a list of sets through one operation of a
network. Every rule has the same signature:

    rule(layer, sets, node, options) -> list of sets

layer is the module of the node. sets is the list of input sets: the first
operand of the node, or, where that operand is a constant, the first operand
that is a set. node is a NodeInputs: what the node carries besides these
sets. options is a RuleOptions: the options of the run.

A node of several outputs (Split) has rules that return one list of sets per
output instead.

A rule is named <layer>_<set>_<method>. The method word says what the rule
returns in real arithmetic: exact for the image of the set, approx for a set
that holds the image.
"""

from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class NodeInputs:
    """What a rule receives from its node besides its sets.

    Attributes:
        operands: The other operands of the node, in the order of the node.
            Each is a list of sets, piece k of it paired with piece k of the
            rule's sets, or a constant array.
        position: The place of the rule's sets among the operands of the
            node: 0 unless constants stand in front of them (c - x).
        shapes: The tracked shape of the tensor of the rule's sets, then of
            each of the other operands in order. Empty when the shape of
            one of them is not tracked.
        feeds_image: Whether a node that reads the result takes an image (a
            convolution or a pooling). A Reshape then returns an image set
            for a target (1, C, H, W).
        constants: The constants of the graph that belong to this node, by
            name.
        arguments: The arguments of the call that are not tensors, by name.
        bounds: Bounds of the node's input from the bounds pass, or None.
        dtype: The type of the input tensor at this node, or None if
            unknown. A rule reads it when the network writes a constant
            of its own into the tensor.
    """

    operands: Tuple = ()
    position: int = 0
    shapes: Tuple = ()
    feeds_image: bool = False
    constants: Mapping[str, Any] = field(default_factory=dict)
    arguments: Mapping[str, Any] = field(default_factory=dict)
    bounds: Any = None
    dtype: Optional[str] = None


# The relaxations of the approximate ReLU rule of a star.
RELAX_METHODS = ('standard', 'range', 'area', 'bound')
# How the approximate rules of a star enclose a smooth function.
SMOOTH_METHODS = ('standard', 'band')


def check_smooth_method(smooth_method: str) -> None:
    """Raise ValueError for a smooth_method that is not one of SMOOTH_METHODS."""
    if smooth_method not in SMOOTH_METHODS:
        raise ValueError(f"smooth_method must be one of {SMOOTH_METHODS}, got {smooth_method!r}")


def check_relaxation(relax_method: str, relax_factor: Optional[float]) -> None:
    """
    Refuse relaxation options that the approximate ReLU rule cannot read.

    Args:
        relax_method: One of RELAX_METHODS.
        relax_factor: None with 'standard'; a number in (0, 1] with 'range',
            'area' or 'bound'.

    Raises:
        ValueError: An unknown relax_method; a factor given with 'standard',
            which never reads it; no factor, or one that is no number in
            (0, 1], with 'range', 'area' or 'bound'.
    """
    if relax_method not in RELAX_METHODS:
        raise ValueError(f"relax_method must be one of {RELAX_METHODS}, got {relax_method!r}")
    if relax_method == 'standard':
        if relax_factor is not None:
            raise ValueError(
                f"relax_factor={relax_factor!r} has no meaning with relax_method='standard', "
                f"which solves no LP; give it with 'range', 'area' or 'bound'")
        return
    if isinstance(relax_factor, bool) or not isinstance(relax_factor, (int, float)) \
            or not 0.0 < relax_factor <= 1.0:
        raise ValueError(
            f"relax_method={relax_method!r} needs relax_factor in (0, 1], the share of the "
            f"crossing neurons relaxed without an LP; got {relax_factor!r}. For the exact rule "
            f"at a layer, give that layer the method 'exact'")


def check_kan_options(kan_split, kan_max_stars, kan_tighten) -> None:
    """
    Refuse options that the star rules of a KAN layer cannot read.

    Raises:
        ValueError: kan_split or kan_tighten is not True, False or None, or
            kan_max_stars is no integer of at least 1.
    """
    for name, value in (('kan_split', kan_split), ('kan_tighten', kan_tighten)):
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{name} must be True, False or None, got {value!r}")
    if kan_max_stars is not None and (isinstance(kan_max_stars, bool) or not isinstance(kan_max_stars, Integral)
                                      or kan_max_stars < 1):
        raise ValueError(f"kan_max_stars must be an integer of at least 1, got {kan_max_stars!r}")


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
        relax_method: How the approximate ReLU rule of a star bounds the
            crossing neurons: 'standard' from the interval estimate alone,
            'range', 'area' or 'bound' with LP bounds for a share of them,
            ranked by that measure.
        relax_factor: With 'range', 'area' or 'bound', the share of the
            crossing neurons relaxed without an LP, in (0, 1]. None with
            'standard', which solves no LP.
        smooth_method: How the approximate rules of a star enclose a smooth
            function: 'standard', each rule in its own way, or 'band', the
            affine map around the middle of the ranges plus a bound of the
            rest (n2v.reachability.layers._band).
        solver: The range query that the ReLU rule of a Hexatope or an
            Octatope uses to decide the side of a neuron; None for the
            interval estimate.
        ranges: How the rule of a product of two sets, the softmax rule of
            an attention block and the rules under smooth_method 'band'
            read the range of each entry of a star:
            'estimate' for the interval estimate over the bounds of the
            star's variables, 'lp' for one pair of LPs per entry.
        kan_split: Whether the approximate rule of a KAN layer cuts a star
            at the knots before it relaxes the edges; None means no.
        kan_max_stars: The largest number of stars that a KAN layer makes
            of one star; None for the default of the rule.
        kan_tighten: Whether the approximate rule of a KAN layer also bounds
            each relaxed edge by its own range; None does so for layers
            with few relaxed edges.
        verbose: Whether a rule reports its progress.
    """

    lp_solver: Optional[str] = None
    parallel: Optional[bool] = None
    n_workers: Optional[int] = None
    relax_factor: Optional[float] = None
    relax_method: str = 'standard'
    smooth_method: str = 'standard'
    solver: Optional[str] = None
    ranges: str = 'estimate'
    kan_split: Optional[bool] = None
    kan_max_stars: Optional[int] = None
    kan_tighten: Optional[bool] = None
    verbose: bool = False

    def __post_init__(self):
        check_relaxation(self.relax_method, self.relax_factor)
        check_kan_options(self.kan_split, self.kan_max_stars, self.kan_tighten)
        check_smooth_method(self.smooth_method)
