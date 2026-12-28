"""
The rules of a NeuralODE layer, x -> x(T) with x' = f(x) and x(0) = x.

The set holds the solution of the equation itself. The forward of the layer
is a numerical solution, whose error `tolerance` controls. With a tolerance
looser than the default its output can lie outside the set, so nonlinear
dynamics with such a tolerance are refused.

With Linear layers only, f(x) = A x + c and the layer is the affine map
x -> exp(A T) x + (the integral of exp(A s) c), so the image of a star or a
zonotope is exact in real arithmetic. The error of the computed exponential
and of the product of the weights goes into the rounding radius.

With Tanh or Sigmoid layers the flow is linearized once per substep
(n2v.reachability.ode.flow), and the result has one more predicate variable
per entry.

A layer acts on the last axis of its input, as a Linear does, so image sets
and tensors of several rows are refused in the same way.
"""

from typing import List

from n2v.errors import UnsupportedError
from n2v.nn.layer_ops.linear_reach import _refuse_rows
from n2v.nn.neural_ode import DEFAULT_TOLERANCE, NeuralODE
from n2v.reachability.ode.dynamics import NetworkDynamics, affine_parts
from n2v.reachability.ode.flow import LinearFlow, NonlinearFlow
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, ImageStar, ImageZono, Star, Zono


def flow_of(layer: NeuralODE, substeps: int):
    """The flow of the layer, for the sets at its end and in between.

    Raises:
        UnsupportedError: The forward of nonlinear dynamics is solved with a
            tolerance looser than the default.
    """
    if layer.is_linear:
        return LinearFlow(*affine_parts(layer.layers()), layer.time, substeps)
    layers = layer.layers()
    if not layer.tolerance <= DEFAULT_TOLERANCE:
        raise UnsupportedError(f"This NeuralODE has tolerance={layer.tolerance:g}, looser than the default "
                               f"{DEFAULT_TOLERANCE:g}. The sets hold the exact solution, and the output of such a coarse "
                               f"solve can lie outside them. Set tolerance = {DEFAULT_TOLERANCE:g} on the layer first")
    size = next(part.in_features for part in layers if hasattr(part, 'in_features'))
    return NonlinearFlow(NetworkDynamics(layers), size, layer.time, substeps)


def _ends(layer: NeuralODE, sets: List, node: NodeInputs, rule: str) -> List[Star]:
    """The star at the end of the flow for each set."""
    flow = flow_of(layer, 1 if layer.is_linear else layer.substeps)
    n = flow.num_states
    for s in sets:
        if isinstance(s, (ImageStar, ImageZono)):
            raise UnsupportedError(f"{rule} does not answer a NeuralODE on an {type(s).__name__}. Put a Flatten in "
                                   f"front of the layer")
        if s.dim != n:
            raise ValueError(f"The NeuralODE takes {n} entries, and the set has {s.dim}")
    _refuse_rows(sets, node, n, n, rule)
    # Linear dynamics take one part, and nonlinear ones skip the sets in between.
    options = {} if layer.is_linear else {'between': False}
    return [flow.reach(s if isinstance(s, Star) else s.to_star(), **options)[0] for s in sets]


def _zonos(stars: List[Star]) -> List[Zono]:
    """The stars as zonotopes. They come from zonotopes, so their only constraints are the ranges of the variables,
    which are [-1, 1]."""
    return [Zono._trusted(star.V[:, :1], star.V[:, 1:], rounding_radius=star.rounding_radius) for star in stars]


def linear_neural_ode_star_exact(layer: NeuralODE, sets: List[Star], node: NodeInputs,
                                 options: RuleOptions) -> List[Star]:
    """The image of each star under the flow of affine dynamics, exact in
    real arithmetic, over the predicate variables of the input."""
    return _ends(layer, sets, node, 'linear_neural_ode_star_exact')


def linear_neural_ode_zono_exact(layer: NeuralODE, sets: List[Zono], node: NodeInputs,
                                 options: RuleOptions) -> List[Zono]:
    """The image of each zonotope under the flow of affine dynamics, exact
    in real arithmetic."""
    return _zonos(_ends(layer, sets, node, 'linear_neural_ode_zono_exact'))


def linear_neural_ode_box_approx(layer: NeuralODE, sets: List[Box], node: NodeInputs,
                                 options: RuleOptions) -> List[Box]:
    """The smallest box around the image of each box under the flow of
    affine dynamics, up to rounding."""
    return [Box(*star.estimate_bounds()) for star in _ends(layer, sets, node, 'linear_neural_ode_box_approx')]


def neural_ode_star_approx(layer: NeuralODE, sets: List[Star], node: NodeInputs,
                           options: RuleOptions) -> List[Star]:
    """A star that holds the image of each star under the flow. It keeps the
    predicate variables and constraints of the input and has one more
    variable per entry.

    Raises:
        UnsupportedError: The dynamics hold a layer other than Linear, Tanh
            and Sigmoid.
        SetGrowthError: No bounded set was found; more substeps can help.
    """
    return _ends(layer, sets, node, 'neural_ode_star_approx')


def neural_ode_zono_approx(layer: NeuralODE, sets: List[Zono], node: NodeInputs,
                           options: RuleOptions) -> List[Zono]:
    """As neural_ode_star_approx, for zonotopes."""
    return _zonos(_ends(layer, sets, node, 'neural_ode_zono_approx'))


def neural_ode_box_approx(layer: NeuralODE, sets: List[Box], node: NodeInputs,
                          options: RuleOptions) -> List[Box]:
    """As neural_ode_star_approx, with the bounds of the star as the box."""
    return [Box(*star.estimate_bounds()) for star in _ends(layer, sets, node, 'neural_ode_box_approx')]
