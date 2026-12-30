"""
The rules of a Linear layer, x -> W x + b, on the flat set types.

Every rule but the Box rule maps the center and the generators of each set
by W and b and keeps the predicate variables of the set with their
constraints: the image of c + V a is (W c + b) + (W V) a over the same
variables. The Box rule returns the smallest box around the image. The
set's own affine_map does the arithmetic. The weight and the bias are read
as float64 numbers, which hold every float16, bfloat16, float32 and float64
value exactly, so a rule maps the function that the stored parameters
define.
An empty set is mapped like any other, and a set of dimension 0 under a
Linear with no input features goes to the point b.

A tracked input shape with several rows over its last axis stands for a
tensor of which torch maps every row. The flat set holds the rows one after
the other, so the map of the set is the block diagonal matrix with W once
per row, with b repeated.

An image set is refused: it stores its entries in height, width, channel
order, and torch applies a Linear to the last axis of the (1, C, H, W)
tensor that the set stands for.
"""

from math import prod
from typing import List

import numpy as np
import torch.nn as nn

from n2v.errors import UnsupportedError
from n2v.reachability.layers._parameters import float64_params
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.sets import Box, Hexatope, ImageStar, ImageZono, Octatope, Star, Zono


def _row_count(sets: List, node: NodeInputs, in_features: int, out_features: int,
               rule: str) -> int:
    """The number of rows over the last axis of the tracked input shape, each
    of which the layer maps. 1 for a set without a shape, and for a shape
    whose entry count is not the dimension of every set, which does not
    describe these sets.

    Raises:
        UnsupportedError: Several rows whose length is not in_features, on
            which torch cannot apply the layer.
    """
    shape = node.shapes[0] if node.shapes else None
    if not shape or not sets:
        return 1
    shape = tuple(int(size) for size in shape)
    rows = prod(shape[:-1])
    if rows <= 1 or any(s.dim != prod(shape) for s in sets):
        return 1
    if shape[-1] != in_features:
        raise UnsupportedError(
            f"{rule} does not answer Linear({in_features}, {out_features}) on a "
            f"{type(sets[0]).__name__} of the tensor of shape {shape}: torch cannot apply it, "
            f"since the last axis has {shape[-1]} entries and the layer takes {in_features}.")
    return rows


def _refuse_rows(sets: List, node: NodeInputs, in_features: int, out_features: int,
                 rule: str) -> None:
    """Refuse a tracked input shape with several rows over its last axis, for
    a layer whose rule maps one row (a KAN layer, a neural ODE)."""
    rows = _row_count(sets, node, in_features, out_features, rule)
    if rows > 1:
        raise UnsupportedError(
            f"{rule} does not answer a layer from {in_features} to {out_features} entries on a "
            f"{type(sets[0]).__name__} of the tensor of shape {tuple(node.shapes[0])}: torch applies "
            f"it to each of the {rows} rows of the last axis, which the rule does not model.")


def _map_each(layer: nn.Linear, sets: List, node: NodeInputs, rule: str) -> List:
    """The image of every set of the list under the layer's map, in the
    order of the list; the one loop of the five rules, named by `rule` in
    a refusal."""
    weight, bias = float64_params(layer)
    # For a float64 layer on the CPU these arrays are the parameters' own
    # storage; nothing below writes into them.
    W = weight.numpy()
    b = None if bias is None else bias.numpy()
    out_features, in_features = W.shape
    for s in sets:
        if isinstance(s, (ImageStar, ImageZono)):
            raise UnsupportedError(
                f"{rule} does not answer Linear({in_features}, {out_features}) on an "
                f"{type(s).__name__} of (height, width, channels) = "
                f"({s.height}, {s.width}, {s.num_channels}): torch applies a Linear to the last "
                f"axis of the (1, C, H, W) tensor the set stands for, which no rule models. Put "
                f"a Flatten in front of the Linear, or give a flat set of the tensor in torch's "
                f"order.")
    rows = _row_count(sets, node, in_features, out_features, rule)
    if rows > 1:
        W = np.kron(np.eye(rows), W)
        b = None if b is None else np.tile(b, rows)
    # A list of stars maps in one pass, which prepares the rounding of W
    # and b once.
    if sets and all(type(s) is Star for s in sets):
        return Star._affine_map_each(sets, W, b)
    return [s.affine_map(W, b) for s in sets]


def linear_star_exact(layer: nn.Linear, sets: List[Star], node: NodeInputs,
                      options: RuleOptions) -> List[Star]:
    """The image of each star under x -> W x + b, exact in real arithmetic.

    Args:
        layer: The nn.Linear; its weight and bias are read as float64.
        sets: The input stars.
        node: node.shapes[0], the tracked shape of the input tensor, is read
            when given; nothing else.
        options: Not read. A star without a predicate box makes the map
            solve LPs for the size of its variables; those use the solver
            of the settings (n2v.config), not options.lp_solver.

    Returns:
        One star per input star, in the order of the list, over the input's
        predicate variables and constraints. On a direct call, a star whose
        predicate box is not finite is answered with a rounding radius of
        +inf in every entry that an unbounded variable reaches.

    Raises:
        UnsupportedError: A set of the list is an ImageStar or an ImageZono,
            or the tracked shape has several rows of another length than the
            layer takes.
        ValueError: The weight does not have one column per entry of a
            star, the weight or the bias holds NaN or an infinite entry, or
            an entry of the image overflows.

    Star.affine_map computes the new arrays in float64 and adds a bound on
    their rounding to the result's rounding radius, so the result with its
    radius holds the exact image of the stored star under the stored
    parameters.
    """
    return _map_each(layer, sets, node, 'linear_star_exact')


def linear_zono_exact(layer: nn.Linear, sets: List[Zono], node: NodeInputs,
                      options: RuleOptions) -> List[Zono]:
    """The image of each zonotope under x -> W x + b, exact in real
    arithmetic.

    Args:
        layer: The nn.Linear; its weight and bias are read as float64.
        sets: The input zonotopes.
        node: node.shapes[0], the tracked shape of the input tensor, is read
            when given; nothing else.
        options: Not read.

    Returns:
        One zonotope per input zonotope, in the order of the list.

    Raises:
        UnsupportedError: A set of the list is an ImageStar or an ImageZono,
            or the tracked shape has several rows of another length than the
            layer takes.
        ValueError: The weight does not have one column per entry of a
            zonotope, the weight or the bias holds NaN or an infinite entry,
            or an entry of the image overflows.

    Zono.affine_map computes the new arrays in float64 and adds a bound on
    their rounding to the result's rounding radius, so the result with its
    radius holds the exact image of the stored zonotope under the stored
    parameters.
    """
    return _map_each(layer, sets, node, 'linear_zono_exact')


def linear_box_approx(layer: nn.Linear, sets: List[Box], node: NodeInputs,
                      options: RuleOptions) -> List[Box]:
    """The smallest box around the image of each box under x -> W x + b,
    every bound rounded outward.

    The box equals the image, up to the outward rounding, when every row
    and every column of W has at most one nonzero entry; in general it is
    larger.

    Args:
        layer: The nn.Linear; its weight and bias are read as float64.
        sets: The input boxes.
        node: node.shapes[0], the tracked shape of the input tensor, is read
            when given; nothing else.
        options: Not read.

    Returns:
        One box per input box, in the order of the list. An infinite end of
        a box with a nonzero weight, an infinite weight or bias, or a bound
        that overflows gives an infinite bound.

    Raises:
        UnsupportedError: A set of the list is an ImageStar or an ImageZono,
            or the tracked shape has several rows of another length than the
            layer takes.
        ValueError: The weight does not have one column per entry of a box,
            or the weight or the bias holds NaN.

    Box.affine_map rounds every bound outward, so each box holds the exact
    image of the stored box under the stored parameters; a box carries no
    rounding radius.
    """
    return _map_each(layer, sets, node, 'linear_box_approx')


def linear_hexatope_exact(layer: nn.Linear, sets: List[Hexatope], node: NodeInputs,
                          options: RuleOptions) -> List[Hexatope]:
    """The image of each Hexatope under x -> W x + b, exact in real
    arithmetic.

    Args:
        layer: The nn.Linear; its weight and bias are read as float64.
        sets: The input Hexatopes.
        node: node.shapes[0], the tracked shape of the input tensor, is read
            when given; nothing else.
        options: Not read.

    Returns:
        One Hexatope per input Hexatope, in the order of the list, over the
        input's variables and difference constraints.

    Raises:
        UnsupportedError: A set of the list is an ImageStar or an ImageZono,
            or the tracked shape has several rows of another length than the
            layer takes.
        ValueError: The weight does not have one column per entry of a
            Hexatope, the weight or the bias holds NaN or an infinite entry,
            or an entry of the image overflows.

    Hexatope.affine_map computes the new arrays in float64 and adds a bound
    on their rounding to the result's rounding radius, so the result with
    its radius holds the exact image of the stored Hexatope under the stored
    parameters.
    """
    return _map_each(layer, sets, node, 'linear_hexatope_exact')


def linear_octatope_exact(layer: nn.Linear, sets: List[Octatope], node: NodeInputs,
                          options: RuleOptions) -> List[Octatope]:
    """The image of each Octatope under x -> W x + b, exact in real
    arithmetic.

    Args:
        layer: The nn.Linear; its weight and bias are read as float64.
        sets: The input Octatopes.
        node: node.shapes[0], the tracked shape of the input tensor, is read
            when given; nothing else.
        options: Not read.

    Returns:
        One Octatope per input Octatope, in the order of the list, over the
        input's variables and constraints.

    Raises:
        UnsupportedError: A set of the list is an ImageStar or an ImageZono,
            or the tracked shape has several rows of another length than the
            layer takes.
        ValueError: The weight does not have one column per entry of an
            Octatope, the weight or the bias holds NaN or an infinite entry,
            or an entry of the image overflows.

    Octatope.affine_map computes the new arrays in float64 and adds a bound
    on their rounding to the result's rounding radius, so the result with
    its radius holds the exact image of the stored Octatope under the stored
    parameters.
    """
    return _map_each(layer, sets, node, 'linear_octatope_exact')
