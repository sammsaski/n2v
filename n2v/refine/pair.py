"""
Two networks with coupled inputs as one chain of Linear and ReLU layers.

A property over two networks f and g states how their inputs belong together,
most often that they are equal. Then the two networks are one network of the
shared inputs, and the splits of its input box (`verify_refine_input_crown`)
decide the property.

`PairBatch` bounds such a pair. When g is close to f, the property is one of
the small difference g - f, and bounds of the two networks on their own are
too coarse. So the difference is a variable of its own, d_k = v_k - u_k for
the values u_k of f and v_k of g before layer k:

    Linear   d' = V d + (V - W) u + (c - b)      for f: W u + b, g: V v + c
    ReLU     min(0, d) <= relu(u + d) - relu(u) <= max(0, d)

The second line holds since the ReLU is monotone and changes by at most the
change of its input. The error of its linear bounds is of the size of d, not
of u and v.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from n2v.refine.crown_bounds import (
    _MAG_FLOOR, CrownBatch, _backward, _lower_concretize, _n_ops, _relu_relax, prepare_layers)
from n2v.refine.reach_relaxed import extract_layers
from n2v.utils.ns_certificate import _SAFETY, _gamma, require_gradual_underflow


@dataclass(frozen=True)
class CoupledChain:
    """The networks over the inputs that are left when equal ones are one.

    Attributes:
        chain: Maps the shared input z to the outputs of all networks, one
            after the other.
        members: Each network as a chain of its own over z.
        lb: The lower end of the box of z.
        ub: The upper end of the box of z.
        C: The rows of the couplings that are no equality, C z <= d.
        d: The right side of these rows.
        source: For each joint input the entry of z it equals.
    """

    chain: nn.Sequential
    members: Tuple[nn.Sequential, ...]
    lb: np.ndarray
    ub: np.ndarray
    C: np.ndarray
    d: np.ndarray
    source: np.ndarray

    def joint(self, z) -> np.ndarray:
        """The joint input that belongs to z."""
        return np.asarray(z, dtype=np.float64).reshape(-1)[self.source]

    def bounds(self, device="cpu"):
        """The `bounds` of verify_refine_input_crown for two networks, or None
        for another number of them. `device` does the work."""
        if len(self.members) != 2:
            return None
        f, g = (prepare_layers(extract_layers(member), device) for member in self.members)
        return lambda lb, ub, state: PairBatch(f, g, lb, ub, state)


def _is_order(row: np.ndarray, bound: float) -> bool:
    """Whether a row states x_i <= x_j."""
    return bound == 0.0 and sorted(row[row != 0.0]) == [-1.0, 1.0]


def _sources(rows: np.ndarray) -> np.ndarray:
    """For each joint input the number of its class of equal inputs."""
    orders = {(int(np.flatnonzero(row == 1.0)[0]), int(np.flatnonzero(row == -1.0)[0])) for row in rows}
    first = np.arange(rows.shape[1])
    for i, j in orders:
        if (j, i) in orders:
            first[first == max(first[i], first[j])] = min(first[i], first[j])
    return np.unique(first, return_inverse=True)[1].reshape(-1)


def _shared_box(source, lb, ub):
    """The box of each class of equal inputs: the intersection of theirs."""
    low, high = np.full(source.max() + 1, -np.inf), np.full(source.max() + 1, np.inf)
    np.maximum.at(low, source, lb)
    np.minimum.at(high, source, ub)
    return low, high


def box_of_equal_inputs(lb, ub, coupling):
    """The box (lb, ub) of the joint input, with the same ends for inputs that
    a coupling states to be equal. An input without a bound of its own gets
    the bound of its equal ones."""
    lb, ub = (np.asarray(end, dtype=np.float64).reshape(-1) for end in (lb, ub))
    if coupling is None:
        return lb, ub
    rows = np.asarray(coupling.G, dtype=np.float64).reshape(-1, lb.size)
    source = _sources(rows[list(map(_is_order, rows, np.ravel(coupling.g)))])
    low, high = _shared_box(source, lb, ub)
    return low[source], high[source]


def coupled_chain(chains: Sequence[Optional[nn.Sequential]], lb, ub, coupling=None) -> Optional[CoupledChain]:
    """
    The networks as one chain over their shared inputs.

    Args:
        chains: Each network as float64 Linear and ReLU layers, as
            linear_relu_chain returns it. None makes the result None.
        lb: The lower end of the box of the joint input, the inputs of the
            networks one after the other. It can hold -inf.
        ub: The upper end, which can hold inf.
        coupling: The HalfSpace of the rows that couple inputs, or None.

    Returns:
        The chain, or None when the networks are no chains of the same layer
        types, when a row states anything but an order x_i <= x_j of two
        inputs, when two inputs of one network are equal, or when a shared
        input has no finite box or an empty one.
    """
    if any(chain is None for chain in chains):
        return None
    kinds = [[type(layer) for layer in chain] for chain in chains]
    if any(kind != kinds[0] for kind in kinds) or not kinds[0] or kinds[0][0] is not nn.Linear:
        return None
    lb, ub = (np.asarray(end, dtype=np.float64).reshape(-1) for end in (lb, ub))
    if lb.size != sum(chain[0].in_features for chain in chains):
        raise ValueError(f"the box has {lb.size} inputs and the networks have "
                         f"{sum(chain[0].in_features for chain in chains)}")
    rows, bounds = np.zeros((0, lb.size)), np.zeros(0)
    if coupling is not None:
        rows = np.asarray(coupling.G, dtype=np.float64).reshape(-1, lb.size)
        bounds = np.asarray(coupling.g, dtype=np.float64).reshape(-1)
    if not all(map(_is_order, rows, bounds)):
        return None
    source = _sources(rows)
    size = int(source.max()) + 1
    low, high = _shared_box(source, lb, ub)
    C = np.zeros((len(rows), size))
    np.add.at(C.T, source, rows.T)
    C = C[np.any(C != 0.0, axis=1)]
    # x_i <= x_j gives an open end of one the end of the other.
    for _ in range(len(C)):
        for row in C:
            i, j = int(np.flatnonzero(row > 0)[0]), int(np.flatnonzero(row < 0)[0])
            high[i], low[j] = min(high[i], high[j]), max(low[i], low[j])
    if not (np.isfinite(low).all() and np.isfinite(high).all() and (low <= high).all()):
        return None

    members, start = [], 0
    for chain in chains:
        # The columns of the shared inputs, 0 where the network has none.
        mine = source[start:start + chain[0].in_features]
        start += mine.size
        if len(set(mine)) < mine.size:
            return None
        weight = torch.zeros((chain[0].out_features, size), dtype=torch.float64)
        weight[:, mine] = chain[0].weight.detach().double()
        members.append(nn.Sequential(_linear(weight, _bias(chain[0])), *(
            nn.ReLU() if isinstance(layer, nn.ReLU) else _linear(layer.weight.detach(), _bias(layer))
            for layer in chain[1:])).eval())
    layers = []
    for depth, parts in enumerate(zip(*members)):
        if isinstance(parts[0], nn.ReLU):
            layers.append(nn.ReLU())
            continue
        weights = [part.weight.detach() for part in parts]
        layers.append(_linear(torch.block_diag(*weights) if depth else torch.cat(weights),
                              torch.cat([_bias(part) for part in parts])))
    return CoupledChain(nn.Sequential(*layers).eval(), tuple(members), low, high, C, np.zeros(len(C)), source)


def _bias(layer: nn.Linear) -> torch.Tensor:
    if layer.bias is None:
        return torch.zeros(layer.out_features, dtype=torch.float64)
    return layer.bias.detach().double()


def _linear(weight: torch.Tensor, bias: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
    return layer


def _difference_relax(f_bounds, g_bounds, d_bounds):
    """Lines around relu(u + d) - relu(u), for u, u + d and d in their
    bounds: (tl, cl, tu, cu) with tl*d - cl <= it <= tu*d + cu, cl, cu >= 0."""
    low, high = d_bounds
    _, tu, cu = _relu_relax(low, high)                      # max(0, d)
    _, tl, cl = _relu_relax(-high, -low)                    # min(0, d) = -max(0, -d)
    for (l, u), upper in ((f_bounds, False), (g_bounds, True)):
        # f active: relu(v) - u >= d. f inactive: relu(v) - 0 >= 0.
        # g active: v - relu(u) <= d. g inactive: 0 - relu(u) <= 0.
        slope, shift = (tu, cu) if upper else (tl, cl)
        slope = torch.where(l >= 0, 1.0, torch.where(u <= 0, 0.0, slope))
        shift = torch.where((l >= 0) | (u <= 0), 0.0, shift)
        if upper:
            tu, cu = slope, shift
        else:
            tl, cl = slope, shift
    return tl, cl, tu, cu


def _difference_backward(f, g, upto, relax_u, relax_d, U, D, losses=None):
    """The rows U u + D d before layer `upto` as linear functions of the input:
    (Al, bl, Au, bu) as in crown_bounds._backward. `losses[idx]`, when given,
    receives what the lines of d at each ReLU take from the lower bound of
    each row."""
    zero = U.new_zeros(())
    lower, upper = [U, D, U.new_zeros(U.shape[:2])], [U, D, U.new_zeros(U.shape[:2])]
    for idx in range(upto - 1, -1, -1):
        if f[idx] is not None:
            (W, b), (V, c) = f[idx], g[idx]
            for form in (lower, upper):
                form[2] = form[2] + form[0] @ b + form[1] @ (c - b)
                form[0], form[1] = form[0] @ W + form[1] @ (V - W), form[1] @ V
            continue
        sl, su, sb = (part.unsqueeze(1) for part in relax_u[idx])
        tl, cl, tu, cu = (part.unsqueeze(1) for part in relax_d[idx])
        (Ul, Dl, bl), (Uu, Du, bu) = lower, upper
        loss = torch.maximum(Dl, zero) * cl - torch.minimum(Dl, zero) * cu
        if losses is not None:
            losses[idx] = loss
        lower = [Ul * torch.where(Ul >= 0, sl, su), Dl * torch.where(Dl >= 0, tl, tu),
                 bl + (torch.minimum(Ul, zero) * sb - loss).sum(-1)]
        upper = [Uu * torch.where(Uu >= 0, su, sl), Du * torch.where(Du >= 0, tu, tl),
                 bu + (torch.maximum(Uu, zero) * sb + torch.maximum(Du, zero) * cu
                       - torch.minimum(Du, zero) * cl).sum(-1)]
    # Both networks have the same input, so d is 0 there and its part ends.
    return lower[0], lower[2], upper[0], upper[2]


class _Magnitudes:
    """The sums behind the rounding bounds of the backward passes.

    crown_bounds._backward runs each pass a second time on magnitudes, and
    _rounding_slack takes mb + M |x| from it. That is a product of matrices
    without a negative entry, with |x| at its end. Evaluated from this end it
    is one vector per box, the same for all passes: `u[idx]` for the values
    of f, `v[idx]` for those of g and `d[idx]` for their difference, before
    layer idx.

    A product that is too small for a normal number loses more than its share.
    _backward pays for it with _MAG_FLOOR at every coefficient and every sum.
    A coefficient of the values before layer idx is multiplied by them, so
    `lost[upto]`, one number per box, holds what all floors of a pass down
    from layer `upto` come to.
    """

    def __init__(self, f, g, lb, ub):
        self.f, self.g = f, g
        x = torch.maximum(lb.abs(), ub.abs())
        self.u, self.v, self.d = [x], [x], [torch.zeros_like(x)]
        self.lost = [x.new_zeros(len(x))]
        # The difference has a bound only when every layer has the same width in both networks.
        self.same_widths = all(p is None or p[0].shape == q[0].shape for p, q in zip(f, g))

    def step(self, idx, f_lines, g_lines, d_lines):
        """Go through layer idx, with the lines of a ReLU. d_lines is None
        when the difference is not bounded."""
        u, v, d = self.u[-1], self.v[-1], self.d[-1]
        self.lost.append(self.lost[-1] + _MAG_FLOOR * (1.0 + u.sum(1) + v.sum(1) + d.sum(1)))
        if self.f[idx] is None:
            for values, (sl, su, sb) in ((self.u, f_lines), (self.v, g_lines)):
                values.append(torch.maximum(sl, su) * values[-1] + sb + _MAG_FLOOR)
            if d_lines is not None:
                tl, cl, tu, cu = d_lines
                d = torch.maximum(tl, tu) * d + cl + cu
        else:
            (W, b), (V, c) = self.f[idx], self.g[idx]
            self.u.append(u @ W.abs().T + b.abs() + _MAG_FLOOR)
            self.v.append(v @ V.abs().T + c.abs() + _MAG_FLOOR)
            if self.same_widths:
                d = u @ (V - W).abs().T + (c - b).abs() + (d @ V.abs().T if idx else 0.0)
        self.d.append(d + _MAG_FLOOR)

    def slack(self, size: torch.Tensor, upto: int, ops: int) -> torch.Tensor:
        """The rounding of a pass down from layer `upto` whose rows (B, rows)
        have these sums of magnitudes, as in _rounding_slack."""
        return _SAFETY * _gamma(ops) * (size + self.lost[upto].unsqueeze(1) + _MAG_FLOOR)


# The number of rows that are bounded at once. On a processor their matrices fit
# in the cache.
_ROWS, _ROWS_ON_A_CARD = 2048, 2**17


class _OfRows:
    """The lines of each layer for the boxes with the given numbers. They are
    copied when a layer is read, so the copies of one layer exist at a time."""

    def __init__(self, relax, rows):
        self.relax, self.rows = relax, rows

    def __getitem__(self, idx):
        return tuple(line[self.rows] for line in self.relax[idx])


class PairBatch(CrownBatch):
    """Bounds of the rows G (f(z), g(z)) over a batch of boxes, for two chains
    of the same layer types over the same input.

    Each row gets the better of two bounds: the sum of the bounds of f and g
    on their own, and, when all layers of f and g have the same width, the
    bound with the difference of the networks as a variable (see the module).

    A neuron that is active, or inactive, on a box is so on every part of it.
    So a part starts from the `state` of its box, and only the neurons that
    are open there get new bounds.

    Args:
        f: The first network, from prepare_layers. Its device does the work.
        g: The second network, from prepare_layers.
        lb: The lower ends of the boxes, (B, n).
        ub: The upper ends of the boxes, (B, n).
        state: For each box the `state` of a box that holds it, or None.

    Attributes:
        state: For each box and each neuron of f, then of g: 1 if it is active
            on the box, -1 if it is inactive, 0 if that is open. (B, neurons)
    """

    def __init__(self, f: list, g: list, lb: np.ndarray, ub: np.ndarray, state: Optional[np.ndarray] = None):
        require_gradual_underflow()   # _MAG_FLOOR relies on it
        self.f, self.g = f, g
        device = next(entry[0].device for entry in f if entry is not None)
        self.lb, self.ub = (torch.as_tensor(end, dtype=torch.float64, device=device) for end in (lb, ub))
        relus = [idx for idx, entry in enumerate(f) if entry is None]
        self.size = _Magnitudes(f, g, self.lb, self.ub)
        parts = [[net[idx - 1][0].shape[0] for idx in relus] for net in (f, g)]
        total = sum(map(sum, parts))
        if state is None:
            state = np.zeros((len(self.lb), total), dtype=np.int8)
        known = [part.split(width, dim=1) for part, width in zip(
            torch.as_tensor(state, device=device).split([sum(p) for p in parts], dim=1), parts)]
        found = [[], []]
        # For each ReLU the share of each input in the range of each open neuron.
        self.shares = {}
        self.same_widths = self.size.same_widths
        self.f_relax, self.g_relax, self.d_relax = ([None] * len(f) for _ in range(3))
        for idx in range(len(f)):
            if f[idx] is not None:
                self.size.step(idx, None, None, None)
                continue
            k, both = relus.index(idx), []
            for net, relax, before, after, size in zip(
                    (f, g), (self.f_relax, self.g_relax), known, found, (self.size.u, self.size.v)):
                low, high, share = self._open_bounds(before[k] == 0, lambda C, rows: _backward(
                    net, idx, _OfRows(relax, rows), C, magnitudes=False)[:4],
                    self.size.slack(size[idx], idx, _n_ops(net, idx, self.lb.shape[1])))
                if self.same_widths:
                    self.shares[idx] = self.shares.get(idx, 0.0) + share
                # Any bounds of the right sign stand for a neuron that is not open.
                low = torch.where(before[k] == 0, low, torch.where(before[k] > 0, 0.0, -1.0))
                high = torch.where(before[k] == 0, high, torch.where(before[k] > 0, 1.0, 0.0))
                relax[idx] = _relu_relax(low, high)
                after.append((low >= 0).to(torch.int8) - ((high <= 0) & (low < 0)).to(torch.int8))
                both.append((low, high))
            if self.same_widths:
                *change, _ = self._open_bounds((found[0][k] == 0) | (found[1][k] == 0),
                                           lambda D, rows: _difference_backward(
                                               f, g, idx, _OfRows(self.f_relax, rows), _OfRows(self.d_relax, rows),
                                               torch.zeros_like(D), D),
                                           self.size.slack(self.size.d[idx], idx, self._ops(idx)))
                self.d_relax[idx] = _difference_relax(*both, change)
            self.size.step(idx, self.f_relax[idx], self.g_relax[idx], self.d_relax[idx])
        self.state = torch.cat([*found[0], *found[1]], dim=1).cpu().numpy() if relus else state

    def _open_bounds(self, is_open: torch.Tensor, backward, slack: torch.Tensor):
        """The bounds of the marked neurons by a backward pass, outward by the
        slack, and the slope of each input in them against their range. 0 for
        the other neurons."""
        low, high = self.lb.new_zeros((2, *is_open.shape))
        share = self.lb.new_zeros((*is_open.shape, self.lb.shape[1]))
        for block in torch.nonzero(is_open).split(_ROWS if self.lb.device.type == "cpu" else _ROWS_ON_A_CARD):
            rows, neurons = block.unbind(1)
            C = self.lb.new_zeros((len(rows), 1, is_open.shape[1]))
            C[torch.arange(len(rows), device=C.device), 0, neurons] = 1.0
            Al, bl, Au, bu = backward(C, rows)
            lb, ub, e = self.lb[rows], self.ub[rows], slack[rows, neurons]
            # A product of weights beyond float64 gives a bound that is no number, or an end at infinity on the
            # wrong side. Such a neuron has no bounds.
            below, above = _lower_concretize(Al, bl, lb, ub)[:, 0] - e, -_lower_concretize(-Au, -bu, lb, ub)[:, 0] + e
            low[rows, neurons] = torch.where(torch.isfinite(below), below, -torch.inf)
            high[rows, neurons] = torch.where(torch.isfinite(above), above, torch.inf)
            share[rows, neurons] = (Al.abs() + Au.abs())[:, 0] / (high - low)[rows, neurons].unsqueeze(-1)
        return low, high, share

    def _ops(self, upto: int) -> int:
        """At least the length of the longest chain of rounded operations: each
        step has two products where one network has one, their sum, and the
        rounded difference of the weights."""
        return 2 * (_n_ops(self.f, upto, self.lb.shape[1]) + 2 * upto + 2)

    def _margins(self, Gt: torch.Tensor, gt: torch.Tensor):
        f, g = self.f, self.g
        n = next(entry[0].shape[0] for entry in reversed(f) if entry is not None)
        F, H = (part.expand(len(self.lb), *part.shape) for part in (Gt[:, :n], Gt[:, n:]))
        one, two = (_backward(net, len(net), relax, rows, magnitudes=False)
                    for net, relax, rows in ((f, self.f_relax, F), (g, self.g_relax, H)))
        ops = max(_n_ops(f, len(f), self.lb.shape[1]), _n_ops(g, len(g), self.lb.shape[1])) + 3
        A, b = one[0] + two[0], one[1] + two[1]
        u, v, d = (size[-1] for size in (self.size.u, self.size.v, self.size.d))
        best = _lower_concretize(A, b, self.lb, self.ub) - gt - self.size.slack(
            u @ Gt[:, :n].abs().T + v @ Gt[:, n:].abs().T + gt.abs(), len(f), ops)
        best = torch.where(torch.isfinite(best), best, -torch.inf)      # beyond float64 nothing is proved
        if not self.same_widths:
            return A, best, A.abs()
        # F u + H v = (F + H) u + H d
        losses = {}
        A2, b, _, _ = _difference_backward(f, g, len(f), self.f_relax, self.d_relax, F + H, H, losses)
        margin = _lower_concretize(A2, b, self.lb, self.ub) - gt - self.size.slack(
            u @ (Gt[:, :n] + Gt[:, n:]).abs().T + d @ Gt[:, n:].abs().T + gt.abs(), len(f), self._ops(len(f)) + 2)
        margin = torch.where(torch.isfinite(margin), margin, -torch.inf)
        # The slopes of f and g cancel in a difference, the errors of the lines
        # do not. So the error at each neuron, spread over the inputs that make
        # the neuron open, says where to split.
        sensitivity = sum((loss @ self.shares[idx] for idx, loss in losses.items()), A2.abs())
        return torch.where((margin > best).unsqueeze(-1), A2, A), torch.maximum(margin, best), sensitivity
