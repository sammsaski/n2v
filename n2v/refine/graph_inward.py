"""What an unsafe output says about the inputs of a network, by intervals.

The bounds of `graph_bounds` go from the inputs to the outputs. Here the
unsafe set is given, and the intervals of all operations shrink to the part
that can lead there: a sum of three values >= 0 that is at most 0 makes each
of them 0, and a ReLU that is 0 has an argument <= 0. From the last operation
to the inputs, and forward again with the smaller intervals, until nothing
changes much. Where an interval becomes empty the box has no unsafe point.

This is the propagation of intervals through constraints (HC4). On a network
that writes down clauses it is the unit propagation of a SAT solver.
"""
from typing import Dict, List, NamedTuple

import torch

from n2v.refine.graph import Matrix
from n2v.refine.graph_bounds import _LOST, _U, GraphBatch, _range

_ROUNDS = 12
_PROGRESS = 0.05                # another round if some input interval lost this share of its width
_NUMBERS = 2 ** 24              # entries of matrices times boxes at once


class Inside(NamedTuple):
    """What unsafe sets allow, for N of them.

    Attributes:
        none: Which boxes have no unsafe point, (N,).
        lb, ub: The ends of boxes with all unsafe points of the others,
            rounding included, (N, n).
        matters: How much each input matters for the limits, (N, n).
        limits: How many sums over the inputs have a limit, (N,).
    """

    none: torch.Tensor
    lb: torch.Tensor
    ub: torch.Tensor
    matters: torch.Tensor
    limits: torch.Tensor


def supported(net) -> bool:
    """Whether the outputs reach the inputs through operations that are known here, at a small cost."""
    if any(op.kind == "affine" and not all(isinstance(m, Matrix) for m in op.maps) for op in net.ops):
        return False
    return sum(len(m.entry_list()[0]) for op in net.ops for m in op.maps) <= 2 ** 17


def inward(batch: GraphBatch, box: torch.Tensor, G: torch.Tensor, g: torch.Tensor, member: torch.Tensor,
           margin: torch.Tensor, above: Dict[int, torch.Tensor], start=None,
           rounds: int = _ROUNDS) -> Inside:
    """Shrink boxes to what an unsafe set allows.

    Args:
        batch: The bounds of the network over its boxes.
        box: For each of N unsafe sets the number of its box.
        G, g: The rows G y <= g of the sets, (N, R, m) and (N, R).
        member: Which rows belong to the set, (N, R).
        margin, above: What `batch.outputs` gave for these rows, (N, R), and
            (N, R, width) for each ReLU operation.
        start: The ends (N, n) of a part of the box that has all unsafe
            points. None for the whole box.
    """
    entries = sum(len(m.entry_list()[0]) for op in batch.net.ops for m in op.maps)
    at_once = max(1, _NUMBERS // max(entries, 1))
    start = (batch.lo[0][box], batch.hi[0][box]) if start is None else start
    parts = [_inward(batch, *(x[at] for x in (box, G, g, member, margin)), {j: C[at] for j, C in above.items()},
                     [x[at] for x in start], rounds) for at in torch.arange(len(box), device=box.device).split(at_once)]
    return Inside(*map(torch.cat, zip(*parts)))


def _inward(batch, box, G, g, member, margin, above, start, rounds):
    ops, K = batch.net.ops, batch.K
    lo: List[torch.Tensor] = [x[box] for x in batch.lo]
    hi: List[torch.Tensor] = [x[box] for x in batch.hi]
    first = start
    fine = batch.valid[box]
    for x in (*lo, *hi):
        fine = fine & torch.isfinite(x).all(1)
    # Nothing is concluded where a bound is missing.
    lo, hi = ([torch.where(fine[:, None], x, 0.0) for x in side] for side in (lo, hi))
    empty = torch.zeros_like(fine)
    # The error of a sum: of its calculation here, and of the run of the network.
    error: Dict[int, torch.Tensor] = {
        j: 4 * K * batch.cost[j][box] + (batch.run[j][box] if j in batch.run else 0.0)
        for j, op in enumerate(ops) if op.kind == "affine"}
    rows = G.abs()

    def meet(j, low, high):
        nonlocal empty
        lo[j], hi[j] = torch.maximum(lo[j], low), torch.minimum(hi[j], high)
        none = lo[j] > hi[j]
        empty = empty | none.any(1)
        # An empty interval becomes a point, so that all later numbers stay finite.
        hi[j] = torch.where(none, lo[j], hi[j])

    def ends(j, op):
        """The least and the greatest sum of a row of the maps, without the constant."""
        low, high = torch.zeros_like(lo[j]), torch.zeros_like(lo[j])
        for m, s in zip(op.maps, op.of):
            row, column, W, _ = m.entry_list()
            a, b = W * lo[s][:, column], W * hi[s][:, column]
            low.index_add_(1, row, torch.minimum(a, b))
            high.index_add_(1, row, torch.maximum(a, b))
        return low + op.b, high + op.b

    meet(0, *start)
    # A row is at least margin + C (relu(z) - s z), with the slope s of the lower line of this one ReLU, and at most 0
    # at an unsafe point. So relu(z) - s z, which is (1 - s) z for z > 0 and -s z for z < 0, is at most -margin / C.
    room = torch.where(member, margin.clamp_max(0.0).neg(), torch.inf)[..., None]
    for j, C in above.items():
        s, = ops[j].of
        slope = batch.lines[j][0][box]
        gap = torch.where(C > 0, room / torch.where(C > 0, C, 1.0), torch.inf).amin(1) * (1 + 4 * _U)
        up = torch.where(slope < 1, gap / torch.where(slope < 1, 1 - slope, 1.0), torch.inf)
        down = torch.where(slope > 0, gap / torch.where(slope > 0, slope, 1.0), torch.inf)
        meet(s, -down * (1 + 4 * _U), up * (1 + 4 * _U))
    for turn in range(rounds):
        width = hi[0] - lo[0]
        # The rows of the unsafe set.
        l, u = lo[-1][:, None], hi[-1][:, None]
        size = (rows * torch.maximum(l.abs(), u.abs())).sum(-1) + g.abs()
        room = g - torch.where(G > 0, G * l, G * u).sum(-1) + 4 * K * size
        empty = empty | ((room < 0) & member).any(1)
        room = torch.where(member, room.clamp_min(0.0), torch.inf)[..., None] / rows * (1 + 4 * _U)
        meet(len(ops) - 1, _outward(torch.where(G < 0, u - room, -torch.inf).amax(1), hi[-1], -1),
             _outward(torch.where(G > 0, l + room, torch.inf).amin(1), lo[-1], 1))
        for j in range(len(ops) - 1, 0, -1):
            op = ops[j]
            if op.kind == "affine":
                low, high = ends(j, op)
                above, below = hi[j] - low + error[j], high - lo[j] + error[j]
                empty = empty | (above < 0).any(1) | (below < 0).any(1)
                above, below = above.clamp_min(0.0), below.clamp_min(0.0)
                # The ends of the arguments are all read before one of them changes.
                new = []
                for m, s in zip(op.maps, op.of):
                    row, column, W, M = m.entry_list()
                    w = W.abs() - K * M
                    w = torch.where(w > 0, w * (1 - 4 * _U), 0.0)
                    up = lo[s][:, column] + torch.where(W > 0, above[:, row], below[:, row]) / w
                    down = hi[s][:, column] - torch.where(W > 0, below[:, row], above[:, row]) / w
                    up, down = torch.where(w > 0, up, torch.inf), torch.where(w > 0, down, -torch.inf)
                    index = column.expand(len(up), -1)
                    new.append((s, torch.full_like(lo[s], -torch.inf).scatter_reduce_(1, index, down, "amax"),
                                torch.full_like(lo[s], torch.inf).scatter_reduce_(1, index, up, "amin")))
                for s, down, up in new:
                    meet(s, _outward(down, hi[s], -1), _outward(up, lo[s], 1))
            elif op.kind == "relu":
                s, = op.of
                meet(s, torch.where(lo[j] > 0, lo[j], -torch.inf), hi[j])
            elif op.kind == "piecewise" and j not in batch.run:
                s, = op.of
                meet(s, *op.table.preimage(lo[s], hi[s], lo[j], hi[j]))
            elif op.kind == "square" and j not in batch.run:
                s, = op.of
                far = torch.sqrt(hi[j].clamp_min(0.0)) * (1 + 4 * _U)
                meet(s, -far, far)
        if turn + 1 == rounds or not (width - (hi[0] - lo[0]) > _PROGRESS * width).any(1).logical_and(~empty).any():
            break
        for j, op in enumerate(ops):
            if op.kind == "affine":
                low, high = ends(j, op)
                meet(j, low - error[j], high + error[j])
            elif op.kind in ("relu", "square") and j not in batch.run:
                low, high = _range(op.kind, lo[op.of[0]], hi[op.of[0]])
                lost = _LOST if op.kind == "square" else 0.0        # a square that is too small for float64 becomes 0
                meet(j, low - lost, high + lost)
            elif op.kind == "piecewise" and j not in batch.run:
                meet(j, *op.table.range(lo[op.of[0]], hi[op.of[0]]))
    # An input matters for a sum with a limit if a half of its interval uses up the room that is left. A sum with room
    # for m such halves counts 2^-m, as a clause with m + 1 open literals does in a SAT solver.
    score, limits = torch.zeros_like(lo[0]), torch.zeros_like(box)
    for j, op in enumerate(ops):
        if op.kind == "affine" and 0 in op.of:
            low, high = ends(j, op)
            row, column, W, _ = op.maps[op.of.index(0)].entry_list()
            step = (W.abs() * (hi[0] - lo[0])[:, column]).clamp_min(1e-300)
            for limited, room in ((hi[j] < high - error[j], hi[j] - low), (lo[j] > low + error[j], high - lo[j])):
                limits += limited.sum(1)
                halves = (room.clamp_min(0.0)[:, row] / step).clamp_max(60.0)
                score.index_add_(1, column, torch.where(limited[:, row] & (step > 1e-9), torch.exp2(-halves), 0.0))
    return empty & fine, *(torch.where(fine[:, None], x, y) for x, y in zip((lo[0], hi[0]), first)), score, limits


def _outward(x: torch.Tensor, other: torch.Tensor, sign: int) -> torch.Tensor:
    """x moved outward by the rounding of the sum or difference with the end `other` that gave it."""
    return x + sign * 4 * _U * (x.abs() + 2 * other.abs())
