"""
Splits of the input boxes of many regions at once, for a `GraphNet`.

`verify_regions` decides for each region, a box with unsafe sets of outputs,
whether an input of the box has an unsafe output. The boxes of all regions
share the waves of one search, so a property with thousands of small regions
costs a few batched passes. A region is safe when each of its parts is, and a
part is safe when for every unsafe set the bounds (`GraphBatch`) refute a row
of it over the whole part. A part that is not safe is halved.

Two searches take turns. The first bounds with the forms and one backward
pass, the second bounds the arguments of undecided operations by backward
passes too. Each covers every region by itself, so either may close a region.
The search that closes parts fastest gets most of the time.

The backward pass gives for each row r of an unsafe set a linear function
L_r(x) <= G_r y(x) - g_r on the box. An unsafe input has L_r(x) <= 0 for all
rows of one set, and so also for every sum of them with weights >= 0. `_cut`
uses both facts: such a sum that is positive on the whole box refutes the
set, and a box shrinks to the part where the sums allow unsafe inputs.
"""

import itertools
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from n2v.refine.graph import GraphNet
from n2v.refine.graph_bounds import GraphBatch, changing_inputs
from n2v.refine.graph_fold import fold
from n2v.refine.graph_inward import inward, supported
from n2v.refine.input_split import _largest_effect, _Tree
from n2v.refine.types import LinearSpec, Status
from n2v.utils.ns_certificate import require_gradual_underflow

_BYTES = 200_000_000        # for the numbers of one wave
_CARD_SHARE = 0.2           # on a graphics card: this share of its free memory
_MIN_WIDTH = 1e-9
_SHARES = (0.1, 0.3, 0.5, 0.7, 0.9)     # the weights of the first of two rows in a sum
_CLAUSES = 6                # so many inputs and sums with a limit, at least, make a network one of clauses
_FAVOUR = 4.0               # how much more time the favourite of the searches gets
_EARLY = 0.1                # the first search is the favourite for this share of the time
_SURE = 0.02                # a search that has closed this share may get all the time, if that is enough for it
_HOPE = 1.25                # go on while the closed share predicts an end within this many times the limit
_PAD = 1e-12                # more than the relative rounding of the sums in _cut
_FEW = 64                   # regions that change the same inputs are taken together with others if they are fewer
_NUMBERS = 2 ** 27          # of the regions that are taken at once, at most
_HARDER = 4.0               # a region takes this many times longer with each input more that changes


@dataclass
class Region:
    """A box, and the unsafe sets of outputs {y : G y <= g for all rows}."""

    lb: np.ndarray
    ub: np.ndarray
    specs: Sequence[LinearSpec]


@dataclass
class RegionsResult:
    """`status` for each region, a counterexample for the regions with SAT,
    and the number of boxes that were bounded."""

    status: List[Status]
    points: List[Optional[np.ndarray]]
    boxes: int


class _Rows:
    """The rows of all regions as one array. Equal rows of a region are one."""

    def __init__(self, regions: Sequence[Region], outputs: int, device="cpu"):
        found = []
        for region in regions:
            number, of = {}, []
            for spec in region.specs:
                if spec.g.size == 0:
                    raise ValueError("an unsafe set without a row holds every output")
                rows = np.column_stack([spec.G, np.ravel(spec.g)])
                of.append([number.setdefault(row.tobytes(), len(number)) for row in rows + 0.0])
            found.append((np.array([np.frombuffer(row) for row in number]), of))
        R, S = max(len(rows) for rows, _ in found), max(len(of) for _, of in found)
        self.G, self.g = torch.zeros((len(regions), R, outputs), dtype=torch.float64), torch.zeros((len(regions), R), dtype=torch.float64)
        self.member = torch.zeros((len(regions), S, R), dtype=torch.bool)       # which rows a set has
        self.used = np.zeros((len(regions), S), dtype=bool)
        for p, (rows, of) in enumerate(found):
            self.G[p, :len(rows)] = torch.as_tensor(rows[:, :-1].copy())
            self.g[p, :len(rows)] = torch.as_tensor(rows[:, -1].copy())
            self.used[p, :len(of)] = True
            for s, numbers in enumerate(of):
                self.member[p, s, numbers] = True
        sums = {(p, s): _sums(sorted(set(numbers)), R) for p, (_, of) in enumerate(found) for s, numbers in enumerate(of)}
        most = max(map(len, sums.values()))
        self.sums = torch.zeros((len(regions), S, most, R), dtype=torch.float64)    # weights of the rows, >= 0
        for (p, s), weights in sums.items():
            self.sums[p, s] = torch.as_tensor(weights[np.arange(most) % len(weights)])
        self.G, self.g, self.member, self.sums = (x.to(device) for x in (self.G, self.g, self.member, self.sums))

    def needed(self, region: torch.Tensor, sets: torch.Tensor):
        """G, g and member for boxes of the given regions, with only as many
        rows as the open sets of a box have, and the numbers of these rows."""
        member = self.member[region]
        need = (member & sets[:, :, None]).any(1)
        count = max(1, int(need.sum(1).max()))
        first = torch.sort(need.to(torch.uint8), dim=1, descending=True, stable=True).indices[:, :count]
        at = region[:, None]
        # A closed set can lose rows here. It is never looked at again.
        return self.G[at, first], self.g[at, first], member.gather(2, first[:, None].expand(-1, member.shape[1], -1)), first


def _sums(rows: List[int], R: int) -> np.ndarray:
    """The weights of the rows of one unsafe set in the sums to try: each row
    alone, two rows (for at most 6 rows), and all."""
    one = np.eye(R)
    pairs = [share * one[a] + (1 - share) * one[b] for a, b in itertools.combinations(rows, 2) for share in _SHARES]
    every = [one[rows].mean(0)] if len(rows) > 2 else []
    return np.array([one[r] for r in rows] + (pairs if len(rows) <= 6 else []) + every)


def _cut(margin, C, weights, box, boxes: int, loss=None, rounds: int = 3):
    """Refute sets by sums of their rows, and shrink the boxes.

    On box b and for a set with number i, the function of row r is
    margin[i, r] + (what C[i, r] adds from the end where it is least), with
    the coefficients C (N, R, k) for the inputs scaled to [0, 1].

    Args:
        margin: The least value of each row's function on the box, (N, R).
        C: Its coefficients, (N, R, k).
        weights: The sums to try, (N, Q, R), with no negative entry.
        box: For each set the number of its box, (N,).
        boxes: The number of boxes.
        loss: How far each row's function can be above the linear one, (N, R).

    Returns:
        Which sets are refuted (N,), the weights (N, R) of the sum of each
        that is closest to that, by the share of its range below 0, and for
        each box the ends (boxes, k) of the part of it, from 0 to 1, that
        holds every point which is unsafe for a set that is not refuted.
    """
    size = margin.abs() + C.abs().sum(-1)
    known = torch.isfinite(size)
    margin, C, size = (torch.where(known.reshape(*known.shape, *[1] * (x.dim() - 2)), x, other) for x, other in (
        (margin, -1.0), (C, 0.0), (size, 1.0)))
    weights = weights / (size + 1e-300)[:, None]
    least = margin + C.clamp_max(0.0).neg().sum(-1) - _PAD * size                    # at the corner 0
    A, at_zero = weights @ C, (weights @ least[..., None]).squeeze(-1)
    pad = _PAD * (weights @ size[..., None]).squeeze(-1)
    lo, hi = torch.zeros_like(C[:, 0]), torch.ones_like(C[:, 0])
    refuted = torch.zeros(len(C), dtype=torch.bool, device=C.device)
    first = None
    for _ in range(rounds):
        low = at_zero + torch.minimum(A * lo[:, None], A * hi[:, None]).sum(-1) - pad
        first = low if first is None else first
        refuted |= (low > 0).any(1)
        # From its least end the sum may grow by -low.
        room = low.clamp_max(0.0).neg()[..., None] / A.abs() * (1 + _PAD) + _PAD
        room = torch.where(A == 0, np.inf, room)
        hi, lo = (torch.minimum(hi, torch.where(A > 0, lo[:, None] + room, np.inf).amin(1)),
                  torch.maximum(lo, torch.where(A < 0, hi[:, None] - room, -np.inf).amax(1)))
        refuted |= (lo > hi).any(1)
        lo, hi = torch.where(refuted[:, None], 0.0, lo), torch.where(refuted[:, None], 1.0, hi)
    # A row that holds in the whole box has all of its range below 0, however small the box is: no halves can refute it.
    span = A.abs().sum(-1) + (0.0 if loss is None else (weights @ torch.where(known, loss, 0.0)[..., None]).squeeze(-1))
    best = weights[torch.arange(len(C), device=C.device), (first / (span + 1e-300)).argmax(1)]
    out = C.new_full((2, boxes, C.shape[-1]), np.inf)
    index = box[~refuted][:, None].expand(-1, C.shape[-1])
    out[0].scatter_reduce_(0, index, lo[~refuted], "amin")
    out[1].scatter_reduce_(0, index, -hi[~refuted], "amin")
    return refuted, best, out[0], -out[1]


def _inside(batch, lb, width, start, stop, box, sets):
    """Shrink boxes further by the limits that unsafe sets put on the values inside the network.

    Args:
        batch: The bounds over the boxes.
        lb, width: The boxes, (B, k).
        start, stop: The ends of the parts of them to look at, from 0 to 1, (B, k).
        box: For each set the number of its box, (N,).
        sets: What `inward` needs to know of the sets.

    Returns:
        The new ends, which sets have no point in their box (N,), and how much
        each input matters for the limits (B, k).
    """
    error = 8 * 2.0 ** -53 * (lb.abs() + width)
    lo, hi = batch.lo[0].clone(), batch.hi[0].clone()
    lo.scatter_(1, batch.vary, torch.maximum(lo.gather(1, batch.vary), lb + width * start - error))
    hi.scatter_(1, batch.vary, torch.minimum(hi.gather(1, batch.vary), lb + width * stop + error))
    found = inward(batch, box, *sets, start=(lo[box], hi[box]))
    index, vary = box[~found.none][:, None].expand(-1, lb.shape[1]), batch.vary[box[~found.none]]
    ends = []
    for end, sign in ((found.lb, 1.0), (found.ub, -1.0)):
        of_sets = sign * end[~found.none].gather(1, vary)
        least = sign * torch.full_like(lb, torch.inf).scatter_reduce_(0, index, of_sets, "amin")
        ends.append(torch.where(width > 0, (least - lb - sign * error) / torch.where(width > 0, width, 1.0), start))
    matters = torch.zeros_like(lb).index_add_(0, box[~found.none], found.matters[~found.none].gather(1, vary))
    # Where the two ways to shrink a box leave nothing it has no unsafe point, and a point of it will do.
    start = torch.maximum(start, ends[0] - 2.0 ** -50)
    stop = torch.minimum(stop, torch.where(width > 0, ends[1] + 2.0 ** -50, stop))
    return start, torch.maximum(start, stop), found.none, matters


def _like_clauses(net: GraphNet, lb, ub, vary, G, g, member) -> bool:
    """Whether an unsafe set limits so many sums over the inputs that it is worth to pass the limits back in every box.
    That is the case for a network that writes down clauses. On other networks the passes only take time, and a box with
    few inputs is halved often enough without them."""
    if not supported(net):
        return False
    batch, above = GraphBatch(net, lb, ub, vary), {}
    if batch.k < _CLAUSES:
        return False
    margin, _ = batch.outputs(G, g, above=above)
    of = torch.arange(len(member), device=G.device)
    limits = inward(batch, torch.zeros_like(of), G[0 * of], g[0 * of], member, margin[0 * of],
                    {j: C[0 * of] for j, C in above.items()}, rounds=1).limits
    return bool(limits.max() >= max(_CLAUSES, batch.k / 2))


class _Search(_Tree):
    """The open parts of all regions in one search."""

    def __init__(self, rule, tighten: bool, clauses: bool, regions: int):
        self.clauses = clauses              # whether the limits of the unsafe set go back to the inputs (`graph_inward`)
        self.rule, self.tighten, self.pending, self.slivers = rule, tighten, 0, False
        self._chunks: list = []
        self.count = np.zeros(regions, dtype=np.int64)          # open parts of each region
        self.stuck = np.zeros(regions, dtype=bool)              # regions with a part too thin to halve
        self.wave, self.largest, self.seconds = 1, 1, 0.0
        self.lost = False                   # a single box did not fit into the memory
        self.closed = np.zeros(regions)     # the closed share of each region: a part at depth d counts 2^-d

    @property
    def rate(self) -> float:
        return self.closed.sum() / max(self.seconds, 1e-9)

    def ends_within(self, seconds: float, is_open: np.ndarray) -> bool:
        """Whether the closed shares of the open regions predict that they are all closed after this time."""
        share = self.closed[is_open].mean()
        return share > _SURE and self.seconds * (1 / share - 1) < seconds

    def turn(self, favourite: "_Search") -> float:
        """The search with the least number goes on: its time, which counts
        less for the favourite."""
        return self.seconds / (_FAVOUR if self is favourite else 1.0)

    def give_up(self) -> None:
        """Drop all boxes. This search closes no region any more."""
        self.lost, self.pending, self._chunks = True, 0, []

    def keep(self, lb, ub, depth, sets, owner) -> None:
        """Add boxes as they are."""
        if len(lb):
            self._chunks.append((lb, ub, depth, sets, owner))
            self.pending += len(lb)
            np.add.at(self.count, owner[:, 0], 1)


def wave_size(net: GraphNet, inputs: int, rows: int) -> int:
    """The number of boxes whose numbers fit in _BYTES."""
    numbers = sum(op.width for op in net.ops) * (inputs + 8) + max(
        op.width + max((m.columns for m in op.maps), default=0) for op in net.ops) * (2 * inputs + 2 * rows + 6)
    if net.device.type == "cpu":
        return int(np.clip(_BYTES // (8 * numbers), 1, 4096))
    # The sums over the entries of windows and the parts of a pass need more than the numbers that are kept.
    return int(np.clip(_CARD_SHARE * torch.cuda.mem_get_info(net.device)[0] // (8 * numbers), 1, 2 ** 18))


def verify_regions(net: GraphNet, regions: Sequence[Region], seconds: float, *, sweep_only: bool = False,
                   tighten: Tuple[bool, ...] = (False, True), max_boxes: Optional[int] = None,
                   trial: Optional[float] = None) -> RegionsResult:
    """Decide regions by splits of their boxes.

    Args:
        net: The network. Its device does the work (`GraphNet.on`).
        regions: The regions, with finite boxes.
        seconds: The limit. It is checked before every wave.
        sweep_only: Bound each region once, without splits.
        tighten: For each search whether it bounds the arguments of the
            nonlinear operations by backward passes.
        max_boxes: A limit on the number of boxes.
        trial: After this share of the time the call ends early when the
            closed share says that it would not end in time.

    Returns:
        UNSAT for a region is a proof, rounding included. SAT comes with an
        input whose float64 output is unsafe, which is still to be checked on
        the file. The rest is UNKNOWN.
    """
    require_gradual_underflow()
    began = time.monotonic()
    LB, UB = (np.vstack([np.asarray(x, dtype=np.float64).reshape(1, -1) for x in side]) for side in (
        [r.lb for r in regions], [r.ub for r in regions]))
    status, points, boxes = [Status.UNKNOWN] * len(regions), [None] * len(regions), 0
    if not (np.isfinite(LB).all() and np.isfinite(UB).all() and (LB <= UB).all()):
        return RegionsResult(status, points, 0)
    options = dict(sweep_only=sweep_only, tighten=tighten, trial=trial)
    pieces = _pieces(net, LB, UB)
    alone, work = len(pieces) == 1, _HARDER ** np.minimum((LB != UB).sum(1), 8)
    pieces.sort(key=lambda piece: work[piece[1]].mean())        # what easy regions leave goes to the others
    for turn in range(1 if alone else 2):       # each piece gets its share, and in the second turn what is left
        opened = [[p for p in numbers if status[p] is Status.UNKNOWN] for _, numbers in pieces]
        waiting = sum(work[now].sum() for now in opened if now)
        for (small, _), now in zip(pieces, opened):
            left = began + seconds - time.monotonic()
            most = None if max_boxes is None else max_boxes - boxes
            if not now or not alone and (left <= 0 or most is not None and most <= 0):
                continue
            share, waiting = left * min(1.0, work[now].sum() / waiting), waiting - work[now].sum()
            started = time.monotonic()
            try:
                low, high, vary, part = LB[now], UB[now], None, net
                if small is not None:
                    ends = small.ends(net, low, high, min(1024, wave_size(net, 1, 0)), started + share)
                    if ends is not None:
                        (low, high), part, k = ends, small.net, len(small.changing)
                        vary = changing_inputs(low[:, :k], high[:, :k])     # the other inputs are numbers
                found = _verify(part, low, high, vary, [regions[p] for p in now],
                                share - (time.monotonic() - started), max_boxes=most, **options)
            except TimeoutError:
                continue
            except torch.OutOfMemoryError:
                if alone:
                    raise
                found = None
            if found is None:                   # what the other pieces have proved stays
                torch.cuda.empty_cache()
                continue
            boxes += found.boxes
            for p, answer, x in zip(now, found.status, found.points):
                if x is not None and part is not net:
                    x, at = LB[p].copy(), x[:k]
                    x[small.changing] = at
                    # The smaller network has an interval where the whole one has a number, so its output at a point
                    # can be unsafe where the output of the whole one is not.
                    if answer is Status.SAT and not _unsafe(net, x, regions[p]):
                        answer, x = Status.UNKNOWN, None
                status[p], points[p] = answer, x
    return RegionsResult(status, points, boxes)


def _unsafe(net: GraphNet, x: np.ndarray, region: Region) -> bool:
    """Whether the float64 output of the network at x is in an unsafe set of the region."""
    rows = _Rows([region], net.outputs)
    with torch.no_grad():
        y = net(torch.as_tensor(x[None], dtype=torch.float64, device=net.device))[0].cpu()
    inside = rows.G[0] @ y <= rows.g[0]
    return bool(((inside | ~rows.member[0]).all(-1) & torch.as_tensor(rows.used[0])).any())


def _pieces(net: GraphNet, LB, UB):
    """The numbers of the regions that are taken at once, each with the part
    of the network that their changing inputs reach (None: all of it)."""
    kinds, kind, count = np.unique(LB != UB, axis=0, return_inverse=True, return_counts=True)
    groups = [[i] for i in range(len(kinds)) if count[i] >= _FEW]
    few = [i for i in range(len(kinds)) if count[i] < _FEW]
    groups += [few] if few else []
    small = [fold(net, np.flatnonzero(kinds[group].any(0))) for group in groups]
    if not any(small):
        return [(None, np.arange(len(LB)))]
    pieces = []
    for group, part in zip(groups, small):
        mine = np.flatnonzero(np.isin(kind.reshape(-1), group))
        at_once = len(mine) if part is None else max(1, _NUMBERS // (2 * part.net.inputs))
        pieces += [(part, mine[i:i + at_once]) for i in range(0, len(mine), at_once)]
    return pieces


def _verify(net, LB, UB, vary, regions, seconds, sweep_only, tighten, max_boxes, trial) -> RegionsResult:
    """`verify_regions` on one network. `vary` are the inputs that the
    splits halve, (P, k). None: those that change."""
    began = time.monotonic()
    end = began + seconds
    status, points = [Status.UNKNOWN] * len(regions), [None] * len(regions)
    rows, on = _Rows(regions, net.outputs, net.device), dict(device=net.device)
    vary = changing_inputs(LB, UB) if vary is None else vary    # the parts of a region keep only these columns
    largest = wave_size(net, vary.shape[1], rows.G.shape[1])
    boxes, is_open = 0, np.ones(len(regions), dtype=bool)

    def bound(search, lb, ub, depth, sets, owner):
        """Bound a wave, and give the search the halves of the open boxes.
        Returns which boxes are not safe yet."""
        nonlocal boxes
        o = owner[:, 0]
        region = torch.as_tensor(o, **on)
        low, high, columns = LB[o], UB[o], vary[o]
        np.put_along_axis(low, columns, lb, 1)
        np.put_along_axis(high, columns, ub, 1)
        batch, losses = GraphBatch(net, low, high, columns, search.tighten), {}
        left = torch.as_tensor(sets, **on)
        G, g, member, chosen = rows.needed(region, left)
        above = {} if search.clauses else None
        margin, C = batch.outputs(G, g, losses, above)
        left = left & ~(torch.where(member, margin[:, None], -np.inf).amax(-1) > 0)
        box, number = torch.nonzero(left).unbind(1)
        boxes += len(o)
        if not len(box):
            return left.any(1).cpu().numpy()
        width = torch.as_tensor(ub - lb, **on)
        sums = rows.sums[region[box], number]
        sums = sums.gather(2, chosen[box][:, None].expand(-1, sums.shape[1], -1))
        mine = C.gather(2, batch.vary[:, None].expand(-1, C.shape[1], -1)) * width[:, None]
        loss = sum((x.sum(-1) for x in losses.values()), torch.zeros_like(margin))
        refuted, best, start, stop = _cut(margin[box], mine[box], sums, box, len(o), loss[box])
        if search.clauses and not refuted.all():
            pair = torch.nonzero(~refuted).flatten()
            of = box[pair]
            start, stop, none, matters = _inside(
                batch, torch.as_tensor(lb, **on), width, start, stop, of,
                (G[of], g[of], member[of, number[pair]], margin[of], {j: C_j[of] for j, C_j in above.items()}))
            refuted[pair[none]] = True
        left[box[refuted], number[refuted]] = False
        not_safe = left.any(1).cpu().numpy()
        parts = np.flatnonzero(not_safe)
        if not len(parts):
            return not_safe
        # The best sum for the first set that is left decides where to halve.
        weights = torch.zeros_like(margin)
        first = torch.as_tensor(np.unique(box[~refuted].cpu().numpy(), return_index=True)[1], **on)
        at = torch.as_tensor(parts, **on)
        weights[at] = best[~refuted][first]
        effect = batch.effects(C, losses, weights)[at].cpu().numpy()
        width, start, stop = (x[at].cpu().numpy() for x in (width, start, stop))
        error = 4 * 2.0 ** -53 * (np.abs(lb[parts]) + width)
        new_lb = np.maximum(lb[parts], lb[parts] + width * start - error)
        new_ub = np.minimum(ub[parts], lb[parts] + width * stop + error)
        if search.clauses:
            effect = matters[at].cpu().numpy() + 1e-6 * effect / (effect.max(1, keepdims=True) + 1e-300)
        effect = effect * np.divide(new_ub - new_lb, width, out=np.zeros_like(width), where=width > 0)
        # A point where the sum is least, and the middle of what is left.
        slope = (weights[:, None] @ mine)[at, 0].cpu().numpy()
        middle = new_lb + (new_ub - new_lb) / 2
        whole = np.round(middle)            # a value that must be whole leaves an interval next to it
        whole = np.where((abs(middle - whole) < 1e-6) & (whole >= lb[parts]) & (whole <= ub[parts]), whole, middle)
        for x_vary in (np.where(slope >= 0, new_lb, new_ub), whole):
            x = low[parts]
            np.put_along_axis(x, columns[parts], x_vary, 1)
            y = net(torch.as_tensor(x, **on))
            unsafe = torch.einsum("brm,bm->br", G[at], y) <= g[at]
            # A set that was refuted on the box has no unsafe output in it.
            hit = ((unsafe[:, None] | ~member[at]).all(-1) & left[at]).any(-1)
            for i in torch.nonzero(hit).flatten().tolist():
                p = int(o[parts[i]])
                if is_open[p]:
                    is_open[p], status[p], points[p] = False, Status.SAT, x[i].copy()
        keep = is_open[o[parts]]
        if sweep_only or not keep.any():
            return not_safe
        parts, effect, new_lb, new_ub, left = parts[keep], effect[keep], new_lb[keep], new_ub[keep], left.cpu().numpy()
        thin = ~(new_ub - new_lb > _MIN_WIDTH).any(1)
        # What is left of a box can be thin. It is bounded once more, as a whole.
        again = thin & (width[keep] > _MIN_WIDTH).any(1)
        search.stuck[o[parts[thin & ~again]]] = True
        search.keep(new_lb[again], new_ub[again], depth[parts[again]], left[parts[again]], owner[parts[again]])
        parts, effect, new_lb, new_ub = parts[~thin], effect[~thin], new_lb[~thin], new_ub[~thin]
        if len(parts):
            before = search.pending
            search.halve(new_lb, new_ub, depth[parts], left[parts], np.nan_to_num(effect), _MIN_WIDTH, owner[parts])
            assert search.pending == before + 2 * len(parts)
            np.add.at(search.count, o[parts], 2)
        return not_safe

    def timed(search, *chunk):
        start = time.monotonic()
        try:
            not_safe = bound(search, *chunk)
        except torch.OutOfMemoryError:
            if len(chunk[0]) == 1:
                raise
            not_safe = None
        if not_safe is None:                # nothing was kept from these boxes, so they come again in two halves
            torch.cuda.empty_cache()
            half = len(chunk[0]) // 2
            search.largest = search.wave = max(1, half)
            return np.concatenate([timed(search, *(x[:half] for x in chunk)), timed(search, *(x[half:] for x in chunk))])
        search.seconds += (used := time.monotonic() - start)
        np.add.at(search.closed, chunk[4][~not_safe, 0], np.ldexp(1.0, -chunk[2][~not_safe]))
        full = len(chunk[0]) >= search.wave
        if used > 1.0:
            search.wave = max(1, min(search.wave, len(chunk[0])) // 2)
        elif used < 0.4 and full:
            search.wave = min(search.largest, 2 * search.wave)
        return not_safe

    def without(search):
        """Go on without a search for which a single box is too large. The
        others hold the whole regions. Returns whether there is another."""
        search.give_up()
        torch.cuda.empty_cache()
        return len(searches) < len(modes) and not sweep_only or any(not s.lost for s in searches)

    def hopeless():
        """Whether all regions together would take much more than the limit."""
        used = time.monotonic() - began
        if trial is None or used < trial * seconds:
            return False
        share = np.where(is_open, np.max([s.closed for s in searches], 0), 1.0).mean() if searches else 0.0
        return used > _HOPE * share * seconds

    searches: List[_Search] = []
    modes = [(t, False) for t in tighten]       # for each search: tighten, clauses
    with torch.no_grad():
        while is_open.any() and time.monotonic() < end and (max_boxes is None or boxes < max_boxes) and not hopeless():
            if not searches or len(searches) < len(modes) and not sweep_only and (
                    modes[len(searches)][1] or all(s.seconds > 1.0 or not s.pending for s in searches)):
                search = _Search(_largest_effect, *modes[len(searches)], len(regions))
                search.largest = largest
                search.wave = min(largest, 4 if search.tighten else 64)
                searches.append(search)
                todo, whole = np.flatnonzero(is_open), True
                if len(searches) > 1:
                    # It takes its turns with all open regions, the first one
                    # first. The searches before it began with the last one.
                    todo = todo[::-1]
                    search.keep(np.take_along_axis(LB[todo], vary[todo], 1), np.take_along_axis(UB[todo], vary[todo], 1),
                                np.zeros(len(todo), dtype=np.int64), rows.used[todo], todo[:, None])
                    continue
                # The first search goes once over all regions.
                while len(todo):
                    if time.monotonic() > end:
                        whole = False
                        break
                    now, todo = todo[:search.wave], todo[search.wave:]
                    try:
                        not_safe = timed(search, np.take_along_axis(LB[now], vary[now], 1),
                                         np.take_along_axis(UB[now], vary[now], 1), np.zeros(len(now), dtype=np.int64),
                                         rows.used[now], now[:, None])
                    except torch.OutOfMemoryError:
                        if not without(search):
                            raise
                        break
                    for p in now[~not_safe]:
                        is_open[p], status[p] = False, Status.UNSAT
                if not whole or sweep_only:
                    break
                if is_open.any():
                    p = int(np.flatnonzero(is_open)[0])
                    if _like_clauses(net, LB[p:p + 1], UB[p:p + 1], vary[p:p + 1], rows.G[p:p + 1], rows.g[p:p + 1],
                                     rows.member[p][torch.as_tensor(rows.used[p], **on)]):
                        modes.insert(1, (False, True))
                continue
            alive = [s for s in searches if s.pending]
            if not alive:
                if len(searches) == len(modes):
                    break
                continue
            # The first search closes its first parts only after some levels of halves.
            first = next((s for s in alive if s.clauses), alive[0])
            early = (first.clauses or first is searches[0]) and first.seconds < _EARLY * seconds
            favourite = first if early else max(alive, key=lambda s: s.rate)
            if favourite.ends_within(0.8 * (end - time.monotonic()), is_open):
                search = favourite
            else:
                search = min(alive, key=lambda s: s.turn(favourite))
            lb, ub, depth, sets, owner = search.take(min(search.wave, search.pending))
            np.subtract.at(search.count, owner[:, 0], 1)
            keep = is_open[owner[:, 0]] & ~search.stuck[owner[:, 0]]
            if not keep.any():
                continue
            try:
                timed(search, lb[keep], ub[keep], depth[keep], sets[keep], owner[keep])
            except torch.OutOfMemoryError:
                if not without(search):
                    raise
                continue
            touched = np.unique(owner[keep, 0])
            for p in touched[(search.count[touched] == 0) & ~search.stuck[touched] & is_open[touched]]:
                is_open[p], status[p] = False, Status.UNSAT
    return RegionsResult(status, points, boxes)
