"""
The part of a `GraphNet` that the changing inputs of a region reach.

A region often changes few inputs. What depends on the others alone is one
number for the whole region and for every part of it. `fold` returns the
network of the operations that are left for regions which change the same
inputs. The numbers become inputs of it: `Folded.ends` computes them once for
each region. Whole branches can go this way, and the tokens of a set that a
region does not change.

Rounding. A number lies in the interval that `GraphBatch` gives for it on the
point, which counts every error on the way there. That interval is the box of
the new input, so the bounds hold for the exact number.
"""

import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from n2v.refine.graph import _MAX_ENTRIES, GraphNet, LastAxis, Matrix, Op
from n2v.refine.graph_bounds import _LOST, _U, GraphBatch, _middle

_WORTH = 0.6            # the most that may be left of the entries of all operations


class _Kept(Exception):
    """An operation that cannot be split into numbers and the rest."""


@dataclass
class _Pick:
    """A map that takes some inputs of the new network in their order."""

    start: int
    count: int

    def matrix(self, columns: int) -> Matrix:
        at = np.arange(self.count)
        one = sp.csr_matrix((np.ones(self.count), (at, self.start + at)), (self.count, columns))
        return Matrix(one, one)


@dataclass
class Folded:
    """A smaller network for boxes that change only the inputs `changing`.
    These come first among its inputs. The others are numbers: entries of an
    operation (`source`, None), or what the unchanging part of its arguments
    adds to an affine operation (None, operation)."""

    net: GraphNet
    changing: np.ndarray
    numbers: List[Tuple[Optional[int], Optional[int], torch.Tensor]]
    live: List[torch.Tensor]

    def ends(self, whole: GraphNet, lb: np.ndarray, ub: np.ndarray, at_once: int = 64, until: float = np.inf):
        """The boxes of the new inputs for boxes (B, n) of the whole network,
        or None if a number of one of them is not finite. `at_once` boxes are
        done together.

        Raises:
            TimeoutError: `time.monotonic()` has passed `until`.
        """
        low, high, start = [], [], 0
        while start < len(lb):
            if time.monotonic() > until:
                raise TimeoutError
            points = lb[start:start + at_once].copy()
            points[:, self.changing] += (ub - lb)[start:start + at_once][:, self.changing] / 2
            try:
                ends = self._ends(whole, points)
            except torch.OutOfMemoryError:
                if len(points) == 1:
                    raise
                ends, at_once = None, len(points) // 2
            else:
                if ends is None:
                    return None
                low.append(ends[0])
                high.append(ends[1])
                start += len(points)
            if ends is None:                    # after the except block, which still holds the tensors
                torch.cuda.empty_cache()
        low, high = np.vstack(low), np.vstack(high)
        if not (np.isfinite(low).all() and np.isfinite(high).all()):
            return None
        return np.hstack([lb[:, self.changing], low]), np.hstack([ub[:, self.changing], high])

    def _ends(self, whole: GraphNet, points: np.ndarray):
        """The ends of the numbers for each point, or None if one has none."""
        with torch.no_grad():
            batch = GraphBatch(whole, points, points)
            if not bool(batch.valid.all()):
                return None
            ends = [self._number(batch, *number) for number in self.numbers]
            if not ends:                        # the inputs that do not change reach no output
                return [np.zeros((len(points), 0))] * 2
            return [torch.cat([end[side] for end in ends], 1).cpu().numpy() for side in (0, 1)]

    def _number(self, batch: GraphBatch, source, into, rows):
        if into is None:
            return batch.lo[source][:, rows], batch.hi[source][:, rows]
        op = batch.net.ops[into]
        value = size = error = 0.0
        for linear, s in zip(op.maps, op.of):
            middle, radius = _middle(batch.lo[s], batch.hi[s])
            still = ~self.live[s].to(middle.device)
            middle, radius = middle * still, radius * still
            value = value + linear.forward(middle)
            size, error = size + linear.size(middle.abs()), error + linear.size(radius)
        # K counts more roundings than all operations have, those behind the entries too.
        error = (error + batch.K * (size + error)) * (1 + 1e-9) + 4 * _U * value.abs() + _LOST
        return (value - error)[:, rows], (value + error)[:, rows]


def fold(net: GraphNet, changing: np.ndarray) -> Optional[Folded]:
    """The network for boxes that change only the inputs with these numbers.

    Returns None if there is little to leave out, or if an operation has parts
    of both kinds that this module does not know how to separate. The whole
    network is then the one to use."""
    if len(changing) in (0, net.inputs) or any(op.run is not None for op in net.ops):
        return None
    keep = torch.zeros(net.inputs, dtype=torch.bool)
    keep[torch.as_tensor(changing)] = True
    live = _reached(net, keep)
    if sum(int(x.sum()) for x in live) > _WORTH * sum(op.width for op in net.ops):
        return None
    try:
        small, numbers = _smaller(net, live)
    except _Kept:
        return None
    numbers = [(source, into, rows.to(net.device)) for source, into, rows in numbers]
    return Folded(small.on(net.device), np.asarray(changing), numbers, live)


def _pattern(linear, reached: torch.Tensor) -> torch.Tensor:
    """Which rows of a map have an entry in the columns that are reached."""
    if isinstance(linear, Matrix):
        # Entries are counted, since the product of two small magnitudes can be 0.
        count = [sp.csr_matrix((np.ones(X.nnz), X.indices, X.indptr), X.shape) @ reached.numpy().astype(np.float64)
                 for X in linear.sparse]
        return torch.as_tensor(count[0] + count[1] > 0)
    if isinstance(linear, LastAxis):            # by whole blocks
        return reached.reshape(-1, linear.q).any(1).repeat_interleave(linear.r)
    return torch.full((linear.rows,), bool(reached.any()))


def _reached(net: GraphNet, keep: torch.Tensor) -> List[torch.Tensor]:
    """For each operation the entries that depend on the inputs `keep`."""
    live = [keep]
    for op in net.ops[1:]:
        if op.kind == "affine":
            parts = [_pattern(linear, live[s]) for linear, s in zip(op.maps, op.of)]
        else:
            parts = [live[s] for s in op.of]
        live.append(torch.stack(parts).any(0) if parts else torch.zeros(op.width, dtype=torch.bool))
    return live


def _part(linear, rows: torch.Tensor, columns: torch.Tensor):
    """The map from the given columns to the given rows."""
    if bool(rows.all()) and bool(columns.all()):
        return linear
    if isinstance(linear, LastAxis):
        blocks = columns.reshape(-1, linear.q)
        used = blocks.any(1)
        same = blocks[used][0]                  # the columns that a block keeps
        if bool((blocks[used] == same).all()) and torch.equal(rows, used.repeat_interleave(linear.r)):
            return LastAxis(linear.C.cpu()[same].numpy(), int(used.sum()))
        if int(rows.sum()) * linear.q > _MAX_ENTRIES:
            raise _Kept
        W = sp.kron(sp.identity(len(blocks)), sp.csr_matrix(linear.C.cpu().numpy().T), format="csr")
        M = abs(W)
    elif isinstance(linear, Matrix):
        W, M = linear.sparse
    else:
        raise _Kept
    rows, columns = (torch.nonzero(x).flatten().numpy() for x in (rows, columns))
    return Matrix(W[rows][:, columns], M[rows][:, columns])


def _smaller(net: GraphNet, live: List[torch.Tensor]):
    """The network of the entries that are reached, and its new inputs."""
    changing, last = int(live[0].sum()), len(net.ops) - 1
    numbers, width = [], changing

    def pick(source, into, rows) -> _Pick:
        nonlocal width
        numbers.append((source, into, torch.nonzero(rows).flatten()))
        width += int(rows.sum())
        return _Pick(width - int(rows.sum()), int(rows.sum()))

    def taken(map_: _Pick) -> int:
        """An operation that is some of the inputs."""
        zero = torch.zeros(map_.count, dtype=torch.float64)
        ops.append(Op("affine", map_.count, (0,), (map_,), zero, zero))
        return len(ops) - 1
    ops: List[Op] = [Op("input", 0)]
    place: Dict[int, int] = {0: taken(_Pick(0, changing))}
    for j, op in enumerate(net.ops[1:], start=1):
        rows = live[j]
        if j == last:                           # every output stays
            if op.kind != "affine" and not bool(rows.all()):
                raise _Kept
            rows = torch.ones_like(rows)
        if not bool(rows.any()):
            continue
        if op.kind == "affine":
            maps, of, still = [], [], False
            for linear, s in zip(op.maps, op.of):
                still = still or bool(_pattern(linear, ~live[s])[rows].any())
                if bool(live[s].any()):
                    maps.append(_part(linear, rows, live[s]))
                    of.append(place[s])
            if still:
                maps.append(pick(None, j, rows))
                of.append(0)
            new = replace(op, maps=tuple(maps), of=tuple(of), b=op.b.cpu()[rows], b_size=op.b_size.cpu()[rows])
        elif op.kind == "product":
            of = []
            for s in op.of:
                if bool(live[s][rows].all()):
                    of.append(place[s])
                elif bool(live[s][rows].any()):
                    raise _Kept
                else:
                    of.append(taken(pick(s, None, rows)))
            new = replace(op, of=tuple(of))
        else:
            new = replace(op, of=(place[op.of[0]],), table=None if op.table is None else op.table.on("cpu").part(rows))
        place[j] = len(ops)
        ops.append(replace(new, width=int(rows.sum())))
    ops[0] = Op("input", width)
    for j, op in enumerate(ops):
        if any(isinstance(m, _Pick) for m in op.maps):
            ops[j] = replace(op, maps=tuple(m.matrix(width) if isinstance(m, _Pick) else m for m in op.maps))
    return GraphNet(ops), numbers
