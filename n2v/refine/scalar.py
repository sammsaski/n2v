"""
Functions of one number, written by a network as sums of ReLUs and products.

An exporter without a sigmoid writes 54 ReLUs of the same number and adds them
with weights, and a sine becomes a remainder, two folds and a product of such
sums. Bounded one by one, these ReLUs lose what the sum has: a range from 0 to
1, one slope at a time. `Piecewise` composes them exactly, with fractions, to
one function: a polynomial of degree 2 at most on each piece. `Table` bounds
many of these functions over many intervals at once.

Rounding. The coefficients that a network gives are taken as the numbers of
float64 that the reader has. They differ from the exact ones by `count` times
2^-53 of `size` at most, a bound that every step carries along. A table moves
its bounds outward by 2^-36 of the size. A jump or a kink can lie elsewhere by
that share too, so a piece counts for an interval that comes within 2^-36 of
it, and it is bounded up to there.

The jumps of two floors can lie in another order than their stored places,
and a function between the two would be missing. So the reader gives one
function the jumps of one floor only.
"""

import math
from bisect import bisect_right
from fractions import Fraction
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

_RESERVE = 2.0 ** -36
_MOST_COUNT = 2 ** 15               # roundings that the reserve covers, with a factor of 4
_MOST_COUNT_AT_A_JUMP = 2 ** 9      # the same where they move a jump, whose place can be 2^6 times as sensitive
_MOST_PIECES = 4096
_FAR = 1e6                          # beyond, no function is known
_AT_ONCE = 2 ** 23                  # numbers in one step of a table

Polynomial = Tuple[Fraction, Fraction, Fraction]
_ZERO = (Fraction(0),) * 3
_LEAST = 1e-250                     # sizes below this are not used, so none becomes 0


class Piecewise:
    """A function of one number: `pieces[i]` between `breaks[i - 1]` and `breaks[i]`, with the value of the piece on
    the right at a break. It is known on [start, end), or everywhere if these are None."""

    def __init__(self, breaks: List[Fraction], pieces: List[Polynomial], size: Tuple[float, float, float], count: int,
                 start: Optional[Fraction] = None, end: Optional[Fraction] = None):
        self.breaks, self.pieces, self.size, self.count, self.start, self.end = breaks, pieces, size, count, start, end

    @staticmethod
    def identity() -> "Piecewise":
        return Piecewise([], [(Fraction(0), Fraction(1), Fraction(0))], (0.0, 1.0, 0.0), 0)

    @property
    def degree(self) -> int:
        return max(2 if p[2] else 1 if p[1] else 0 for p in self.pieces)

    @property
    def is_line(self) -> bool:
        return not self.breaks and self.degree <= 1

    def __call__(self, x: Fraction) -> Fraction:
        c0, c1, c2 = self.pieces[bisect_right(self.breaks, x)]
        return c0 + x * (c1 + x * c2)

    @staticmethod
    def combine(terms: Iterable[Tuple["Piecewise", float, float]], b: float, b_size: float, count: int = 0
                ) -> Optional["Piecewise"]:
        """The sum of functions times weights, plus b. A term has its weight and the size of it. None if a size is too
        small for float64."""
        terms = list(terms)
        total, steps = [Fraction(b), Fraction(0), Fraction(0)], {}
        size, start, end = [b_size, 0.0, 0.0], None, None
        for f, weight, weight_size in terms:
            w = Fraction(weight)
            for i in range(3):
                total[i] += w * f.pieces[0][i]
                size[i] += weight_size * f.size[i]
                if weight_size and f.size[i] and weight_size * f.size[i] < _LEAST:
                    return None
            for at, before, after in zip(f.breaks, f.pieces, f.pieces[1:]):
                step = steps.setdefault(at, [Fraction(0)] * 3)
                for i in range(3):
                    step[i] += w * (after[i] - before[i])
            start = f.start if start is None else start if f.start is None else max(start, f.start)
            end = f.end if end is None else end if f.end is None else min(end, f.end)
        breaks, pieces = [], [tuple(total)]
        for at in sorted(steps):
            if any(steps[at]):
                total = [a + d for a, d in zip(total, steps[at])]
                breaks.append(at)
                pieces.append(tuple(total))
        most = max((f.count for f, _, _ in terms), default=0)
        return Piecewise(breaks, pieces, tuple(s * (1 + 1e-9) for s in size), most + count + len(terms) + 2, start, end)

    def _with(self, breaks, pieces, size, count, start=None, end=None) -> "Piecewise":
        """Without the breaks at which nothing changes."""
        kept, last = [], [pieces[0]]
        for at, piece in zip(breaks, pieces[1:]):
            if piece != last[-1]:
                kept.append(at)
                last.append(piece)
        return Piecewise(kept, last, size, count, self.start if start is None else start, self.end if end is None else end)

    def relu(self) -> Optional["Piecewise"]:
        if self.degree > 1:
            return None
        breaks, pieces = [], []
        for i, (c0, c1, _) in enumerate(self.pieces):
            low = self.breaks[i - 1] if i else None
            high = self.breaks[i] if i < len(self.breaks) else None
            if low is not None:
                breaks.append(low)
            piece = (c0, c1, Fraction(0))
            if c1 == 0:
                pieces.append(piece if c0 > 0 else _ZERO)
                continue
            root = -c0 / c1
            if (low is None or low < root) and (high is None or root < high):
                breaks.append(root)
                pieces += [_ZERO, piece] if c1 > 0 else [piece, _ZERO]
            else:                           # one sign: right of the root or left of it
                right = low is not None and low >= root
                pieces.append(piece if right == (c1 > 0) else _ZERO)
        return self._with(breaks, pieces, self.size, self.count)

    def floor(self, values: range) -> Optional["Piecewise"]:
        """The floor of a rising line, known where it is one of these values."""
        if not self.is_line or self.pieces[0][1] <= 0 or self.count > _MOST_COUNT_AT_A_JUMP:
            return None
        c0, c1, _ = self.pieces[0]
        if max(self.size[:2]) > 64 * float(c1):
            return None                     # its error would move the jumps too far
        at = [(n - c0) / c1 for n in range(values.start, values.stop + 1)]
        start = at[0] if self.start is None else max(at[0], self.start)
        end = at[-1] if self.end is None else min(at[-1], self.end)
        return Piecewise(at[1:-1], [(Fraction(n), Fraction(0), Fraction(0)) for n in values],
                         (self.size[0] + 1, self.size[1], 0.0), self.count, start, end)

    def times(self, other: "Piecewise") -> Optional["Piecewise"]:
        breaks = sorted(set(self.breaks) | set(other.breaks))
        pieces = []
        for i in range(len(breaks) + 1):
            # A piece holds from its left end on, the first one before the first break.
            p, q = (f.pieces[bisect_right(f.breaks, breaks[i - 1])] if i else f.pieces[0] for f in (self, other))
            if p[1] * q[2] or p[2] * q[1] or p[2] * q[2]:
                return None
            pieces.append((p[0] * q[0], p[0] * q[1] + p[1] * q[0], p[0] * q[2] + p[1] * q[1] + p[2] * q[0]))
        s, t = self.size, other.size
        if any(s[i] and t[j] and (i + j > 2 or s[i] * t[j] < _LEAST) for i in range(3) for j in range(3)):
            return None
        size = (s[0] * t[0], s[0] * t[1] + s[1] * t[0], s[0] * t[2] + s[1] * t[1] + s[2] * t[0])
        limits = [[v for v in pair if v is not None] for pair in ((self.start, other.start), (self.end, other.end))]
        return self._with(breaks, pieces, tuple(v * (1 + 1e-9) for v in size), self.count + other.count + 2,
                          max(limits[0], default=None), min(limits[1], default=None))


def usable(f: Optional[Piecewise]) -> bool:
    """Whether a table can hold the function."""
    return f is not None and f.count <= _MOST_COUNT and len(f.breaks) <= _MOST_PIECES


class Table:
    """Functions for the entries of an operation: entry i has functions[index[i]]."""

    def __init__(self, functions: Sequence[Piecewise], index: np.ndarray):
        used, index = np.unique(index, return_inverse=True)
        functions = [functions[i] for i in used]
        if not all(map(usable, functions)):
            raise ValueError("a function with too many pieces or roundings")
        most = max(len(f.breaks) for f in functions)
        ends, pieces = np.full((len(functions), most + 2), np.inf), np.zeros((len(functions), most + 1, 3))
        known, size = np.zeros((len(functions), 2)), np.zeros((len(functions), 3))
        for i, f in enumerate(functions):
            ends[i, 0] = -np.inf
            ends[i, 1:1 + len(f.breaks)] = [float(b) for b in f.breaks]
            pieces[i] = [[float(c) for c in f.pieces[min(j, len(f.breaks))]] for j in range(most + 1)]
            for side, end in enumerate((f.start, f.end)):
                far = _FAR if end is None else min(_FAR, (-1, 1)[side] * float(end))
                known[i, side] = (-1, 1)[side] * (far - (0.0 if end is None else 2 * _RESERVE * (1 + abs(far))))
            size[i] = f.size
        size += np.abs(pieces).max(1)
        self.count = len(index)
        self._set(*(torch.as_tensor(a[index]) for a in (ends, pieces, known, size)))

    def _set(self, ends, pieces, known, size) -> None:
        self.ends, self.pieces, self.known, self.size = ends, pieces, known, size
        near = torch.where(torch.isfinite(ends), _RESERVE * (1 + ends.abs()), 0.0)
        self.left, self.right = (ends - near)[:, :-1], (ends + near)[:, 1:]

    def on(self, device) -> "Table":
        table = object.__new__(Table)
        table.count = self.count
        table._set(*(a.to(device) for a in (self.ends, self.pieces, self.known, self.size)))
        return table

    def part(self, entries: torch.Tensor) -> "Table":
        """The functions of some of the entries."""
        table = object.__new__(Table)
        table.count = int(entries.sum())
        table._set(*(a[entries] for a in (self.ends, self.pieces, self.known, self.size)))
        return table

    def values(self, x: torch.Tensor) -> torch.Tensor:
        """The functions at x (B, width)."""
        piece = (x[..., None] >= self.ends[:, 1:-1]).sum(-1)
        c = self.pieces[torch.arange(self.count, device=x.device), piece]
        return c[..., 0] + x * (c[..., 1] + x * c[..., 2])

    def inside(self, l: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Whether the functions are known on [l, u]."""
        return (l >= self.known[:, 0]) & (u <= self.known[:, 1])

    def _extremes(self, l, u, line: bool):
        """(slope, low, high), for a few intervals at a time: a step needs a number for each piece."""
        at_once = max(1, _AT_ONCE // self.pieces[..., 0].numel())
        parts = [self._extremes_of(a, z, line) for a, z in zip(l.split(at_once), u.split(at_once))]
        return tuple(map(torch.cat, zip(*parts))) if parts else (l, l, u)

    def _pad(self, far, slope=0.0):
        """What the bounds move outward on intervals that reach `far` from 0: the share of the sizes for the
        rounding of the coefficients, and what a kink changes that lies elsewhere by that share."""
        size = self.size
        return _RESERVE * (size[:, 0] + far * (size[:, 1] + slope + far * size[:, 2])
                           + 4 * (1 + far) * (size[:, 1] + 2 * (1 + far) * size[:, 2]))

    def _extremes_of(self, l, u, line: bool):
        # A piece holds up to the exact place of its end, which is within `left` and `right`.
        a = torch.minimum(torch.maximum(l[..., None], self.left), u[..., None])
        z = torch.maximum(torch.minimum(u[..., None], self.right), l[..., None])
        used = (self.left <= u[..., None]) & (self.right >= l[..., None])
        c0, c1, c2 = self.pieces.unbind(-1)
        slope = torch.zeros_like(l)
        if line:
            steep = torch.where(used, torch.maximum((c1 + 2 * c2 * a).abs(), (c1 + 2 * c2 * z).abs()), 0.0).amax(-1)
            wide = u - l > 1e-7 * (1 + l.abs())
            middle = l + (u - l) / 2
            first, last = torch.where(wide, l, middle), torch.where(wide, u, middle + 1e-6)
            slope = ((self.values(last) - self.values(first)) / (last - first)).clamp(-steep, steep)
        c1 = c1 - slope[..., None]
        turn = torch.where(c2 != 0, -c1 / (2 * torch.where(c2 != 0, c2, 1.0)), a)
        turn = torch.minimum(torch.maximum(turn, a), z)
        low, high = torch.full_like(l, math.inf), torch.full_like(l, -math.inf)
        for x in (a, z, turn):
            y = c0 + x * (c1 + x * c2)
            low = torch.minimum(low, torch.where(used, y, math.inf).amin(-1))
            high = torch.maximum(high, torch.where(used, y, -math.inf).amax(-1))
        pad = self._pad(torch.maximum(l.abs(), u.abs()), slope.abs())
        return slope, low - pad, high + pad

    def lines(self, l: torch.Tensor, u: torch.Tensor):
        """(slope, low, high) with slope x + low <= f(x) <= slope x + high on [l, u]."""
        return self._extremes(l, u, True)

    def range(self, l: torch.Tensor, u: torch.Tensor):
        """The least and the greatest value on [l, u], outward."""
        return self._extremes(l, u, False)[1:]

    def preimage(self, l: torch.Tensor, u: torch.Tensor, low: torch.Tensor, high: torch.Tensor):
        """The ends of an interval with every x in [l, u] whose value is in [low, high], outward. Without such an x
        the first end is the greater one."""
        at_once = max(1, _AT_ONCE // self.pieces[..., 0].numel())
        parts = [self._preimage_of(*part) for part in zip(*(x.split(at_once) for x in (l, u, low, high)))]
        return tuple(map(torch.cat, zip(*parts))) if parts else (l, u)

    def _preimage_of(self, l, u, low, high):
        pad = self._pad(torch.maximum(l.abs(), u.abs()))
        low, high = (low - pad - _RESERVE * low.abs())[..., None], (high + pad + _RESERVE * high.abs())[..., None]
        a, z = torch.maximum(l[..., None], self.left), torch.minimum(u[..., None], self.right)
        c0, c1, c2 = self.pieces.unbind(-1)
        # Where a line enters and leaves the values. A parabola is kept whole.
        line = (c2 == 0) & (c1 != 0)
        steep = torch.where(line, c1, 1.0)
        first, last = (low - c0) / steep, (high - c0) / steep
        first, last = torch.minimum(first, last), torch.maximum(first, last)
        near = _RESERVE * (1 + first.abs() + last.abs())
        a, z = torch.where(line, torch.maximum(a, first - near), a), torch.where(line, torch.minimum(z, last + near), z)
        some = (a <= z) & ((c1 != 0) | (c2 != 0) | ((c0 >= low) & (c0 <= high)))
        return torch.where(some, a, torch.inf).amin(-1), torch.where(some, z, -torch.inf).amax(-1)
