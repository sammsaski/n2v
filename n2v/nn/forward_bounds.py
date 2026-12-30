"""Proofs for ReLU networks and boxes in which few inputs change, by forward passes on the CPU or the graphics card.

Over such a box almost all of a network is fixed, whatever its size. Each value is written as

    v = h + l + sum_k e_k G_k + d,        e_k in [-1, 1],        |d| <= r.

There is one e_k for each input that changes, one for each ReLU whose sign is open, and one for each maximum without
a clear winner. So the cost grows with their number and not with the numbers of inputs or ReLUs. If the bounds of the
outputs are too weak, the box is halved.

Precision
    d holds only rounding, and r grows about tenfold with each layer, because the bound |W| r ignores all signs. With
    plain 64-bit sums, r would open the sign of most ReLUs of a network with 16 layers. So the center h + l has
    twice the length, with |l| far below |h|, and each layer is computed with nearly no error: weights and values are
    cut into parts with few bits, so that the products of the large parts and all their partial sums are exact in
    any order. The rest of a sum is small, and so is its rounding. The parts G_k are cut in the same way.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
import torch

from n2v.nn.conv_bounds import ConvNet, Op
from n2v.utils.ns_certificate import require_gradual_underflow

_U = torch.finfo(torch.float64).eps / 2
_TINY = 1e-290                                  # more than all that is lost below the range of the numbers
_UP = 1.0000001                                 # more than the rounding of a sum of absolute values


@dataclass
class Form:
    """A value of the network over the box. ``G`` holds blocks (number of the first symbol, [k, *shape])."""
    h: torch.Tensor                             # [1, *shape], like l and r
    l: torch.Tensor  # noqa: E741
    G: List[Tuple[int, torch.Tensor]]
    r: torch.Tensor

    def symbols(self) -> int:
        return sum(len(g) for _, g in self.G)

    def reach(self) -> torch.Tensor:
        """At least |v - h|."""
        total = self.r.clone()
        for _, g in self.G:
            total += g.abs().sum(0, keepdim=True)
        return total * (1 + 4 * (self.symbols() + 10) * _U) + 2 * self.l.abs()


class _TimeUp(Exception):
    pass


def _cut(x, bits):
    """x = p + rest without an error. In each row p is a multiple of a power of two, at most 2^bits times."""
    power = torch.frexp(x.abs().flatten(1).amax(1))[1].clamp_min(-900) - bits
    unit = torch.ldexp(torch.ones_like(x[:, :1].flatten(1)[:, 0]), power).reshape(-1, *[1] * (x.dim() - 1))
    p = torch.round(x / unit) * unit
    return p, x - p


def _two(a, b):
    """The rounded sum and its error, which is a number again (Knuth)."""
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


class ForwardSearch:
    """Proofs for the outputs y of a network over a box. ``net`` comes from ``load_conv_onnx``.

    ``memory`` limits the bytes of all symbols of one value. ReLUs and maxima beyond it go into r, the largest ones
    last. A box in which more than ``most`` inputs change is left alone. After ``prove``, ``parts`` is the number of
    boxes and ``witness`` an input that seems to be a counterexample.
    """

    def __init__(self, net: ConvNet, device="cpu", log=None, memory=None, most=2000):
        self.net, self.log = net.to(device, torch.float64), log or (lambda *_: None)
        if memory is None:
            memory = 0.55 * torch.cuda.mem_get_info(device)[0] if torch.device(device).type == "cuda" else 2 ** 31
        self.memory, self.most, self.end = memory, most, math.inf
        self.parts, self.witness, self.count = 0, None, 0
        self.room: Callable[[int, int], int] = lambda entries, used: int(self.memory // (8 * entries)) - used
        self.last_reader = {k: j for j, op in enumerate(self.net.ops) for k in op.inputs}

    # ---- one pass ----

    def _start(self, lb, ub) -> Form:
        """The input. Only the entries that change get a symbol."""
        shape = self.net.shapes[0]
        h = (lb + ub) / 2
        half = torch.maximum(ub - h, h - lb) * (1 + 4 * _U)
        self.free = torch.nonzero(ub > lb).flatten()
        self.count = 0
        zero = torch.zeros((1, *shape), dtype=torch.float64, device=h.device)
        return Form(h.reshape(1, *shape), zero, self._grow([], self.free, half[self.free], shape), zero.clone())

    @staticmethod
    def _length(shape) -> int:
        """How many symbols a block holds: at most half a gigabyte."""
        return max(1, min(256, 2 ** 26 // int(np.prod(shape))))

    def _grow(self, G, where, sizes, shape):
        """One new symbol for each of the entries ``where``."""
        entries, G, block = int(np.prod(shape)), list(G), self._length(shape)
        for i in range(0, len(where), block):
            at = where[i:i + block]
            new = torch.zeros((len(at), entries), dtype=torch.float64, device=where.device)
            new[torch.arange(len(at), device=where.device), at] = sizes[i:i + block]
            new, start = new.reshape(len(at), *shape), self.count
            self.count += len(at)
            if G and G[-1][0] + len(G[-1][1]) == start and len(G[-1][1]) + len(at) <= block:
                G[-1] = (G[-1][0], torch.cat([G[-1][1], new]))
            else:
                G.append((start, new))
        return G

    def _new(self, v, r, half, exact_enough):
        """Adds the errors ``half`` [1, *shape] >= 0 to a form: as symbols, or to r if they are only rounding or if
        there is no room. Returns the blocks and r."""
        half = half * (1 + 8 * _U)
        want = ((half > 0) & ~exact_enough).flatten()
        where, shape = torch.nonzero(want).flatten(), half.shape[1:]
        room = max(0, self.room(want.numel(), sum(len(g) for _, g in v)))
        if len(where) > room:
            where = where[torch.topk(half.flatten()[where], room).indices.sort().values]
        kept = torch.zeros_like(want)
        kept[where] = True
        r = torch.where(kept.reshape(half.shape) | (half == 0), r, (r + half) * (1 + 4 * _U))
        return self._grow(v, where, half.flatten()[where], shape), r

    def _affine(self, op: Op, v: Form, spend=False) -> Form:
        """W v + b. With ``spend`` the blocks of v are given up one by one, which saves memory."""
        net, W, h, l = self.net, op.W, v.h, v.l
        terms = {"conv": lambda: W[0].numel(), "deconv": lambda: W[:, 0].numel(), "linear": lambda: W.shape[1],
                 "scale": lambda: 1}[op.kind]()
        free = 52 - math.ceil(math.log2(terms))         # bits(W) + bits(value) + bits(terms) stay below 53
        few, many = free // 2, free - free // 2
        K = 1.01 * (terms + 10) * _U
        flat = W.reshape(1, -1)
        W1, rest = (z.reshape(W.shape) for z in _cut(flat, few))
        W2, W3 = (z.reshape(W.shape) for z in _cut(rest.reshape(1, -1), few))
        size = W.abs()
        x1, x23 = _cut(h, many)
        x2, x3 = _cut(x23, many)
        s, e, lost = net.map(op, x1, W1), 0.0, 0.0
        for t in (net.map(op, x1, W2), net.map(op, x2, W1), net.map(op, x2, W2), net.shift(op, op.b).expand_as(s)):
            s, d = _two(s, t)
            e = e + d
            lost = lost + e.abs()
        small = net.map(op, x1 + x2, W3) + net.map(op, x3, W) + net.map(op, l, W)       # x1 + x2 is a number
        tail = e + small
        err = (K + 4 * _U) * (net.map(op, (x1 + x2).abs(), W3.abs()) + net.map(op, x3.abs() + l.abs(), size))
        err = err + 4 * _U * (lost + tail.abs() + small.abs())
        y, z = _two(s, tail)
        if not op.exact:                                # W and b themselves are rounded
            err = err + 16 * _U * (net.map(op, h.abs() + v.reach(), size) + net.shift(op, op.size))
        blocks, sums, length = [], torch.zeros_like(s), self._length(net.shapes[op.out])
        left, used = torch.zeros_like(h), torch.zeros_like(h)
        entries = (W[0].numel() if op.kind == "conv" else 1) * int(np.prod(net.shapes[op.out][1:]))
        step = max(1, 2 ** 30 // (8 * max(entries, int(np.prod(net.shapes[op.out])))))
        G = v.G if spend else list(v.G)
        while G:
            start, block = G.pop(0)
            new, count = [], 0
            for g in block.split(min(step, length)):
                g1, g2 = _cut(g, many)
                rough = net.map(op, g1, rest) + net.map(op, g2, W)
                n = net.map(op, g1, W1) + rough
                sums += (n.abs() + rough.abs()).sum(0, keepdim=True)
                left += g2.abs().sum(0, keepdim=True)
                used += g1.abs().sum(0, keepdim=True)
                if new and count + len(n) > length:
                    blocks.append((start, new[0] if len(new) == 1 else torch.cat(new)))
                    start, new, count = start + count, [], 0
                new.append(n)
                count += len(n)
            blocks.append((start, new[0] if len(new) == 1 else torch.cat(new)))
            del block, new, n, g, g1, g2, rough
            self._check()
        err = err + 2 * _U * sums + (K + 4 * _U) * (net.map(op, used, rest.abs()) + net.map(op, left, size))
        return Form(y, z, blocks, _UP * (net.map(op, v.r, size) + err) + _TINY)

    def _relu(self, op, v: Form) -> Form:
        """The line between the ends of the graph, moved to the middle of its error, for each open sign."""
        R = v.reach()
        lo, up = v.h - R, v.h + R                       # the signs are right: a - b rounds to 0 only for a = b
        is_open = (lo < 0) & (up > 0)
        slope = torch.where(is_open, up / (up - lo), (lo >= 0).double())
        half = torch.where(is_open, -slope * lo / 2, 0.0)
        more = torch.where(is_open, 32 * _U * (up - lo) + _TINY, 0.0)         # _TINY as in _affine
        only_rounding = R <= 8 * (v.r + 2 * v.l.abs())
        h, l = _two(slope * v.h, half)
        l = l + slope * v.l  # noqa: E741
        G = [(start, g * slope) for start, g in v.G]
        G, r = self._new(G, slope * v.r + more, half, only_rounding)
        return Form(h, l, G, r)

    def _maximum(self, op, v: Form) -> Form:
        """max_i v_i = v_w + max_i (v_i - v_w), where w has the largest center. The second part lies in [0, top]."""
        def windows(x):
            return x.unfold(-2, op.kernel[0], op.stride[0]).unfold(-2, op.kernel[1], op.stride[1]).flatten(-2)
        h, l, r = windows(v.h), windows(v.l), windows(v.r)
        w = h.argmax(-1, keepdim=True)

        def winner(x):
            return x.gather(-1, w.expand(len(x), *w.shape[1:]))
        d, size, G = torch.zeros_like(h), torch.zeros_like(h), []
        for start, g in v.G:
            g = windows(g)
            g0 = winner(g)
            d += (g - g0).abs().sum(0, keepdim=True)
            size += (g.abs() + g0.abs()).sum(0, keepdim=True)
            G.append((start, g0[..., 0]))
        a, b = h - winner(h), l - winner(l)
        noise = (r + winner(r) + 4 * (v.symbols() + 10) * _U * size + 8 * _U * (a.abs() + b.abs())) * (1 + 16 * _U)
        top = (a + b + d + noise).scatter(-1, w, 0.0).amax(-1)
        top = torch.where(top <= 0, 0.0, top)           # a NaN stays
        only_rounding = top <= 8 * noise.amax(-1)
        h, z = _two(winner(h)[..., 0], top / 2)
        l = z + winner(l)[..., 0]  # noqa: E741
        G, r = self._new(G, winner(r)[..., 0] + (2 * _U * l.abs() + _TINY) * (top != 0), top / 2, only_rounding)
        return Form(h, l, G, r)

    def _sum(self, v: Form, w: Form) -> Form:
        h, z = _two(v.h, w.h)
        l = v.l + w.l + z  # noqa: E741
        r = v.r + w.r + 4 * _U * (v.l.abs() + w.l.abs() + z.abs())
        blocks, block = [], self._length(v.h.shape)
        ends = sorted({end for f in (v, w) for start, g in f.G for end in (start, start + len(g))})
        for i, j in zip(ends, ends[1:]):
            for i in range(i, j, block):
                parts = [g[i - start:min(j, i + block) - start] for f in (v, w) for start, g in f.G
                         if start <= i < start + len(g)]
                if len(parts) == 2:
                    parts = [parts[0] + parts[1]]
                    r = r + 2 * _U * parts[0].abs().sum(0, keepdim=True)
                if parts:
                    blocks.append((i, parts[0]))
        return Form(h, l, blocks, _UP * r)

    def _check(self):
        if time.monotonic() > self.end:
            raise _TimeUp

    def bound(self, lb, ub, G, g):
        """Lower bounds of G y - g over the box, [S], and the parts of the inputs that change in them, [free, S]."""
        net, last = self.net, len(self.net.shapes) - 1
        real = dict(dtype=torch.float64, device=net.device)
        lb, ub = (torch.as_tensor(np.asarray(z, dtype=np.float64), **real).flatten() for z in (lb, ub))
        G, g = (torch.as_tensor(z, **real) for z in (G, g))
        value = {0: self._start(lb, ub)}
        for j, op in enumerate(net.ops):
            self._check()
            v = [value[k] for k in op.inputs]
            for k in set(op.inputs):
                if self.last_reader[k] == j:
                    del value[k]
            if op.b is not None:
                out = self._affine(op, v[0], spend=op.inputs[0] not in value)
            elif op.kind == "relu":
                out = self._relu(op, v[0])
            elif op.kind == "maxpool":
                out = self._maximum(op, v[0])
            elif op.kind == "add":
                out = self._sum(*v)
            else:
                out = Form(*(net.map(op, x, None) for x in (v[0].h, v[0].l)),
                           [(start, net.map(op, x, None)) for start, x in v[0].G], net.map(op, v[0].r, None))
            value[op.out] = out
            del v, out
        rows = Op("linear", last + 1, (last,), W=G, b=-g, size=g.abs(), exact=True)
        net.shapes.append((len(g),))
        try:
            y = self._affine(rows, value[last])
        finally:
            net.shapes.pop()
        line = torch.zeros((len(self.free), len(g)), **real)
        for start, x in y.G:
            part = line[start:start + len(x)]
            part += x[:len(part)]
        return (y.h - y.reach())[0], line

    # ---- the search ----

    def prove(self, lb, ub, G, g, cases=None, seconds=math.inf, parts=10 ** 6) -> bool:
        """True only when bounds with their rounding prove G y > g for the rows of G. False means nothing.

        Every row has to hold. With ``cases``, a number for each row, one row of each case has to hold, as in
        ``conv_bounds.Search.prove``. ``seconds`` and ``parts`` limit the search.
        """
        require_gradual_underflow()
        net, last = self.net, len(self.net.shapes) - 1
        self.end, self.parts, self.witness = time.monotonic() + seconds, 0, None
        real = dict(dtype=torch.float64, device=net.device)
        G, g = (torch.tensor(np.asarray(z, dtype=np.float64), **real) for z in (G, g))
        G, g = G.reshape(-1, *net.shapes[-1]), g.reshape(-1)
        cases = np.arange(len(g)) if cases is None else np.asarray(cases)
        if len(G) != len(g) or len(cases) != len(g) or not len(g):
            raise ValueError("the rows, their thresholds and their cases do not match")
        members = [torch.as_tensor(np.flatnonzero(cases == k), device=net.device) for k in np.unique(cases)]
        lb, ub = (np.array(z, dtype=np.float64).reshape(-1) for z in (lb, ub))
        if not (np.isfinite(lb).all() and np.isfinite(ub).all() and (lb <= ub).all()):
            return False
        if np.count_nonzero(ub > lb) > self.most:
            self.log("too many inputs change")
            return False
        todo = [(lb, ub, list(range(len(members))))]
        with torch.no_grad():
            while todo:
                lb, ub, left = todo.pop()
                if self.parts >= parts or time.monotonic() > self.end:
                    return False
                self.parts += 1
                try:
                    low, line = self.bound(lb, ub, G, g)
                except (_TimeUp, torch.cuda.OutOfMemoryError) as e:
                    self.log("stopped", type(e).__name__)
                    return False
                best = [low[members[k]].max(0) for k in left]
                still = [i for i, b in enumerate(best) if not bool(b.values > 0)]
                self.log("part", self.parts, "symbols", self.count, "worst", min(float(b.values) for b in best))
                if not still:
                    continue
                left, best = [left[i] for i in still], [best[i] for i in still]
                k = min(range(len(left)), key=lambda i: float(best[i].values))
                line = line[:, members[left[k]][best[k].indices]]   # of the row that is closest to a proof
                middle, corner, free = lb + (ub - lb) / 2, lb.copy(), self.free.cpu().numpy()
                corner[free] = np.where(line.cpu().numpy() > 0, lb[free], ub[free])
                for x in (middle, corner):                          # where that row is least on its line
                    y = net.forward(torch.as_tensor(x, **real).reshape(1, *net.shapes[0]))[last][0]
                    if any(bool((G[members[k]] @ y <= g[members[k]]).all()) for k in left):
                        self.witness = x
                        return False
                if not len(line):
                    return False
                i = int(free[int(line.abs().argmax())])
                if not lb[i] < middle[i] < ub[i]:
                    return False
                high, low_half = lb.copy(), ub.copy()
                high[i], low_half[i] = middle[i], middle[i]
                todo += [(high, ub, left), (lb, low_half, left)]
        return True
