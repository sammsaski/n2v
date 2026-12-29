"""Search over parts of a box in which chosen ReLUs have a fixed sign."""
from __future__ import annotations

import time

import torch

from n2v._budget import check_time


def improve(value, s, a, b, steps, stop=1e-3, common=(), clamp=lambda: None):
    """Adam ascent on the numbers ``a`` in [0, 1] and the multipliers ``b`` >= 0 of each part, and on ``common``
    numbers of all parts, which ``clamp()`` puts back into their ranges. ``value(s, a, b)`` gives the margins.
    Returns the best a, b and margin of each part."""
    on, steps = (s != 0).to(a.dtype), steps if a.shape[1] else 0
    a, b = (z.clone().requires_grad_(True) for z in (a, b))
    best = [a.detach().clone(), b.detach().clone(), a.new_full((len(s),), -float("inf")).detach()]
    groups = [dict(params=[a], lr=0.1), dict(params=[b], lr=0.02), dict(params=common, lr=0.03)]
    opt = torch.optim.Adam(groups[:3 if common else 2])
    for step in range(steps + 1):
        check_time()
        opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < steps):
            v = value(s, a, b * on)
        with torch.no_grad():
            up = v > best[2]
            best = [torch.where(up.reshape(-1, *[1] * (z.dim() - 1)), z, old) for z, old in zip((a, b * on, v), best)]
        if step == steps or bool((best[2] > stop).all()):
            return best
        (-v.clamp_max(10 * stop).sum()).backward()
        opt.step()
        with torch.no_grad():
            a.clamp_(0, 1), b.clamp_(min=0), clamp()


class Parts:
    """What ``split_search`` asks about the parts of a box. A part has a row of the property, the signs s [U] of
    its splits (positive for h >= 0, negative for h <= 0, 0 without a split), numbers a in [0, 1], first of all the
    slopes of the ReLUs, and multipliers b [U] >= 0 of the splits."""

    fast_rows, sure_rows = 4096, 1024           # the most parts of one pass
    parts, closed = 0, None                     # how many the splits made; a list receives the proved ones

    def value(self, rows, s, a, b):
        """The margins that guide the search, with gradients."""
        raise NotImplementedError

    def sure(self, rows, s, a, b):
        """The margins that hold in spite of the rounding. Only they close a part."""
        raise NotImplementedError

    def gains(self, rows, s, a, b):
        """The margins, and [S, U] how much a split of each ReLU may bring, 0 where its sign is known."""
        raise NotImplementedError

    def between(self, turn, parts):
        """Called before each round with (rows, s, a, b, margins) of all open parts."""

    def sharpen(self, parts, end):
        """Called with the open parts of each round. Returns those that stay open, maybe with better margins."""
        return parts

    def last_try(self, rows, s, a, b):
        """Which of these parts, that no split can improve, are proved after all."""
        a, b, v = improve(lambda *z: self.value(rows, *z), s, a, b, 100)
        return self.proved(rows, s, a, b, v)

    def proved(self, rows, s, a, b, v):
        """Which of the parts with a margin v > 0 the sure bounds prove."""
        done = v > 0
        with torch.no_grad():
            for z in done.nonzero().flatten().split(self.sure_rows):
                done[z] = self.sure(rows[z], s[z], a[z], b[z]) > 0          # a NaN is no proof
        return done

    def keep(self, rows, s):
        if self.closed is not None:
            self.closed.append((rows.cpu(), s.cpu()))


def split_search(problem: Parts, rows, a, b, end, wave=256, steps=8, tries=64, log=lambda *_: None):
    """Close every one of ``rows`` by parts with ReLUs h >= 0 and h <= 0. True only when no part stays open.

    ``a`` and ``b`` hold the first numbers of the rows, ``end`` is the time to stop. A round takes up to ``wave``
    parts, tries the ``tries`` most promising ReLUs of each, and gives the new parts ``steps`` ascent steps.
    """
    dev, never = a.device, -float("inf")
    signs = torch.tensor([1, -1], device=dev, dtype=torch.int8)
    open_ = (rows, torch.zeros_like(b, dtype=torch.int8), a, b, a.new_full((len(a),), never))
    turn = 0
    while len(open_[0]):
        if time.monotonic() > end:
            return False
        turn += 1
        problem.between(turn, open_)
        order = open_[4].argsort(descending=True)
        (r, s, a, b, v), rest = ([z[o] for z in open_] for o in (order[:wave], order[wave:]))
        n = len(r)
        with torch.no_grad():
            now, gain = problem.gains(r, s, a, b)
            k = min(tries, max(1, int((gain > 0).sum(1).max()))) if gain.shape[1] else 0
            gain, top = gain.topk(k, 1)
            stuck = ~(gain > 0).any(1)                                   # no split can improve these parts
        if bool(stuck.any()):
            some = [z[stuck] for z in (r, s, a, b)]
            if not bool(problem.last_try(*some).all()):
                return False
            problem.keep(*some[:2])
            open_ = tuple(torch.cat([old, z[~stuck]]) for old, z in zip(rest, (r, s, a, b, v)))
            continue
        with torch.no_grad():
            trial = s[:, None, None].repeat(1, k, 2, 1)
            trial.scatter_(3, top[..., None, None].expand(-1, -1, 2, -1), signs[:, None].expand(n, k, -1, 1))
            trial, parent = trial.reshape(2 * n * k, -1), torch.arange(n, device=dev).repeat_interleave(2 * k)
            pieces = torch.arange(len(trial), device=dev).split(problem.fast_rows)
            found = torch.cat([problem.value(r[parent[z]], trial[z], a[parent[z]], b[parent[z]]) for z in pieces])
            found = found.reshape(n, k, 2)
            score = found.amin(2) + 0.1 * torch.minimum(found.amax(2), now.abs()[:, None])
            pick = 2 * (torch.arange(n, device=dev) * k + torch.where(gain > 0, score, never).argmax(1))
            pick = torch.cat([pick, pick + 1])                           # both signs, which cover the part
        r, s, a, b = r[parent[pick]], trial[pick], a[parent[pick]], b[parent[pick]]
        a, b, v = improve(lambda *z: problem.value(r, *z), s, a, b, steps)
        done = problem.proved(r, s, a, b, v)
        problem.parts += len(r)
        problem.keep(r[done], s[done])
        left = [z[~done] for z in (r, s, a, b, v)]
        if len(left[0]):
            left = problem.sharpen(left, end)
        open_ = tuple(torch.cat([old, new]) for old, new in zip(rest, left))
        log("parts", problem.parts, "open", len(open_[0]))
    return True
