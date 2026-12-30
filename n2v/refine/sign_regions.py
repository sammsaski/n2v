"""
Proofs over the signs of the ReLUs, when an unsafe input has to lie in an ellipsoid.

Networks that stand for a closed loop often come with a quadratic function V. A property then only asks about the
inputs with V(x) <= rho, and an unsafe output is a linear or quadratic function of the state after one step. With
fixed signs of all ReLUs every value of such a network is an affine function of the input, and each output is a
quadratic one. This module goes through the signs, one ReLU after the other, and bounds the outputs on each region.

Coordinates
    z = (x, r, 1) holds the inputs, the outputs r of the ReLUs and a one. Then the argument of each ReLU is W z for
    the entries of z before it, and each output is z' Q z (`Loop`). A map x = L u takes the ellipsoid into the unit
    ball: |u| <= 1 for every unsafe input. On a region z = T (u, 1) + e with small numbers e, and C (u, 1) >= 0
    holds: the box of the inputs and the signs of the ReLUs.

What is proved
    An unsafe set is a list of rows q(z) >= 0 that hold together. A region has no point of the set when one of them
    has a negative upper bound there. For a linear function p u + c and any v >= 0,

        p u + c <= p u + c + v C (u, 1) <= |p + v C| + c + v d        (d is the last column of C, C without it),

    so the numbers v, which an iteration finds, need no property but their sign (`_upper`). A quadratic function
    u' H u is written with the eigenvectors of H. With l <= t <= h for a coordinate t along an eigenvector, the
    square is at most (l + h) t - l h, and minus the square is at most a^2 - 2 a t for every a (`_quadratic`). What
    these leave open is halved along a coordinate.

Rounding
    The network stands for its function over the real numbers. Each number comes with a magnitude, a sum of absolute
    values, and is wrong by at most E times it, where E covers more roundings than any number here has behind it.
    All bounds that count are in 64 bits and pay for that. A product that is too small for a float would have the
    magnitude 0. While the network is read a later weight could make it large again, so `_read` refuses tiny numbers.
    After that nothing is multiplied by more than _HUGE squared, and _TINY pays for what gets lost.

Related work
    Going through the linear regions of a ReLU network to check invariant sets, barrier functions or Lyapunov
    functions is known: Vincent and Schwager, "Reachable Polyhedral Marching" (arXiv 2210.08339), Zhang et al., "SEEV"
    (arXiv 2410.20326), Yarbrough et al., "Hyperlyve" (arXiv 2611.21599). The sum with multipliers v is the
    S-procedure, or Lagrangian duality.
"""

import time
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from n2v.refine.graph import GraphNet
from n2v.refine.types import LinearSpec
from n2v.utils.ns_certificate import require_gradual_underflow

_KINDS = {"input", "affine", "relu", "product", "square"}
_MOST_RELUS, _MOST_INPUTS, _MOST_OUTPUTS = 64, 32, 64
_MOST_REGIONS = 25_000
_MOST_PARTS = 10_000            # of regions and unsafe sets that stay open together
_TINY = 1e-100                  # more than all numbers lose that are too small for a normal float
_HUGE = 1e40
_LEAST = 1e-150                 # smaller magnitudes are refused, so no product of two of them becomes 0


class Loop(NamedTuple):
    """The network in the coordinates z: the arguments of the ReLUs W z and the outputs z' Q z, with magnitudes."""

    W: torch.Tensor             # (r, m)
    W_size: torch.Tensor
    Q: torch.Tensor             # (outputs, m, m), symmetric
    Q_size: torch.Tensor
    E: float                    # the share of its magnitude by which a number may be wrong


def _small(*sizes) -> bool:
    """Whether one of the magnitudes is so small that its products may become 0."""
    return any(bool(((x > 0) & (x < _LEAST)).any()) for x in sizes)


def _read(net: GraphNet) -> Optional[Loop]:
    """The network in the coordinates z, or None when it has other operations, too many ReLUs, or operations with
    the error of a run, which the coordinates do not hold."""
    n, r = net.inputs, sum(op.width for op in net.ops if op.kind == "relu")
    if net.kinds - _KINDS or r > _MOST_RELUS or n > _MOST_INPUTS or net.outputs > _MOST_OUTPUTS:
        return None
    if any(op.run is not None for op in net.ops):
        return None
    m = n + r + 1
    zero = net.anchor.new_zeros
    linear: List[Tuple[torch.Tensor, torch.Tensor]] = []            # the values A z, with the magnitudes of A
    square: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []  # and what is added to them, z' Q z
    arguments, done = [], n
    for op in net.ops:
        A, Q = (zero(op.width, m), zero(op.width, m)), None
        if op.kind == "input":
            A = (torch.eye(n, m, out=zero(n, m)),) * 2
        elif op.kind == "relu":
            if square[op.of[0]] is not None:
                return None
            arguments.append(linear[op.of[0]])
            one = torch.eye(op.width, out=zero(op.width, op.width))
            A[0][:, done:done + op.width] = one
            A[1][:, done:done + op.width] = one
            done += op.width
        elif op.kind == "affine":
            if op.b is not None:
                A[0][:, -1], A[1][:, -1] = op.b, op.b_size
            for part, j in zip(op.maps, op.of):
                weights = part.weight.abs() if hasattr(part, "weight") else part.M
                if _small(weights if weights.layout == torch.strided else weights.values()):
                    return None
                for total, one, times in zip(A, linear[j], (part.forward, part.size)):
                    total += times(one.T).T
                if square[j] is not None:
                    if Q is None:
                        Q = (zero(op.width, m, m), zero(op.width, m, m))
                    for total, one, times in zip(Q, square[j], (part.forward, part.size)):
                        total += times(one.flatten(1).T).T.reshape(-1, m, m)
        else:
            a, b = op.of[0], op.of[-1]
            if square[a] is not None or square[b] is not None:
                return None
            Q = tuple((x[:, :, None] * y[:, None] + y[:, :, None] * x[:, None]) / 2
                      for x, y in zip(linear[a], linear[b]))
        if _small(A[1], *(() if Q is None else Q[1:])):
            return None
        linear.append(A)
        square.append(Q)
    out = [zero(net.outputs, m, m) if square[-1] is None else square[-1][i].clone() for i in range(2)]
    for total, one in zip(out, linear[-1]):
        total[:, :, -1] += one / 2
        total[:, -1, :] += one / 2
    W = [torch.cat([a[i] for a in arguments]) if arguments else zero(0, m) for i in range(2)]
    E = 128 * (net.terms + m * m + 200) * 2.0 ** -53
    return Loop(*W, *out, E) if all(bool((x.abs() < _HUGE).all()) for x in (*W, *out)) else None


def _ball(Q, size, n: int, E: float) -> Optional[torch.Tensor]:
    """L so that |u| <= 1 for every x = L u with z' Q z >= 0, or None when Q is not rho - x' P x."""
    inside = size.clone()
    inside[:n, :n] = 0.0
    inside[-1, -1] = 0.0
    P, rho = -Q[:n, :n], float(Q[-1, -1] + 2 * E * size[-1, -1])
    if bool(inside.any()) or not rho > _TINY:
        return None
    root, failed = torch.linalg.cholesky_ex(P)
    if int(failed):
        return None
    L = torch.linalg.inv(root.T) * (rho ** 0.5 * (1 + 1e-7))
    # L' P L - rho I has a dominant diagonal, so it is positive definite. Then x' P x <= rho gives |u| <= 1.
    image, wrong = L.T @ P @ L, 4 * E * (L.abs().T @ size[:n, :n] @ L.abs())
    beside = image.abs().sum(1) - image.diagonal().abs()
    return L if bool((image.diagonal() - beside - wrong.sum(1) > rho * (1 + 4 * E)).all()) else None


class _Search:
    """The regions of the signs in the unit ball."""

    def __init__(self, loop: Loop, L, lb, ub, end: float):
        self.loop, self.E, self.end = loop, loop.E, end
        self.n = n = len(L)
        T = L.new_zeros(1, loop.Q.shape[1], n + 1)
        T[0, :n, :n] = L
        T[0, -1, -1] = 1.0
        self.T, self.wrong = T, T.new_zeros(T.shape[:2])
        self.C = self._scaled(torch.cat([torch.cat([L, -lb[:, None]], 1), torch.cat([-L, ub[:, None]], 1)]))[None]
        self.regions = 0

    def _scaled(self, C):
        """The conditions C (u, 1) >= 0 with rows of length one."""
        C = C / C[..., :-1].norm(dim=-1, keepdim=True).clamp_min(1e-8)
        C[..., -1] += self.E * C.abs().sum(-1) + _TINY
        return C

    def _upper(self, C, p, c, v):
        """Upper bounds of p u + c in the ball where C (u, 1) >= 0. (B, K, n), (B, K) and v (B, K, rows)."""
        v = v.clamp_min(0.0)
        sums = v @ C
        size = (v @ C.abs().sum(-1, keepdim=True)).squeeze(-1) + p.abs().sum(-1) + c.abs()
        return c + sums[..., -1] + (p + sums[..., :-1]).norm(dim=-1) + self.E * size + _TINY

    def _possible(self, C, steps: int):
        """Which regions may have a point. The others have a sum of their conditions that is negative in the ball."""
        A, b = C[..., :-1].float(), C[..., -1:].float()
        rate = 1 / (A.transpose(1, 2) @ A).abs().sum(2, keepdim=True).amax(1, keepdim=True).clamp_min(1e-6)
        at = old = torch.zeros_like(b)
        for t in range(steps):
            new = (at - rate * (A @ (A.transpose(1, 2) @ at) + b)).clamp_min(0.0)
            at, old = new + t / (t + 3) * (new - old), new
        zero = C.new_zeros(len(C), 1, self.n)
        return ~(self._upper(C, zero, zero[..., 0], old.transpose(1, 2).double())[:, 0] < 0)

    def split(self) -> bool:
        """Give the ReLUs their signs. False when the time or the room is not enough."""
        W, W_size, n = self.loop.W, self.loop.W_size, self.n
        for i in range(len(W)):
            if len(self.C) > _MOST_REGIONS or time.monotonic() > self.end or not bool((self.T.abs() < _HUGE).all()):
                return False
            a = W[i] @ self.T
            e = self.wrong @ W[i].abs() + 2 * self.E * ((self.T.abs().sum(2) + self.wrong) @ W_size[i]) + _TINY
            reach = a[:, :-1].norm(dim=1) + e + 2 * self.E * a.abs().sum(1)
            positive, both = ~(a[:, -1] + reach < 0), ~(a[:, -1] + reach < 0) & ~(reach - a[:, -1] < 0)
            which = torch.cat([torch.arange(len(a), device=a.device), both.nonzero().flatten()])
            on = torch.cat([positive, torch.zeros_like(positive[both])])
            C, T, wrong, a, e = (x[which] for x in (self.C, self.T, self.wrong, a, e))
            T[:, n + i] = torch.where(on[:, None], a, 0.0)
            wrong[:, n + i] = torch.where(on, e, 0.0)
            sign = torch.where(on[:, None], a, -a)
            sign[:, -1] += e + self.E * (a[:, -1].abs() + e) + _TINY
            self.C, self.T, self.wrong = torch.cat([C, self._scaled(sign)[:, None]], 1), T, wrong
            self.regions += len(C)
            if len(C) > 32 and (i % 2 or i + 1 == len(W)):
                keep = self._possible(self.C, 32)
                self.C, self.T, self.wrong = (x[keep] for x in (self.C, self.T, self.wrong))
        return bool((self.T.abs() < _HUGE).all())

    def outputs(self, Q, size):
        """(u, 1)' H (u, 1), which is at least z' Q z on the region. ``Q`` (K, m, m) gives H (B, K, n + 1, n + 1)."""
        T, most = self.T[:, None], self.T.abs().sum(2) + self.wrong
        H = T.transpose(2, 3) @ (Q @ T)
        # |z' Q z - w' Q w| <= 2 |w|' |Q| e + e' |Q| e for z = w + e, and the numbers of Q and H are rounded.
        more = 2 * torch.einsum("bi,kij,bj->bk", most, Q.abs(), self.wrong)
        more = 1.01 * more + 4 * self.E * torch.einsum("bi,kij,bj->bk", most, size, most) + _TINY
        H = (H + H.transpose(2, 3)) / 2
        H[..., -1, -1] += more
        return H

    def _multipliers(self, C, p, steps: int, D=None, rate=0.4):
        """Good numbers v for `_upper`, and the points that belong to them, for the most of p u - u' D u."""
        A, b = C[..., :-1], C[:, None, :, -1]
        gram = A.transpose(1, 2) @ A + torch.eye(self.n, dtype=C.dtype, device=C.device)
        inverse = torch.linalg.inv_ex(gram if D is None else gram + 2 / rate * D)[0]
        z, w, a, d = torch.zeros_like(p), b, torch.zeros_like(p), torch.zeros_like(b)
        for _ in range(steps):
            x = (p / rate + z - a + (w - b - d) @ A) @ inverse
            y = x @ A.transpose(1, 2) + b
            v = 1.5 * x - 0.5 * z + a
            z = v / v.norm(dim=2, keepdim=True).clamp_min(1.0)
            a = v - z
            v = 1.5 * y - 0.5 * w + d
            w = v.clamp_min(0.0)
            d = v - w
        return x, (-rate * d).clamp_min(0.0)

    def linear(self, C, H, steps: int):
        """Upper bounds (B, K) of functions without a quadratic part."""
        p, c = 2 * H[..., :-1, -1], H[..., -1, -1]
        length = p.norm(dim=2, keepdim=True).clamp_min(1e-10)
        return self._upper(C, p, c, self._multipliers(C, p / length, steps)[1] * length)

    def _quadratic(self, C, H, steps: int):
        """Upper bounds (B,) of one function for each region, and a condition that halves the region."""
        value, V = torch.linalg.eigh(H[:, :-1, :-1].cpu())
        value, V = value.to(H.device), V.transpose(1, 2).contiguous().to(H.device)
        ways = torch.cat([V, -V], 1)
        ends = self._upper(C, ways, torch.zeros_like(ways[..., 0]), self._multipliers(C, ways, steps)[1])
        high, low = ends.chunk(2, 1)
        low = -low                                                              # low <= V u <= high
        up, down = value.clamp_min(0.0), (-value).clamp_min(0.0)
        D = V.transpose(1, 2) @ (down[..., None] * V)
        p = 2 * H[:, :-1, -1] + ((up * (low + high))[..., None] * V).sum(1)
        length = (p.norm(dim=1) + down.amax(1)).clamp_min(1e-9)[:, None, None]
        x, v = self._multipliers(C, p[:, None] / length, steps, D / length)
        at = (x @ V.transpose(1, 2)).squeeze(1)
        p = 2 * H[:, :-1, -1] + ((up * (low + high) - 2 * down * at)[..., None] * V).sum(1)
        c = H[:, -1, -1] + (down * at.square() - up * low * high).sum(1)
        rest = H[:, :-1, :-1] - V.transpose(1, 2) @ (value[..., None] * V)      # the eigenvectors are rounded
        size = V.abs().sum(2) + low.abs() + high.abs() + at.abs()
        size = H.abs().sum((1, 2)) + (value.abs() * size.square()).sum(1)
        most = self._upper(C, p[:, None], c[:, None], v * length)[:, 0] + rest.abs().sum((1, 2)) + 4 * self.E * size
        first = (up * (high - low).square()).argmax(1)
        rows = torch.arange(len(C), device=C.device)
        cut = torch.cat([V[rows, first], -((low + high) / 2)[rows, first, None]], 1)
        return torch.where((low > high).any(1), -1.0, most), cut

    def negative(self, C, H) -> bool:
        """Whether each of the functions H (B, n + 1, n + 1) is negative on its region."""
        for depth in range(35):
            if not len(C):
                return True
            if len(C) > _MOST_PARTS or time.monotonic() > self.end:
                return False
            keep = self._possible(C, 100)
            C, H = C[keep], H[keep]
            if not len(C):
                return True
            most, cut = self._quadratic(C, H, 160 if depth < 4 else 400)
            keep = ~(most < 0)
            C, H, cut = C[keep], H[keep], cut[keep]
            C, H = torch.cat([C.repeat(2, 1, 1), torch.cat([cut, -cut])[:, None]], 1), H.repeat(2, 1, 1)
        return False


def prove_by_signs(net: GraphNet, lb, ub, specs: Sequence[LinearSpec], seconds: float) -> Optional[bool]:
    """Whether no input of a box has an unsafe output, by the signs of all ReLUs.

    Args:
        net: The network, with linear maps, ReLUs and products. Its device does the work.
        lb, ub: The box.
        specs: The unsafe sets of outputs {y : G y <= g for all rows}. One of their rows has to be the same in all
            sets, with G y - g = x' P x - rho for a positive definite P.
        seconds: The limit.

    Returns:
        True is a proof, rounding included. False says nothing, and None that the question has another form.
    """
    require_gradual_underflow()
    end = time.monotonic() + seconds
    sets = [np.unique(np.column_stack([spec.G, np.reshape(spec.g, -1)]), axis=0) for spec in specs]
    common = [row for row in sets[0] if all((rows == row).all(1).any() for rows in sets)] if sets else []
    finite = all(bool(np.isfinite(rows).all()) for rows in sets)
    loop = _read(net) if common and finite and not _small(*(torch.as_tensor(rows).abs() for rows in sets)) else None
    if loop is None:
        return None
    n, E = net.inputs, loop.E

    def functions(rows):
        """g - G y for the rows (G, g) as z' Q z, with the magnitudes."""
        G, g = net.anchor.new_tensor(np.array(rows)).split([net.outputs, 1], 1)
        Q, size = -torch.einsum("ko,oij->kij", G, loop.Q), torch.einsum("ko,oij->kij", G.abs(), loop.Q_size)
        Q[:, -1, -1] += g[:, 0]
        size[:, -1, -1] += g[:, 0].abs()
        return Q, size

    with torch.no_grad():
        around = [L for L in (_ball(Q, size, n, E) for Q, size in zip(*functions(common))) if L is not None]
        if not around:
            return None
        search = _Search(loop, around[0], *(net.anchor.new_tensor(np.reshape(x, -1)) for x in (lb, ub)), end)
        if not search.split():
            return False
        if not len(search.C):
            return True
        # Each set needs one negative row. What all sets have in common only counts for a set with nothing else.
        rows = [[tuple(row) for row in some if not any((row == c).all() for c in common)] or [tuple(c) for c in common]
                for some in sets]
        number = {row: k for k, row in enumerate(dict.fromkeys(row for some in rows for row in some))}
        Q, size = functions(list(number))
        H = search.outputs(Q, size)
        flat = ~(size[:, :-1, :-1] != 0).any(2).any(1)
        most = torch.full(H.shape[:2], torch.inf, dtype=H.dtype, device=H.device)
        member = torch.zeros(len(sets), len(number), dtype=torch.bool, device=H.device)
        for s, some in enumerate(rows):
            member[s, [number[row] for row in some]] = True
        for steps in (180, 800, 2500):
            # The sets that are open in a region, and the linear functions that may still close one of them.
            is_open = ~((most < 0)[:, None] & member).any(2)
            region, row = ((is_open[:, :, None] & member).any(1) & flat).nonzero(as_tuple=True)
            if len(region) > 40 * _MOST_PARTS or time.monotonic() > end:
                return False
            if len(region) and steps == 180:
                most[:, flat] = search.linear(search.C, H[:, flat], steps)
            elif len(region):
                most[region, row] = search.linear(search.C[region], H[region, row][:, None], steps)[:, 0]
        region, one = (~((most < 0)[:, None] & member).any(2)).nonzero(as_tuple=True)
        curved = member & ~flat
        if not bool(curved[one].any(1).all()):
            return False
        return search.negative(search.C[region], H[region, curved[one].to(torch.uint8).argmax(1)])
