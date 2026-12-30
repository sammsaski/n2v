"""Proofs for the vision transformers of VNN-COMP (``vit_2023``) on the CPU or the graphics card.

The bounds go backward from linear functions of a layer to the input box. The
inputs of every nonlinear layer get bounds in the same way first, from the first
block to the last. The lines that replace the nonlinear layers have free numbers:
the lower slope of a ReLU, the mix of the two McCormick planes for every product
of two entries, and the points where the lines of the softmax touch. Gradient
ascent improves them. The softmax

    a_j = 1 / (1 + sum_{k != j} exp(s_k - s_j))

is bounded through the differences of its scores, so no product of two unknown
numbers is needed for it. A row that is still open is split at ReLUs into parts
with h >= 0 and h <= 0. The parts are the rows of one pass, so they share the
matrices of the attention layers.

Precision
    The search may run with 32-bit numbers. It only proposes the free numbers and
    the splits. Every bound that counts is computed again with 64-bit numbers by
    ``Bounds(net, sure=True)``, from the first layer on, minus a bound of the
    rounding errors. For a map x W + b with coefficients g and |x| <= m it is
    K |g| (m |W| + |b|), where K covers the longest sum of a pass in any order
    several times. A pass takes the coefficients it computed as given, so an error
    in them counts only once, times the size of the values they stand for. A
    product that is too small for 64 bits is wrong by up to 2^-1074, and a layer
    before it can make that large again. So every coefficient also pays for such
    losses, times the size of the value it stands for. A line is made valid at the
    ends of its interval, where convexity needs it, and moved outward by more than
    its own error. ``exp`` and ``log`` in 64 bits are taken to be right to 2^-45 of
    their value.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from n2v.nn.split_search import Parts, improve, split_search
from n2v.utils.ns_certificate import require_gradual_underflow

_ELEMENTARY = 2.0 ** -45        # relative error of exp and log
_LEAST = 2.0 ** -1074           # the smallest number above 0
_FAR = 1e12                     # above this sum of exponentials the softmax gets constant bounds
_PIXELS, _CHANNELS = 32, 3
_ENTRIES = _CHANNELS * _PIXELS ** 2


class ViTNet:
    """The weights of a rebuilt ``ViT_BN`` (``load_vit_onnx``) as maps y = x W + b, with the
    normalization of each block multiplied into the maps behind it.

    Every map is a triple (W, b, size): ``size`` holds the sum of the absolute values that b
    was computed from, for the bound of the rounding errors.
    """

    def __init__(self, model, device="cpu", dtype=torch.float64):
        self.device, self.dtype = torch.device(device), dtype
        self.patch, self.E, self.H = model.patch_size, model.dim, model.heads
        self.D, self.N = model.dim_head, model.n_tokens
        scales = {float(block.attn.scale) for block in model.blocks}
        self.scale = scales.pop()
        if scales or np.frexp(self.scale)[0] != 0.5:
            raise NotImplementedError("the scale of the scores is not one power of two")

        def exact(a):
            return torch.as_tensor(a).detach().to("cpu", torch.float64)

        def plain(lin):
            return exact(lin.weight).T, exact(lin.bias), exact(lin.bias).abs()

        def after(lin, norm):
            slope = exact(norm.weight) / torch.sqrt(exact(norm.running_var) + norm.eps)
            mean, shift, W = exact(norm.running_mean), exact(norm.bias), exact(lin.weight)
            least = [float(x.abs()[x != 0].min()) if bool(x.any()) else float("inf") for x in (slope, W)]
            tiny = torch.finfo(torch.float64).tiny
            # A product that is 0 or below the normal numbers, with factors that are not 0, lost more than its
            # rounding: the slope itself, the slope times a weight, and the slope times the mean.
            if (min(least[0], least[0] * least[1]) < tiny or bool(((slope == 0) & (exact(norm.weight) != 0)).any())
                    or bool((((slope * mean).abs() < tiny) & (slope != 0) & (mean != 0)).any())):
                raise NotImplementedError("numbers whose product is too small for 64 bits")
            size = W.abs() @ (shift.abs() + (slope * mean).abs()) + exact(lin.bias).abs()
            return (W * slope).T, W @ (shift - slope * mean) + exact(lin.bias), size

        def put(maps):
            return tuple(x.to(self.device, dtype) for x in maps)

        self.blocks = [{name: put(maps) for name, maps in dict(
            q=after(b.attn.query, b.norm_attn), k=after(b.attn.key, b.norm_attn),
            v=after(b.attn.value, b.norm_attn), out=plain(b.attn.out),
            h=after(b.ff.l0, b.norm_ff), ff=plain(b.ff.l3)).items()} for b in model.blocks]
        self.head = put(after(model.head, model.head_norm))

        p, side = self.patch, _PIXELS // self.patch
        row, col, c, i, j = np.meshgrid(*map(np.arange, (side, side, _CHANNELS, p, p)), indexing="ij")
        index = (c * _PIXELS ** 2 + (row * p + i) * _PIXELS + col * p + j).reshape(self.N - 1, -1)
        self.index = torch.as_tensor(index, device=self.device)              # the inputs of each patch
        first = exact(model.positions).clone()
        first[0] += exact(model.cls_token)
        first[1:] += exact(model.projection.bias)
        size = exact(model.positions).abs()
        size[0] += exact(model.cls_token).abs()
        size[1:] += exact(model.projection.bias).abs()
        self.embed = put((exact(model.projection.weight).reshape(self.E, -1).T, first, size))
        self.off_diagonal = 1 - torch.eye(self.N, device=self.device, dtype=dtype)

    def heads(self, x):
        """[..., N, H D] to [..., H, N, D]."""
        return x.reshape(*x.shape[:-1], self.H, self.D).transpose(-3, -2)

    def joined(self, x):
        """[..., H, N, D] to [..., N, H D]."""
        return x.transpose(-3, -2).reshape(*x.shape[:-3], self.N, self.H * self.D)

    def tokens(self, x, W):
        """The patches of the inputs x [B, 3072] times W, with zeros for the class token."""
        return torch.nn.functional.pad(x[:, self.index] @ W, (0, 0, 1, 0))

    def forward(self, x):
        """The outputs for inputs [B, 3072], and per block the values that get bounds."""
        z, seen = self.tokens(x, self.embed[0]) + self.embed[1], []
        for b in self.blocks:
            q, k, v = (self.heads(z @ b[name][0] + b[name][1]) for name in "qkv")
            s = self.scale * q @ k.transpose(-1, -2)
            a = torch.softmax(s, -1)
            z = z + self.joined(a @ v) @ b["out"][0] + b["out"][1]
            h = z @ b["h"][0] + b["h"][1]
            z = z + h.clamp_min(0) @ b["ff"][0] + b["ff"][1]
            seen.append(dict(q=q, k=k, v=v, d=s[..., None, :] - s[..., :, None], a=a, h=h))
        return z.mean(1) @ self.head[0] + self.head[1], seen


@dataclass
class State:
    """Input boxes [B, 3072] and what is known about the layers over them, per block and name.

    Names: q, k, v (projections), d (d[j, k] = s_k - s_j for the scores s of a token), a (softmax),
    h (inputs of the ReLUs). ``sizes`` bounds absolute values, also of the tokens before the block (x)
    and after the attention (y); only the rounding terms use it.
    """
    lb: torch.Tensor
    ub: torch.Tensor
    bounds: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = field(default_factory=list)
    sizes: List[Dict[str, torch.Tensor]] = field(default_factory=list)
    # one part per row of a pass, [1, S, N, F] per block: 1 for h >= 0, -1 for h <= 0, 0 without a split
    split: Optional[List[torch.Tensor]] = None
    cut: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None        # the bounds of h in these parts

    def to(self, dtype) -> State:
        return State(self.lb.to(dtype), self.ub.to(dtype),
                     [{k: (lo.to(dtype), up.to(dtype)) for k, (lo, up) in b.items()} for b in self.bounds],
                     [{k: m.to(dtype) for k, m in s.items()} for s in self.sizes])

    def parts(self, split) -> State:
        """The same box for rows that have a part each. ``split`` [S, blocks, N, F]."""
        signs, cut = [s[None] for s in split.to(self.lb.dtype).unbind(1)], []
        for b, s in zip(self.bounds, signs):
            lo, up = (x[:, None] for x in b["h"])
            lo = torch.where(s > 0, lo.clamp_min(0), lo)
            up = torch.where(s < 0, up.clamp_max(0), up)
            cut.append((lo, torch.maximum(lo, up)))                      # an empty part may get any bound
        return State(self.lb, self.ub, self.bounds, self.sizes, signs, cut)


def relu_lines(lo, up, slope):
    """low x <= relu(x) <= s x + t on [lo, up]."""
    on, off = lo >= 0, up <= 0
    mixed = ~(on | off)
    if slope is None:
        slope = (up > -lo).to(lo.dtype)
    low = torch.where(on, 1.0, torch.where(off, 0.0, slope))
    s = torch.where(mixed, up / torch.where(mixed, up - lo, 1.0), on.to(lo.dtype))
    kind = torch.finfo(lo.dtype)
    pad = 4 * kind.eps * (up.abs() + lo.abs()) + kind.tiny * kind.eps       # the least number above 0: the products
    return low, s, torch.where(mixed, torch.maximum(-s * lo, up - s * up) + pad, 0.0)       # can lose half of it


class Bounds:
    """The backward pass of a network. With ``sure`` its results hold in spite of the rounding.

    A pass has S rows for each of B boxes. ``P`` holds the free numbers of a pass by (name, block): "h" the
    lower slopes of the ReLUs [B, S, N, F] in [0, 1]; "av", "qk" the mixes of the planes [B, S or 1, H, I, J, D]
    in [-1, 1]; "sm" the touching points of the softmax lines as shares of their intervals; "beta" >= 0
    the multipliers of the splits [B, S, N, F]. A missing entry means a plain choice.
    """

    def __init__(self, net: ViTNet, sure: bool = False):
        if sure and net.dtype != torch.float64:
            raise ValueError("a sure bound needs 64-bit numbers")
        self.net, self.sure = net, sure
        self.watch = None               # a dict receives the coefficients of the ReLU outputs, for the choice of splits
        F = net.blocks[0]["h"][0].shape[1]
        longest = net.H * net.N ** 2 * net.D + net.N * (net.E + F) + _ENTRIES + 200
        self.u = torch.finfo(torch.float64).eps / 2 if sure else 0.0
        self.K, self.e = 8 * longest * self.u, _ELEMENTARY if sure else 0.0
        self.lost = 8 * longest * _LEAST        # what a number loses in a pass to products that are too small

    # ---- one layer backward: new coefficients, constant [B, S], rounding cost [B, S] ----

    def _cost(self, L, size):
        """What an error of K size in y costs in L y, and what L lost to products that are too small."""
        if not self.sure:
            return 0.0
        size = size[:, None]
        return (L.abs() * (self.K * size + self.lost)).flatten(2).sum(-1) + self.lost * size.flatten(2).sum(-1)

    def _affine(self, L, maps, m):
        W, b, size = maps
        return L @ W.T, (L * b).sum((-1, -2)), self._cost(L, m @ W.abs() + size) if self.sure else 0.0

    def _ff(self, st, i, L, P):
        """From the tokens after block i to those before its ReLU layer."""
        W, size, sure = self.net.blocks[i], st.sizes[i], self.sure
        R, c, err = self._affine(L, W["ff"], size.get("r"))
        lo, up = (x[:, None] for x in st.bounds[i]["h"]) if st.cut is None else st.cut[i]
        low, s, t = relu_lines(lo, up, P.get(("h", i)))
        pos, neg = R.clamp_min(0), R.clamp_max(0)
        G, c = pos * low + neg * s, c + (neg * t).sum((-1, -2))
        if self.watch is not None:
            self.watch[i] = R
        if sure:
            err = err + self._cost(R, size["h"]) + self.K * (neg.abs() * t).sum((-1, -2))
        beta = P.get(("beta", i))
        if beta is not None:                    # split * h >= 0 in the part, so this only lowers the function
            G = G - beta * st.split[i]
            err = err + self._cost(beta, size["h"])
        g, c2, e2 = self._affine(G, W["h"], size["y"])
        return L + g, c + c2, err + e2 + self._cost(L + g, size["y"])

    @staticmethod
    def _product(L, x, y, mix):
        """L z for z_ij = sum_d x_id y_jd: coefficients of x and y, and a constant.

        With x = xm + x', |x'| <= xr, and y alike, the planes for x'y' are, for every t in [-1, 1],
        t (yr x' + xr y') - xr yr <= x'y' <= t (-yr x' + xr y') + xr yr.
        """
        (xl, xu), (yl, yu), size = x, y, L.abs()
        xm, xr, ym, yr = (xl + xu) / 2, (xu - xl) / 2, (yl + yu) / 2, (yu - yl) / 2
        gx = torch.einsum("bshij,bhjd->bshid", L, ym)
        gy = torch.einsum("bshij,bhid->bshjd", L, xm)
        c = -(gx * xm[:, None]).flatten(2).sum(-1) - torch.einsum("bshij,bhij->bs", size, xr @ yr.transpose(-1, -2))
        if mix is None:
            return gx, gy, c
        if mix.shape[1] == 1:                                 # the same for all rows
            ax = torch.einsum("bshij,bhijd->bshid", size, mix[:, 0] * yr[:, :, None])
            ay = torch.einsum("bshij,bhijd->bshjd", L, mix[:, 0] * xr[:, :, :, None])
        else:
            ax = torch.einsum("bshijd,bhjd->bshid", size[..., None] * mix, yr)
            ay = torch.einsum("bshijd,bhid->bshjd", L[..., None] * mix, xr)
        c = c - (ax * xm[:, None]).flatten(2).sum(-1) - (ay * ym[:, None]).flatten(2).sum(-1)
        return gx + ax, gy + ay, c

    def softmax_lines(self, d, points=None, scores=None):
        """M, c, M', c' with M s + c <= softmax(s) <= M' s + c' while the differences stay in d, and a rounding size.

        t = 1 + sum exp(d_k) lies in [tl, tu]. Below: 1/t >= 2 r - r^2 t for every r >= 0, with exp under its
        chord. Above: 1/t is under its chord, with exp over a tangent.
        """
        (dl, du), rest, e = (x[:, None] for x in d), self.net.off_diagonal, self.e
        el, eu = torch.exp(dl), torch.exp(du) * (1 + e)
        tl = (1 + (el * rest).sum(-1)) * (1 - 4 * e)
        tu = (1 + (eu * rest).sum(-1)) * (1 + 4 * e)
        far = ~(tu < _FAR)
        tu, near = torch.where(far, 2 * tl, tu), ~far[..., None]
        width = du - dl
        flat = width < 1e-6
        chord = torch.where(flat, torch.exp((dl + du) / 2), (eu - el) / torch.where(flat, 1.0, width))
        chord0 = torch.maximum(eu - chord * du, el * (1 + 2 * e) - chord * dl)
        chord0 = chord0 + 4 * e * (eu + chord * torch.maximum(dl.abs(), du.abs()))
        chord, chord0 = torch.where(near, chord, 0.0), torch.where(near, chord0, 0.0)
        p, q = (0.5, None) if points is None else points
        tau = torch.where(near, torch.exp(dl + p * width), 1.0)
        r = torch.where(far, 0.0, 2 / (tl + tu) if q is None else 1 / (tl + q * (tu - tl)))
        log = torch.log(tau)
        tangent0 = tau * (1 - log) - 4 * e * tau * (1 + log.abs())
        rho, low0 = r * r, 2 * r * (1 - 2 * e)
        up = torch.where(far, 0.0, 1 / (tl * tu))
        up0 = torch.where(far, 1 / tl, torch.maximum(1 / tl + up * tl, 1 / tu + up * tu)) * (1 + 8 * e)
        below, above = -rho[..., None] * chord * rest, -up[..., None] * tau * rest
        M, M2 = below - torch.diag_embed(below.sum(-1)), above - torch.diag_embed(above.sum(-1))
        c, c2 = low0 - rho * (1 + (chord0 * rest).sum(-1)), up0 - up * (1 + (tangent0 * rest).sum(-1))
        if scores is None:
            return M, c, M2, c2, None

        def size(M, one, slope, offsets):
            inner = 2 * ((M.abs() + 1e-290) @ scores[:, None, ..., None]).squeeze(-1)      # M may have lost numbers
            return inner + one + slope * (1 + (offsets.abs() * rest).sum(-1))
        return M, c, M2, c2, torch.maximum(size(M, low0, rho, chord0), size(M2, up0, up, tangent0)).amax(1)

    def _from_scores(self, st, i, L, P):
        """From the scores of block i to the tokens before it."""
        net, W, size, B = self.net, self.net.blocks[i], st.sizes[i], st.bounds[i]
        gq, gk, c = self._product(L * net.scale, B["q"], B["k"], P.get(("qk", i)))
        err = self._cost(L, size["s"]) if self.sure else 0.0
        g1, c1, e1 = self._affine(net.joined(gq), W["q"], size["x"])
        g2, c2, e2 = self._affine(net.joined(gk), W["k"], size["x"])
        return g1 + g2, c + c1 + c2, err + e1 + e2 + self._cost(g1 + g2, size["x"])

    def _from_softmax(self, st, i, L, P):
        """From the softmax outputs of block i to the tokens before it."""
        size = st.sizes[i]
        M, c, M2, c2, rounding = self.softmax_lines(
            st.bounds[i]["d"], P.get(("sm", i)), size["s"] if self.sure else None)
        pos, neg = L.clamp_min(0), L.clamp_max(0)
        if M.shape[1] == 1:
            gs = torch.einsum("bshij,bhijk->bshik", pos, M[:, 0]) + torch.einsum("bshij,bhijk->bshik", neg, M2[:, 0])
        else:
            gs = torch.einsum("bshij,bshijk->bshik", pos, M) + torch.einsum("bshij,bshijk->bshik", neg, M2)
        g, c3, err = self._from_scores(st, i, gs, P)
        if self.sure:
            err = err + self._cost(L, rounding)
        return g, c3 + (pos * c + neg * c2).flatten(2).sum(-1), err

    def _attention(self, st, i, L, P):
        """From the tokens after the attention of block i to those before it."""
        net, W, size, B = self.net, self.net.blocks[i], st.sizes[i], st.bounds[i]
        O, c, err = self._affine(L, W["out"], size.get("o"))
        O = net.heads(O)                                      # o_id = sum_n a_in v_nd
        ga, gv, c1 = self._product(O, B["a"], tuple(x.transpose(-1, -2) for x in B["v"]), P.get(("av", i)))
        if self.sure:
            err = err + self._cost(O, net.heads(size["o"]))
        g1, c2, e2 = self._from_softmax(st, i, ga, P)
        g2, c3, e3 = self._affine(net.joined(gv.transpose(-1, -2)), W["v"], size["x"])
        g = L + g1 + g2
        return g, c + c1 + c2 + c3, err + e2 + e3 + self._cost(g, size["x"])

    # ---- whole passes ----

    def low(self, st, kind, b, L, P):
        """Lower bounds [B, S] of L y. y is a layer of block b by its name, or x, the tokens before it."""
        c, err = 0.0, 0.0
        if kind in "qkvh":
            L, c, err = self._affine(L, self.net.blocks[b][kind], st.sizes[b]["y" if kind == "h" else "x"])
        step = dict(h=self._attention, a=self._from_softmax, d=self._from_scores).get(kind)
        steps = [(step, b)] if step else []
        for i in reversed(range(b)):
            steps += [(self._ff, i), (self._attention, i)]
        for step, i in steps:
            L, c1, e1 = step(st, i, L, P)
            c, err = c + c1, err + e1
        W, first, size = self.net.embed
        G = L[:, :, 1:] @ W.T
        lb, ub = (x[:, self.net.index][:, None] for x in (st.lb, st.ub))
        total = c + (L * first).sum((-1, -2)) + (G.clamp_min(0) * lb + G.clamp_max(0) * ub).sum((-1, -2))
        if not self.sure:
            return total
        m = torch.maximum(lb.abs(), ub.abs())
        err = err + self._cost(L, size[None] + self.net.tokens(torch.maximum(st.lb.abs(), st.ub.abs()), W.abs()))
        err = err + self.K * ((G.abs() * m).sum((-1, -2)) + total.abs()) + self.lost * m.sum((-1, -2))
        return total - 1.01 * err - 1e-100                    # the last number covers underflow in the sums

    def outputs(self, st, G, P):
        """Lower bounds [B, S] of G y for the outputs y of the network. ``G`` [S, 10] or [B, S, 10]."""
        net = self.net
        W, b, size = net.head
        G = G.expand(len(st.lb), *G.shape[-2:])
        L = (G @ W.T)[:, :, None].expand(-1, -1, net.N, -1) / net.N
        low = self.low(st, "x", len(net.blocks), L, P) + G @ b
        if self.sure:
            low = low - 2 * self.K * (G.abs() @ (st.sizes[-1]["x"].amax(1) @ W.abs() + size)[..., None]).squeeze(-1)
        return low

    def layers(self, st, P=None, chunk=4096):
        """Bounds of all layers in order, cut with those of ``st``. ``P`` has the free numbers by (name, block)."""
        for b in range(len(self.net.blocks)):
            for kind in "qkvdah":
                if kind == "a":
                    self._store(st, b, "a", *self._softmax_range(*st.bounds[b]["d"]))
                    continue
                L, read = self.rows(b, kind)
                Q, low = (P or {}).get((kind, b), {}), []
                for s in range(0, len(L), chunk):
                    part = map_numbers(Q, lambda x: x[:, s:s + chunk] if x.shape[1] > 1 else x)
                    piece = L[None, s:s + chunk].expand(len(st.lb), *(-1,) * L.dim())
                    low.append(self.low(st, kind, b, piece, part))
                low, high = torch.cat(low, 1).chunk(2, 1)
                self._store(st, b, kind, *read(low, -high))
        return st

    def start(self, lb, ub) -> State:
        """The state for input boxes [B, 3072]."""
        W, _, size = self.net.embed
        x = self.net.tokens(torch.maximum(lb.abs(), ub.abs()), W.abs()) + size
        return State(lb, ub, sizes=[dict(x=1.01 * x)])

    def rows(self, b, kind):
        """The coefficients of all entries of a layer, then their negatives, and how to read the results."""
        net = self.net
        N, H, real = net.N, net.H, dict(dtype=net.dtype, device=net.device)
        if kind != "d":
            width = net.blocks[b][kind][0].shape[1]
            L = torch.eye(N * width, **real).reshape(-1, N, width)

            def read(low, up):
                out = (x.reshape(-1, N, width) for x in (low, up))
                return tuple(out) if kind == "h" else tuple(net.heads(x) for x in out)
            return torch.cat([L, -L]), read
        j, k = torch.triu_indices(N, N, 1, device=net.device)
        one = torch.eye(N, **real)
        pairs = one[k] - one[j]                               # d[k, j] = -d[j, k], so half of them are enough
        L = torch.einsum("hg,in,mk->himgnk", torch.eye(H, **real), one, pairs).reshape(-1, H, N, N)

        def read_differences(low, up):
            low, up = (x.reshape(-1, H, N, len(j)) for x in (low, up))
            lo, hi = (torch.zeros(len(low), H, N, N, N, **real) for _ in range(2))
            lo[..., j, k], hi[..., j, k], lo[..., k, j], hi[..., k, j] = low, up, -up, -low
            return lo, hi
        return torch.cat([L, -L]), read_differences

    def _softmax_range(self, dl, du):
        rest, e, kind = self.net.off_diagonal, 4 * self.e, torch.finfo(dl.dtype)
        # The output is above 0 also where exp is beyond the numbers: the largest number stands for the sum, and
        # the least number above 0 covers the rounding of the quotient.
        least = (1 + (torch.exp(dl) * rest).sum(-1)).clamp_max(kind.max)
        return (1 - e) / (1 + (torch.exp(du) * rest).sum(-1)), (1 + e) / least + kind.tiny * kind.eps

    def _store(self, st, b, name, lo, up):
        """Keep new bounds, cut with the known ones, and the sizes that follow from them."""
        while len(st.bounds) <= b:
            st.bounds.append({})
        if name in st.bounds[b]:
            lo, up = torch.maximum(lo, st.bounds[b][name][0]), torch.minimum(up, st.bounds[b][name][1])
        st.bounds[b][name] = lo, torch.maximum(lo, up)
        net, W, size = self.net, self.net.blocks[b], st.sizes[b]
        size[name] = torch.maximum(lo.abs(), up.abs())
        if name == "k":
            size["s"] = 1.01 * net.scale * (size["q"] @ size["k"].transpose(-1, -2))
        elif name == "a":
            size["o"] = 1.01 * net.joined(size["a"] @ size["v"])
            size["y"] = 1.01 * (size["x"] + size["o"] @ W["out"][0].abs() + W["out"][2])
        elif name == "h":
            size["r"] = size["h"]
            if len(st.sizes) <= b + 1:
                st.sizes.append({})
            st.sizes[b + 1]["x"] = 1.01 * (size["y"] + size["r"] @ W["ff"][0].abs() + W["ff"][2])


# ---- the free numbers ----

_RANGE = {"h": (0.0, 1.0), "sm": (0.0, 1.0), "av": (-1.0, 1.0), "qk": (-1.0, 1.0), "beta": (0.0, float("inf"))}


def map_numbers(P, f):
    return {key: tuple(map(f, x)) if isinstance(x, tuple) else f(x) for key, x in P.items()}


def _leaves(P):
    return [x for v in P.values() for x in (v if isinstance(v, tuple) else (v,))]


def _clamp(P):
    for (name, _), v in P.items():
        for x in (v if isinstance(v, tuple) else (v,)):
            x.clamp_(*_RANGE[name])


def inside(P):
    """The free numbers in 64 bits, inside the ranges in which their lines are valid."""
    P = map_numbers(P, lambda x: x.detach().to(torch.float64, copy=True))
    _clamp(P)
    return P


def first_numbers(net: ViTNet, st: State, kind: str, b: int, S: int, each: bool) -> dict:
    """Numbers for a pass from ``kind`` of block b with S rows; ``each``: every row has its own mixes and points."""
    B, R, P = len(st.lb), S if each else 1, {}
    H, N, D, real = net.H, net.N, net.D, dict(dtype=net.dtype, device=net.device)
    for i in range(b + 1):
        whole = i < b or kind == "h"                          # the pass crosses the attention of block i
        if i < b:
            lo, up = st.bounds[i]["h"]
            P["h", i] = (up > -lo).to(net.dtype)[:, None].repeat(1, S, 1, 1)
        if whole:
            P["av", i] = torch.zeros(B, R, H, N, D, N, **real)
            P["sm", i] = torch.full((B, R, H, N, N, N), 0.5, **real), torch.full((B, R, H, N, N), 0.5, **real)
        if whole or kind == "d":
            P["qk", i] = torch.zeros(B, R, H, N, N, D, **real)
    return P


def ascend(value, groups, steps, rate, stop):
    """Adam ascent on the sum of ``value()``, a tensor of margins, each counted up to ``stop``. ``groups`` is a list
    of dicts of free numbers. Returns the best numbers and their margins. Ends early when all margins are positive."""
    leaves = [x.requires_grad_(True) for P in groups for x in _leaves(P)]
    opt, best = torch.optim.Adam(leaves, lr=rate), None
    for step in range(steps + 1):
        for group in opt.param_groups:
            group["lr"] = rate * 0.98 ** step
        opt.zero_grad(set_to_none=True)
        margins = value()
        total = margins.clamp_max(stop).sum()
        if best is None or float(total.detach()) > best[0]:
            numbers = [map_numbers(P, lambda x: x.detach().clone()) for P in groups]
            best = float(total.detach()), numbers, margins.detach()
        if step == steps or bool((margins > 1e-3).all()):
            break
        (-total).backward()
        opt.step()
        with torch.no_grad():
            for P in groups:
                _clamp(P)
    return best[1], best[2]


# ---- proofs ----

class Search:
    """Proofs that every output y over a box has G y > g in all rows."""

    def __init__(self, model, device="cpu", fast=torch.float32, log=None):
        self.f, self.x = Bounds(ViTNet(model, device, fast)), Bounds(ViTNet(model, device), sure=True)
        self.log, self.parts = log or (lambda *_: None), 0
        self.closed = None              # a list receives the splits [S, blocks, N, F] of the parts that were proved

    def prove(self, lb, ub, G, g, seconds=float("inf"), joint=60, wave=1024, **how) -> bool:
        """True only when each row is proved by 64-bit bounds with their rounding terms. False means nothing.

        ``seconds`` limits the search. ``joint`` is the number of ascent steps for the lines of all layers together
        (small networks only). ``wave`` and ``how`` go to ``split_search``.
        """
        require_gradual_underflow()
        end, f, x, depth = time.monotonic() + seconds, self.f, self.x, len(self.f.net.blocks)
        self.parts = 0

        def real(a, net):
            return torch.as_tensor(np.array(a, dtype=np.float64), device=net.device).to(net.dtype)
        G, g = np.atleast_2d(np.asarray(G, dtype=np.float64)), np.asarray(g, dtype=np.float64).reshape(-1)
        box, box32 = ([real(np.ravel(a), b.net)[None] for a in (lb, ub)] for b in (x, f))
        (Gx, gx), (Gf, gf) = ((real(G, b.net), real(g, b.net)) for b in (x, f))
        rows, P = torch.arange(len(g), device=x.net.device), {}

        def settle(name):
            """Drop the rows that the 64-bit bounds prove."""
            nonlocal rows, P
            with torch.no_grad():
                low = x.outputs(root, Gx[rows], inside(P))[0] - gx[rows]
            self.log(name, low.min().item())
            left = ~(low > 0)
            rows, P = rows[left], map_numbers(P, lambda v: v[:, left])
            return len(rows) == 0

        with torch.no_grad():
            root = x.layers(x.start(*box))
        if settle("plain lines"):
            return True
        fast = root.to(f.net.dtype)
        P = first_numbers(f.net, fast, "x", depth, len(rows), each=True)
        (P,), _ = ascend(lambda: f.outputs(fast, Gf[rows], P) - gf[rows], [P], 40, 0.1, stop=0.3)
        if settle("better lines"):
            return True
        if joint and f.net.N <= 8:
            Q = {(kind, b): first_numbers(f.net, fast, kind, b, len(f.rows(b, kind)[0]), each=False)
                 for b in range(depth) for kind in "qkvdh" if b or kind in "dh"}

            def value():
                return f.outputs(f.layers(f.start(*box32), Q), Gf[rows], P) - gf[rows]
            best, _ = ascend(value, [*Q.values(), P], joint, 0.05, stop=0.1)
            Q, P = dict(zip(Q, best)), best[-1]
            with torch.no_grad():
                x.layers(root, {key: inside(v) for key, v in Q.items()})
            fast = root.to(f.net.dtype)
            if settle("better lines in all layers"):
                return True
        return all(self._split(root, fast, Gx[row], gx[row], map_numbers(P, lambda v: v[:, i:i + 1]), end,
                               wave=wave, **how) for i, row in enumerate(rows.tolist()))

    def _split(self, root, fast, G, g, P, end, **how) -> bool:
        """One row, with ReLUs split into h >= 0 and h <= 0 until the 64-bit bounds prove every part."""
        problem = _Row(self, root, fast, G, g, P)
        rows = torch.zeros(1, dtype=torch.long, device=G.device)
        proved = split_search(problem, rows, problem.slopes, torch.zeros_like(problem.slopes), end, log=self.log, **how)
        self.parts += problem.parts
        return proved


class _Row(Parts):
    """The parts of one row. The mixes and points of the attention layers are the same for all of them."""

    def __init__(self, search, root, fast, G, g, P):
        self.search, self.root, self.fast, self.G, self.g = search, root, fast, G, g
        self.f, self.x, self.depth = search.f, search.x, len(search.f.net.blocks)
        self.shared = {key: v for key, v in P.items() if key[0] != "h"}
        slopes = torch.stack([P["h", i][0] for i in range(self.depth)], 1)
        self.shape, self.slopes = slopes.shape[1:], slopes.flatten(1)

    def numbers(self, a, b):
        a, b = (z.reshape(-1, *self.shape) for z in (a, b))
        own = [{("h", i): a[None, :, i], ("beta", i): b[None, :, i]} for i in range(self.depth)]
        return {**self.shared, **{key: z for block in own for key, z in block.items()}}

    def _margins(self, bounds, state, s, P):
        G, g = (z.to(bounds.net.dtype) for z in (self.G, self.g))
        return bounds.outputs(state.parts(s.reshape(-1, *self.shape)), G.expand(1, len(s), -1), P)[0] - g

    def value(self, rows, s, a, b):
        return self._margins(self.f, self.fast, s, self.numbers(a, b))

    def sure(self, rows, s, a, b):
        return self._margins(self.x, self.root, s, inside(self.numbers(a, b)))

    def gains(self, rows, s, a, b):
        f, f.watch = self.f, {}
        now = self.value(rows, s, a, b)
        R, f.watch = torch.stack([f.watch[i][0] for i in range(self.depth)], 1), None
        cut = self.fast.parts(s.reshape(-1, *self.shape)).cut
        lo, up = (torch.stack([block[side][0] for block in cut], 1) for side in (0, 1))
        gain = torch.where((lo < 0) & (up > 0), -R.abs() * lo * up / (up - lo).clamp_min(1e-20), 0.0)
        return now, gain.flatten(1)

    def between(self, turn, parts):
        """Fit the shared numbers to a sample of the open parts from time to time."""
        if turn % 25 != 7 or len(parts[0]) < 32:
            return
        some = torch.randperm(len(parts[0]), device=self.G.device)[:1024]
        rows, s, a, b, v = (z[some] for z in parts)
        old = map_numbers(self.shared, lambda z: z.detach().clone())
        common = [z.requires_grad_(True) for z in _leaves(self.shared)]
        a, b, _ = improve(lambda *z: self.value(rows, *z), s, a, b, 25, common=common,
                          clamp=lambda: _clamp(self.shared))
        for z in common:
            z.requires_grad_(False)
        with torch.no_grad():
            if self.value(rows, s, a, b).mean() < v.mean():
                self.shared.update(old)

    def last_try(self, rows, s, a, b):
        """Lines of its own for each of these parts, also in the attention layers."""
        done = []
        for s, a, b in zip(*(z.split(64) for z in (s, a, b))):
            P = map_numbers(self.numbers(a, b), lambda z: z.detach().expand(1, len(s), *z.shape[2:]).clone())
            (P,), _ = ascend(lambda: self._margins(self.f, self.fast, s, P)[None], [P], 60, 0.05, stop=0.01)
            with torch.no_grad():
                done.append(self._margins(self.x, self.root, s, inside(P)) > 0)
        return torch.cat(done)

    def keep(self, rows, s):
        if self.search.closed is not None:
            self.search.closed.append(s.cpu())
