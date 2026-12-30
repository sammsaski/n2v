"""Soundness of the bounds and proofs of ``n2v.nn.vit_bounds``, the engine for the vision transformers of VNN-COMP.

Every bound is compared with values that the network really takes: at random points of the box, at its corners, and
at points that gradient descent pushes toward the bound. The networks are the two vendored files of the benchmark
(two blocks with 5 tokens, three blocks with 17) and a small random one whose layers cross all cases of the lines.
"""
import os
from fractions import Fraction

import numpy as np
import pytest
import torch

from n2v.nn import vit_bounds as vb
from n2v.nn.vit_crown import _build_torch_vit, load_vit_onnx

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(REPO, "benchmarks", "vit_vnncomp2023")
F64 = torch.float64


def _random_model(seed, spread=0.25):
    torch.manual_seed(seed)
    model = _build_torch_vit(16, 2).double().eval()
    for p in model.parameters():
        p.data = torch.randn_like(p) * spread
    for m in model.modules():
        if hasattr(m, "running_var"):
            m.running_mean.copy_(torch.randn_like(m.running_mean))
            m.running_var.copy_(torch.rand_like(m.running_var) + 0.2)
    return model


def _file_model(name):
    return load_vit_onnx(os.path.join(BENCH, "onnx", f"{name}.onnx"))


def _box(seed, radius, width=1.0):
    rng = torch.Generator().manual_seed(seed)
    center = torch.randn(1, 3072, dtype=F64, generator=rng) * width
    return center - radius, center + radius


def _points(lb, ub, n, seed=0):
    """Random points and random corners of the box."""
    rng = torch.Generator().manual_seed(seed)
    t = torch.rand(n, lb.shape[1], dtype=F64, generator=rng)
    t[n // 2:] = t[n // 2:].round()
    return torch.minimum(torch.maximum(lb + (ub - lb) * t, lb), ub)


def _random_numbers(P, seed):
    """Random free numbers over their whole ranges: the lines must hold for all of them."""
    rng = torch.Generator().manual_seed(seed)
    out = {}
    for (name, i), v in P.items():
        lo, _ = vb._RANGE[name]
        out[name, i] = vb.map_numbers({(name, i): v}, lambda x: lo + (1 - lo) * torch.rand(
            x.shape, dtype=x.dtype, generator=rng))[name, i]
    return out


def _attacked(net, row, lb, ub, steps=60):
    """The smallest value of row * y that signed gradient steps find, with its input."""
    x = _points(lb, ub, 24, seed=3)
    best, arg = np.inf, None
    for step in range(steps):
        x.requires_grad_(True)
        v = net.forward(x)[0] @ row
        found, i = v.detach().min(0)
        if float(found) < best:
            best, arg = float(found), x[int(i)].detach().clone()
        grad, = torch.autograd.grad(v.sum(), x)
        x = torch.minimum(torch.maximum(x.detach() - (ub - lb) * 0.2 * 0.95 ** step * grad.sign(), lb), ub)
    return best, arg


CASES = [("random", 0.01), ("random", 0.3), ("pgd_2_3_16", 0.02), ("pgd_2_3_16", 0.5)]
CASES = [(*case, numbers) for case in CASES for numbers in ("plain", "random")] + [("ibp_3_3_8", 0.01, "plain")]


@pytest.mark.parametrize("name", ["random", "pgd_2_3_16", "ibp_3_3_8"])
def test_maps_are_the_network(name):
    model = _random_model(1) if name == "random" else _file_model(name)
    x = torch.randn(6, 3072, dtype=F64)
    with torch.no_grad():
        want = model(x.reshape(-1, 3, 32, 32))
        got, _ = vb.ViTNet(model).forward(x)
    assert (want - got).abs().max() <= 1e-10 * (1 + want.abs().max())


@pytest.mark.parametrize("name,radius,numbers", CASES)
def test_all_layer_bounds_and_outputs_contain_the_values(name, radius, numbers):
    model = _random_model(2) if name == "random" else _file_model(name)
    net = vb.ViTNet(model)
    lb, ub = _box(5, radius)
    x = _points(lb, ub, 60)
    y, seen = net.forward(x)
    G = torch.randn(5, 10, dtype=F64, generator=torch.Generator().manual_seed(1))
    bounds, P = vb.Bounds(net, sure=True), None
    with torch.no_grad():
        st = bounds.layers(bounds.start(lb, ub))
        if numbers == "random":
            P = {(kind, b): _random_numbers(vb.first_numbers(net, st, kind, b, len(bounds.rows(b, kind)[0]), False), b)
                 for b in range(len(net.blocks)) for kind in "qkvdh"}
            st = bounds.layers(bounds.start(lb, ub), P)
        Q = vb.first_numbers(net, st, "x", len(net.blocks), 5, True)
        low = bounds.outputs(st, G, _random_numbers(Q, 7) if numbers == "random" else Q)
    for b, values in enumerate(seen):
        for kind, v in values.items():
            lo, up = st.bounds[b][kind]
            assert torch.isfinite(lo).all() and torch.isfinite(up).all()
            assert (v >= lo).all() and (v <= up).all(), (kind, b)
            assert (v.abs() <= st.sizes[b][kind]).all() if kind in "qkvah" else True
    assert (y @ G.T >= low).all()
    for row, bound in zip(G[:2], low[0]):
        assert _attacked(net, row, lb, ub, 20)[0] >= float(bound)


@pytest.mark.parametrize("width", [1e-9, 0.1, 2.0, 12.0, 60.0, 900.0])
@pytest.mark.parametrize("points", ["plain", "random"])
def test_softmax_lines(width, points):
    """The lines hold for scores whose differences stay in their intervals, also where exp overflows."""
    net = vb.ViTNet(_random_model(3))
    bounds, rng = vb.Bounds(net, sure=True), torch.Generator().manual_seed(4)
    H, N = net.H, net.N
    center = torch.randn(1, H, N, N, dtype=F64, generator=rng) * 2
    s = center + width * (torch.rand(400, H, N, N, dtype=F64, generator=rng) - 0.5)
    d = s[..., None, :] - s[..., :, None]
    box = d.amin(0, keepdim=True), d.amax(0, keepdim=True)
    share = None
    if points == "random":
        share = tuple(torch.rand(1, 1, *shape, dtype=F64, generator=rng) for shape in ((H, N, N, N), (H, N, N)))
    scores = s.abs().amax(0, keepdim=True)
    M, c, M2, c2, size = bounds.softmax_lines(box, share, scores)
    a, slack = torch.softmax(s, -1), bounds.K * size
    low = torch.einsum("hijk,nhik->nhij", M[0, 0], s) + c[0]
    high = torch.einsum("hijk,nhik->nhij", M2[0, 0], s) + c2[0]
    assert torch.isfinite(low).all() and torch.isfinite(high).all()
    assert (a >= low - slack).all() and (a <= high + slack).all()
    lo, up = bounds._softmax_range(*box)
    assert (a >= lo).all() and (a <= up).all()


def test_a_softmax_output_is_above_0_where_exp_is_beyond_the_numbers():
    """With one score 711 above another, the output of the lower one is 1 / (1 + e^711 + ...), which is more than
    1 / (2^1026 + N)."""
    net = vb.ViTNet(_random_model(3))
    d = torch.zeros(1, net.H, net.N, net.N, net.N, dtype=F64)
    d[..., 0, 1] = 711.0
    _, up = vb.Bounds(net, sure=True)._softmax_range(d, d)
    assert Fraction(float(up[..., 0].min())) >= Fraction(1, 2 ** 1026 + net.N)


@pytest.mark.parametrize("weight, var, mean", [(1e-300, 1e60, 0.5), (1e-100, 1.0, 1e-226)], ids=["a slope", "a shift"])
def test_a_normalization_with_a_product_that_64_bits_lose_is_refused(weight, var, mean):
    """1e-300 / sqrt(1e60) and 1e-100 * 1e-226 are 0 in 64 bits, and the network has numbers above 0 there."""
    model = _random_model(3)
    norm = model.head_norm
    norm.weight.data[0], norm.running_var[0], norm.running_mean[0] = weight, var, mean
    with pytest.raises(NotImplementedError, match="too small"):
        vb.ViTNet(model)


def test_softmax_lines_touch():
    """On a small interval the lines are close to the softmax, so the test above is not empty."""
    bounds = vb.Bounds(vb.ViTNet(_random_model(3)))
    s = torch.randn(1, 3, 5, 5, dtype=F64)
    d = s[..., None, :] - s[..., :, None]
    M, c, M2, c2, _ = bounds.softmax_lines((d - 0.05, d + 0.05))
    low, high = (torch.einsum("hijk,nhik->nhij", m[0, 0], s) + k[0] for m, k in ((M, c), (M2, c2)))
    a = torch.softmax(s, -1)
    assert (a - low).max() < 2e-3 and (high - a).max() < 2e-3


@pytest.mark.parametrize("each", [False, True])
def test_product_planes(each):
    rng = torch.Generator().manual_seed(8)

    def rand(*shape):
        return torch.rand(*shape, dtype=F64, generator=rng) * 2 - 1
    xm, ym, xr, yr = rand(1, 3, 5, 4), rand(1, 3, 6, 4), rand(1, 3, 5, 4).abs(), rand(1, 3, 6, 4).abs()
    L, mix = rand(1, 7, 3, 5, 6), rand(1, 7 if each else 1, 3, 5, 6, 4)
    for choice in (None, mix, torch.ones_like(mix), -torch.ones_like(mix)):
        gx, gy, c = vb.Bounds._product(L, (xm - xr, xm + xr), (ym - yr, ym + yr), choice)
        for corner in (False, True):
            tx, ty = rand(300, 3, 5, 4), rand(300, 3, 6, 4)
            if corner:
                tx, ty = tx.sign(), ty.sign()
            x, y = xm + xr * tx, ym + yr * ty
            value = torch.einsum("shij,nhid,nhjd->ns", L[0], x, y)
            line = torch.einsum("shid,nhid->ns", gx[0], x) + torch.einsum("shjd,nhjd->ns", gy[0], y) + c[0]
            assert (value >= line - 1e-12).all()


def test_relu_lines():
    rng = torch.Generator().manual_seed(9)
    lo = torch.randn(1, 1, 50, 40, dtype=F64, generator=rng)
    up = lo + torch.rand(lo.shape, dtype=F64, generator=rng) * 2
    for slope in (None, torch.rand(lo.shape, dtype=F64, generator=rng)):
        low, s, t = vb.relu_lines(lo, up, slope)
        for share in torch.linspace(0, 1, 41, dtype=F64):
            h = lo + (up - lo) * share
            relu = h.clamp_min(0)
            assert (low * h <= relu + 1e-15).all() and (relu <= s * h + t + 1e-15).all()


@pytest.mark.parametrize("name,radius", [("random", 0.05), ("pgd_2_3_16", 0.05), ("ibp_3_3_8", 0.01)])
def test_bounds_of_parts_hold_in_their_parts(name, radius):
    """Random splits and multipliers: the bound of a part holds at the sampled points that lie in it."""
    net = vb.ViTNet(_random_model(2) if name == "random" else _file_model(name))
    bounds, depth = vb.Bounds(net, sure=True), len(net.blocks)
    lb, ub = _box(6, radius)
    x = _points(lb, ub, 200)
    y, seen = net.forward(x)
    h = torch.stack([v["h"] for v in seen], 1)
    rng = torch.Generator().manual_seed(2)
    with torch.no_grad():
        st = bounds.layers(bounds.start(lb, ub))
        undecided = torch.stack([(b["h"][0] < 0) & (b["h"][1] > 0) for b in st.bounds], 1)[0]
        where, S = undecided.nonzero(), 24
        assert len(where) >= 4
        split = torch.zeros(S, *undecided.shape)
        for s in range(S):                                    # the signs of a sampled point: each part has points
            some = torch.randperm(len(where), generator=rng)[:3]
            for i, n, k in where[some].tolist():
                split[s, i, n, k] = 1 if h[s, i, n, k] >= 0 else -1
        row = torch.randn(1, 10, dtype=F64, generator=rng)
        P = _random_numbers(vb.first_numbers(net, st, "x", depth, S, False), 3)
        for i in range(depth):
            P["beta", i] = torch.rand(1, S, *undecided.shape[1:], dtype=F64, generator=rng) * 0.3
        low = bounds.outputs(st.parts(split), row[None].expand(1, S, -1), P)[0]
    inside = ((h[:, None] * split[None]) >= 0).flatten(2).all(-1)
    assert inside.any(0).all() and not inside.all()
    values = (y @ row[0])[:, None].expand_as(inside)
    assert (values >= low)[inside].all()


def test_the_multipliers_are_used():
    """In a part the bound with a multiplier may be above values outside of the part."""
    net = vb.ViTNet(_random_model(2))
    bounds = vb.Bounds(net, sure=True)
    lb, ub = _box(6, 0.05)
    with torch.no_grad():
        st = bounds.layers(bounds.start(lb, ub))
        i, n, k = torch.stack([(b["h"][0] < 0) & (b["h"][1] > 0) for b in st.bounds], 1)[0].nonzero()[0].tolist()
        split = torch.zeros(2, 2, net.N, 96)
        split[0, i, n, k], split[1, i, n, k] = 1, -1
        P = {("beta", j): torch.zeros(1, 2, net.N, 96, dtype=F64) for j in range(2)}
        G = torch.ones(1, 2, 10, dtype=F64)
        plain = bounds.outputs(st.parts(split), G, P)
        P["beta", i][0, :, n, k] = 0.5
        assert (bounds.outputs(st.parts(split), G, P) != plain).all()


def test_sure_bounds_need_64_bits_and_stay_below():
    model = _random_model(2)
    with pytest.raises(ValueError, match="64-bit"):
        vb.Bounds(vb.ViTNet(model, dtype=torch.float32), sure=True)
    net, (lb, ub) = vb.ViTNet(model), _box(5, 0.05)
    G, low = torch.eye(10, dtype=F64), {}
    with torch.no_grad():
        for sure in (False, True):
            bounds = vb.Bounds(net, sure)
            low[sure] = bounds.outputs(bounds.layers(bounds.start(lb, ub)), G, {})
    gap = low[False] - low[True]
    assert (gap > 0).all() and (gap < 1e-6 * (1 + low[False].abs())).all()


def test_a_scale_that_is_no_power_of_two_is_refused():
    model = _random_model(2)
    for block in model.blocks:
        block.attn.scale = 0.3
    with pytest.raises(NotImplementedError):
        vb.ViTNet(model)


# ---- proofs ----

def _question(name, radius):
    model = _random_model(2) if name == "random" else _file_model(name)
    lb, ub = _box(6, radius)
    net = vb.ViTNet(model)
    row = torch.zeros(10, dtype=F64)
    row[1], row[4] = 1, -1
    return model, lb, ub, net, row


@pytest.mark.parametrize("name,radius", [("random", 0.0003), ("pgd_2_3_16", 0.02)])
def test_a_false_property_is_never_proved(name, radius):
    """The threshold is a value that the network takes, plus a hair. All stages run, splits too."""
    model, lb, ub, net, row = _question(name, radius)
    value, x = _attacked(net, row, lb, ub)
    g = float(net.forward(x[None])[0][0] @ row) + 1e-9
    for seconds in (12, 120):           # a busy computer needs longer until the splits begin
        search = vb.Search(model)
        assert not search.prove(lb, ub, row[None].numpy(), [g], seconds=seconds, joint=5, wave=32, steps=4, tries=8)
        if search.parts > 0:
            break
    assert search.parts > 0


def test_splits_prove_what_the_root_does_not():
    """A threshold just below the bound of the root: open there, proved by splits, and true at the attacked points."""
    model, lb, ub, net, row = _question("pgd_2_3_16", 0.02)
    seen = []
    search = vb.Search(model, log=lambda *a: seen.append(a))
    value, x_worst = _attacked(net, row, lb, ub)
    search.prove(lb, ub, row[None].numpy(), [value], seconds=0, joint=5)
    root = value + max(a[1] for a in seen if a[0] != "parts")
    assert value > root
    g = root + 0.03 * (value - root)
    search.closed = []
    assert search.prove(lb, ub, row[None].numpy(), [g], seconds=60, joint=5, wave=32, steps=8, tries=8)
    assert search.parts > 0 and value > g
    _is_a_partition(torch.cat(search.closed).flatten(1).double())
    # every sampled point, and the attacked one, lies in a part that was proved
    x = torch.cat([_points(lb, ub, 200), x_worst[None]])
    y, seen = net.forward(x)
    h = torch.stack([v["h"] for v in seen], 1).flatten(1)
    closed = torch.cat(search.closed).flatten(1).double()
    assert (y @ row > g).all()
    assert torch.stack([((h * part) >= 0).all(1) for part in closed]).any(0).all()


def _is_a_partition(closed):
    """Any two parts have opposite signs at a ReLU and the shares 2^-splits add up to one: nothing is left out."""
    opposite = (closed.clamp_min(0) @ (-closed).clamp_min(0).T)
    apart = (opposite + opposite.T) > 0
    assert (apart | torch.eye(len(closed), dtype=torch.bool)).all()
    assert (0.5 ** closed.abs().sum(1)).sum() == 1


def test_parts_that_are_left_out_are_noticed():
    parts = torch.tensor([[1.0, 0, 0], [-1, 1, 0], [-1, -1, 0]])
    _is_a_partition(parts)
    for wrong in (parts[:2], torch.cat([parts, parts[:1]]), parts * torch.tensor([1.0, 0, 1])):
        with pytest.raises(AssertionError):
            _is_a_partition(wrong)


@pytest.mark.parametrize("stuck", [False, True])
def test_open_parts_are_never_dropped(monkeypatch, stuck):
    """The search says proved only after it closed a partition of the box, also when parts get lines of their own."""
    model, lb, ub, net, row = _question("pgd_2_3_16", 0.02)
    search, true_outputs, calls = vb.Search(model), vb.Bounds.outputs, []

    def outputs(self, st, G, P):
        """The first four 64-bit passes over parts refuse every second part. With `stuck` no ReLU helps after them."""
        low = true_outputs(self, st, G, P)
        if st.cut is not None and self.sure:
            calls.append(low.shape[1])
            low = torch.full_like(low, 1e9)
            if len(calls) <= 4:
                low[:, ::2] = -1e9
        elif st.cut is not None:
            low = low * 0 + 1e9
            if stuck and len(calls) >= 4 and self.watch is not None:
                self.watch = {i: R * 0 for i, R in self.watch.items()}
        elif st.cut is None:
            low = low - 1e9
        return low
    monkeypatch.setattr(vb.Bounds, "outputs", outputs)
    search.closed = []
    assert search.prove(lb, ub, row[None].numpy(), [0.0], seconds=60, joint=0, wave=8, steps=1, tries=4)
    assert len(calls) > 4
    _is_a_partition(torch.cat(search.closed).flatten(1).double())


def test_every_row_counts():
    model, lb, ub, net, row = _question("random", 0.0003)
    value, _ = _attacked(net, row, lb, ub)
    G, search = torch.stack([row, row]).numpy(), vb.Search(model)
    easy, false = value - 100, value + 1e-9
    assert search.prove(lb, ub, G, [easy, easy])
    for g in ([easy, false], [false, easy]):
        assert not search.prove(lb, ub, G, g, seconds=3, joint=2, wave=16, steps=2, tries=4)


def test_only_the_sure_bound_decides(monkeypatch):
    """A search that believes everything proved proves nothing: the 64-bit bounds close rows and parts."""
    model, lb, ub, net, row = _question("random", 0.0003)
    value, _ = _attacked(net, row, lb, ub)
    search, true_outputs = vb.Search(model), vb.Bounds.outputs

    def boast(self, st, G, P):
        low = true_outputs(self, st, G, P)
        return low if self.sure else low + 1e3
    monkeypatch.setattr(vb.Bounds, "outputs", boast)
    assert not search.prove(lb, ub, row[None].numpy(), [value + 1e-9], seconds=5, joint=2, wave=16, steps=2, tries=4)
    assert search.parts > 0


def test_nan_is_no_proof(monkeypatch):
    model, lb, ub, net, row = _question("random", 0.0003)
    search, true_outputs = vb.Search(model), vb.Bounds.outputs
    monkeypatch.setattr(vb.Bounds, "outputs", lambda self, st, G, P: true_outputs(self, st, G, P) * (
        float("nan") if self.sure else 1.0))
    assert not search.prove(lb, ub, row[None].numpy(), [-1e6], seconds=3, joint=2, wave=16, steps=2, tries=4)


def test_coefficients_that_get_too_small_on_their_way_back():
    """The coefficients of the head and of the last linear layer are rounded to whole multiples of 2^-1074, and the
    layer before them makes that error large again. The exact output is -2^-97."""
    model = _random_model(0)
    for weights in model.parameters():
        weights.data.zero_()
    for norm in (m for m in model.modules() if hasattr(m, "running_var")):
        norm.running_mean.zero_()
        norm.running_var.fill_(1.0 - norm.eps)
        norm.weight.data.fill_(1.0)
    model.positions.data[:, :3] = 2.0 ** -20                        # the same three numbers in every token
    last = model.blocks[-1].ff
    last.l0.weight.data[:3, :3] = torch.eye(3, dtype=F64) * 2.0 ** 1000
    last.l3.weight.data[3, :3] = torch.tensor([1.625, 1.625, -3.375], dtype=F64) * 2.0 ** -474
    model.head.weight.data[0, 3] = 2.0 ** -600
    net = vb.ViTNet(model)
    assert float(net.blocks[-1]["h"][0][0, 0]) == 2.0 ** 1000       # the normalization is the identity
    lb = ub = torch.zeros(1, 3072, dtype=F64)
    bounds = vb.Bounds(net, sure=True)
    state = bounds.layers(bounds.start(lb, ub))
    G = torch.eye(10, dtype=F64)[:1]
    exact = -2.0 ** (1000 - 474 - 600 - 20 - 3)
    low, high = float(bounds.outputs(state, G, {})), -float(bounds.outputs(state, -G, {}))
    assert low <= exact <= high
    assert high - low < 1e-20
