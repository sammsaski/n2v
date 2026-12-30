"""Soundness of ``n2v.refine.sign_regions``, the proofs over the signs of the ReLUs inside an ellipsoid.

The networks are small closed loops: a state x, a controller with ReLUs, the next state and a quadratic function V of
both. Every region, every bound and every answer is compared with values that the network really takes: at random
points of the ellipsoid, and at points that gradient ascent pushes toward the bound.
"""
from fractions import Fraction

import numpy as np
import pytest
import torch

from n2v.refine import graph
from n2v.refine import sign_regions as sr
from n2v.refine.graph import GraphNet, lower_graph, with_errors_of_a_run
from n2v.refine.types import LinearSpec
from n2v.utils.model_loader import load_onnx
from tests.unit.refine.test_graph_bounds import Net

F64 = torch.float64
N = 3


def lowered(path):
    reasons = []
    net = lower_graph(load_onnx(str(path)).eval(), (1, N), reasons)
    assert net is not None, reasons
    return net.eval()


@pytest.fixture
def closed_loop(tmp_path):
    """Writes the network x -> (V(x), V(next) - V(x), next), with V(x) = x' P x and next = A x + B r(..r(x)..), and
    gives it with P. ``big`` adds terms that cancel, and ``shift`` moves the middle of V(x)."""
    def write(seed, big=0.0, shift=0.0):
        rng = np.random.default_rng(seed)
        write = Net(rng, N)
        R = (rng.normal(size=(N, N)) * 0.3 + np.eye(N)).astype(np.float32)
        r = write("Relu", write("Gemm", "x", write.normal(N, 5), write.normal(5, scale=0.3)))
        r = write("Relu", write("Gemm", r, write.normal(5, 4, scale=0.5), write.normal(4, scale=0.3)))
        after = write("Add", write("MatMul", "x", write.constant(0.6 * np.eye(N) + 0.1 * rng.normal(size=(N, N)))),
                      write("Gemm", r, write.normal(4, N, scale=0.15), write.normal(N, scale=0.05)))
        if big:
            more = write("Mul", "x", write.constant(big))
            after = write("Sub", write("Add", after, more), more)

        def V(x):
            Rx = write("MatMul", x, write.constant(R.T))
            return write("ReduceSum", write("Mul", Rx, Rx), write.constant([1], np.int64), keepdims=1)
        before = V(write("Sub", "x", write.constant(np.full(N, shift))) if shift else "x")
        out = write("Concat", before, write("Sub", V(after), before), after, axis=1)
        return lowered(write.save(tmp_path / "loop.onnx", out, 2 + N)), torch.as_tensor(R.astype(np.float64).T @ R)
    return write


def ellipsoid(P, rho, count, seed=0):
    """Random inputs with V(x) <= rho, many of them near the border."""
    u = torch.randn(count, N, dtype=F64, generator=torch.Generator().manual_seed(seed))
    u = u / u.norm(dim=1, keepdim=True) * torch.linspace(0, 1, count, dtype=F64)[:, None] ** 0.2
    return u @ torch.linalg.inv(torch.linalg.cholesky(P)) * rho ** 0.5


def largest(net, P, rho, box, row, steps=200):
    """The largest value of an output that sampling and gradient ascent find in the ellipsoid and the box."""
    def value(x):
        y = net(x)
        return torch.where((y[:, 0] <= rho) & (x.abs() <= box).all(1), y[:, row], -torch.inf)
    back = torch.linalg.inv(torch.linalg.cholesky(P)) * rho ** 0.5 * (1 - 1e-12)        # from the unit ball
    x = ellipsoid(P, rho, 50000, 1).clamp(-box, box)
    with torch.no_grad():
        best, first = value(x).topk(200)
    best, u = float(best[0]), x[first] @ torch.linalg.inv(back)
    for step in range(steps):
        u.requires_grad_(True)
        x = u @ back
        slope, = torch.autograd.grad(net(x)[:, row].sum(), u)
        with torch.no_grad():
            best = max(best, float(value(x).max()))
            u = u + 0.1 * 0.96 ** step * slope / (slope.norm(dim=1, keepdim=True) + 1e-12)
            u = u / u.norm(dim=1, keepdim=True).clamp_min(1.0)
            u = (u @ back).clamp(-box, box) @ torch.linalg.inv(back)
    return best


def unsafe(rho, *rows):
    """V(x) <= rho together with one of the rows: output ``i`` is at least ``t``."""
    sets = []
    for i, t in rows:
        G = np.zeros((2, 2 + N))
        G[0, 0], G[1, i] = 1.0, -1.0
        sets.append(LinearSpec(G, np.array([rho, -t])))
    return sets


def searched(net, rho, box):
    loop = sr._read(net)
    guard = -loop.Q[0]
    guard[-1, -1] += rho
    size = loop.Q_size[0].clone()
    size[-1, -1] += rho
    L = sr._ball(guard, size, N, loop.E)
    search = sr._Search(loop, L, *(torch.full((N,), s * box, dtype=F64) for s in (-1, 1)), np.inf)
    return loop, L, search


@pytest.mark.parametrize("seed", range(6))
def test_the_ball_holds_the_ellipsoid(closed_loop, seed):
    net, P = closed_loop(seed)
    _, L, _ = searched(net, 0.7, 9.0)
    x = ellipsoid(P, 0.7, 500)
    u = torch.linalg.solve(L, x.T).T
    assert (u.norm(dim=1) <= 1).all() and u.norm(dim=1).max() > 0.999


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("box", [9.0, 0.6])
def test_the_regions_and_their_functions_hold_every_point(closed_loop, seed, box):
    (net, P), rho = closed_loop(seed), 1.5
    loop, L, search = searched(net, rho, box)
    with torch.no_grad():
        assert search.split()
        H = search.outputs(loop.Q, loop.Q_size)
        x = ellipsoid(P, rho, 1500)
        x = x[(x.abs() <= box).all(1)]
        values = net.values(x)
        z = torch.cat([x] + [v for op, v in zip(net.ops, values) if op.kind == "relu"] + [torch.ones(len(x), 1)], 1)
        w = torch.cat([torch.linalg.solve(L, x.T).T, torch.ones(len(x), 1)], 1)
        inside = (torch.einsum("bcn,pn->bpc", search.C, w) >= -1e-12).all(2)
        near = ((z - torch.einsum("bin,pn->bpi", search.T, w)).abs() <= search.wrong[:, None] + 1e-12).all(2)
        assert (inside & near).any(0).all()                             # a region with the signs of the point
        most = torch.einsum("pn,bknm,pm->bkp", w, H, w)
        real = values[-1][None].expand(len(H), -1, -1)
        assert (most.transpose(1, 2)[inside & near] >= real[inside & near] - 1e-12).all()
        assert len(search.C) < 2 ** 9                                   # not all the signs are possible


@pytest.mark.parametrize("seed", range(8))
def test_the_bounds_hold_on_random_regions(closed_loop, seed):
    _, _, search = searched(closed_loop(seed)[0], 1.0, 9.0)
    rng = torch.Generator().manual_seed(seed)
    C = torch.randn(40, 5, N + 1, dtype=F64, generator=rng) * torch.tensor([1.0] * N + [0.5], dtype=F64)
    C[:, 0, :-1] *= -C[:, 1, :-1].sign() * C[:, 0, :-1].sign()          # some regions are empty or thin
    H = torch.randn(40, N + 1, N + 1, dtype=F64, generator=rng) * 10 ** torch.randn(40, 1, 1, dtype=F64, generator=rng)
    H[::4, :-1, :-1] *= 1e-3
    H = H + H.transpose(1, 2)
    u = torch.randn(40, 20000, N, dtype=F64, generator=rng)
    u = u / u.norm(dim=2, keepdim=True) * torch.rand(40, 20000, 1, dtype=F64, generator=rng) ** (1 / N)
    w = torch.cat([u, torch.ones(40, 20000, 1, dtype=F64)], 2)
    inside = (w @ C.transpose(1, 2) >= 0).all(2)
    values = torch.where(inside, torch.einsum("bpn,bnm,bpm->bp", w, H, w), -torch.inf).amax(1)
    straight = H.clone()
    straight[:, :-1, :-1] = 0.0
    lines = torch.where(inside, torch.einsum("bpn,bnm,bpm->bp", w, straight, w), -torch.inf).amax(1)
    assert 5 < int(inside.any(1).sum())
    for steps in (3, 200):
        possible = search._possible(C, steps)
        assert possible[inside.any(1)].all()
        most, cut = search._quadratic(C, H, steps)
        assert (most[inside.any(1)] >= values[inside.any(1)]).all()
        assert (search.linear(C, straight[:, None], steps)[:, 0][inside.any(1)] >= lines[inside.any(1)]).all()
    assert not possible.all()
    full = inside.sum(1) > 2000
    scale = H.abs().sum((1, 2))
    assert ((most - values)[full] < 0.5 * scale[full]).all()            # and they are not far away


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("box", [9.0, 0.6])
def test_a_false_property_is_never_proved(closed_loop, seed, box):
    (net, P), rho = closed_loop(seed), 1.5
    lb, ub = np.full(N, -box), np.full(N, box)
    for row in (1, 2 + seed % N):
        top = largest(net, P, rho, box, row)
        sure, more = 1e-9 * max(1.0, abs(top)), 0.02 * max(1.0, abs(top))
        assert sr.prove_by_signs(net, lb, ub, unsafe(rho, (row, top - sure)), 1.5) is False
        assert sr.prove_by_signs(net, lb, ub, unsafe(rho, (row, top + more)), 20.0) is True
        # An unsafe set that is empty does not hide one that is not.
        both = unsafe(rho, (row, top + 5.0), (row, top - sure))
        assert sr.prove_by_signs(net, lb, ub, both, 1.5) is False
        assert sr.prove_by_signs(net, lb, ub, both[:1] + unsafe(rho, (row, top + more)), 20.0) is True


def test_one_row_that_cannot_hold_closes_a_set(closed_loop):
    (net, P), rho, box = closed_loop(1), 1.5, np.full(N, 9.0)
    top = {row: largest(net, P, rho, 9.0, row) for row in (1, 2)}
    for change, low, answer in ((0.05, -0.05, True), (-0.05, 0.05, True), (-1e-6, -5.0, False)):
        G = np.zeros((3, 2 + N))
        G[0, 0], G[1, 1], G[2, 2] = 1.0, -1.0, -1.0
        spec = LinearSpec(G, np.array([rho, -(top[1] + change), -(top[2] + low)]))
        assert sr.prove_by_signs(net, -box, box, [spec], 5.0) is answer


def test_numbers_that_cancel_are_not_trusted(closed_loop):
    rho, box = 1.5, np.full(N, 9.0)
    top = largest(*closed_loop(1), rho, 9.0, 2)
    for big, answer in ((0.0, True), (1e3, True), (1e12, False)):
        assert sr.prove_by_signs(closed_loop(1, big)[0], -box, box, unsafe(rho, (2, top + 0.05)), 5.0) is answer


def test_the_eigenvectors_need_not_be_exact(closed_loop, monkeypatch):
    """What they leave of the function counts too."""
    _, _, search = searched(closed_loop(0)[0], 1.0, 9.0)
    rng = torch.Generator().manual_seed(0)
    H = torch.randn(200, N + 1, N + 1, dtype=F64, generator=rng)
    H = H + H.transpose(1, 2)
    C = torch.tensor([[[0.0] * N + [1.0]]], dtype=F64).expand(200, 1, N + 1)        # the whole ball
    u = torch.randn(20000, N, dtype=F64, generator=rng)
    w = torch.cat([u / u.norm(dim=1, keepdim=True), torch.ones(20000, 1, dtype=F64)], 1)
    values = torch.einsum("pn,bnm,pm->bp", w, H, w).amax(1)
    eigh = torch.linalg.eigh
    for error in (0.0, 0.1):
        monkeypatch.setattr(torch.linalg, "eigh", lambda A: (lambda value, V: (
            value, V + error * torch.randn(V.shape, dtype=F64, generator=rng)))(*eigh(A)))
        assert (search._quadratic(C, H, 200)[0] >= values).all()


@pytest.mark.parametrize("one_matrix", [True, False])
def test_every_rounded_number_comes_with_its_error(closed_loop, monkeypatch, one_matrix):
    """The magnitudes of products keep the terms that cancel, and each output of a ReLU has an error."""
    if not one_matrix:                  # a linear map after another one
        monkeypatch.setattr(graph, "_MAX_ENTRIES", 0)
    small, large = (sr._read(closed_loop(1, big)[0]) for big in (0.0, 1e6))
    assert torch.allclose(small.Q, large.Q, atol=1e-3)
    assert large.Q_size[1, :N, :N].diagonal().min() > 1e11 > 1e6 * small.Q_size.max()
    _, _, search = searched(closed_loop(1)[0], 1.5, 9.0)
    assert search.split()
    on = search.T.abs().sum(2)[:, N:-1] > 0
    assert (search.wrong[:, N:-1][on] >= 2.0 ** -53 * search.T.abs().sum(2)[:, N:-1][on]).all() and on.any()


def test_the_functions_pay_for_the_errors_of_the_relus(closed_loop):
    """z = T (u, 1) + e with errors e that are as large as allowed, here far larger than those of rounding."""
    loop, _, search = searched(closed_loop(1)[0], 1.5, 9.0)
    assert search.split()
    search.wrong[:, N:-1] += 0.01
    H = search.outputs(loop.Q, loop.Q_size)
    rng = torch.Generator().manual_seed(0)
    u = torch.randn(500, N, dtype=F64, generator=rng)
    w = torch.cat([u / u.norm(dim=1, keepdim=True), torch.ones(500, 1)], 1)
    sign = torch.randint(2, (len(H), 500, loop.Q.shape[1]), generator=rng) * 2.0 - 1.0
    z = torch.einsum("bin,pn->bpi", search.T, w) + sign * search.wrong[:, None]
    assert (torch.einsum("pn,bknm,pm->bkp", w, H, w) >= torch.einsum("bpi,kij,bpj->bkp", z, loop.Q, z)).all()


def test_a_bad_factor_of_the_ellipsoid_is_refused(monkeypatch):
    """x' P x <= 1 holds a point with |x| = 3.1, and the factor 0.9 I would say |x| <= 1.12."""
    Q = torch.tensor([[-1.0, 0.9, 0.0], [0.9, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=F64)
    L = sr._ball(Q, Q.abs(), 2, 1e-12)
    assert (torch.linalg.solve(L, torch.tensor([1.0, 1.0], dtype=F64) * 5 ** 0.5).norm() - 1).abs() < 1e-3
    assert sr._ball(Q, 1e13 * Q.abs(), 2, 1e-12) is None
    monkeypatch.setattr(torch.linalg, "cholesky_ex", lambda P: (0.9 * torch.eye(2, dtype=F64), torch.tensor(0)))
    assert sr._ball(Q, Q.abs(), 2, 1e-12) is None


def test_halving_without_an_end_is_no_proof(closed_loop, monkeypatch):
    """One half is always empty and the other one stays open, so the number of parts does not grow."""
    _, _, search = searched(closed_loop(1)[0], 1.5, 9.0)
    never = torch.tensor([[0.0] * N + [-1.0]], dtype=F64)
    calls = []
    monkeypatch.setattr(search, "_quadratic", lambda C, H, steps: (calls.append(1), (torch.ones(1), never))[1])
    assert search.negative(search.C, torch.eye(N + 1, dtype=F64)[None]) is False
    assert len(calls) == 35


def test_questions_of_another_form(closed_loop, tmp_path):
    (net, _), box, sets = closed_loop(1), np.full(N, 9.0), unsafe(1.5, (1, 9.0), (2, 9.0))
    assert sr.prove_by_signs(net, -box, box, sets, 20.0) is True
    assert sr.prove_by_signs(net, -box, box, [], 20.0) is None
    # Another limit in one of the sets, no limit, and a limit from below.
    assert sr.prove_by_signs(net, -box, box, sets[:1] + unsafe(1.6, (2, 9.0)), 20.0) is None
    assert sr.prove_by_signs(net, -box, box, [LinearSpec(-np.eye(2 + N)[1:2], [-9.0])], 20.0) is None
    assert sr.prove_by_signs(net, -box, box, [LinearSpec(-np.eye(2 + N)[:1], [-1.5])], 20.0) is None
    assert sr.prove_by_signs(net, -box, box, unsafe(-1.5, (1, 9.0)), 20.0) is None
    # The ellipsoid around another point.
    assert sr.prove_by_signs(closed_loop(1, shift=0.1)[0], -box, box, sets, 20.0) is None
    other = Net(np.random.default_rng(0), N)
    path = other.save(tmp_path / "other.onnx", other("Sigmoid", other.gemm("x", N, 2 + N)), 2 + N)
    assert sr.prove_by_signs(lowered(path), -box, box, sets, 20.0) is None


def test_the_time_is_a_limit(closed_loop):
    box = np.full(N, 9.0)
    assert sr.prove_by_signs(closed_loop(1)[0], -box, box, unsafe(1.5, (1, 9.0)), 0.0) is False


def times(net, x, *numbers):
    for number in numbers:
        x = net("Mul", x, net.constant([number]))
    return x


# x is at most 2^reach. The square of x times the first numbers, times the others, is about (x / 2^reach)^2.
@pytest.mark.parametrize("reach,first,then,answer", [
    (120, [2.0 ** -120] * 5, [2.0 ** 120] * 8, None),                              # the square is 2^-1200, 0 in float64
    (57, [2.0 ** -120] * 4 + [1.2145 * 2.0 ** -57], [2.0 ** 120] * 8, None),        # 1.475 times the least float64
    (20, [2.0 ** -40], [2.0 ** 40], True)])
def test_a_square_that_float64_cannot_hold(tmp_path, reach, first, then, answer):
    """The unsafe set is V(x) <= 1 and y >= t, with V(x) = (x / 2^reach)^2 and t just below or above the largest y."""
    net = Net(np.random.default_rng(0), 1)
    small, level = times(net, "x", *first), times(net, "x", 2.0 ** -reach)
    y = times(net, net("Mul", small, small), *then)
    graph = lower_graph(load_onnx(net.save(tmp_path / "tiny.onnx", net("Concat", net("Mul", level, level), y, axis=1),
                                           2)).eval(), (1, 1)).eval()
    top = Fraction(2) ** (2 * reach)
    for number in first * 2 + then:
        top *= Fraction(float(np.float32(number)))
    assert 0.5 < top < 2

    def ask(t):
        sets = [LinearSpec(np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([1.0, -t]))]
        return sr.prove_by_signs(graph, [-2.0 ** (reach + 1)], [2.0 ** (reach + 1)], sets, 5.0)
    assert ask(float(top) * 0.999) in (False, None)
    assert ask(float(top) * 1.01) is answer


def test_a_tiny_factor_of_the_property_is_refused(closed_loop):
    (net, _), box = closed_loop(1), np.full(N, 9.0)
    good, = unsafe(1.5, (2, 1e3))
    bad = LinearSpec(np.vstack([good.G, 1e-200 * good.G[-1:]]), np.append(good.g, 0.0))
    assert sr.prove_by_signs(net, -box, box, [good], 5.0) is True
    assert sr.prove_by_signs(net, -box, box, [bad], 5.0) is None


def test_the_errors_of_a_run_in_32_bits_are_not_left_out(tmp_path):
    """The unsafe set is x^2 <= 9 and y >= 3.5 for y = (x + 2^25) - 2^25. No x has it, and a run in 32 bits has
    y = 4 at x = 2.5."""
    net = Net(np.random.default_rng(0), 1)
    y = net("Sub", net("Add", "x", net.constant([2.0 ** 25])), net.constant([2.0 ** 25]))
    path = net.save(tmp_path / "run.onnx", net("Concat", net("Mul", "x", "x"), y, axis=1), 2)
    graph = lower_graph(load_onnx(path).eval(), (1, 1))
    sets = [LinearSpec(np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([9.0, -3.5]))]
    assert sr.prove_by_signs(graph.eval(), [-4.0], [4.0], sets, 5.0) is True
    assert sr.prove_by_signs(GraphNet(with_errors_of_a_run(graph.ops)).eval(), [-4.0], [4.0], sets, 5.0) is not True
