"""Two networks with coupled inputs as one chain: it has the outputs of both
networks at every joint input that the property allows, and leaves none out.
The bounds of the pair hold for the outputs of random inputs, on every part
of a box and with the state that a part gets from its box."""

import itertools

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.refine import LinearSpec, Status, verify_refine_input_crown
from n2v.refine.crown_bounds import _backward
from n2v.refine.pair import _difference_relax, _linear, coupled_chain
from n2v.sets import HalfSpace, Star


def _chain(seed, inputs=3, bias=True):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(inputs, 7, dtype=torch.float64), nn.ReLU(),
                         nn.Linear(7, 5, dtype=torch.float64, bias=bias), nn.ReLU(),
                         nn.Linear(5, 2, dtype=torch.float64)).eval()


def _coupling(equal=(), order=(), size=6):
    """Rows of x_i == x_j and of x_i <= x_j."""
    rows = []
    for i, j in [*order, *equal, *((j, i) for i, j in equal)]:
        rows.append(np.zeros(size))
        rows[-1][[i, j]] = 1.0, -1.0
    return HalfSpace(np.array(rows), np.zeros((len(rows), 1)))


@pytest.mark.parametrize("bias", [True, False])
def test_the_chain_has_the_outputs_of_both_networks(bias):
    f, g = _chain(0, bias=bias), _chain(1, bias=bias)
    lb = np.array([-1.0, 0.0, -np.inf, -np.inf, -2.0, 0.5])
    ub = np.array([1.0, 2.0, np.inf, np.inf, 1.5, 0.75])
    pair = coupled_chain([f, g], lb, ub, _coupling(equal=[(0, 3), (1, 4), (5, 2)]))
    np.testing.assert_array_equal(pair.lb, [-1.0, 0.0, 0.5])
    np.testing.assert_array_equal(pair.ub, [1.0, 1.5, 0.75])
    assert pair.C.shape == (0, 3)
    for z in pair.lb + (pair.ub - pair.lb) * np.random.default_rng(0).random((50, 3)):
        x = pair.joint(z)
        np.testing.assert_array_equal(x, [*z, *z])
        both = torch.cat([f(torch.as_tensor(x[:3])[None]), g(torch.as_tensor(x[3:])[None])], dim=1)
        torch.testing.assert_close(pair.chain(torch.as_tensor(z)[None]), both, rtol=0, atol=1e-13)


def test_no_allowed_joint_input_is_left_out():
    """x_g0 <= x_f0 <= x_f1 with an open end of x_g0 and x_f1: the box and the
    rows hold for every joint input that the property allows."""
    lb, ub = np.array([-1.0, -np.inf, 0.0, -3.0, -4.0, 0.0]), np.array([1.0, 5.0, 1.0, np.inf, 4.0, 1.0])
    order = [(3, 0), (0, 1)]
    pair = coupled_chain([_chain(0), _chain(1)], lb, ub, _coupling(equal=[(2, 5)], order=order))
    rng, seen = np.random.default_rng(0), 0
    for x in rng.uniform(-5, 5, (20000, 6)):
        x[5] = x[2] = rng.random()
        if np.all((x >= lb) & (x <= ub)) and all(x[i] <= x[j] for i, j in order):
            z = np.array([x[np.flatnonzero(pair.source == k)[0]] for k in range(pair.lb.size)])
            np.testing.assert_array_equal(pair.joint(z), x)
            assert np.all((z >= pair.lb) & (z <= pair.ub)) and np.all(pair.C @ z <= pair.d)
            seen += 1
    assert seen > 50


@pytest.mark.parametrize("case", ["shift", "scale", "depth", "layer", "open", "empty", "no chain", "own inputs"])
def test_what_is_not_covered_gives_no_chain(case):
    chains, lb, ub = [_chain(0), _chain(1)], np.full(6, -1.0), np.ones(6)
    coupling = _coupling(equal=[(0, 3)])
    if case == "shift":
        coupling = HalfSpace(coupling.G, coupling.g + 0.1)
    elif case == "scale":
        coupling = HalfSpace(2 * coupling.G, coupling.g)
    elif case == "depth":
        chains[1] = nn.Sequential(nn.Linear(3, 2, dtype=torch.float64))
    elif case == "layer":
        chains[1][1] = nn.Tanh()
    elif case == "open":
        lb[1] = -np.inf
    elif case == "empty":
        lb[3], ub[3] = 2.0, 3.0
    elif case == "own inputs":
        coupling = _coupling(equal=[(0, 1)])
    else:
        chains[1] = None
    assert coupled_chain(chains, lb, ub, coupling) is None


def test_a_box_of_another_size_is_an_error():
    with pytest.raises(ValueError, match="5 inputs"):
        coupled_chain([_chain(0), _chain(1)], np.zeros(5), np.ones(5))


def _near(chain, size, seed=9):
    """A copy with every weight and bias moved by at most `size`."""
    other = _chain(seed)
    with torch.no_grad():
        for mine, layer in zip(other, chain):
            if isinstance(layer, nn.Linear):
                mine.weight.copy_(layer.weight + size * torch.sin(1e3 * layer.weight))
                mine.bias.copy_(layer.bias + size * torch.cos(1e3 * layer.bias))
    return other


def _wider(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(3, 4, dtype=torch.float64), nn.ReLU(), nn.Linear(4, 9, dtype=torch.float64),
                         nn.ReLU(), nn.Linear(9, 2, dtype=torch.float64)).eval()


def _pair(kind, seed=0):
    f = _chain(seed)
    g = {"near": lambda: _near(f, 0.01), "far": lambda: _chain(seed + 50), "wider": lambda: _wider(seed)}[kind]()
    equal = [(0, 3), (1, 4), (2, 5)]
    return coupled_chain([f, g], -np.ones(6), np.ones(6), _coupling(equal=equal))


ROWS = np.array([[1.0, 0, -1, 0], [-1, 0, 1, 0], [0, 1, 0, -1], [0, -1, 0, 1], [1, 2, -0.5, 3], [0, 0, 1, 0]])


def test_the_lines_around_the_change_of_a_relu():
    """relu(v) - relu(u) lies between the lines at each grid point u, v of
    the bounds, for every choice of active, inactive and open neurons."""
    ends = [(-2.0, -1.0), (-1.0, 0.0), (-1.0, 0.5), (-0.25, 2.0), (0.0, 1.0), (0.5, 2.0), (0.0, 0.0)]
    for (a, b), (c, d) in itertools.product(ends, ends):
        u, v = np.meshgrid(np.linspace(a, b, 21), np.linspace(c, d, 21))
        for cut in (np.inf, 1.0, 0.3):                      # d can have better bounds than those of u and v
            low, high = max(c - b, -cut), min(d - a, cut / 2)
            inside = (v - u >= low) & (v - u <= high)
            if not inside.any():
                continue
            bounds = [tuple(torch.tensor([[end]], dtype=torch.float64) for end in pair)
                      for pair in ((a, b), (c, d), (low, high))]
            tl, cl, tu, cu = (float(line) for line in _difference_relax(*bounds))
            change = (np.maximum(v, 0) - np.maximum(u, 0))[inside]
            moved = (v - u)[inside]
            assert min(cl, cu, tl, tu) >= 0
            assert np.all(tl * moved - cl <= change + 1e-12) and np.all(change <= tu * moved + cu + 1e-12)


@pytest.mark.parametrize("kind", ["near", "far", "wider"])
@pytest.mark.parametrize("seed", range(4))
def test_the_bounds_hold_on_each_part_of_a_box(kind, seed):
    pair, rng = _pair(kind, seed), np.random.default_rng(seed)
    make, g = pair.bounds(), 0.1 * np.arange(len(ROWS))
    lb, ub, state = np.tile(pair.lb, (8, 1)), np.tile(pair.ub, (8, 1)), None
    for _ in range(6):
        bounds = make(lb, ub, state)
        margin, _, smear = bounds.margin_report(ROWS, g)
        assert np.all(smear >= 0)
        x = lb[:, None] + (ub - lb)[:, None] * rng.random((8, 400, 3))
        hidden, values = [[], []], []
        with torch.no_grad():
            for member, before in zip(pair.members, hidden):
                y = torch.as_tensor(x)
                for layer in member:
                    if isinstance(layer, nn.ReLU):
                        before.append(y)
                    y = layer(y)
                values.append(y)
        real = (torch.cat(values, dim=2).numpy() @ ROWS.T - g).min(axis=1)
        assert np.all(margin <= real + 1e-12)
        signs = torch.cat([*hidden[0], *hidden[1]], dim=2).numpy()
        assert np.all(signs.min(axis=1)[bounds.state == 1] >= -1e-12)
        assert np.all(signs.max(axis=1)[bounds.state == -1] <= 1e-12)
        fresh = make(lb, ub, None)
        assert np.all((state is None) | (bounds.state != 0) | (fresh.state == 0))
        # each box becomes a random part of itself
        state, axis, middle = bounds.state, rng.integers(3, size=8), (lb + ub) / 2
        lb, ub = lb.copy(), ub.copy()
        for box, (i, upper) in enumerate(zip(axis, rng.random(8) < 0.5)):
            (lb if upper else ub)[box, i] = middle[box, i]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no graphics card")
@pytest.mark.parametrize("kind", ["near", "wider"])
def test_the_bounds_on_a_card_are_those_of_the_processor(kind):
    pair, g = _pair(kind), 0.1 * np.arange(len(ROWS))
    rng = np.random.default_rng(0)
    ends = np.sort(rng.uniform(pair.lb, pair.ub, (2, 300, pair.lb.size)), axis=0)
    (margin, vertices, smear), (margin2, vertices2, smear2) = (
        make(*ends, None).margin_report(ROWS, g) for make in (pair.bounds(), pair.bounds("cuda")))
    np.testing.assert_allclose(margin2, margin, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(smear2, smear, rtol=1e-9, atol=1e-11)
    np.testing.assert_array_equal(pair.bounds("cuda")(*ends, None).state, pair.bounds()(*ends, None).state)


@pytest.mark.parametrize("kind", ["near", "far"])
def test_the_rounding_of_a_pass_is_that_of_the_pass_on_magnitudes(kind):
    """The vectors of _Magnitudes against M |x| + mb of crown_bounds._backward
    for f and g, and for the difference as a pass over the joined values."""
    pair = _pair(kind)
    bounds = pair.bounds()(pair.lb[None], pair.ub[None], None)
    for net, relax, size in ((bounds.f, bounds.f_relax, bounds.size.u), (bounds.g, bounds.g_relax, bounds.size.v)):
        for idx, vector in enumerate(size[1:], start=1):
            eye = torch.eye(vector.shape[1], dtype=torch.float64)[None]
            *_, M, mb = _backward(net, idx, relax, eye)
            expected = mb + (M * torch.maximum(bounds.lb.abs(), bounds.ub.abs()).unsqueeze(1)).sum(-1)
            torch.testing.assert_close(vector, expected, rtol=1e-12, atol=1e-290)
    # d alone: |V| |d| + |V - W| |u| + |c - b| per Linear, slope and shift per ReLU
    d = torch.zeros_like(bounds.size.u[0])
    for idx, (one, two) in enumerate(zip(bounds.f, bounds.g)):
        if one is None:
            tl, cl, tu, cu = bounds.d_relax[idx]
            d = torch.maximum(tl, tu) * d + cl + cu
        else:
            before = (two[0] - one[0]).abs() @ bounds.size.u[idx][0] + (two[1] - one[1]).abs()
            d = (before + (two[0].abs() @ d[0] if idx else 0))[None]
        torch.testing.assert_close(bounds.size.d[idx + 1], d, rtol=1e-12, atol=1e-290)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("which", ["first", "second", "both"])
def test_weights_whose_products_are_too_small_for_a_normal_number(which, deep):
    """In the backward pass the products of these weights are rounded to whole
    multiples of 2^-1074, and the large input makes that error large again.
    The exact value of the network is -2^-540, the rounded pass has 2^-537."""
    small, zero = 2.0 ** -537, torch.zeros(3, dtype=torch.float64)
    first = torch.diag(torch.tensor([1.625, 1.625, -3.375], dtype=torch.float64)) * small
    last = torch.full((1, 3), small, dtype=torch.float64)

    def chain(factor):
        layers = [_linear(factor * first, zero)]
        if deep:                       # the error reaches a neuron that decides which line of the ReLU is taken
            one = torch.eye(1, dtype=torch.float64)
            layers += [_linear(factor * last, zero[:1]), nn.ReLU(), _linear(one, zero[:1])]
        else:
            layers += [_linear(factor * last, zero[:1])]
        return nn.Sequential(*layers).eval()
    f, g = chain(float(which != "second")), chain(float(which != "first"))
    x = np.full(6, 1.0 / small)
    pair = coupled_chain([f, g], x, x, _coupling(equal=[(0, 3), (1, 4), (2, 5)]))
    row = {"first": [1.0, 0.0], "second": [0.0, 1.0], "both": [1.0, 1.0]}[which]
    bounds = pair.bounds()(pair.lb[None], pair.ub[None], None)
    lower = bounds.margin_report(np.array([row]), np.zeros(1))[0]
    exact = 0.0 if deep else -small / 8 * sum(row)
    assert lower[0, 0] <= exact
    if deep:                           # inactive neurons: the exact input of the ReLU is below 0
        assert not np.any(bounds.state == 1)


def test_the_difference_of_a_near_copy_has_its_own_bound():
    """The two networks on their own prove much less about a near copy."""
    pair = _pair("near")
    bounds = pair.bounds()(pair.lb[None], pair.ub[None], None)
    with_change = bounds.margin_report(ROWS[:4], np.zeros(4))[0]
    bounds.same_widths = False
    assert np.all(with_change > 5 * bounds.margin_report(ROWS[:4], np.zeros(4))[0])


@pytest.mark.parametrize("kind", ["near", "far", "wider"])
def test_the_splits_decide_on_both_sides_of_the_largest_difference(kind):
    pair = _pair(kind)
    axes = np.linspace(-1, 1, 41)
    grid = torch.as_tensor(np.stack(np.meshgrid(axes, axes, axes), axis=-1).reshape(-1, 3))
    with torch.no_grad():
        largest = float((pair.chain(grid)[:, 2] - pair.chain(grid)[:, 0]).max())
    step = 0.02 * abs(largest)                  # the grid is fine enough to miss less than this
    for limit, status in ((largest - step, Status.SAT), (largest + step, Status.UNSAT)):
        spec = LinearSpec(np.array([[1.0, 0, -1, 0]]), np.array([-limit]))         # g_0 - f_0 >= limit
        found = verify_refine_input_crown(Star.from_bounds(pair.lb[:, None], pair.ub[:, None]), pair.chain, spec,
                                          wave=64, time_budget=10, bounds=pair.bounds())
        assert found.status is status


def test_bounds_beyond_the_numbers_of_64_bits_prove_nothing():
    """The first output is about 1e130 on the whole box, so it is below 1e131 everywhere. The products of the weights
    from the output side are 1e320 and more."""
    def chain(last):
        layers = []
        for weight, bias in ((1e-200, 1e-200), (1e160, 1e-30), (last, 1e-30)):
            layers += [nn.ReLU(), _linear(torch.tensor([[weight]], dtype=torch.float64),
                                          torch.tensor([bias], dtype=torch.float64))]
        return nn.Sequential(*layers[1:]).eval()
    pair = coupled_chain([chain(1e160), chain(2e160)], np.full(2, 0.5), np.ones(2), _coupling(equal=[(0, 1)], size=2))
    found = verify_refine_input_crown(Star.from_bounds(pair.lb[:, None], pair.ub[:, None]), pair.chain,
                                      LinearSpec(np.array([[1.0, 0.0]]), np.array([1e131])),
                                      wave=64, time_budget=10, bounds=pair.bounds())
    assert found.status is not Status.UNSAT
