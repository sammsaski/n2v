"""The layer NeuralODE: its forward, its place in a network and what it refuses."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.errors import UnsupportedError
from n2v.nn import NeuralODE


def dynamics(seed=0, n=2, width=6, activation=nn.Tanh, dtype=torch.float64):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(n, width), activation(), nn.Linear(width, n)).to(dtype)


def test_a_linear_block_is_the_matrix_exponential():
    turn = nn.Linear(2, 2, dtype=torch.float64)
    with torch.no_grad():
        turn.weight.copy_(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))
        turn.bias.zero_()
    out = NeuralODE(turn, time=np.pi / 2)(torch.tensor([[1.0, 0.0]], dtype=torch.float64))
    np.testing.assert_allclose(out.detach(), [[0.0, 1.0]], atol=1e-14)


@pytest.mark.parametrize("activation", [nn.Tanh, nn.Sigmoid])
def test_a_nonlinear_block_solves_its_equation(activation):
    from scipy.integrate import solve_ivp
    f = dynamics(1, 3, activation=activation)
    x = torch.randn(4, 3, dtype=torch.float64)
    out = NeuralODE(f, time=1.5, tolerance=1e-11)(x).detach().numpy()
    for start, end in zip(x.numpy(), out):
        exact = solve_ivp(lambda t, y: f(torch.tensor(y)).detach().numpy(), (0, 1.5), start,
                          method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1]
        np.testing.assert_allclose(end, exact, atol=1e-8)


def test_the_forward_keeps_the_dtype_and_has_a_gradient():
    block = NeuralODE(dynamics(dtype=torch.float32))
    x = torch.randn(3, 2, requires_grad=True)
    out = block(x)
    assert out.dtype == torch.float32
    out.sum().backward()
    assert torch.any(x.grad != 0) and all(torch.any(p.grad != 0) for p in block.parameters())


@pytest.mark.parametrize("make, message", [
    (lambda: NeuralODE("f"), "torch module"),
    (lambda: NeuralODE(nn.Linear(2, 3)), "2 entries.*3"),
    (lambda: NeuralODE(nn.Sequential(nn.Tanh())), "at least one Linear"),
    (lambda: NeuralODE(nn.Linear(2, 2), time=0.0), "time"),
    (lambda: NeuralODE(nn.Linear(2, 2), substeps=0), "substeps"),
    (lambda: NeuralODE(nn.Linear(2, 2), tolerance=0.0), "tolerance"),
])
def test_a_wrong_argument_is_named(make, message):
    with pytest.raises((TypeError, ValueError), match=message):
        make()


def test_dynamics_without_two_derivatives_are_refused_by_the_sets_only():
    net = nn.Sequential(NeuralODE(dynamics(activation=nn.ReLU))).eval()
    net(torch.zeros(1, 2, dtype=torch.float64))
    with pytest.raises(n2v.UnsupportedError, match="ReLU"):
        n2v.reach(net, n2v.Box([0.0, 0.0], [1.0, 1.0]), "approx")


def test_the_exact_method_takes_linear_blocks_and_names_the_way_out_for_others():
    linear = nn.Sequential(nn.Linear(2, 2), NeuralODE(nn.Linear(2, 2)), nn.ReLU()).double().eval()
    result = n2v.reach(linear, n2v.Star.from_bounds([-1.0, -1.0], [1.0, 1.0]), "exact")
    assert len(result) >= 1
    smooth = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), NeuralODE(dynamics())).double().eval()
    with pytest.raises(n2v.UnsupportedError, match="layer_methods"):
        n2v.reach(smooth, n2v.Star.from_bounds([-1.0, -1.0], [1.0, 1.0]), "exact")


def test_check_support_lists_the_block():
    net = nn.Sequential(nn.Linear(2, 2), NeuralODE(dynamics()), nn.Linear(2, 2)).double().eval()
    assert "NeuralODE" in str(n2v.check_support(net))


@pytest.mark.parametrize("prepass", ["none", "interval", "zonotope"])
def test_a_block_in_front_of_a_relu_works_with_every_prepass(prepass):
    net = nn.Sequential(nn.Linear(2, 2), NeuralODE(dynamics()), nn.Linear(2, 5), nn.ReLU(), nn.Linear(5, 2))
    net = net.double().eval()
    box = n2v.Box([-0.1, 0.2], [0.1, 0.4])
    sets = n2v.reach(net, box.to_star(), "approx", config=n2v.ReachConfig(method="approx", bounds_prepass=prepass))
    lb, ub = sets[0].bounds()
    x = torch.tensor(np.random.default_rng(0).uniform(*box.bounds(), size=(200, 2)))
    y = net(x).detach().numpy()
    assert np.all(y >= lb - 1e-8) and np.all(y <= ub + 1e-8)


def test_verify_answers_for_a_classifier_with_a_block():
    net = nn.Sequential(nn.Linear(2, 3), NeuralODE(dynamics(2, 3), time=0.5), nn.Linear(3, 2)).double().eval()
    x = torch.tensor([[0.3, -0.2]], dtype=torch.float64)
    winner = int(net(x)[0].argmax())
    row = [[1.0, -1.0]] if winner == 0 else [[-1.0, 1.0]]

    def verdict(bound):
        return n2v.verify(net, n2v.Spec.from_box([0.295, -0.205], [0.305, -0.195], n2v.HalfSpace(row, [bound]))).verdict
    margin = float((np.array(row) @ net(x)[0].detach().numpy())[0])
    assert verdict(0.5 * margin) == "UNSAT"
    assert verdict(1.1 * margin) == "SAT"


def test_the_bounds_of_a_block_with_large_weights_stay_close():
    """Catches a linearization that takes the ranges of the entries of a layer as independent: it gives sets
    many times as wide here."""
    f = dynamics(0, 3, 16)
    with torch.no_grad():
        for layer in (f[0], f[2]):
            layer.weight *= 2
    block = NeuralODE(f, time=1.0)
    out, = n2v.reach(nn.Sequential(block).eval(), n2v.Star.from_bounds([0.45, -0.35, 0.15], [0.55, -0.25, 0.25]), "approx")
    lb, ub = out.bounds()
    x = torch.tensor(np.random.default_rng(0).uniform([0.45, -0.35, 0.15], [0.55, -0.25, 0.25], size=(200, 3)))
    assert np.all(ub - lb < 3 * np.ptp(block(x).detach().numpy(), axis=0))


def test_the_states_on_the_way_are_available():
    """A property of the whole trajectory, not of its end only."""
    block = NeuralODE(dynamics(3), time=1.0, substeps=10)
    start = n2v.Box([0.5, -0.5], [0.6, -0.4])
    tube = n2v.nncs.reach_flow(block, start)
    times, lb, ub = tube.segment_bounds()
    assert times[0][0] == 0 and times[-1][1] == 1.0 and len(times) == 10
    x = torch.tensor(np.random.default_rng(0).uniform(*start.bounds(), size=(50, 2)))
    for (t0, t1), low, high in zip(times, lb, ub):
        for t in (t0, (t0 + t1) / 2, t1):
            y = x if t == 0 else NeuralODE(block.dynamics, time=float(t), tolerance=1e-11)(x).detach()
            assert np.all(y.numpy() >= low - 1e-8) and np.all(y.numpy() <= high + 1e-8)


class Residual(nn.Sequential):
    """Its layers alone are x, and its forward is x - 3 x."""
    def forward(self, x):
        return super().forward(x) - 3 * x


def one_to_one():
    layer = nn.Linear(1, 1, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.bias.zero_()
    return layer


def _own_forward():
    return Residual(one_to_one()), -2.0


def _own_forward_inside():
    return nn.Sequential(Residual(one_to_one()), nn.Identity()), -2.0


def _own_forward_on_the_instance():
    f = nn.Sequential(one_to_one())
    f.forward = lambda x: -2 * x
    return f, -2.0


def _hook_on_the_layer():
    f = one_to_one()
    f.register_forward_hook(lambda module, inputs, output: -output)
    return f, -1.0


def _hook_on_the_container():
    f = nn.Sequential(one_to_one())
    f.register_forward_hook(lambda module, inputs, output: -output)
    return f, -1.0


def _hook_on_an_identity():
    f = nn.Sequential(one_to_one(), nn.Identity())
    f[1].register_forward_pre_hook(lambda module, inputs: (-inputs[0],))
    return f, -1.0


@pytest.mark.parametrize("make", [_own_forward, _own_forward_inside, _own_forward_on_the_instance, _hook_on_the_layer,
                                  _hook_on_the_container, _hook_on_an_identity])
def test_dynamics_that_are_more_than_their_layers_are_refused_by_the_sets_only(make):
    """The sets read the layers, so a forward or a hook of the user would go unseen in them."""
    f, rate = make()
    block = NeuralODE(f, time=1.0)
    out = block(torch.ones(1, 1, dtype=torch.float64))
    np.testing.assert_allclose(out.detach(), [[np.exp(rate)]], atol=1e-7)
    box = n2v.Box([1.0], [1.0])
    for s in (box, box.to_star(), box.to_zono()):
        with pytest.raises(n2v.UnsupportedError, match="forward"):
            n2v.reach(nn.Sequential(block).eval(), s, "approx")
    with pytest.raises(n2v.UnsupportedError, match="forward"):
        n2v.nncs.reach_flow(block, box)


def test_a_forward_that_is_not_affine_is_solved_as_it_is():
    """The matrix exponential is only for dynamics that are plain Linear layers."""
    class Cubic(nn.Sequential):
        def forward(self, x):
            return -super().forward(x) ** 3
    out = NeuralODE(Cubic(one_to_one()), time=1.0)(torch.ones(1, 1, dtype=torch.float64))
    np.testing.assert_allclose(out.detach(), [[1 / np.sqrt(3)]], atol=1e-7)


def test_a_global_hook_is_refused_by_the_sets_and_not_by_the_forward():
    net = nn.Sequential(NeuralODE(one_to_one())).eval()
    handle = nn.modules.module.register_module_forward_hook(lambda module, inputs, output: None)
    try:
        np.testing.assert_allclose(net(torch.ones(1, 1, dtype=torch.float64)).detach(), [[np.e]], atol=1e-6)
        with pytest.raises(n2v.UnsupportedError, match="hook"):
            n2v.reach(net, n2v.Box([1.0], [1.0]), "approx")
    finally:
        handle.remove()


@pytest.mark.parametrize("register", ["register_forward_hook", "register_forward_pre_hook"])
def test_reach_flow_refuses_a_hook_on_the_block(register):
    """The hook changes the output of the block, and the sets hold the solution without it."""
    block = NeuralODE(nn.Linear(1, 1).double(), time=1.0)
    getattr(block, register)(lambda module, *values: None)
    with pytest.raises(n2v.UnsupportedError, match="hook"):
        n2v.nncs.reach_flow(block, n2v.Box([0.0], [1.0]))


# ---- the tolerance of the forward ----------------------------------------------------------------------------------

BOX = n2v.Box([0.1, 0.2], [0.2, 0.3])
ROUTES = {
    "star": lambda block: n2v.reach(nn.Sequential(block).eval(), BOX.to_star(), "approx"),
    "zonotope": lambda block: n2v.reach(nn.Sequential(block).eval(), BOX.to_zono(), "approx"),
    "box": lambda block: n2v.reach(nn.Sequential(block).eval(), BOX, "approx"),
    "reach_flow": lambda block: n2v.nncs.reach_flow(block, BOX),
}


@pytest.mark.parametrize("route", ROUTES)
def test_the_sets_refuse_a_tolerance_looser_than_the_default(route):
    """The output of a coarse solve can lie outside the set of the exact solution (review of sammsaski/n2v#106)."""
    block = NeuralODE(dynamics(), tolerance=1e-4)
    with pytest.raises(UnsupportedError, match=r"tolerance=0\.0001.*1e-08"):
        ROUTES[route](block)
    assert torch.isfinite(block(torch.ones(1, 2, dtype=torch.float64))).all()      # the forward keeps the option
    block.tolerance = 1e-8                                                         # the way out that the error names
    ROUTES[route](block)


def test_a_tighter_tolerance_and_linear_dynamics_are_taken():
    """Linear dynamics are solved with a matrix exponential, which the tolerance does not enter."""
    x = torch.tensor([[0.1, 0.2]], dtype=torch.float64)
    linear = nn.Linear(2, 2, dtype=torch.float64)
    assert torch.equal(NeuralODE(linear, tolerance=1e-2)(x), NeuralODE(linear)(x))
    for block in (NeuralODE(dynamics(), tolerance=1e-10), NeuralODE(linear, tolerance=1e-2)):
        for route in ("star", "reach_flow"):
            ROUTES[route](block)


def test_verify_does_not_decide_with_a_loose_tolerance_and_says_why():
    net = nn.Sequential(NeuralODE(dynamics(), tolerance=1e-4)).eval()
    spec = n2v.Spec.from_box(BOX.lb, BOX.ub, [n2v.HalfSpace([[1.0, 0.0]], [-50.0])])
    answer = n2v.verify(net, spec, methods="approx")
    assert answer.verdict == "UNKNOWN" and "tolerance=0.0001" in str(answer)
    net[0].tolerance = 1e-8
    assert n2v.verify(net, spec, methods="approx").verdict == "UNSAT"
