"""Inputs that are easy to get wrong must raise, not change the verdict."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.cbf import ControlAffineSystem, NetworkEnclosure, verify_cbf
from n2v.nn import KANLinear
from n2v.nn.kan_verify import verify_kan
from n2v.sets import HalfSpace


def linear(w, b):
    net = nn.Sequential(nn.Linear(len(w), 1)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([w]))
        net[0].bias.fill_(b)
    return net


C = np.array([[0.53], [0.41]])
BOX = dict(lb=[-1, -1], ub=[1, 1])
STABLE = ControlAffineSystem(f=lambda x: [-x[0], -x[1]], **BOX)


class TestFunctionsThatMixPoints:
    """States come in batches, so a sum over everything adds up different states."""

    def test_region(self):
        def disc(axis):
            return lambda x: np.sum((x - C) ** 2, axis=axis) - 0.09
        assert verify_cbf(linear([-1.0, 0.0], 0.33), STABLE, unsafe=disc(0),
                          conditions=['unsafe']).verdict == 'FALSIFIED'
        with pytest.raises(ValueError, match='axis=0'):
            verify_cbf(linear([-1.0, 0.0], 0.33), STABLE, unsafe=disc(None),
                       conditions=['unsafe'])

    @pytest.mark.parametrize('bounds', ['crown', 'interval'])
    def test_drift(self, bounds):
        def system(axis):
            return ControlAffineSystem(
                f=lambda x: [1 - 20 * np.sum((x - C) ** 2, axis=axis), -x[1]], **BOX)
        h = linear([-1.0, 0.0], 0.5)
        assert verify_cbf(h, system(0), conditions=['derivative'],
                          bounds=bounds).verdict == 'FALSIFIED'
        with pytest.raises(ValueError, match='axis=0'):
            verify_cbf(h, system(None), conditions=['derivative'], bounds=bounds)

    def test_input_matrix_without_inner_brackets(self):
        def system(g):
            return ControlAffineSystem(f=lambda x: [0 * x[0], 1 + 0 * x[0]], g=g,
                                       u_lb=[-5], u_ub=[5], **BOX)
        h = linear([0.0, -1.0], 0.5)
        nested = system(lambda x: [[0 * x[0]], [x[0] - 0.37]])
        assert verify_cbf(h, nested, conditions=['derivative']).verdict == 'FALSIFIED'
        with pytest.raises(ValueError, match='g'):
            verify_cbf(h, system(lambda x: [0 * x[0], x[0] - 0.37]),
                       conditions=['derivative'])

    def test_controller_and_alpha(self):
        system = ControlAffineSystem(f=lambda x: [-x[0], -x[1]],
                                     g=lambda x: [[1.0], [0.0]], **BOX)
        h = linear([-1.0, 0.0], 0.5)
        with pytest.raises(ValueError, match='controller'):
            verify_cbf(h, system, controller=lambda x: [np.max(x) + 0 * x[0]])
        with pytest.raises(ValueError, match='alpha'):
            verify_cbf(h, STABLE, alpha=lambda v: v * np.max(np.abs(v)))

    def test_constants_are_fine(self):
        system = ControlAffineSystem(f=lambda x: [-1.0, -x[1]],
                                     g=lambda x: [[0.0], [1.0]], u_lb=[-1], u_ub=[1], **BOX)
        r = verify_cbf(linear([-1.0, 0.0], 0.5), system, conditions=['derivative'])
        assert r.verdict == 'VERIFIED'


class TestNetworksWithTheirOwnForward:
    """Bounding the children of such a network would ignore what it computes."""

    class Shifted(nn.Sequential):
        def forward(self, x):
            return super().forward(x) - 0.5

    class Residual(nn.Sequential):
        def forward(self, x):
            return super().forward(x) + x

    class Doubled(nn.Linear):
        def forward(self, x):
            return 2 * super().forward(x)

    def test_barrier(self):
        for net in (self.Shifted(nn.Linear(2, 1)), nn.Sequential(self.Shifted(nn.Linear(2, 1))),
                    nn.Sequential(self.Doubled(2, 1))):
            with pytest.raises(NotImplementedError, match='forward'):
                NetworkEnclosure(net)

    @pytest.mark.parametrize('method', ['crown', 'milp', 'star-approx', 'star-exact', 'auto'])
    def test_kan(self, method):
        net = self.Residual(KANLinear(1, 1, spline_order=1, use_base=False)).double()
        with pytest.raises(NotImplementedError, match='forward'):
            verify_kan(net, [-1.0], [1.0], HalfSpace([[1.0]], [[0.0]]),
                       method=method, attack=False)


@pytest.mark.parametrize('bounds', ['crown', 'interval'])
@pytest.mark.parametrize('alpha', [1.0, None])
def test_no_counterexample_from_the_gradient_at_a_kink(bounds, alpha):
    """h = x0 - x1 + 0.1 written with ReLUs. dh/dt = 0.5 + 4 x1^2 > 0, but autograd
    gives every ReLU the slope 0 at the origin."""
    h = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1)).double()
    with torch.no_grad():
        h[0].weight.copy_(torch.tensor([[1.0, 0], [-1, 0], [0, 1]]))
        h[0].bias.copy_(torch.tensor([0.0, 0, 5]))
        h[2].weight.copy_(torch.tensor([[1.0, -1, -1]]))
        h[2].bias.fill_(5.1)
    system = ControlAffineSystem(f=lambda x: [2 + 4 * x[1] ** 2, 1.5], **BOX)
    r = verify_cbf(h, system, conditions=['derivative'], bounds=bounds, alpha=alpha,
                   max_boxes=20000)
    assert r.verdict != 'FALSIFIED'


def test_no_conditions_is_not_a_proof():
    with pytest.raises(ValueError, match='conditions'):
        verify_cbf(linear([-1.0, 0.0], 0.5), STABLE, conditions=[])


def test_weights_that_are_not_finite():
    net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
    with torch.no_grad():
        net[0].weight[0, 0] = float('nan')
    with pytest.raises(ValueError, match='not finite'):
        verify_cbf(net, STABLE)


# ---- an activation, an alpha and a region that would make a wrong or an empty proof ---------------------------------

LINE = ControlAffineSystem(f=lambda x: [-1.0 + 0 * x[0]], lb=[-1], ub=[1])


def _tanh_barrier():
    net = nn.Sequential(nn.Linear(1, 1), nn.Tanh()).double()
    with torch.no_grad():
        net[0].weight.fill_(1.0)
        net[0].bias.zero_()
    return net


@pytest.mark.parametrize('layer', [nn.Softplus(threshold=1.0), nn.Softplus(beta=2.0)])
def test_softplus_with_its_own_settings_is_refused(layer):
    with pytest.raises(NotImplementedError, match='Softplus'):
        NetworkEnclosure(nn.Sequential(nn.Linear(1, 1), layer).double())


def test_softplus_stands_for_the_formula():
    """Above 20 torch returns x in place of log(1 + e^x), which is 2.1e-9 less at most."""
    net = nn.Sequential(nn.Linear(1, 1), nn.Softplus()).double()
    with torch.no_grad():
        net[0].weight.fill_(1.0)
        net[0].bias.zero_()
    for x in (19.9999, 20.0, 20.0001, 25.0, 60.0):
        b = NetworkEnclosure(net).bounds(np.array([[x]]), np.array([[x]]))
        low, high = b.value_lo.item(), b.value_hi.item()
        assert low <= np.logaddexp(0.0, x) <= high
        assert low - 2.1e-9 <= net(torch.tensor([[x]], dtype=torch.float64)).item() <= high


def test_alpha_must_not_be_positive_at_zero():
    """With x' = -1 every state leaves the set where tanh(x) >= 0."""
    with pytest.raises(ValueError, match='alpha.*0'):
        verify_cbf(_tanh_barrier(), LINE, conditions=['derivative'], alpha=lambda h: h + 2)
    with pytest.raises(ValueError, match='alpha.*0'):
        verify_cbf(_tanh_barrier(), LINE, conditions=['derivative'], alpha=lambda h: h / h)
    for alpha in (1.0, lambda h: h, lambda h: h ** 3, lambda h: h - 0.1):       # the last one asks for more
        assert verify_cbf(_tanh_barrier(), LINE, conditions=['derivative'], alpha=alpha).verdict == 'FALSIFIED'


@pytest.mark.parametrize('name', ['unsafe', 'initial'])
def test_a_region_outside_the_domain_is_refused(name):
    """Every state outside the domain is without a proof, so an empty region must not count as proved."""
    outside = lambda x: 100 - x[0] ** 2                                         # noqa: E731
    with pytest.raises(ValueError, match='outside the system'):
        verify_cbf(_tanh_barrier(), LINE, conditions=[name], **{name: outside})
    with pytest.raises(ValueError, match='outside the system'):
        verify_cbf(_tanh_barrier(), LINE, conditions=[name], **{name: [outside, lambda x: x[0] + 0.5]})


def test_a_small_region_inside_the_domain_is_found():
    """A region that random states miss is still checked."""
    tiny = lambda x: (x[0] + 0.7) ** 2 - 1e-14                                  # noqa: E731
    assert verify_cbf(_tanh_barrier(), LINE, conditions=['unsafe'], unsafe=tiny).verdict == 'VERIFIED'
    edge = lambda x: x[0] + 1.0                                                 # noqa: E731
    assert verify_cbf(_tanh_barrier(), LINE, conditions=['unsafe'], unsafe=edge).verdict == 'VERIFIED'


def test_region_hidden_reduction():
    system = ControlAffineSystem(f=lambda x: [0.], lb=[0], ub=[1])
    h = linear([1.], -121/128)

    def region(x):
        return np.sum(np.maximum(x - 118/128, 0)) - 5/128

    # The random probe misses the active part. At 122/128, h > 0 inside.
    result = verify_cbf(h, system, unsafe=region, conditions=["unsafe"])
    assert result.verdict == "FALSIFIED"
    assert region(result.conditions["unsafe"].counterexample) <= 0
