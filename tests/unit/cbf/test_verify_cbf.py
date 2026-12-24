"""verify_cbf on systems whose answer is known on paper."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.cbf import ControlAffineSystem, verify_cbf
from n2v.nn import KAN
from n2v.sets import Box, HalfSpace


def diamond(level=1.0, n=2):
    """h(x) = level - |x_1| - ... - |x_n| as an exact ReLU network."""
    net = nn.Sequential(nn.Linear(n, 2 * n), nn.ReLU(), nn.Linear(2 * n, 1)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.cat([torch.eye(n), -torch.eye(n)]))
        net[0].bias.zero_()
        net[2].weight.fill_(-1.0)
        net[2].bias.fill_(level)
    return net


def negate(net):
    flip = nn.Linear(1, 1).double()
    with torch.no_grad():
        flip.weight.fill_(-1.0)
        flip.bias.zero_()
    return nn.Sequential(*net, flip)


def autonomous(f, half=2.0):
    return ControlAffineSystem(f, lb=[-half] * 2, ub=[half] * 2)


STABLE = autonomous(lambda x: np.stack([-x[0], -x[1]]))
UNSTABLE = autonomous(lambda x: np.stack([x[0], x[1]]))
INITIAL = Box([-0.3, -0.3], [0.3, 0.3])
UNSAFE = [Box([1.2, -2.0], [2.0, 2.0]), Box([-2.0, 1.2], [2.0, 2.0])]


class TestKnownAnswers:
    def test_stable_system(self):
        r = verify_cbf(diamond(), STABLE, initial=INITIAL, unsafe=UNSAFE)
        assert r.verdict == "VERIFIED", r.summary()
        assert set(r.conditions) == {"initial", "unsafe", "derivative", "containment"}

    def test_boundary_only_condition(self):
        r = verify_cbf(diamond(), STABLE, initial=INITIAL, unsafe=UNSAFE, alpha=None)
        assert r.verdict == "VERIFIED", r.summary()

    def test_unstable_system_is_falsified_with_a_real_counterexample(self):
        r = verify_cbf(diamond(), UNSTABLE, initial=INITIAL, unsafe=UNSAFE, alpha=0.5)
        c = r.conditions["derivative"]
        assert r.verdict == c.verdict == "FALSIFIED"
        # hdot = -(|x1|+|x2|), h = 1-(|x1|+|x2|): hdot + 0.5 h < 0 iff s > 1/3
        s = np.abs(c.counterexample).sum()
        assert 1 / 3 < s <= 1 + 1e-5

    def test_alpha_matters(self):
        """hdot + a h = a - (1 + a) s with s <= 1: false for every finite a."""
        for alpha in (0.5, 10.0):
            assert verify_cbf(diamond(), UNSTABLE, alpha=alpha,
                              conditions=["derivative"]).verdict == "FALSIFIED"

    def test_alpha_may_be_a_function(self):
        r = verify_cbf(diamond(), STABLE, alpha=lambda h: h ** 3,
                       conditions=["derivative"])
        assert r.verdict == "VERIFIED"

    def test_wrong_initial_set(self):
        r = verify_cbf(diamond(), STABLE, initial=Box([-0.9, -0.9], [0.9, 0.9]))
        c = r.conditions["initial"]
        assert c.verdict == "FALSIFIED" and np.abs(c.counterexample).sum() > 1

    def test_unsafe_overlap(self):
        r = verify_cbf(diamond(), STABLE, unsafe=Box([0.5, -0.1], [2.0, 0.1]))
        c = r.conditions["unsafe"]
        assert c.verdict == "FALSIFIED" and np.abs(c.counterexample).sum() <= 1

    def test_safe_set_leaving_the_domain(self):
        r = verify_cbf(diamond(level=3.0), STABLE)
        assert r.conditions["containment"].verdict == "FALSIFIED"


def ridge(a):
    """h(x) = 0.5 - |a . x|, whose kink is not aligned with the axes."""
    net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([a, [-a[0], -a[1]]], dtype=torch.float64))
        net[0].bias.zero_()
        net[2].weight.fill_(-1.0)
        net[2].bias.fill_(0.5)
    return net


class TestObliqueKinks:
    """Along x1 = x2 the gradient jumps between (1, -1) and (-1, 1).  Bounding
    its components separately also allows (-1, -1), for which the condition is
    false however small the box, so that alone can never prove these."""

    def test_flow_along_the_kink(self):
        flow = autonomous(lambda x: [1 - (x[0] - x[1]), 1 + (x[0] - x[1])], half=1)
        r = verify_cbf(ridge([1.0, -1.0]), flow, conditions=["derivative"],
                       max_boxes=20_000)
        assert r.verdict == "VERIFIED", r.summary()

    def test_with_the_best_input(self):
        plant = ControlAffineSystem(lambda x: [1 + 0 * x[0], 1 + 0 * x[0]],
                                    lambda x: [[-1.0], [1.0]],
                                    lb=[-1, -1], ub=[1, 1], u_lb=[-1], u_ub=[1])
        r = verify_cbf(ridge([1.0, -1.0]), plant, conditions=["derivative"],
                       max_boxes=20_000)
        assert r.verdict == "VERIFIED", r.summary()


class TestInputs:
    # x' = (0, 0) + u, |u_i| <= 1: the best input always points inwards
    SYSTEM = ControlAffineSystem(
        lambda x: np.stack([0.5 * x[0], 0.5 * x[1]]), lambda x: np.eye(2),
        lb=[-2, -2], ub=[2, 2], u_lb=[-1, -1], u_ub=[1, 1])

    def test_best_input_exists(self):
        r = verify_cbf(diamond(), self.SYSTEM, initial=INITIAL, unsafe=UNSAFE)
        assert r.verdict == "VERIFIED", r.summary()

    def test_input_too_weak(self):
        weak = ControlAffineSystem(
            lambda x: np.stack([5 * x[0], 5 * x[1]]), lambda x: np.eye(2),
            lb=[-2, -2], ub=[2, 2], u_lb=[-0.1, -0.1], u_ub=[0.1, 0.1])
        assert verify_cbf(diamond(), weak, alpha=1.0).verdict == "FALSIFIED"

    def test_controller_in_the_loop(self):
        ctrl = nn.Linear(2, 2, bias=False).double()
        with torch.no_grad():
            ctrl.weight.copy_(-0.9 * torch.eye(2, dtype=torch.float64))
        r = verify_cbf(diamond(), self.SYSTEM, controller=ctrl, initial=INITIAL)
        assert r.conditions["derivative"].verdict == "VERIFIED", r.summary()
        # |u| <= 0.9 * 1 on the safe set, but up to 1.8 on the whole domain
        assert r.conditions["input"].verdict == "VERIFIED"

    def test_controller_exceeding_the_input_limits(self):
        ctrl = nn.Linear(2, 2, bias=False).double()
        with torch.no_grad():
            ctrl.weight.copy_(-1.5 * torch.eye(2, dtype=torch.float64))
        r = verify_cbf(diamond(), self.SYSTEM, controller=ctrl)
        assert r.conditions["input"].verdict == "FALSIFIED"
        assert r.verdict == "FALSIFIED"

    def test_input_channels_need_bounds_or_a_controller(self):
        free = ControlAffineSystem(lambda x: 0 * x, lambda x: np.eye(2),
                                   lb=[-1, -1], ub=[1, 1])
        with pytest.raises(ValueError, match="u_lb"):
            verify_cbf(diamond(0.5), free)


class TestRegionsAndConventions:
    def test_callable_region(self):
        """{x : 1.5^2 - |x|^2 <= 0}, the outside of a disc."""
        r = verify_cbf(diamond(), STABLE, unsafe=lambda x: 2.25 - x[0] ** 2 - x[1] ** 2)
        assert r.conditions["unsafe"].verdict == "VERIFIED"

    def test_halfspace_region(self):
        r = verify_cbf(diamond(), STABLE, unsafe=HalfSpace([[-1.0, 0.0]], [[-1.1]]))
        assert r.conditions["unsafe"].verdict == "VERIFIED"

    def test_empty_region_is_an_error(self):
        """A region outside the domain would be 'verified' without any check."""
        with pytest.raises(ValueError, match="domain"):
            verify_cbf(diamond(), STABLE, unsafe=Box([5, 5], [6, 6]))

    def test_certificate_convention(self):
        """B <= 0 safe is the same problem for h = -B."""
        a = verify_cbf(negate(diamond()), STABLE, initial=INITIAL, unsafe=UNSAFE,
                       safe_when="nonpositive")
        assert a.verdict == "VERIFIED"
        b = verify_cbf(negate(diamond()), STABLE, initial=INITIAL)
        assert b.conditions["initial"].verdict == "FALSIFIED"


class TestHonesty:
    def test_budget_exhaustion_is_unknown(self):
        r = verify_cbf(diamond(), STABLE, initial=INITIAL, max_boxes=3,
                       conditions=["derivative"])
        assert r.verdict == "UNKNOWN" and r.conditions["derivative"].reason

    def test_an_equality_case_is_not_claimed(self):
        """x' = 0 with a boundary condition holds with equality; whatever the
        verdict, it must never be FALSIFIED."""
        still = autonomous(lambda x: 0.0 * x)
        r = verify_cbf(diamond(), still, alpha=None, conditions=["derivative"],
                       max_boxes=2000)
        assert r.verdict in ("VERIFIED", "UNKNOWN")

    def test_summary_names_every_condition(self):
        r = verify_cbf(diamond(), STABLE, initial=INITIAL, unsafe=UNSAFE)
        text = r.summary()
        assert all(name in text for name in r.conditions)

    def test_unknown_condition_name(self):
        with pytest.raises(ValueError, match="condition"):
            verify_cbf(diamond(), STABLE, conditions=["liveness"])

    def test_requested_condition_without_its_region(self):
        with pytest.raises(ValueError, match="initial"):
            verify_cbf(diamond(), STABLE, conditions=["initial"])

    def test_barrier_must_be_scalar(self):
        with pytest.raises(ValueError, match="scalar"):
            verify_cbf(nn.Linear(2, 2).double(), STABLE)


class TestBestInputOnAKink:
    """Each side of a kink may prefer its own input, but one input must do."""

    # x2 falls at rate 5 whatever the input, from the initial into the unsafe set
    PLANT = ControlAffineSystem(f=lambda x: [0 * x[0], -5 + 0 * x[0]],
                                g=lambda x: [[1.0], [0.0]], lb=[-1.5, -1.5], ub=[1.5, 1.5],
                                u_lb=[-1.0], u_ub=[1.0])

    @staticmethod
    def ridge(kind):
        """1 - 10 |x1| - |x2|, whose kinks x1 = 0 and x2 = 0 are box edges."""
        if kind == 'kan':
            net = KAN([2, 1], grid_size=2, spline_order=1, use_base=False,
                      grid_range=(-1.5, 1.5)).double()
            coef = [[[-15.0, 0.0, -15.0], [-0.5, 1.0, -0.5]]]
            with torch.no_grad():
                net[0].spline_weight.copy_(torch.tensor(coef))
            return net
        net = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1)).double()
        with torch.no_grad():
            net[0].weight.copy_(torch.tensor([[1.0, 0], [-1, 0], [0, 1], [0, -1]]))
            net[0].bias.zero_()
            net[2].weight.copy_(torch.tensor([[-10.0, -10, -1, -1]]))
            net[2].bias.fill_(1.0)
        return net

    @pytest.mark.parametrize('bounds', ['crown', 'interval'])
    @pytest.mark.parametrize('kind', ['kan', 'relu'])
    def test_false_condition_is_not_verified(self, kind, bounds):
        r = verify_cbf(self.ridge(kind), self.PLANT, conditions=['derivative'],
                       bounds=bounds, max_boxes=5000)
        assert r.verdict != 'VERIFIED'

    @pytest.mark.parametrize('kind', ['kan', 'relu'])
    def test_true_condition_is_still_verified(self, kind):
        plant = ControlAffineSystem(f=lambda x: [-x[0], -x[1]], g=lambda x: [[1.0], [0.0]],
                                    lb=[-1.5, -1.5], ub=[1.5, 1.5],
                                    u_lb=[-1e-3], u_ub=[1e-3])
        r = verify_cbf(self.ridge(kind), plant, conditions=['derivative'], max_boxes=50000)
        assert r.verdict == 'VERIFIED', str(r)


def test_controller_cancellation():
    plant = ControlAffineSystem(lambda x: [-x[0]], lambda x: [[1.]], lb=[-2], ub=[2])

    def control(x):
        return [x[0] + 2 + 2.**60 - 2.**60 - x[0]]

    # The true control is 2, so the field points out at x=1.
    result = verify_cbf(diamond(n=1), plant, controller=control,
                        conditions=["derivative"], max_boxes=200)
    assert result.verdict != "VERIFIED"


def test_barrier_cancellation():
    h = nn.Sequential(*(nn.Linear(1, 1) for _ in range(3))).double()
    for layer, bias in zip(h, (2.**60, -2.**60, .25)):
        layer.weight.data.fill_(1.)
        layer.bias.data.fill_(bias)
    plant = ControlAffineSystem(lambda x: [0.], lb=[-2], ub=[2])
    result = verify_cbf(h, plant, initial=Box([-1], [-1]), conditions=["initial"])
    assert result.verdict != "VERIFIED"
