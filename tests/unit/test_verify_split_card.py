"""n2v.verify with the method 'split' for a network on a graphics card.

The bounds are computed where the network is, and a counterexample is run there. The answers are those of the
processor, and the network stays as it was.
"""

import copy

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import n2v
from n2v.refine.graph import GraphNet

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card"),
              # PyTorch says once that its kernels fuse a product and a sum. That is one rounding in place of two.
              pytest.mark.filterwarnings("ignore:TRITON_DEFAULT_FP_FUSION")]


class _Net(nn.Module):
    """A network that is no chain."""

    def __init__(self):
        super().__init__()
        self.first, self.last = nn.Linear(2, 12), nn.Linear(12, 1)

    def forward(self, x):
        y = self.first(x)
        return self.last(torch.maximum(F.leaky_relu(y, 0.1), y.flip(1)))


@pytest.fixture
def devices(monkeypatch):
    """The devices that the operations were moved to."""
    seen, on = [], GraphNet.on
    monkeypatch.setattr(GraphNet, "on", lambda self, device: seen.append(torch.device(device).type) or on(self, device))
    return seen


def _least(net):
    axis = torch.linspace(-1, 1, 201, dtype=torch.float64)
    with torch.no_grad():
        y = copy.deepcopy(net).cpu().double()(torch.cartesian_prod(axis, axis))
    return y.min().item(), (y.max() - y.min()).item()


def _on_the_card(dtype):
    torch.manual_seed(0)
    return _Net().to("cuda", dtype).eval()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_linear_property(devices, dtype):
    net = _on_the_card(dtype)
    before, (least, width) = copy.deepcopy(net.state_dict()), _least(net)
    for limit, verdict in ((least - 0.05 * width, "UNSAT"), (least + 0.01 * width, "SAT")):
        spec = n2v.Spec.from_box([-1.0, -1.0], [1.0, 1.0], n2v.HalfSpace(np.ones((1, 1)), np.array([limit])))
        result = n2v.verify(net, spec, methods="split", timeout=60)
        assert result.verdict == verdict and set(devices) == {"cuda"}
        if verdict == "SAT":
            x = torch.as_tensor(np.asarray(result.counterexample.x), dtype=dtype, device="cuda").reshape(1, 2)
            assert net(x).item() <= limit
    after = net.state_dict()
    assert all(value.is_cuda and torch.equal(value, before[name]) for name, value in after.items())


def test_a_property_with_a_product(devices, tmp_path):
    net = _on_the_card(torch.float64)
    least, width = _least(net)
    for limit, verdict in ((least - 0.05 * width, "UNSAT"), (least + 0.01 * width, "SAT")):
        path = tmp_path / "p.vnnlib"            # y - limit <= -(x0 - x0)^2, which is y <= limit
        path.write_text(f"""(vnnlib-version <2.0>)
(declare-network N
  (declare-input X real [1, 2])
  (declare-output Y real [1, 1])
)
(assert (and (>= X[0,0] -1.0) (<= X[0,0] 1.0) (>= X[0,1] -1.0) (<= X[0,1] 1.0)))
(assert (<= (- Y[0,0] {limit!r}) (- 0.0 (* (- X[0,0] X[0,0]) (- X[0,0] X[0,0])))))
""")
        result = n2v.verify(net, str(path), methods="split", timeout=60)
        assert result.verdict == verdict and set(devices) == {"cuda"}


class _OtherOnACard(nn.Module):
    """x on the processor and x + 2 on a card."""

    def __init__(self):
        super().__init__()
        self.register_buffer("two", torch.full((1,), 2.0))

    def forward(self, x):
        return x + self.two if self.two.is_cuda else x + 0 * self.two


def test_a_network_that_is_another_one_on_a_card():
    """The proof is about the network where it is."""
    for device, verdict in (("cpu", "UNSAT"), ("cuda", "SAT")):
        net = _OtherOnACard().to(device)
        spec = n2v.Spec.from_box([0.0], [1.0], n2v.HalfSpace(np.array([[-1.0]]), np.array([-1.5])))      # y >= 1.5
        assert n2v.verify(net, spec, methods="split").verdict == verdict
