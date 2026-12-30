"""n2v.verify with the method 'backward': bounds by a pass from the output back to the input.

The networks are small enough that inputs with a known output decide every
expected answer: a property that such an output violates must never be UNSAT.
"""

import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v import HalfSpace, Spec
from n2v.sets import ImplicitStar
from n2v.utils.verify_specification import verify_specification


class _Attention(nn.Module):
    """One attention head over three tokens of four entries, with a residual sum, a norm and a GELU."""

    def __init__(self):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(4, 4) for _ in range(3))
        self.norm, self.last = nn.LayerNorm(4), nn.Linear(12, 2)

    def forward(self, x):
        x = x.reshape(1, 3, 4)
        a = torch.softmax(self.q(x) @ self.k(x).transpose(1, 2) / 2.0, -1) @ self.v(x)
        return self.last(torch.flatten(nn.functional.gelu(self.norm(x + a)), 1))


@pytest.fixture(scope="module")
def transformer(tmp_path_factory):
    """The network from an ONNX file, the middle of its input box and outputs at 4,000 points of the box."""
    torch.manual_seed(3)
    model, path = _Attention().eval(), tmp_path_factory.mktemp("backward") / "m.onnx"
    x = torch.randn(1, 12)
    torch.onnx.export(model, (x,), str(path), opset_version=17, dynamo=False)
    points = x + 0.02 * (2.0 * torch.rand(4000, 12) - 1.0)
    points[:2000] = x + 0.02 * torch.sign(points[:2000] - x)
    with torch.no_grad():
        y = torch.cat([model(p[None]) for p in points]).double().numpy()
    return path, x.double().numpy().ravel(), y


def _margin_at_most(limit):
    """The unsafe outputs of the property y_0 - y_1 >= limit."""
    return HalfSpace(np.array([[1.0, -1.0]]), np.array([limit]))


def _spec(x, unsafe):
    return Spec.from_box(x - 0.02, x + 0.02, unsafe)


def test_backward_proves_a_property_of_a_transformer_that_the_default_leaves_open(transformer):
    path, x, y = transformer
    margin = y[:, 0] - y[:, 1]
    # The property holds at every sampled point, with a quarter of the sampled width to spare.
    spec = _spec(x, _margin_at_most(margin.min() - 0.25 * np.ptp(margin)))
    default = n2v.verify(path, spec, methods="approx")
    assert default.verdict == "UNKNOWN", str(default)
    result = n2v.verify(path, spec, methods=("falsify", "backward"))
    assert result.verdict == "UNSAT", str(result)
    assert [stage.method for stage in result.stages] == ["falsify", "backward"]


def test_backward_does_not_prove_a_property_that_a_point_violates(transformer):
    path, x, y = transformer
    margin = y[:, 0] - y[:, 1]
    # Outputs of the float32 model may be off by about 1e-6, far less than the step taken here.
    for share in (0.001, 0.01, 0.1, 0.5):
        spec = _spec(x, _margin_at_most(margin.min() + share * np.ptp(margin)))
        result = n2v.verify(path, spec, methods="backward")
        assert result.verdict == "UNKNOWN", str(result)


def test_backward_proves_every_region_and_every_unsafe_set():
    net = nn.Sequential(nn.Linear(2, 2, bias=False)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    # On [0, 1]^2: y_0 in [0, 2] and y_1 in [-1, 1].
    out_of_reach = [HalfSpace(np.array([[-1.0, 0.0]]), np.array([-2.5])),              # y_0 >= 2.5
                    HalfSpace(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([5.0, -1.5]))]    # y_0 <= 5 and y_1 <= -1.5
    assert n2v.verify(net, Spec.from_box([0.0, 0.0], [1.0, 1.0], out_of_reach), methods="backward").verdict == "UNSAT"
    # A third unsafe set that holds the output (1, 0) of the input (1/2, 1/2).
    reached = out_of_reach + [HalfSpace(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([1.25, 0.25]))]
    assert n2v.verify(net, Spec.from_box([0.0, 0.0], [1.0, 1.0], reached), methods="backward").verdict == "UNKNOWN"


@pytest.mark.parametrize("limit, verdict", [(-1e-9, "UNSAT"), (0.0, "UNKNOWN"), (1e-9, "UNKNOWN")])
def test_a_set_that_touches_the_unsafe_set_is_not_disjoint(limit, verdict):
    # y = a + 2 b - 3 c + 3 over [0, 1]^3 has the least value 0, at (0, 0, 1).
    s = ImplicitStar.from_box(np.zeros(3), np.ones(3)).affine_map(np.array([[1.0, 2.0, -3.0]]), np.array([3.0]))
    assert verify_specification([s], HalfSpace(np.array([[1.0]]), np.array([limit]))).verdict == verdict


def test_a_property_over_another_number_of_outputs_is_refused():
    s = ImplicitStar.from_box(np.zeros(3), np.ones(3))
    with pytest.raises(ValueError, match="2 outputs"):
        verify_specification([s], HalfSpace(np.array([[1.0, 0.0]]), np.array([0.0])))


def test_a_network_without_rules_for_backward_goes_to_the_next_method():
    net = nn.Sequential(nn.Conv2d(1, 1, 1, bias=False), nn.Flatten(), nn.Linear(4, 1, bias=False), nn.LeakyReLU()).double()
    with torch.no_grad():
        net[0].weight.fill_(1.0)
        net[2].weight.fill_(1.0)
    handle = n2v.NeuralNetwork(net.eval(), input_size=(1, 2, 2))
    spec = Spec.from_box(np.zeros(4), np.ones(4), HalfSpace(np.array([[-1.0]]), np.array([-4.5])))
    result = n2v.verify(handle, spec, methods=("backward", "approx"))
    assert [(stage.method, stage.outcome) for stage in result.stages] == [("backward", "unsupported"), ("approx", "UNSAT")]


def test_backward_proves_a_property_of_a_convolution_without_a_warning():
    # The rows of the property are the first array that the convolution gets.
    model = nn.Sequential(nn.Conv2d(1, 1, 4), nn.Flatten()).double().eval()
    net = n2v.NeuralNetwork(model, input_size=(1, 4, 4))
    end = np.full((1, 4, 4), 0.1)
    unsafe = HalfSpace(np.array([[1.0]]), np.array([[-100.0]]))
    always = torch.is_warn_always_enabled()
    torch.set_warn_always(True)                          # torch gives most warnings once per process
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert n2v.verify(net, Spec.from_box(-end, end, unsafe), methods='backward').verdict == 'UNSAT'
    finally:
        torch.set_warn_always(always)


def test_backward_is_for_linear_properties_of_one_network(tmp_path):
    path = tmp_path / "product.vnnlib"
    path.write_text("(declare-const X_0 Real)\n(declare-const Y_0 Real)\n(assert (>= X_0 0.0))\n(assert (<= X_0 1.0))\n"
                    "(assert (>= (* X_0 Y_0) 5.0))\n")
    result = n2v.verify(nn.Sequential(nn.Linear(1, 1)).double(), path, methods="backward")
    assert result.verdict == "UNKNOWN"
    assert [(stage.method, stage.outcome) for stage in result.stages] == [("backward", "unsupported")]
    assert "linear properties of one network" in result.stages[0].note


def test_the_message_for_an_unknown_method_names_backward():
    with pytest.raises(ValueError, match="'backward'"):
        n2v.verify(nn.Linear(1, 1), Spec.from_box([0.0], [1.0], HalfSpace(np.array([[1.0]]), np.array([-9.0]))), methods="crown")
