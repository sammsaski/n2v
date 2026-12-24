"""API unit tests of the top-level functions: one test each for n2v.verify,
n2v.falsify and n2v.check_support, and one for the image set that n2v.verify
builds for a convolutional network.

The network of the first two is y = relu(x0) + relu(x1), so that on a box of
nonnegative inputs y = x0 + x1 and every answer is known by hand.

Convention: SAT = unsafe (the unsafe region is `G y <= g`), UNSAT = safe.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
from onnx import helper

import n2v
from n2v.errors import UnsupportedError
from n2v.sets import HalfSpace, Star
from n2v.specs import InputRegion, Spec
from tests.cell_support import save_onnx


def _sum_of_relus():
    net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.eye(2))
        net[0].bias.zero_()
        net[2].weight.fill_(1.0)
        net[2].bias.zero_()
    return net.eval()


def _at_least(threshold):
    """The unsafe set y >= threshold."""
    return HalfSpace(np.array([[-1.0]]), np.array([[-float(threshold)]]))


def _affine_onnx(tmp_path, name, bias):
    """An ONNX file y = x0 + x1 + bias whose input is declared (1, 1, 1, 2)."""
    nodes = [helper.make_node("Flatten", ["X"], ["flat"], axis=1),
             helper.make_node("Gemm", ["flat", "W", "B"], ["Y"])]
    inits = {"W": np.ones((2, 1), dtype=np.float32), "B": np.array([bias], dtype=np.float32)}
    return save_onnx(tmp_path, nodes, (1, 1, 1, 2), (1, 1), inits, name=name)


_PRODUCT = """(vnnlib-version <2.0>)
(declare-network N (declare-input X real [2]) (declare-output Y real [1]))
(assert (and (>= X[0] 0.0) (<= X[0] 1.0) (>= X[1] 0.0) (<= X[1] 1.0)))
(assert (>= (* X[0] Y[0]) 2.5))
"""

_TWO_NETWORKS = """(vnnlib-version <2.0>)
(declare-network f (declare-input X_f real [1, 1, 1, 2]) (declare-output Y_f real [1, 1]))
(declare-network g (declare-input X_g real [1, 1, 1, 2]) (declare-output Y_g real [1, 1]))
(assert (and (>= X_f[0,0,0,0] 0.0) (<= X_f[0,0,0,0] 1.0)))
(assert (and (>= X_f[0,0,0,1] 0.0) (<= X_f[0,0,0,1] 1.0)))
(assert (== X_f[0,0,0,0] X_g[0,0,0,0]))
(assert (== X_f[0,0,0,1] X_g[0,0,0,1]))
(assert (< Y_f[0,0] Y_g[0,0]))
"""


@pytest.mark.parametrize("kind", ["linear-sat", "linear-unsat", "nonlinear-unsat", "two-networks-unsat"])
def test_verify_decides_a_property_of_each_kind(tmp_path, kind):
    net = _sum_of_relus()
    if kind == "linear-sat":
        # y = x0 + x1 reaches 1.5 inside [0, 1]^2.
        result = n2v.verify(net, Spec.from_box([0.0, 0.0], [1.0, 1.0], _at_least(1.5)))
        assert result.verdict == "SAT"
        x, y = result.counterexample.x, result.counterexample.y
        assert np.all((x >= 0.0) & (x <= 1.0))
        with torch.no_grad():
            replayed = net(torch.as_tensor(x).reshape(1, 2)).numpy().reshape(-1)
        assert np.array_equal(y, replayed) and y[0] >= 1.5
        return
    if kind == "linear-unsat":
        # y <= 2 on the first region and y <= 4 on the second.
        spec = Spec((InputRegion([0.0, 0.0], [1.0, 1.0], _at_least(2.5)),
                     InputRegion([1.0, 1.0], [2.0, 2.0], _at_least(4.5))))
        result = n2v.verify(net, spec)
    elif kind == "nonlinear-unsat":
        # x0 * y <= 1 * 2.
        path = tmp_path / "product.vnnlib"
        path.write_text(_PRODUCT)
        result = n2v.verify(net, path)
    else:
        # Y_f >= 3 and Y_g <= 2 on the box, so Y_f < Y_g has no solution. Both
        # files declare the input (1, 1, 1, 2).
        path = tmp_path / "two.vnnlib"
        path.write_text(_TWO_NETWORKS)
        models = {"f": _affine_onnx(tmp_path, "f", 3.0), "g": _affine_onnx(tmp_path, "g", 0.0)}
        result = n2v.verify(models, path)
    assert result.verdict == "UNSAT", str(result)
    assert result.counterexample is None
    assert [stage.method for stage in result.stages] == ["falsify", "approx"]


def test_verify_builds_an_image_star_for_a_convolutional_network():
    # y is the sum over the four pixels of (channel 0 - channel 1). Channel 0
    # lies in [0, 1] and channel 1 in [2, 3], so y ranges over [-12, -4]. With
    # the bounds laid out in another order the largest y would be 4.
    net = nn.Sequential(nn.Conv2d(2, 1, 1, bias=False), nn.Flatten(), nn.Linear(4, 1)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([1.0, -1.0]).reshape(1, 2, 1, 1))
        net[2].weight.fill_(1.0)
        net[2].bias.zero_()
    handle = n2v.NeuralNetwork(net.eval(), input_size=(2, 2, 2))
    lb, ub = np.repeat([0.0, 2.0], 4), np.repeat([1.0, 3.0], 4)

    proved = n2v.verify(handle, Spec.from_box(lb, ub, _at_least(-3.5)), methods="exact")
    assert proved.verdict == "UNSAT", str(proved)
    assert [stage.outcome for stage in proved.stages] == ["UNSAT"]
    # y reaches -4, and a reach stage alone never answers SAT.
    reached = n2v.verify(handle, Spec.from_box(lb, ub, _at_least(-4.5)), methods="exact")
    assert reached.verdict == "UNKNOWN", str(reached)


def test_falsify_returns_a_counterexample_or_unknown():
    net = _sum_of_relus()
    found = n2v.falsify(net, Spec.from_box([0.0, 0.0], [1.0, 1.0], _at_least(1.5)))
    assert found.verdict == "SAT"
    x, y = found.counterexample.x, found.counterexample.y
    assert np.all((x >= 0.0) & (x <= 1.0)) and y[0] >= 1.5
    # No input reaches 2.5, and a search never proves that.
    safe = n2v.falsify(net, Spec.from_box([0.0, 0.0], [1.0, 1.0], _at_least(2.5)),
                       n2v.FalsifyConfig(method="random", n_samples=50))
    assert safe.verdict == "UNKNOWN" and safe.counterexample is None


def test_check_support_lists_the_layer_that_reach_refuses():
    net = nn.Sequential(nn.Linear(2, 3), nn.Sigmoid(), nn.Linear(3, 1)).double().eval()
    box = Star.from_bounds(np.zeros((2, 1)), np.ones((2, 1)))

    approx = n2v.check_support(net, method="approx")
    assert approx.supported and approx.gaps == ()
    assert [(reference, rule) for reference, _, _, rule in approx.layers] == [
        ("Linear_1", "linear_star_exact"), ("Sigmoid_2", "sigmoid_star_approx"),
        ("Linear_3", "linear_star_exact")]

    exact = n2v.check_support(net, method="exact")
    assert not exact.supported
    assert len(exact.gaps) == 1 and exact.gaps[0].startswith("Sigmoid_2:")
    with pytest.raises(UnsupportedError, match="Sigmoid_2"):
        n2v.reach(net, box, "exact")

    accepted = {"Sigmoid_2": "approx"}
    assert n2v.check_support(net, method="exact", layer_methods=accepted).supported
    config = n2v.ReachConfig(method="exact", layer_methods=accepted)
    assert len(n2v.reach(net, box, "exact", config=config).sets) == 1


@pytest.mark.parametrize("search", [n2v.verify, n2v.falsify])
def test_inplace_first_layer_keeps_the_checked_witness(search):
    net = nn.LeakyReLU(0.5, inplace=True).eval()
    spec = Spec.from_box([-1.], [-1.], HalfSpace(np.array([[1.]]), np.array([0.])))
    result = search(net, spec)
    assert result.verdict == "SAT"
    assert result.counterexample.x.item() == -1.
    assert result.counterexample.y.item() == -0.5


def test_refine_inplace_relu_keeps_the_checked_witness():
    from n2v import refine

    net = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(1, 1, bias=False)).double().eval()
    star = Star.from_bounds(np.array([-4.]), np.array([-2.]))
    result = refine.verify_refine(star, net, refine.LinearSpec([[1.]], [0.]))
    assert result.status == refine.Status.SAT
    assert -4. <= result.counterexample_x.item() <= -2.


def test_inplace_first_layer_keeps_nonlinear_witness(tmp_path):
    net = nn.Sequential(nn.LeakyReLU(0.5, inplace=True), nn.Linear(1, 1, bias=False)).double().eval()
    with torch.no_grad():
        net[1].weight.fill_(1.)
    path = tmp_path / "product.vnnlib"
    path.write_text("""(vnnlib-version <2.0>)
(declare-network N (declare-input X real [1]) (declare-output Y real [1]))
(assert (and (>= X[0] -1.0) (<= X[0] -1.0)))
(assert (>= (* X[0] Y[0]) 0.125))
""")
    result = n2v.verify(net, path, methods="falsify")
    assert result.verdict == "SAT"
    assert result.counterexample.x.item() == -1.
    assert result.counterexample.y.item() == -0.5
