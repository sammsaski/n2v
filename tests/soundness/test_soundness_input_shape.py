"""Every path runs the network on inputs of the shape it declares (issue #118).

The network is a softmax over an axis of size 1, which is 1 at every input. On the
flattened input it is a softmax over two entries, with outputs near one half.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.nn.bab import verify_bab_model
from n2v.nn.relational import falsify_relational, verify_relational
from n2v.utils.vnnlib2 import read_property

SHAPE = (2, 1)
ONES = np.ones(2)


def _net():
    return nn.Sequential(nn.Softmax(dim=-1)).eval()


def _box():
    return n2v.Box(-ONES, ONES)


def _property(unsafe):
    return read_property(f"""(vnnlib-version <2.0>)
(declare-network F (declare-input X float32 [1,2,1]) (declare-output Y float32 [1,2,1]))
(assert (== X[0,0,0] 0)) (assert (== X[0,1,0] 0))
(assert (>= {unsafe} 0.75))""")


def _relational():
    return read_property("""(vnnlib-version <2.0>)
(declare-network F (declare-input X float32 [1,2,1]) (declare-output Y float32 [1,2,1]))
(declare-network G (declare-input U float32 [1]) (declare-output V float32 [1]))
(assert (== U[0] 0)) (assert (== X[0,0,0] 0)) (assert (== X[0,1,0] 0))
(assert (>= Y[0,0,0] 0.75))""")


PROBABILISTIC = [
    ("conformal", lambda: n2v.ConformalReachConfig(surrogate="naive", m=200, epsilon=0.05, seed=1)),
    ("clopper_pearson", lambda: n2v.ClopperPearsonReachConfig(seed=1)),
    ("scenario", lambda: n2v.ScenarioReachConfig(seed=1)),
    ("flow_matching", lambda: n2v.FlowReachConfig(n_train=64, flow_epochs=1, m=200, epsilon=0.05, infer_steps=2)),
]


@pytest.mark.parametrize("method, config", PROBABILISTIC, ids=[m for m, _ in PROBABILISTIC])
@pytest.mark.parametrize("call", ["function", "handle"])
def test_a_probabilistic_method_samples_inputs_of_the_shape(call, method, config):
    seen = []
    net = _net()
    net.register_forward_pre_hook(lambda module, inputs: seen.append(tuple(inputs[0].shape[1:])))
    handle = n2v.NeuralNetwork(net, input_size=SHAPE)
    seen.clear()
    if call == "function":
        n2v.reach(handle, _box(), method, config=config())
    else:
        handle.reach(_box(), method=method, config=config())
    assert set(seen) == {SHAPE}


def test_a_conformal_box_holds_the_output_of_a_shaped_network():
    handle = n2v.NeuralNetwork(_net(), input_size=SHAPE)
    box = n2v.reach(handle, _box(), "conformal", config=PROBABILISTIC[0][1]())
    assert np.all(box.lb.ravel() <= 1.0) and np.all(box.ub.ravel() >= 1.0)


@pytest.mark.parametrize("unsafe", ["Y[0,0,0]", "(* Y[0,0,0] Y[0,0,0])"], ids=["linear", "nonlinear"])
@pytest.mark.parametrize("model", [_net, lambda: n2v.NeuralNetwork(_net()),
                                   lambda: n2v.NeuralNetwork(_net(), input_size=SHAPE)],
                         ids=["module", "handle", "handle with a size"])
@pytest.mark.parametrize("methods", ["approx", ("falsify", "approx")], ids=["approx", "both"])
def test_the_only_input_is_unsafe_and_no_proof_says_otherwise(methods, model, unsafe):
    verdict = n2v.verify(model(), _property(unsafe), methods=methods).verdict
    assert verdict == ("UNKNOWN" if methods == "approx" else "SAT")


@pytest.mark.parametrize("model", [_net, lambda: n2v.NeuralNetwork(_net(), input_size=SHAPE)],
                         ids=["module", "handle with a size"])
@pytest.mark.parametrize("methods", ["approx", ("falsify", "approx")], ids=["approx", "both"])
def test_a_property_over_two_networks_uses_the_shape_of_each(methods, model):
    models = {"F": model(), "G": nn.Sequential(nn.Identity()).eval()}
    verdict = n2v.verify(models, _relational(), methods=methods).verdict
    assert verdict == ("UNKNOWN" if methods == "approx" else "SAT")


def test_the_two_network_functions_read_the_size_of_a_handle():
    f, g = n2v.NeuralNetwork(_net(), input_size=SHAPE), nn.Sequential(nn.Identity()).eval()
    assert verify_relational(f, g, _relational()).verdict == "UNKNOWN"
    x, y = falsify_relational(f, g, _relational(), n_samples=5)
    assert y[0] == 1.0


@pytest.mark.parametrize("falsify", [None, "random"])
def test_input_splitting_keeps_the_shape_of_the_box(falsify):
    zero = np.zeros(SHAPE)
    unsafe = n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([[-0.75]]))     # y0 >= 0.75
    result = verify_bab_model(_net(), zero, zero, unsafe, falsify_method=falsify, max_nodes=3)
    assert result.verdict != "VERIFIED"


def test_a_flat_network_still_takes_a_property_with_extra_axes():
    """A module that cannot run on the declared shape gets the flat input, as before."""
    net = nn.Sequential(nn.Linear(2, 2, bias=False)).eval()
    with torch.no_grad():
        net[0].weight.copy_(torch.eye(2))
    assert n2v.verify(net, _property("Y[0,0,0]"), methods="approx").verdict == "UNSAT"
