"""The functions that can be called without ``n2v.verify`` or ``reach`` and
that decide a verdict also refuse to run while the processor flushes tiny
numbers to zero.

Each example below has an unsafe point. In the normal mode the function does
not claim safety. With tiny numbers flushed to zero, the products of the
example are 0 instead of about 2^-1050, the later large weights cannot bring
them back, and without the check four of the first five functions reported a
proof (``verify_refine_input_crown`` answered UNKNOWN here). The engines for
graphs and for the signs of the ReLUs refuse networks with such small numbers,
so their example is a plain one.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.errors import N2VError
from n2v.nn import conv_bounds, forward_bounds, vit_bounds
from n2v.nn.bab import verify_bab_relu
from n2v.nn.vit_crown import _affine_op, _build_torch_vit, verify_halfspace_group_safe
from n2v.refine import LinearSpec, verify_refine, verify_refine_input_crown
from n2v.refine.graph import lower_graph
from n2v.refine.graph_split import Region, verify_regions
from n2v.refine.sign_regions import prove_by_signs
from n2v.sets import HalfSpace, Star
from n2v.utils.verify_nonlinear import verify_nonlinear_reach
from n2v.utils.verify_specification import verify_specification

LB, UB = np.array([0.5]), np.array([1.0])


def _identity_through_tiny_numbers():
    """``y = x`` for ``x >= 0``: the weights multiply to 1, and the second
    product, about ``2^-1050``, is below the normal range."""
    layers = []
    for exponent in (-600, -450, 1000, 50):
        layer = nn.Linear(1, 1, dtype=torch.float64)
        layer.weight.data[:] = 2.0 ** exponent
        layer.bias.data[:] = 0.0
        layers += [layer, nn.ReLU()]
    return nn.Sequential(*layers).eval()


def _specification():
    # Four outputs in [2^-573, 2^-572]. Every product with the row is at
    # least 2^-1023 in size, so the sum passes 2^-1022 at every point.
    outputs = Star.from_bounds(np.full((4, 1), 2.0 ** -573),
                               np.full((4, 1), 2.0 ** -572))
    unsafe = HalfSpace(np.full((1, 4), -2.0 ** -450), np.array([[-2.0 ** -1022]]))
    return verify_specification([outputs], unsafe).verdict == "UNSAT"


def _bab_relu():
    # Unsafe: y >= 0.25. The network returns its input, which is at least 0.5.
    unsafe = HalfSpace(np.array([[-1.0]]), np.array([[-0.25]]))
    return verify_bab_relu(_identity_through_tiny_numbers(), LB, UB, unsafe,
                           falsify_method=None).verdict == "VERIFIED"


def _refine(function):
    unsafe = LinearSpec(np.array([[-1.0]]), np.array([-0.25]))
    result = function(Star.from_bounds(LB, UB), _identity_through_tiny_numbers(),
                      unsafe)
    return result.status.name == "UNSAT"


def _crown():
    # y = 2^1000 (relu(z) - z) with z = 2^-1050 x, so y = 2^-50 max(0, -x).
    # Unsafe: y >= 2^-51, which holds for x <= -0.5.
    def affine(index, weight):
        return _affine_op(index, np.array([[weight]]), np.zeros(1), (1, 1))

    ops = [dict(type="input", dim=1, mat=(1, 1)),
           affine(0, 2.0 ** -600), affine(1, 2.0 ** -450),
           {"type": "relu", "in": 2, "dim": 1, "mat": (1, 1)},
           affine(2, -1.0),
           {"type": "add", "in": [3, 4], "dim": 1, "mat": (1, 1)},
           affine(5, 2.0 ** 1000)]
    safe, _ = verify_halfspace_group_safe(
        ops, np.array([-1.0]), np.array([1.0]), np.array([[-1.0]]),
        np.array([-2.0 ** -51]))
    return safe


def _layers():
    """The network of ``_identity_through_tiny_numbers`` for ``conv_bounds`` and ``forward_bounds``."""
    ops = []
    for layer in _identity_through_tiny_numbers():
        k = len(ops)
        if isinstance(layer, nn.Linear):
            ops.append(conv_bounds.Op("linear", k + 1, (k,), W=layer.weight.data, b=layer.bias.data,
                                      size=layer.bias.data.abs()))
        else:
            ops.append(conv_bounds.Op("relu", k + 1, (k,)))
    return conv_bounds.ConvNet(ops, [(1,)] * (len(ops) + 1))


def _search(engine):
    # To prove: -y > -0.25. The output is at least 0.5.
    return engine.Search(_layers()).prove(LB, UB, np.array([[-1.0]]), np.array([-0.25]), seconds=5)


def _forward_search():
    return forward_bounds.ForwardSearch(_layers()).prove(LB, UB, np.array([[-1.0]]), np.array([-0.25]), seconds=5)


def _vit_search():
    # All weights are 0, so the outputs are 0, and y > 0 is wrong.
    model = _build_torch_vit(16, 1).double().eval()
    for weights in model.parameters():
        weights.data.zero_()
    box = np.zeros(3072)
    return vit_bounds.Search(model).prove(box, box, np.eye(10)[:1], np.zeros(1), seconds=5)


def _plain_graph():
    layer = nn.Linear(1, 1, dtype=torch.float64)
    layer.weight.data[:], layer.bias.data[:] = 1.0, 0.0
    return lower_graph(torch.fx.symbolic_trace(nn.Sequential(layer, nn.ReLU())).eval(), (1, 1))


def _graph_splits():
    unsafe = LinearSpec(np.array([[-1.0]]), np.array([-0.25]))
    return verify_regions(_plain_graph(), [Region(LB, UB, [unsafe])], 5.0).status[0].name == "UNSAT"


def _signs():
    unsafe = LinearSpec(np.array([[-1.0]]), np.array([-0.25]))
    return prove_by_signs(_plain_graph(), LB, UB, [unsafe], 5.0)


ENTRIES = {
    "verify_specification": _specification,
    "verify_bab_relu": _bab_relu,
    "verify_refine": lambda: _refine(verify_refine),
    "verify_refine_input_crown": lambda: _refine(verify_refine_input_crown),
    "verify_halfspace_group_safe": _crown,
    "conv_bounds.Search": lambda: _search(conv_bounds),
    "forward_bounds.ForwardSearch": _forward_search,
    "vit_bounds.Search": _vit_search,
    "graph_split.verify_regions": _graph_splits,
    "sign_regions.prove_by_signs": _signs,
}


@pytest.fixture
def flushed():
    """Tiny numbers are flushed to zero during the test, and not after it."""
    if not torch.set_flush_denormal(True):
        pytest.skip("this processor cannot flush tiny numbers to zero")
    try:
        yield
    finally:
        torch.set_flush_denormal(False)


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_unsafe_example_is_not_proved_in_the_normal_mode(entry):
    assert not ENTRIES[entry]()


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_direct_call_refuses_to_run_when_tiny_numbers_are_flushed(entry, flushed):
    with pytest.raises(N2VError, match="flush"):
        ENTRIES[entry]()


def test_the_nonlinear_check_refuses_to_run_when_tiny_numbers_are_flushed(flushed):
    """The mode is checked before the property is read."""
    with pytest.raises(N2VError, match="flush"):
        verify_nonlinear_reach([], None, {"assertions": []})
