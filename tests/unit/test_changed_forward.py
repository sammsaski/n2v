"""The searches that read the layers of a network refuse one that computes something else.

A forward of its own, or a hook, changes what a network computes and leaves its
layers as they are. Bounds made from the layers would be bounds of another network.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v.cbf import NetworkEnclosure
from n2v.errors import UnsupportedError
from n2v.nn import KAN, KANLinear
from n2v.nn.bab import verify_bab_relu
from n2v.nn.kan_crown import KANBounder
from n2v.sets import HalfSpace

NETWORKS = {'mlp': lambda: nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 1)).double().eval(),
            'relu': lambda: nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1)).double().eval(),
            'kan': lambda: KAN([2, 3, 1]).double().eval(),
            'nested': lambda: nn.Sequential(nn.Sequential(KANLinear(2, 3)), nn.Linear(3, 1)).double().eval()}
READERS = [pytest.param(NetworkEnclosure, name, id=f'enclosure-{name}') for name in NETWORKS]
READERS += [pytest.param(KANBounder, name, id=f'crown-{name}') for name in ('kan', 'nested')]



def _search(net):
    unsafe = HalfSpace(np.array([[1.0]]), np.array([-100.0]))
    assert verify_bab_relu(net, -np.ones(2), np.ones(2), unsafe, falsify_method=None).verdict == 'VERIFIED'


READERS.append(pytest.param(_search, 'relu', id='relu-search'))


def _negated(module, inputs, output):
    return -output


class _Negated(nn.Sequential):
    def forward(self, x):
        return -super().forward(x)


@pytest.mark.parametrize('read, name', READERS)
class TestRefused:
    def test_plain_network_is_read(self, read, name):
        read(NETWORKS[name]())

    @pytest.mark.parametrize('place', ['network', 'first layer', 'last layer'])
    def test_forward_hook(self, read, name, place):
        net = NETWORKS[name]()
        target = {'network': net, 'first layer': net[0], 'last layer': net[-1]}[place]
        target.register_forward_hook(_negated)
        with pytest.raises(UnsupportedError, match='hook'):
            read(net)

    def test_forward_pre_hook(self, read, name):
        net = NETWORKS[name]()
        net[-1].register_forward_pre_hook(lambda module, inputs: (2 * inputs[0],))
        with pytest.raises(UnsupportedError, match='hook'):
            read(net)

    def test_global_hook(self, read, name):
        net = NETWORKS[name]()
        handle = nn.modules.module.register_module_forward_hook(_negated)
        try:
            with pytest.raises(UnsupportedError, match='hook'):
                read(net)
        finally:
            handle.remove()

    def test_subclass_with_its_own_forward(self, read, name):
        with pytest.raises(NotImplementedError, match='own forward'):
            read(_Negated(*NETWORKS[name]()))

    def test_forward_on_the_instance(self, read, name):
        net = NETWORKS[name]()
        net.forward = lambda x: torch.zeros(len(x), 1)
        with pytest.raises(NotImplementedError, match='forward'):
            read(net)


def test_hook_of_a_backward_pass_does_not_matter():
    net = NETWORKS['mlp']()
    net[0].weight.register_hook(lambda grad: grad)
    box = np.full((1, 2), 0.1)
    NetworkEnclosure(net).bounds(-box, box)
