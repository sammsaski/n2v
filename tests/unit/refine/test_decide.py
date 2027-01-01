"""The two searches of n2v.refine.decide: what a choice of half-spaces is, and what counts as a proof.

The network is y = |x| on [-1, 1].
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v import HalfSpace, Star
from n2v.refine import decide

BOX = Star.from_bounds(np.array([[-1.0]]), np.array([[1.0]]))


def _absolute(offset=0.0):
    """y = |x| + offset"""
    net = nn.Sequential(nn.Linear(1, 2), nn.ReLU(), nn.Linear(2, 1)).double().eval()
    with torch.no_grad():
        net[0].weight[:], net[0].bias[:] = torch.tensor([[1.0], [-1.0]]), 0.0
        net[2].weight[:], net[2].bias[:] = torch.ones(1, 2), offset
    return net


def _at_least(limit):
    return HalfSpace(np.array([[-1.0]]), np.array([-limit]))


def _at_most(limit):
    return HalfSpace(np.array([[1.0]]), np.array([limit]))


both = pytest.mark.parametrize("search", [decide.split_inputs, decide.split_phases], ids=["inputs", "phases"])


@both
def test_a_half_space_with_two_rows_needs_both(search):
    """0.4 <= |x| <= 0.6 as one HalfSpace, and as one HalfSpace in each of two groups."""
    together = HalfSpace(np.array([[-1.0], [1.0]]), np.array([-0.4, 0.6]))
    for groups in ([[together]], [[_at_least(0.4)], [_at_most(0.6)]]):
        outcome, x = search(_absolute(), BOX, groups, 20.0)
        assert outcome == "SAT" and 0.4 <= abs(x[0]) <= 0.6
    assert search(_absolute(), BOX, [[HalfSpace(np.array([[-1.0], [1.0]]), np.array([-0.6, 0.4]))]], 20.0)[0] == "UNSAT"


@both
@pytest.mark.parametrize("reached", range(4))
def test_every_choice_must_be_proved(search, reached):
    """Two groups with two HalfSpaces each. One of the four choices is reached."""
    first, second = [_at_least(1.1), _at_least(1.2)], [_at_most(2.0), _at_most(3.0)]
    assert search(_absolute(), BOX, [first, second], 20.0) == ("UNSAT", None)
    first[reached // 2], second[1 - reached % 2] = _at_least(0.5), _at_most(0.1)
    assert search(_absolute(), BOX, [first, second], 20.0)[0] == "SAT"


# |x| + 1 is never below 1, by less than the rounding allowance of any bound near 1.
OPEN = _at_most(np.nextafter(1.0, 0.0))


@pytest.mark.parametrize("open_one", range(5))
def test_a_batch_without_an_answer_is_no_proof(monkeypatch, open_one):
    """Five conditions in batches of two."""
    monkeypatch.setattr(decide, "CHOICES", 2)
    group = [_at_least(2.1) for _ in range(5)]
    assert decide.split_inputs(_absolute(1.0), BOX, [group], 20.0) == ("UNSAT", None)
    group[open_one] = OPEN
    assert decide.split_inputs(_absolute(1.0), BOX, [group], 0.3) == ("UNKNOWN", None)


def test_no_time_is_no_proof():
    assert decide.split_phases(_absolute(1.0), BOX, [[OPEN]], 0.0) == ("UNKNOWN", None)


def test_phase_splits_leave_many_choices_to_the_input_splits(monkeypatch):
    groups = [[_at_least(1.1), _at_least(1.2)], [_at_least(1.3), _at_least(1.4)]]
    assert decide.split_phases(_absolute(), BOX, groups, 20.0) == ("UNSAT", None)
    monkeypatch.setattr(decide, "CHOICES", 3)
    assert decide.split_phases(_absolute(), BOX, groups, 20.0) == ("UNKNOWN", None)
