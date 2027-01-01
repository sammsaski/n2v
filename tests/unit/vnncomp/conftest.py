"""The runner uses more stages when there is a graphics card. The tests here
name the stages they expect, so each starts as on a computer without a card.
A test about the stages of a card sets that itself."""

import os

import pytest
import torch

# The competition runs on Linux. The runner needs its timers, its memory figures and fork.
collect_ignore_glob = ["test_*.py"] if os.name == "nt" else []


@pytest.fixture(autouse=True)
def without_a_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
