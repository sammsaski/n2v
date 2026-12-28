"""The runner uses more stages when there is a graphics card. The tests here
name the stages they expect, so each starts as on a computer without a card.
A test about the stages of a card sets that itself."""

import pytest
import torch


@pytest.fixture(autouse=True)
def without_a_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
