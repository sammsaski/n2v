"""Rows that repeat are multiplied once. The product stays that of all rows."""

import pytest
import torch

from n2v.refine import graph

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def every_product_counts(monkeypatch):
    monkeypatch.setattr(graph, "_REPEATS", 0)


def _rows(count, kinds, width, device, seed=0):
    generator = torch.Generator().manual_seed(seed)
    base = torch.randn(kinds, width, generator=generator, dtype=torch.float64)
    base[0] = 0.0
    return (base[torch.randint(kinds, (count,), generator=generator)].to(device),
            torch.randn(width, 7, generator=generator, dtype=torch.float64).to(device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("count,kinds", [(1, 1), (2, 1), (60, 1), (60, 5), (60, 60), (50_000, 9)])
def test_the_product_is_that_of_all_rows(device, count, kinds):
    rows, matrix = _rows(count, kinds, 11, device)
    slack = 1e-14 * (rows.abs() @ matrix.abs())
    assert ((graph._times(rows, matrix) - rows @ matrix).abs() <= slack).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("at_once", [1, 7, 2**14])
def test_rows_with_the_same_key_are_not_taken_for_equal(monkeypatch, device, at_once):
    monkeypatch.setattr(graph, "_weights", lambda count, dtype, device: torch.zeros(count, dtype=dtype, device=device))
    monkeypatch.setattr(graph, "_AT_ONCE", at_once)
    rows, matrix = _rows(60, 5, 11, device)
    assert torch.equal(graph._times(rows, matrix), rows @ matrix)
    rows[1:] = rows[0]
    rows[-1, -1] += 1e-9                        # only the last entry of the last row is another number
    assert torch.equal(graph._times(rows, matrix), rows @ matrix)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_what_is_not_finite_stays_so(device, value):
    rows, matrix = _rows(60, 5, 11, device)
    rows[3, 2] = value
    assert not torch.isfinite(graph._times(rows, matrix)[3]).any()
    assert torch.equal(torch.isfinite(graph._times(rows, matrix)), torch.isfinite(rows @ matrix))


def test_a_repeated_row_is_multiplied_once():
    rows, matrix = _rows(60, 5, 11, "cpu")
    calls, plain = [], torch.Tensor.__matmul__

    def matmul(a, b):
        if b.dim() == 2:
            calls.append(len(a))
        return plain(a, b)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "__matmul__", matmul)
        graph._times(rows, matrix)
    assert calls == [5]
