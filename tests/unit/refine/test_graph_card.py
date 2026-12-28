"""The bounds and splits over operation graphs on a graphics card.

The tests of `test_graph_bounds` that compare with exact values and with many
points run here once more. The network computes on the card, and the numbers
come back for the comparison."""

import numpy as np
import pytest
import torch

from n2v.refine import graph_bounds, graph_split
from n2v.refine.graph_bounds import GraphBatch, _by_squares

from . import test_graph_bounds as base

card = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
# PyTorch says once that its kernels fuse a product and a sum. That is one rounding in place of two.
pytestmark = pytest.mark.filterwarnings("ignore:TRITON_DEFAULT_FP_FUSION")


class CardBatch:
    """`GraphBatch` on the card, with its results on the processor."""

    def __init__(self, net, lb, ub, vary=None, tighten=False):
        self.batch = GraphBatch(net.on("cuda"), lb, ub, vary, tighten)
        assert self.batch.lo[-1].is_cuda
        for name in ("c", "lo", "hi", "size"):
            setattr(self, name, [x.cpu() for x in getattr(self.batch, name)])

    def outputs(self, rows, g):
        return tuple(x.cpu() for x in self.batch.outputs(rows.cuda(), g.cuda()))


@pytest.fixture
def on_card(monkeypatch):
    monkeypatch.setattr(base, "GraphBatch", CardBatch)
    monkeypatch.setattr(base, "verify_regions",
                        lambda net, *a, **k: graph_split.verify_regions(net.on("cuda"), *a, **k))
    monkeypatch.setattr(base, "_least_quadratic", lambda Q: graph_bounds._least_quadratic(Q.cuda()).cpu())


@card
@pytest.mark.parametrize("tighten", [False, True])
@pytest.mark.parametrize("width", [1.0, 1e-3])
@pytest.mark.parametrize("build", base.BUILDERS)
def test_values_stay_inside_the_bounds(tmp_path, on_card, build, width, tighten):
    base.test_values_stay_inside_the_bounds(tmp_path, build, width, tighten)


@card
@pytest.mark.parametrize("tighten", [False, True])
def test_exact_values_of_points_stay_inside(on_card, tighten):
    base.test_exact_values_of_points_stay_inside(tighten)


@card
@pytest.mark.parametrize("name", [
    "test_least_quadratic_is_below_every_value", "test_exact_values_through_sparse_maps_and_convolutions",
    "test_sums_that_cancel_keep_their_rounding_error"])
def test_as_on_the_processor(on_card, name):
    getattr(base, name)()


@card
@pytest.mark.parametrize("build", base.BUILDERS)
def test_false_properties_are_never_proved_and_clear_ones_are(tmp_path, on_card, build):
    base.test_false_properties_are_never_proved_and_clear_ones_are(tmp_path, build)


@card
@pytest.mark.parametrize("name", [
    "test_each_region_keeps_its_own_unsafe_sets", "test_a_definite_form_loses_nothing_below",
    "test_a_box_that_cannot_be_halved_is_no_proof", "test_a_time_limit_of_zero_and_open_ends_prove_nothing"])
def test_regions_on_the_card(tmp_path, on_card, name):
    getattr(base, name)(tmp_path)


def test_squares_bound_the_least_eigenvalue():
    rng = np.random.default_rng(0)
    for k in (1, 2, 6, 12):
        A = rng.normal(size=(300, k, k)) * 10.0 ** rng.integers(-6, 6, (300, 1, 1))
        S = np.concatenate([A + A.transpose(0, 2, 1), A @ A.transpose(0, 2, 1), -A @ A.transpose(0, 2, 1)])
        S = np.concatenate([S, (A[:, :, :1] @ A[:, :, :1].transpose(0, 2, 1))])            # of rank one
        true, size = np.linalg.eigvalsh(S)[:, 0], np.abs(S).sum((1, 2))
        low = _by_squares(torch.as_tensor(S)).numpy()
        assert (low <= true + 1e-12 * size).all() and (low >= true - 1e-3 * size).all()


def test_a_network_moves_with_all_its_tensors(tmp_path):
    graph, _ = base.lowered(tmp_path, base.BUILDERS[0], 0)
    there = graph.on("meta")
    assert there.device.type == "meta" and graph.device.type == "cpu"
    assert all(x.device.type == "meta" for op in there.ops for x in (op.b, op.b_size) if x is not None)
    maps = [x for op in there.ops for m in op.maps for x in vars(m).values() if torch.is_tensor(x)]
    assert maps and all(x.device.type == "meta" for x in maps)
