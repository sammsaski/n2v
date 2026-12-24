"""KANLinear reachability through the n2v dispatcher."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from n2v import NeuralNetwork, ReachConfig, UnsupportedError
from n2v.nn import KANLinear
from n2v.nn.layer_ops.dispatcher import reach_layer
from n2v.reachability.rule import RuleOptions
from n2v.sets import Box, Star, Zono
from tests.fixtures.kan.helpers import forward, random_kan, sample_box


def hull(stars):
    r = [s.bounds() for s in stars]
    return (np.min([a.ravel() for a, _ in r], axis=0),
            np.max([b.ravel() for _, b in r], axis=0))


def pwl(widths, **kw):
    return random_kan(widths, spline_order=1, use_base=False, **kw)


LB, UB = np.array([-0.9, -0.4]), np.array([0.6, 0.8])


class TestExact:
    def test_hull_is_the_true_range(self):
        """Degree 1 without a base branch: the star union *is* the image."""
        net = pwl([2, 3], seed=3)
        lo, hi = hull(reach_layer(net[0], [Star.from_bounds(LB, UB)], "exact"))
        # a piecewise-affine separable sum attains its extrema on the grid
        grid = net[0].grid.numpy()
        axes = [np.unique(np.concatenate([[LB[p], UB[p]], grid[p][
            (grid[p] > LB[p]) & (grid[p] < UB[p])]])) for p in range(2)]
        pts = np.stack(np.meshgrid(*axes), -1).reshape(-1, 2)
        y = forward(net, pts)
        np.testing.assert_allclose(lo, y.min(0), atol=1e-6)
        np.testing.assert_allclose(hi, y.max(0), atol=1e-6)

    def test_adds_no_predicate_variables(self):
        stars = reach_layer(pwl([2, 3])[0], [Star.from_bounds(LB, UB)], "exact")
        assert {s.num_generators for s in stars} == {2}

    @pytest.mark.parametrize("n_out", [1, 4, 16])
    def test_star_count_does_not_depend_on_output_width(self, n_out):
        """Shared branching: all edges leaving x_p split at the same knots."""
        stars = reach_layer(pwl([2, n_out])[0], [Star.from_bounds(LB, UB)], "exact")
        # knots at -2,-1.5,...,2 give pieces met by [-0.9,0.6] and [-0.4,0.8]
        assert len(stars) == 4 * 3

    def test_single_cell_gives_one_star(self):
        stars = reach_layer(pwl([2, 3])[0], [
            Star.from_bounds([0.1, 0.1], [0.4, 0.4])], "exact")
        assert len(stars) == 1 and stars[0].num_generators == 2

    def test_cap_raises_instead_of_losing_exactness(self):
        with pytest.raises(RuntimeError, match="kan_max_stars"):
            reach_layer(pwl([2, 3])[0], [Star.from_bounds(LB, UB)], "exact",
                        options=RuleOptions(kan_max_stars=2))

    def test_box_beyond_the_grid_reaches_the_zero_tail(self):
        layer = pwl([1, 1], seed=5)[0]
        lo, hi = hull(reach_layer(layer, [Star.from_bounds([2.5], [9.0])], "exact"))
        np.testing.assert_allclose([lo[0], hi[0]], 0.0, atol=1e-12)

    def test_point_input(self):
        net = pwl([2, 3])
        x = np.array([0.3, -0.2])
        lo, hi = hull(reach_layer(net[0], [Star.from_bounds(x, x)], "exact"))
        np.testing.assert_allclose(lo, forward(net, x)[0], atol=1e-7)
        np.testing.assert_allclose(hi, forward(net, x)[0], atol=1e-7)

    def test_a_smooth_layer_has_no_exact_image(self):
        """As for Sigmoid: refused, with the way out in the message."""
        net = random_kan([2, 2])
        with pytest.raises(UnsupportedError, match="'KANLinear': 'approx'"):
            reach_layer(net[0], [Star.from_bounds(LB, UB)], "exact")
        out = NeuralNetwork(net).reach(Star.from_bounds(LB, UB), method="exact",
                                       layer_methods={"KANLinear": "approx"})
        assert len(out) == 1

    @pytest.mark.parametrize("lo,hi", [([-0.5, 0.0], [0.5, 0.5]), ([0.0, -1.0], [0.1, -0.5])])
    def test_a_range_that_ends_at_a_knot_adds_no_star(self, lo, hi):
        """The knots lie at the multiples of 0.5. Bounds are rounded outward,
        and those of a deeper layer come from LPs with a safety margin."""
        cells = [max(1, round((b - a) / 0.5)) for a, b in zip(lo, hi)]
        layer, star = pwl([2, 3])[0], Star.from_bounds(lo, hi)
        assert len(reach_layer(layer, [star], "exact")) == np.prod(cells)
        cut = star.intersect_half_space(np.array([[1.0, 1.0]]), np.array([[1e3]]))
        turned = star.affine_map(np.array([[0.6, -0.8], [0.8, 0.6]])).affine_map(
            np.array([[0.6, 0.8], [-0.8, 0.6]]))
        for same in (cut, turned):
            assert len(reach_layer(layer, [same], "exact")) == np.prod(cells)

    def test_an_overhang_behind_a_knot_is_still_covered(self):
        """A range that passes a knot by less than the margin of an LP."""
        layer = pwl([1, 2], seed=3)[0]
        for over in (1e-9, 1e-7, 4e-7):
            star, = reach_layer(layer, [Star.from_bounds([0.1], [0.5 + over])], "exact")
            y = forward(nn.Sequential(layer), np.array([[0.5 + over]]))[0]
            assert bool(star.contains(y))


class TestApprox:
    def test_one_star_out(self):
        out = reach_layer(random_kan([2, 3])[0], [Star.from_bounds(LB, UB)], "approx")
        assert len(out) == 1
        pytest.assert_star_valid(out[0])

    def test_one_layer_hull_needs_no_split(self):
        """One layer is separable, so per-edge ranges already add up exactly."""
        layer, star = random_kan([2, 2], seed=4)[0], Star.from_bounds(LB, UB)
        a = hull(reach_layer(layer, [star], "approx"))
        s = hull(reach_layer(layer, [star], "approx", options=RuleOptions(kan_split=True)))
        np.testing.assert_allclose(a, s, atol=1e-3)

    def test_split_is_tighter_through_two_layers(self):
        net, star = random_kan([2, 3, 1], seed=4), Star.from_bounds(LB, UB)
        lo_a, hi_a = hull(NeuralNetwork(net).reach(star, method="approx"))
        lo_s, hi_s = hull(NeuralNetwork(net).reach(star, method="approx", kan_split=True))
        assert np.sum(hi_s - lo_s) < 0.99 * np.sum(hi_a - lo_a)

    def test_split_cap_falls_back_to_relaxation(self):
        out = reach_layer(random_kan([3, 2])[0], [Star.from_bounds([-1] * 3, [1] * 3)],
                          "approx", options=RuleOptions(kan_split=True, kan_max_stars=5))
        assert 1 <= len(out) < 6 ** 3

    def test_tighten_never_loosens(self):
        net, star = random_kan([2, 3, 2], seed=7), Star.from_bounds(LB, UB)
        on = hull(NeuralNetwork(net).reach(star, method="approx", kan_tighten=True))
        off = hull(NeuralNetwork(net).reach(star, method="approx", kan_tighten=False))
        assert np.all(on[0] >= off[0] - 1e-6) and np.all(on[1] <= off[1] + 1e-6)

    def test_untightened_star_has_one_variable_per_output(self):
        out = reach_layer(random_kan([2, 3])[0], [Star.from_bounds(LB, UB)],
                          "approx", options=RuleOptions(kan_tighten=False))
        assert out[0].num_generators == 2 + 3

    def test_piecewise_affine_in_one_cell_is_exact(self):
        out = reach_layer(pwl([2, 3])[0], [Star.from_bounds([0.1, 0.1], [0.4, 0.4])],
                          "approx")
        assert out[0].num_generators == 2


class TestOtherSets:
    def test_box_is_tight_for_one_layer(self):
        """A single KAN layer is separable, so per-edge ranges add up exactly."""
        net = random_kan([2, 3], seed=6)
        out = reach_layer(net[0], [Box(LB, UB)], "approx")[0]
        axes = [np.linspace(LB[p], UB[p], 4001) for p in range(2)]
        per_edge = [forward(net, np.stack([axes[0], np.full(4001, LB[1])], 1)),
                    forward(net, np.stack([np.full(4001, LB[0]), axes[1]], 1))]
        base = forward(net, LB)[0]
        lo = per_edge[0].min(0) + per_edge[1].min(0) - base
        hi = per_edge[0].max(0) + per_edge[1].max(0) - base
        np.testing.assert_allclose(out.lb.ravel(), lo, atol=5e-3)
        np.testing.assert_allclose(out.ub.ravel(), hi, atol=5e-3)
        assert np.all(out.lb.ravel() <= lo) and np.all(out.ub.ravel() >= hi)

    def test_zono_keeps_type(self):
        out = reach_layer(random_kan([2, 3])[0], [Zono.from_bounds(LB, UB)], "approx")
        assert len(out) == 1 and isinstance(out[0], Zono) and out[0].dim == 3


class TestThroughNeuralNetwork:
    def test_config_object(self):
        net, star = NeuralNetwork(random_kan([2, 2, 1])), Star.from_bounds(LB, UB)
        a = hull(net.reach(star, method="approx", kan_split=True, kan_max_stars=64))
        b = hull(net.reach(star, config=ReachConfig(
            method="approx", kan_split=True, kan_max_stars=64), method="approx"))
        np.testing.assert_allclose(a, b)

    @pytest.mark.parametrize("bad", [dict(kan_max_stars=0), dict(kan_split="yes")])
    def test_config_is_validated(self, bad):
        with pytest.raises(ValueError):
            ReachConfig(method="approx", **bad)

    def test_mixed_network(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), KANLinear(3, 2)).double()
        out = NeuralNetwork(model).reach(Star.from_bounds(LB, UB), method="approx")
        lo, hi = hull(out)
        y = forward(model, sample_box(LB, UB, 500))
        assert np.all(y >= lo - 1e-6) and np.all(y <= hi + 1e-6)

    @pytest.mark.parametrize("pre", ["interval", "zonotope"])
    def test_precomputed_bounds(self, pre):
        net = random_kan([2, 3, 2], seed=8)
        lo, hi = hull(NeuralNetwork(net).reach(Star.from_bounds(LB, UB),
                                               method="approx", bounds_prepass=pre))
        y = forward(net, sample_box(LB, UB, 500))
        assert np.all(y >= lo - 1e-6) and np.all(y <= hi + 1e-6)

    def test_float32_model(self):
        """float32 weights are verified as the float64 function they define."""
        net = random_kan([2, 2]).float()
        lo, hi = hull(NeuralNetwork(net).reach(Star.from_bounds(LB, UB), method="approx"))
        y = forward(net.double(), sample_box(LB, UB, 300))
        assert np.all(y >= lo - 1e-6) and np.all(y <= hi + 1e-6)


def test_reject_underflow_in_quadratic_piece():
    layer = KANLinear(1, 1, 1, 2, False).double()
    length = 2.**560
    layer.grid[:] = torch.arange(6, dtype=torch.double) * length
    layer.spline_weight.data[:] = torch.tensor([1., 0., 0.])
    # B_0(length) = 1/2, but its quadratic coefficient rounds to zero.
    with pytest.raises(ValueError, match="coefficient"):
        reach_layer(layer, [Box([0], [length])], "approx")
