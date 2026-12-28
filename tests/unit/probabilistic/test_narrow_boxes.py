"""The draws of the probabilistic methods are uniform on the box, rounded to the type the model computes in.

On a box that holds few numbers of that type, rounding moves the draws to a few
points, and a certificate would say little about the box that was asked for, so
such a box is refused. On every other box the draws are not moved in any other
way: moving them back into the box would hide violations that the rounding of the
model causes.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v.probabilistic import (ClopperPearsonConfig, clopper_pearson_reach, clopper_pearson_upper,
                               clopper_pearson_verify, conformal_reach, scenario_reach, scenario_upper,
                               scenario_verify)
from n2v.probabilistic._draws import MIN_NUMBERS_PER_SIDE, check_width, draw_uniform
from n2v.probabilistic.flow.reach import FlowReachConfig, flow_reach
from n2v.sets import Box, HalfSpace

# the boxes of the review of sammsaski/n2v#99, with the unsafe region x <= threshold
NARROW = [(0.1, 0.1 + 1e-9, 0.1 + 0.999e-9, 0.999),
          (1000.1, 1000.1 + 2e-5, 1000.1 + 1.9e-5, 0.95),
          (1000.1, 1000.1 + 1e-4, 1000.1 + 0.9e-5, 0.09)]
METHODS = {
    'verify': lambda model, box, **kw: clopper_pearson_verify(model, box, _below(0.0), **kw),
    'reach': clopper_pearson_reach,
    'scenario': scenario_reach,
    'conformal': lambda model, box, **kw: conformal_reach(model, box, m=200, epsilon=0.05, **kw),
}


def _box(lb, ub):
    return Box(np.atleast_1d(np.asarray(lb, float)), np.atleast_1d(np.asarray(ub, float)))


def _below(threshold):
    return HalfSpace(np.array([[1.0]]), np.array([[threshold]]))


def _assert_rate(result, rate, n, tol, beta=1e-6, bound=clopper_pearson_upper):
    """The bound of the result is the one for a share of violating draws within `tol` of `rate`."""
    low, high = (bound(int(np.clip(share * n, 0, n)), n, beta) for share in (rate - tol, rate + tol))
    assert result.n_samples_used == n and low <= result.epsilon_total <= high


def _identity(x):
    return x


class TestDraws:
    @pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
    @pytest.mark.parametrize('lb, ub', [(0.01, 0.3), (-0.7, -0.01), (0.0, 1e-3), (-1e-3, 1.0), (0.3, 9.9)])
    def test_draws_are_rounded_uniform_numbers(self, dtype, lb, ub):
        x = draw_uniform(_box(lb, ub), 200_000, np.random.default_rng(0), dtype)
        exact = np.random.default_rng(0).uniform(lb, ub, (200_000, 1))
        assert x.dtype == dtype and np.array_equal(x, exact.astype(dtype))

    @pytest.mark.parametrize('dtype', [np.float32, np.float64])
    def test_smallest_box_that_is_taken_is_covered_evenly(self, dtype):
        lb = 0.7
        box = _box(lb, lb + (MIN_NUMBERS_PER_SIDE + 1) * float(np.spacing(dtype(lb))))
        x = draw_uniform(box, 100_000, np.random.default_rng(0), dtype).astype(np.float64)
        width = float(box.ub.item() - box.lb.item())
        shares = np.histogram(x, bins=10, range=(box.lb.item(), box.ub.item()))[0] / x.size
        assert np.all(np.abs(shares - 0.1) < 0.01) and np.ptp(x) > 0.99 * width

    def test_a_side_that_is_a_point_is_taken(self):
        x = draw_uniform(_box([0.1, 0.0], [0.1, 1.0]), 100, np.random.default_rng(0), np.float32)
        assert np.all(x[:, 0] == np.float32(0.1)) and np.unique(x[:, 1]).size > 90

    @pytest.mark.parametrize('lb, ub, _, __', NARROW)
    def test_refusal_names_the_side_and_the_way_out(self, lb, ub, _, __):
        with pytest.raises(ValueError, match=r"side 1 .*float32.*double\(\).*float64"):
            check_width(_box([0.0, lb], [1.0, ub]), np.float32)

    def test_float64_has_its_own_limit(self):
        with pytest.raises(ValueError, match='float64'):
            check_width(_box(1000.1, 1000.1 + 1e-12), np.float64)

    @pytest.mark.parametrize('lb, ub, dtype', [
        (0.0, np.inf, np.float32), (-np.inf, 0.0, np.float64), (0.0, 1e39, np.float32),
        (-1e308, 1e308, np.float64)])
    def test_a_box_without_a_uniform_draw_is_refused_for_what_it_is(self, lb, ub, dtype):
        """An infinite or overflowing side is not too narrow (review of sammsaski/n2v#99)."""
        with pytest.raises(ValueError, match='side 1 .*no uniform') as error:
            check_width(_box([0.0, lb], [1.0, ub]), dtype)
        assert 'narrow' not in str(error.value) and 'nan' not in str(error.value)


def _box_that_rounding_leaves():
    """300 sides of 1024 float32 numbers. A uniform input is rounded below its
    lower end with probability 1/4096 on each side, 7.06 percent over all sides."""
    spacing = float(np.spacing(np.float32(1)))
    lb = np.full(300, 1 + spacing / 4)
    return Box(lb, lb + 1024 * spacing), lb, 1 - (1 - 1 / 4096) ** 300


class TestRoundingIsNotHidden:
    """The example of the review of sammsaski/n2v#99."""

    def test_verify_counts_the_violations(self):
        box, lb, rate = _box_that_rounding_leaves()
        cert = clopper_pearson_verify(_identity, box, lambda y: (y.astype(np.float64) < lb).any(axis=1),
                                      n_samples=20_000, seed=0)
        _assert_rate(cert, rate, 20_000, 0.01)
        assert cert.epsilon_total >= rate

    def test_a_draw_outside_the_box_counts_but_is_no_counterexample(self):
        """Every violation here is an input that rounding moved out of the box."""
        box, lb, _ = _box_that_rounding_leaves()
        cert = clopper_pearson_verify(_identity, box, lambda y: (y.astype(np.float64) < lb).any(axis=1),
                                      tau=0.5, seed=0)
        assert cert.verdict == 'UNKNOWN' and cert.counterexample_x is None
        assert cert.epsilon_total > clopper_pearson_upper(0, 1000, 1e-6)

    def test_scenario_methods_count_them_too(self):
        box, lb, rate = _box_that_rounding_leaves()

        def low(x):                                   # 1 when an input lies below its lower end
            return (x.astype(np.float64) < lb).any(axis=1, keepdims=True).astype(np.float32)

        cert = scenario_verify(low, box, lambda y: y[:, 0] > 0, n_samples=20_000, seed=0)
        _assert_rate(cert, rate, 20_000, 0.01, bound=scenario_upper)
        assert cert.epsilon_total >= rate and cert.verdict == 'UNKNOWN'
        assert scenario_reach(low, box, n_samples=1000, seed=0).ub.item() == 1

    @pytest.mark.parametrize('method', ['conformal', 'flow'])
    def test_calibration_inputs_are_not_moved(self, method):
        box, lb, rate = _box_that_rounding_leaves()
        seen = []

        def model(x):
            seen.append(np.asarray(x, dtype=np.float64))
            return np.asarray(x)[:, :2]

        if method == 'conformal':
            conformal_reach(model, box, m=20_000, training_samples=100, surrogate='naive', seed=0,
                            batch_size=20_000)
        else:
            flow_reach(model, box, FlowReachConfig(
                epsilon=0.1, n_train=64, m=20_000, flow_epochs=1, flow_config='base', flow_coupling='none',
                flow_use_ema=False, infer_steps=2, infer_solver='euler', seed=0))
        x = np.unique(np.concatenate(seen), axis=0)       # the flow method repeats inputs to fill a batch
        assert np.mean((x < lb).any(axis=1)) == pytest.approx(rate, abs=0.01)


class TestMethods:
    @pytest.mark.parametrize('model', [_identity, nn.Identity().eval()], ids=['callable', 'module'])
    @pytest.mark.parametrize('method', METHODS)
    @pytest.mark.parametrize('lb, ub, _, __', NARROW)
    def test_narrow_boxes_are_refused_in_float32(self, method, model, lb, ub, _, __):
        with pytest.raises(ValueError, match='float32'):
            METHODS[method](model, _box(lb, ub))

    @pytest.mark.parametrize('lb, ub', [row[:2] for row in NARROW])
    def test_flow_matching_refuses_them_too(self, lb, ub):
        for model in (nn.Identity().eval(), nn.Linear(1, 1).double().eval()):
            with pytest.raises(ValueError, match='flow-matching method always draws in float32') as error:
                flow_reach(model, _box(lb, ub))
            assert 'double()' not in str(error.value) and "dtype='float64'" not in str(error.value)

    @pytest.mark.parametrize('lb, ub, threshold, rate', NARROW)
    def test_float64_certifies_the_true_rate(self, lb, ub, threshold, rate):
        cert = clopper_pearson_verify(_identity, _box(lb, ub), _below(threshold),
                                      n_samples=100_000, seed=0, dtype='float64')
        _assert_rate(cert, rate, 100_000, 0.005)
        assert cert.epsilon_total >= rate

    @pytest.mark.parametrize('method', ['reach', 'scenario', 'conformal'])
    def test_float64_set_holds_the_share_it_claims(self, method):
        lb, ub = NARROW[0][:2]
        pbox = METHODS[method](_identity, _box(lb, ub), seed=0, dtype='float64')
        x = np.random.default_rng(1).uniform(lb, ub, 100_000)
        assert np.mean((x >= pbox.lb.item()) & (x <= pbox.ub.item())) >= pbox.coverage

    def test_callable_receives_the_chosen_type(self):
        seen = set()

        def model(x):
            seen.add(x.dtype)
            return x

        for dtype in (None, 'float32', np.float64):
            for method in METHODS.values():
                method(model, _box(0, 1), dtype=dtype)
        assert seen == {np.dtype('float32'), np.dtype('float64')}

    @pytest.mark.parametrize('method', METHODS)
    def test_double_module_runs_in_its_own_type(self, method):
        net = nn.Linear(1, 1).double().eval()
        METHODS[method](net, _box(0.1, 0.1 + 1e-9))

    @pytest.mark.parametrize('method', METHODS)
    def test_dtype_does_not_apply_to_a_module(self, method):
        with pytest.raises(ValueError, match=r"model\.double\(\)"):
            METHODS[method](nn.Identity().eval(), _box(0, 1), dtype='float64')

    def test_dtype_must_be_a_floating_type(self):
        with pytest.raises(ValueError, match='dtype'):
            ClopperPearsonConfig(dtype='int32')

    def test_counterexample_is_an_input_that_violates(self):
        box = _box(0.7 - 2 / 255, 0.7 + 2 / 255)
        for edge in (HalfSpace(np.array([[1.0]]), box.lb + 1e-7), HalfSpace(np.array([[-1.0]]), -box.ub + 1e-7)):
            cert = clopper_pearson_verify(_identity, box, edge, n_samples=2_000_000, batch_size=10 ** 6, seed=0)
            assert cert.verdict == 'SAT'
            x = float(cert.counterexample_x[0])
            assert edge.contains(np.array([[x]])) and box.lb.item() <= x <= box.ub.item()

    def test_counterexample_of_a_sampler_is_the_input_the_model_saw(self):
        cert = clopper_pearson_verify(nn.Identity().eval(), lambda n, rng: rng.uniform(0, 1, (n, 1)),
                                      _below(0.5), seed=0)
        assert cert.counterexample_x.dtype == np.float32

    def test_n2v_reach_refuses_them(self):
        for method in ('conformal', 'clopper_pearson', 'scenario'):
            with pytest.raises(ValueError, match='float32'):
                n2v.reach(nn.Identity().eval(), _box(0.1, 0.1 + 1e-9), method=method)
