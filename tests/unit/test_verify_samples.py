"""API tests of `n2v.verify_samples`: one property per random draw.

The network of most tests is y = relu(x0) + relu(x1), so that on inputs above
0 the output is y = x0 + x1 and every answer is known by hand.
"""

import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn

import n2v
from n2v import _budget
from n2v._budget import TimeIsUp, check_time
from n2v.sets import HalfSpace
from n2v.specs import Spec

RADIUS = 0.1


def _layer(weight, bias, dtype=torch.float64):
    layer = nn.Linear(len(weight[0]), len(weight)).to(dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(weight, dtype=dtype))
        layer.bias.copy_(torch.tensor(bias, dtype=dtype))
    return layer


def _sum_of_relus():
    return nn.Sequential(_layer([[1., 0.], [0., 1.]], [0., 0.]), nn.ReLU(), _layer([[1., 1.]], [0.])).eval()


def _at_least(threshold):
    return HalfSpace([[-1.0]], [-float(threshold)])


def _around(x, unsafe):
    return Spec.from_box(x - RADIUS, x + RADIUS, unsafe)


def test_every_draw_gets_the_verdict_of_its_own_property():
    net, draws = _sum_of_relus(), np.random.default_rng(1).uniform(0.2, 1.0, (40, 2))
    result = n2v.verify_samples(draws, lambda x: (net, _around(x, _at_least(1.5))), beta=0.01)
    broken = draws.sum(axis=1) + 2 * RADIUS >= 1.5
    assert [d.verdict for d in result.draws] == ['SAT' if b else 'UNSAT' for b in broken]
    assert 0 < broken.sum() < 40
    assert (result.n_samples, result.n_broken, result.n_proved) == (40, broken.sum(), 40 - broken.sum())
    found = result.draws[int(np.argmax(broken))].result.counterexample
    assert np.all(np.abs(found.x - draws[np.argmax(broken)]) <= RADIUS) and found.y[0] >= 1.5


def test_a_draw_without_an_answer_stays_in_the_count():
    """A property that cannot be built, a layer without a rule, and an open proof."""
    class NoRule(nn.Module):
        def forward(self, x):
            return torch.fft.fft(x).real

    def case(x):
        if x[0] < 1:
            raise RuntimeError("no such text")
        if x[0] < 2:
            return NoRule().double().eval(), Spec.from_box(x, x + 0.1, HalfSpace([[1., 0.]], [-1e9]))
        if x[0] < 3:        # y = relu(x0) - relu(x0) = 0, which the relaxation of two neurons does not see
            loose = nn.Sequential(_layer([[1., 0.], [1.001, 0.]], [-2.5, -2.5025]), nn.ReLU(),
                                  _layer([[1.001, -1.]], [0.]))
            return loose.eval(), Spec.from_box([2., 0.], [3., 0.], _at_least(0.01))
        return _sum_of_relus(), Spec.from_box(x, x + 0.1, _at_least(100))

    draws = np.array([[0.5, 0.5], [1.5, 0.5], [2.5, 0.5], [3.5, 0.5], [3.6, 0.5]])
    with pytest.warns(UserWarning, match="1 of 5 draws ended with an error"):
        result = n2v.verify_samples(draws, case)
    assert [d.verdict for d in result.draws] == ['UNKNOWN'] * 3 + ['UNSAT'] * 2
    assert (result.n_samples, result.n_proved, result.n_broken, result.n_open) == (5, 2, 0, 3)
    assert "no such text" in result.draws[0].note and result.draws[0].result is None
    assert "no such text" in str(result)


def test_a_counterexample_that_only_rounding_makes_does_not_count():
    """In float32, (x + 1e8) - 1e8 is 0 for every x in [0.2, 0.4]. The network itself returns x."""
    net = nn.Sequential(_layer([[1.]], [1e8], torch.float32), _layer([[1.]], [-1e8], torch.float32)).eval()
    spec = Spec.from_box([0.2], [0.4], HalfSpace([[1.0]], [0.1]))       # unsafe: y <= 0.1
    assert n2v.verify(net, spec, methods='falsify').verdict == 'SAT'
    result = n2v.verify_samples([0], lambda _: (net, spec))
    assert (result.n_broken, result.n_proved, result.n_open) == (0, 0, 1)
    assert result.draws[0].result.verdict == 'SAT' and "exact" in result.draws[0].note


@pytest.mark.parametrize("unsafe", [
    HalfSpace([[-1., 0.], [0., 1.]], [0., 0.1]),
    HalfSpace([[0., 1.], [-1., 0.]], [0.1, 0.]),
    [{'Hg': HalfSpace([[-1., 0.]], [0.])}, {'Hg': HalfSpace([[0., 1.]], [0.1])}],
    [{'Hg': HalfSpace([[0., 1.]], [0.1])}, {'Hg': HalfSpace([[-1., 0.]], [0.])}],
])
def test_every_part_of_the_unsafe_set_has_to_hold(unsafe):
    """Unsafe: y0 >= 0 and y1 <= 0.1. The first part holds for every input and the second one only by rounding."""
    net = nn.Sequential(_layer([[1.], [1.]], [0., 1e8], torch.float32),
                        _layer([[1., 0.], [0., 1.]], [0., -1e8], torch.float32)).eval()
    result = n2v.verify_samples([0], lambda _: (net, Spec.from_box([0.2], [0.4], unsafe)))
    assert result.draws[0].result.verdict == 'SAT' and result.n_open == 1


def test_a_property_read_from_a_file(tmp_path):
    """A strict comparison is kept as text next to its closed row."""
    path = tmp_path / "sum.vnnlib"
    path.write_text("""(vnnlib-version <2.0>)
(declare-network N (declare-input X real [2]) (declare-output Y real [1]))
(assert (and (>= X[0] 0.0) (<= X[0] 1.0) (>= X[1] 0.0) (<= X[1] 1.0)))
(assert (> Y[0] 1.5))
""")
    spec = Spec.from_vnnlib(n2v.load_vnnlib(str(path)))
    assert spec.assertions is not None
    assert n2v.verify_samples([0], lambda _: (_sum_of_relus(), spec)).n_broken == 1


@pytest.mark.parametrize("unsafe, verdict", [
    (HalfSpace([[-1.], [1.]], [-1., 1.5]), 'SAT'),                                                  # 1 <= y <= 1.5
    (HalfSpace([[-1.]], [-1.2], strict=[True]), 'SAT'),                                             # y > 1.2
    ([_at_least(9), _at_least(1)], 'SAT'),                                                          # y >= 9 or y >= 1
    # y >= 1 and (y <= 1.5 or y >= 9), then y >= 1 and (y <= 0.5 or y >= 9)
    ([{'Hg': _at_least(1)}, {'Hg': [HalfSpace([[1.]], [1.5]), _at_least(9)]}], 'SAT'),
    ([{'Hg': _at_least(1)}, {'Hg': [HalfSpace([[1.]], [0.5]), _at_least(9)]}], 'UNSAT'),
])
def test_unsafe_sets_of_every_shape(unsafe, verdict):
    net = _sum_of_relus()
    result = n2v.verify_samples([0], lambda _: (net, Spec.from_box([0.6, 0.6], [0.65, 0.65], unsafe)))
    assert result.draws[0].verdict == verdict


def test_the_number_of_draws_is_fixed_before_the_first_one():
    with pytest.raises(TypeError, match="sequence"):
        n2v.verify_samples((x for x in range(3)), lambda x: None)
    with pytest.raises(ValueError, match="draw"):
        n2v.verify_samples([], lambda x: None)


@pytest.mark.parametrize("options, error", [
    (dict(methods='sampling'), "method"), (dict(methods=()), "methods"), (dict(beta=2.0), "beta")])
def test_wrong_options_are_refused_before_the_first_draw(options, error):
    def case(_):
        raise AssertionError("a draw was looked at")
    with pytest.raises(ValueError, match=error):
        n2v.verify_samples([0], case, **options)


def test_an_interruption_is_not_a_verdict():
    def case(_):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        n2v.verify_samples([0], case)


def test_the_time_limit_holds_for_each_draw_and_a_stopped_draw_is_open(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(_budget, "_clock", lambda: now[0])

    def case(x):
        now[0] += 4.0                   # two draws together take longer than one limit
        if x[0] > 0.6:
            now[0] += 10.0
            check_time()
        return net, _around(x, _at_least(100.0))

    net, draws = _sum_of_relus(), np.array([[0.7, 0.2], [0.3, 0.2], [0.8, 0.2], [0.4, 0.2], [0.5, 0.2]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # the end of the time is no error of the draw
        result = n2v.verify_samples(draws, case, methods="approx", beta=0.01, timeout=5.0)
    assert [draw.verdict for draw in result.draws] == ["UNKNOWN", "UNSAT", "UNKNOWN", "UNSAT", "UNSAT"]
    assert "time limit of 5 s" in result.draws[0].note and result.draws[1].result.verdict == "UNSAT"
    assert (result.n_samples, result.n_proved, result.n_broken) == (5, 3, 0)


def test_the_methods_share_the_time_of_a_draw(monkeypatch):
    """The first method uses up all that it gets. With all the time of the draw it would leave every draw open."""
    from n2v._api import verify as module
    now, real, given = [0.0], module._Linear.prove, []
    monkeypatch.setattr(_budget, "_clock", lambda: now[0])

    def slow(self, config):
        if config.method == "exact":
            given.append(check_time())
            now[0] += given[-1]
            check_time()
        return real(self, config)
    monkeypatch.setattr(module._Linear, "prove", slow)
    net = _sum_of_relus()
    result = n2v.verify_samples(np.array([[0.7, 0.2], [0.3, 0.2]]), lambda x: (net, _around(x, _at_least(100.0))),
                                methods=("exact", "approx"), beta=0.01, timeout=8.0)
    assert [draw.verdict for draw in result.draws] == ["UNSAT", "UNSAT"] and given == [4.0, 4.0]


def test_the_check_of_a_counterexample_shares_the_limit_of_its_draw(monkeypatch):
    from n2v._api import verify_samples as module
    seen = []
    checked = module._unsafe_in_exact_arithmetic
    monkeypatch.setattr(module, "_unsafe_in_exact_arithmetic",
                        lambda *args: seen.append(check_time()) or checked(*args))
    net = _sum_of_relus()
    result = n2v.verify_samples([np.array([0.9, 0.9])], lambda x: (net, _around(x, _at_least(1.5))), beta=0.01,
                                timeout=60.0)
    assert result.n_broken == 1 and len(seen) == 1 and 0 < seen[0] <= 60.0    # equal on a coarse clock


@pytest.mark.parametrize("timeout, error", [(0, ValueError), (-1.0, ValueError), (float("nan"), ValueError),
                                            ("5", TypeError), (True, TypeError)])
def test_a_wrong_time_limit_is_refused_before_the_work(timeout, error):
    with pytest.raises(error, match="timeout"):
        n2v.verify_samples([1.0], lambda x: pytest.fail("the work began"), timeout=timeout)


def test_the_warning_names_an_error_and_not_a_stopped_draw():
    def case(x):
        raise TimeIsUp if x == 0 else RuntimeError("no such text")
    with pytest.warns(UserWarning, match="1 of 2 draws ended with an error.*no such text"):
        n2v.verify_samples([0, 1], case, timeout=5.0)
