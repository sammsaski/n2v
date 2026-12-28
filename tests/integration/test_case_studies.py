"""The four case studies run end to end, and fresh draws agree with their certificates."""

import functools
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

FOLDER = Path(__file__).resolve().parents[2] / 'examples' / 'CaseStudies'
_spec = importlib.util.spec_from_file_location('case_studies', FOLDER / 'case_studies.py')
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


_build = functools.lru_cache(None)(lambda name: cs.CASES[name](quick=True))


def _case(name):
    if name == 'speech' and not cs.speech_available():
        pytest.skip('needs silero-vad and onnxruntime')
    return _build(name)


@pytest.mark.parametrize('name', ['vision', 'speech', 'depth', 'spiking'])
def test_certificates_agree_with_fresh_draws(name):
    case = _case(name)
    rows = cs.certify(case, noise=case.noise[:2], n_inputs=2, n_samples=2000, fresh=2000)
    assert len(rows) == 4
    for r in rows:
        assert 0 < r.bound <= 1 and r.fresh_rate <= r.bound
        assert r.certified == (r.bound <= cs.TAU)
        assert r.certified or r.verdict != 'UNSAT'
    assert any(r.certified for r in rows)


@pytest.mark.parametrize('name', ['vision', 'speech', 'depth', 'spiking'])
def test_unperturbed_inputs_meet_the_property(name):
    case = _case(name)
    for x, violates in case.problems[:3]:
        assert not violates(case.model(x[None]))[0]


def test_large_noise_is_not_certified():
    case = _case('vision')
    rows = cs.certify(case, noise=[3.0], n_inputs=2, n_samples=2000, fresh=0)
    assert not any(r.certified for r in rows) and all(r.verdict == 'SAT' for r in rows)
    assert all(r.fresh_rate is None for r in rows)


def test_reach_interval_contains_fresh_outputs():
    case = _case('depth')
    lo, hi, bound = cs.reach_interval(case, 0, case.noise[0], n_samples=2000)
    x = case.problems[0][0]
    noise = np.random.default_rng(5).uniform(-case.noise[0], case.noise[0], (2000, x.size))
    y = case.output((x + noise).astype(np.float32)).reshape(-1)
    assert np.mean((y < lo) | (y > hi)) <= bound


def test_star_sets_confirm_part_of_the_vision_study():
    case = _case('vision')
    x, _ = case.problems[0]
    assert cs.robust_by_star(case.network, x, case.labels[0], 0.01)
    assert not cs.robust_by_star(case.network, x, case.labels[0], 5.0)


def test_star_sets_prove_nothing_that_a_sample_refutes():
    """One other class that scores higher is enough to refute the property."""
    case = _case('vision')
    rng = np.random.default_rng(0)
    for (x, violates), label in zip(case.problems[:4], case.labels):
        assert not cs.robust_by_star(case.network, x, (label + 1) % 10, 0.0)   # the wrong label
        for eps in (0.1, 0.3):
            draws = (x + rng.uniform(-eps, eps, (2000, x.size))).astype(np.float32)
            if violates(case.model(draws)).any():
                assert not cs.robust_by_star(case.network, x, label, eps)


def test_spiking_layer_emits_spikes():
    net = _case('spiking').network
    out = net.spikes(torch.rand(3, 64))
    assert set(np.unique(out.numpy())) <= {0.0, 1.0} and out.mean() > 0


@pytest.mark.parametrize("fresh", [1, 499, 501])
def test_validation_counts_partial_batches(fresh):
    case = cs.Case("sign", np.copy, [(np.zeros(1), lambda y: y[:, 0] > 0)], [1.])
    row, = cs.certify(case, fresh=fresh)
    draws = np.random.default_rng(10000).uniform(-1, 1, (fresh, 1))
    assert row.fresh_rate == (draws > 0).mean()


def test_displayed_depth_interval_contains_the_certified_one(monkeypatch, capsys):
    case = cs.Case("depth", np.copy, [(np.zeros(1), lambda y: y[:, 0] < 2)], [0.1],
                   output=np.copy)
    monkeypatch.setitem(cs.CASES, 'depth', lambda quick: case)
    monkeypatch.setattr(cs, 'reach_interval', lambda *args: (2.75390625, 2.75390625, 0.001001))
    monkeypatch.setattr('sys.argv', ['case_studies.py', 'depth', '--quick'])
    cs.main()
    text = capsys.readouterr().out
    assert '[2.75, 2.76]' in text
    assert 'probability at least 99.89% (confidence 1 - 1e-06 per interval)' in text
