"""Replay released KAN benchmark queries against published reference verdicts.

The reference verdicts come from a separate implementation (see
``tests/fixtures/kan/make_fixtures.py``).  A complete method must reproduce them
exactly.  An incomplete one may differ in precision, but never in the direction
that would make one of the two unsound.
"""

import numpy as np
import pytest

from n2v.nn import verify_kan
from n2v.sets import HalfSpace
from n2v.utils import load_kan
from tests.fixtures.kan.helpers import fixture, fixture_path


def spec_of(d, i, n_out):
    if "q_label" in d:
        lab = int(d["q_label"][i])
        return [HalfSpace(np.eye(n_out)[[lab]] - np.eye(n_out)[[j]], np.zeros((1, 1)))
                for j in range(n_out) if j != lab]
    mu, sd, rule = float(d["mu"][0]), float(d["sd"][0]), str(d["q_rule"][i])
    if rule == "sup_y_lt":                       # safe: mu + sd z < 0
        return HalfSpace([[-sd]], [[mu]])
    if rule == "inf_y_gt":                       # safe: mu + sd z > 0
        return HalfSpace([[sd]], [[-mu]])
    assert rule == "abs_y_le"                    # safe: |mu + sd z| <= 14
    return [HalfSpace([[-sd]], [[mu - 14.0]]), HalfSpace([[sd]], [[-mu - 14.0]])]


def replay(name, method, step=1, **kw):
    d, net = fixture(name), load_kan(fixture_path(name))
    n_out = net[-1].out_features
    for i in range(0, len(d["q_lo"]), step):
        yield d, i, verify_kan(net, d["q_lo"][i], d["q_hi"][i], spec_of(d, i, n_out),
                               method=method, **kw)


NORMAL = {"ROBUST": "VERIFIED", "PROVED": "VERIFIED"}


@pytest.mark.parametrize("name", ["e1-annulus-pwl", "cs5-moons-pwl"])
@pytest.mark.parametrize("method", ["star-exact", "milp"])
def test_exact_methods_reproduce_every_verdict(name, method):
    for d, i, r in replay(name, method, step=2):
        ref = str(d["ref_star_exact_verdict"][i])
        assert r.verdict == NORMAL.get(ref, ref), (name, i)


@pytest.mark.parametrize("name", ["cs1-barrier-pwl", "cs1-barrier-cubic",
                                  "cs1-ctrl-pwl", "cs1-ctrl-cubic"])
@pytest.mark.parametrize("method", ["crown", "star-approx"])
def test_pendulum_boxes_proved_by_the_reference_are_proved(name, method):
    ref = "ref_crown_verdict" if method == "crown" else "ref_star_approx_verdict"
    for d, i, r in replay(name, method, step=4):
        assert r.verdict == "VERIFIED" or str(d[ref][i]) == "UNKNOWN", i


@pytest.mark.parametrize("name", ["e1-annulus-pwl", "e1-annulus-cubic"])
@pytest.mark.parametrize("method", ["ibp", "crown", "alpha-crown", "star-approx"])
def test_no_verdict_contradicts_a_reference(name, method):
    decided = 0
    for d, i, r in replay(name, method, step=2):
        refs = {NORMAL.get(str(d[k][i]), str(d[k][i])) for k in d
                if k.startswith("ref_") and k.endswith("_verdict")}
        assert not (r.verdict == "VERIFIED" and "FALSIFIED" in refs), i
        assert not (r.verdict == "FALSIFIED" and "VERIFIED" in refs), i
        decided += r.verdict != "UNKNOWN"
    assert decided >= 15


def test_crown_certifies_at_least_as_many_as_the_reference():
    ours = ref = 0
    for d, i, r in replay("e1-annulus-cubic", "crown"):
        ours += r.verdict == "VERIFIED"
        ref += str(d["ref_crown_best_verdict"][i]) == "ROBUST"
    assert ours >= ref
