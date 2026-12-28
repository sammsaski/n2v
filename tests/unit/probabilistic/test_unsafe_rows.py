"""Half-space decisions must respect stored numbers and strict endpoints."""
import numpy as np
import pytest

import n2v


@pytest.mark.parametrize("verify", [n2v.clopper_pearson_verify, n2v.scenario_verify])
@pytest.mark.parametrize("row,bound,strict,violations", [
    ([2**54, -1, -2**54], -0.5, False, 1000),
    ([1], 1, True, 0),
    ([1], 1, False, 1000),
])
def test_unsafe_boundary(verify, row, bound, strict, violations):
    unsafe = n2v.HalfSpace(row, [bound], strict=[strict])
    cert = verify(lambda x: np.ones((len(x), len(row))), n2v.Box([0], [1]), unsafe)
    assert (cert.verdict == "UNSAT") == (violations == 0)
    assert (cert.epsilon_total == 1.0) == (violations == 1000)
