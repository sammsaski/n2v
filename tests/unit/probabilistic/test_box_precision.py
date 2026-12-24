"""A box must contain the actual integer observations."""
import numpy as np
import pytest

import n2v


@pytest.mark.parametrize("reach,options", [
    (n2v.scenario_reach, {}),
    (n2v.clopper_pearson_reach, {}),
    (n2v.clopper_pearson_reach, {"candidate": n2v.Box([2**53], [2**53])}),
])
def test_inexact_integer_is_refused(reach, options):
    model = lambda x: np.full((len(x), 1), 2**53 + 1, dtype=np.int64)
    with pytest.raises(ValueError, match="float64"):
        reach(model, n2v.Box([0], [1]), **options)
