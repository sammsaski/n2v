"""No broadcasting in a candidate box membership test."""
import numpy as np
import pytest

import n2v


@pytest.mark.parametrize("outputs,width", [(1, 2), (2, 1)])
def test_candidate_dimension_mismatch(outputs, width):
    candidate = n2v.Box(np.zeros(width), np.ones(width))
    with pytest.raises(ValueError, match="candidate dimension"):
        n2v.clopper_pearson_reach(lambda x: np.repeat(x, outputs, axis=1),
                                  n2v.Box([0], [1]), candidate=candidate)
