"""Rank m has to include the far atom regardless of the training draw."""
import numpy as np
import pytest

import n2v


@pytest.mark.parametrize("dtype,exponent", [(np.float32, 26), (np.float64, 55)])
@pytest.mark.parametrize("seed", [0, 1])
def test_opposite_atom_is_inside(seed, dtype, exponent):
    def model(x):
        return np.where(x < 0, dtype(-1), dtype(2**exponent))

    region = n2v.conformal_reach(model, n2v.Box([-1], [1]), surrogate="naive",
                                 training_samples=1, m=1000, ell=1000,
                                 epsilon=0.01, seed=seed)
    assert region.lb.item() <= -1
    assert region.ub.item() >= 2**exponent
