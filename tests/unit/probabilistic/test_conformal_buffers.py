"""A model may reuse its output array on the next call."""
import numpy as np

import n2v


def test_calibration_keeps_every_batch():
    work = np.empty((100, 1), dtype=np.float32)

    def identity(x):
        np.copyto(work[:len(x)], x)
        return work[:len(x)]

    box = n2v.Box([0], [1])
    options = dict(surrogate="naive", training_samples=1, seed=1)
    expected = n2v.conformal_reach(np.copy, box, **options)
    actual = n2v.conformal_reach(identity, box, **options)
    np.testing.assert_array_equal(actual.bounds(), expected.bounds())
