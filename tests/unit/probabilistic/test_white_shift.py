"""The transformed unsafe row must still contain the shift."""
import numpy as np

from n2v import HalfSpace
from n2v.probabilistic.flow.sets import AffineTransform


def test_cancelling_terms_in_whitening():
    shift = [2.**60, -1., -2.**60]
    transform = AffineTransform(shift, np.ones(3))
    white = transform.transform_halfspace(HalfSpace([1, 1, 1], [-.5]))
    assert white.g.item() == .5
    assert white.contains(np.zeros(3))
