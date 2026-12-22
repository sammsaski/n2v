"""
Verification of neural control barrier functions.

The main entry point is :func:`verify_cbf`.  Describe the plant with
:class:`ControlAffineSystem`, using plain NumPy functions, and pass any
supported network as the barrier.
"""

from n2v.cbf.enclosure import Enclosure, NetworkEnclosure
from n2v.cbf.interval import Interval
from n2v.cbf.verify import (CBFResult, ConditionResult, ControlAffineSystem,
                            verify_cbf)

__all__ = ["verify_cbf", "ControlAffineSystem", "CBFResult", "ConditionResult",
           "NetworkEnclosure", "Enclosure", "Interval"]
