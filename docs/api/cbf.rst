Neural barrier functions
========================

The verifier of neural control barrier functions. The guide `How to verify a neural barrier function <../how-to/verification/verify-a-neural-barrier-function.html>`_ shows how to use it.

.. autofunction:: n2v.cbf.verify_cbf

.. autoclass:: n2v.cbf.ControlAffineSystem
   :no-members:

.. autoclass:: n2v.cbf.CBFResult
   :members: summary

.. autoclass:: n2v.cbf.ConditionResult
   :no-members:

Building blocks
---------------

.. autoclass:: n2v.cbf.NetworkEnclosure
   :members: bounds, linear_bounds, value, value_and_jacobian

.. autoclass:: n2v.cbf.Enclosure
   :no-members:

.. autoclass:: n2v.cbf.Interval
