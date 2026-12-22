Neural CBFs
===========

Verification of neural control barrier functions. See the
:doc:`user guide </user-guide/neural-cbf>` for an introduction.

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
