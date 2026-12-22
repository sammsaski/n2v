Control systems
===============

A neural network control system is a plant in a loop with a network. The names are in the module ``n2v.nncs``.

The closed loop
---------------

.. autoclass:: n2v.nncs.NNCS
   :members:
   :no-show-inheritance:

Plants
------

.. autoclass:: n2v.nncs.LinearODE
   :members: step
   :no-show-inheritance:

.. autoclass:: n2v.nncs.DLinearODE
   :members: step
   :no-show-inheritance:

.. autoclass:: n2v.nncs.NonlinearODE
   :members: step
   :no-show-inheritance:

.. autoclass:: n2v.nncs.DNonlinearODE
   :members: step
   :no-show-inheritance:

.. autoclass:: n2v.nncs.Plant
   :members:
   :no-show-inheritance:

Neural ODEs
-----------

.. autofunction:: n2v.nncs.reach_flow

Results
-------

.. autoclass:: n2v.nncs.NNCSReachResult
   :members: bounds, segment_bounds
   :no-show-inheritance:

.. autoclass:: n2v.nncs.NNCSVerifyResult
   :no-show-inheritance:

.. autoclass:: n2v.nncs.Trajectory
   :no-show-inheritance:

.. autoclass:: n2v.nncs.Segment
   :members: bounds, to_star
   :no-show-inheritance:

.. autoexception:: n2v.nncs.SetGrowthError
   :no-show-inheritance:
