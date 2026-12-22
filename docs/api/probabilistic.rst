Probabilistic reachability
==========================

Methods that sample the model instead of mapping sets through its layers. Their result is a set that holds the output of a random input of the input box with the probability of its coverage, at its confidence. It is not a sound set: it can miss outputs.

.. automodule:: n2v.probabilistic
   :no-members:

Conformal reachability
----------------------

.. autofunction:: n2v.conformal_reach

.. autoclass:: n2v.ConformalReachConfig
   :no-members:
   :no-show-inheritance:

.. autoclass:: n2v.ProbabilisticBox
   :members:

Flow-matching reachability
--------------------------

.. autofunction:: n2v.flow_reach

.. autoclass:: n2v.FlowReachConfig
   :no-members:
   :no-show-inheritance:

.. autoclass:: n2v.ProbabilisticSet
   :members:
