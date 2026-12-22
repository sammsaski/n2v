Reachability
============

The reachable sets of a network over an input set, the options of a run, what a run returns, and the check of the rules before a run.

.. autofunction:: n2v.reach

.. autoclass:: n2v.ReachConfig
   :no-members:
   :no-show-inheritance:

.. autoclass:: n2v.ReachResult
   :members:

.. autofunction:: n2v.check_support

.. autoclass:: n2v.SupportReport
   :no-members:
   :no-show-inheritance:

The record of a run
-------------------

`ReachResult.record` is a RunRecord with one LayerRecord per layer. The two classes live in the module n2v.results.

.. autoclass:: n2v.results.RunRecord
   :members:
   :no-show-inheritance:

.. autoclass:: n2v.results.LayerRecord
   :members:
   :no-show-inheritance:
