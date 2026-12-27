Verification
============

The verdict on a property: a run of methods in order, the search for a counterexample alone, the options of the search, and what both return.

.. autofunction:: n2v.verify

.. autofunction:: n2v.falsify

.. autofunction:: n2v.verify_samples

.. autoclass:: n2v.FalsifyConfig
   :members:
   :no-show-inheritance:

.. autoclass:: n2v.VerifyResult
   :no-members:
   :no-show-inheritance:

The parts of a result
---------------------

`VerifyResult.counterexample` is a Counterexample and `VerifyResult.stages` holds one Stage per method that ran. The two classes live in the module n2v.results.

.. autoclass:: n2v.results.Counterexample
   :no-members:
   :no-show-inheritance:

.. autoclass:: n2v.results.Stage
   :no-members:
   :no-show-inheritance:
