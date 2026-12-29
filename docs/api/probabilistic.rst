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

Clopper-Pearson certificates
----------------------------

.. autofunction:: n2v.clopper_pearson_verify

.. autoclass:: n2v.utils.verify_specification.VerificationResult
   :no-members:
   :no-show-inheritance:

.. autoclass:: n2v.ClopperPearsonConfig
   :no-members:
   :no-show-inheritance:

.. autoclass:: n2v.probabilistic.ViolationCertificate
   :members:

.. autofunction:: n2v.clopper_pearson_reach

.. autoclass:: n2v.ClopperPearsonReachConfig
   :no-members:
   :no-show-inheritance:

.. autofunction:: n2v.probabilistic.certify_violations

.. autofunction:: n2v.probabilistic.clopper_pearson_upper

.. autofunction:: n2v.probabilistic.clopper_pearson_lower

.. autofunction:: n2v.probabilistic.max_violations

.. autofunction:: n2v.probabilistic.min_samples

.. autofunction:: n2v.probabilistic.nested_violation_bounds

.. autofunction:: n2v.probabilistic.audited_violation_bound

Scenario approach
-----------------

.. autofunction:: n2v.scenario_reach

.. autoclass:: n2v.ScenarioReachConfig
   :no-members:
   :no-show-inheritance:

.. autofunction:: n2v.scenario_verify

.. autoclass:: n2v.ScenarioConfig
   :no-members:
   :no-show-inheritance:

.. autofunction:: n2v.probabilistic.scenario_upper

.. autofunction:: n2v.probabilistic.scenario_max_violations

.. autofunction:: n2v.probabilistic.scenario_min_samples

Proofs and samples joined
-------------------------

:func:`n2v.verify_samples` returns a JoinedCertificate, and `certify_verdicts` makes one from verdicts that are already there.

.. autofunction:: n2v.probabilistic.certify_verdicts

.. autoclass:: n2v.probabilistic.JoinedCertificate
   :members:

.. autoclass:: n2v.probabilistic.SampledDraw
   :no-members:
   :no-show-inheritance:

Flow-matching reachability
--------------------------

.. autofunction:: n2v.flow_reach

.. autoclass:: n2v.FlowReachConfig
   :no-members:
   :no-show-inheritance:

.. autoclass:: n2v.ProbabilisticSet
   :members:
