Probabilistic Verification
==========================

Model-agnostic probabilistic verification via conformal inference and exact
binomial (Clopper-Pearson) and scenario-approach bounds.

Main Interface
--------------

.. autofunction:: n2v.probabilistic.conformal_reach

.. autofunction:: n2v.probabilistic.flow_reach

.. autofunction:: n2v.probabilistic.clopper_pearson_reach

.. autofunction:: n2v.probabilistic.clopper_pearson_verify

.. autofunction:: n2v.probabilistic.scenario_reach

.. autofunction:: n2v.probabilistic.scenario_verify

Clopper-Pearson Certificates
----------------------------

.. autoclass:: n2v.probabilistic.ClopperPearsonConfig
   :no-index:

.. autoclass:: n2v.probabilistic.ClopperPearsonReachConfig
   :no-index:

.. autoclass:: n2v.probabilistic.ViolationCertificate
   :members:
   :no-index:

.. autofunction:: n2v.probabilistic.certify_violations

.. autofunction:: n2v.probabilistic.clopper_pearson_upper

.. autofunction:: n2v.probabilistic.clopper_pearson_lower

.. autofunction:: n2v.probabilistic.max_violations

.. autofunction:: n2v.probabilistic.min_samples

.. autofunction:: n2v.probabilistic.nested_violation_bounds

.. autofunction:: n2v.probabilistic.audited_violation_bound

Scenario Approach
-----------------

.. autoclass:: n2v.probabilistic.ScenarioConfig
   :no-index:

.. autoclass:: n2v.probabilistic.ScenarioReachConfig
   :no-index:

.. autofunction:: n2v.probabilistic.scenario_upper

.. autofunction:: n2v.probabilistic.scenario_max_violations

.. autofunction:: n2v.probabilistic.scenario_min_samples

Conformal Guarantee
-------------------

.. autoclass:: n2v.probabilistic.ConformalGuarantee
   :members:
   :no-index:

Conformal Inference Functions
-----------------------------

.. autofunction:: n2v.probabilistic.conformal_inference

.. autofunction:: n2v.probabilistic.compute_confidence

.. autofunction:: n2v.probabilistic.compute_normalization

.. autofunction:: n2v.probabilistic.compute_nonconformity_scores

.. autofunction:: n2v.probabilistic.compute_threshold

.. autofunction:: n2v.probabilistic.compute_inflation
