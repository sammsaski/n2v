Helper modules (internal)
=========================

Functions that the public API calls: LP solving, the search for counterexamples on one input box, the names of the LP solvers, the steps of conformal inference, and the unsafe groups of a property. These modules are internal: n2v.__all__ does not export the functions on this page.

LP solving
----------

.. autofunction:: n2v.utils.solve_lp

.. autofunction:: n2v.utils.solve_lp_batch

The search for counterexamples on one box
-----------------------------------------

`n2v.falsify` reads a property and calls this function on each input region.

.. autofunction:: n2v.utils.falsify

The final Softmax
-----------------

.. autofunction:: n2v.utils.strip_final_softmax

LP solver names
---------------

The module n2v.config holds the names that `n2v.set_lp_solver` and `ReachConfig.lp_solver` accept: HIGHS_SOLVERS (highs, highs-ds, highs-ipm), CVXPY_SOLVER_PACKAGES (each CVXPY solver name with the package that provides it) and LP_SOLVERS (both together).

.. autofunction:: n2v.config.check_lp_solver

.. autofunction:: n2v.config.resolve_lp_solver

.. autofunction:: n2v.config.should_use_parallel

.. autofunction:: n2v.config.get_n_workers

Conformal inference
-------------------

The steps of `n2v.conformal_reach`, in the module n2v.probabilistic.conformal.

.. autoclass:: n2v.probabilistic.conformal.ConformalGuarantee
   :no-members:
   :no-show-inheritance:

.. autofunction:: n2v.probabilistic.conformal.compute_confidence

.. autofunction:: n2v.probabilistic.conformal.compute_normalization

.. autofunction:: n2v.probabilistic.conformal.compute_nonconformity_scores

.. autofunction:: n2v.probabilistic.conformal.compute_threshold

.. autofunction:: n2v.probabilistic.conformal.compute_inflation

.. autofunction:: n2v.probabilistic.conformal.conformal_inference

The unsafe groups of a property
-------------------------------

.. autofunction:: n2v.specs.unsafe_groups

.. autofunction:: n2v.specs.in_unsafe_region
