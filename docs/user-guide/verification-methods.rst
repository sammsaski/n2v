Verification Methods
====================

n2v supports six verification methods, each offering different trade-offs
between precision, completeness, and scalability.

.. list-table::
   :header-rows: 1
   :widths: 15 20 20 45

   * - Method
     - Guarantee
     - Speed
     - Description
   * - ``exact``
     - Sound and complete
     - Slowest
     - Star splitting at nonlinear layers
   * - ``approx``
     - Sound (over-approximate)
     - Fast
     - Triangle/S-curve relaxation, no splitting
   * - ``probabilistic``
     - Coverage + confidence
     - Constant-time
     - Conformal inference, model-agnostic
   * - ``clopper_pearson``
     - Coverage + confidence
     - Constant-time
     - Exact binomial bound, for reach sets and yes/no properties
   * - ``scenario``
     - Coverage + confidence
     - Constant-time
     - Box certified by the samples that built it, no held-out draws
   * - ``hybrid``
     - Mixed
     - Adaptive
     - Exact until threshold, then probabilistic

Exact Reachability
------------------

Exact reachability propagates Star sets through the network layer by layer. At
each nonlinear layer (e.g., ReLU), the input star is split into sub-stars based
on activation patterns:

.. code-block:: python

   net = n2v.NeuralNetwork(model)
   output_stars = net.reach(input_star, method='exact')

   # Multiple output stars -- their union is the exact reachable set
   print(f"Number of output stars: {len(output_stars)}")

**When to use:** Small networks (< ~100 neurons) where you need a complete
answer (provably safe or provably unsafe).

**Trade-off:** The number of stars can grow exponentially with the number of
unstable ReLU neurons.

Approximate Reachability
------------------------

Approximate reachability relaxes nonlinear layers using convex approximations:

* **ReLU / LeakyReLU**: Triangle relaxation (linear upper bound, piecewise lower bound)
* **Sigmoid / Tanh**: S-curve tangent/secant relaxation
* **MaxPool2D**: Bounds-based over-approximation

.. code-block:: python

   output_sets = net.reach(input_star, method='approx')

   # Always returns a single output set (no splitting)
   print(f"Number of output sets: {len(output_sets)}")  # 1

**Parameters:**

* ``relax_factor`` (float, 0.0-1.0): Controls the tightness of the ReLU relaxation.
  Default is adaptive based on the input star's dimension.

**When to use:** Medium-sized networks where exact verification is too expensive.
The result is always an over-approximation: if verification says "safe", the
network is safe. If it says "unsafe", the network may or may not be unsafe.

Probabilistic Verification
--------------------------

Probabilistic verification treats the network as a black box and uses conformal
inference to compute output bounds with formal statistical guarantees:

.. code-block:: python

   from n2v.probabilistic import conformal_reach

   prob_box = conformal_reach(
       model,
       input_box,
       m=8000,        # calibration samples
       epsilon=0.001,  # miscoverage level
   )

   print(f"Coverage: {prob_box.coverage}")
   print(f"Confidence: {prob_box.confidence}")
   print(f"Bounds: [{prob_box.lb.flatten()}, {prob_box.ub.flatten()}]")

**When to use:** Large networks where deterministic methods are infeasible.
Provides formal probabilistic guarantees regardless of network size.

See :doc:`/theory/probabilistic-verification` for the mathematical foundations.

Clopper-Pearson Certificates
----------------------------

When the question is whether a property holds for random inputs, certify the
property itself. n2v draws inputs, counts violations, and bounds the violation
probability with the exact binomial limit:

.. code-block:: python

   from n2v.probabilistic import clopper_pearson_verify

   # Any function of the output works as a specification
   cert = clopper_pearson_verify(
       model,
       input_box,                        # or a sampler(n, rng) for other noise
       lambda y: y.argmax(axis=1) != label,
       n_samples=1000,
       beta=1e-6,                        # certificate fails with this probability
       tau=0.05,                         # tolerated violation rate
   )
   print(cert.certified, cert.violation_bound)
   print(cert.get_guarantee_string())

The specification can also be an unsafe region in any form that
``verify_specification`` accepts. The same bound certifies a reach set:

.. code-block:: python

   prob_box = net.reach(input_box, method='clopper_pearson',
                        n_samples=8000, beta=1e-6)

**When to use:** Outputs that are labels, sequences or images, where a set is
hard to interpret, and properties that may fail on a few draws. A few violations
weaken the certificate but do not void it.

See :doc:`/theory/clopper-pearson` for the bound and its assumptions.

Scenario Approach
-----------------

The scenario approach certifies a set with the same samples that built it, so no
draws are held out:

.. code-block:: python

   prob_box = net.reach(input_box, method='scenario',
                        n_samples=4000, beta=1e-6)
   print(prob_box.get_guarantee_string())

``scenario_verify`` takes the arguments of ``clopper_pearson_verify`` and
certifies a property around one input region.

**When to use:** A tight box from a limited number of model evaluations. If a
wider box is acceptable, ``clopper_pearson`` with a ``margin`` certifies a higher
coverage, and it is also the better choice for a property fixed in advance.

See :doc:`/theory/scenario-approach` for the bound and its assumptions.

Hybrid Verification
-------------------

Hybrid verification starts with exact reachability and switches to probabilistic
verification when the number of stars exceeds a threshold:

.. code-block:: python

   output_sets = net.reach(
       input_star,
       method='hybrid',
       max_stars=1000,  # switch to probabilistic after this many stars
   )

**When to use:** When you want exact results where possible but need to bound
computation time.

Choosing a Method
-----------------

.. code-block:: text

   Is the network small (< ~100 ReLU neurons)?
   ├── Yes → Use 'exact' for sound + complete results
   └── No
       ├── Is sound over-approximation sufficient?
       │   ├── Yes → Use 'approx'
       │   └── No → Use 'probabilistic' or 'hybrid'
       └── Is the network very large (> 10K neurons)?
           └── Yes → Use 'probabilistic'
