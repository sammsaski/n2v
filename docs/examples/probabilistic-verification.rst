Probabilistic Verification
==========================

Probabilistic verification uses conformal inference to compute output bounds
with formal statistical guarantees. It treats the network as a black box,
making it scalable to arbitrarily large models.

The tutorial files are in ``examples/ProbVer/``.

Basic Usage
-----------

.. code-block:: python

   import torch.nn as nn
   import numpy as np
   from n2v.sets import Box
   from n2v.probabilistic import conformal_reach

   # Any callable model
   model = nn.Sequential(
       nn.Linear(5, 100),
       nn.ReLU(),
       nn.Linear(100, 3)
   )
   model.eval()

   # Define input region
   lb = np.zeros(5)
   ub = np.ones(5)
   input_box = Box(lb.reshape(-1, 1), ub.reshape(-1, 1))

   # Probabilistic verification
   prob_box = conformal_reach(
       model,
       input_box,
       m=8000,          # calibration samples
       epsilon=0.001,   # miscoverage level
   )

   # Results
   print(f"Output bounds: [{prob_box.lb.flatten()}, {prob_box.ub.flatten()}]")
   print(f"Coverage: {prob_box.coverage}")
   print(f"Confidence: {prob_box.confidence}")

Understanding the Guarantees
----------------------------

The probabilistic verification provides an ``(epsilon, ell, m)`` guarantee:

* **Coverage** (1 - epsilon): The probability that a random output from the
  input set falls inside the computed bounds
* **Confidence**: The probability that the coverage guarantee holds
* **m**: Number of calibration samples used

For example, with ``m=8000`` and ``epsilon=0.001``:

* Coverage >= 99.9%
* Confidence is computed from the Beta distribution CDF

Surrogate Models
----------------

The verification uses a surrogate model to predict "typical" outputs, then
measures how far actual outputs deviate:

* **clipping_block** (default): Projects outputs onto the L-inf ball defined
  by the training set, using LP-based clipping
* **naive**: Uses the center of training outputs as the prediction

.. code-block:: python

   # Use naive surrogate (faster but may produce looser bounds)
   prob_box = conformal_reach(model, input_box, m=8000, surrogate='naive')

Certifying a Property Directly
------------------------------

``clopper_pearson_verify`` bounds the probability that a random input violates a
property. Here the input noise is Gaussian and the property is the predicted
label:

.. code-block:: python

   from n2v.probabilistic import clopper_pearson_verify

   x0 = np.full(5, 0.5)
   label = model(torch.tensor(x0, dtype=torch.float32)).argmax().item()

   cert = clopper_pearson_verify(
       model,
       lambda n, rng: x0 + rng.normal(0, 0.05, size=(n, 5)),
       lambda y: y.argmax(axis=1) != label,
       seed=0,
   )
   print(cert.get_guarantee_string())

``benchmarks/clopper_pearson/run.py`` checks the bound on random networks and
compares the reach sets with ``conformal_reach``.

PCA Dimensionality Reduction
-----------------------------

For high-dimensional outputs (e.g., image segmentation), PCA can reduce the
output dimension before computing bounds:

.. code-block:: python

   prob_box = conformal_reach(
       model,
       input_box,
       m=8000,
       pca_components=50,  # reduce output to 50 dimensions
   )
