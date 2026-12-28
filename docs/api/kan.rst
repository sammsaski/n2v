Kolmogorov-Arnold networks
==========================

The layer, the loaders and the verifier of Kolmogorov-Arnold networks. The guide `How to verify a Kolmogorov-Arnold network <../how-to/verification/verify-a-kan.html>`_ shows how to use them.

.. autoclass:: n2v.nn.KAN
   :members: from_layers
   :no-show-inheritance:

.. autoclass:: n2v.nn.KANLinear
   :members: is_piecewise_affine
   :no-show-inheritance:

.. autofunction:: n2v.nn.verify_kan

.. autoclass:: n2v.nn.KANVerifyResult
   :no-members:
   :no-show-inheritance:

.. autofunction:: n2v.nn.kan_crown.crown_bounds

Loading and saving
------------------

.. autofunction:: n2v.utils.convert_kan

.. autofunction:: n2v.utils.load_kan

.. autofunction:: n2v.utils.save_kan
