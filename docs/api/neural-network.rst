Neural Network
==============

The main interface for neural network verification.

.. autoclass:: n2v.nn.NeuralNetwork
   :members:
   :show-inheritance:

Graph Neural Network
--------------------

Reachability, verification, and k-hop subgraph reach for GCN, SAGE, and GINE
models (see ``examples/GNN``).

.. autoclass:: n2v.nn.GraphNeuralNetwork
   :members:
   :show-inheritance:

.. autoclass:: n2v.nn.VerifyResult
   :members:

.. autoclass:: n2v.nn.SubgraphResult
   :members:

Kolmogorov-Arnold Networks
--------------------------

See the :doc:`user guide </user-guide/kan>` for an introduction.

.. autoclass:: n2v.nn.KAN
   :members: from_layers

.. autoclass:: n2v.nn.KANLinear
   :members: is_piecewise_affine

.. autofunction:: n2v.nn.verify_kan

.. autoclass:: n2v.nn.KANVerifyResult
   :no-members:

.. autofunction:: n2v.nn.kan_crown.crown_bounds
