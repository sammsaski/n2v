Graph neural networks
=====================

A graph neural network with the graph it runs on, the loaders of a model, and the functions that decide a property on its reach sets. The class is imported from n2v.nn and the functions from n2v.utils. The input set of a graph neural network is an `n2v.GraphStar <sets.html#n2v.GraphStar>`_.

.. autoclass:: n2v.nn.GraphNeuralNetwork
   :members:

.. autoclass:: n2v.nn.SubgraphResult
   :members:

Loading a model
---------------

.. autofunction:: n2v.utils.load_gnn_mat

.. autoclass:: n2v.utils.gnn_loader.GNNModel
   :members:

.. autofunction:: n2v.utils.convert_pyg

A property on the reach sets
----------------------------

`GraphNeuralNetwork.verify` calls these functions. They also take the reach sets of an input set that is no box.

.. autofunction:: n2v.utils.verify_node_bounds

.. autofunction:: n2v.utils.verify_graph_output

.. autofunction:: n2v.utils.box_violation_halfspaces
