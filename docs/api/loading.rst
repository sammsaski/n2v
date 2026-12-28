Loading
=======

A network, from a PyTorch module or an ONNX file, and a property, from a VNN-LIB file.

.. autoclass:: n2v.NeuralNetwork
   :exclude-members: reach
   :no-show-inheritance:

.. autoclass:: n2v.nn.NeuralODE
   :members: is_linear
   :no-show-inheritance:

.. autofunction:: n2v.load_vnnlib

The module n2v.utils
--------------------

The module holds the two loaders below. It also holds solve_lp, solve_lp_batch, falsify and strip_final_softmax, which are listed with the `helper modules <helpers.html>`_.

.. automodule:: n2v.utils
   :no-members:

.. autofunction:: n2v.utils.load_onnx

.. autofunction:: n2v.utils.load_pytorch
