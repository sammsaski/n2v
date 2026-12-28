Layer rules (internal)
======================

A layer rule maps a list of sets through one operation of a network. Every rule is named <layer>_<set>_<method>: the layer type, the set type and the method. A rule named exact returns the image of its sets in real arithmetic; a rule named approx returns a set that holds the image. The `layer support table <../reference/layer-support.html>`_ says which rule answers which layer type on which set type, and the record of a run names the rule that ran at each layer.

These modules are internal: n2v.__all__ does not export them.

The entry and the table of rules
--------------------------------

reach_layer maps a list of sets through one layer. It looks up the rule in the table RULES of the module n2v.reachability.registry, by the layer type, the class of the sets and the method.

.. autofunction:: n2v.nn.layer_ops.dispatcher.reach_layer

.. autofunction:: n2v.nn.layer_ops.dispatcher.rule_name

.. automodule:: n2v.reachability.registry
   :members:
   :no-show-inheritance:

.. automodule:: n2v.reachability.rule
   :members:
   :no-show-inheritance:

Affine layers
-------------

.. automodule:: n2v.nn.layer_ops.linear_reach

.. automodule:: n2v.nn.layer_ops.conv1d_reach

.. automodule:: n2v.nn.layer_ops.conv2d_reach

.. automodule:: n2v.nn.layer_ops.conv_transpose2d_reach

.. automodule:: n2v.nn.layer_ops.batchnorm_reach

.. automodule:: n2v.nn.layer_ops.avgpool2d_reach

.. automodule:: n2v.nn.layer_ops.global_avgpool_reach

Graph layers
------------

The rules of the layers of a graph neural network take a GraphStar.

.. automodule:: n2v.nn.layer_ops.gcn_reach

.. automodule:: n2v.nn.layer_ops.sage_reach

.. automodule:: n2v.nn.layer_ops.gine_reach

.. automodule:: n2v.nn.layer_ops.global_add_pool_reach

.. automodule:: n2v.nn.layer_ops.global_mean_pool_reach

Activations
-----------

.. automodule:: n2v.nn.layer_ops.relu_reach

.. automodule:: n2v.nn.layer_ops.leakyrelu_reach

.. automodule:: n2v.nn.layer_ops.sigmoid_reach

.. automodule:: n2v.nn.layer_ops.tanh_reach

.. automodule:: n2v.nn.layer_ops.sign_reach

.. automodule:: n2v.reachability.layers.neural_ode

.. automodule:: n2v.reachability.layers.sin

.. automodule:: n2v.reachability.layers.cos

.. automodule:: n2v.nn.layer_ops.softmax_reach

.. automodule:: n2v.reachability.layers.kan

Pooling and image layout
------------------------

.. automodule:: n2v.nn.layer_ops.maxpool2d_reach

.. automodule:: n2v.nn.layer_ops.pad_reach

.. automodule:: n2v.nn.layer_ops.upsample_reach

Shape and selection
-------------------

.. automodule:: n2v.nn.layer_ops.flatten_reach

.. automodule:: n2v.reachability.layers.reshape

.. automodule:: n2v.reachability.layers.transpose

.. automodule:: n2v.reachability.layers.squeeze

.. automodule:: n2v.reachability.layers.unsqueeze

.. automodule:: n2v.reachability.layers.slice

.. automodule:: n2v.reachability.layers.gather

.. automodule:: n2v.reachability.layers.split

.. automodule:: n2v.reachability.layers.concat

.. automodule:: n2v.reachability.layers.identity

.. automodule:: n2v.reachability.layers.dropout

.. automodule:: n2v.reachability.layers.cast

Arithmetic
----------

.. automodule:: n2v.reachability.layers.neg

.. automodule:: n2v.reachability.layers.add

.. automodule:: n2v.reachability.layers.sub

.. automodule:: n2v.reachability.layers.mul

.. automodule:: n2v.reachability.layers.div

.. automodule:: n2v.nn.layer_ops.bilinear_matmul_reach

.. automodule:: n2v.nn.layer_ops.pow_reach

Reductions
----------

.. automodule:: n2v.reachability.layers.reduce_sum

.. automodule:: n2v.reachability.layers.reduce_mean

.. automodule:: n2v.reachability.layers.reduce_max

.. automodule:: n2v.reachability.layers.reduce_min

.. automodule:: n2v.reachability.layers.reduce_prod

.. automodule:: n2v.reachability.layers.reduce_log_sum_exp

Rounding
--------

.. automodule:: n2v.nn.layer_ops.round_reach

.. automodule:: n2v.reachability.layers.floor

.. automodule:: n2v.reachability.layers.ceil
