API reference
=============

Every function and class of n2v with its signature and its docstring. The page has two parts: the public API, which is what `import n2v` gives, and the internals, which hold the layer rules and the helper modules.

Public API
----------

Every name of `n2v.__all__` has an entry on one of these pages, under its public name (for example `n2v.reach`, `n2v.Star`). The class of a graph neural network is imported from `n2v.nn` and has a page of its own.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Reachability
      :link: reachability
      :link-type: doc

      reach, ReachConfig, ReachResult, check_support, SupportReport, and the record of a run

   .. grid-item-card:: Verification
      :link: verification
      :link-type: doc

      verify, falsify, FalsifyConfig, VerifyResult, and the counterexample and stages of a result

   .. grid-item-card:: Properties
      :link: properties
      :link-type: doc

      Spec, InputRegion, HalfSpace

   .. grid-item-card:: Sets
      :link: sets
      :link-type: doc

      Star, Zono, Box, ImageStar, ImageZono, Hexatope, Octatope, GraphStar

   .. grid-item-card:: Probabilistic reachability
      :link: probabilistic
      :link-type: doc

      conformal_reach, ConformalReachConfig, ProbabilisticBox, flow_reach, FlowReachConfig, ProbabilisticSet

   .. grid-item-card:: Control systems
      :link: control-systems
      :link-type: doc

      n2v.nncs: NNCS, the four plants, and the results of a closed loop

   .. grid-item-card:: Settings
      :link: settings
      :link-type: doc

      set_lp_solver, set_parallel, get_config, config_context

   .. grid-item-card:: Loading
      :link: loading
      :link-type: doc

      NeuralNetwork, load_vnnlib, and the loaders of the n2v.utils module

   .. grid-item-card:: Graph neural networks
      :link: graph-networks
      :link-type: doc

      GraphNeuralNetwork and SubgraphResult of n2v.nn, the loaders of a model, and a property on the reach sets

   .. grid-item-card:: Perturbations of images
      :link: perturbations
      :link-type: doc

      Rotation, blur, light, haze and patches in n2v.perturbations, as image stars and with a verify of their own

   .. grid-item-card:: Kolmogorov-Arnold networks
      :link: kan
      :link-type: doc

      KAN, KANLinear and verify_kan of n2v.nn, and the loaders of a KAN

   .. grid-item-card:: Neural barrier functions
      :link: cbf
      :link-type: doc

      verify_cbf, ControlAffineSystem and the results of n2v.cbf

   .. grid-item-card:: Errors
      :link: errors
      :link-type: doc

      UnsupportedError, and the error classes of n2v.errors

Internals
---------

These modules are internal: `n2v.__all__` does not export them. They are listed for readers who want to see what a rule computes, what it refuses, and how the helper functions work.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Layer rules (internal)
      :link: layer-rules
      :link-type: doc

      The rule of each layer type on each set type, the table of rules, and the entry that picks a rule

   .. grid-item-card:: Helper modules (internal)
      :link: helpers
      :link-type: doc

      LP solving, the search for counterexamples, the solver names, conformal inference, and the unsafe groups of a property

The pages of the reference section beside this one hold the tables that are read off the tool: `Layer support <../reference/layer-support.html>`_, `ONNX and VNN-LIB support <../reference/onnx-and-vnnlib-support.html>`_ and `Settings <../reference/settings.html>`_.

.. toctree::
   :hidden:

   reachability
   verification
   properties
   sets
   probabilistic
   control-systems
   settings
   loading
   graph-networks
   perturbations
   kan
   cbf
   errors
   layer-rules
   helpers
