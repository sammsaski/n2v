API Reference
=============

.. rst-class:: lead

   Complete reference for the n2v public API.

----

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Sets
      :link: sets
      :link-type: doc
      :class-card: sd-border-0 sd-shadow-sm

      Star, Zono, Box, ImageStar, ImageZono, Hexatope, Octatope,
      GraphStar, HalfSpace, ProbabilisticBox

   .. grid-item-card:: Neural Network
      :link: neural-network
      :link-type: doc
      :class-card: sd-border-0 sd-shadow-sm

      ``NeuralNetwork``, ``GraphNeuralNetwork`` and ``KAN`` for reachability
      analysis

   .. grid-item-card:: Layer Operations
      :link: layer-ops
      :link-type: doc
      :class-card: sd-border-0 sd-shadow-sm

      Layer-level reachability dispatch and operations

   .. grid-item-card:: Probabilistic
      :link: probabilistic
      :link-type: doc
      :class-card: sd-border-0 sd-shadow-sm

      ``verify()``, conformal inference functions

   .. grid-item-card:: Utilities
      :link: utils
      :link-type: doc
      :class-card: sd-border-0 sd-shadow-sm

      LP solvers, model loading, falsification, preprocessing

   .. grid-item-card:: Configuration
      :link: config
      :link-type: doc
      :class-card: sd-border-0 sd-shadow-sm

      Global settings for parallelization and solver selection

   .. grid-item-card:: Neural CBFs
      :link: cbf
      :link-type: doc
      :class-card: sd-border-0 sd-shadow-sm

      ``verify_cbf`` and control-affine systems

.. toctree::
   :maxdepth: 2
   :hidden:

   sets
   neural-network
   layer-ops
   probabilistic
   cbf
   utils
   config
