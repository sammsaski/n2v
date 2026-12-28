Perturbations of images
=======================

An image under a change that one number describes, such as a rotation, or under a patch. The names are in the module ``n2v.perturbations``.

.. autoclass:: n2v.perturbations.PathPerturbation
   :members: apply, cuts, sets, verify
   :no-show-inheritance:

Motion
------

.. autoclass:: n2v.perturbations.Rotation
   :no-show-inheritance:

.. autoclass:: n2v.perturbations.Translation
   :no-show-inheritance:

.. autoclass:: n2v.perturbations.Scaling
   :no-show-inheritance:

Blur
----

.. autoclass:: n2v.perturbations.GaussianBlur
   :no-show-inheritance:

.. autoclass:: n2v.perturbations.MotionBlur
   :no-show-inheritance:

Light and mixtures
------------------

.. autoclass:: n2v.perturbations.Brightness
   :no-show-inheritance:

.. autoclass:: n2v.perturbations.Contrast
   :no-show-inheritance:

.. autoclass:: n2v.perturbations.Gamma
   :no-show-inheritance:

.. autoclass:: n2v.perturbations.Haze
   :no-show-inheritance:

.. autoclass:: n2v.perturbations.Blend
   :no-show-inheritance:

Patches
-------

.. autoclass:: n2v.perturbations.Occlusion
   :members: num_positions, apply, sets, verify
   :no-show-inheritance:

Results
-------

.. autoclass:: n2v.perturbations.PerturbationResult
   :no-show-inheritance:
