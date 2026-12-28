"""Perturbations of an image that are larger than noise: rotations, blur, light, occlusion.

Each class describes one image under one kind of change, with a parameter in a
range, such as an angle from -5 to 5 degrees. `sets` gives image stars that
hold every perturbed image, for `n2v.reach`. `verify` decides whether a
network keeps its answer for every value of the parameter.
"""

from n2v.perturbations.families import (
    Blend, Brightness, Contrast, Gamma, GaussianBlur, Haze, MotionBlur, Rotation, Scaling, Translation)
from n2v.perturbations.occlusion import Occlusion
from n2v.perturbations.path import PathPerturbation
from n2v.perturbations.results import PerturbationResult

__all__ = [
    "Rotation", "Translation", "Scaling", "GaussianBlur", "MotionBlur", "Brightness", "Contrast", "Gamma", "Haze",
    "Blend", "Occlusion", "PathPerturbation", "PerturbationResult",
]
