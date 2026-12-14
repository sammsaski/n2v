"""Specifications: what a property states about a network.

A property names an input region and an unsafe set of outputs. An input of
the region whose output lies in the unsafe set is a counterexample.
"""

from n2v.specs.types import InputRegion, Spec, in_unsafe_region, unsafe_groups

__all__ = ["InputRegion", "Spec", "in_unsafe_region", "unsafe_groups"]
