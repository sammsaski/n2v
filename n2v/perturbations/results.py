"""The answer of `verify` of a perturbation."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True, eq=False)
class PerturbationResult:
    """Whether a network has the property for every perturbed image.

    Attributes:
        verdict: 'UNSAT': the property holds for every value of the
            parameter. 'SAT': one perturbed image breaks it, and it is
            attached. 'UNKNOWN': neither was established.
        reason: One line that says what the verdict rests on.
        parameter: For a SAT the value of the parameter that breaks the
            property, in an occlusion the position (row, column) of the
            patch. None otherwise.
        image: For a SAT the perturbed image (channels, height, width), as
            the network takes it. None otherwise.
        open: For an UNKNOWN the parts of the range (low, high) without a
            proof, in an occlusion the positions. Every other value is
            proved.
        num_sets: How many sets went through the network.
        seconds: The wall time of the call.
    """
    verdict: str
    reason: str
    parameter: object
    image: Optional[np.ndarray]
    open: Tuple
    num_sets: int
    seconds: float

    def __str__(self) -> str:
        return f"{self.verdict}: {self.reason} ({self.num_sets} sets, {self.seconds:.2f} s)"
