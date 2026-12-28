"""Neural network control systems: a plant steered by a network.

`NNCS` joins a controller and a plant and gives `simulate`, `reach` and
`verify`. The plants are `LinearODE` (continuous time) and `DLinearODE`
(discrete time).
"""

from n2v.nncs.closed_loop import NNCS
from n2v.nncs.plants import DLinearODE, LinearODE, Plant, Segment
from n2v.nncs.results import NNCSReachResult, NNCSVerifyResult, Trajectory

__all__ = ["NNCS", "LinearODE", "DLinearODE", "Plant", "Segment", "Trajectory",
           "NNCSReachResult", "NNCSVerifyResult"]
