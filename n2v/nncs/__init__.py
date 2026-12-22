"""Neural network control systems: a plant steered by a network.

`NNCS` joins a controller and a plant and gives `simulate`, `reach` and
`verify`. The plants are `LinearODE` and `NonlinearODE` in continuous time,
`DLinearODE` and `DNonlinearODE` in discrete time.
"""

from n2v.nncs.closed_loop import NNCS
from n2v.nncs.flow import reach_flow
from n2v.nncs.nonlinear import DNonlinearODE, NonlinearODE
from n2v.nncs.plants import DLinearODE, LinearODE, Plant
from n2v.nncs.results import NNCSReachResult, NNCSVerifyResult, Trajectory
from n2v.reachability.ode.flow import Segment, SetGrowthError

__all__ = ["NNCS", "LinearODE", "DLinearODE", "NonlinearODE", "DNonlinearODE", "Plant", "Segment", "reach_flow",
           "Trajectory", "NNCSReachResult", "NNCSVerifyResult", "SetGrowthError"]
