"""
n2v: Neural Network Verification Tool for Python/PyTorch

A formal verification tool for deep learning models, supporting reachability
analysis and robustness verification using set-based methods.

Translated from the original MATLAB NNV tool by the VeriVital research group.
"""

__version__ = "0.1.0"

from n2v import _onnx2torch  # first, see there
from n2v.errors import UnsupportedError
from n2v.sets import Star, Zono, Box, ImageStar, ImageZono, Hexatope, Octatope, HalfSpace, ProbabilisticBox, GraphStar
from n2v.nn import NeuralNetwork, ReachConfig
from n2v.nn.reach import reach
from n2v.results import ReachResult, SupportReport, VerifyResult
from n2v.specs import InputRegion, Spec
from n2v.utils.falsify import FalsifyConfig
from n2v.utils.load_vnnlib import load_vnnlib
from n2v._api.support import check_support
from n2v._api.verify import falsify, verify
from n2v._api.verify_samples import verify_samples
from n2v.probabilistic import (
    ClopperPearsonConfig,
    ClopperPearsonReachConfig,
    ConformalReachConfig,
    FlowReachConfig,
    ProbabilisticSet,
    ScenarioConfig,
    ScenarioReachConfig,
    clopper_pearson_reach,
    clopper_pearson_verify,
    conformal_reach,
    flow_reach,
    scenario_reach,
    scenario_verify,
)
from n2v import utils
from n2v import probabilistic
from n2v import nncs
from n2v import perturbations
from n2v import cbf
from n2v.config import config_context, get_config, set_lp_solver, set_parallel

__all__ = [
    # Sets
    "Star",
    "Zono",
    "Box",
    "ProbabilisticBox",
    "ProbabilisticSet",
    "ImageStar",
    "ImageZono",
    "Hexatope",
    "Octatope",
    "HalfSpace",
    "GraphStar",
    # Properties and verdicts
    "verify",
    "falsify",
    "verify_samples",
    "check_support",
    "load_vnnlib",
    "Spec",
    "InputRegion",
    "FalsifyConfig",
    "VerifyResult",
    "SupportReport",
    "UnsupportedError",
    # OO reach
    "NeuralNetwork",
    "ReachConfig",
    "reach",
    "ReachResult",
    # Probabilistic reach (model-agnostic free functions + configs)
    "flow_reach",
    "FlowReachConfig",
    "conformal_reach",
    "ConformalReachConfig",
    "clopper_pearson_reach",
    "ClopperPearsonReachConfig",
    "clopper_pearson_verify",
    "ClopperPearsonConfig",
    "scenario_reach",
    "ScenarioReachConfig",
    "scenario_verify",
    "ScenarioConfig",
    # Sub-packages
    "utils",
    "probabilistic",
    "nncs",
    "perturbations",
    "cbf",
    # Settings
    "set_parallel",
    "set_lp_solver",
    "get_config",
    "config_context",
]
