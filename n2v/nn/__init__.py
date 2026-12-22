"""
Neural network verification module.

Provides PyTorch model wrappers for reachability analysis.

The primary API is the NeuralNetwork class, which wraps PyTorch models
and provides the reach() method for reachability analysis.
"""

from n2v.nn.neural_network import NeuralNetwork
from n2v.nn.kan import KAN, KANLinear
from n2v.nn.kan_verify import KANVerifyResult, verify_kan
from n2v.nn import kan_crown
from n2v.nn.reach import ReachConfig
from n2v.nn.graph_neural_network import (
    GraphNeuralNetwork, SubgraphResult, VerifyResult,
)

__all__ = [
    "NeuralNetwork", "ReachConfig",
    "KAN", "KANLinear", "verify_kan", "KANVerifyResult", "kan_crown",
    "GraphNeuralNetwork", "SubgraphResult", "VerifyResult",
]
