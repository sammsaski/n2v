"""
SiLU as one layer.

Before opset 24, ONNX has no SiLU, and a file spells it out: x * sigmoid(x), as in
the YOLO networks. A rule for the product of two sets loses the tie between x
and sigmoid(x), and there is none for two image stars. So load_onnx puts one
nn.SiLU in the place of the product. In real arithmetic that is the same function.
"""

import torch.nn as nn

from n2v.utils.rms_norm import ChainReader, replace_chains


class _Matcher(ChainReader):
    """Finds the products x * sigmoid(x)."""

    def match(self, node):
        """(x, layer) when the node is the SiLU of x, or None."""
        for x, other in self.both_ways(self.operands(node, 'Mul')):
            if x is not None and self.of_one(other, nn.Sigmoid) is x:
                return x, nn.SiLU()
        return None


def fuse_silu(model: nn.Module) -> nn.Module:
    """Put one nn.SiLU in the place of every product x * sigmoid(x)
    (n2v.utils.rms_norm.replace_chains)."""
    return replace_chains(model, _Matcher, "silu")
