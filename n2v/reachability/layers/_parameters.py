"""The parameters of a layer as the set arithmetic reads them. Used by the
rules of the convolution and the transposed convolution and by the bound
precomputation."""

from typing import Optional, Tuple

import torch
import torch.nn as nn


def float64_params(layer: nn.Module) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The layer's weight and bias as CPU float64 tensors (bias may be None).

    Widening float32 parameters to float64 is exact, so the set arithmetic
    that uses them runs on the same network the layer computes."""
    weight = layer.weight.detach().to(device='cpu', dtype=torch.float64)
    bias = (layer.bias.detach().to(device='cpu', dtype=torch.float64)
            if layer.bias is not None else None)
    return weight, bias
