"""torch.fx tracing that keeps n2v's own layers whole.

``torch.fx.symbolic_trace`` stops at modules defined in ``torch.nn`` and traces
*through* everything else.  A :class:`~n2v.nn.kan.KANLinear` would dissolve into
the comparisons and divisions of the B-spline recursion, for which there is no
reachability rule.  This tracer treats such layers as leaves, so the reach
dispatcher sees them as single ``call_module`` nodes.
"""

import torch.fx as fx
import torch.nn as nn

from n2v.nn.kan import KANLinear

#: Layers defined in n2v that have their own reachability rule.
LEAF_TYPES = (KANLinear,)


class _Tracer(fx.Tracer):
    def is_leaf_module(self, m: nn.Module, qualname: str) -> bool:
        return isinstance(m, LEAF_TYPES) or super().is_leaf_module(m, qualname)


def symbolic_trace(model: nn.Module) -> fx.GraphModule:
    """Drop-in replacement for ``torch.fx.symbolic_trace``."""
    if isinstance(model, LEAF_TYPES):
        # the root module is always traced through, so give it a parent
        model = nn.Sequential(model)
    tracer = _Tracer()
    graph = tracer.trace(model)
    return fx.GraphModule(tracer.root, graph, type(model).__name__)
