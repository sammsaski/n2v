"""
What is checked and prepared on a model before reachability analysis: the
refusal of a model in training mode, and the removal of a final softmax.

Star reachability has a sound Softmax rule (softmax_star_approx, a box
relaxation), but stripping is exact and order-preserving: it leaves argmax
and argmin unchanged and avoids the relaxation. It is valid only for
specifications over logits or argmax, not over softmax probabilities; see
strip_final_softmax.
"""

import copy
import itertools

import torch
import torch.fx
import torch.nn as nn
from onnx2torch.node_converters.dropout import OnnxDropoutDynamic

from n2v.errors import UnsupportedError

# onnx2torch converts an ONNX Softmax at opset <= 11 to OnnxSoftmaxV1V11, which
# is NOT an nn.Softmax subclass (opset >= 13 maps to nn.Softmax). Import it so
# detection/stripping recognizes that wrapper. Optional: without onnx2torch such
# a module can't appear, so the None fallback is sound (no new dep -- n2v.utils
# already imports onnx2torch via model_loader).
try:
    from onnx2torch.node_converters.activations import (
        OnnxSoftmaxV1V11 as _OnnxSoftmaxV1V11,
    )
except Exception:  # pragma: no cover - onnx2torch is optional here
    _OnnxSoftmaxV1V11 = None

# The names under which load_onnx keeps the number type of a file's input.
_DECLARED_TYPES = {'float16': torch.float16, 'float32': torch.float32, 'float64': torch.float64}

# The layers whose forward reads the training flag.
_MODE_DEPENDENT_LAYERS = (
    nn.modules.dropout._DropoutNd, nn.modules.batchnorm._BatchNorm, OnnxDropoutDynamic)


def model_number_type(model: nn.Module) -> torch.dtype:
    """The number type a model runs in: the type of its first floating
    parameter or buffer. A model with none runs in the floating type that its
    ONNX file declares for the input, and in float32 without a file."""
    tensors = itertools.chain(model.parameters(), model.buffers())
    declared = _DECLARED_TYPES.get(getattr(model, 'meta', {}).get('onnx_input_dtype'), torch.float32)
    return next((t.dtype for t in tensors if t.is_floating_point()), declared)


def model_device(model: nn.Module) -> torch.device:
    """Where a model is: the device of its first parameter or buffer, the processor for a model with none."""
    return next((t.device for t in itertools.chain(model.parameters(), model.buffers())), torch.device('cpu'))


def refuse_training_mode(model: nn.Module) -> None:
    """Refuses a model that holds a Dropout or a BatchNorm in training mode.

    n2v reaches the function of evaluation mode and never switches the mode
    of a model, on the model or on a copy. In training mode a Dropout is
    random and a BatchNorm reads the statistics of its batch and rewrites
    its running statistics, so neither is a function of one input. A model
    whose training flag is set and that holds no such layer computes the
    same function in both modes and is taken as it is."""
    names = sorted({type(module).__name__ for module in model.modules()
                    if module.training and isinstance(module, _MODE_DEPENDENT_LAYERS)})
    if names:
        raise UnsupportedError(
            f"Layers of this model are in training mode ({', '.join(names)}), where they "
            f"compute another function than their rules model. Call model.eval() first")


def refuse_changed_forward(module: nn.Module) -> None:
    """Refuses a module that computes another function than its class stands
    for: a subclass whose forward is not the forward of the class it derives
    from; a module that carries a forward on the instance; a module with a
    forward hook or a forward pre-hook, or with torch's global hooks set.

    Code that reads the layers of a network calls this on every layer and
    on every container, because a hook or a forward of a container changes
    the function too."""
    cls = type(module)
    forwards = [k for k in cls.__mro__ if k is not nn.Module and 'forward' in vars(k)]
    if len(forwards) > 1:
        stock = forwards[-1].forward
        base = next(k for k in cls.__mro__ if getattr(k, 'forward', None) is stock)
        raise UnsupportedError(
            f"{cls.__name__} is a subclass of {base.__name__} that defines its own forward; "
            f"the rule of {base.__name__} models the forward of {base.__name__} only")
    refuse_changed_call(module)


def refuse_changed_call(module: nn.Module) -> None:
    """Refuses a module whose call computes more than the forward of its
    class: a module that carries a forward on the instance, a module with a
    forward hook or a forward pre-hook, and every module while torch's global
    hooks are set."""
    cls = type(module)
    if 'forward' in vars(module):
        raise UnsupportedError(
            f"this {cls.__name__} carries a forward of its own on the instance; "
            f"the rule of {cls.__name__} models the forward of the class only")
    if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
        raise UnsupportedError(
            "torch's global forward hooks are set; they change the function of every layer, "
            "which no rule models")
    if module._forward_pre_hooks or module._forward_hooks:
        raise UnsupportedError(
            f"{cls.__name__} has a forward hook; the rule models the layer without it")


def _is_softmax_module(module: nn.Module) -> bool:
    """
    Check whether a module is a plain (non-log) softmax activation.

    Recognizes nn.Softmax and onnx2torch's OnnxSoftmaxV1V11 wrapper (the
    non-nn.Softmax module an ONNX Softmax at opset <= 11 converts to). The
    log-softmax variants are excluded: nn.LogSoftmax is not an nn.Softmax
    subclass, and the wrapper sets is_log=True.
    """
    if isinstance(module, nn.Softmax):
        return True
    if _OnnxSoftmaxV1V11 is not None and isinstance(module, _OnnxSoftmaxV1V11):
        return not getattr(module, 'is_log', False)
    return False


def _is_softmax_call_node(node) -> bool:
    """
    Check whether an fx node is a non-module softmax call (functional or method).

    Matches a call_function whose target is named 'softmax' (e.g.
    torch.softmax, F.softmax) or a call_method named 'softmax' (e.g.
    ``x.softmax(-1)``); log_softmax is excluded by the exact name. Some ONNX
    importers emit softmax this way rather than as a module. In every matched
    form the softmax input is the node's first positional arg.
    """
    op = getattr(node, 'op', None)
    target = getattr(node, 'target', None)
    if op == 'call_function':
        return getattr(target, '__name__', None) == 'softmax'
    if op == 'call_method':
        return target == 'softmax'
    return False


def has_softmax(model: nn.Module) -> bool:
    """
    Check whether a model contains any (non-log) Softmax layers.

    Recognizes nn.Softmax and onnx2torch's OnnxSoftmaxV1V11 wrapper (emitted
    for ONNX Softmax at opset <= 11), plus a non-module softmax (call_function
    or call_method node) in a torch.fx.GraphModule. LogSoftmax variants are not
    counted.

    Args:
        model: PyTorch model to inspect.

    Returns:
        True if the model contains a softmax activation; False otherwise.
    """
    if any(_is_softmax_module(module) for module in model.modules()):
        return True
    # Functional / method softmax shows up as a call node, not a module.
    if isinstance(model, torch.fx.GraphModule):
        return any(_is_softmax_call_node(n) for n in model.graph.nodes)
    return False


def _set_module_by_name(model: nn.Module, target: str, new_module: nn.Module) -> None:
    """
    Set a module in a model by its dotted name path.

    For example, target="layer1.conv" sets model.layer1.conv = new_module.
    """
    parts = target.split('.')
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _strip_graph_module_softmax(gm: 'torch.fx.GraphModule') -> None:
    """Remove a trailing Softmax node from an fx GraphModule, in place.

    Rewires the output to the softmax's input and re-lints and recompiles.
    The softmax node is erased when nothing else reads it; a node that
    another node still reads stays in the graph, off the path to the output.
    Handles module nodes (nn.Softmax or OnnxSoftmaxV1V11) and call_function /
    call_method softmax. No-op if the output isn't a softmax.
    """
    graph = gm.graph
    out_node = next(n for n in graph.nodes if n.op == 'output')
    last = out_node.args[0]
    if (getattr(last, 'op', None) == 'call_module'
            and _is_softmax_module(gm.get_submodule(last.target))):
        out_node.args = (last.args[0],)  # return the softmax's input instead
        if not last.users:
            graph.erase_node(last)
            # Replace the now-orphaned Softmax submodule with Identity so it
            # no longer shows up in model.modules().
            _set_module_by_name(gm, last.target, nn.Identity())
        graph.lint()
        gm.recompile()
    elif _is_softmax_call_node(last):
        # Functional / method softmax: its input is the first positional arg
        # (or the 'input' kwarg). Rewire the output to it and erase the node.
        softmax_input = last.args[0] if last.args else last.kwargs.get('input')
        if softmax_input is not None:
            out_node.args = (softmax_input,)
            if not last.users:
                graph.erase_node(last)
            graph.lint()
            gm.recompile()


def strip_final_softmax(model: nn.Module) -> nn.Module:
    """
    Remove a trailing Softmax layer from a model.

    Returns a deep copy with the final softmax dropped; the original is
    unchanged. Softmax is order-preserving, so this leaves argmax/argmin intact
    and exactly preserves the stripped model's logits.

    Precondition: the output spec must be over logits/argmax. Stripping is
    unsound for specs over softmax probabilities (e.g. "P(class) >= 0.9");
    verify those in-graph via softmax_star_approx instead.

    Handles torch.fx.GraphModule (onnx2torch output) and nn.Sequential; a
    subclass of nn.Sequential with a forward of its own is returned as it is,
    because its last child need not be its last operation. The
    softmax is recognized as an nn.Softmax module, an OnnxSoftmaxV1V11 wrapper
    (ONNX opset <= 11), or a call_function / call_method node; LogSoftmax is
    left in place. Returns the copy unchanged if no trailing softmax is found.

    Args:
        model: PyTorch model to preprocess.

    Returns:
        A new model in eval mode with the trailing softmax removed.
    """
    stripped = copy.deepcopy(model)
    stripped.eval()

    if isinstance(stripped, torch.fx.GraphModule):
        _strip_graph_module_softmax(stripped)
    elif isinstance(stripped, nn.Sequential) and len(stripped) > 0 \
            and type(stripped).forward is nn.Sequential.forward \
            and _is_softmax_module(stripped[-1]):
        stripped = nn.Sequential(*list(stripped)[:-1])

    stripped.eval()
    return stripped
