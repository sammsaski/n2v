"""Does a trace compute what the network computes?

torch.fx runs the forward of a network with a stand-in for the input, which is no tensor. A forward that asks for the
type of its input (``isinstance(x, torch.Tensor)``, ``hasattr``) or catches an exception of the stand-in can take
another way there, and the graph is then another network. `require_same_calls` runs the network and its graph once on
the same input and compares the calls of torch that work on it. The values of the input decide nothing, so a branch is
found also where it changes the output on a small part of the inputs only. A call that takes a number out of a tensor
counts too, because a branch can follow it.
"""

import itertools
from typing import Iterable, Tuple

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

from n2v.errors import UnsupportedError
from n2v.utils.model_preprocessing import model_device, model_number_type

# Questions about the type and the shape of a tensor. The answer is the same for every input of a set, and it shows
# where it is used. Every other call that returns no tensor may read values, so it is recorded.
_ABOUT_THE_TYPE = {'dim', 'ndimension', 'size', 'numel', 'nelement', '__len__', 'type', 'result_type', 'get_device',
                   'is_floating_point', 'is_complex', 'is_signed', 'is_contiguous', 'stride', 'storage_offset',
                   'element_size'}


class _Calls(TorchFunctionMode):
    """Records every call that works on the input or on what was computed from it: its name, its arguments, and which
    earlier results it reads. Calls on stored tensors alone are not recorded, because a trace may have made them once
    and stored their result; the result counts by its values where a recorded call reads it."""

    def __init__(self, x: torch.Tensor):
        super().__init__()
        self.place, self.kept, self.calls = {id(x): 0}, [x], []

    def _word(self, value):
        if isinstance(value, torch.Tensor):
            place = self.place.get(id(value))
            return ("stored", value) if place is None else ("computed", place)
        if isinstance(value, (list, tuple)):
            return [self._word(v) for v in value]
        if isinstance(value, dict):
            return [(key, self._word(value[key])) for key in sorted(value, key=str)]
        if isinstance(value, slice):
            return ["slice", *(self._word(v) for v in (value.start, value.stop, value.step))]
        if value is None or isinstance(value, (bool, int, float, complex, str, torch.dtype)) or value is Ellipsis:
            return type(value).__name__, value
        return type(value).__name__

    def _keep(self, value):
        """Give each tensor of a result the next place. True when it holds one."""
        if isinstance(value, torch.Tensor):
            self.place[id(value)] = len(self.kept)
            self.kept.append(value)             # as long as it lives, no other tensor gets its id
            return True
        return isinstance(value, (list, tuple)) and any([self._keep(v) for v in value])

    def _reads_input(self, value):
        if isinstance(value, torch.Tensor):
            return id(value) in self.place
        if isinstance(value, dict):
            value = value.values()
        return isinstance(value, (list, tuple, type({}.values()))) and any(self._reads_input(v) for v in value)

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if not self._reads_input(args) and not self._reads_input(kwargs):
            return function(*args, **kwargs)
        name = getattr(function, '__name__', str(function))
        read, attribute = [self._word(args), self._word(kwargs)], name == '__get__'
        if attribute:                           # its name is in the descriptor
            name = getattr(getattr(function, '__self__', None), '__name__', name)
        result = function(*args, **kwargs)
        if self._keep(result) or result is None or not (attribute or name in _ABOUT_THE_TYPE):
            self.calls.append((name, read))
        return result


def _same(first, second) -> bool:
    """Whether two records agree. Stored tensors are compared by their values."""
    if isinstance(first, torch.Tensor) or isinstance(second, torch.Tensor):
        if first is second:
            return True
        if not (isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor)):
            return False
        if first.shape != second.shape or first.dtype != second.dtype:
            return False
        return bool(((first == second) | ((first != first) & (second != second))).all())
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(_same(a, b) for a, b in zip(first, second))
    return first == second or (first != first and second != second)


def _record(network: nn.Module, x: torch.Tensor):
    x = x.clone()
    with torch.no_grad(), _Calls(x) as calls:
        output = network(x)
    return [*calls.calls, ("output", calls._word(output))]


def require_same_calls(network: nn.Module, graph: nn.Module, shapes: Iterable[Tuple[int, ...]]) -> None:
    """Refuse a graph that calls other functions of torch than the network it was traced from.

    `shapes` are shapes that the input tensor may have. The first one on which the network runs is used.

    Raises:
        UnsupportedError: The calls differ, or the network runs on none of the shapes.
    """
    if network is graph:
        return
    kinds, shapes, problem = dict.fromkeys((model_number_type(network), torch.float32)), list(shapes), None
    for kind, shape in itertools.product(kinds, shapes):
        x = torch.rand(shape, dtype=kind, generator=torch.Generator().manual_seed(0)).to(model_device(network))
        try:
            wanted = _record(network, x)
        except Exception as error:  # noqa: BLE001 - not the shape or the type that this network takes
            problem = problem or error
            continue
        try:
            same = _same(wanted, _record(graph, x))
        except Exception:  # noqa: BLE001 - the network runs and its graph does not
            same = False
        if not same:
            raise UnsupportedError(
                f"the trace of {type(network).__name__} computes another function than the network: its forward takes "
                f"another way for the stand-in of torch.fx than for a tensor, for example behind isinstance, hasattr "
                f"or try. Write the forward without that question")
        return
    if shapes:
        raise UnsupportedError(
            f"{type(network).__name__} does not run on an input of the shape {' or '.join(map(str, shapes))}, so its "
            f"trace cannot be compared with it: {' '.join(str(problem).split())[:200]}")
