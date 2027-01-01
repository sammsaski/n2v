"""
Function and method calls of a PyTorch model, as layers.

torch.fx records ``x + self.fc(x)``, ``torch.cat((a, b), 1)`` and
``x.softmax(-1)`` as calls. The reachability rules belong to layers. The loader
of ONNX files makes a layer of every operation, so the exported network has
rules for all of them. ``calls_as_layers`` does the same for a traced PyTorch
model: it puts the layer of the loader in the place of the call, with the same
operands in the same order.

A call is only replaced when the layer computes the same function. Every entry
of ``_LAYERS`` lists the parameters of the call that it knows. A call with any
other argument (``alpha=2``, ``rounding_mode``, ``out=``) stays as it is, and the
walk refuses it.

``a += b`` writes into the memory of ``a``. It is replaced by a sum when no value
from before the statement that may share this memory is read after it. Otherwise
the call stays, and the walk refuses it. ``a.data``, ``a.real`` and ``a.T`` are
further names of that memory, so a write through one of them is recorded as a
write as well.
"""

import itertools
import operator
from numbers import Real
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils._pytree as pytree
from torch import fx

from onnx2torch.node_converters.activations import OnnxErf
from onnx2torch.node_converters.binary_math_operations import OnnxBinaryMathOperation
from onnx2torch.node_converters.clip import OnnxClip
from onnx2torch.node_converters.concat import OnnxConcat
from onnx2torch.node_converters.functions import OnnxFunction
from onnx2torch.node_converters.matmul import OnnxMatMul
from onnx2torch.node_converters.neg import OnnxNeg
from onnx2torch.node_converters.pow import OnnxPow, OnnxSqrt
from onnx2torch.node_converters.reciprocal import OnnxReciprocal
from onnx2torch.node_converters.reduce import OnnxReduceStaticAxes, OnnxReduceSumStaticAxes
from onnx2torch.node_converters.squeeze import OnnxSqueezeStaticAxes
from onnx2torch.node_converters.transpose import OnnxTranspose
from onnx2torch.node_converters.unsqueeze import OnnxUnsqueezeStaticAxes

from n2v.errors import UnsupportedError
from n2v.utils.model_preprocessing import model_number_type


_IN_PLACE_OPERATORS = ('iadd', 'isub', 'imul', 'itruediv', 'ifloordiv', 'imod', 'ipow', 'imatmul',
                       'iand', 'ior', 'ixor', 'ilshift', 'irshift')
# What torch.fx itself keeps on a proxy.
_PROXY_FIELDS = ('tracer', 'node', 'root', 'attr', '_node')


class InPlaceProxy(fx.Proxy):
    """Records ``a += b`` as the in-place call that it is. torch.fx records it as
    ``a + b``, and another name of the memory of ``a`` keeps its old value in
    that graph.

    ``a.data``, ``a.real`` and ``a.T`` are such names, so an attribute of a proxy
    records its writes too. ``a.data = b`` is refused: torch.fx keeps the new
    value on the proxy and leaves it out of the graph.
    """

    def __getattr__(self, name: str) -> 'InPlaceAttribute':
        return InPlaceAttribute(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _PROXY_FIELDS:
            object.__setattr__(self, name, value)
        elif not _ends_a_write(value, self, name):
            raise UnsupportedError(
                f"the forward of the network assigns to .{name} of the value {self.node.name!r}. "
                f"Give the new value a name of its own")


class InPlaceAttribute(fx.proxy.Attribute, InPlaceProxy):
    """An attribute of a proxy, with the writes of an :class:`InPlaceProxy`."""


def _ends_a_write(value: Any, owner: fx.Proxy, name: str) -> bool:
    """Whether ``owner.name = value`` is the last step of ``owner.name += b``.
    Python assigns the result of the write, which is recorded, to the attribute
    again."""
    write = value.node if isinstance(value, fx.Proxy) else None
    if write is None or write.op != 'call_function' or not write.args \
            or getattr(write.target, '__name__', '') not in _IN_PLACE_OPERATORS:
        return False
    written = write.args[0]
    return isinstance(written, fx.Node) and written.op == 'call_function' and written.target is getattr \
        and written.args == (owner.node, name)


def _record_in_place(function: Callable) -> Callable:
    def record(self, other):
        return self.tracer.create_proxy('call_function', function, (self, other), {})
    return record


for _name in _IN_PLACE_OPERATORS:
    setattr(InPlaceProxy, f'__{_name}__', _record_in_place(getattr(operator, _name)))


_Layer = Tuple[nn.Module, List]


def _binary(word: str) -> Callable[..., Optional[_Layer]]:
    def build(input, other, *, alpha=1) -> Optional[_Layer]:
        return (OnnxBinaryMathOperation(operation_type=word), [input, other]) if alpha == 1 else None
    return build


def _unary(module: Callable[[], nn.Module]) -> Callable[..., _Layer]:
    return lambda input: (module(), [input])


def _swapped_difference(input, other, *, alpha=1) -> Optional[_Layer]:
    return (OnnxBinaryMathOperation(operation_type='Sub'), [other, input]) if alpha == 1 else None


def _softmax(input, dim=None, _stacklevel=3, dtype=None) -> Optional[_Layer]:
    return (nn.Softmax(dim=dim), [input]) if isinstance(dim, int) and dtype is None else None


def _method_softmax(input, dim) -> Optional[_Layer]:
    return _softmax(input, dim)


def _concat(tensors, dim=0) -> Optional[_Layer]:
    if not isinstance(tensors, (list, tuple)) or not tensors or not isinstance(dim, int):
        return None
    return OnnxConcat(axis=dim), list(tensors)


def _is_bound(value) -> bool:
    return value is None or (isinstance(value, Real) and not isinstance(value, bool))


def _clamp(input, min=None, max=None) -> Optional[_Layer]:
    return (OnnxClip(min_val=min, max_val=max), [input]) if _is_bound(min) and _is_bound(max) else None


def _relu(input, inplace=False) -> _Layer:
    return nn.ReLU(inplace=inplace), [input]


def _leaky_relu(input, negative_slope=0.01, inplace=False) -> _Layer:
    return nn.LeakyReLU(negative_slope, inplace=inplace), [input]


def _silu(input, inplace=False) -> _Layer:
    return nn.SiLU(inplace=inplace), [input]


def _gelu(input, *, approximate='none') -> _Layer:
    return nn.GELU(approximate=approximate), [input]


def _flatten(input, start_dim=0, end_dim=-1) -> _Layer:
    return nn.Flatten(start_dim, end_dim), [input]


def _hardtanh(input, min_val=-1.0, max_val=1.0, inplace=False) -> _Layer:
    return nn.Hardtanh(min_val, max_val, inplace=inplace), [input]


def _relu6(input, inplace=False) -> _Layer:
    return nn.ReLU6(inplace=inplace), [input]


def _axes(dim) -> Optional[List[int]]:
    dims = [dim] if isinstance(dim, int) else dim
    return list(dims) if isinstance(dims, (list, tuple)) and dims and all(isinstance(d, int) for d in dims) else None


def _mean(input, dim=None, keepdim=False) -> Optional[_Layer]:
    axes = _axes(dim)
    return None if axes is None else (
        OnnxReduceStaticAxes(operation_type='ReduceMean', axes=axes, keepdims=int(keepdim)), [input])


def _sum(input, dim=None, keepdim=False) -> Optional[_Layer]:
    axes = _axes(dim)
    return None if axes is None else (OnnxReduceSumStaticAxes(axes=axes, keepdims=int(keepdim)), [input])


def _permute(input, *dims) -> Optional[_Layer]:
    order = _axes(dims[0] if len(dims) == 1 else dims)
    return None if order is None else (OnnxTranspose(perm=[d % len(order) for d in order]), [input])


def _unsqueeze(input, dim) -> Optional[_Layer]:
    return (OnnxUnsqueezeStaticAxes(axes=[dim]), [input]) if isinstance(dim, int) else None


def _squeeze(input, dim) -> Optional[_Layer]:
    axes = _axes(dim)
    return None if axes is None else (OnnxSqueezeStaticAxes(axes=axes), [input])


def _max_pool(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False,
              return_indices=False) -> Optional[_Layer]:
    if return_indices:
        return None
    return nn.MaxPool2d(kernel_size, stride, padding, dilation, ceil_mode=ceil_mode), [input]


def _avg_pool(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
              divisor_override=None) -> _Layer:
    return nn.AvgPool2d(kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override), [input]


def _global_pool(input, output_size) -> _Layer:
    return nn.AdaptiveAvgPool2d(output_size), [input]


def _power(input, exponent) -> _Layer:
    return OnnxPow(), [input, exponent]


def _square(input) -> _Layer:
    return OnnxPow(), [input, 2]


def _product(input, other) -> _Layer:
    return OnnxMatMul(), [input, other]


def _function(name: str) -> Callable[..., _Layer]:
    return _unary(lambda: OnnxFunction(name))


# The layer of a call, by the function, or by the name of the tensor method.
_LAYERS: Dict[object, Callable[..., Optional[_Layer]]] = {
    operator.add: _binary('Add'), torch.add: _binary('Add'), 'add': _binary('Add'),
    operator.sub: _binary('Sub'), torch.sub: _binary('Sub'), torch.subtract: _binary('Sub'), 'sub': _binary('Sub'),
    torch.rsub: _swapped_difference,
    operator.mul: _binary('Mul'), torch.mul: _binary('Mul'), torch.multiply: _binary('Mul'), 'mul': _binary('Mul'),
    operator.truediv: _binary('Div'), torch.div: _binary('Div'), torch.divide: _binary('Div'),
    torch.true_divide: _binary('Div'), 'div': _binary('Div'),
    operator.neg: _unary(OnnxNeg), torch.neg: _unary(OnnxNeg), 'neg': _unary(OnnxNeg),
    operator.pow: _power, torch.pow: _power, 'pow': _power, torch.square: _square, 'square': _square,
    operator.matmul: _product, torch.matmul: _product, 'matmul': _product,
    torch.bmm: _product, 'bmm': _product, torch.mm: _product, 'mm': _product,
    torch.cat: _concat, torch.concat: _concat, torch.concatenate: _concat,
    torch.clamp: _clamp, torch.clip: _clamp, 'clamp': _clamp, 'clip': _clamp,
    F.relu: _relu, torch.relu: _unary(nn.ReLU), 'relu': _unary(nn.ReLU),
    F.leaky_relu: _leaky_relu, F.hardtanh: _hardtanh, F.relu6: _relu6,
    F.gelu: _gelu, F.silu: _silu,
    torch.sigmoid: _unary(nn.Sigmoid), 'sigmoid': _unary(nn.Sigmoid),
    torch.tanh: _unary(nn.Tanh), 'tanh': _unary(nn.Tanh),
    torch.flatten: _flatten, 'flatten': _flatten,
    F.softmax: _softmax, torch.softmax: _method_softmax, 'softmax': _method_softmax,
    torch.sqrt: _unary(OnnxSqrt), 'sqrt': _unary(OnnxSqrt),
    torch.reciprocal: _unary(OnnxReciprocal), 'reciprocal': _unary(OnnxReciprocal),
    torch.erf: _unary(OnnxErf), 'erf': _unary(OnnxErf),
    torch.sin: _function('Sin'), 'sin': _function('Sin'), torch.cos: _function('Cos'), 'cos': _function('Cos'),
    torch.sign: _function('Sign'), 'sign': _function('Sign'),
    torch.mean: _mean, 'mean': _mean, torch.sum: _sum, 'sum': _sum,
    torch.permute: _permute, 'permute': _permute,
    torch.unsqueeze: _unsqueeze, 'unsqueeze': _unsqueeze, torch.squeeze: _squeeze, 'squeeze': _squeeze,
    F.max_pool2d: _max_pool, F.avg_pool2d: _avg_pool, F.adaptive_avg_pool2d: _global_pool,
}


# The calls that write their result into their first operand, and the call that
# returns the same result as a new tensor. A call with ``inplace=True`` does the
# same.
_IN_PLACE = {
    torch.relu_: torch.relu, 'relu_': torch.relu,
    operator.iadd: operator.add, 'add_': operator.add,
    operator.isub: operator.sub, 'sub_': operator.sub,
    operator.imul: operator.mul, 'mul_': operator.mul,
    operator.itruediv: operator.truediv, 'div_': operator.truediv,
}

# Layers whose result never shares memory with their input. Of any other layer
# or call the result may be a view of what it reads.
_NEW_MEMORY = {
    nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm,
    nn.MaxPool2d, nn.AvgPool2d, nn.ReLU, nn.LeakyReLU, nn.Sigmoid, nn.Tanh, nn.GELU, nn.SiLU, nn.Softmax,
    OnnxBinaryMathOperation, OnnxMatMul, OnnxConcat, OnnxNeg, OnnxPow,
}


def writes_in_place(node: fx.Node) -> bool:
    """Whether the call writes its result into its first operand."""
    return node.op in ('call_function', 'call_method') and (
        node.target in _IN_PLACE or getattr(node.target, '__name__', '') in _IN_PLACE_OPERATORS
        or node.kwargs.get('inplace', False) is True
        or (isinstance(node.target, str) and node.target.endswith('_') and not node.target.endswith('__')))


def _memory(tensor: torch.Tensor):
    """The memory of a tensor, the same for all tensors that share it."""
    return tensor.untyped_storage().data_ptr() if tensor.layout is torch.strided else id(tensor)


class MemoryWatch(fx.Interpreter):
    """Runs a graph and finds the first call that writes into memory which a later node still reads, or which belongs
    to a stored tensor. Whoever follows one value per node would give the later node the value from before the write.

    The names of the calls do not show every write: `torch._foreach_mul_([a.data], 2)` names no operand. torch counts
    the writes into a tensor. Its views share that counter, but `a.data` has one of its own, so all tensors at the
    address of a counted write are taken as written.
    """

    def __init__(self, module: fx.GraphModule):
        super().__init__(module)
        # The writer, and the node whose value it changes.
        self.overwrote: Optional[Tuple[fx.Node, fx.Node]] = None
        self._stored = {_memory(t) for t in itertools.chain(module.parameters(), module.buffers()) if t.numel()}

    def run_node(self, n: fx.Node) -> Any:
        """Run one node, with a look at the values that `env` still holds."""
        held = [(node, t, t._version) for node, value in self.env.items()
                for t in pytree.tree_leaves(value) if isinstance(t, torch.Tensor) and t.numel()]
        result = super().run_node(n)
        if self.overwrote is None:
            written = {_memory(t) for _, t, version in held if t._version != version}
            done = self.user_to_last_uses.get(n, ())
            self.overwrote = next(((n, node) for node, t, _ in held if written and _memory(t) in written
                                   and (node not in done or _memory(t) in self._stored)), None)
        return result


def _layer_of(node: fx.Node, shape_values: set) -> Optional[_Layer]:
    """The layer that computes the same as the call, and its operands, or None.
    A number read from a shape is no operand."""
    build = _LAYERS.get(_IN_PLACE.get(node.target, node.target))
    if build is None:
        return None
    try:
        layer = build(*node.args, **node.kwargs)
    except TypeError:       # an argument that the entry does not know
        return None
    if layer is None or not node.all_input_nodes \
            or any(source not in layer[1] for source in node.all_input_nodes):
        return None         # a traced value among the settings of the layer
    for operand in layer[1]:
        if isinstance(operand, fx.Node):
            if operand.name in shape_values:
                return None
        elif not isinstance(operand, Real) or isinstance(operand, bool):
            return None
    return layer


def _layers_of_calls(graph_module: fx.GraphModule, constants: set, shape_values: set) -> Dict[str, _Layer]:
    """The layer and the operands of every call that has them, by the name of its node."""
    modules = dict(graph_module.named_modules())
    found: Dict[str, _Layer] = {}
    order = {node: place for place, node in enumerate(graph_module.graph.nodes)}
    memory: Dict[fx.Node, set] = {}     # the nodes whose memory a value may lie in
    for node in order:
        layer = None
        if node.op in ('call_function', 'call_method') and node.name not in constants:
            layer = _layer_of(node, shape_values)
        module = modules.get(node.target) if node.op == 'call_module' else layer and layer[0]
        writes = writes_in_place(node)
        if (type(module) in _NEW_MEMORY and not getattr(module, 'inplace', False)) and not writes \
                or not node.all_input_nodes:
            memory[node] = {node}
        elif node.name in shape_values:
            memory[node] = set()
        else:
            memory[node] = set().union(*(memory[source] for source in node.all_input_nodes))
        if layer is None or (writes and not _is_unseen_write(node, layer[1], order, memory)):
            continue
        if writes and getattr(module, 'inplace', False):
            module.inplace = False      # nobody reads the memory that the call writes
        if writes:
            memory[node] = {node}       # and its result is the only name of that memory from here on
        found[node.name] = layer
    return found


def _is_unseen_write(node: fx.Node, operands: List, order: Dict[fx.Node, int],
                     memory: Dict[fx.Node, set]) -> bool:
    """Whether an in-place call changes no value that is read after it, no
    stored tensor and no input of the network."""
    written, *others = operands
    if not isinstance(written, fx.Node) or any(root.op in ('placeholder', 'get_attr') for root in memory[written]):
        return False
    if any(isinstance(other, fx.Node) and other is not written and memory[other] & memory[written] for other in others):
        return False
    return not any(value is not node and roots & memory[written]
                   and any(order[user] > order[node] for user in value.users)
                   for value, roots in memory.items())


_CASTS = {'float': torch.float32, 'double': torch.float64, 'half': torch.float16, 'bfloat16': torch.bfloat16}


def _number_types(graph_module: fx.GraphModule) -> Dict[fx.Node, Optional[torch.dtype]]:
    """The number type of every node, None where the graph does not show it. The
    inputs have the type in which n2v runs the network, which a trace keeps in
    its ``meta``, because a tensor that forward does not read is not in the graph."""
    def of(values):
        return next((t.dtype for t in values if t.is_floating_point() and t.ndim), None)

    whole = getattr(graph_module, 'meta', {}).get('number_type') or model_number_type(graph_module)
    types, single = {}, set()           # the single stored numbers: torch gives a result the type of the other operand
    for node in graph_module.graph.nodes:
        inputs = node.all_input_nodes
        before = {types[source] for source in inputs if source not in single} or {types[source] for source in inputs}
        found = before.pop() if len(before) == 1 else None
        if node.op == 'placeholder':
            found = whole
        elif node.op == 'get_attr':
            value = operator.attrgetter(node.target)(graph_module)
            found = value.dtype if torch.is_tensor(value) else None
            if found is None or not value.is_floating_point() or not value.ndim:
                single.add(node)
        elif node.op == 'call_module':
            layer = graph_module.get_submodule(node.target)
            found = of(itertools.chain(layer.parameters(), layer.buffers())) or found
        elif node.op == 'call_method' and node.target in _CASTS:
            found = _CASTS[node.target]
        elif any(isinstance(value, torch.dtype) for value in [*node.args, *node.kwargs.values()]):
            found = next(value for value in [*node.args, *node.kwargs.values()] if isinstance(value, torch.dtype))
        elif node.target in ('to', 'type', 'type_as'):
            found = None
        types[node] = found
    return types


def _number(value, types: List[Optional[torch.dtype]], node: fx.Node) -> torch.Tensor:
    """A number of a call as torch uses it next to operands of these types."""
    exact = torch.tensor(value, dtype=torch.float64)
    kind = types[0] if len(set(types)) == 1 else None
    if kind in (torch.float32, torch.float64):
        return exact.to(kind)
    if exact.to(torch.float16) == exact and exact.to(torch.bfloat16) == exact:      # the same number in every type
        return exact
    raise UnsupportedError(
        f"the number {value} in the call {node.name!r} meets operands of the type "
        f"{', '.join(str(t).removeprefix('torch.') for t in types) or 'unknown'}, where torch may round it in more "
        f"than one way; store it as a buffer of the network")


def calls_as_layers(graph_module: fx.GraphModule, constants: set, shape_values: set) -> fx.GraphModule:
    """
    The graph with a layer in the place of every call that has one.

    A number among the operands (``0.1 * x``) becomes a stored constant in the
    number type of the other operand, because torch rounds it to that type.

    Args:
        graph_module: The traced network. It is not changed.
        constants: The names of the nodes that do not depend on the input.
        shape_values: The names of the nodes that hold a shape or a number computed from one.

    Returns:
        A new graph module that shares the layers of the given one, or the given
        one when no call has a layer.

    Raises:
        UnsupportedError: A number has a type that the graph does not show, and it is another number in another type.
    """
    found = _layers_of_calls(graph_module, constants, shape_values)
    if not found:
        return graph_module

    types = _number_types(graph_module)
    # A graph that went through here before keeps its layers and its numbers.
    kept = getattr(graph_module, '_call_layers', None)          # a plain Module, as torch.fx copies it
    layers, stored = nn.ModuleDict(dict(kept.named_children()) if kept is not None else {}), []
    numbers = sum(name.startswith('_call_number_') for name, _ in graph_module.named_buffers(recurse=False))
    graph, copies = fx.Graph(), {}
    for node in graph_module.graph.nodes:
        if node.name not in found:
            copies[node] = graph.node_copy(node, lambda source: copies[source])
            continue
        module, operands = found[node.name]
        args = []
        for operand in operands:
            if isinstance(operand, fx.Node):
                args.append(copies[operand])
            else:
                args.append(graph.get_attr(f'_call_number_{numbers + len(stored)}'))
                stored.append(_number(operand, [types[o] for o in operands if isinstance(o, fx.Node)], node))
        name = f'{len(layers)}_{node.name}'
        layers[name] = module
        copies[node] = graph.create_node('call_module', f'_call_layers.{name}', tuple(args), {}, name=node.name)

    root = nn.Module()
    root.training = graph_module.training
    for name, child in graph_module.named_children():
        if name != '_call_layers':
            root.add_module(name, child)
    for name, value in graph_module.named_parameters(recurse=False):
        root.register_parameter(name, value)
    for name, value in graph_module.named_buffers(recurse=False):
        root.register_buffer(name, value)
    root.add_module('_call_layers', layers.train(graph_module.training))
    for index, value in enumerate(stored, numbers):
        root.register_buffer(f'_call_number_{index}', value)
    result = fx.GraphModule(root, graph, type(graph_module).__name__)
    result.meta.update(getattr(graph_module, 'meta', {}))
    return result
