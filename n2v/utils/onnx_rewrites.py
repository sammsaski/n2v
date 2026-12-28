"""
Nodes of an ONNX graph written in another form.

A few forms that ONNX allows have no converter, no rule, or a looser rule
than an equal form has. `spell_out` puts the equal form in their place before
the conversion. Each step keeps the function of the graph over the real
numbers; load_onnx then compares the module with onnxruntime on the file as it
was.

- The padding that `auto_pad` leaves to the reader is written as numbers, for a
  Conv or a MaxPool whose image has a fixed size.
- A ReduceSum without axes gets the list of all axes.
- An Expand to a fixed shape is a product with a tensor of ones.
- x * x is x^2: the product rule reads its operands as two values.
- A graph output that is a constant, as the Shape of an input of fixed shape,
  is a linear map of the input with the weight zero, so that it has a set.
"""

import numpy as np
from onnx import TensorProto, helper, numpy_helper, shape_inference

from n2v.errors import UnsupportedError

_FLOATS = (TensorProto.FLOAT, TensorProto.DOUBLE)


class _Graph:
    """The names, shapes and constants of a graph that is being changed."""

    def __init__(self, model):
        self.graph = model.graph
        self.opset = max((o.version for o in model.opset_import if o.domain in ('', 'ai.onnx')), default=0)
        try:
            inferred = shape_inference.infer_shapes(model).graph
        except Exception:  # noqa: BLE001 - no shapes; the steps that need one leave the node
            inferred = model.graph
        self._types = {value.name: value.type.tensor_type for value in
                       (*inferred.input, *inferred.value_info, *inferred.output)}
        self.constants = {init.name: init for init in self.graph.initializer}
        for node in self.graph.node:
            if node.op_type == 'Constant' and node.attribute[0].name == 'value':
                self.constants[node.output[0]] = node.attribute[0].t
        self.used = {name for node in self.graph.node for name in (*node.input, *node.output)}
        self.used.update(self._types, self.constants)

    def shape(self, name):
        """The shape of a value, None when an axis or the rank is open."""
        if name in self.constants:
            return tuple(self.constants[name].dims)
        found = self._types.get(name)
        if found is None or not found.HasField('shape'):
            return None
        dims = tuple(d.dim_value if d.HasField('dim_value') else 0 for d in found.shape.dim)
        return dims if all(d > 0 for d in dims) else None

    def element(self, name):
        """The number type of a value, 0 when it is not known."""
        if name in self.constants:
            return self.constants[name].data_type
        return self._types[name].elem_type if name in self._types else 0

    def new_name(self, base):
        """A name that no value of the graph has."""
        while base in self.used:
            base += "_"
        self.used.add(base)
        return base

    def store(self, base, array):
        """A new initializer, by its name."""
        name = self.new_name(base)
        self.graph.initializer.append(numpy_helper.from_array(np.asarray(array), name))
        return name


def _set(node, **attributes):
    """Set attributes of a node; None removes one."""
    kept = [a for a in node.attribute if a.name not in attributes]
    del node.attribute[:]
    node.attribute.extend(kept)
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attributes.items() if v is not None)


def _become(node, op_type, inputs, **attributes):
    """Make a node another one with the same output."""
    node.op_type = op_type
    del node.input[:], node.attribute[:]
    node.input.extend(inputs)
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attributes.items())


def _spell_out_padding(node, graph) -> None:
    """The pads that auto_pad SAME_UPPER or SAME_LOWER stands for: along each
    axis the output has ceil(size / stride) entries, and an odd total has its
    extra entry at the end or at the start."""
    read = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    auto = read.get('auto_pad', b'NOTSET')
    if auto not in (b'SAME_UPPER', b'SAME_LOWER'):
        return
    shape = graph.shape(node.input[0])
    weight = graph.shape(node.input[1]) if node.op_type == 'Conv' else None
    kernel = read.get('kernel_shape') or (None if weight is None else weight[2:])
    if shape is None or kernel is None or any(d != 1 for d in read.get('dilations', ())):
        return
    ends = []
    for size, k, stride in zip(shape[2:], kernel, read.get('strides') or [1] * len(kernel)):
        total = max((-(-size // stride) - 1) * stride + k - size, 0)
        ends.append((total // 2, total - total // 2))
    if auto == b'SAME_LOWER':
        ends = [pair[::-1] for pair in ends]
    _set(node, auto_pad=None, pads=[pair[0] for pair in ends] + [pair[1] for pair in ends])


def _spell_out_axes(node, graph) -> None:
    """The axes of a ReduceSum that names none: an input since opset 13, an
    attribute before."""
    read = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    axes = node.input[1] if len(node.input) > 1 else ''
    if 'axes' in read or (axes and graph.shape(axes) != (0,) and not (
            axes in graph.constants and 0 in graph.constants[axes].dims)):
        return
    if read.get('noop_with_empty_axes', 0):
        _become(node, 'Identity', [node.input[0]])
        return
    shape = graph.shape(node.input[0])
    if shape is None:
        return
    if graph.opset < 13:
        node.attribute.append(helper.make_attribute('axes', list(range(len(shape)))))
        return
    every = graph.store('every_axis', np.arange(len(shape), dtype=np.int64))
    del node.input[1:]
    node.input.append(every)


def _expand_by_ones(node, graph) -> None:
    """Expand repeats its input along the axes of length 1, as a product
    with ones does."""
    element = graph.element(node.input[0])
    if node.input[1] not in graph.constants or element not in _FLOATS:
        return
    wanted = numpy_helper.to_array(graph.constants[node.input[1]])
    ones = np.ones([int(n) for n in wanted], dtype=helper.tensor_dtype_to_np_dtype(element))
    _become(node, 'Mul', [node.input[0], graph.store('ones', ones)])


def _square(node, graph) -> None:
    """x * x is x^2."""
    element = graph.element(node.input[0])
    if node.input[0] == node.input[1] and node.input[0] not in graph.constants and element in _FLOATS:
        two = np.array(2.0, dtype=helper.tensor_dtype_to_np_dtype(element))
        _become(node, 'Pow', [node.input[0], graph.store('two', two)])


_STEPS = {'Conv': _spell_out_padding, 'MaxPool': _spell_out_padding, 'ReduceSum': _spell_out_axes,
          'Expand': _expand_by_ones, 'Mul': _square}


def _constant_outputs(model) -> None:
    """Every graph output that is a constant as a linear map of the input."""
    graph = _Graph(model)
    inputs = [value for value in model.graph.input if value.name not in graph.constants]
    for output in model.graph.output:
        if output.name not in graph.constants or len(inputs) != 1:
            continue
        shape, element = graph.shape(inputs[0].name), graph.element(inputs[0].name)
        if shape is None or element not in _FLOATS:
            continue
        kind = helper.tensor_dtype_to_np_dtype(element)
        value = numpy_helper.to_array(graph.constants[output.name])
        stored = value.astype(kind)
        if not np.array_equal(stored.astype(object), value.astype(object)):
            raise UnsupportedError(
                f"the graph output {output.name!r} is a constant that {kind.name}, the type of the "
                f"input, cannot hold")
        row, moved, out = (graph.new_name(f"{output.name}_{part}") for part in ('row', 'map', 'value'))
        zeros = np.zeros((stored.size, int(np.prod(shape))), dtype=kind)
        flat = graph.store('flat', np.array([1, -1], dtype=np.int64))
        back = graph.store('shape', np.array(value.shape, dtype=np.int64))
        model.graph.node.extend([
            helper.make_node('Reshape', [inputs[0].name, flat], [row], name=row),
            helper.make_node('Gemm', [row, graph.store('zeros', zeros),
                                      graph.store('constant', stored.reshape(-1))], [moved], name=moved, transB=1),
            helper.make_node('Reshape', [moved, back], [out], name=out)])
        output.name = out
        output.type.tensor_type.elem_type = element


def spell_out(onnx_model):
    """The model with the nodes of the module docstring in their other form,
    changed in place. A node whose shapes are open stays as it is.

    Raises:
        UnsupportedError: A constant output that the number type of the
            input cannot hold.
    """
    graph = _Graph(onnx_model)
    for node in onnx_model.graph.node:
        if node.op_type in _STEPS and node.domain in ('', 'ai.onnx'):
            _STEPS[node.op_type](node, graph)
    _constant_outputs(onnx_model)
    return onnx_model
