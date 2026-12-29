"""
A network with several tensors as one with one input and one output vector.

A property may declare several inputs, several outputs, and the values of nodes
inside the network, and its rows may read the inputs next to the outputs
(`n2v.utils.vnnlib2`). The methods of n2v take one input and one output. So
`join_tensors` writes the graph of the ONNX file once more, with nodes that only
move numbers around it: one input vector is split and reshaped into the inputs
of the file, and the values that the property names are written into one output
vector.
"""

import numpy as np
from onnx import TensorProto, helper, numpy_helper, shape_inference

from n2v.errors import SpecError, UnsupportedError


def _described(graph) -> dict:
    """The type and the shape of every value that shape inference knows, with
    0 for an open axis."""
    found = {}
    for value in (*graph.input, *graph.value_info, *graph.output):
        tensor = value.type.tensor_type
        if tensor.HasField('shape'):
            found[value.name] = (tensor.elem_type, tuple(d.dim_value for d in tensor.shape.dim))
    return found


def _checked(kind: str, name: str, found: dict, declared: dict) -> tuple:
    """The number type and the shape of a value whose shape is the declared
    one, up to axes of length 1. An axis that the file leaves open has the
    declared length.

    Raises:
        SpecError: Another shape.
        UnsupportedError: The shape in the file is not known.
    """
    if name not in found:
        raise UnsupportedError(f"the shape of the {kind} {name!r} of the network cannot be inferred")
    element, shape = found[name]
    wanted = tuple(declared['shape'])
    if len(shape) == len(wanted) and all(have in (0, want) for have, want in zip(shape, wanted)):
        return element, wanted
    if [d for d in shape if d != 1] != [d for d in wanted if d != 1]:
        raise SpecError(f"the property declares {declared['name']} with the shape {list(wanted)} and the "
                        f"{kind} {name!r} of the network has the shape {list(shape)}")
    return element, shape


def join_tensors(onnx_model, tensors: dict):
    """
    The model with one input vector and one output vector.

    Args:
        onnx_model: The model, changed in place.
        tensors: What `load_vnnlib` returns under 'tensors'. The declared
            inputs and outputs are those of the file in its order. An empty
            list of inputs or outputs stands for those of the file (a version
            1.0 text declares no shapes).

    Returns:
        The model. Its input has the shape (1, n): the inputs, one after
        another. Its output has the shape (1, m): the outputs, the hidden
        nodes, and with 'inputs_read' the input again.

    Raises:
        SpecError: The file has another number of inputs or outputs, a tensor
            of another shape, or no node of the declared name.
        UnsupportedError: A shape that cannot be inferred, or tensors of
            different number types.
    """
    graph = onnx_model.graph
    stored = {init.name for init in graph.initializer}
    inputs = [value.name for value in graph.input if value.name not in stored]
    outputs = [value.name for value in graph.output]
    computed = {name for node in graph.node for name in node.output if name}
    found = _described(shape_inference.infer_shapes(onnx_model).graph)

    named = []                        # (kind, name in the file, declaration)
    for kind, names, declared in (('input', inputs, tensors['inputs']), ('output', outputs, tensors['outputs'])):
        if not declared:
            declared = [{'name': name, 'shape': found[name][1], 'size': int(np.prod(found[name][1]))}
                        for name in names if name in found]
        if len(declared) != len(names):
            raise SpecError(f"the network has {len(names)} {kind}s ({', '.join(names)}) and the property "
                            f"declares {len(declared)}")
        named += [(kind, name, tensor) for name, tensor in zip(names, declared)]
    for tensor in tensors['hidden']:
        if tensor['node'] not in computed:
            raise SpecError(f"the network computes no value of the name {tensor['node']!r}, which the "
                            f"property declares as the hidden node {tensor['name']}")
        named.append(('hidden node', tensor['node'], tensor))
    checked = [_checked(kind, name, found, tensor) for kind, name, tensor in named]
    elements = {element for element, _ in checked}
    if len(elements) != 1 or not elements <= {TensorProto.FLOAT, TensorProto.DOUBLE}:
        types = sorted(helper.tensor_dtype_to_np_dtype(e).name for e in elements)
        raise UnsupportedError(f"the tensors that the property declares are not of one floating number type: {types}")
    element = elements.pop()

    used = stored | computed | set(inputs)

    def new(base):
        while base in used:
            base += "_"
        used.add(base)
        return base

    def reshaped(source, target, shape):
        name = new(f"{target}_shape")
        graph.initializer.append(numpy_helper.from_array(np.array(shape, dtype=np.int64), name))
        return helper.make_node('Reshape', [source, name], [target], name=new(f"{target}_reshape"))

    taken = [(name, tensor['size'], shape) for (kind, name, tensor), (_, shape) in zip(named, checked)
             if kind == 'input']
    vector, joined = new('joined_input'), new('joined_output')
    total = sum(size for _, size, _ in taken)
    before, pieces = [], [vector]
    if len(taken) > 1:
        pieces, sizes = [new(f"{name}_flat") for name, _, _ in taken], new('input_sizes')
        graph.initializer.append(numpy_helper.from_array(
            np.array([size for _, size, _ in taken], dtype=np.int64), sizes))
        before.append(helper.make_node('Split', [vector, sizes], pieces, name=new('split_input'), axis=1))
    before += [reshaped(piece, name, shape) for piece, (name, _, shape) in zip(pieces, taken)]

    after, parts = [], []
    for kind, name, tensor in named:
        if kind != 'input':
            parts.append(new(f"{name}_row"))
            after.append(reshaped(name, parts[-1], (1, tensor['size'])))
    if tensors['inputs_read']:
        parts.append(vector)
    after.append(helper.make_node('Concat', parts, [joined], name=new('join_output'), axis=1))
    width = sum(tensor['size'] for kind, _, tensor in named if kind != 'input') \
        + (total if tensors['inputs_read'] else 0)

    nodes = [*before, *graph.node, *after]
    del graph.node[:], graph.input[:], graph.output[:]
    graph.node.extend(nodes)
    graph.input.append(helper.make_tensor_value_info(vector, element, [1, total]))
    graph.output.append(helper.make_tensor_value_info(joined, element, [1, width]))
    return onnx_model
