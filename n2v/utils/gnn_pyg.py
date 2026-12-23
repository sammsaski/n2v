"""
The layer specs of the conv layers of a PyTorch Geometric model, and the
forward of the model checked against them.

convert_pyg reads the weights and the graph of the layers of one family:

    GCNConv to GCNLayerSpec, with the dense adjacency built by gcn_norm of
    PyTorch Geometric under the settings `improved`, `add_self_loops` and
    `normalize` of the layer.
    SAGEConv to SAGELayerSpec, with `aggr` 'mean' (the row-normalized
    adjacency) or 'add' or 'sum' (the count adjacency), and `project` and
    `normalize` off.
    GINEConv to GINELayerSpec of the variant 'pyg', with `nn` a
    Sequential(Linear, ReLU, Linear) and `aggr` 'add'.

The ReLUs between the layers sit in the forward of the model and not in the
layer modules, so GraphNeuralNetwork.from_pyg takes them as arguments.
pyg_forward runs the model itself and refuses it where the network converted
from it computes another function on random node features.

torch_geometric is an optional package, installed by
pip install torch_geometric. It is imported only when a conversion runs.
"""

import itertools
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as tnn

from n2v.errors import ModelError, UnsupportedError
from n2v.utils.gnn_loader import GCNLayerSpec, SAGELayerSpec, GINELayerSpec
from n2v.utils.model_preprocessing import refuse_training_mode

# The largest difference between the network converted from a model and the
# model itself, relative to the largest output of the model where that
# exceeds 1, that pyg_forward accepts.
_MODEL_TOLERANCE = 1e-4

# The numpy type of each floating type a model can run in.
_NUMPY_TYPES = {torch.float64: np.float64, torch.float32: np.float32, torch.float16: np.float16}


def _require_pyg():
    try:
        # torch_geometric is optional, and n2v imports without it.
        import torch_geometric  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without PyG
        raise ImportError(
            "converting a PyTorch Geometric model needs torch_geometric, "
            "pip install torch_geometric installs it") from exc


def _np(tensor) -> np.ndarray:
    return tensor.detach().cpu().to(torch.float64).numpy()


def _bias(linear_or_param) -> Optional[np.ndarray]:
    return None if linear_or_param is None else _np(linear_or_param).reshape(-1)


def collect_pyg_convs(model) -> List:
    """Return the supported PyG conv layers of `model` in registration order.

    `model` may be a single conv layer, a sequence of conv layers, or any
    `torch.nn.Module` whose conv layers are registered in forward order.
    """
    _require_pyg()
    from torch_geometric.nn import GCNConv, SAGEConv, GINEConv

    supported = (GCNConv, SAGEConv, GINEConv)
    if isinstance(model, supported):
        return [model]
    if isinstance(model, (list, tuple)):
        convs = list(model)
    else:
        convs = [m for m in model.modules() if isinstance(m, supported)]
    if not convs:
        raise ValueError("No GCNConv, SAGEConv, or GINEConv layers found in model")
    bad = [type(c).__name__ for c in convs if not isinstance(c, supported)]
    if bad:
        raise TypeError(f"Unsupported layer types: {bad}")
    kinds = {type(c).__name__ for c in convs}
    if len(kinds) != 1:
        raise ValueError(f"All conv layers must be the same type, got {sorted(kinds)}")
    for c in convs:
        if c.flow != "source_to_target":
            raise ValueError(f"{type(c).__name__} with flow='{c.flow}' is not supported")
    return convs


def _dense(edge_index: np.ndarray, weights: np.ndarray, num_nodes: int) -> np.ndarray:
    """A[dst, src] += w, so that (A @ X)[i] aggregates messages x_j -> x_i."""
    A = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    np.add.at(A, (edge_index[1], edge_index[0]), weights)
    return A


def _gcn_adjacency(conv, edge_index, num_nodes: int, edge_weight=None) -> np.ndarray:
    from torch_geometric.nn.conv.gcn_conv import gcn_norm

    ei = torch.as_tensor(edge_index, dtype=torch.long)
    ew = None if edge_weight is None else torch.as_tensor(edge_weight, dtype=torch.float64)
    if conv.normalize:
        ei, ew = gcn_norm(ei, ew, num_nodes, conv.improved, conv.add_self_loops,
                          conv.flow, dtype=torch.float64)
    elif ew is None:
        ew = torch.ones(ei.shape[1], dtype=torch.float64)
    return _dense(ei.cpu().numpy(), ew.cpu().numpy(), num_nodes)


def _sage_adjacency(aggr: str, edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    A = _dense(edge_index, np.ones(edge_index.shape[1]), num_nodes)
    if aggr == "mean":
        deg = A.sum(axis=1, keepdims=True)
        A = np.divide(A, deg, out=np.zeros_like(A), where=deg > 0)
    return A


def convert_pyg(
    model,
    edge_index,
    num_nodes: int,
    edge_attr=None,
    edge_weight=None,
) -> Tuple[List[Union[GCNLayerSpec, SAGELayerSpec, GINELayerSpec]], dict]:
    """Convert PyG conv layers to n2v layer specs plus the graph structure.

    Args:
        model: Conv layer, sequence of conv layers, or module containing them.
        edge_index: (2, m) 0-indexed edge list (tensor or array), PyG convention
            (row 0 = source, row 1 = target).
        num_nodes: Number of nodes N.
        edge_attr: (m, E_in) edge features, required for GINEConv. GCNConv
            and SAGEConv layers take none.
        edge_weight: Optional (m,) edge weights for GCNConv. SAGEConv and
            GINEConv layers take none.

    Returns:
        `(layers, graph)` where `graph` holds the keyword arguments for
        `n2v.nn.GraphNeuralNetwork` (`adjacency`, or `edge_index` /
        `E` / `gine_variant` for GINE).
    """
    convs = collect_pyg_convs(model)
    ei = np.asarray(edge_index.detach().cpu().numpy() if hasattr(edge_index, "detach")
                    else edge_index, dtype=np.int64)
    if ei.ndim != 2 or ei.shape[0] != 2:
        raise ValueError(f"edge_index must have shape (2, m), got {ei.shape}")
    kind = type(convs[0]).__name__
    if edge_weight is not None and kind != "GCNConv":
        raise ValueError(f"{kind} layers take no edge weights, pass edge_weight=None")
    if edge_attr is not None and kind != "GINEConv":
        raise ValueError(f"{kind} layers take no edge features, pass edge_attr=None")

    if kind == "GCNConv":
        settings = {(c.improved, c.add_self_loops, c.normalize) for c in convs}
        if len(settings) != 1:
            raise ValueError("All GCNConv layers must share improved/add_self_loops/normalize")
        if any(c.aggr != "add" for c in convs):
            raise ValueError("GCNConv with aggr other than 'add' is not supported")
        layers = [GCNLayerSpec(_np(c.lin.weight).T, _bias(c.bias)) for c in convs]
        return layers, {"adjacency": _gcn_adjacency(convs[0], ei, num_nodes, edge_weight)}

    if kind == "SAGEConv":
        aggrs = {str(c.aggr) for c in convs}
        if len(aggrs) != 1 or not aggrs <= {"mean", "add", "sum"}:
            raise ValueError(f"SAGEConv aggr must be one of mean/add/sum and shared, got {aggrs}")
        if any(c.project or c.normalize for c in convs):
            raise ValueError("SAGEConv with project=True or normalize=True is not supported")
        layers = []
        for c in convs:
            W_edge = _np(c.lin_l.weight).T
            W_node = _np(c.lin_r.weight).T if c.root_weight else np.zeros_like(W_edge)
            layers.append(SAGELayerSpec(W_node, W_edge, _bias(c.lin_l.bias)))
        return layers, {"adjacency": _sage_adjacency(aggrs.pop(), ei, num_nodes)}

    # GINEConv
    if edge_attr is None:
        raise ValueError("GINEConv requires edge_attr")
    E = np.asarray(edge_attr.detach().cpu().numpy() if hasattr(edge_attr, "detach")
                   else edge_attr, dtype=np.float64)
    layers = []
    for c in convs:
        mlp = c.nn
        if not (isinstance(mlp, tnn.Sequential) and len(mlp) == 3
                and isinstance(mlp[0], tnn.Linear) and isinstance(mlp[1], tnn.ReLU)
                and isinstance(mlp[2], tnn.Linear)):
            raise ValueError("GINEConv nn must be Sequential(Linear, ReLU, Linear)")
        if c.aggr != "add":
            raise ValueError("GINEConv with aggr other than 'add' is not supported")
        F_in = mlp[0].in_features
        if c.lin is not None:
            W_edge, b_edge = _np(c.lin.weight).T, _bias(c.lin.bias)
        else:
            if E.shape[1] != F_in:
                raise ValueError(f"GINEConv without edge_dim needs edge_attr width {F_in}")
            W_edge, b_edge = np.eye(F_in), None
        eps = float(c.eps.item()) if hasattr(c.eps, "item") else float(c.eps)
        layers.append(GINELayerSpec(_np(mlp[0].weight).T, _bias(mlp[0].bias),
                                    _np(mlp[2].weight).T, _bias(mlp[2].bias),
                                    W_edge, b_edge, eps))
    return layers, {"edge_index": ei, "E": E, "gine_variant": "pyg"}


def _number_type(parts: Sequence[tnn.Module]) -> torch.dtype:
    """The one floating type of the parameters and buffers of the modules,
    float32 for modules with none.

    Raises:
        UnsupportedError: The modules hold more than one floating type, or
            one that is no float64, float32 or float16.
    """
    types = sorted({t.dtype for part in parts
                    for t in itertools.chain(part.parameters(), part.buffers())
                    if t.is_floating_point()}, key=str)
    if len(types) > 1 or (types and types[0] not in _NUMPY_TYPES):
        names = " and ".join(str(t).replace("torch.", "") for t in types)
        raise UnsupportedError(f"the parameters of the model are {names}, call model.double() "
                               f"or model.float() before from_pyg")
    return types[0] if types else torch.float32


def _input_width(conv) -> int:
    """The number of node features a conv layer reads."""
    kind = type(conv).__name__
    if kind == "GINEConv":
        return conv.nn[0].in_features
    return (conv.lin if kind == "GCNConv" else conv.lin_l).weight.shape[1]


def _conv_stack(convs: Sequence, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor],
                edge_weight: Optional[torch.Tensor], relu_layers: Sequence[bool]) -> Callable:
    """The conv layers run in order, each GINEConv with the edge features and
    each GCNConv with the edge weights where they are given, and a ReLU
    after the layers that `relu_layers` marks."""
    kind = type(convs[0]).__name__
    edges = {"GINEConv": (edge_attr,),
             "GCNConv": () if edge_weight is None else (edge_weight,)}.get(kind, ())

    def run(x: torch.Tensor) -> torch.Tensor:
        for conv, relu in zip(convs, relu_layers):
            x = conv(x, edge_index, *edges)
            if relu:
                x = torch.relu(x)
        return x

    return run


def _model_call(model, convs: Sequence, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor],
                edge_weight: Optional[torch.Tensor]) -> Tuple[Callable, str]:
    """The call model(x, edge_index), with the edge features for GINEConv
    layers and the edge weights where they are given, and its text."""
    names, edges = ["x", "edge_index"], []
    if type(convs[0]).__name__ == "GINEConv":
        names.append("edge_attr")
        edges.append(edge_attr)
    if edge_weight is not None:
        names.append("edge_weight")
        edges.append(edge_weight)

    def run(x: torch.Tensor) -> torch.Tensor:
        return model(x, edge_index, *edges)

    return run, f"model({', '.join(names)})"


def _relative_difference(got: np.ndarray, expected: np.ndarray) -> float:
    """The largest absolute difference of an entry of `got` from `expected`,
    divided by the largest absolute finite entry of `expected` or by 1 when
    that is smaller. Infinity when the two have different shapes or one is
    not finite where the other is."""
    if got.shape != expected.shape or not np.array_equal(np.isfinite(got), np.isfinite(expected)):
        return float("inf")
    finite = np.isfinite(expected)
    if not finite.any():
        return 0.0
    scale = max(1.0, float(np.max(np.abs(expected[finite]))))
    return float(np.max(np.abs(got[finite] - expected[finite]))) / scale


def pyg_forward(
    model,
    converted: Callable[[np.ndarray], np.ndarray],
    edge_index,
    num_nodes: int,
    *,
    edge_attr=None,
    edge_weight=None,
    relu_layers: Sequence[bool],
    forward: Optional[Callable] = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """
    The forward of a PyTorch Geometric model at one graph, checked against
    the network converted from it.

    The forward feeds a node feature matrix to the model in the number type
    of the model's parameters, under torch.no_grad, and returns the output
    as float64. The model runs as `forward(x)` where `forward` is given,
    else as model(x, edge_index), with `edge_attr` for GINEConv layers and
    `edge_weight` where one is given. A conv layer or a sequence of conv
    layers has no forward of its own: the layers run themselves, each
    GCNConv with `edge_weight` and each GINEConv with `edge_attr`, with a
    ReLU after the layers that `relu_layers` marks. The edge features and
    the edge weights are fed in the number type of the model. The model is
    used as it is given.

    On four node feature matrices drawn uniformly from [-1, 1) in that
    number type, the forward is compared with `converted`. The difference of
    an input is the largest absolute difference of an output entry, divided
    by the largest absolute output of the model or by 1 when that is
    smaller. The check covers the weights and the graph normalization as
    converted, on these four inputs.

    Args:
        model: The conv layer, the sequence of conv layers or the module
            whose layers convert_pyg converted.
        converted: The forward of the converted network, from a node
            feature matrix (num_nodes, F_in) to the output.
        edge_index: The edge list (2, m), source nodes in row 0.
        num_nodes: The number of nodes.
        edge_attr: The edge features (m, E_in) of GINEConv layers.
        edge_weight: The edge weights (m,), or None.
        relu_layers: One flag per conv layer, True where a ReLU follows the
            layer. Read only for a conv layer or a sequence of them.
        forward: A callable from the node feature tensor (num_nodes, F_in)
            to the output tensor, for a model whose forward takes other
            arguments. None for the call above.

    Returns:
        The forward, from a node feature matrix (num_nodes, F_in) to the
        output (num_nodes, F_out) as float64, one graph per call. Its
        attribute `input_type` is the numpy type the model reads.

    Raises:
        UnsupportedError: The model holds a Dropout or a BatchNorm in
            training mode, or its parameters and buffers do not share one
            floating type of float64, float32 and float16.
        ModelError: The model raises on a node feature matrix, or the
            converted network differs from it by more than 1e-4.
    """
    convs = collect_pyg_convs(model)
    parts = list(model) if isinstance(model, (list, tuple)) else [model]
    for part in parts:
        refuse_training_mode(part)
    dtype = _number_type(parts)
    input_type = _NUMPY_TYPES[dtype]
    ei = torch.as_tensor(edge_index, dtype=torch.long)
    attr = None if edge_attr is None else torch.as_tensor(edge_attr, dtype=dtype)
    weight = None if edge_weight is None else torch.as_tensor(edge_weight, dtype=dtype)

    called, fix = "the model", ""
    if forward is not None:
        call, called = forward, "the given forward"
    elif isinstance(model, (list, tuple)) or model is convs[0]:
        call = _conv_stack(convs, ei, attr, weight, relu_layers)
    else:
        call, called = _model_call(model, convs, ei, attr, weight)
        fix = ", pass forward=lambda x: model(x, ...) to from_pyg"

    def run(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = call(torch.as_tensor(X, dtype=dtype))
        return out.detach().cpu().numpy().astype(np.float64)

    rng = np.random.default_rng(0)
    difference = 0.0
    for _ in range(4):
        X = rng.uniform(-1.0, 1.0, (num_nodes, _input_width(convs[0]))).astype(input_type)
        try:
            expected = run(X)
        except Exception as exc:  # noqa: BLE001 (whatever the forward of a model raises)
            first = str(exc).partition("\n")[0]
            raise ModelError(f"{called} raises {type(exc).__name__} on random node features: "
                             f"{first}{fix}") from exc
        got = np.asarray(converted(X), dtype=np.float64)
        difference = max(difference, _relative_difference(got, expected))
    if not difference <= _MODEL_TOLERANCE:
        raise ModelError(f"the network converted from the model differs from the model by "
                         f"{difference:.3g} (relative, on random node features), more than "
                         f"{_MODEL_TOLERANCE:g}")
    run.input_type = input_type
    return run
