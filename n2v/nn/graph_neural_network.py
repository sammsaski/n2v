"""
GraphNeuralNetwork: reachability and verification of a graph neural network.

A GraphNeuralNetwork holds a stack of graph layers of one kind and the graph
they run on: an adjacency matrix for GCNConv and SAGEConv layers, an edge
list with edge features for GINEConv layers. The layers are the layer specs
of n2v.utils.gnn_loader (GCNLayerSpec, SAGELayerSpec, GINELayerSpec).
`evaluate` is the forward of the arrays, `reach` maps a GraphStar of node
features through the layers by the rules of the table (reach_layer), and
`verify` decides an output box over an input box.

The function gine_stack_reach maps a graph star through a stack of GINE
layers whose edge features can be a graph star too.
"""

import logging
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch.nn as nn

from n2v.config import resolve_lp_solver
from n2v.errors import UnsupportedError
from n2v.nn.layer_ops.dispatcher import reach_layer, rule_name, with_finite_predicate_box
from n2v.nn.layer_ops.gcn_reach import gcn_evaluate
from n2v.nn.layer_ops.gine_reach import gine_evaluate
from n2v.nn.layer_ops.sage_reach import sage_evaluate
from n2v.reachability.registry import layer_word
from n2v.reachability.rule import NodeInputs, RuleOptions
from n2v.results import LayerRecord, ReachResult, RunRecord, Stage, VerifyResult
from n2v.sets import GraphStar
from n2v.utils.gnn_falsify import falsify_node_bounds
from n2v.utils.gnn_loader import (
    GNNModel, GCNLayerSpec, SAGELayerSpec, GINELayerSpec, load_gnn_mat,
)
from n2v.utils.gnn_pyg import convert_pyg, pyg_forward
from n2v.utils.gnn_verify import verify_node_bounds
from n2v.utils.subgraph import khop_subgraph_matrix, khop_subgraph_edges

logger = logging.getLogger(__name__)


def _single(sets: List[GraphStar], what: str) -> GraphStar:
    """The only set of `sets`, refusing to pick one of several.

    The exact reach gives a union of GraphStars, and any one of them alone
    holds only a part of the reach set.

    Raises:
        ValueError: `sets` does not hold exactly one set.
    """
    if len(sets) != 1:
        raise ValueError(f"{what} holds {len(sets)} GraphStars and no single reach set, read them all")
    return sets[0]


def _gine_node(E: Union[np.ndarray, GraphStar], edge_index: np.ndarray,
               edge_weights: Optional[np.ndarray], variant: str, output_relu: bool,
               count: int) -> NodeInputs:
    """What the rule of a GINE layer reads besides its sets
    (gine_star_approx): the edge features E, a constant or a graph star
    paired with each of the `count` sets, the edge list and the edge
    weights, the variant and whether a ReLU follows the layer."""
    edges = [E] * count if isinstance(E, GraphStar) else E
    constants = {"edge_index": edge_index}
    if edge_weights is not None:
        constants["edge_weights"] = edge_weights
    return NodeInputs(operands=(edges,), constants=constants,
                      arguments={"variant": variant, "output_relu": output_relu})


def _weight_types(layers: Sequence) -> List[str]:
    """The number types of the arrays of the layer specs."""
    return sorted({value.dtype.name for layer in layers for value in vars(layer).values()
                   if isinstance(value, np.ndarray)})


def _features_out(layer) -> int:
    """The number of features of each node after a layer spec."""
    if isinstance(layer, GCNLayerSpec):
        return layer.W.shape[1]
    if isinstance(layer, SAGELayerSpec):
        return layer.W_node.shape[1]
    return layer.W2.shape[1]


def _run_header(input_set: GraphStar, method: str, layers: Sequence) -> str:
    """The first line of the record of a run: the method, the input set with
    its shape and bounds, and the number types of the weights."""
    text = f"reach: method {method!r}; input GraphStar of shape {input_set.shape}"
    lb, ub = (end.reshape(-1) for end in input_set.estimate_bounds())
    if 0 < lb.size <= 8:
        text += (f", bounds [{', '.join(f'{v:g}' for v in lb)}] to "
                 f"[{', '.join(f'{v:g}' for v in ub)}]")
    elif lb.size:
        text += f", bounds within [{lb.min():g}, {ub.max():g}]"
    types = _weight_types(layers)
    return text + f"; weights {' and '.join(types) if types else 'none'}"


def _run_result(sets: List[GraphStar], record: RunRecord) -> str:
    """The last line of the record of a run: the output sets, and whether
    their union is exact."""
    text = f"result: {len(sets)} GraphStar{'' if len(sets) == 1 else 's'}"
    loose = sum(not row.exact for row in record.layers)
    if not loose:
        return text + ", exact"
    return text + f", over-approximation at {loose} of {len(record.layers)} layers"


@dataclass
class SubgraphResult:
    """
    The reach of one target node over its k-hop subgraph
    (GraphNeuralNetwork.reach_subgraph).

    The union of the sets of `outputs` holds the output of the subgraph
    network for every input of the input set restricted to the nodes of the
    subgraph. The output of the target node depends only on the inputs of
    the nodes within k hops, so the row `target_local_idx` of the sets holds
    the output of the whole network at the target node for every input of
    the input set.

    Attributes:
        target_node: The target node, its index in the whole graph.
        target_local_idx: The row of the target node in each output set.
        outputs: The ReachResult of the subgraph network.
        n_sub_nodes: The number of nodes of the subgraph.
        n_sub_edges: The number of edges of the subgraph.
    """
    target_node: int
    target_local_idx: int
    outputs: ReachResult
    n_sub_nodes: int
    n_sub_edges: int

    @property
    def output(self) -> GraphStar:
        """The reach set when it is a single GraphStar (approx reach)."""
        return _single(self.outputs, "SubgraphResult.outputs")

    def target_bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Bounds of the outputs of the target node: the lowest lower and the
        highest upper bound over the sets of `outputs`, by LP
        (GraphStar.bounds).

        Every output of the whole network at the target node, for every
        input of the input set, lies within them.

        Args:
            lp_solver: The LP solver; None for the solver set with
                n2v.set_lp_solver.

        Returns:
            (lb, ub): two vectors, one entry per output feature.

        Raises:
            ValueError: `outputs` is empty, which states that the input set
                has no point.
        """
        lb, ub = self.outputs.bounds(lp_solver=lp_solver)
        rows = (self.n_sub_nodes, -1)
        return lb.reshape(rows)[self.target_local_idx], ub.reshape(rows)[self.target_local_idx]


class GraphNeuralNetwork:
    """
    A stack of graph layers of one kind and the graph it runs on.

    The network as it was given has a forward and an input type, which the
    counterexample search of `verify` and check_witness run. `from_pyg` sets
    them to the PyTorch Geometric model itself and the number type of its
    parameters. Every other builder sets them to `evaluate`, the forward of
    the float64 arrays, and float64.

    Args:
        layers: The layer specs in order, all of one kind: GCNLayerSpec,
            SAGELayerSpec or GINELayerSpec.
        adjacency: The dense adjacency matrix of GCNConv (normalized) or
            SAGEConv (the aggregation matrix).
        has_relu: Whether a ReLU follows every GCNConv or SAGEConv layer. A
            GINE layer carries the ReLUs of its MLP itself.
        edge_index: The edge list of GINEConv, (2, m), node indices from 0.
        E: The edge features of GINEConv, (m, E_in).
        edge_weights: The aggregation weight of each edge of GINEConv, m
            entries.
        gine_variant: 'hugine' (GIN+E of Hu et al.) or 'pyg' (GINEConv of
            PyTorch Geometric).
        relu_layers: One flag per layer, True where a ReLU follows the
            layer. None for the defaults: `has_relu` at every GCNConv or
            SAGEConv layer, every layer but the last for 'hugine', and no
            layer for 'pyg'. The ReLUs inside the MLP of a GINE layer always
            run.
    """

    def __init__(
        self,
        layers: Sequence,
        adjacency: Optional[np.ndarray] = None,
        has_relu: bool = True,
        edge_index: Optional[np.ndarray] = None,
        E: Optional[np.ndarray] = None,
        edge_weights: Optional[np.ndarray] = None,
        gine_variant: str = "hugine",
        relu_layers: Optional[Sequence[bool]] = None,
    ):
        if len(layers) == 0:
            raise ValueError("GraphNeuralNetwork requires at least one layer")
        kinds = {type(l).__name__ for l in layers}
        if len(kinds) != 1:
            raise ValueError(f"All layers must be the same type, got {sorted(kinds)}")
        if not isinstance(layers[0], (GCNLayerSpec, SAGELayerSpec, GINELayerSpec)):
            raise TypeError(f"the layers of a GraphNeuralNetwork are GCNLayerSpec, SAGELayerSpec "
                            f"or GINELayerSpec, got {type(layers[0]).__name__}")

        self.layers = list(layers)
        self.layer_kind = next(iter(kinds))
        self.adjacency = None if adjacency is None else np.asarray(adjacency, dtype=np.float64)
        self.has_relu = has_relu
        self.edge_index = None if edge_index is None else np.asarray(edge_index)
        self.E = None if E is None else np.asarray(E, dtype=np.float64)
        self.edge_weights = None if edge_weights is None else np.asarray(edge_weights, dtype=np.float64)
        self.gine_variant = gine_variant

        n = len(self.layers)
        if relu_layers is None:
            if self.layer_kind != "GINELayerSpec":
                relu_layers = [has_relu] * n
            elif gine_variant == "hugine":
                relu_layers = [i < n - 1 for i in range(n)]
            else:
                relu_layers = [False] * n
        if len(relu_layers) != n:
            raise ValueError(f"relu_layers has {len(relu_layers)} entries for {n} layers")
        self.relu_layers = [bool(r) for r in relu_layers]

        if self.layer_kind == "GINELayerSpec":
            if self.edge_index is None or self.E is None:
                raise ValueError("GINE network requires edge_index and E")
        else:
            if self.adjacency is None:
                raise ValueError(f"{self.layer_kind} network requires an adjacency matrix")

        # The forward of the network as it was given, from one node feature
        # matrix in the input type to the output, and the numpy type of that
        # input: what the counterexample search and check_witness run.
        self._forward: Callable[[np.ndarray], np.ndarray] = self.evaluate
        self._input_type: type = np.float64

    # ----------------------------------------------------------------- builders

    @classmethod
    def from_model(cls, model: GNNModel) -> "GraphNeuralNetwork":
        """Build from a parsed `GNNModel` (see `load_gnn_mat`)."""
        return cls(
            layers=model.layers,
            adjacency=model.adjacency,
            has_relu=model.has_relu,
            edge_index=model.edge_index,
            E=model.E,
            edge_weights=model.edge_weights,
            gine_variant=model.gine_variant or "hugine",
        )

    @classmethod
    def from_mat(cls, path) -> "GraphNeuralNetwork":
        """Load a .mat checkpoint and wrap it."""
        return cls.from_model(load_gnn_mat(path))

    @classmethod
    def from_pyg(
        cls,
        model,
        edge_index,
        num_nodes: int,
        edge_attr=None,
        edge_weight=None,
        relu_hidden: bool = True,
        relu_output: bool = False,
        *,
        forward: Optional[Callable] = None,
    ) -> "GraphNeuralNetwork":
        """
        The network of the GCNConv, SAGEConv or GINEConv layers of a PyTorch
        Geometric model, checked against the model.

        convert_pyg reads the weights of the layers and the graph
        normalization. The ReLUs between the layers sit in the forward of
        the model and are named by `relu_hidden` and `relu_output`. The
        converted network is then compared with the model itself on four
        random node feature matrices in the number type of the model, and a
        difference above 1e-4, relative to the largest output of the model
        where that exceeds 1, is refused (pyg_forward). The check covers the
        weights and the graph normalization as converted, on four inputs.
        The network that n2v reaches over is the real-valued function of the
        converted float64 arrays.

        The model is kept as the forward of the network, in the number type
        of its parameters and at one graph per call: `verify` accepts a
        counterexample only where the model itself, fed the point in that
        number type, computes an output in the unsafe set. The model is used
        as it is given.

        Needs torch_geometric, which pip install torch_geometric installs.

        Args:
            model: A conv layer, a sequence of conv layers, or a module whose
                conv layers are registered in the order its forward runs
                them.
            edge_index: The edge list (2, m), a tensor or an array, node
                indices from 0, the source nodes in row 0 and the target
                nodes in row 1.
            num_nodes: The number of nodes.
            edge_attr: The edge features (m, E_in) of GINEConv layers, or
                None. GCNConv and SAGEConv layers take none.
            edge_weight: The edge weights (m,) of GCNConv layers, or None.
                SAGEConv and GINEConv layers take none.
            relu_hidden: Whether the model applies a ReLU after every layer
                but the last.
            relu_output: Whether the model applies a ReLU after the last
                layer.
            forward: For a model whose forward takes other arguments: a
                callable from the node feature tensor (num_nodes, F_in) to
                the output tensor, such as
                `lambda x: model(Data(x=x, edge_index=edge_index))`. None
                calls model(x, edge_index), with `edge_attr` for GINEConv
                layers and `edge_weight` where one is given.

        Returns:
            The GraphNeuralNetwork, with the model as its forward.

        Raises:
            ImportError: torch_geometric is not installed.
            ValueError, TypeError: convert_pyg refuses a layer, a setting or
                an argument.
            UnsupportedError: The model holds a Dropout or a BatchNorm in
                training mode, or its parameters do not share one floating
                type.
            ModelError: The model raises on a node feature matrix, or the
                converted network differs from it by more than 1e-4.
        """
        layers, graph = convert_pyg(model, edge_index, num_nodes,
                                    edge_attr=edge_attr, edge_weight=edge_weight)
        n = len(layers)
        relu_layers = [relu_hidden if i < n - 1 else relu_output for i in range(n)]
        net = cls(layers, relu_layers=relu_layers, **graph)
        net._forward = pyg_forward(model, net.evaluate, edge_index, num_nodes, edge_attr=edge_attr,
                                   edge_weight=edge_weight, relu_layers=relu_layers, forward=forward)
        net._input_type = net._forward.input_type
        return net

    # --------------------------------------------------------------- properties

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def __str__(self) -> str:
        """The breakdown of the network: one line per layer and per ReLU with
        n2v's reference, which the record of a run uses, the layer type and
        the number of features of each node after it."""
        rows, features = [("ref", "layer", "features out")], None
        for reference, layer, _ in self._steps():
            if not isinstance(layer, nn.ReLU):
                features = _features_out(layer)
            rows.append((reference, reference.rsplit("_", 1)[0], str(features)))
        widths = [max(len(row[k]) for row in rows) for k in range(2)]
        types = _weight_types(self.layers)
        lines = [f"GraphNeuralNetwork: {len(rows) - 1} layers, weights "
                 f"{' and '.join(types) if types else 'none'}"]
        lines += [f"  {row[0]:<{widths[0]}}  {row[1]:<{widths[1]}}  {row[2]}" for row in rows]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"GraphNeuralNetwork(kind={self.layer_kind}, layers={self.num_layers}, "
            f"variant={self.gine_variant if self.layer_kind == 'GINELayerSpec' else 'n/a'})"
        )

    # ------------------------------------------------------------ forward eval

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Concrete forward pass over node features `X` (N, F_in)."""
        Y = np.asarray(X, dtype=np.float64)
        for i, layer in enumerate(self.layers):
            if isinstance(layer, GCNLayerSpec):
                Y = gcn_evaluate(Y, self.adjacency, layer.W, layer.b)
                if self.relu_layers[i]:
                    Y = np.maximum(Y, 0.0)
            elif isinstance(layer, SAGELayerSpec):
                Y = sage_evaluate(Y, self.adjacency, layer.W_node, layer.W_edge, layer.b)
                if self.relu_layers[i]:
                    Y = np.maximum(Y, 0.0)
            elif isinstance(layer, GINELayerSpec):
                Y = gine_evaluate(Y, self.E, self.edge_index, layer,
                                  self.edge_weights, self.gine_variant, self.relu_layers[i])
            else:
                raise TypeError(f"Unsupported layer spec: {type(layer).__name__}")
        return Y

    # --------------------------------------------------------------- reach

    def _steps(self) -> List[Tuple[str, object, Optional[NodeInputs]]]:
        """The layers and the ReLUs in the order they run, each with n2v's
        reference (the layer word and the position in the network, from 1:
        GCNConv_1, ReLU_2, GCNConv_3) and the node its rule reads. The ReLU
        after a GINE layer belongs to the rule of the layer and has no step
        of its own."""
        relu = nn.ReLU()
        steps = []

        def add(layer, node):
            word = layer_word(layer) or type(layer).__name__
            steps.append((f"{word}_{len(steps) + 1}", layer, node))

        for i, layer in enumerate(self.layers):
            if isinstance(layer, GINELayerSpec):
                add(layer, _gine_node(self.E, self.edge_index, self.edge_weights, self.gine_variant,
                                      self.relu_layers[i], 1))
                continue
            add(layer, NodeInputs(constants={"adjacency": self.adjacency}))
            if self.relu_layers[i]:
                add(relu, None)
        return steps

    def reach(
        self,
        input_set: GraphStar,
        method: str = "approx",
        *,
        relax_method: str = "standard",
        relax_factor: Optional[float] = None,
        lp_solver: Optional[str] = None,
    ) -> ReachResult:
        """
        The reach sets of the network over a set of node feature matrices.

        Every layer and every ReLU is answered by its rule of the table
        (reach_layer) under `method`. A method that a layer has no rule for
        is refused before the first layer runs. The run writes a record with
        one row per layer and per ReLU, and logs each line at level INFO as
        the layers finish.

        Args:
            input_set: The input set, a GraphStar over the nodes of the graph.
            method: 'approx' or 'exact'. GCNConv, SAGEConv and ReLU have
                exact rules, and the exact rule of ReLU splits a set at every
                neuron whose input can change sign, so the number of sets can
                grow exponentially. GINEConv has an approximate rule only.
            relax_method: How the approximate ReLU rule bounds the crossing
                neurons: 'standard' from the interval estimate alone;
                'range', 'area' or 'bound' with LP bounds for a share of
                them, ranked by that measure.
            relax_factor: With 'range', 'area' or 'bound', the share of the
                crossing neurons relaxed without an LP, in (0, 1]. None with
                'standard', which never reads it.
            lp_solver: The LP solver of the rules; None for the solver set
                with n2v.set_lp_solver.

        Returns:
            A ReachResult of GraphStars. The union of its sets holds the
            output of the network for every input of the set. Where every
            layer ran an exact rule, the union is the image of the input set
            in real arithmetic. An empty result states that the input set has
            no point.

        Raises:
            TypeError: The input set is no GraphStar.
            ValueError: An unknown method, relaxation options that the ReLU
                rule cannot read, or an unknown LP solver.
            UnsupportedError: A layer has no rule for the method.
        """
        if not isinstance(input_set, GraphStar):
            raise TypeError(f"reach takes a GraphStar, got {type(input_set).__name__}")
        if method not in ("approx", "exact"):
            raise ValueError(f"method must be 'approx' or 'exact', got {method!r}")
        options = RuleOptions(lp_solver=lp_solver, relax_method=relax_method,
                              relax_factor=relax_factor)
        resolve_lp_solver(lp_solver)

        # Every layer and every ReLU is looked up before the first one runs.
        steps = self._steps()
        probe = [input_set]
        gaps = [(reference, rule_name(layer, probe, "approx") is not None)
                for reference, layer, _ in steps if rule_name(layer, probe, method) is None]
        if gaps:
            fix = ", use method='approx'" if all(has for _, has in gaps) else ""
            raise UnsupportedError(
                f"method={method!r} has no rule for {', '.join(ref for ref, _ in gaps)} "
                f"on a GraphStar{fix}")

        record = RunRecord()
        started = time.perf_counter()
        input_set, empty = with_finite_predicate_box(input_set, lp_solver)
        if empty:
            record.result = _run_result([], record)
            logger.info(record.result)
            return ReachResult([], method, record, time.perf_counter() - started)
        record.header = _run_header(input_set, method, self.layers)
        logger.info(record.header)

        sets: List[GraphStar] = [input_set]
        for reference, layer, node in steps:
            began = time.perf_counter()
            rule = rule_name(layer, sets, method)
            sets_in = len(sets)
            sets = reach_layer(layer, sets, method, node=node, options=options)
            row = LayerRecord(reference, rule, sets_in, len(sets), time.perf_counter() - began)
            record.layers.append(row)
            logger.info(row.line(14, 26))
            if not sets:
                # Every set was proven empty, and so is the output of every later layer.
                break
        record.output_shape = sets[0].shape if sets else None
        record.result = _run_result(sets, record)
        logger.info(record.result)
        return ReachResult(sets, method, record, time.perf_counter() - started)

    # ------------------------------------------------------- verify + falsify

    def verify(
        self,
        input_lb: np.ndarray,
        input_ub: np.ndarray,
        output_lb: np.ndarray,
        output_ub: np.ndarray,
        *,
        target_nodes: Optional[Sequence[int]] = None,
        falsify: bool = True,
        method: str = "approx",
        relax_method: str = "standard",
        relax_factor: Optional[float] = None,
        lp_solver: Optional[str] = None,
        seed: int = 0,
        n_random: int = 2000,
        n_restarts: int = 8,
    ) -> VerifyResult:
        """
        Decide whether every output of the selected nodes stays in an output
        box for every input of an input box.

        The input box is taken as written: the input set of the reach is the
        GraphStar of the box (GraphStar.from_bounds), and a counterexample
        lies in the box. The unsafe set is the complement of the output box
        on the selected nodes: an output entry strictly below its lower
        bound or strictly above its upper bound. An output on the side of the
        box is safe, and an infinite side cannot be left.

        The reach runs first. Where it does not prove the property and
        `falsify` is true, the search (falsify_node_bounds) proposes inputs
        of the box, and an input becomes a counterexample only when
        check_witness accepts it: the network, as it was given and in its own
        input type, computes an output in the unsafe set at tolerance 0.

        For an input set that is no box, call `reach` and then
        `verify_node_bounds` of n2v.utils.gnn_verify on its result.

        Args:
            input_lb: The lower bounds of the node features, (num_nodes, F_in).
            input_ub: The upper bounds, of the same shape.
            output_lb: The lower bounds of the outputs, (num_nodes, F_out);
                -inf where an output has no lower bound.
            output_ub: The upper bounds, of the same shape; inf where an
                output has no upper bound.
            target_nodes: The selected nodes; None selects every node.
            falsify: Whether the search runs where the reach does not prove
                the property.
            method: The method of the reach, 'approx' or 'exact' (`reach`).
            relax_method: The relaxation of the approximate ReLU rule (`reach`).
            relax_factor: The share of the crossing neurons relaxed without
                an LP (`reach`).
            lp_solver: The LP solver of the reach; None for the solver set
                with n2v.set_lp_solver.
            seed: The seed of the search.
            n_random: The number of random inputs the search draws.
            n_restarts: The number of starts of the coordinate ascent of the
                search.

        Returns:
            A VerifyResult. 'UNSAT': every output set of the reach misses the
            unsafe set, so no input of the box has an unsafe output, for the
            real-valued function that the stored weights define. 'SAT': the
            result carries a Counterexample, the flat input and the flat
            output as the network computed it. 'UNKNOWN' otherwise. One Stage
            per method that ran: the reach, then the search.

        Raises:
            TypeError: A bound cannot be read as numbers.
            ValueError: The input bounds are not two finite matrices of one
                shape with lower bounds below upper bounds, the output bounds
                are not of the shape (num_nodes, F_out), or the options of
                the reach are refused (`reach`).
            UnsupportedError: A layer has no rule for the method.
        """
        started = time.perf_counter()
        input_set = GraphStar.from_bounds(input_lb, input_ub, adjacency=self.adjacency)
        shape = (input_set.num_nodes, _features_out(self.layers[-1]))
        for name, bound in (("output_lb", output_lb), ("output_ub", output_ub)):
            if np.shape(bound) != shape:
                raise ValueError(f"{name} must have the shape {shape} of the output, got {np.shape(bound)}")
        stages = []

        began = time.perf_counter()
        sets = self.reach(input_set, method, relax_method=relax_method,
                          relax_factor=relax_factor, lp_solver=lp_solver)
        verdict = verify_node_bounds(sets, output_lb, output_ub, target_nodes)
        note = ("every reach set is free of the unsafe region" if verdict == "UNSAT"
                else "the reach sets do not exclude the unsafe region")
        stages.append(Stage(method, verdict, time.perf_counter() - began, note))
        if verdict == "UNSAT":
            return VerifyResult("UNSAT", None, f"{method}: {note}", time.perf_counter() - started,
                                tuple(stages))

        if falsify:
            began = time.perf_counter()
            found = falsify_node_bounds(
                self._forward, input_lb, input_ub, output_lb, output_ub,
                target_nodes=target_nodes, input_type=self._input_type,
                n_random=n_random, n_restarts=n_restarts, seed=seed)
            outcome, note = ("UNKNOWN", "no counterexample") if found is None else ("SAT", "a counterexample")
            stages.append(Stage("falsify", outcome, time.perf_counter() - began, note))
            if found is not None:
                return VerifyResult("SAT", found, f"falsify: {note}", time.perf_counter() - started,
                                    tuple(stages))

        reason = "no method decided. " + ", ".join(f"{stage.method}: {stage.note}" for stage in stages)
        return VerifyResult("UNKNOWN", None, reason, time.perf_counter() - started, tuple(stages))

    # --------------------------------------------------------- subgraph reach

    def reach_subgraph(
        self,
        input_set: GraphStar,
        target_nodes: Sequence[int],
        method: str = "approx",
        *,
        relax_method: str = "standard",
        relax_factor: Optional[float] = None,
        lp_solver: Optional[str] = None,
    ) -> List[SubgraphResult]:
        """
        The reach of each target node over its k-hop subgraph, k the number
        of layers.

        For each target node, the nodes within k hops are extracted, the
        input set is restricted to them (GraphStar.extract_subgraph), and
        `reach` runs on the network over the subgraph. A layer passes
        messages one hop, so the output of the target node in the subgraph
        network is its output in the whole network. Only the nodes on the
        border of the subgraph compute other values, which no result reads.

        Args:
            input_set: The input set over the nodes of the whole graph.
            target_nodes: The target nodes, indices from 0.
            method: As in `reach`.
            relax_method: As in `reach`.
            relax_factor: As in `reach`.
            lp_solver: As in `reach`.

        Returns:
            One SubgraphResult per target node. The row of the target node in
            its output sets holds the output of the whole network at that
            node for every input of the input set.

        Raises:
            TypeError: The input set is no GraphStar.
            ValueError: The input set is over another number of nodes than
                the adjacency matrix, or as in `reach`.
            UnsupportedError: As in `reach`.
        """
        if not isinstance(input_set, GraphStar):
            raise TypeError(f"reach_subgraph takes a GraphStar, got {type(input_set).__name__}")

        k = self.num_layers                      # all layers are message-passing
        is_gine = self.layer_kind == "GINELayerSpec"
        if not is_gine and input_set.num_nodes != self.adjacency.shape[0]:
            raise ValueError(f"reach_subgraph needs an input set over the {self.adjacency.shape[0]} nodes "
                             f"of the graph, got one over {input_set.num_nodes} nodes")
        results: List[SubgraphResult] = []

        for t in target_nodes:
            if is_gine:
                sub_nodes, sub_ei, sub_E, sub_ew, t_local = khop_subgraph_edges(
                    int(t), k, self.edge_index, self.E, self.edge_weights,
                    num_nodes=input_set.num_nodes)
                sub_gs = input_set.extract_subgraph(sub_nodes)
                sub_net = GraphNeuralNetwork(
                    self.layers, edge_index=sub_ei, E=sub_E, edge_weights=sub_ew,
                    gine_variant=self.gine_variant, relu_layers=self.relu_layers)
                n_sub_edges = sub_ei.shape[1]
            else:
                sub_nodes, sub_A, t_local = khop_subgraph_matrix(int(t), k, self.adjacency)
                sub_gs = input_set.extract_subgraph(sub_nodes, sub_adjacency=sub_A)
                sub_net = GraphNeuralNetwork(self.layers, adjacency=sub_A,
                                             relu_layers=self.relu_layers)
                n_sub_edges = int(np.count_nonzero(sub_A) - np.count_nonzero(np.diag(sub_A)))

            outs = sub_net.reach(sub_gs, method, relax_method=relax_method,
                                 relax_factor=relax_factor, lp_solver=lp_solver)
            results.append(SubgraphResult(
                target_node=int(t), target_local_idx=t_local, outputs=outs,
                n_sub_nodes=len(sub_nodes), n_sub_edges=n_sub_edges))
        return results


def gine_stack_reach(
    in_set: GraphStar,
    E: Union[np.ndarray, GraphStar],
    edge_index: np.ndarray,
    layers: Sequence[GINELayerSpec],
    variant: str = "hugine",
    edge_weights: Optional[np.ndarray] = None,
    options: Optional[RuleOptions] = None,
) -> List[GraphStar]:
    """
    A graph star that holds the reach of a graph star through a stack of
    GINE layers (gine_star_approx), with a ReLU after every layer but the
    last in the variant 'hugine'.

    The edge features E are a constant (m, E_in) or a graph star over them.
    A graph star of edge features enters every layer with predicate
    variables of its own, so the result holds every output for edge
    features that may differ from layer to layer, and with them every
    output for one choice of the edge features.

    Args:
        in_set: The input graph star.
        E: The edge features: a constant (m, E_in) or a graph star.
        edge_index: The edge list, (2, m): the source node of each edge in
            row 0 and its target node in row 1.
        layers: The GINELayerSpecs, in order.
        variant: 'hugine' or 'pyg'.
        edge_weights: The weight of each edge, m entries; None weighs every
            edge 1.
        options: The options of the ReLU rule inside the layers; None means
            the defaults.

    Returns:
        The output graph stars, one.
    """
    n_layers = len(layers)
    sets = [in_set]
    for i, layer in enumerate(layers):
        output_relu = variant == "hugine" and i < n_layers - 1
        node = _gine_node(E, edge_index, edge_weights, variant, output_relu, len(sets))
        sets = reach_layer(layer, sets, "approx", node=node, options=options)
    return sets
