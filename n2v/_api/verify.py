"""verify and falsify: the answer to a property of a network.

`verify` runs its methods in order. 'falsify' searches a counterexample and
can answer SAT. 'approx' and 'exact' compute reach sets over the input
region and can answer UNSAT, and so can 'backward', which bounds the property
by a pass from the output back to the input. 'split' halves the input region,
or splits ReLUs, until every part is decided, and answers SAT or UNSAT. A
property of one network in linear form is decided region by region, and there
'exact' can also answer SAT, with a point of its sets that the network
confirmed. A property kept as
expression trees and a property over two networks go to their own checks
(`n2v.utils.verify_nonlinear`, `n2v.nn.relational`).
"""

import copy
import os
import time
from dataclasses import replace
from functools import partial
from typing import Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from n2v._budget import TimeIsUp, check_time, time_limit
from n2v.errors import UnsupportedError
from n2v.nn.neural_network import NeuralNetwork
from n2v.nn.reach import ReachConfig, reach, sample_shape, trace_model
from n2v.nn.relational import falsify_relational, verify_relational
from n2v.reachability.registry import RULES, layer_word
from n2v.refine import decide
from n2v.refine.chain import linear_relu_chain
from n2v.refine.graph_split import verify_regions
from n2v.refine.types import LinearSpec, Status
from n2v.refine.witness import violation_lp
from n2v.results import Counterexample, ReachResult, Stage, VerifyResult
from n2v.sets import ImageStar, ImplicitStar, Star
from n2v.specs.types import InputRegion, Spec, unsafe_groups
from n2v.utils.falsify import FalsifyConfig
from n2v.utils.falsify import entry_without_a_value, model_types, replayed
from n2v.utils.falsify import falsify as search_box
from n2v.utils.load_vnnlib import load_vnnlib
from n2v.utils.lpsolver import LPFailure
from n2v.utils.model_loader import load_onnx
from n2v.utils.model_preprocessing import model_number_type
from n2v.utils.ns_certificate import require_gradual_underflow
from n2v.utils.verify_nonlinear import (falsify_nonlinear, network_keeps_input_predicates,
                                        verify_nonlinear_reach)
from n2v.utils.verify_specification import distribute_and_of_or_of_and, verify_specification

Method = Union[str, FalsifyConfig, ReachConfig]
# The methods that have no options.
_PLAIN = ('backward', 'split')
# The seconds of 'split', and of a 'backward' that another method follows, where the call has no time limit. Splits of
# the inputs can go on without an end, and a pass back through a network with wide layers can take many minutes.
OWN_SECONDS = 20.0
_OWN_TIME = "the time of this method without a time limit"
# What a method returns: the outcome, what it rests on, the counterexample of a SAT.
Outcome = Tuple[str, str, Optional[Counterexample]]


def _handle(model) -> NeuralNetwork:
    if isinstance(model, NeuralNetwork):
        return model
    if isinstance(model, nn.Module):
        return NeuralNetwork(model)
    if isinstance(model, (str, os.PathLike)):
        return NeuralNetwork.from_onnx(model)
    raise TypeError(
        f"model must be a torch.nn.Module, a NeuralNetwork or the path of an ONNX file, "
        f"got {type(model).__name__}")


def _property(spec):
    """A Spec for a linear property of one network, and the dict of
    `load_vnnlib` for a property kept as expression trees or over two
    networks."""
    if isinstance(spec, Spec):
        return spec
    if isinstance(spec, dict):
        return spec if spec.get('format') in ('nonlinear', 'relational') else Spec.from_vnnlib(spec)
    raise TypeError(
        f"spec must be a Spec, the path of a VNN-LIB file or what load_vnnlib returned, "
        f"got {type(spec).__name__}")


def _with_tensors(model, tensors: Optional[dict]):
    """The model that has the input and the output vector of a property over
    several tensors (`load_onnx`), and the model as it is for None."""
    if tensors is None:
        return model
    if not isinstance(model, (str, os.PathLike)):
        raise ValueError(
            "the property reads several inputs or outputs, hidden nodes, or inputs next to outputs, "
            "by the names in the ONNX file. Pass the path of the ONNX file as model")
    return NeuralNetwork(load_onnx(model, tensors=tensors))


def _configs(methods) -> list:
    """Each entry of `methods` as its options."""
    if isinstance(methods, (str, FalsifyConfig, ReachConfig)):
        methods = (methods,)
    configs = []
    for entry in methods:
        if isinstance(entry, (FalsifyConfig, ReachConfig)):
            configs.append(entry)
        elif entry == 'falsify':
            configs.append(FalsifyConfig())
        elif entry in ('approx', 'exact'):
            configs.append(ReachConfig(method=entry))
        elif isinstance(entry, str) and entry in _PLAIN:
            configs.append(entry)
        else:
            raise ValueError(
                f"a method is 'falsify', 'approx', 'exact', 'backward', 'split', a FalsifyConfig or a ReachConfig, "
                f"got {entry!r}")
    if not configs:
        raise ValueError("methods is empty. Pass at least one of 'falsify', 'approx', 'exact', 'backward', 'split'")
    return configs


def _seconds(timeout) -> Optional[float]:
    """The time limit as a float, None for none."""
    if timeout is None:
        return None
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float, np.integer, np.floating)):
        raise TypeError(f"timeout is a number of seconds or None, got {timeout!r}")
    if not timeout > 0:
        raise ValueError(f"timeout must be a positive number of seconds, got {timeout!r}")
    return float(timeout)


def _input_type(model: nn.Module) -> type:
    """The numpy type of the network's input: the one an ONNX file declares,
    else the type of the model's weights."""
    declared = getattr(model, 'meta', {}).get('onnx_input_dtype')
    if declared is not None:
        return np.dtype(declared).type
    return model_types(model)[1]


def _declared_shape(spec, name: Optional[str] = None) -> Optional[Tuple[int, ...]]:
    """The input shape that a property declares for its network (the network
    `name` of a property over two networks), without a first axis of 1. None
    where it declares none, a flat one, or several inputs."""
    if not isinstance(spec, dict):
        return None
    tensors = spec.get('input_tensors') or []
    if name is not None:
        network = next(n for n in spec['networks'] if n['name'] == name)
        end = network['input_offset'] + network['input_size']
        tensors = [t for t in tensors if network['input_offset'] <= t['offset'] < end]
    if len(tensors) != 1:
        return None
    first, *rest = tensors[0]['shape'] or (None,)
    return tuple(rest) if first == 1 and len(rest) > 1 else None


def _handle_for(model, declared: Optional[Tuple[int, ...]]) -> NeuralNetwork:
    """The handle of a model. Where neither the handle nor an ONNX file
    states an input shape, it is the shape that the property declares, if
    the model runs on it; a model that does not takes the flat input."""
    net = _handle(model)
    if declared is None or net.input_size is not None or getattr(net.model, 'meta', {}).get('onnx_input_shape'):
        return net
    try:
        return NeuralNetwork(net.model, input_size=declared)
    except ValueError:
        return net


def _proof_box(lb: np.ndarray, ub: np.ndarray, input_type: type, rule: str):
    """The box over which an UNSAT is proved.

    'as_written' is `[lb, ub]`. 'outer' moves each end to its rounding in
    the input type of the network where that rounding lies outside the box,
    so the proof also covers every input that a comparison in that type
    accepts. For a network whose input is not float32 or float16 the two
    are the same box.
    """
    if rule == 'as_written' or input_type not in (np.float32, np.float16):
        return lb, ub
    with np.errstate(over='ignore'):
        low = lb.astype(input_type).astype(np.float64)
        high = ub.astype(input_type).astype(np.float64)
    return (np.where(np.isfinite(low), np.minimum(lb, low), lb),
            np.where(np.isfinite(high), np.maximum(ub, high), ub))


def _read_outward(result: dict) -> dict:
    """What `load_vnnlib` returned for a property that is no Spec, with the
    numbers that a proof has to read in place of the nearest float64 (the key
    'outward'). The box holds the one of `result` too, which a caller may have
    changed."""
    outward = result.get('outward')
    if outward is None:
        return result
    return {**result, **outward,
            'lb': np.minimum(np.asarray(result['lb'], dtype=np.float64), outward['lb']),
            'ub': np.maximum(np.asarray(result['ub'], dtype=np.float64), outward['ub'])}


def _box_star(lb: np.ndarray, ub: np.ndarray) -> Star:
    return Star.from_bounds(lb.reshape(-1, 1), ub.reshape(-1, 1))


def _image_shape(net: NeuralNetwork, size: int) -> Optional[Tuple[int, int, int]]:
    """The shape (channels, height, width) of one input of a network that
    takes an image set, else None.

    A network takes an image set when one of its layers has a rule for an
    ImageStar and none for a Star, as a convolution or a pooling layer has,
    and one input has three axes: the input size of the handle, else what an
    ONNX file declares after its first axis.
    """
    if net.input_size is not None:
        shape = tuple(net.input_size)
    else:
        declared = getattr(net.model, 'meta', {}).get('onnx_input_shape')
        shape = () if declared is None else tuple(declared[1:])
    if len(shape) != 3 or None in shape or int(np.prod(shape)) != size:
        return None
    flat = {word for word, set_class, _ in RULES if set_class is Star}
    image = {word for word, set_class, _ in RULES if set_class is ImageStar}
    words = {layer_word(layer) for layer in net.model.modules()}
    return shape if words & (image - flat) else None


def _input_star(net: NeuralNetwork, lb: np.ndarray, ub: np.ndarray) -> Star:
    """The star of the box `[lb, ub]`, whose entries are in the order of the
    model's input: an ImageStar for a network that takes an image set (see
    `_image_shape`), else a flat star."""
    shape = _image_shape(net, lb.size)
    if shape is None:
        return _box_star(lb, ub)
    # The model's input is (channels, height, width) and an image set is
    # written (height, width, channels).
    return ImageStar.from_bounds(lb.reshape(shape).transpose(1, 2, 0), ub.reshape(shape).transpose(1, 2, 0))


def reach_region(net: NeuralNetwork, region: InputRegion, config: ReachConfig,
                 proof_box: str = 'outer') -> Tuple[Star, ReachResult]:
    """The input set of a region and the reachable sets over it, as a proof
    needs them: over the numbers of the region that a proof has to read (see
    `InputRegion.proved`) and over the box of the rule `proof_box`."""
    region = region.proved
    lb, ub = _proof_box(region.lb, region.ub, _input_type(net.model), proof_box)
    input_set = _input_star(net, lb, ub)
    return input_set, reach(net, input_set, config.method, config=config)


def _input_at(input_set: Star, variables: np.ndarray) -> np.ndarray:
    """The point of the input set at the given values of its variables, flat,
    in the order of the model's input."""
    if isinstance(input_set, ImageStar):
        return input_set.evaluate(variables).transpose(2, 0, 1).reshape(-1)
    return input_set.center.reshape(-1) + input_set.generators @ variables


def _as_graph(net: NeuralNetwork, size: int) -> Tuple[torch.fx.GraphModule, Tuple[int, ...], torch.device]:
    """The network as a graph on the processor, the shape of its input tensor with the batch axis, and the device that
    the network is on. `size` is the count of inputs of the property."""
    model = net.model
    declared = getattr(model, 'meta', {}).get('onnx_input_shape')
    if net.input_size is None and declared:
        dims = tuple(d or 1 for d in declared)
    else:
        dims = (1, *(net.input_size or (size,)))
    if int(np.prod(dims)) != size:
        raise ValueError(f"the property has inputs of {size} entries and the input {dims} of the network has "
                         f"{int(np.prod(dims))}")
    device = next(iter(model.state_dict().values()), torch.zeros(0)).device
    graph = trace_model(model, [dims])              # where the network is: its forward may ask for the device
    return graph if device.type == 'cpu' else copy.deepcopy(graph).cpu(), dims, device


def _time_of_splits() -> Tuple[float, str]:
    """The seconds that 'split' has, and what its note adds when it has used them without a time limit of the call."""
    left = check_time()
    if left < float('inf'):
        return left, ""
    return OWN_SECONDS, f" in {OWN_SECONDS:g} s, {_OWN_TIME}"


class _Linear:
    """A linear property of one network, decided region by region."""

    def __init__(self, model, spec: Spec, proof_box: str, counterexample_box: str, seed: int):
        self.net = _handle(model)
        self.spec = spec
        self.proof_box = proof_box
        self.box = counterexample_box
        self.seed = seed
        self.kept = None if spec.assertions is None else {'assertions': spec.assertions}
        self.open = list(range(len(spec.regions)))

    def search(self, config: FalsifyConfig) -> Outcome:
        shape = sample_shape(self.net.model, self.net.input_size, self.spec.regions[0].lb.size)
        for index in self.open:
            region = self.spec.regions[index]
            _, found = search_box(
                self.net.model, region.lb.reshape(shape), region.ub.reshape(shape), region.prop,
                method=config.method, seed=self.seed, box=self.box, assertions=self.kept,
                **config.options())
            if found is not None:
                return 'SAT', f"a counterexample in region {index}", Counterexample(*found, index)
        total = len(self.spec.regions)
        return 'UNKNOWN', f"no counterexample in {len(self.open)} of {total} regions{self._empty_boxes()}", None

    def _empty_boxes(self) -> str:
        """A note on the open regions in which no input of the network lies, so that nobody reads the failed search
        as a sign of a safe network."""
        entries = [entry_without_a_value(self.net.model, region.lb, region.ub, self.box)
                   for region in (self.spec.regions[index] for index in self.open)]
        empty = [entry for entry in entries if entry is not None]
        if not empty:
            return ""
        return (f"; {len(empty)} of {len(self.spec.regions)} regions hold no {_input_type(self.net.model).__name__} "
                f"input, because of input {empty[0]}, and counterexample_box='input_type' takes the nearest one")

    def prove(self, config: Union[ReachConfig, str]) -> Outcome:
        if config == 'split':
            return self._by_splits()
        input_type = _input_type(self.net.model)
        for index in list(self.open):
            region = self.spec.regions[index].proved
            if config == 'backward':
                lb, ub = _proof_box(region.lb, region.ub, input_type, self.proof_box)
                if verify_specification(reach(self.net, ImplicitStar.from_box(lb, ub), 'approx'),
                                        region.prop).verdict == 'UNSAT':
                    self.open.remove(index)
                continue
            input_set, sets = reach_region(self.net, region, config, self.proof_box)
            if verify_specification(sets, region.prop).verdict == 'UNSAT':
                self.open.remove(index)
                continue
            # An 'exact' run is not exact when `layer_methods` accepts an approximate rule.
            if config.method == 'exact' and sets.exact:
                found = self._confirmed(sets, input_set, self.spec.regions[index])
                if found is not None:
                    return 'SAT', f"a counterexample in region {index}", Counterexample(*found, index)
        total = len(self.spec.regions)
        if not self.open:
            return 'UNSAT', f"every region proved ({total})", None
        return 'UNKNOWN', f"{len(self.open)} of {total} regions not proved", None

    def _by_splits(self) -> Outcome:
        """The searches of `_searches`, each with a share of the time that is left."""
        total, input_type = len(self.spec.regions), _input_type(self.net.model)
        proved = {index: self.spec.regions[index].proved for index in self.open}
        boxes = {index: _proof_box(part.lb, part.ub, input_type, self.proof_box) for index, part in proved.items()}
        ways = self._searches(boxes)
        left, note = _time_of_splits()
        over = time.monotonic() + left
        for number, (search, share, most) in enumerate(ways, 1):
            now, last = time.monotonic(), number == len(ways)
            end = now + min(most, (1.0 if last else share) * (over - now))
            for candidate, index in search(boxes, end, last):
                found = self._replayed(candidate, self.spec.regions[index])
                if found is not None:
                    return 'SAT', f"a counterexample in region {index}", Counterexample(*found, index)
            if not self.open:
                return 'UNSAT', f"every region proved ({total})", None
        check_time()
        return 'UNKNOWN', f"{len(self.open)} of {total} regions not proved{note}", None

    def _searches(self, boxes: dict) -> list:
        """The searches of 'split' in their order: (search, share of the time left, most seconds). A search takes
        `boxes`, its end and whether it is the last one, closes regions and yields (candidate, region).

        Splits of the inputs over the graph of the network come first where they pay. A chain of Linear and ReLU
        layers then has those of `decide.searches`. Any other network has the splits of its ReLUs, when many inputs
        change, and the signs of its ReLUs, when the unsafe inputs lie in an ellipsoid.
        """
        traced, dims, device = _as_graph(self.net, self.spec.regions[0].lb.size)
        chain, every, forever = linear_relu_chain(traced, dims), list(boxes.values()), float('inf')
        if chain is not None:
            ways = [(partial(self._one_by_one, partial(self._on_the_chain, chain, search)), share, forever)
                    for _, search, share in decide.searches(chain)]
            try:
                graph, share = decide.graph_of(traced, dims, every, chain)
            except UnsupportedError:
                return ways
            return [(partial(self._over_the_graph, graph.on(device)), share, forever)] + ways
        ways, reasons, graph = [], [], None
        try:
            graph = decide.read_graph(traced, dims, every).on(device)
            ways.append((partial(self._over_the_graph, graph), decide.graph_share(graph, every), forever))
        except UnsupportedError as reason:
            reasons.append(str(reason))
        try:
            if graph is not None:
                search = decide.layers_of(graph, every, device)
                ways.append((partial(self._one_by_one, partial(decide.split_layers, search)), 1.0, forever))
        except UnsupportedError as reason:
            reasons.append(str(reason))
        if not ways:
            raise UnsupportedError(f"'split' does not take this network: {'; '.join(reasons)}")
        index = self.open[0]
        if len(boxes) < decide.MANY_REGIONS and graph.kinds & {"product", "square"} and decide.prove_in_ellipsoid(
                graph, *boxes[index], self._unsafe(index), 0.0) is not None:
            ways[:0] = [(ways[0][0], 1.0, decide.GRAPH_EASY),
                        (partial(self._one_by_one, partial(decide.prove_in_ellipsoid, graph)), decide.SIGNS_SHARE,
                         forever)]
        return ways

    def _unsafe(self, index: int) -> list:
        """The unsafe set of a region that a proof reads, in groups."""
        return unsafe_groups(self.spec.regions[index].proved.prop)

    @staticmethod
    def _on_the_chain(chain, search, lb, ub, groups, seconds):
        return search(chain, _box_star(lb, ub), groups, seconds)

    def _one_by_one(self, search, boxes: dict, end: float, last: bool):
        """Close the regions that `search` proves, one after the other. Yields (candidate, region)."""
        waiting = len(self.open)
        for turn, index in enumerate(list(self.open)):
            # Each open region gets an equal share of the time that is left, and one that stays open does not end
            # the search: a later one can hold the counterexample.
            seconds = (end - time.monotonic()) / (waiting - turn)
            outcome, x = search(*boxes[index], self._unsafe(index), max(0.0, seconds)) or ('UNKNOWN', None)
            if outcome == 'UNSAT':
                self.open.remove(index)
            elif outcome == 'SAT':
                yield x, index

    def _over_the_graph(self, graph, boxes: dict, end: float, last: bool):
        """Close the regions that splits over the graph prove, all in one search. Yields (candidate, region)."""
        regions = {index: decide.graph_region(*boxes[index], self._unsafe(index)) for index in self.open}
        taken = [index for index in self.open if regions[index] is not None]
        if not taken:
            return
        # A search that is not the last one ends early when it would not get done.
        found = verify_regions(graph, [regions[index] for index in taken], max(0.0, end - time.monotonic()),
                               trial=None if last else decide.GRAPH_TRIAL)
        proved = {index for index, status in zip(taken, found.status) if status is Status.UNSAT}
        self.open = [index for index in self.open if index not in proved]
        for index, status, x in zip(taken, found.status, found.points):
            if status is Status.SAT:
                yield x, index

    def _replayed(self, x: np.ndarray, region: InputRegion) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """The candidate `x` as a counterexample `(x, y)` when the network, run on it, confirms it, else None."""
        net = _on_batches(self).net
        shape = sample_shape(net.model, net.input_size, region.lb.size)
        return replayed(net.model, x, region.lb.reshape(shape), region.ub.reshape(shape), region.prop,
                        box=self.box, assertions=self.kept)

    def _confirmed(self, sets: ReachResult, input_set: Star,
                   region: InputRegion) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """A counterexample `(x, y)` taken from the exact sets of a region, or
        None.

        The exact rules keep the variables of the input set as the first ones
        of every output set (a rule can add thin bands behind them), so a point
        of an output set names the input that is mapped to it. For each set and
        each polytope of the unsafe region that it meets, the candidate is
        the point farthest inside the polytope, which is the least likely to
        be lost to the rounding of the network. A candidate counts only when
        the network, run on it, confirms it. So a set whose variables are not
        those of the input can lose a counterexample but not make one up.
        """
        try:
            shape = sample_shape(self.net.model, self.net.input_size, region.lb.size)
            polytopes = distribute_and_of_or_of_and(unsafe_groups(region.prop))[0]
        except (UnsupportedError, ValueError):
            return None         # no way to run the network on one input, or too many polytopes
        inputs = input_set.num_generators
        for reached in sets:
            if verify_specification([reached], region.prop).verdict == 'UNSAT':
                continue
            star = reached.flatten_to_star() if isinstance(reached, ImageStar) else reached
            if star.num_generators < inputs:
                continue
            for polytope in polytopes:
                try:
                    farthest = violation_lp(star, LinearSpec(polytope.G, polytope.g), include_Cd=True)
                except LPFailure:
                    continue    # not decided: no candidate from this pair
                if farthest is None or farthest[1] > 0:
                    continue
                found = replayed(self.net.model, _input_at(input_set, farthest[0][:inputs]),
                                 region.lb.reshape(shape), region.ub.reshape(shape), region.prop,
                                 box=self.box, assertions=self.kept)
                if found is not None:
                    return found
        return None


class _Nonlinear:
    """A property of one network that is kept as expression trees."""

    def __init__(self, model, result: dict, proof_box: str, counterexample_box: str, seed: int):
        self.net = _handle(model)
        self.result = result
        self.proof_box = proof_box
        self.box = counterexample_box
        self.seed = seed
        self.lb = np.asarray(result['lb'], dtype=np.float64).reshape(-1)
        self.ub = np.asarray(result['ub'], dtype=np.float64).reshape(-1)

    def search(self, config: FalsifyConfig) -> Outcome:
        shape = sample_shape(self.net.model, self.net.input_size, self.lb.size)
        x = falsify_nonlinear(self.net.model, self.lb, self.ub, self.result, shape,
                              n_samples=config.n_samples, seed=self.seed, box=self.box)
        if x is None:
            return 'UNKNOWN', "no counterexample", None
        model = self.net.model
        with torch.no_grad():
            fed = torch.tensor(x, dtype=model_number_type(model)).reshape(1, *shape)
            y = model(fed).detach().cpu().numpy().reshape(-1)
        return 'SAT', "a counterexample", Counterexample(x, y)

    def prove(self, config: Union[ReachConfig, str]) -> Outcome:
        if config == 'backward':
            raise UnsupportedError("'backward' takes linear properties of one network only")
        result = _read_outward(self.result)
        lb, ub = (np.asarray(result[end], dtype=np.float64).reshape(-1) for end in ('lb', 'ub'))
        lb, ub = _proof_box(lb, ub, _input_type(self.net.model), self.proof_box)
        if config == 'split':
            return self._by_splits(result['assertions'], lb, ub)
        input_set = _box_star(lb, ub)
        sets = reach(self.net, input_set, config.method, config=config)
        verdict = verify_nonlinear_reach(
            sets, input_set, result,
            input_predicates_shared=network_keeps_input_predicates(self.net))
        if verdict == 'UNSAT':
            return verdict, "every reach set is free of the unsafe region", None
        return verdict, "the reach sets do not exclude the unsafe region", None

    def _by_splits(self, assertions: list, lb: np.ndarray, ub: np.ndarray) -> Outcome:
        """Splits of the inputs over the graph of the network and of the property."""
        model = self.net.model
        traced, dims, device = _as_graph(self.net, lb.size)
        left, time_note = _time_of_splits()
        try:
            outcome, x, note = decide.split_formula(traced, dims, assertions, lb, ub, left, device=device)
        except UnsupportedError as reason:
            raise UnsupportedError(f"'split' does not take this question: {reason}") from reason
        check_time()
        if outcome == 'SAT':
            shape = sample_shape(model, self.net.input_size, self.lb.size)
            found = replayed(model, x, self.lb.reshape(shape), self.ub.reshape(shape), None, box=self.box,
                             assertions=self.result)
            if found is not None:
                return 'SAT', note, Counterexample(*found)
            outcome, note = 'UNKNOWN', "a candidate that the network does not confirm"
        return outcome, note + (time_note if outcome == 'UNKNOWN' else ""), None


class _Relational:
    """A property over two networks with coupled inputs."""

    def __init__(self, models, spec: dict, proof_box: str, counterexample_box: str, seed: int):
        names = [network['name'] for network in spec['networks']]
        if isinstance(models, Mapping):
            # A network that is declared equal to another one is that one.
            equal = {network['name']: network['relation'][1] for network in spec['networks']
                     if network['relation'] and network['relation'][0] == 'equal-to'}
            models = {**{name: models[same] for name, same in equal.items() if same in models}, **models}
        if not isinstance(models, Mapping) or sorted(models) != sorted(names):
            given = sorted(models) if isinstance(models, Mapping) else type(models).__name__
            raise ValueError(
                f"the property declares the networks {names} and model is {given}. Pass "
                f"model={{{', '.join(f'{name!r}: ...' for name in names)}}}")
        self.nets = [_handle_for(models[name], _declared_shape(spec, name)) for name in names]
        self.spec = spec
        self.proof_box = proof_box
        self.box = counterexample_box
        self.seed = seed

    def search(self, config: FalsifyConfig) -> Outcome:
        found = falsify_relational(*self.nets, self.spec, n_samples=config.n_samples,
                                   seed=self.seed, box=self.box)
        if found is None:
            return 'UNKNOWN', "no counterexample", None
        return 'SAT', "a counterexample", Counterexample(*found)

    def prove(self, config: ReachConfig) -> Outcome:
        spec = _read_outward(self.spec)
        lb, ub = _proof_box(np.asarray(spec['lb'], dtype=np.float64),
                            np.asarray(spec['ub'], dtype=np.float64),
                            _input_type(self.nets[0].model), self.proof_box)
        verdict = verify_relational(*self.nets, dict(spec, lb=lb, ub=ub),
                                    method=config.method, config=config).verdict
        if verdict == 'UNSAT':
            return verdict, "the joint reach set is free of the unsafe set", None
        return verdict, "the joint reach set does not exclude the unsafe set", None


class _SampleBySample(nn.Module):
    """A network whose ONNX file declares an input without a batch axis, as a
    function of a batch of flat inputs. The search feeds several inputs at
    once. The first axis of this input is an axis of the data, so the
    network runs on each input alone, in the shape `declared`."""

    def __init__(self, model: nn.Module, declared: Tuple[int, ...]):
        super().__init__()
        self.model = model
        self.declared = declared
        self.meta = {'onnx_input_dtype': model.meta.get('onnx_input_dtype')}

    def forward(self, batch: torch.Tensor):
        if batch.shape[1] != int(np.prod(self.declared)):
            raise ValueError(f"the property has {batch.shape[1]} inputs and the ONNX file declares "
                             f"the input {self.declared}")
        outputs = []
        for x in batch:
            check_time()
            outputs.append(self.model(x.reshape(self.declared)))
        if not isinstance(outputs[0], torch.Tensor):
            return outputs[0]           # several outputs, which the search refuses
        return torch.stack([y.reshape(-1) for y in outputs])


def _on_batches(backend):
    """The backend for a search: its network takes a batch of inputs, also
    where the ONNX file declares an input without a batch axis. The backend
    itself keeps the loaded network, whose graph the proof reads."""
    net = getattr(backend, 'net', None)
    declared = None if net is None else getattr(net.model, 'meta', {}).get('onnx_input_shape')
    if not declared or None in declared or net.input_size is not None or (declared[0] == 1 and len(declared) > 1):
        return backend
    searched = copy.copy(backend)
    searched.net = NeuralNetwork(_SampleBySample(net.model, declared))
    return searched


def verify(model, spec, *,
           methods: Union[Method, Sequence[Method]] = ('falsify', 'split', 'backward', 'approx'),
           proof_box: str = 'outer', counterexample_box: str = 'as_written',
           seed: int = 0, timeout: Optional[float] = None) -> VerifyResult:
    """
    Decide a property of a network by running `methods` in order.

    Args:
        model: A torch module, a NeuralNetwork or the path of an ONNX file.
            For a property over two networks, a mapping from each declared
            name to its model; a network declared equal to another one may be
            left out. For a property over several inputs, several outputs or
            hidden nodes, or with a comparison between inputs, or an input and
            an output, the path of the ONNX file. The network runs on inputs of
            the shape that the NeuralNetwork or the ONNX file states, else of
            the shape that a VNN-LIB 2 property declares where the network
            accepts it, else on flat inputs.
        spec: A Spec, the path of a VNN-LIB file, or what `load_vnnlib`
            returned.
        methods: The methods, run in this order up to the first that
            decides. 'falsify' searches a counterexample and answers SAT or
            UNKNOWN. 'approx' and 'exact' compute reach sets and answer
            UNSAT or UNKNOWN. For a linear property of one network, 'exact'
            also answers SAT when every layer ran an exact rule and the
            network confirms an input taken from the sets as a
            counterexample. The input set of both is a star of the input
            region, an ImageStar for a linear property of a network that
            has a layer with a rule for an image star only, such as a
            convolution or a pooling layer, and whose input has the three
            axes (channels, height, width). A FalsifyConfig or a ReachConfig
            in place of a name runs that method with its options. 'backward'
            is for the layers of a transformer. It goes from each linear
            function of the property back to the input, through the errors of
            all layers, and answers UNSAT or UNKNOWN. It solves no linear
            program, it has no options, and it takes linear properties of one
            network. Without a `timeout` it ends after 20 seconds if another
            method follows. 'split' halves the input box, with linear bounds of the
            network on every part, until every part is proved or holds a
            counterexample that the network confirms. It also splits ReLUs:
            for Linear and ReLU layers in a row with one linear program per
            case, and for other networks of linear operations and ReLUs, such
            as those with convolutions, if more than 8 inputs change. It
            takes properties of one network, also those kept as expression
            trees, and most networks without attention layers
            (`n2v.refine.graph` lists the operations). It answers SAT, UNSAT
            or UNKNOWN and has no options. Without a `timeout` it ends after
            20 seconds. With one, it uses its whole share. The default runs
            all of these but 'exact'. For a property kept as expression trees
            and for a property over two networks the search draws `n_samples`
            points and reads no other option of a FalsifyConfig.
        proof_box: The box over which an UNSAT is proved. 'outer' (the
            default): each end of the box is moved to its rounding in the
            input type of the network where that lies outside the box.
            'as_written': the box of the property. Under both, a decimal of
            a VNN-LIB text over real numbers that is no float64 number is
            first rounded outward, so the box holds every real number that
            the text accepts.
        counterexample_box: The box in which a counterexample is accepted.
            'as_written' (the default): the point that is fed to the model
            lies in the box of the property. 'input_type': the ends of the
            box are first rounded to the input type of the network, which
            is how the VNN-COMP 2026 checker compares them, and the
            counterexample is a float64 point whose rounding was fed. Under
            'as_written' a float32 network with an input fixed at a value
            that is no float32 number, such as 0.1, has no counterexample.
        seed: The seed of the search.
        timeout: The seconds that the call may take, loading included, None
            for no limit. The methods share them: the last one gets what the
            ones before left, and every other one at most half of that. A
            method that used up its share has the outcome 'timeout' in
            `stages`, and the next one runs. When all the time is over the
            answer is UNKNOWN. The limit is checked before every linear
            program, every set that is built and every batch of the search,
            and none of these is cut short except a linear program. So a call
            can take longer than its limit by one such step or by the loading
            of a model.

    Returns:
        A VerifyResult. SAT carries a counterexample that the model
        confirmed in its own number type at batch size 1. UNSAT states that
        no input of the proof box has an unsafe output, for the real-valued
        function that the stored weights define. A method that has no rule
        for the network or the property (it raised UnsupportedError or
        NotImplementedError) is recorded as 'unsupported' in `stages`, and
        the next method runs.

    Raises:
        TypeError: `model` or `spec` is of a type that is not read.
        ValueError: An unknown method, `proof_box` or `counterexample_box`,
            a `timeout` that is not positive, a property that cannot be read, or models that are not those
            the property declares.
    """
    if proof_box not in ('outer', 'as_written'):
        raise ValueError(f"proof_box must be 'outer' or 'as_written', got {proof_box!r}")
    if counterexample_box not in ('as_written', 'input_type'):
        raise ValueError(
            f"counterexample_box must be 'as_written' or 'input_type', got {counterexample_box!r}")
    configs = _configs(methods)
    timeout = _seconds(timeout)
    # Check before reading the property or rounding its box in this thread.
    require_gradual_underflow()
    started = time.perf_counter()
    with time_limit(timeout):
        return _verify(model, spec, configs, proof_box, counterexample_box, seed, timeout, started)


def _time_is_over() -> bool:
    try:
        check_time()
    except TimeIsUp:
        return True
    return False


def _verify(model, spec, configs: list, proof_box: str, counterexample_box: str, seed: int,
            timeout: Optional[float], started: float) -> VerifyResult:
    """`verify` after the check of its options, inside its time limit."""
    if isinstance(spec, (str, os.PathLike)):
        spec = load_vnnlib(os.fspath(spec))
    prop = _property(spec)
    tensors = prop.tensors if isinstance(prop, Spec) else prop.get('tensors')
    if tensors is not None:
        model = _with_tensors(model, tensors)
    elif isinstance(prop, Spec) or prop['format'] == 'nonlinear':
        model = _handle_for(model, _declared_shape(spec))
    if isinstance(prop, Spec):
        backend = _Linear(model, prop, proof_box, counterexample_box, seed)
    elif prop['format'] == 'nonlinear':
        backend = _Nonlinear(model, prop, proof_box, counterexample_box, seed)
    else:
        backend = _Relational(model, prop, proof_box, counterexample_box, seed)

    stages = []
    for position, config in enumerate(configs, 1):
        searching = isinstance(config, FalsifyConfig)
        name = 'falsify' if searching else config if isinstance(config, str) else config.method
        began, stopped = time.perf_counter(), "stopped"
        try:
            left = check_time()
            if name in _PLAIN and isinstance(backend, _Relational):
                raise UnsupportedError(f"{name!r} takes properties of one network only")
            share = None if position == len(configs) else left / 2
            if share == float('inf'):
                share = OWN_SECONDS if name == 'backward' else None
                stopped = f"stopped after {OWN_SECONDS:g} s, {_OWN_TIME}"
            with time_limit(share):
                outcome, note, found = _on_batches(backend).search(config) if searching else backend.prove(config)
                if outcome == 'UNSAT':
                    # SOUNDNESS: a rule that was stopped lacks sets. Time that is over stays over, so the limit that
                    # holds here, the share of this method, has stopped none. No code below sets a shorter one (see
                    # n2v._budget).
                    check_time()
        except NotImplementedError as error:
            outcome, note, found = 'unsupported', str(error), None
        except TimeIsUp:
            outcome, note, found = 'timeout', stopped, None
        stages.append(Stage(name, outcome, time.perf_counter() - began, note))
        if found is not None and tensors is not None:
            # Behind the outputs follow the hidden nodes and the inputs.
            found = replace(found, y=np.asarray(found.y).reshape(-1)[:tensors['output_size']])
        if outcome in ('SAT', 'UNSAT'):
            return VerifyResult(outcome, found, f"{name}: {note}", time.perf_counter() - started,
                                tuple(stages))
        if outcome == 'timeout' and (position == len(configs) or _time_is_over()):
            limit = "the time limit" if timeout is None else f"the time limit of {timeout:g} s"
            reason = f"{limit} was over. " + ", ".join(
                f"{stage.method}: {stage.note or stage.outcome}" for stage in stages)
            return VerifyResult('UNKNOWN', None, reason, time.perf_counter() - started, tuple(stages))
    reason = "no method decided. " + ", ".join(
        f"{stage.method}: {stage.note or stage.outcome}" for stage in stages)
    return VerifyResult('UNKNOWN', None, reason, time.perf_counter() - started, tuple(stages))


def falsify(model, spec, config: Optional[FalsifyConfig] = None, *,
            counterexample_box: str = 'as_written', seed: int = 0,
            timeout: Optional[float] = None) -> VerifyResult:
    """
    Search a counterexample of a property.

    Args:
        model: As in `verify`.
        spec: As in `verify`.
        config: The options of the search, None for the defaults.
        counterexample_box: As in `verify`.
        seed: The seed of the search.
        timeout: As in `verify`.

    Returns:
        A VerifyResult: SAT with a counterexample that the model confirmed,
        otherwise UNKNOWN. Never UNSAT.
    """
    return verify(model, spec, methods=(FalsifyConfig() if config is None else config,),
                  counterexample_box=counterexample_box, seed=seed, timeout=timeout)
