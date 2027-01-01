"""The work of ``n2v verify``, done in a child process (see n2v.cli.vnnlib_cli): the lines that go to stdout."""

import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import n2v
from n2v._api.verify import OWN_SECONDS
from n2v.cli import models, spec
from n2v.cli.settings import DEFAULT_METHODS
from n2v.errors import SpecError
from n2v.nn import NeuralNetwork, ReachConfig
from n2v.utils.vnnlib2 import read_property

# The layers without an exact rule. Under the method 'exact' they run their approximate one, so that the method still
# splits the ReLUs. An UNSAT is as sound as before.
_APPROXIMATE = ("Add", "Sub", "Mul", "Div", "Concat", "MatMul", "Pow", "Softmax", "Sigmoid", "Tanh", "Sin", "Cos",
                "Round", "Floor", "Ceil")

# How far from its finite end, or from 0, an input without a bound is searched.
_WINDOW = 1000.0


def note(text: str) -> None:
    print(f"n2v: {text}", file=sys.stderr, flush=True)


def verify(query_path: str, networks: Sequence[str], workers: int, folder: Optional[str], scratch: str,
           methods: Sequence[str] = DEFAULT_METHODS, deadline: Optional[float] = None) -> List[str]:
    """Decide the query and return the lines for stdout: the verdict, then the assignment of a `sat`, unless
    `folder` takes it. `scratch` is an empty folder for changed copies of the ONNX files. The `methods` of
    `n2v.verify` run in their order, until the `deadline` of time.monotonic(). They share the time as in `n2v.verify`:
    every method but the last gets at most half of what is left."""
    query = spec.load_query(query_path)
    spec.check_fragment(query)
    paths = spec.resolve_networks(query, networks)
    for network in query.networks:
        models.check_onnx(network, paths[network.name])
    if folder is not None:
        spec.check_folder(folder)
    verdict, assignment = _decide(query, paths, workers, scratch, methods, deadline)
    if assignment is None:
        return [verdict]
    if folder is None:
        return [verdict, *spec.assignment_lines(query, assignment)]
    spec.write_assignment(query, assignment, folder)
    return [verdict]


def _decide(query: spec.Query, paths: Dict[str, str], workers: int, scratch: str,
            names: Sequence[str], deadline: Optional[float]) -> Tuple[str, Optional[spec.Assignment]]:
    """The verdict, with the assignment of a `sat`.

    `n2v.verify` searches with the decimals of the query as the nearest float64, which is what a network can be fed, and
    proves with them rounded outward.
    """
    prop = _read(spec.engine_text(query))
    if not _regions(prop):
        note("no input satisfies the asserts over the inputs")
        return "unsat", None
    model = _load(query, paths, scratch)
    n2v.set_parallel(True, n_workers=workers)
    exact = ReachConfig(method="exact", parallel=workers > 1, n_workers=workers, bounds_prepass="interval",
                        layer_methods=dict.fromkeys(_APPROXIMATE, "approx"))
    methods = [exact if name == "exact" else name for name in names]
    reason = _no_proof(prop)
    if reason:
        note(f"only a counterexample is searched: {reason}")
        methods = [name for name in names if name == "falsify"]
        for region in _regions(prop):
            _close(region)

    failure = None
    for position, method in enumerate(methods, 1):
        left = None if deadline is None else deadline - time.monotonic()
        if left is not None and left <= 0.0:
            return "timed-out", None
        last = position == len(methods)
        # Every call of n2v.verify has one method, so the time that 'backward' has before another one is set here.
        share = left if last else left / 2 if left is not None else OWN_SECONDS if method == "backward" else None
        try:
            # Both boxes as they are written: the query is about real numbers, so the rounding of the network's input
            # type has no place in it, and the point that is printed is checked below.
            result = n2v.verify(model, prop, methods=method, proof_box="as_written",
                                counterexample_box="input_type", timeout=share)
        except Exception as error:          # one method that fails leaves the others
            note(f"{getattr(method, 'method', method)} failed: {type(error).__name__}: {error}")
            failure = failure or error
            continue
        for stage in result.stages:
            note(f"{stage.method}: {stage.outcome} in {stage.seconds:.2f} s, {stage.note}")
        if result.verdict == "UNSAT":
            return "unsat", None
        if result.verdict == "SAT":
            assignment = _assignment(query, paths, result.counterexample.x)
            if assignment is not None:
                return "sat", assignment
            note("the counterexample does not hold in float64 and is dropped")
        elif result.stages[-1].outcome == "timeout" and position == len(methods):
            return "timed-out", None
    if failure is not None:
        raise failure
    return "unknown", None


def _read(text: str) -> dict:
    """The property as n2v's reader gives it, without the regions that hold no input."""
    try:
        prop = read_property(text)
    except SpecError as error:
        raise spec.CLIError(f"n2v does not support the query: {error}") from error
    if "pairs" in prop:
        prop["pairs"] = [region for region in prop["pairs"] if _holds_a_point(region)]
    return prop


def _holds_a_point(region: dict) -> bool:
    return bool((region["lb"] <= region["ub"]).all())


def _regions(prop: dict) -> List[dict]:
    """The input boxes of a property, as dicts with 'lb' and 'ub'. A property that is not linear has one."""
    if "pairs" in prop:
        return prop["pairs"]
    return [prop] if _holds_a_point(prop) else []


def _no_proof(prop: dict) -> Optional[str]:
    """Why no proof is tried, or None. A star keeps one row per entry of the input and one column per entry that is
    not fixed, so an image without fixed pixels can ask for more memory than there is."""
    if prop.get("format") == "relational":
        return None               # coupled inputs may be bounded by the inputs of the other network
    boxes = [region.get("outward", region) for region in _regions(prop)]
    if not all(np.isfinite(r["lb"]).all() and np.isfinite(r["ub"]).all() for r in boxes):
        return "an input has no finite lower and upper bound"
    needed = 8 * max(r["lb"].size * (np.count_nonzero(r["ub"] > r["lb"]) + 1) for r in boxes)
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if needed > memory // 2:
        return f"the set of its inputs takes {needed / 2 ** 30:.0f} GiB"
    return None


def _close(region: dict) -> None:
    """Give the open ends of a box a finite place, for the search. No proof reads the region after this."""
    region.pop("outward", None)
    lb, ub = region["lb"], region["ub"]
    low = np.where(np.isfinite(lb), lb, np.where(np.isfinite(ub), ub - _WINDOW, -_WINDOW))
    region["ub"] = np.where(np.isfinite(ub), ub, np.where(np.isfinite(lb), lb + _WINDOW, _WINDOW))
    region["lb"] = low


def _load(query: spec.Query, paths: Dict[str, str], scratch: str):
    """What `n2v.verify` takes as its model: the network, or one network per declared name."""
    loaded = {}
    for network in query.networks:
        try:
            loaded[network.name] = NeuralNetwork.from_onnx(models.prepare_onnx(network, paths[network.name], scratch))
        except Exception as error:          # the converter raises KeyError and others on a graph it cannot take
            raise spec.CLIError(f"n2v cannot load {paths[network.name]}: {type(error).__name__}: {error}") from error
    return loaded if len(loaded) > 1 else loaded[query.networks[0].name]


def _assignment(query: spec.Query, paths: Dict[str, str], x: np.ndarray) -> Optional[spec.Assignment]:
    """The full assignment at the joint input `x`, or None where it does not satisfy the query.

    The search ran the network in the number type of its file. Over the real numbers its output can be another one,
    so it is computed again in float64 on the original file, and every assert is checked on the printed decimals.
    """
    assignment, start = {}, 0
    for network in query.networks:
        source, target = network.inputs[0], network.outputs[0]
        part = np.asarray(x, dtype=np.float64).reshape(-1)[start:start + source.size]
        start += source.size
        y = models.forward64(paths[network.name], part.reshape(source.shape))
        if y.size != target.size or not np.isfinite(y).all():
            return None
        assignment[source.name] = spec.input_decimals(query, part)
        assignment[target.name] = spec.decimals(y)
    return assignment if spec.satisfies(query, assignment) else None
