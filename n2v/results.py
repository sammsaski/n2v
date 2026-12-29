"""
What a run returns.

LayerRecord and RunRecord are the record of one reach run; ReachResult is
what `n2v.reach` returns for the sound methods. VerifyResult, with its
Counterexample and one Stage per method, is what `n2v.verify` and
`n2v.falsify` return, and SupportReport what `n2v.check_support` returns.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class LayerRecord:
    """What ran at one layer of a reach run.

    Attributes:
        reference: n2v's reference of the layer, such as ReLU_2.
        rule: The name of the rule that ran, such as relu_star_exact. An
            operation that the graph walk computes itself (a reshape, a sum
            of two branches, a concatenation) has no rule of the table: the
            text is 'graph walk (exact)' or 'graph walk (approx)', by the
            method of the layer.
        sets_in: The number of sets that entered the layer; for a layer
            with several operands, of the operand with the most.
        sets_out: The number of sets that left it.
        seconds: The wall time of the layer.
    """
    reference: str
    rule: str
    sets_in: int
    sets_out: int
    seconds: float

    @property
    def exact(self) -> bool:
        """Whether the layer ran an exact rule: the sets that left are the
        image of the sets that entered, in real arithmetic."""
        return self.rule.endswith('_exact') or self.rule == 'graph walk (exact)'

    def line(self, width: int = 0, rule_width: int = 0) -> str:
        """The row as one line of text, its first two columns padded to the
        given widths."""
        return (f"  {self.reference:<{width}}  {self.rule:<{rule_width}}  {self.sets_in:>7}  "
                f"{self.sets_out:>8}  {self.seconds:>7.3f}")


@dataclass
class RunRecord:
    """The record of one reach run: what was asked, one row per layer in
    the order the layers ran, and what came out.

    The walk fills it as the layers finish and writes each line at level
    INFO to the logger of its module: `n2v.nn.reach` for a torch network,
    `n2v.nn.graph_neural_network` for a graph network. Printing the record
    prints the whole table.

    Attributes:
        header: The method, the per-layer methods, the input set with its
            dimension and bounds, the number type of the run and the number
            types of the weights.
        layers: One LayerRecord per layer.
        result: The number and the type of the output sets, and whether
            they are exact in real arithmetic. Where they are not, the
            number of layers that ran an over-approximating rule.
        output_shape: The shape of the tensor the model returns for one
            input, as the forward gives it (with its batch axis of 1 where
            the model has one). None when the run does not know the
            shapes of the model's tensors.
    """
    header: str = ''
    layers: List[LayerRecord] = field(default_factory=list)
    result: str = ''
    output_shape: Optional[Tuple[int, ...]] = None

    @property
    def exact(self) -> bool:
        """Whether every layer ran an exact rule."""
        return all(row.exact for row in self.layers)

    def __str__(self) -> str:
        width = max([len(row.reference) for row in self.layers] + [3])
        rule_width = max([len(row.rule) for row in self.layers] + [4])
        lines = [self.header,
                 f"  {'ref':<{width}}  {'rule':<{rule_width}}  sets in  sets out  seconds"]
        lines += [row.line(width, rule_width) for row in self.layers]
        return '\n'.join(line for line in lines + [self.result] if line)


class ProvenEmpty(list):
    """The reach sets of an input set that has no point.

    The walk drops a set only with a proof that it has no point. Where it
    ends with no set, `reach_pytorch_model` and `NeuralNetwork.reach`
    return this empty list in place of a bare one. `verify_specification`
    answers UNSAT for it and refuses a bare empty list, which carries no
    proof.
    """


class ReachResult(Sequence):
    """
    The sets of a sound reach run: their union holds every output of the
    model on the input set.

    A ReachResult is a read-only sequence of its sets: len(), indexing and
    iteration give the sets.

    Attributes:
        sets: The output sets, a tuple.
        method: The method of the call, 'approx' or 'exact'.
        exact: True when every layer ran an exact rule; the union of the
            sets is then the image of the input set in real arithmetic.
        seconds: The wall time of the run.
        record: The RunRecord of the run.
        output_shape: The shape of the tensor the model returns for one
            input (see RunRecord), or None.
    """

    def __init__(self, sets: Sequence, method: str, record: RunRecord, seconds: float) -> None:
        self.sets: Tuple = tuple(sets)
        self.method = method
        self.record = record
        self.exact: bool = record.exact
        self.output_shape: Optional[Tuple[int, ...]] = record.output_shape
        self.seconds = float(seconds)

    def __len__(self) -> int:
        return len(self.sets)

    def __getitem__(self, index):
        return self.sets[index]

    def __repr__(self) -> str:
        kinds = ' and '.join(sorted({type(s).__name__ for s in self.sets})) or 'sets'
        return (f"ReachResult({len(self.sets)} {kinds}, method={self.method!r}, "
                f"exact={self.exact}, seconds={self.seconds:.3f})")

    def is_empty(self) -> bool:
        """Whether the result has no set. The walk drops a set only with a
        proof that it has no point, so an empty result says that the input
        set has none."""
        return not self.sets

    def estimate_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cheap bounds of every output entry over all the sets: the lowest
        lower and the highest upper end of the sets' own estimate_bounds().

        Returns:
            (lb, ub): two vectors, in the order the sets store their entries.

        Raises:
            ValueError: The result is empty.
        """
        return self._hull([s.estimate_bounds() for s in self.sets])

    def bounds(self, *, lp_solver: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Bounds of every output entry over all the sets: the lowest lower
        and the highest upper end of the sets' own bounds().

        Args:
            lp_solver: The LP solver for the sets that solve an LP; None
                for the solver of the settings.

        Returns:
            (lb, ub): two vectors, in the order the sets store their entries.

        Raises:
            ValueError: The result is empty.
        """
        return self._hull([s.bounds(lp_solver=lp_solver) for s in self.sets])

    def _hull(self, pairs: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        if not pairs:
            raise ValueError("an empty ReachResult has no bounds: it holds no output")
        lows = [np.asarray(lb, dtype=np.float64).reshape(-1) for lb, _ in pairs]
        highs = [np.asarray(ub, dtype=np.float64).reshape(-1) for _, ub in pairs]
        return np.min(lows, axis=0), np.max(highs, axis=0)


@dataclass(frozen=True, eq=False)
class Counterexample:
    """An input of a property's region whose output is unsafe.

    Attributes:
        x: The input, flat, in the row-major order of the model's input.
        y: The output of the model at `x`, flat, as the model computed it
            in its own number type at batch size 1.
        region: The index of the input region `x` lies in; 0 for a property
            with one region.
    """
    x: np.ndarray
    y: np.ndarray
    region: int = 0


@dataclass(frozen=True)
class Stage:
    """What one method of a `verify` call did.

    Attributes:
        method: 'falsify', 'approx', 'exact', 'backward' or 'split'.
        outcome: 'SAT', 'UNSAT' or 'UNKNOWN', 'unsupported' where the
            method has no rule for the network or the property, or 'timeout'
            where the time limit of the call stopped it.
        seconds: The time the method took.
        note: What the outcome rests on: the regions decided, or the
            message of the refusal.
    """
    method: str
    outcome: str
    seconds: float
    note: str = ''


@dataclass(frozen=True, eq=False)
class VerifyResult:
    """The answer of `n2v.verify` and of `n2v.falsify`.

    Attributes:
        verdict: 'SAT': the property has a counterexample, which is
            attached. 'UNSAT': no input of any region has an unsafe output.
            'UNKNOWN': neither was established, and `reason` says why.
        counterexample: The counterexample of a SAT, None otherwise.
        reason: One line: the method that decided, or why nothing did.
        seconds: The time of the whole call, the loading of a model and of
            a property file included.
        stages: One record per method that ran, in order.
    """
    verdict: str
    counterexample: Optional[Counterexample]
    reason: str
    seconds: float
    stages: Tuple[Stage, ...] = ()

    def __str__(self) -> str:
        lines = [f"{self.verdict}: {self.reason} ({self.seconds:.2f} s)"]
        lines += [f"  {stage.method:<8} {stage.outcome:<11} {stage.seconds:8.2f} s  {stage.note}".rstrip()
                  for stage in self.stages]
        return '\n'.join(lines)


@dataclass(frozen=True)
class SupportReport:
    """Which rule the sound reach has for each layer of a network.

    Attributes:
        supported: Every layer has a rule of its method. It does not say
            that a run ends in time, and a rule can still refuse the sets
            that reach it.
        layers: One `(reference, type, method, rule)` per layer, in the
            order of the graph: n2v's reference of the layer (a key of
            `layer_methods`), its type, the method asked for it, and the
            name of the rule. The rule is None for a gap, and for a
            function or method call that the walk answers itself.
        gaps: One line per layer without a rule, starting with the
            reference of the layer, with the way around it where there is
            one.
    """
    supported: bool
    layers: Tuple[Tuple[str, str, str, Optional[str]], ...]
    gaps: Tuple[str, ...]

    def __str__(self) -> str:
        width = max([len(reference) for reference, _, _, _ in self.layers] + [3])
        missing = {line.split(':', 1)[0] for line in self.gaps}
        lines = [f"  {reference:<{width}}  {method:<6}  "
                 f"{rule or ('no rule' if reference in missing else 'decided by the walk')}"
                 for reference, _, method, rule in self.layers]
        count = len(self.gaps)
        head = ("every layer has a rule" if self.supported
                else f"{count} layer{'' if count == 1 else 's'} without a rule")
        return '\n'.join([head] + lines + list(self.gaps))
