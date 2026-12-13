"""
What a run returns.

LayerRecord and RunRecord are the record of one reach run; ReachResult is
what `n2v.reach` returns for the sound methods.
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

    The walk fills it as the layers finish and writes each line to the
    logger `n2v.nn.reach` at level INFO. Printing the record prints the
    whole table.

    Attributes:
        header: The method, the per-layer methods, the input set with its
            dimension and bounds, the number type of the run and the number
            types of the weights.
        layers: One LayerRecord per layer.
        result: The number and the type of the output sets, and whether
            they are exact in real arithmetic; where not, the first layer
            that ran an over-approximating rule.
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
