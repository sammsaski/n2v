"""
Bounds on the share of a population that can be broken, from proofs and counterexamples.

A proof covers every change of one input, and a sample covers a whole population
but no change. Joined, they cover both. Draw N inputs i.i.d. and run a sound
verifier on the property of each draw, for example "no change of this input by at
most eps changes the decision". Let k be the number of draws without a proof, j the
number of draws with a counterexample, and V the probability that a random input can
be broken. With confidence ``1 - beta``,

    CP-(j, N, beta / 2) <= V <= CP+(k, N, beta / 2),

with the two Clopper-Pearson limits of :mod:`n2v.probabilistic.clopper_pearson`. The
number m of draws that can be broken is binomial, j <= m <= k holds in every run, and
both limits grow with the count. A draw that the verifier leaves open, for whatever
reason, therefore widens the range and never makes it wrong.

:func:`n2v.verify_samples` runs the verifier. :func:`certify_verdicts` takes verdicts
that are already there, for example from several processes with a time limit.
"""

from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Optional, Sequence, Tuple

from n2v.probabilistic.clopper_pearson import clopper_pearson_lower, clopper_pearson_upper
from n2v.results import VerifyResult

_VERDICTS = ('UNSAT', 'SAT', 'UNKNOWN')


@dataclass(frozen=True, eq=False)
class SampledDraw:
    """What became of one draw.

    Attributes:
        verdict: 'UNSAT': no change of this draw violates its property. 'SAT':
            one does, also in exact arithmetic. 'UNKNOWN': neither was shown.
        note: What the verdict rests on, or why there is none.
        result: What `n2v.verify` returned, None when it did not get that far.
    """
    verdict: str
    note: str
    result: Optional[VerifyResult] = None


@dataclass(frozen=True)
class JoinedCertificate:
    """A range for the share of a population that can be broken.

    Attributes:
        n_samples: The number of draws N.
        n_proved: The number of draws with a proof.
        n_broken: The number of draws with a counterexample.
        beta: The probability that the range misses the share is at most this.
        lower: The lower end of the range.
        upper: The upper end.
        draws: One :class:`SampledDraw` per draw, in their order. Empty when the
            certificate was made from verdicts alone.
    """
    n_samples: int
    n_proved: int
    n_broken: int
    beta: float
    lower: float
    upper: float
    draws: Tuple[SampledDraw, ...] = field(default=(), compare=False, repr=False)

    @property
    def n_open(self) -> int:
        """The number of draws with neither a proof nor a counterexample."""
        return self.n_samples - self.n_proved - self.n_broken

    @property
    def confidence(self) -> float:
        return 1.0 - self.beta

    def __str__(self) -> str:
        """The guarantee in one sentence, both ends rounded outward, and a line per reason of an open draw."""
        low = _percent(self.lower, ROUND_FLOOR)
        high = _percent(self.upper, ROUND_CEILING)
        lines = [f"With confidence 1 - {float(self.beta)}, between {low} and {high} of the population can be broken "
                 f"({self.n_proved} of {self.n_samples} draws proved, {self.n_broken} broken, {self.n_open} open)"]
        reasons = [draw.note for draw in self.draws if draw.verdict == 'UNKNOWN']
        return '\n'.join(lines + [f"  {reasons.count(r)} open: {r}" for r in dict.fromkeys(reasons)])


def _percent(share: float, rounding: str) -> str:
    """A share in percent with two digits after the point, or two that count for a small one."""
    percent = Decimal.from_float(float(share)) * 100
    digits = 2 if percent == 0 else max(2, 1 - percent.adjusted())
    return f"{percent.quantize(Decimal(1).scaleb(-digits), rounding=rounding)}%"


def certify_verdicts(verdicts: Sequence[str], beta: float = 1e-3) -> JoinedCertificate:
    """The range that verdicts on i.i.d. draws certify.

    Args:
        verdicts: One verdict per draw: 'UNSAT' for a proof that the draw cannot be
            broken, 'SAT' for a counterexample, 'UNKNOWN' for everything else, such as
            a timeout, a full memory or an error. Every draw needs an entry. Leaving
            out the draws without an answer would make the range wrong.
        beta: The failure probability. Each end of the range gets one half of it.

    The number of draws must be fixed before the first verdict is known. A proof and a
    counterexample must speak about the same function: a proof of n2v holds in exact
    arithmetic, so a violation that is no larger than the rounding error of the network
    is 'UNKNOWN' and not 'SAT'. :func:`n2v.verify_samples` checks this.

    Raises:
        ValueError: No verdict, an entry that is none of the three words, or a ``beta``
            outside (0, 1).

    Example:
        >>> c = certify_verdicts(['UNSAT'] * 219 + ['SAT'] * 7 + ['UNKNOWN'] * 14)
        >>> round(c.lower, 4), round(c.upper, 4)
        (0.0057, 0.1629)
    """
    if isinstance(verdicts, str) or len(verdicts) == 0:
        raise ValueError(f"verdicts must be a list with one verdict per draw, got {verdicts!r}")
    for verdict in verdicts:
        if verdict not in _VERDICTS:
            raise ValueError(f"a verdict is 'UNSAT', 'SAT' or 'UNKNOWN', got {verdict!r}. A timeout and an "
                             f"error are 'UNKNOWN'")
    n = len(verdicts)
    proved, broken = (sum(verdict == word for verdict in verdicts) for word in ('UNSAT', 'SAT'))
    if not 0.0 < beta < 1.0:
        raise ValueError(f"beta must be in (0, 1), got {beta}")
    return JoinedCertificate(n, proved, broken, beta, clopper_pearson_lower(broken, n, beta / 2),
                             clopper_pearson_upper(n - proved, n, beta / 2))
