"""What a run of a closed loop returns."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from n2v.reachability.ode.flow import Segment
from n2v.sets import Star


@dataclass(frozen=True, eq=False)
class Trajectory:
    """One simulated run of a closed loop, or a batch of them.

    A batch has one more axis in front of `states`, `controls` and
    `path_states`.

    Attributes:
        times: The sample times, steps + 1 numbers.
        states: The states at the sample times, (steps + 1, states).
        controls: The control held after each sample, (steps, inputs).
        path_times: The times of `path_states`: the sample times and, for a
            continuous plant, the times between its substeps.
        path_states: The states at these times.
    """
    times: np.ndarray
    states: np.ndarray
    controls: np.ndarray
    path_times: np.ndarray
    path_states: np.ndarray


@dataclass(frozen=True, eq=False)
class NNCSReachResult:
    """The reachable sets of a closed loop, one list of stars per sample.

    Attributes:
        times: The sample times, steps + 1 numbers.
        states: One tuple of stars per sample time; their union holds every
            state the system can have then. `states[0]` is the initial set.
        controls: One tuple of stars per control step; their union holds
            every control the network can give in that step.
        segments: The states between the samples of a continuous plant, in
            the order of time. Empty for a discrete plant.
        method: 'approx' or 'exact'.
        exact: Whether the union of `states[k]` is the set of reachable
            states itself, in real arithmetic, and not only holds it.
        seconds: The wall time of the run.
    """
    times: np.ndarray
    states: Tuple[Tuple[Star, ...], ...]
    controls: Tuple[Tuple[Star, ...], ...]
    segments: Tuple[Segment, ...]
    method: str
    exact: bool
    seconds: float

    def __repr__(self) -> str:
        most = max(len(stars) for stars in self.states)
        return (f"NNCSReachResult({len(self.controls)} steps, at most {most} "
                f"star{'' if most == 1 else 's'} per step, method={self.method!r}, "
                f"exact={self.exact}, seconds={self.seconds:.2f})")

    def bounds(self, W=None) -> Tuple[np.ndarray, np.ndarray]:
        """Bounds of the state, or of W x, at every sample time.

        A linear expression of the state is bounded on the stars themselves,
        which is tighter than combining the bounds of its entries.

        Args:
            W: One row per expression, one column per state; None for the
                state itself.

        Returns:
            (lb, ub): two arrays, one row per sample time and one column per
            state or expression. The bounds are NaN at a time that no state
            of the initial set reaches, which only an empty one gives.
        """
        rows = 0 if W is None else len(np.atleast_2d(np.asarray(W)))
        return _hulls([[_mapped(star, W).bounds() for star in stars] for stars in self.states],
                      rows or self._num_states())

    def segment_bounds(self, W=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bounds of the state, or of W x, between the samples.

        Args:
            W: As in `bounds`.

        Returns:
            (times, lb, ub): row i of the two bounds holds from times[i, 0]
            to times[i, 1].

        Raises:
            ValueError: The plant is discrete and has no time between its
                samples.
        """
        if not self.segments:
            raise ValueError("a discrete plant has no states between its samples; use bounds()")
        # A segment starts with the star that the one before it ends with.
        known, parts = {}, {}
        for segment in self.segments:
            ends = []
            for star in (segment.start, segment.end):
                if id(star) not in known:
                    known[id(star)] = _mapped(star, W).bounds()
                ends.append(known[id(star)])
            parts.setdefault((segment.start_time, segment.end_time), []).append(segment.hull(*ends, W))
        lb, ub = _hulls(list(parts.values()), 0)
        return np.array(list(parts)), lb, ub

    def _num_states(self) -> int:
        return next((stars[0].dim for stars in self.states if stars), 0)


def _mapped(star: Star, W) -> Star:
    """The star, or its image under W."""
    return star if W is None else star.affine_map(np.atleast_2d(np.asarray(W, dtype=np.float64)))


def _hulls(pairs_per_time, width: int) -> Tuple[np.ndarray, np.ndarray]:
    """The smallest box around the bounds (lb, ub) of each time, one row per time. NaN for a time without any."""
    lows, highs = [], []
    for pairs in pairs_per_time:
        if not pairs:
            lows.append(np.full(width, np.nan))
            highs.append(np.full(width, np.nan))
            continue
        lows.append(np.min([lb for lb, _ in pairs], axis=0))
        highs.append(np.max([ub for _, ub in pairs], axis=0))
    return np.array(lows), np.array(highs)


@dataclass(frozen=True, eq=False)
class NNCSVerifyResult:
    """The answer of `NNCS.verify`.

    Attributes:
        verdict: 'UNSAT': no trajectory enters the unsafe set. 'SAT': one
            does, and it is attached. 'UNKNOWN': neither was established.
        reason: One line that says what the verdict rests on.
        time: For a SAT the time at which the trajectory is unsafe, for an
            UNKNOWN the first time at which the sets could not be separated
            from the unsafe set. None otherwise.
        counterexample: The unsafe trajectory of a SAT, None otherwise.
        reach: The reachable sets of an UNSAT and, up to `time`, of an
            UNKNOWN. None for a SAT.
        seconds: The wall time of the call.
    """
    verdict: str
    reason: str
    time: Optional[float]
    counterexample: Optional[Trajectory]
    reach: Optional[NNCSReachResult]
    seconds: float

    def __str__(self) -> str:
        return f"{self.verdict}: {self.reason} ({self.seconds:.2f} s)"
