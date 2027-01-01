"""The time limit of a call, as `n2v.verify(..., timeout=)` sets it.

`time_limit(seconds)` sets a limit for the code of a with block, and `check_time()` raises `TimeIsUp` once the limit
is over. The code that can take long calls it: before every linear program, for every set that is built, for every
batch of the search and for every step of a backward pass.

SOUNDNESS: a computation whose time is over must not return. A list of sets that lacks a set, or an empty list, says
that nothing (else) is reachable, so the only way out is an exception. `TimeIsUp` is no subclass of `Exception`. The
handlers `except Exception` in n2v stand for a solve that failed or a layer without a rule, and go on with a
replacement. None of them may take the end of the time for such a failure.

`n2v.verify` also checks the time once more before it answers UNSAT. Time that is over stays over, so no computation
below was stopped by the limit that holds there, whatever a handler did with the exception. This says nothing about a
shorter `time_limit` further inside: code that sets one must handle its end itself and must not go on to a proof.
"""

import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterator, Optional

_clock = time.monotonic         # the same clock in a process started by fork
_current = threading.local()    # .deadline: the end of the shortest limit around the running code


class TimeIsUp(BaseException):
    """The time limit around the running code is over."""


def check_time() -> float:
    """The seconds until the limit around the running code, infinite without one and never 0 or less.

    Raises:
        TimeIsUp: The limit is over.
    """
    deadline = getattr(_current, 'deadline', None)
    if deadline is None:
        return float('inf')
    left = deadline - _clock()
    if left <= 0:
        raise TimeIsUp
    return left


@contextmanager
def _deadline(end: Optional[float]) -> Iterator[None]:
    before = getattr(_current, 'deadline', None)
    _current.deadline = end if before is None else before if end is None else min(before, end)
    try:
        yield
    finally:
        _current.deadline = before


def time_limit(seconds: Optional[float]):
    """A with block that may take `seconds`, None for no limit of its own. The limit of a block around it stays in
    force. It holds in this thread, and in the processes that the block starts by fork."""
    return _deadline(None if seconds is None else _clock() + seconds)


def under_the_same_limit(function: Callable) -> Callable:
    """`function` with the limit that holds here, for a pool of threads: a limit belongs to its thread."""
    end = getattr(_current, 'deadline', None)
    if end is None:
        return function

    def limited(*args):
        with _deadline(end):
            return function(*args)
    return limited
