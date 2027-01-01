"""The work of one question of ``n2v batch``, done in a process of its own (see n2v.cli.batch)."""

import os
import signal
import threading
import time
from typing import Any, Mapping, Optional, Tuple

import numpy as np

import n2v

# What `n2v.verify` says in capitals, in the words of the VNN-LIB standard.
_WORDS = {"SAT": "sat", "UNSAT": "unsat", "UNKNOWN": "unknown"}

# (verdict, method, note, counterexample as (x, y))
Answer = Tuple[str, str, str, Optional[Tuple[np.ndarray, np.ndarray]]]


def ask(question, options: Mapping[str, Any], workers: int) -> Answer:
    """The answer of `n2v.verify` to the question."""
    n2v.set_parallel(workers > 1, n_workers=workers)
    result = n2v.verify(question.network, question.property, **options)
    if result.verdict == "UNKNOWN":
        stopped = result.stages and result.stages[-1].outcome == "timeout"
        return "timed-out" if stopped else "unknown", "", result.reason, None
    found = result.counterexample
    return (_WORDS[result.verdict], result.stages[-1].method, result.reason,
            None if found is None else (np.asarray(found.x), np.asarray(found.y)))


def _out_of_memory(error: BaseException) -> bool:
    return isinstance(error, MemoryError) or "allocate memory" in str(error) or "out of memory" in str(error)


def serve(work, question, options, workers: int, answers, lifeline) -> None:
    """The body of the process: send what `work` returns, or an error as an answer, with the time of its end."""
    os.setsid()                   # a process group of its own, which the command stops as a whole
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.SIG_DFL)

    def stop_with_the_command():
        try:
            lifeline.recv()       # ends when the command is gone, however it ended
        except (EOFError, OSError):
            pass
        os.killpg(0, signal.SIGKILL)

    threading.Thread(target=stop_with_the_command, daemon=True).start()
    try:
        answer = work(question, options, workers)
    except Exception as error:    # one question that fails leaves the others
        text = " ".join(f"{type(error).__name__}: {error}".split())
        answer = ("memory" if _out_of_memory(error) else "error", "", text, None)
    answers.send((time.monotonic(), answer))      # one clock for all processes of the system
