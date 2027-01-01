"""Stand-ins for `n2v.verify` in the tests of `n2v batch`. A child process imports this file by its name."""

import multiprocessing
import multiprocessing.util
import os
import signal
import time
from pathlib import Path

import numpy as np

HELD = []


def answers(question, options, workers):
    return "unsat", "approx", "a stub", None


def finds(question, options, workers):
    """A counterexample whose input tells the question."""
    return "sat", "falsify", "a stub", (np.array([ord(question.vnnlib)]), np.zeros(1))


def hangs(question, options, workers):
    helper = multiprocessing.get_context("fork").Process(target=time.sleep, args=(600,))
    helper.start()
    Path(question.network + f".{question.vnnlib}.pid").write_text(f"{os.getpid()} {helper.pid}")
    time.sleep(600)


def is_late(question, options, workers):
    time.sleep(1.5)
    return "unsat", "approx", "too late", None


def dies(question, options, workers):
    os.kill(os.getpid(), signal.SIGSEGV)


def dies_and_leaves_a_helper(question, options, workers):
    """The helper holds the sending end of the answers, so the command does not see it closed."""
    multiprocessing.get_context("fork").Process(target=time.sleep, args=(600,)).start()
    os.kill(os.getpid(), signal.SIGSEGV)


def raises(question, options, workers):
    raise RuntimeError("no such\nlayer, \"X\"")


def eats(question, options, workers):
    held = []
    while True:
        held.append(np.ones(2 ** 22))           # 32 MiB
        time.sleep(0.01)


def eats_in_a_child(question, options, workers):
    multiprocessing.get_context("fork").Process(target=eats, args=(question, options, workers)).start()
    time.sleep(600)


def cannot_allocate(question, options, workers):
    np.ones(2 ** 55)


def second_hangs(question, options, workers):
    if "violated" in question.vnnlib:
        Path(question.property).parent.parent.joinpath("hangs.pid").write_text(str(os.getpid()))
        time.sleep(600)
    return answers(question, options, workers)


def answers_and_ends_slowly(question, options, workers):
    HELD.append(multiprocessing.RLock())              # torch.fx holds one for its progress bar
    multiprocessing.util.Finalize(None, time.sleep, (0.4,), exitpriority=10)
    return answers(question, options, workers)
