"""The time limit of an instance, kept by a small process of its own.

The limit counts from the start of the program. Loading the libraries takes
seconds of it, and native code (one large matrix product, one linear program)
can run past an alarm, because Python delivers a signal only between two of
its own steps. So the runner calls `supervise` before it loads anything: the
work continues in a child process, and the parent ends it at the limit.
"""

import json
import logging
import os
import shutil
import signal
import sys
import tempfile
import time


def arguments(argv):
    """The arguments without `--log FILE`, and FILE or None."""
    argv = list(argv)
    if "--log" in argv[:-1]:
        at = argv.index("--log")
        return argv[:at] + argv[at + 2:], argv[at + 1]
    return argv, None


def _reserve(timeout):
    """Seconds before the limit at which work that still runs is killed: freeing its gigabytes takes time too."""
    return min(1.0, timeout / 10)


def time_left(timeout, started):
    """Seconds left for the work, when the program began at `started` on the monotonic clock.

    They end half a reserve before the kill, so that the work can write its record."""
    return timeout - 1.5 * _reserve(timeout) - (time.monotonic() - started)


def _end_with_parent(parent):
    """Ask Linux to end this process when its parent ends."""
    if sys.platform.startswith("linux"):
        import ctypes
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)   # 1 is PR_SET_PDEATHSIG
        if os.getppid() != parent:
            os._exit(1)


def leave(code):
    """End the program now. What the libraries do at the end takes a second or more and changes no answer."""
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def supervise(argv):
    """Return in a child process that ends in time; the caller does its work there.

    The parent does not return. When the child ends, the parent ends with the
    same exit code (128 + the signal, as a shell reports it). Shortly
    before the limit it kills the child and writes `timeout`. The child's
    temporary files are in a folder that the parent removes. Without `fork`,
    or with arguments that the runner will refuse, nothing happens.
    """
    started = time.monotonic()
    args, log_file = arguments(argv)
    args = [arg for arg in args if not arg.startswith("--")]
    try:
        results_file, timeout = args[3], float(args[4])
    except (IndexError, ValueError):
        return
    if not hasattr(os, "fork"):
        return
    scratch = tempfile.mkdtemp(prefix="n2v_")
    parent = os.getpid()
    child = os.fork()
    if child == 0:
        tempfile.tempdir = os.environ["TMPDIR"] = scratch
        _end_with_parent(parent)
        return
    while time.monotonic() - started < timeout - _reserve(timeout):
        ended, status = os.waitpid(child, os.WNOHANG)
        if ended:
            shutil.rmtree(scratch, ignore_errors=True)
            code = os.waitstatus_to_exitcode(status)
            os._exit(code if code >= 0 else 128 - code)
        time.sleep(0.01)
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    shutil.rmtree(scratch, ignore_errors=True)
    with open(results_file, "w") as f:
        f.write("timeout")
    if log_file:
        with open(log_file, "w") as f:
            json.dump({"result": "timeout", "seconds": round(time.monotonic() - started, 3), "decided_by": "",
                       "reason": "the time limit ended a step that no alarm interrupts", "stages": []}, f, indent=1)
            f.write("\n")
    print("timeout", flush=True)
    os._exit(0)
