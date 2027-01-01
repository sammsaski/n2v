"""The solver command line of the VNN-LIB standard, version 2.1, chapter 6.

    n2v --name | --version
    n2v verify QUERY --network NAME=PATH [--timeout SECONDS] [--serialise-assignments FOLDER] [--workers N]
    n2v supports --CAPABILITY

`n2v reach`, `n2v batch` and `n2v compare` (modules of these names) are no part of the standard.

`verify` does its work in a forked child process (n2v.cli._worker). The parent waits, stops the child and everything
the child started when the time is up, and prints. While it waits, file descriptor 1 is stderr, so nothing that a
library prints can reach stdout.
"""

import argparse
import contextlib
import multiprocessing
import os
import signal
import sys
import tempfile
import threading
import time
import traceback
from typing import Tuple

from n2v.cli import batch, compare, reach
from n2v.cli.capabilities import CAPABILITIES
from n2v.cli.settings import DEFAULT_METHODS, UsageError, read_methods

NAME = "n2v: Neural Network Verification Tool for Python/PyTorch"

# The time kept back from --timeout for stopping the child and leaving the interpreter.
_RESERVE_S = 0.5
_SIGNALS = tuple(getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name))


def _count(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of at least 1")
    return value


def _methods(text: str) -> Tuple[str, ...]:
    names = tuple(name.strip() for name in text.split(","))
    try:
        read_methods(names)
    except UsageError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return names


def build_parser() -> argparse.ArgumentParser:
    # A subparser does not inherit allow_abbrev.
    parser = argparse.ArgumentParser(prog="n2v", allow_abbrev=False,
                                     description="The command line of the VNN-LIB standard, version 2.1.")
    parser.add_argument("--name", action="store_true", help="print the name of the solver")
    parser.add_argument("--version", action="store_true", help="print the version of the solver")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    verify = commands.add_parser("verify", allow_abbrev=False, help="decide a VNN-LIB query",
                                 description="Decide a VNN-LIB 2.0 or 2.1 query over the element type `real`.")
    verify.add_argument("query", metavar="QUERY", help="the query file")
    verify.add_argument("--network", action="append", default=[], metavar="NAME=PATH",
                        help="the ONNX file of a declared network; once per network that is not equal-to another")
    verify.add_argument("--timeout", type=_count, metavar="SECONDS",
                        help="print timed-out when the run takes longer; no limit by default")
    verify.add_argument("--serialise-assignments", metavar="FOLDER",
                        help="write a satisfying assignment as FOLDER/<variable>.pb instead of printing it")
    verify.add_argument("--workers", type=_count, metavar="N",
                        help="not part of the standard: the number of parallel workers; every core by default")
    verify.add_argument("--methods", type=_methods, metavar="NAMES", default=DEFAULT_METHODS,
                        help="not part of the standard: falsify, approx, exact, backward and split, with commas, in "
                             "the order in which they run; falsify,split,backward,approx,exact by default")

    supports = commands.add_parser("supports", allow_abbrev=False, help="print what n2v supports",
                                   description="Print one capability, as section 6.4 of the standard defines it.")
    group = supports.add_mutually_exclusive_group(required=True)
    for capability in CAPABILITIES:
        group.add_argument(f"--{capability}", dest="capability", action="store_const", const=capability)

    sets = commands.add_parser("reach", allow_abbrev=False, help="bound the outputs of a network",
                               description="Bound the outputs of a network over the input regions of a property. "
                                           "Not part of the standard.")
    reach.add_arguments(sets)
    sets.set_defaults(parser=sets, run=reach.command)

    many = commands.add_parser("batch", allow_abbrev=False, help="decide every question of a list",
                               description="Decide every question of a list, each in a process of its own. "
                                           "Not part of the standard.")
    batch.add_arguments(many)
    many.set_defaults(parser=many, run=batch.command)

    two = commands.add_parser("compare", allow_abbrev=False, help="compare two tables of n2v batch",
                              description="Say what changed between two tables of n2v batch. Not part of the standard.")
    compare.add_arguments(two)
    two.set_defaults(parser=two, run=compare.command)
    return parser


# ---------------------------------------------------------------------------
# stdout
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _own_stdout():
    """Make file descriptor 1 a copy of stderr for the time of the block, and yield a file on the real stdout."""
    # With a standard stream closed, the next file that is opened would take its number.
    while True:
        fd = os.open(os.devnull, os.O_RDWR)
        if fd > 2:
            os.close(fd)
            break
    if sys.stderr is None:
        sys.stderr = open(2, "w", closefd=False)
    python_stdout = sys.stdout
    if python_stdout is not None:
        python_stdout.flush()
    with os.fdopen(os.dup(1), "w") as real:
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        try:
            yield real
        finally:
            real.flush()
            sys.stderr.flush()
            os.dup2(real.fileno(), 1)
            sys.stdout = python_stdout


# ---------------------------------------------------------------------------
# The child process
# ---------------------------------------------------------------------------

class _Interrupted(Exception):
    def __init__(self, signum):
        super().__init__(signum)
        self.signum = signum


class _Failed(Exception):
    """The child gave no answer. The message says why."""


def _process_age() -> float:
    """The seconds since this process started, from /proc; 0 where there is none."""
    try:
        with open("/proc/self/stat") as f:
            started = int(f.read().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK")
        return max(0.0, time.clock_gettime(time.CLOCK_BOOTTIME) - started)
    except (OSError, ValueError, IndexError, AttributeError):
        return 0.0


def _run_child(work, answer, lifeline) -> None:
    """The body of the child: send ('answer', what work returns) or ('error', a message)."""
    os.setsid()                   # a process group of its own, which the parent stops as a whole
    for s in _SIGNALS:
        signal.signal(s, signal.SIG_DFL)
    reader, writer = lifeline
    os.close(writer)

    def stop_with_the_parent():
        os.read(reader, 1)        # returns when the parent is gone, however it ended
        os.killpg(0, signal.SIGKILL)

    threading.Thread(target=stop_with_the_parent, daemon=True).start()
    from n2v.cli.spec import CLIError
    try:
        answer.send(("answer", work()))
    except CLIError as error:
        answer.send(("error", str(error)))
    except Exception as error:    # reported with the traceback; the parent exits with 1
        traceback.print_exc(file=sys.stderr)
        answer.send(("error", f"{type(error).__name__}: {error}"))


def _supervise(work, deadline):
    """Run `work` in a child process and return its result, or None when `deadline` (of time.monotonic) passes.

    The child is forked, so that it does not import torch a second time. That is safe as long as this process has not
    run a large torch operation, which would leave torch's thread pool unusable in the child.

    Raises:
        _Failed: The child reported an error or died.
        _Interrupted: This process got a signal to stop.
    """
    def interrupt(signum, _frame):
        for s in _SIGNALS:        # the clean-up below runs undisturbed
            signal.signal(s, signal.SIG_IGN)
        raise _Interrupted(signum)

    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    lifeline = os.pipe()
    child = context.Process(target=_run_child, args=(work, sender, lifeline))
    previous = {s: signal.signal(s, interrupt) for s in _SIGNALS}
    try:
        child.start()
        while not receiver.poll(0.2 if deadline is None else max(0.0, min(0.2, deadline - time.monotonic()))):
            if not child.is_alive() and not receiver.poll():
                raise _Failed(f"the verifier ended without an answer (exit code {child.exitcode})")
            if deadline is not None and time.monotonic() >= deadline:
                return None
        kind, value = receiver.recv()
        if kind == "error":
            raise _Failed(value)
        return value
    except EOFError:
        raise _Failed("the verifier ended without an answer") from None
    finally:
        if child.pid is not None:
            # macOS raises PermissionError for a child that has ended.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(child.pid, signal.SIGKILL)
            child.kill()          # for a child that has not made its group yet
            child.join()
        receiver.close()
        sender.close()
        for fd in lifeline:
            os.close(fd)
        for s, handler in previous.items():
            signal.signal(s, handler)


# ---------------------------------------------------------------------------
# The commands
# ---------------------------------------------------------------------------

def _cores() -> int:
    """The number of cores this process may use."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _verify(args) -> int:
    workers = args.workers or _cores()
    # The start of the interpreter counts, but a short limit still leaves a second for the query.
    deadline = None if args.timeout is None else \
        time.monotonic() + max(1.0, args.timeout - _process_age() - _RESERVE_S)

    def work(scratch):
        from n2v.cli._worker import verify
        return verify(args.query, args.network, workers, args.serialise_assignments, scratch, args.methods,
                      deadline)

    with _own_stdout() as out, tempfile.TemporaryDirectory(prefix="n2v-") as scratch:
        try:
            lines = _supervise(lambda: work(scratch), deadline)
        except _Interrupted as interrupted:
            print(f"n2v: error: stopped by signal {interrupted.signum}", file=sys.stderr)
            return 128 + interrupted.signum
        except _Failed as failed:
            print(f"n2v: error: {failed}", file=sys.stderr)
            return 1
        out.write("\n".join(["timed-out"] if lines is None else lines) + "\n")
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.name or args.version:
        if args.command:
            parser.error("--name and --version take no command")
        if args.name:
            print(NAME)
        if args.version:
            from n2v import __version__
            print(__version__)
        return 0
    if args.command == "supports":
        for line in CAPABILITIES[args.capability]:
            print(line)
        return 0
    if args.command in ("verify", "batch") and "fork" not in multiprocessing.get_all_start_methods():
        parser.error(f"n2v {args.command} needs Linux. Call n2v.verify from Python instead.")
    if args.command == "verify":
        if args.serialise_assignments == "":
            parser.error("--serialise-assignments needs a folder")
        return _verify(args)
    if args.command in ("reach", "batch", "compare"):
        try:
            return args.run(args)
        except batch.UsageError as error:
            args.parser.error(str(error))
    parser.error("a command is missing: verify, supports, reach, batch or compare")


if __name__ == "__main__":
    sys.exit(main())
