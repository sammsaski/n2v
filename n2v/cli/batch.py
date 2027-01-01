"""`n2v batch`: every question of a list, each in a process of its own, with one table of results.

    n2v batch instances.csv --out results.csv [--timeout S] [--jobs N] [--workers N] [--memory GIB] [--repeat K]

The list is the `instances.csv` of VNN-COMP. `n2v.verify` answers every question. This module adds the limits, the
table, and that a stopped run goes on where it was. The processes come from a fork server that has imported n2v once,
so a question does not pay for the import, and nothing of one question reaches the next.
"""

import argparse
import ast
import collections
import csv
import dataclasses
import hashlib
import json
import math
import multiprocessing
import multiprocessing.connection
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from n2v.cli.settings import UsageError, read_config, to_json, verify_options

COLUMNS = ("onnx", "vnnlib", "timeout", "repeat", "verdict", "seconds", "method", "note", "counterexample")
VERDICTS = ("sat", "unsat", "unknown", "timed-out", "memory", "error")
_SETTINGS = ("timeout", "seed", "methods", "proof_box", "counterexample_box", "jobs", "workers", "memory", "repeat")
_SIGNALS = tuple(getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name))

# After the time limit a question gets this long to end its step and to say which method was stopped.
_GRACE_S = 5.0


@dataclasses.dataclass(frozen=True)
class Question:
    """One row of a list.

    Attributes:
        onnx: The network as the list writes it.
        vnnlib: The property as the list writes it.
        timeout: The seconds of the row, None without a third column.
        network: The path of the ONNX file, or {name: path} for a property over several networks.
        property: The path of the VNN-LIB file.
    """
    onnx: str
    vnnlib: str
    timeout: Optional[float]
    network: Union[str, Dict[str, str]]
    property: str


# ---------------------------------------------------------------------------
# The list
# ---------------------------------------------------------------------------

def read_questions(path: str) -> List[Question]:
    """The questions of an `instances.csv`: network, property and seconds. Relative paths start at its folder. A
    question that is there twice comes once."""
    try:
        with open(path, newline="", encoding="utf-8") as file:
            rows = [(number, [cell.strip() for cell in row]) for number, row in enumerate(csv.reader(file), 1) if row]
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise UsageError(f"cannot read the list {path}: {error}") from error
    if not rows:
        raise UsageError(f"{path} holds no question")
    folder, seen = Path(path).resolve().parent, {}
    for number, row in rows:
        try:
            question = _question(row, folder)
        except UsageError as error:
            raise UsageError(f"{path}, line {number}: {error}") from None
        first, line = seen.setdefault((question.onnx, question.vnnlib), (question, number))
        if first != question:
            raise UsageError(f"{path}, line {number}: the question of line {line} with another limit")
    return [question for question, _ in seen.values()]


def _question(row: Sequence[str], folder: Path) -> Question:
    if len(row) not in (2, 3):
        raise UsageError(f"a row holds a network, a property and the seconds, got {len(row)} entries")
    limit = None
    if len(row) == 3:
        try:
            limit = float(row[2])
        except ValueError:
            limit = 0.0
        if not 0 < limit < math.inf:
            raise UsageError(f"the limit {row[2]!r} is not a positive number of seconds")
    return Question(row[0], row[1], limit, _networks(row[0], folder), _file(row[1], folder))


def _networks(text: str, folder: Path) -> Union[str, Dict[str, str]]:
    """A path, or a list [('f', path), ('g', path)] as the competition writes several networks."""
    if not text.startswith("["):
        return _file(text, folder)
    try:
        pairs = ast.literal_eval(text)
        if not pairs or not all(isinstance(name, str) and isinstance(path, str) for name, path in pairs):
            raise ValueError
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        raise UsageError(f"{text!r} is not a list of pairs of a name and a path") from None
    if len({name for name, _ in pairs}) < len(pairs):
        raise UsageError(f"{text!r} names a network twice")
    return {name: _file(path, folder) for name, path in pairs}


def _file(name: str, folder: Path) -> str:
    """The path of a file. The benchmarks of the competition come packed, so a file may be there as .gz only."""
    path = folder / name
    for candidate in (path, path.with_name(path.name + ".gz")):
        if candidate.is_file():
            return str(candidate)
    raise UsageError(f"there is no file {path}")


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

def _rows(path: Path) -> Tuple[List[Dict[str, str]], int, int]:
    """The rows of a table, the bytes of its whole lines, and its bytes. A stopped computer can leave half a row at
    the end, which is left out."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise UsageError(f"cannot read the table {path}: {error}") from error
    whole = data[:data.rfind(b"\n") + 1]
    rows = list(csv.reader(whole.decode("utf-8", "replace").splitlines()))
    if not rows or tuple(rows[0]) != COLUMNS or any(len(row) != len(COLUMNS) for row in rows):
        raise UsageError(f"{path} is no table of n2v batch")
    return [dict(zip(COLUMNS, row)) for row in rows[1:]], len(whole), len(data)


def read_table(path: str) -> List[Dict[str, str]]:
    """The rows of a table that `n2v batch` wrote, as {column: text}."""
    return _rows(Path(path))[0]


def settings_path(path: Union[str, Path]) -> Path:
    """The settings of a run lie next to its table."""
    path = Path(path)
    return path.with_name(path.stem + ".settings.json")


def _flat(value: Any, name: str = "") -> Dict[str, Any]:
    """{name of a setting: value} of nested settings, as {'methods 1 falsify n_steps': 50}."""
    if isinstance(value, Mapping):
        parts = value.items()
    elif isinstance(value, list):
        parts = enumerate(value, 1)
    else:
        return {name: value}
    return {k: v for key, part in parts for k, v in _flat(part, f"{name} {key}".strip()).items()}


def changed_settings(old: Mapping[str, Any], new: Mapping[str, Any]) -> List[Tuple[str, Any, Any]]:
    """The settings in which two runs differ, as (name, old, new). The number of jobs is none of them."""
    changed = []
    for part in ("verify", "limits", "n2v", "machine"):
        before, now = _flat(old.get(part, {})), _flat(new.get(part, {}))
        changed += [(name, before.get(name), now.get(name)) for name in dict.fromkeys([*before, *now])
                    if before.get(name) != now.get(name)]
    return changed


def _file_name(question: Question, repeat: int) -> str:
    """A name that no other question of a list has: its row may be deleted and written again."""
    digest = hashlib.sha256(f"{question.onnx}\n{question.vnnlib}".encode("utf-8")).hexdigest()[:12]
    readable = re.sub(r"[^A-Za-z0-9._-]", "_", Path(question.vnnlib).name.split(".vnnlib")[0])[:60]
    return f"{readable}-{digest}-{repeat}.npz"


def _written(limit: Optional[float]) -> str:
    """A time limit as the table holds it."""
    return "" if limit is None else f"{limit:g}"


class _Table:
    """The CSV of results, with the settings of the run next to it. One process writes it, row by row."""

    def __init__(self, path: str, settings: Mapping[str, Any]):
        self.path = Path(path)
        self.settings_path = settings_path(path)
        self.folder = self.path.with_name(self.path.stem + ".counterexamples")
        self.done: Dict[Tuple[str, str, str], str] = {}         # the question and its run: the time limit of the row
        self.verdicts = collections.Counter()
        if self.path.exists():
            self._read()
            self._compare(settings)
        else:
            if not self.path.resolve().parent.is_dir():
                raise UsageError(f"there is no folder for {path}")
            self.settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            with open(self.path, "x", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(COLUMNS)

    def _read(self) -> None:
        rows, whole, size = _rows(self.path)
        for row in rows:
            self.done[row["onnx"], row["vnnlib"], row["repeat"]] = row["timeout"]
            self.verdicts[row["verdict"]] += 1
        if whole < size:
            os.truncate(self.path, whole)

    def _compare(self, settings: Mapping[str, Any]) -> None:
        try:
            before = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise UsageError(f"{self.path} is there, but not its settings: {error}") from error
        for name, old, new in changed_settings(before, json.loads(json.dumps(settings))):
            raise UsageError(f"{self.path} was written with other settings: {name} was {old!r} and is {new!r}. "
                             "Choose another file with --out")

    def missing(self, questions: Sequence[Question], limits: Sequence[Optional[float]],
                repeat: int) -> List[Tuple[Question, int]]:
        """The questions and runs without a row. A row answers for the time limit that its question had then."""
        todo = []
        for k in range(repeat):
            for question, limit in zip(questions, map(_written, limits)):
                before = self.done.get((question.onnx, question.vnnlib, str(k)))
                if before is None:
                    todo.append((question, k))
                elif before != limit:
                    raise UsageError(f"{self.path} has an answer for {question.onnx} {question.vnnlib} with a limit of "
                                     f"{before or 'none'} and now {limit or 'none'}. Choose another file with --out, "
                                     "or delete the row")
        return todo

    def add(self, question: Question, limit: Optional[float], repeat: int, answer, seconds: float) -> None:
        verdict, method, note, found = answer
        name = ""
        if found is not None:
            import numpy as np
            self.folder.mkdir(exist_ok=True)
            file = self.folder / _file_name(question, repeat)
            np.savez(file, x=found[0], y=found[1])
            name = f"{self.folder.name}/{file.name}"
        with open(self.path, "a", newline="", encoding="utf-8") as table:
            csv.writer(table).writerow([question.onnx, question.vnnlib, _written(limit), repeat,
                                        verdict, f"{seconds:.2f}", method, " ".join(note.split()), name])
        self.done[question.onnx, question.vnnlib, str(repeat)] = _written(limit)
        self.verdicts[verdict] += 1


def _version() -> Dict[str, Any]:
    """The version of n2v, with the commit where the package lies in a git repository."""
    import n2v
    source = Path(n2v.__file__).resolve().parent

    def git(*command):
        try:
            done = subprocess.run(["git", "-C", str(source), *command], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout.strip() if done.returncode == 0 else None
    version = {"version": n2v.__version__}
    if git("ls-files", "__init__.py"):                  # not the repository of someone who installed n2v into it
        version["commit"] = git("rev-parse", "HEAD")
        version["changed"] = bool(git("status", "--porcelain", "--untracked-files=no", "--", "."))
    return version


def _machine() -> Dict[str, Any]:
    import numpy as np
    import torch
    machine = {"system": platform.system(), "processor": platform.machine(), "cores": _cores(),
               "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}
    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        machine["memory_gib"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
    return machine


def _cores() -> int:
    """The number of cores this process may use."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


# ---------------------------------------------------------------------------
# The processes
# ---------------------------------------------------------------------------

class _Stopped(BaseException):
    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


class _Running:
    """The process of one question."""

    def __init__(self, context, ask, question: Question, options: Mapping[str, Any], repeat: int, workers: int):
        from n2v.cli._question import serve
        self.question, self.repeat, self.limit = question, repeat, options.get("timeout")
        self.answers, answers = context.Pipe(duplex=False)
        lifeline, self.lifeline = context.Pipe(duplex=False)
        self.process = context.Process(target=serve, args=(ask, question, options, workers, answers, lifeline))
        self.answered = False
        self.finished: Optional[float] = None
        self.process.start()
        self.began = time.monotonic()
        answers.close()
        lifeline.close()

    def seconds(self) -> float:
        """The time until the answer was there, or until now."""
        return (self.finished or time.monotonic()) - self.began

    def result(self, grace: float, memory: Optional[float]):
        """The answer as (verdict, method, note, counterexample), or None while the question runs."""
        ended = self.process.exitcode is not None       # asked first: an answer may come before the end
        if self.answers.poll():
            try:
                self.finished, answer = self.answers.recv()
            except (EOFError, OSError):
                self.process.join(5)
                return "error", "", _ending(self.process.exitcode), None
            self.answered = True
            if self.limit is not None and self.seconds() > self.limit and answer[0] != "timed-out":
                return "timed-out", "", f"{answer[0]} after the limit of {self.limit:g} s", None
            return answer
        if ended:                                       # a process that it started can hold the pipe open
            return "error", "", _ending(self.process.exitcode), None
        late = self.limit is not None and self.seconds() > self.limit
        if late and self.seconds() > self.limit + grace:
            return "timed-out", "", f"stopped {grace:g} s after the limit of {self.limit:g} s", None
        if memory is not None and _resident(self.process.pid) > memory * 2 ** 30:
            return "memory", "", f"stopped at more than {memory:g} GiB", None
        return None

    def stop(self) -> None:
        """End the process and everything that it started. One that has answered gets a second to end by itself, since
        a killed process leaves its semaphores to the operating system."""
        if self.answered:
            self.process.join(1)
        if self.process.pid is not None:
            for kill in (os.killpg, os.kill):           # the second for a process that has made no group yet
                try:
                    kill(self.process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            self.process.join()
        self.answers.close()
        self.lifeline.close()


def _ending(code: Optional[int]) -> str:
    if code is not None and code < 0:
        hint = ", perhaps because the memory of the computer was full" if -code == signal.SIGKILL else ""
        return f"the process ended by signal {-code}{hint}"
    return f"the process ended without an answer (exit code {code})"


def _resident(pid: int) -> int:
    """The bytes that a process and its children hold for themselves, files left out."""
    total, waiting = 0, [pid]
    while waiting:
        pid = waiting.pop()
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("RssAnon:"):
                    total += int(line.split()[1]) * 1024
            for task in os.listdir(f"/proc/{pid}/task"):
                waiting += map(int, Path(f"/proc/{pid}/task/{task}/children").read_text().split())
        except OSError:                                 # it has just ended
            continue
    return total


def _answers(todo: Iterable[Tuple[Question, int]], options: Mapping[str, Any], ask, jobs: int, workers: int,
             memory: Optional[float], grace: float):
    """Run the questions, `jobs` at once, and yield (question, limit, repeat, answer, seconds) in the order in which
    they end. Whatever ends this generator also ends the processes."""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(workers)                 # read when the server imports numpy and torch
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["n2v.cli._question"])
    todo, running = collections.deque(todo), []
    try:
        while todo or running:
            while todo and len(running) < jobs:
                question, repeat = todo.popleft()
                own = dict(options, seed=options.get("seed", 0) + repeat)
                own.setdefault("timeout", question.timeout)
                running.append(_Running(context, ask, question, own, repeat, workers))
            multiprocessing.connection.wait([r.answers for r in running], timeout=0.2)
            for r in list(running):
                answer = r.result(grace, memory)
                if answer is not None:
                    seconds = r.seconds()
                    running.remove(r)
                    r.stop()
                    yield r.question, r.limit, r.repeat, answer, seconds
    finally:
        for r in running:
            r.stop()


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------

def run(questions: Sequence[Question], out: str, options: Mapping[str, Any], *, jobs: int, workers: int,
        memory: Optional[float] = None, repeat: int = 1, ask=None, grace: float = _GRACE_S) -> int:
    """Answer the questions that have no row in the table `out` yet, and return the exit code.

    Args:
        questions: From `read_questions`.
        out: The CSV file. Its settings and its counterexamples lie next to it.
        options: The keywords for `n2v.verify`. A `timeout` replaces the limits of the list.
        jobs: The questions that run at once.
        workers: The threads and the worker processes of one question.
        memory: The GiB that one question may take, None for no limit.
        repeat: The runs of each question. Run k takes the seed plus k.
        ask: What answers a question, None for `n2v.verify`.
        grace: The seconds after the limit before a process is stopped.

    Returns:
        0, 1 when a question ended with an error, or 128 plus the signal that stopped the command.

    Raises:
        UsageError: `out` is no table of this command, or has other settings.
    """
    if ask is None:
        from n2v.cli._question import ask
    settings = {"n2v": _version(), "verify": to_json(options), "limits": {"memory": memory, "workers": workers},
                "jobs": jobs, "machine": _machine()}
    table = _Table(out, settings)
    todo = table.missing(questions, [options.get("timeout", q.timeout) for q in questions], repeat)
    total, before = len(questions) * repeat, len(table.done)
    if before:
        print(f"{before} answers are in {out} already, {len(todo)} are left", flush=True)

    def stop(signum, _frame):
        for s in _SIGNALS:                              # the clean-up runs undisturbed
            signal.signal(s, signal.SIG_IGN)
        raise _Stopped(signum)

    previous = {s: signal.signal(s, stop) for s in _SIGNALS}
    code, answers = 0, _answers(todo, options, ask, jobs, workers, memory, grace)
    try:
        for number, (question, limit, k, answer, seconds) in enumerate(answers, total - len(todo) + 1):
            table.add(question, limit, k, answer, seconds)
            print(f"[{number}/{total}] {answer[0]:9} {seconds:7.1f} s  {question.onnx} {question.vnnlib}", flush=True)
    except _Stopped as stopped:
        print(f"n2v batch: stopped by signal {stopped.signum}. The same command goes on from here", file=sys.stderr)
        code = 128 + stopped.signum
    finally:
        answers.close()
        for s, handler in previous.items():
            signal.signal(s, handler)
    counts = ", ".join(f"{table.verdicts[v]} {v}" for v in VERDICTS if table.verdicts[v])
    print(f"{sum(table.verdicts.values())} of {total} questions: {counts or 'none answered'}\n{out}", flush=True)
    return code or int(table.verdicts["error"] > 0)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("list", metavar="LIST", help="a CSV file with a network, a property and a time limit per row, "
                                                     "as the instances.csv of VNN-COMP")
    parser.add_argument("--out", required=True, metavar="FILE", help="the table of results; a run with the same table "
                                                                     "goes on where it was")
    parser.add_argument("--config", metavar="FILE", help="a TOML file with settings; a flag overrides it")
    parser.add_argument("--timeout", type=float, metavar="SECONDS", help="one limit in place of those of the list")
    parser.add_argument("--jobs", type=int, metavar="N", help="the questions that run at once; 1 by default")
    parser.add_argument("--workers", type=int, metavar="N", help="the cores of one question; all cores divided by "
                                                                 "--jobs by default")
    parser.add_argument("--memory", type=float, metavar="GIB", help="stop a question that takes more memory (Linux)")
    parser.add_argument("--repeat", type=int, metavar="K", help="run every question K times with different seeds")
    parser.add_argument("--methods", metavar="NAMES",
                        help="falsify, approx, exact, backward and split, with commas, in the order in which they run; "
                             "falsify,split,backward,approx,exact by default")
    parser.add_argument("--seed", type=int, metavar="N", help="the seed of the search; 0 by default")


def command(args: argparse.Namespace) -> int:
    """`n2v batch` with its parsed arguments. Raises UsageError before any work."""
    entries = read_config(args.config, _SETTINGS) if args.config else {}

    def number(name: str, default, kinds, least):
        value = getattr(args, name)
        value = entries.get(name, default) if value is None else value
        if value is not None and (isinstance(value, bool) or not isinstance(value, kinds) or not value >= least
                                  or value == math.inf):
            raise UsageError(f"{name} is a number of at least {least:g}, got {value!r}")
        return value
    jobs = number("jobs", 1, int, 1)
    workers = number("workers", max(1, _cores() // jobs), int, 1)
    repeat, memory = number("repeat", 1, int, 1), number("memory", None, (int, float), 0.1)
    if memory is not None and not os.path.exists("/proc/self/status"):
        raise UsageError("--memory needs the /proc of Linux")
    options = verify_options(entries, timeout=args.timeout, seed=args.seed, methods=args.methods, workers=workers)
    return run(read_questions(args.list), args.out, options, jobs=jobs, workers=workers, memory=memory, repeat=repeat)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="n2v batch", allow_abbrev=False)
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        return command(args)
    except UsageError as error:
        parser.error(str(error))
