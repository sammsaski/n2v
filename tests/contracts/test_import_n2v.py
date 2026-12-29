"""
What ``import n2v`` does to the process that runs it.

A library is imported into programs it knows nothing about, so the import
must leave the process as it found it: no change to settings that other code
relies on (logging, the warning filters, the environment, torch's and numpy's
global modes, the random generators, the import path, signal handlers).

The case runs in fresh Python processes, because the test process has
imported n2v long before the first test.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]

# Imports n2v, then prints one JSON line with the modules that the import
# loaded, in load order. A module below the second level counts as its parent:
# scipy.optimize is listed on its own, because it installs warning filters
# that a plain ``import scipy`` does not.
_IMPORT = r'''
import json, sys
before = set(sys.modules)
import n2v
loaded = []
for name in sys.modules:
    short = ".".join(name.split(".")[:2])
    if name not in before and short.split(".")[0] != "n2v" and short not in loaded:
        loaded.append(short)
print(json.dumps({"loaded": loaded}))
'''

# Reads process-wide state into a dict of plain values.
_SNAPSHOT = r'''
import atexit, hashlib, json, locale, logging, multiprocessing, os, random
import signal, sys, threading, warnings


def _digest(value):
    return hashlib.sha1(repr(value).encode()).hexdigest()[:12]


def snapshot():
    import numpy as np
    import torch
    root = logging.getLogger()
    state = {
        "logging: root level": root.level,
        "logging: root handlers": [type(h).__name__ for h in root.handlers],
        "logging: disabled below": logging.root.manager.disable,
        "logging: configured loggers": {
            name: (lg.level, [type(h).__name__ for h in lg.handlers],
                   lg.propagate, lg.disabled)
            for name, lg in sorted(logging.root.manager.loggerDict.items())
            if isinstance(lg, logging.Logger)
            and (lg.level or lg.handlers or not lg.propagate or lg.disabled)},
        "warnings: filters": [
            (action, getattr(message, "pattern", message), category.__name__,
             getattr(module, "pattern", module), line)
            for action, message, category, module, line in warnings.filters],
        "os.environ": dict(os.environ),
        "torch: threads": torch.get_num_threads(),
        "torch: interop threads": torch.get_num_interop_threads(),
        "torch: default dtype": str(torch.get_default_dtype()),
        "torch: gradients enabled": torch.is_grad_enabled(),
        "torch: deterministic algorithms":
            torch.are_deterministic_algorithms_enabled(),
        "torch: float32 matmul precision":
            torch.get_float32_matmul_precision(),
        "torch: random state": _digest(torch.random.get_rng_state().tolist()),
        "numpy: error handling": np.geterr(),
        "numpy: print options":
            {k: str(v) for k, v in np.get_printoptions().items()},
        "numpy: random state": _digest(
            [x.tolist() if hasattr(x, "tolist") else x
             for x in np.random.get_state()]),
        "random: state": _digest(random.getstate()),
        "multiprocessing: start method":
            multiprocessing.get_start_method(allow_none=True),
        "sys: recursion limit": sys.getrecursionlimit(),
        "sys.path": list(sys.path),
        "sys.meta_path": [getattr(f, "__name__", type(f).__name__)
                          for f in sys.meta_path],
        "sys.path_hooks": [getattr(h, "__qualname__", type(h).__name__)
                           for h in sys.path_hooks],
        "sys.excepthook": repr(sys.excepthook),
        "threads": sorted(t.name for t in threading.enumerate()),
        "signal handlers": {
            name: repr(signal.getsignal(getattr(signal, name)))
            for name in ("SIGINT", "SIGTERM", "SIGCHLD", "SIGPIPE", "SIGALRM") if hasattr(signal, name)},
        "atexit: callbacks": atexit._ncallbacks(),
        "locale": locale.setlocale(locale.LC_ALL),
        "working directory": os.getcwd(),
    }
    return json.loads(json.dumps(state, default=str))
'''

# Imports the packages that n2v loads, records the state, imports n2v and
# prints the entries of the state that differ afterwards.
_STATE = _SNAPSHOT + r'''
for name in json.loads(sys.argv[1]):
    try:
        __import__(name)
    except Exception:
        pass
before = snapshot()
import n2v
after = snapshot()
print(json.dumps({key: [before[key], after[key]]
                  for key in before if before[key] != after[key]}))
'''


def _run(code, *args):
    """Run ``code`` in a fresh Python process at the repository root."""
    return subprocess.run([sys.executable, "-c", code, *args], cwd=_REPO,
                          capture_output=True, text=True, timeout=300)


@pytest.fixture(scope="module")
def fresh_import():
    """The process that imported n2v, with the modules it reported."""
    done = _run(_IMPORT)
    assert done.returncode == 0, done.stderr
    return done


def test_import_n2v_changes_no_process_state(fresh_import):
    """With the packages that n2v loads imported first, importing n2v leaves
    every recorded entry of the process state as it was. The packages change
    state when they load (torch, for one, installs warning filters); this
    test is about n2v's own code."""
    loaded = json.loads(fresh_import.stdout.splitlines()[-1])["loaded"]
    assert "torch" in loaded and "numpy" in loaded
    done = _run(_STATE, json.dumps(loaded))
    assert done.returncode == 0, done.stderr
    changed = json.loads(done.stdout.splitlines()[-1])
    assert changed == {}, f"import n2v changed: {changed}"


# Libraries that few calls need and that take long to load. Together they
# take about as long as torch, and every run of a script pays for them.
_LOADED_ON_DEMAND = ("torchvision", "torch._dynamo", "cvxpy", "onnxsim", "scipy.stats", "torchdiffeq")

_ON_DEMAND = r'''
import json, sys
import n2v
print(json.dumps([name for name in json.loads(sys.argv[1]) if name in sys.modules]))
'''


def test_import_n2v_leaves_rarely_used_libraries_out():
    """The first call that needs one of these libraries loads it."""
    done = _run(_ON_DEMAND, json.dumps(_LOADED_ON_DEMAND))
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == []


# Uses n2v on a machine without torchdiffeq: a proof with star sets, then the
# method that needs the package.
_WITHOUT_THE_SOLVER = r'''
import sys


class Absent:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "torchdiffeq":
            raise ModuleNotFoundError("No module named 'torchdiffeq'", name="torchdiffeq")


sys.meta_path.insert(0, Absent())
import numpy as np
import torch
import torch.nn as nn
import n2v
from n2v.probabilistic.flow.ode import FlowODE

net = nn.Sequential(nn.Linear(2, 2), nn.ReLU()).eval()
out = n2v.reach(net, n2v.Star.from_bounds(-np.ones(2), np.ones(2)), "exact")
assert len(out) >= 1
try:
    FlowODE(nn.Identity()).forward(torch.zeros(1, 2))
except ImportError as error:
    print(error.name)
'''


def test_n2v_works_without_the_solver_of_the_flow_method():
    """torchdiffeq serves the flow method alone. A program that never uses
    this method runs without the package, and the method itself names the
    missing package."""
    done = _run(_WITHOUT_THE_SOLVER)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["torchdiffeq"]
