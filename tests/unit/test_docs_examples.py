"""The Python examples of the docs run as they are printed.

A reader copies the examples of one page from top to bottom, from the root of the repository. So this test runs the
Python blocks of each page in order, in one namespace. It checks that they run, not what they print.
"""

import contextlib
import io
import os
import re
import sys
import warnings

import numpy as np
import pytest
import torch

import n2v

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLOCK = re.compile(r"^( *)```python[^\n]*\n(.*?)^ *```", re.S | re.M)

# Pages whose examples need something that only the reader has. They are compiled, not run.
FRAGMENTS = {
    "docs/getting-started/user-guide.md": "the model of the reader",
    "docs/how-to/control-systems/handle-a-long-run.md": "the control loop of the page before",
    "docs/how-to/verification/verify-a-list-of-questions.md": "the table that the command before wrote",
    "docs/how-to/verification/verify-from-the-command-line.md": "the files of the reader",
    "examples/CaseStudies/README.md": "a sketch of the call that the four studies share",
    "examples/GNN/README.md": "a PyTorch Geometric model of the reader",
}
SLOW = {
    "docs/how-to/control-systems/verify-a-nonlinear-plant.md",
    "docs/how-to/performance/run-in-parallel.md",
    "docs/how-to/probabilistic/choose-the-surrogate-and-the-sample-sizes.md",
}


def blocks_of(text, name="page"):
    """The Python blocks of a Markdown text, compiled so that an error names the line of the page."""
    found = []
    for match in BLOCK.finditer(text):
        line = text[:match.start(2)].count("\n")
        code = re.sub("^" + match.group(1), "", match.group(2), flags=re.M)
        found.append(compile("\n" * line + code, name, "exec"))
    return found


def read(page):
    with open(os.path.join(ROOT, page), encoding="utf-8") as file:
        return file.read()


def pages():
    """Every tracked Markdown page of the docs and the examples with a Python block."""
    found = ["README.md"]
    for folder in ("docs", "examples"):
        for place, folders, names in os.walk(os.path.join(ROOT, folder)):
            folders[:] = sorted(f for f in folders if not f.startswith((".", "_")))
            found += [os.path.relpath(os.path.join(place, n), ROOT) for n in sorted(names) if n.endswith(".md")]
    return [page.replace(os.sep, "/") for page in found if BLOCK.search(read(page))]


def run(blocks):
    space = {"__name__": "docs_example"}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        for block in blocks:
            exec(block, space)


@contextlib.contextmanager
def nothing_left_behind():
    """Takes back what the examples of a page change in the process, so that no other test sees it."""
    modules, drawn = set(sys.modules), np.random.get_state()
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    try:
        with n2v.config_context(), torch.random.fork_rng(devices=[]):
            yield
    finally:
        np.random.set_state(drawn)
        torch.set_default_dtype(dtype)
        torch.set_num_threads(threads)
        for name in set(sys.modules) - modules:
            source = getattr(sys.modules[name], "__file__", None) or ""
            if source.startswith((os.path.join(ROOT, "examples"), os.path.join(ROOT, "docs"))):
                del sys.modules[name]


PAGES = pages()


@pytest.mark.parametrize("page", [pytest.param(p, marks=pytest.mark.slow if p in SLOW else ()) for p in PAGES
                                  if p not in FRAGMENTS])
def test_the_examples_of_a_page_run(page, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    with nothing_left_behind():
        run(blocks_of(read(page), page))


@pytest.mark.parametrize("page", sorted(FRAGMENTS))
def test_a_fragment_is_valid_python(page):
    assert blocks_of(read(page), page)


def test_the_lists_name_pages_that_have_examples():
    assert set(FRAGMENTS) | SLOW <= set(PAGES)
    assert not SLOW & set(FRAGMENTS)


def test_a_page_leaves_nothing_behind():
    settings, state, dtype = n2v.get_config(), np.random.get_state()[1].copy(), torch.get_default_dtype()
    drawn = torch.random.get_rng_state()
    with nothing_left_behind():
        n2v.set_parallel(True, n_workers=3)
        torch.set_default_dtype(torch.float64)
        np.random.seed(5)
        torch.manual_seed(5)
        module = type(sys)("module_of_an_example")
        module.__file__ = os.path.join(ROOT, "examples", "module_of_an_example.py")
        sys.modules["module_of_an_example"] = module
    assert n2v.get_config() == settings
    assert torch.get_default_dtype() == dtype
    assert (np.random.get_state()[1] == state).all() and torch.equal(torch.random.get_rng_state(), drawn)
    assert "module_of_an_example" not in sys.modules


def test_an_example_that_fails_is_noticed_with_its_line():
    text = "Text\n\n```python\nx = 1\n```\n\nMore\n\n```python\ny = x + 1\ny.get_ranges()\n```\n"
    with pytest.raises(AttributeError) as error:
        run(blocks_of(text))
    assert error.traceback[-1].lineno + 1 == 11
