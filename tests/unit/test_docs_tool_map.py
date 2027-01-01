"""The map of the tool on the README and the site (docs/figures/tool_map.py): every file, name and page in it exists."""

import importlib
import importlib.util
import inspect
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(path):
    spec = importlib.util.spec_from_file_location("tool_map", os.path.join(ROOT, path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool_map = load("docs/figures/tool_map.py")
PARTS = [pytest.param(*part, id=key) for key, part in tool_map.PART.items()]


def resolve(name):
    """The object behind a dotted public name such as n2v.nn.GraphNeuralNetwork."""
    pieces = name.split(".")
    for cut in range(len(pieces), 0, -1):
        try:
            found = importlib.import_module(".".join(pieces[:cut]))
        except ImportError:
            continue
        for piece in pieces[cut:]:
            found = getattr(found, piece)
        return found
    raise ImportError(name)


@pytest.mark.parametrize("shown, public, source, chapter, what", PARTS)
def test_the_source_file_is_the_one_that_defines_the_name(shown, public, source, chapter, what):
    assert os.path.isfile(os.path.join(ROOT, source))
    if public is not None:
        found = resolve(public)
        defined = inspect.getsourcefile(importlib.import_module(found.__name__) if inspect.ismodule(found) else found)
        assert os.path.relpath(os.path.realpath(defined), os.path.realpath(ROOT)).replace(os.sep, "/") == source


@pytest.mark.parametrize("shown, public, source, chapter, what", PARTS)
def test_the_chapter_is_a_page_of_the_documentation(shown, public, source, chapter, what):
    if chapter is not None:
        assert any(os.path.isfile(os.path.join(ROOT, "docs", chapter + ending)) for ending in (".md", ".rst"))


def test_the_readme_holds_the_current_table():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        written = f.read().split(tool_map.BEGIN)[1].split(tool_map.END)[0]
    assert written.strip() == tool_map.table().strip(), "run python docs/regenerate.py figures tool_map"


def test_the_figure_links_only_to_files_and_pages_that_exist():
    with open(os.path.join(ROOT, "docs", "_static", "figures", "tool_map.svg"), encoding="utf-8") as f:
        links = set(re.findall(r'href="([^"]+)"', f.read()))
    assert {tool_map.CODE + part[2] for part in tool_map.PART.values()} <= links
    for link in links:
        if link.startswith(tool_map.CODE):
            assert os.path.isfile(os.path.join(ROOT, link[len(tool_map.CODE):])), link
        else:
            page = link[len(tool_map.SITE):].removesuffix(".html")
            assert link.startswith(tool_map.SITE) and os.path.isfile(os.path.join(ROOT, "docs", page + ".md")), link
