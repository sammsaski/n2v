"""
Where the version of n2v is written.

The version is one line of n2v/__init__.py. The packaging metadata reads that
line, so the installed distribution and n2v.__version__ cannot disagree.
"""

import ast
import re
from pathlib import Path

import pytest

import n2v

_REPO = Path(__file__).resolve().parents[2]


def test_the_packaging_metadata_reads_the_version_from_the_package():
    """pyproject.toml writes no version of its own: it declares the version
    dynamic and names n2v.__version__ as its source."""
    tomllib = pytest.importorskip("tomllib")      # Python 3.11 and later
    with open(_REPO / "pyproject.toml", "rb") as handle:
        declared = tomllib.load(handle)
    assert "version" not in declared["project"]
    assert "version" in declared["project"]["dynamic"]
    assert declared["tool"]["setuptools"]["dynamic"]["version"] == {
        "attr": "n2v.__version__"}


def test_the_version_is_a_literal_in_the_package():
    """__version__ is assigned once, as a plain string of the form 1.2.3.
    setuptools reads such a line from the source; any other form makes it
    import n2v, with torch, to build the package."""
    tree = ast.parse((_REPO / "n2v" / "__init__.py").read_text())
    assigned = [node.value for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "__version__"
                        for target in node.targets)]
    assert len(assigned) == 1
    assert isinstance(assigned[0], ast.Constant)
    assert assigned[0].value == n2v.__version__
    assert re.fullmatch(r"\d+\.\d+\.\d+", n2v.__version__), n2v.__version__
