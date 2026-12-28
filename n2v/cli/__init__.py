"""VNN-LIB 2.0 standard command-line interface for n2v (``python -m n2v``).

Packaging step (not yet applied): ``[project.scripts] n2v = "n2v.cli.vnnlib_cli:main"``.
"""

from n2v.cli.vnnlib_cli import main

__all__ = ["main"]
