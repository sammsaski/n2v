"""``python -m n2v``: the VNN-LIB 2.0 standard solver executable (see n2v.cli)."""

import sys

from n2v.cli.vnnlib_cli import main

if __name__ == "__main__":
    sys.exit(main())
