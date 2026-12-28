"""``python -m n2v``: the same as the ``n2v`` command (see n2v.cli)."""

import sys

from n2v.cli.vnnlib_cli import main

if __name__ == "__main__":
    sys.exit(main())
