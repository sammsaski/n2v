"""Regenerate the figures, printed outputs and tables that the docs pages include.

Run from the repository root:

    python docs/regenerate.py                  # everything
    python docs/regenerate.py tutorial         # the outputs and figures of the quickstart and the tutorials
    python docs/regenerate.py figures          # the figures of the overview and of "What is n2v?"
    python docs/regenerate.py tables           # the tables of the reference
    python docs/regenerate.py tutorial step_3  # only the scripts whose name contains step_3

The generated files are tracked, because the build of the site does not run the examples.
"""

import os
import subprocess
import sys

DOCS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DOCS)
ENV = dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))


def python_files(folder, prefix=""):
    """The python files of `folder` whose name starts with `prefix`, sorted."""
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, name) for name in os.listdir(folder)
                  if name.endswith(".py") and name.startswith(prefix))


def run(script, arguments, output_file=None):
    """Run `script` from its own folder. With `output_file`, what it prints is written there."""
    print("running", os.path.relpath(script, ROOT), flush=True)
    result = subprocess.run([sys.executable, script, *arguments], cwd=os.path.dirname(script), env=ENV,
                            capture_output=output_file is not None, text=True)
    if result.returncode != 0:
        if output_file is not None:
            sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"{os.path.relpath(script, ROOT)} ended with exit code {result.returncode}")
    if output_file is not None:
        with open(output_file, "w") as handle:
            handle.write(result.stdout)


def tutorial(only):
    """The quickstart, the tutorial steps and the extended tutorials: each writes its figures to its own folder, and
    its output is kept."""
    scripts = [os.path.join(ROOT, "examples", "quickstart.py")]
    scripts += python_files(os.path.join(ROOT, "examples", "tutorial"), "step_")
    scripts += python_files(os.path.join(ROOT, "examples", "tutorial"), "extended_")
    for script in scripts:
        name = os.path.splitext(os.path.basename(script))[0]
        if only not in name or not os.path.exists(script):
            continue
        target = os.path.join(DOCS, "_generated", "tutorial", name)
        os.makedirs(target, exist_ok=True)
        run(script, ["--save-dir", target], os.path.join(target, "output.txt"))


def figures(only):
    """The figure scripts of the hand-drawn figures. Each takes the folder to write to."""
    target = os.path.join(DOCS, "_static", "figures")
    for script in python_files(os.path.join(DOCS, "figures")):
        if only in os.path.basename(script):
            run(script, [target])


def tables(only):
    """The table scripts of the reference: each takes the folder to write to."""
    target = os.path.join(DOCS, "_generated", "reference")
    os.makedirs(target, exist_ok=True)
    for script in python_files(os.path.join(DOCS, "tables")):
        if only in os.path.basename(script):
            run(script, [target])


def main():
    parts = {"tutorial": tutorial, "figures": figures, "tables": tables}
    chosen = sys.argv[1] if len(sys.argv) > 1 else None
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    if chosen is not None and chosen not in parts:
        raise SystemExit(f"Unknown part {chosen!r}. Use one of: {', '.join(parts)}")
    for name, part in parts.items():
        if chosen in (None, name):
            part(only)


if __name__ == "__main__":
    main()
