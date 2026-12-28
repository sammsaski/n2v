# VNN-LIB 2.0 standard CLI for n2v (spike)

`python -m n2v` implements the solver command-line interface of the VNN-LIB 2.0
standard (chapter 5): `--name`, `--version`, `verify` and `supports`.
Queries are parsed and type-checked with the official `vnnlib` parser
(`pip install vnnlib`); verification reuses n2v's VNN-COMP 2026 pipeline
(`examples/Submission/VNN_COMP2026/vnncomp_runner.py`) unchanged.

Run from the repository root (or put it on `PYTHONPATH`): the `n2v` conda env's
editable install points at a different checkout. Packaging it as an `n2v`
executable needs one line in `pyproject.toml`:
`[project.scripts] n2v = "n2v.cli.vnnlib_cli:main"`.

## Commands

```bash
python -m n2v --name                 # n2v: Neural Network Verification Tool for Python/PyTorch
python -m n2v --version              # 0.1.0
python -m n2v supports --onnx-element-types        # any of the 11 standard capabilities

# Make 2.0 `real` queries from the ACAS Xu 1.0 properties (written to queries/)
python examples/VNNLIB2_CLI/convert_acasxu.py

# sat: prints the verdict, then every declared variable (header + one value per line)
python -m n2v verify examples/VNNLIB2_CLI/queries/prop_2.vnnlib \
    --network acasxu=examples/ACASXu/onnx/ACASXU_run2a_2_1_batch_2000.onnx --timeout 120

# unsat
python -m n2v verify examples/VNNLIB2_CLI/queries/prop_4.vnnlib \
    --network acasxu=examples/ACASXu/onnx/ACASXU_run2a_1_1_batch_2000.onnx \
    --timeout 120 --category acasxu_2023

# write the assignment as <DIR>/<variable>.pb TensorProtos; stdout is just `sat`
python -m n2v verify examples/VNNLIB2_CLI/queries/prop_2.vnnlib \
    --network acasxu=examples/ACASXu/onnx/ACASXU_run2a_2_1_batch_2000.onnx \
    --serialise-assignments /tmp/asg
```

Non-standard `verify` options, all optional:

* `--category NAME` picks a strategy from `examples/VNN-COMP/benchmark_configs.py`.
* `--workers N` sets the number of parallel LP workers.
* `--assume-real` means you agree to have floating-point declarations
  analysed as `real`.

n2v uses real (float64) set arithmetic and does not model floating-point
rounding. So, as sections 4.1.6 and 5.3.2(3) require, a query that declares
`float32` and similar types is refused with an error. You can rewrite it with
`real`, or pass `--assume-real`. The VNN-COMP 2026 corpus files declare
`float32`.

## Behaviour

* stdout carries only the verdict line (`sat`, `unsat`, `unknown` or
  `timed-out`), followed by the assignment when the result is sat. Logs go to
  stderr.
* On an error, nothing is written to stdout, a message goes to stderr, and the
  exit code is 1. Usage errors from argparse exit with 2.
* Verification runs in a child process in its own session, with its fd 1 sent
  to stderr. When `--timeout` runs out, the whole process group is sent
  SIGTERM, then SIGKILL, and the CLI prints `timed-out`. SIGINT and SIGTERM
  are passed on to the child the same way.
* If a model uses an operator outside `supports --onnx-operators`, or declares an
  image-shaped output, a warning is printed on stderr before verification.
  The verdict is never changed by this check.
* The witness comes from the runner. It is run again on the raw ONNX with
  onnxruntime, and the full assignment is checked against the query in exact
  rational arithmetic. If that check fails, the verdict is reduced to
  `unknown`.

Tests: `python -m pytest tests/unit/cli -p no:cacheprovider`.
