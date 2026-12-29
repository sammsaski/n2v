# Installation

n2v is installed from source. This page outlines the requirements for installing and using the tool, the steps of the installation, and how to check that the installation succeeded.

## Requirements

- Linux, macOS or Windows. The tests run on Ubuntu; one run of the whole suite was done on macOS and on Windows. The commands `n2v verify` and `n2v batch` need Linux.
- Python 3.11 or later. The tests run on Python 3.12 with the CPU build of PyTorch 2.8. [Issue 97](https://github.com/sammsaski/n2v/issues/97) lists what is open on Python 3.14 and the newest PyTorch versions.
- PyTorch 2.0 or later. The installation below installs PyTorch when it is missing. To choose a specific build, for example one for your CUDA version, install PyTorch first by [its own instructions](https://pytorch.org/get-started/locally/).
- About 2 GB of disk with the CPU build of PyTorch, about 6 GB with a CUDA build, and 4 GB of memory for the examples. A large network needs more memory.
- Network access for the installation. n2v itself downloads nothing.
- No GPU and no license. The search and the probabilistic methods run on a GPU when the model is on one. Commercial LP solvers are optional.

## Install from source

**Step 1. Clone the repository.**

```bash
git clone --recurse-submodules https://github.com/sammsaski/n2v.git
cd n2v
```

The `--recurse-submodules` option also fetches [onnx2torch](https://github.com/sammsaski/onnx2torch), the dependency that converts ONNX files to PyTorch modules. n2v uses its own version of onnx2torch, which the repository keeps in the folder `third_party/onnx2torch`.

**Step 2. Install n2v and its dependencies**, best in an environment of its own.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e third_party/onnx2torch -e .
```

The command installs onnx2torch from its folder and n2v itself, together with everything these depend on. The `-e` option installs in editable mode, so the installed library follows the source folder and a later `git pull` updates it.

## Check the installation

```bash
python -c "import n2v; print(n2v.__version__)"
```

The command prints the version of n2v, for example `0.1.0`. As a second check, run the [quickstart](quickstart.md) from the root of the repository:

```bash
python examples/quickstart.py
```

It loads a network and a VNN-LIB file, computes a reachable set and ends with one specification that is proved (`UNSAT`) and one with a counterexample (`SAT`). For a full check, install the extra `dev` and run the tests:

```bash
pip install -e ".[dev]"
pytest
```

## Dependencies

Step 2 installs the packages of this table. `import n2v` loads all of them except vnnlib.

| Package | Version | Used for |
|---|---|---|
| numpy | 1.20.0 or later | arrays |
| scipy | 1.7.0 or later | linear programs, solved with HiGHS through `scipy.optimize.linprog`, and numerical routines |
| torch | 2.0.0 or later | the models and their graphs |
| cvxpy | 1.2.0 or later | the LP solvers other than HiGHS |
| networkx | 2.6 or later | the minimum-cost flow solver of the hexatope and the octatope, an experimental option |
| torchdiffeq | 0.2.3 or later | the flow-matching method |
| onnx | 1.21.0 | reading ONNX files |
| onnxruntime | 1.26.0 | comparing a loaded ONNX file with the PyTorch modules it was converted to |
| onnxsim | any | simplifying an ONNX file before it is converted |
| vnnlib | 1.0.2 or later, before 2 | reading the query of the [`n2v` command](../how-to/verification/verify-from-the-command-line.md) |
| [onnx2torch](https://github.com/sammsaski/onnx2torch) | from `third_party/onnx2torch` | converting ONNX files to PyTorch modules |
| torchvision | as onnx2torch requires | a dependency of onnx2torch |

## Optional packages

These packages are not needed to import n2v, but each adds optional capabilities, which are described below.

| Package | Install with | Adds |
|---|---|---|
| matplotlib | `pip install matplotlib` | The figures of the [tutorial](tutorial/index.md) and the examples, and the plotting helpers of n2v. |
| highspy | `pip install -e ".[highs]"` | The direct interface to the HiGHS solver. With it, the claim that a set is empty, which a proof rests on, is backed by a certificate that n2v checks. Without it, HiGHS runs through SciPy, which returns no certificate. |
| scikit-learn | `pip install scikit-learn` | The Gaussian mixture score of the flow-matching method. |
| torch_geometric | `pip install -e ".[gnn]"` | Loading a model of PyTorch Geometric as a graph neural network with `GraphNeuralNetwork.from_pyg`. |
| further LP solvers | one package per solver | Solvers that run through CVXPY, such as Clarabel, or commercial solvers such as Gurobi and MOSEK, which also need a license. [How to choose an LP solver](../how-to/performance/choose-an-lp-solver.md) lists them. |

Two further sets of packages serve work on n2v itself. `pip install -e ".[dev]"` adds pytest and the packages that the tests need, and `pip install -r docs/requirements.txt` adds what builds this site. [Contributing](../project/contributing.md) describes both.

## Troubleshooting

**`ModuleNotFoundError: No module named 'onnx2torch'`**

The folder `third_party/onnx2torch` is empty, because the repository was cloned without the `--recurse-submodules` option, or onnx2torch is not installed. Fetch it and install it:

```bash
git submodule update --init --recursive
pip install -e third_party/onnx2torch
```

More problems and their fixes are in [Troubleshooting](../reference/troubleshooting.md).
