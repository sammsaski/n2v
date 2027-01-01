# n2v

n2v verifies neural networks in Python. It takes a network, as a PyTorch module or an ONNX file, and a specification, which names a set of inputs and the outputs that must not occur. It then searches for an input that breaks the specification, proves that there is none, or bounds the outputs of random inputs with a stated probability.

[Documentation](https://sammsaski.github.io/n2v/) | [Installation](#installation) | [User guide](docs/getting-started/user-guide.md) | [Tutorial](docs/getting-started/tutorial/) | [Papers](#papers) | [Cite](#cite)

[![The map of n2v. A network and a specification go into three kinds of analysis. A search returns an input that breaks the specification. Reachable sets prove the specification for every input. Samples bound the outputs of random inputs with a coverage and a confidence.](docs/_static/figures/tool_map.svg)](https://sammsaski.github.io/n2v/overview/tool-map.html)

A click on the figure opens it in the documentation, where every part is a link to its source file. The table under [The parts of the tool](#the-parts-of-the-tool) has the same links.

## What n2v does

| Analysis | Call | What the answer means | Works on |
|---|---|---|---|
| Search for a counterexample | `n2v.falsify` | `SAT`: an input that breaks the specification, checked once more on the network | every network that n2v loads |
| Reachable sets, exact | `n2v.reach(..., "exact")` | The outputs of the input set and nothing else | networks whose layers all have an exact rule, such as ReLU networks |
| Reachable sets, approximate | `n2v.reach(..., "approx")` | A set that contains every output of the input set | every layer with a rule, also Sigmoid, Tanh and Softmax |
| Search, then proof | `n2v.verify` | `SAT`, `UNSAT` (proved for every input) or `UNKNOWN` | as above |
| Conformal box | `n2v.conformal_reach` | The output of a random input is in the box with at least the stated probability, at the stated confidence. This is not a proof for every input | any model that can be called |
| Binomial bound | `n2v.clopper_pearson_reach`, `n2v.clopper_pearson_verify` | The same kind of statement for a box, or for any yes or no property of the output, from the exact binomial distribution | any model that can be called |
| Scenario box | `n2v.scenario_reach`, `n2v.scenario_verify` | The same kind of statement for the smallest box around all samples, from the scenario approach | any model that can be called |
| Conformal flow set | `n2v.flow_reach` | The same statement for a learned set, which need not be convex | any model that can be called |
| Proofs and samples joined | `n2v.verify_samples` | The share of all inputs that a change within a given set can break lies in the stated range, at the stated confidence. Every sampled input counts with a proof, a counterexample or as open | as `n2v.verify` |

n2v carries the star-set reachability of the MATLAB tool [NNV](https://github.com/verivital/nnv) to Python and builds on it:

- **Proofs and probabilistic guarantees in one tool.** All analyses take the same models and the same input boxes, and every result states which kind of guarantee it carries.
- **Probabilistic reachability for large models.** A calibrated box and a calibrated flow set need only samples of the model, so they also apply where no layer rule exists or the sets grow too large.
- **Bounds with checked arithmetic.** A bound from a linear program is recomputed from the multipliers of the solver and moved outward by a proven bound on the rounding error, so a proof does not rest on the tolerance of the solver.
- **A record of every run.** The result names the rule that ran at every layer. A layer without a rule is refused by name, and n2v never falls back to a weaker method without saying so.
- **Networks in a control loop.** `n2v.nncs` proves that no trajectory of a network with a linear or nonlinear plant enters an unsafe set, between the samples too when the plant is continuous, or returns a trajectory that does. See [Control systems](docs/how-to/control-systems/).
- **Perturbations of images.** `n2v.perturbations` proves that a classifier keeps its answer for every angle of a rotation, every strength of a blur or every position of a patch, or returns the image that breaks it. See [the guide](docs/how-to/verification/verify-a-perturbed-image.md).
- **Kolmogorov-Arnold networks.** `n2v.verify` and `n2v.reach` take them like other networks, and `n2v.nn.verify_kan` adds linear bounds and an exact mixed-integer program. See [the guide](docs/how-to/verification/verify-a-kan.md).
- **Neural barrier functions.** `n2v.cbf.verify_cbf` proves or refutes that a network is a control barrier function for dynamics written in NumPy. See [the guide](docs/how-to/verification/verify-a-neural-barrier-function.md).
- **Networks beyond images and controllers.** Graph neural networks with node and edge features, convolutional networks, and ONNX graphs with operations of two operands.
- **Eight set types** behind one interface, from boxes to stars, hexatopes and octatopes.

## Requirements

| | |
|---|---|
| Operating system | Linux, macOS or Windows. The tests run on Ubuntu; one run of the whole suite was done on macOS and on Windows. The commands `n2v verify` and `n2v batch` need Linux |
| Python | 3.11 or later. The tests run on 3.12 |
| PyTorch | 2.0 or later. The tests run on 2.8, CPU build. [Issue 97](https://github.com/sammsaski/n2v/issues/97) lists what is open on Python 3.14 and the newest PyTorch versions |
| Hardware | A CPU is enough. The probabilistic methods and the search run on a GPU when the model is on one |
| Memory and disk | 4 GB of memory for the examples, more for large networks. About 2 GB of disk with the CPU build of PyTorch, 6 GB with the CUDA build |
| Network access | For the installation only |
| Licenses | None needed. The default LP solver is HiGHS. Commercial solvers are optional |

The packages and their versions are listed in [pyproject.toml](pyproject.toml), and the [installation page](docs/getting-started/installation.md#dependencies) says what each one is for.

## Installation

```bash
git clone --recurse-submodules https://github.com/sammsaski/n2v.git
cd n2v
python -m venv .venv && source .venv/bin/activate
pip install -e third_party/onnx2torch -e ".[highs]"
```

The option `--recurse-submodules` also fetches [onnx2torch](https://github.com/sammsaski/onnx2torch), the converter of ONNX files. The extra `highs` installs highspy, the direct interface to the solver HiGHS, with which the claim that a set is empty is backed by a certificate that n2v checks. To save the download of the CUDA libraries on a machine without a GPU, install the CPU build of PyTorch before the last line:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Check the installation:

```bash
python examples/quickstart.py
```

The script verifies two specifications of a small network. It ends with one that is proved (`UNSAT`) and one with a counterexample (`SAT`). To run the tests, install the extra `dev` as well and call `pytest`.

## Quick start

```python
import torch
import torch.nn as nn

import n2v

# A network with 2 inputs, 3 hidden ReLU neurons and 2 outputs, fixed weights
model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
with torch.no_grad():
    model[0].weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]))
    model[0].bias.zero_()
    model[2].weight.copy_(torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))
    model[2].bias.zero_()
model.eval()

# Load it and print its layers with n2v's references (Linear_1, ReLU_2, Linear_3)
net = n2v.NeuralNetwork(model)
print(net)

# Read the specification from a VNN-LIB file. It states the input box [-1, 1] x [-1, 1]
# and the unsafe outputs, those whose first entry is 3.5 or more.
spec = n2v.Spec.from_vnnlib(n2v.load_vnnlib("examples/tutorial/data/tiny_network/property_1.vnnlib"))
region = spec.regions[0]

# Reachable set of the input box, as sets whose union holds every output
result = n2v.reach(net, n2v.Star.from_bounds(region.lb, region.ub), "exact")
print(result.record)                 # the rule that ran for each layer
lower, upper = result.bounds()
print(f"Output bounds: {lower} to {upper}")   # about [-1.5, -1.5] to [2.5, 2.0]

# Verify the specification
answer = n2v.verify(net, spec)
print(answer.verdict)                # 'UNSAT': no input of the box has an unsafe output
```

`n2v.verify` answers `SAT` with a counterexample, `UNSAT` when it proved that there is none, or `UNKNOWN`. It also takes the path of an ONNX file and the path of a VNN-LIB file, as in `n2v.verify("model.onnx", "specification.vnnlib")`. The snippet runs from the root of the repository. [examples/quickstart.py](examples/quickstart.py) runs the same network with a second specification that fails, and the tutorial in [docs/getting-started/tutorial/](docs/getting-started/tutorial/) continues from there.

The `n2v` command follows the solver interface of the VNN-LIB standard, version 2.1. It decides queries over the element type `real`:

```bash
n2v verify examples/tutorial/data/acasxu/prop_2_v2.vnnlib --network acasxu=examples/tutorial/data/acasxu/ACASXU_run2a_2_1_batch_2000.onnx --timeout 60
```

It prints `sat` with an assignment, `unsat`, `unknown` or `timed-out`. More in [How to verify from the command line](docs/how-to/verification/verify-from-the-command-line.md).

`n2v batch` decides every question of a list, such as the `instances.csv` files of VNN-COMP, with a time and a memory limit for each, and writes one table. `n2v compare` tells what changed between two tables. More in [How to verify a list of questions](docs/how-to/verification/verify-a-list-of-questions.md).

The [user guide](docs/getting-started/user-guide.md) says how to verify your own network, how to choose a method, what to do about `UNKNOWN`, and how to add a layer.

## Documentation

The site is <https://sammsaski.github.io/n2v/>. Its sources are in [docs/](docs/).

| Page | What it covers |
|---|---|
| [User guide](docs/getting-started/user-guide.md) | One page on what n2v offers, how to use it on a new example, and how to extend it |
| [Tutorial](docs/getting-started/tutorial/) | Four steps from a small network to the verdict on an image classifier, then five extended tutorials |
| [Theory](docs/overview/) | How n2v works, one chapter per idea |
| [How-to guides](docs/how-to/) | One question per page |
| [Reference](docs/reference/) and [API](docs/api/) | Layer support, ONNX and VNN-LIB support, settings, glossary, troubleshooting, and every public function |

## What is where

| Path | What it holds |
|---|---|
| [n2v/](n2v/) | The library. [n2v/sets/](n2v/sets/) has the set types, [n2v/reachability/](n2v/reachability/) and [n2v/nn/](n2v/nn/) the rules of the layers and the walk through a network, [n2v/probabilistic/](n2v/probabilistic/) the probabilistic methods, [n2v/utils/](n2v/utils/) the loaders, the linear programs and the search |
| [examples/](examples/) | Scripts that run from start to end, with their run times. They download nothing |
| [docs/](docs/) | The documentation site and the scripts that draw its figures |
| [tests/](tests/) | The tests. [tests/README.md](tests/README.md) explains the groups and the oracles |
| [vnncomp/](vnncomp/), `install_tool.sh`, `prepare_instance.sh`, `run_instance.sh` | The entry in the competition VNN-COMP |
| [benchmarks/](benchmarks/) | A suite that runs competition instances and checks every counterexample without n2v |
| [third_party/onnx2torch](https://github.com/sammsaski/onnx2torch) | The converter of ONNX files, as a submodule |

[Contributing](docs/project/contributing.md) describes the layout of the library file by file, and [Benchmarks](docs/project/benchmarks.md) how to run competition instances.

## The parts of the tool

<details>
<summary>Every part with its documentation and its source file</summary>

<!-- tool map: written by docs/figures/tool_map.py -->

**Network and specification**

| Part | What it does | Source |
|---|---|---|
| [`n2v.NeuralNetwork`](https://sammsaski.github.io/n2v/overview/neural-networks.html) | Wraps a PyTorch module as a graph of layers | [n2v/nn/neural_network.py](https://github.com/sammsaski/n2v/blob/main/n2v/nn/neural_network.py) |
| [`n2v.utils.load_onnx`](https://sammsaski.github.io/n2v/reference/onnx-and-vnnlib-support.html) | Loads an ONNX file and compares it with ONNX Runtime | [n2v/utils/model_loader.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/model_loader.py) |
| [`n2v.nn.GraphNeuralNetwork`](https://sammsaski.github.io/n2v/overview/graph-neural-networks.html) | Graph layers GCN, SAGE and GINE, also from PyTorch Geometric | [n2v/nn/graph_neural_network.py](https://github.com/sammsaski/n2v/blob/main/n2v/nn/graph_neural_network.py) |
| [`n2v.load_vnnlib`](https://sammsaski.github.io/n2v/overview/specifications.html) | Reads VNN-LIB 1.0 and 2.0 | [n2v/utils/load_vnnlib.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/load_vnnlib.py) |
| [`n2v.Spec`](https://sammsaski.github.io/n2v/overview/specifications.html) | Input region and unsafe outputs, built in code | [n2v/specs/types.py](https://github.com/sammsaski/n2v/blob/main/n2v/specs/types.py) |

**Search for a counterexample**

| Part | What it does | Source |
|---|---|---|
| [`n2v.verify`](https://sammsaski.github.io/n2v/overview/from-sets-to-a-verdict.html) | Runs the stages in order until one decides | [n2v/_api/verify.py](https://github.com/sammsaski/n2v/blob/main/n2v/_api/verify.py) |
| [`n2v.falsify`](https://sammsaski.github.io/n2v/overview/falsification.html) | Runs the search alone. A counterexample is checked once more on the network | [n2v/_api/verify.py](https://github.com/sammsaski/n2v/blob/main/n2v/_api/verify.py) |
| [`n2v.FalsifyConfig`](https://sammsaski.github.io/n2v/how-to/verification/search-for-a-counterexample.html) | The attacks (random, PGD, APGD, Square), their budget and their order | [n2v/utils/falsify.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/falsify.py) |

**Compute a set that holds every output**

| Part | What it does | Source |
|---|---|---|
| [`n2v.reach`](https://sammsaski.github.io/n2v/overview/reachability.html) | Maps the input set through the network, one rule per layer, exact or approximate | [n2v/nn/reach.py](https://github.com/sammsaski/n2v/blob/main/n2v/nn/reach.py) |
| [`n2v.ReachConfig`](https://sammsaski.github.io/n2v/reference/settings.html) | Method, method per layer, relaxation, LP solver | [n2v/nn/reach.py](https://github.com/sammsaski/n2v/blob/main/n2v/nn/reach.py) |
| [`n2v.check_support`](https://sammsaski.github.io/n2v/reference/layer-support.html) | Lists the rule of every layer without a run | [n2v/_api/support.py](https://github.com/sammsaski/n2v/blob/main/n2v/_api/support.py) |
| [`n2v.Star`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Affine image of a polytope. Exact for piecewise-linear networks | [n2v/sets/star.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/star.py) |
| [`n2v.ImageStar`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Star whose points are images, for convolutional networks | [n2v/sets/image_star.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/image_star.py) |
| [`n2v.Zono`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Affine image of a cube | [n2v/sets/zono.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/zono.py) |
| [`n2v.ImageZono`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Zonotope whose points are images | [n2v/sets/image_zono.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/image_zono.py) |
| [`n2v.Box`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Lower and upper bound per entry | [n2v/sets/box.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/box.py) |
| [`n2v.Hexatope`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Affine image of a set cut out by difference constraints | [n2v/sets/hexatope.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/hexatope.py) |
| [`n2v.Octatope`](https://sammsaski.github.io/n2v/overview/set-representations.html) | Like the hexatope, with sums and differences of two variables | [n2v/sets/octatope.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/octatope.py) |
| [`n2v.GraphStar`](https://sammsaski.github.io/n2v/overview/graph-neural-networks.html) | Star over the node features of a graph | [n2v/sets/graph_star.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/graph_star.py) |
| [Layer rules](https://sammsaski.github.io/n2v/reference/layer-support.html) | The table of rules: layer, set type, method | [n2v/reachability/registry.py](https://github.com/sammsaski/n2v/blob/main/n2v/reachability/registry.py) |
| [`n2v.utils.solve_lp`](https://sammsaski.github.io/n2v/how-to/performance/choose-an-lp-solver.html) | One interface to HiGHS and the solvers of CVXPY | [n2v/utils/lpsolver.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/lpsolver.py) |
| [Cone programs](https://sammsaski.github.io/n2v/overview/cone-linear-programs.html) | Linear programs with only the variables that an output depends on | [n2v/utils/predicate_cone.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/predicate_cone.py) |
| [Checked bounds](https://sammsaski.github.io/n2v/overview/what-a-result-means.html) | Bounds from LP multipliers that hold in exact arithmetic | [n2v/utils/ns_certificate.py](https://github.com/sammsaski/n2v/blob/main/n2v/utils/ns_certificate.py) |
| [Splits](https://sammsaski.github.io/n2v/overview/proofs-by-splits.html) | The method 'split' of n2v.verify. Cuts the input box or the activations until linear bounds decide every part | [n2v/refine/decide.py](https://github.com/sammsaski/n2v/blob/main/n2v/refine/decide.py) |
| [Backward bounds](https://sammsaski.github.io/n2v/overview/from-sets-to-a-verdict.html) | The method 'backward' of n2v.verify. Bounds the property from the last layer to the first, also through attention | [n2v/sets/implicit_star.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/implicit_star.py) |
| [`n2v.nncs.NNCS`](https://sammsaski.github.io/n2v/overview/control-systems.html) | A network that steers a linear or nonlinear plant: simulate, reach and verify over many steps | [n2v/nncs/closed_loop.py](https://github.com/sammsaski/n2v/blob/main/n2v/nncs/closed_loop.py) |

**Bound the outputs of random inputs**

| Part | What it does | Source |
|---|---|---|
| [`n2v.conformal_reach`](https://sammsaski.github.io/n2v/overview/probabilistic-reachability.html) | Surrogate and conformal calibration. Returns a box | [n2v/probabilistic/conformal_reach.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/conformal_reach.py) |
| [`n2v.flow_reach`](https://sammsaski.github.io/n2v/how-to/probabilistic/bound-a-black-box-model.html) | A learned flow and conformal calibration. Returns a set that need not be convex | [n2v/probabilistic/flow/reach.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/flow/reach.py) |
| [Surrogates](https://sammsaski.github.io/n2v/how-to/probabilistic/choose-the-surrogate-and-the-sample-sizes.html) | Mean of the samples, or projection on their convex hull | [n2v/probabilistic/surrogates/clipping_block.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/surrogates/clipping_block.py) |
| [`n2v.probabilistic.conformal.conformal_inference`](https://sammsaski.github.io/n2v/overview/probabilistic-reachability.html) | Scores, threshold and confidence | [n2v/probabilistic/conformal.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/conformal.py) |
| Rare events | Adaptive multilevel splitting for small probabilities on a flow set | [n2v/probabilistic/flow/amls_bounded.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/flow/amls_bounded.py) |

**Results**

| Part | What it does | Source |
|---|---|---|
| [`n2v.VerifyResult`](https://sammsaski.github.io/n2v/overview/what-a-result-means.html) | Verdict, counterexample, reason and one record per stage | [n2v/results.py](https://github.com/sammsaski/n2v/blob/main/n2v/results.py) |
| [`n2v.ReachResult`](https://sammsaski.github.io/n2v/how-to/reachability/read-the-record-of-a-run.html) | Output sets, their bounds and the rule that ran at every layer | [n2v/results.py](https://github.com/sammsaski/n2v/blob/main/n2v/results.py) |
| [`n2v.ProbabilisticBox`](https://sammsaski.github.io/n2v/overview/probabilistic-reachability.html) | Box with its coverage and confidence | [n2v/sets/probabilistic_box.py](https://github.com/sammsaski/n2v/blob/main/n2v/sets/probabilistic_box.py) |
| [`n2v.ProbabilisticSet`](https://sammsaski.github.io/n2v/overview/probabilistic-reachability.html) | Set of a learned flow with its coverage and confidence | [n2v/probabilistic/flow/sets.py](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/flow/sets.py) |

<!-- end of the tool map -->

</details>

## Features

### Set types

- **Star**: `x = c + V*alpha` with linear constraints `C*alpha <= d` on the predicate variables. With ImageStar, the set type of the exact method
- **Zonotope**: `x = c + V*alpha, alpha in [-1,1]`
- **Box**: Interval bounds `lb <= x <= ub`
- **ImageStar / ImageZono**: Stars and zonotopes whose points are images (height, width, channels), for convolutional networks
- **Hexatope / Octatope**: Affine images of sets cut out by difference constraints (hexatope) or by constraints with unit coefficients on at most two variables (octatope). Their bounds come from linear programs, and a minimum-cost flow solver is included as an experimental option that is not certified
- **ProbabilisticBox**: A box of outputs with a conformal coverage statement. It is not a sound set
- **GraphStar**: A star over the node feature matrix of a graph, for graph neural networks. The bounds of graph and image stars are computed from [small linear programs](docs/overview/cone-linear-programs.md) that do not grow with the graph or the image

### Layers

- **Affine and shape layers** (exact rules on a star): Linear, Conv1d, Conv2d, ConvTranspose2d, BatchNorm, AvgPool2d, GlobalAvgPool, Flatten, Pad, Upsample, Reshape, Transpose, Squeeze, Unsqueeze, Slice, Gather, Split, Neg, Cast, Identity, Dropout, ReduceSum, ReduceMean, and ReduceMax, ReduceMin, ReduceProd and ReduceLogSumExp over axes of size 1
- **Piecewise-linear layers** (exact and approximate rules on a star): ReLU, LeakyReLU, Sign, and MaxPool2d on an image star
- **Smooth and rounding layers** (approximate rules on a star): Sigmoid, Tanh, Sin, Cos, Softmax, Round, Floor, Ceil
- **Neural ODEs** (`n2v.nn.NeuralODE`): exact for linear dynamics, approximate for dynamics with Tanh or Sigmoid layers
- **Operations of two operands in ONNX graphs**: Add, Sub, Mul, Div, MatMul, Pow, Concat
- **Comparison and choice in ONNX graphs** (approximate rules on a flat star, zonotope or box): Equal, Less, LessOrEqual, Greater, GreaterOrEqual, Where, and Cast to bool
- **Graph layers** (through `GraphNeuralNetwork`): GCNConv, SAGEConv and sum and mean pooling over the nodes with exact rules, and GINEConv with an approximate rule. `GraphNeuralNetwork.from_pyg` reads a PyTorch Geometric model. See the extended tutorial in [docs/getting-started/extended-tutorials/](docs/getting-started/extended-tutorials/graph-neural-network.md) and [examples/GNN](examples/GNN/)
- **Kolmogorov-Arnold layers** (`n2v.nn.KANLinear`): B-splines of any order on the edges, with an exact rule on a star for order 1 without base branch and approximate rules for all. `n2v.utils.convert_kan` reads efficient-kan and pykan models

[docs/reference/layer-support.md](docs/reference/layer-support.md) has the full table of layer types against set types and methods, generated from `n2v.check_support`.

## Papers

The papers behind the methods, and where each method is in the code:

| Method | Paper | Code |
|---|---|---|
| Star sets, exact and approximate reachability | Tran et al., [Star-Based Reachability Analysis of Deep Neural Networks](https://doi.org/10.1007/978-3-030-30942-8_39), FM 2019 | [n2v/sets/star.py](n2v/sets/star.py) |
| ImageStar, convolutional networks | Tran et al., [Verification of Deep Convolutional Neural Networks Using ImageStars](https://doi.org/10.1007/978-3-030-53288-8_2), CAV 2020 | [n2v/sets/image_star.py](n2v/sets/image_star.py) |
| Relaxed reachability | Tran et al., [Robustness Verification of Semantic Segmentation Neural Networks Using Relaxed Reachability](https://doi.org/10.1007/978-3-030-81685-8_12), CAV 2021 | [n2v/nn/reach.py](n2v/nn/reach.py) |
| Hexatope and octatope | Bak et al., [The hexatope and octatope abstract domains for neural network verification](https://doi.org/10.1007/s10703-024-00457-y), FMSD 2024 | [n2v/sets/hexatope.py](n2v/sets/hexatope.py), [n2v/sets/octatope.py](n2v/sets/octatope.py) |
| Conformal box, clipping block | Hashemi et al., [Scaling Data-Driven Probabilistic Robustness Analysis for Semantic Segmentation Neural Networks](https://doi.org/10.52202/085713-1700), NeurIPS 2025 | [n2v/probabilistic/conformal_reach.py](n2v/probabilistic/conformal_reach.py) |
| Conformal flow set | Sasaki et al., [Learning Reach-Set Geometry for Tighter Probabilistic Neural Network Verification](https://openreview.net/forum?id=CENjUqCe8j), NeurIPS 2026 | [n2v/probabilistic/flow/](n2v/probabilistic/flow/) |
| Graph neural networks | Tumlin et al., [Reachability-Based Formal Verification of Graph Neural Networks with Node and Edge Features](https://doi.org/10.1007/978-3-032-32357-6_13), SAIV 2026 | [n2v/nn/graph_neural_network.py](n2v/nn/graph_neural_network.py) |
| Kolmogorov-Arnold networks | Wooding and Johnson, Formal Verification of Kolmogorov-Arnold Networks, ICLR 2027 | [n2v/nn/kan.py](n2v/nn/kan.py), [n2v/nn/kan_bounds.py](n2v/nn/kan_bounds.py) |
| Fairness | Tumlin et al., [FairNNV: The Neural Network Verification Tool For Certifying Fairness](https://doi.org/10.1145/3677052.3698677), ICAIF 2024 | [examples/FairN2V/](examples/FairN2V/) |

The tools and the competition:

- Lopez et al., [NNV 2.0: The Neural Network Verification Tool](https://doi.org/10.1007/978-3-031-37703-7_19), CAV 2023, and Tran et al., [NNV](https://doi.org/10.1007/978-3-030-53288-8_1), CAV 2020. The MATLAB tool that n2v extends.
- Sasaki et al., [n2v: Neural Network Verification in Python (Competition Contribution)](https://doi.org/10.1007/978-3-032-32357-6_21), SAIV 2026. n2v in VNN-COMP.
- Lopez et al., [NNV: A Star Set Reachability Approach (Competition Contribution)](https://doi.org/10.1007/978-3-031-99991-8_15), SAIV 2025. NNV in VNN-COMP.
- Sasaki et al., [Robustness Verification of Video Classification Neural Networks](https://doi.org/10.1109/FormaliSE66629.2025.00009), FormaliSE 2025.
- Cordeiro et al., [Neural Network Verification is a Programming Language Challenge](https://doi.org/10.1007/978-3-031-91118-7_9), ESOP 2025.

<details>
<summary>Reports of the competition VNN-COMP</summary>

- Konstantin Kaulen, Tobias Ladner, Stanley Bak, Christopher Brix, Hai Duong, Thomas Flinkow, Taylor T. Johnson, Lukas Koller, Edoardo Manino, ThanhVu H Nguyen, Haoze Wu, "The 6th International Verification of Neural Networks Competition (VNN-COMP 2025): Summary and Results", arXiv:2512.19007, 2025. [https://arxiv.org/abs/2512.19007]

- Christopher Brix, Stanley Bak, Taylor T. Johnson, Haoze Wu, "The Fifth International Verification of Neural Networks Competition (VNN-COMP 2024): Summary and Results", arXiv:2412.19985, 2024. [https://doi.org/10.48550/arXiv.2412.19985]

- Christopher Brix, Stanley Bak, Changliu Liu, Taylor T. Johnson, "The Fourth International Verification of Neural Networks Competition (VNN-COMP 2023): Summary and Results", arXiv:2312.16760, 2023. [https://arxiv.org/abs/2312.16760]

- Mark Niklas Müller, Christopher Brix, Stanley Bak, Changliu Liu, Taylor T. Johnson, "The Third International Verification of Neural Networks Competition (VNN-COMP 2022): Summary and Results", arXiv:2212.10376, 2022. [https://doi.org/10.48550/arXiv.2212.10376]

- Stanley Bak, Changliu Liu, Taylor T. Johnson, "The Second International Verification of Neural Networks Competition (VNN-COMP 2021): Summary and Results", arXiv:2109.00498, 2021. [https://arxiv.org/abs/2109.00498]

- Christopher Brix, Mark Niklas Müller, Stanley Bak, Taylor T. Johnson, Changliu Liu, "First Three Years of the International Verification of Neural Networks Competition (VNN-COMP)", Int J Softw Tools Technol Transfer 25, 329-339, 2023. [https://doi.org/10.1007/s10009-023-00703-4]

</details>

## Cite

To cite n2v, use the competition contribution. The tool paper will replace it once it is published.

```bibtex
@InProceedings{10.1007/978-3-032-32357-6_21,
author="Sasaki, Samuel
and Wooding, Ben
and Wang, Hanchen David
and Tumlin, Anne M.
and Ma, Meiyi
and Johnson, Taylor T.",
editor="Avni, Guy
and Schilling, Christian",
title="n2v: Neural Network Verification in Python (Competition Contribution)",
booktitle="AI Verification",
year="2026",
publisher="Springer",
address="Cham",
pages="394--400",
isbn="978-3-032-32357-6"
}
```

For the probabilistic methods, cite the paper of the method you use. For `n2v.conformal_reach`:

```bibtex
@inproceedings{hashemi2025scaling,
  author    = {Hashemi, Navid and Sasaki, Samuel and Oguz, Ipek and Ma, Meiyi and Johnson, Taylor T.},
  title     = {Scaling Data-Driven Probabilistic Robustness Analysis for Semantic Segmentation Neural Networks},
  booktitle = {Advances in Neural Information Processing Systems 38},
  pages     = {56743--56770},
  year      = {2025},
  doi       = {10.52202/085713-1700}
}
```

For `n2v.flow_reach`:

```bibtex
@inproceedings{sasaki2026learning,
  author    = {Sasaki, Samuel and Wooding, Ben and Johnson, Taylor T.},
  title     = {Learning Reach-Set Geometry for Tighter Probabilistic Neural Network Verification},
  booktitle = {Advances in Neural Information Processing Systems 39},
  year      = {2026},
  note      = {To appear},
  url       = {https://openreview.net/forum?id=CENjUqCe8j}
}
```

[Citing n2v](docs/project/citing.md) has the entries for graph neural networks and for fairness.

## Contributors

- [Samuel Sasaki](https://sammsaski.github.io/)
- [Ben Wooding](https://woodingben.com)

## Acknowledgements

<!-- Fill in funding sources / acknowledgements here -->
This work is supported in part by AFOSR, DARPA, NSF.

## Contact

For any questions related to n2v (or NNV), please add them to the issues or contact [Samuel Sasaki](mailto:samuel.sasaki@vanderbilt.edu).

