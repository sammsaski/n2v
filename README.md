# n2v

Python toolbox for neural network verification.

This toolbox verifies specifications of neural networks using sound set-based reachability analysis and probabilistic verification via conformal inference, exact binomial bounds and the scenario approach. It supports PyTorch models and ONNX networks.

## Related Tools and Software

This toolbox is a translation of the MATLAB [NNV](https://github.com/verivital/nnv) tool by the VeriVITAL research group. It makes use of the neural network model transformation tool [onnx2torch](https://github.com/sammsaski/onnx2torch) for loading and converting ONNX models to PyTorch.

---

## Installation

### Step 1: Clone the repository

```bash
git clone --recurse-submodules https://github.com/sammsaski/n2v.git
cd n2v
```

The `--recurse-submodules` option also fetches onnx2torch into `third_party/onnx2torch`.

### Step 2: Install n2v and its dependencies

```bash
pip install -e third_party/onnx2torch -e .
```

### Dependencies

- Python 3.11 or later
- PyTorch >= 2.0.0
- NumPy >= 1.20.0
- SciPy >= 1.7.0
- CVXPY >= 1.2.0
- NetworkX >= 2.6
- torchdiffeq >= 0.2.3
- ONNX 1.21.0 and ONNX Runtime 1.26.0
- onnxsim
- vnnlib
- onnx2torch (from `third_party/onnx2torch`), which installs torchvision

`highspy` is optional (`pip install -e ".[highs]"`). It is the direct interface to HiGHS, with which the emptiness of a set on a proof path is backed by a machine-checked certificate. More in [docs/getting-started/installation.md](docs/getting-started/installation.md).

---

## Getting Started

### Quick Start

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

### Command Line

The `n2v` command follows the solver interface of the VNN-LIB standard, version 2.1. It decides queries over the element type `real`:

```bash
n2v verify examples/tutorial/data/acasxu/prop_2_v2.vnnlib --network acasxu=examples/tutorial/data/acasxu/ACASXU_run2a_2_1_batch_2000.onnx --timeout 60
```

It prints `sat` with an assignment, `unsat`, `unknown` or `timed-out`. More in [docs/how-to/verification/verify-from-the-command-line.md](docs/how-to/verification/verify-from-the-command-line.md).

### Documentation

The documentation is a Sphinx site built from [docs/](docs/) (`pip install -r docs/requirements.txt`, then `sphinx-build docs docs/_build/html`).

| Document | Description |
|----------|-------------|
| [docs/getting-started/](docs/getting-started/) | What n2v is, installation, the quickstart, a tutorial in four steps and four extended tutorials |
| [docs/overview/](docs/overview/) | The theory behind n2v, with chapters on set representations, reachability layer by layer, verdicts, falsification, probabilistic reachability, graph neural networks, control systems, what a result means |
| [docs/how-to/](docs/how-to/) | Guides that answer one question each, grouped by networks and specifications, reachability, verification, probabilistic reachability, control systems and performance |
| [docs/reference/](docs/reference/) | Layer support, ONNX and VNN-LIB support, settings, glossary, troubleshooting |
| [docs/api/](docs/api/) | The API reference |
| [docs/project/](docs/project/) | The benchmark suite and the competition entry, how to contribute, and how to cite n2v |
| [examples/](examples/) | The example scripts, which are the quickstart, the tutorial steps, the extended tutorials and scripts on one topic each |

---

## Features

### Set Representations

- **Star**: `x = c + V*alpha` with linear constraints `C*alpha <= d` on the predicate variables. With ImageStar, the set type of the exact method
- **Zonotope**: `x = c + V*alpha, alpha in [-1,1]`
- **Box**: Interval bounds `lb <= x <= ub`
- **ImageStar / ImageZono**: Stars and zonotopes whose points are images (height, width, channels), for convolutional networks
- **Hexatope / Octatope**: Affine images of sets cut out by difference constraints (hexatope) or by constraints with unit coefficients on at most two variables (octatope). Their bounds come from linear programs, and a minimum-cost flow solver is included as an experimental option that is not certified
- **ProbabilisticBox**: A box of outputs with a conformal coverage statement. It is not a sound set
- **GraphStar**: A star over the node feature matrix of a graph, for graph neural networks. The bounds of graph and image stars are computed from [small linear programs](docs/overview/cone-linear-programs.md) that do not grow with the graph or the image

### Layer Support

- **Affine and shape layers** (exact rules on a star): Linear, Conv1d, Conv2d, ConvTranspose2d, BatchNorm, AvgPool2d, GlobalAvgPool, Flatten, Pad, Upsample, Reshape, Transpose, Squeeze, Unsqueeze, Slice, Gather, Split, Neg, Cast, Identity, Dropout, ReduceSum, ReduceMean, and ReduceMax, ReduceMin, ReduceProd and ReduceLogSumExp over axes of size 1
- **Piecewise-linear layers** (exact and approximate rules on a star): ReLU, LeakyReLU, Sign, and MaxPool2d on an image star
- **Smooth and rounding layers** (approximate rules on a star): Sigmoid, Tanh, Sin, Cos, Softmax, Round, Floor, Ceil
- **Neural ODEs** (`n2v.nn.NeuralODE`): exact for linear dynamics, approximate for dynamics with Tanh or Sigmoid layers
- **Kolmogorov-Arnold layers** (`n2v.nn.KANLinear`): B-splines of any order on the edges, with an exact rule on a star for order 1 without base branch and approximate rules for all. `n2v.utils.convert_kan` reads efficient-kan and pykan models
- **Operations of two operands in ONNX graphs**: Add, Sub, Mul, Div, MatMul, Pow, Concat
- **Graph layers** (through `GraphNeuralNetwork`): GCNConv, SAGEConv and sum and mean pooling over the nodes with exact rules, and GINEConv with an approximate rule. `GraphNeuralNetwork.from_pyg` reads a PyTorch Geometric model. See the extended tutorial in [docs/getting-started/extended-tutorials/](docs/getting-started/extended-tutorials/graph-neural-network.md) and [examples/GNN](examples/GNN/)

[docs/reference/layer-support.md](docs/reference/layer-support.md) has the full table of layer types against set types and methods, generated from `n2v.check_support`.

### Verification Methods

| Method | Guarantee | Description |
|--------|-----------|-------------|
| `exact` | Exact in real arithmetic | Splits a star where a ReLU or another piecewise-linear layer changes its linear piece, for Star and ImageStar only |
| `approx` | Sound (over-approximate) | Relaxations that contain the outputs, such as the triangle of ReLU and bounds of the S-shaped Sigmoid and Tanh, for every set type |
| `conformal` | Probabilistic coverage with confidence, not sound | Surrogate-based conformal inference, model-agnostic |
| `clopper_pearson` | Probabilistic coverage with confidence, not sound | Exact binomial bound on a box, or on any yes or no property (`n2v.clopper_pearson_verify`), model-agnostic |
| `scenario` | Probabilistic coverage with confidence, not sound | Smallest box around all samples, certified by the scenario approach without held-out samples, model-agnostic |
| `flow_matching` | Probabilistic coverage with confidence, not sound | Flow-matching + conformal calibration, model-agnostic |

`exact` refuses a network with a layer that has no exact rule and names the layer. `ReachConfig(layer_methods={...})` sets the method of single layers, and the result then says that it is an over-approximation. `n2v.check_support(model)` lists the rule of every layer without a run.

The four probabilistic methods are also exposed as model-agnostic free functions (`n2v.conformal_reach`, `n2v.clopper_pearson_reach`, `n2v.scenario_reach`, `n2v.flow_reach`) for callers with non-PyTorch models (TensorFlow / JAX / ONNX session / any callable).

### Control Systems

`n2v.nncs` verifies a neural network in a loop with a plant, linear or given by a Python function, in continuous or discrete time. `NNCS(controller, plant).verify(initial, unsafe, steps)` proves that no trajectory enters an unsafe set, between the samples too when the plant is continuous, or returns a trajectory that does. The guide is [docs/how-to/control-systems/](docs/how-to/control-systems/).

### Perturbations of Images

`n2v.perturbations` proves that a classifier keeps its answer for every angle of a rotation, every strength of a blur or every position of a patch, or returns the image that breaks it: `Rotation(image, (-10, 10)).verify(net, label=7)`. It covers rotation, translation, scaling, Gaussian and motion blur, brightness, contrast, gamma, haze, a mixture with any second image, and occlusion. The guide is [docs/how-to/verification/verify-a-perturbed-image.md](docs/how-to/verification/verify-a-perturbed-image.md).

### Kolmogorov-Arnold Networks

`n2v.verify` and `n2v.reach` take KANs like other networks. `n2v.nn.verify_kan(net, lb, ub, unsafe)` adds CROWN, alpha-CROWN and beta-CROWN bounds and an exact MILP. See [How to verify a Kolmogorov-Arnold network](docs/how-to/verification/verify-a-kan.md) and [examples/KAN](examples/KAN/).

### Neural Barrier Functions

`n2v.cbf.verify_cbf(h, system, initial=..., unsafe=...)` proves or refutes that a network `h`, with ReLU, smooth or KAN layers, is a control barrier function for dynamics written in plain NumPy. See [How to verify a neural barrier function](docs/how-to/verification/verify-a-neural-barrier-function.md) and [examples/NeuralCBF](examples/NeuralCBF/).

### Falsification

Counterexample search by random sampling, the gradient attacks PGD and APGD, and the Square attack, alone or in the chains that `FalsifyConfig` accepts, such as `'random+pgd'`, the default. `n2v.verify` runs it by default before the reach methods, to find property violations cheaply, and `n2v.falsify` runs it alone.

---

## Contributors

<!-- List contributors here -->
- [Samuel Sasaki](https://sammsaski.github.io/)
- [Ben Wooding](https://woodingben.com)

## References

The methods implemented in n2v are based upon or used in the following papers:

- Ben Wooding, Taylor T. Johnson, "Formal Verification of Kolmogorov-Arnold Networks", International Conference on Learning Representations (ICLR), 2027.

- Diego Manzanas Lopez, Sung Woo Choi, Hoang-Dung Tran, Taylor T. Johnson, "NNV 2.0: The Neural Network Verification Tool". In: Enea, C., Lal, A. (eds) Computer Aided Verification. CAV 2023. Lecture Notes in Computer Science, vol 13965. Springer, Cham. [https://doi.org/10.1007/978-3-031-37703-7_19]

- Navid Hashemi, Samuel Sasaki, Ipek Oguz, Meiyi Ma, Taylor T. Johnson, "Scaling Data-Driven Probabilistic Robustness Analysis for Semantic Segmentation Neural Networks", 39th Conference on Neural Information Processing Systems (NeurIPS), 2025.

- Samuel Sasaki, Diego Manzanas Lopez, Preston K. Robinette, Taylor T. Johnson, "Robustness Verification of Video Classification Neural Networks", IEEE/ACM 13th International Conference on Formal Methods in Software Engineering (FormaliSE), 2025. [https://doi.org/10.1109/FormaliSE66629.2025.00009]

- Lucas C. Cordeiro, Matthew L. Daggitt, Julien Girard-Satabin, Omri Isac, Taylor T. Johnson, Guy Katz, Ekaterina Komendantskaya, Augustin Lemesle, Edoardo Manino, Artjoms Sinkarovs, Haoze Wu, "Neural Network Verification is a Programming Language Challenge", 34th European Symposium on Programming (ESOP), 2025. [https://doi.org/10.1007/978-3-031-91118-7_9]

- Diego Manzanas Lopez, Samuel Sasaki, Taylor T. Johnson, "NNV: A Star Set Reachability Approach (Competition Contribution)", 2nd International Symposium on AI Verification (SAIV), 2025. [https://doi.org/10.1007/978-3-031-99991-8_15]

- Hoang-Dung Tran, Neelanjana Pal, Patrick Musau, Xiaodong Yang, Nathaniel P. Hamilton, Diego Manzanas Lopez, Stanley Bak, Taylor T. Johnson, "Robustness Verification of Semantic Segmentation Neural Networks using Relaxed Reachability", In 33rd International Conference on Computer-Aided Verification (CAV), Springer, 2021. [http://www.taylortjohnson.com/research/tran2021cav.pdf]

- Hoang-Dung Tran, Stanley Bak, Weiming Xiang, Taylor T. Johnson, "Verification of Deep Convolutional Neural Networks Using ImageStars", 32nd International Conference on Computer-Aided Verification (CAV), 2020. [http://taylortjohnson.com/research/tran2020cav.pdf]

- Hoang-Dung Tran, Patrick Musau, Diego Manzanas Lopez, Xiaodong Yang, Luan Viet Nguyen, Weiming Xiang, Taylor T.Johnson, "Star-Based Reachability Analysis for Deep Neural Networks", The 23rd International Symposium on Formal Methods (FM), Porto, Portugal, 2019, Acceptance Rate 30%. . [http://taylortjohnson.com/research/tran2019fm.pdf]

**VNN-COMP Competition Reports**

- Konstantin Kaulen, Tobias Ladner, Stanley Bak, Christopher Brix, Hai Duong, Thomas Flinkow, Taylor T. Johnson, Lukas Koller, Edoardo Manino, ThanhVu H Nguyen, Haoze Wu, "The 6th International Verification of Neural Networks Competition (VNN-COMP 2025): Summary and Results", arXiv:2512.19007, 2025. [https://arxiv.org/abs/2512.19007]

- Christopher Brix, Stanley Bak, Taylor T. Johnson, Haoze Wu, "The Fifth International Verification of Neural Networks Competition (VNN-COMP 2024): Summary and Results", arXiv:2412.19985, 2024. [https://doi.org/10.48550/arXiv.2412.19985]

- Christopher Brix, Stanley Bak, Changliu Liu, Taylor T. Johnson, "The Fourth International Verification of Neural Networks Competition (VNN-COMP 2023): Summary and Results", arXiv:2312.16760, 2023. [https://arxiv.org/abs/2312.16760]

- Mark Niklas Müller, Christopher Brix, Stanley Bak, Changliu Liu, Taylor T. Johnson, "The Third International Verification of Neural Networks Competition (VNN-COMP 2022): Summary and Results", arXiv:2212.10376, 2022. [https://doi.org/10.48550/arXiv.2212.10376]

- Stanley Bak, Changliu Liu, Taylor T. Johnson, "The Second International Verification of Neural Networks Competition (VNN-COMP 2021): Summary and Results", arXiv:2109.00498, 2021. [https://arxiv.org/abs/2109.00498]

- Christopher Brix, Mark Niklas Müller, Stanley Bak, Taylor T. Johnson, Changliu Liu, "First Three Years of the International Verification of Neural Networks Competition (VNN-COMP)", Int J Softw Tools Technol Transfer 25, 329-339, 2023. [https://doi.org/10.1007/s10009-023-00703-4]

### Cite

To cite n2v, use the competition contribution paper below. It will be replaced by the tool paper of n2v once that paper is published.

Samuel Sasaki, Ben Wooding, Hanchen David Wang, Anne M. Tumlin, Meiyi Ma, Taylor T. Johnson, "n2v: Neural Network Verification in Python (Competition Contribution)". In: Avni, G., Schilling, C. (eds) AI Verification. Springer, Cham, 2026, pp. 394-400. [https://doi.org/10.1007/978-3-032-32357-6_21]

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

## Acknowledgements

<!-- Fill in funding sources / acknowledgements here -->
This work is supported in part by AFOSR, DARPA, NSF.

## Contact

For any questions related to n2v (or NNV), please add them to the issues or contact [Samuel Sasaki](mailto:samuel.sasaki@vanderbilt.edu).

