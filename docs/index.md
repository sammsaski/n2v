# n2v

n2v is a Python library that verifies neural networks by set-based reachability. It takes a model (e.g., PyTorch or ONNX) and a set of inputs, computes sets that contain every output the network produces on those inputs, and uses them to prove a property about the behavior of the model, such as robustness.

n2v is an extension of [NNV](https://github.com/verivital/nnv), the Neural Network Verification tool for MATLAB ([Lopez et al., 2023](https://doi.org/10.1007/978-3-031-37703-7_19)), to Python. It is built on PyTorch and NumPy, represents sets of inputs and outputs as star sets, and solves the linear programs behind its proofs with the HiGHS solver.

## Where to look

| You want to | Go to | What you find there |
|---|---|---|
| learn the tool from the start | [Get Started](getting-started/what-is-n2v.md) | What n2v is, the installation, a quickstart, a user guide, a tutorial in four steps and five extended tutorials. |
| understand the method | [Theory](overview/index.md) | How sets are mapped through a network and turned into a verdict. |
| solve one specific task | [How-to Guides](how-to/index.md) | One question per page, answered with a short piece of code. |
| find a part of the tool and its source file | [The map of n2v](overview/tool-map.md) | One figure of the whole tool, in which every part is a link. |
| look up a signature or a support table | [Reference](api/index.rst) | The API, the rules of each layer, the settings and a glossary. |

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Installation
:link: getting-started/installation
:link-type: doc

Install n2v from source, together with the ONNX converter it uses.
:::

:::{grid-item-card} Quickstart
:link: getting-started/quickstart
:link-type: doc

A first run on a small network, from loading it to a verdict.
:::

:::{grid-item-card} Tutorial
:link: getting-started/tutorial/index
:link-type: doc

Four steps, from a network you can draw to the verdict on an image classifier, followed by five extended tutorials.
:::
::::

## A first look

Load a PyTorch model and print its layers. The model here is a network with two inputs, three hidden ReLU neurons and two outputs.

```{literalinclude} ../examples/quickstart.py
:language: python
:start-after: "# [load]"
:end-before: "# [load-end]"
:dedent: 4
```

Read a specification from a VNN-LIB file and build its input set.

```{literalinclude} ../examples/quickstart.py
:language: python
:start-after: "# [specification]"
:end-before: "# [specification-end]"
:dedent: 4
```

Compute the reachable set, then print the record of the run and the range of each output dimension.

```{literalinclude} ../examples/quickstart.py
:language: python
:start-after: "# [reach]"
:end-before: "# [reach-end]"
:dedent: 4
```

Verify the specification.

```{literalinclude} ../examples/quickstart.py
:language: python
:start-after: "# [verify]"
:end-before: "# [verify-end]"
:dedent: 4
```

The [quickstart](getting-started/quickstart.md) runs this code and shows what it prints.

```{toctree}
:hidden:
:caption: Get Started

getting-started/what-is-n2v
getting-started/installation
getting-started/quickstart
getting-started/user-guide
getting-started/tutorial/index
getting-started/extended-tutorials/index
```

```{toctree}
:hidden:
:caption: Theory

overview/index
overview/tool-map
overview/the-problem
overview/neural-networks
overview/specifications
overview/set-representations
overview/reachability
overview/from-sets-to-a-verdict
overview/falsification
overview/probabilistic-reachability
overview/graph-neural-networks
overview/control-systems
overview/cone-linear-programs
overview/kolmogorov-arnold-networks
overview/neural-barrier-functions
overview/proofs-by-splits
overview/what-a-result-means
```

```{toctree}
:hidden:
:caption: How-to Guides

how-to/index
how-to/networks-and-specifications/index
how-to/reachability/index
how-to/verification/index
how-to/probabilistic/index
how-to/control-systems/index
how-to/performance/index
how-to/examples
```

```{toctree}
:hidden:
:caption: Reference

api/index
reference/layer-support
reference/onnx-and-vnnlib-support
reference/settings
reference/glossary
reference/troubleshooting
```

```{toctree}
:hidden:
:caption: Project

project/benchmarks
project/upgrading
project/contributing
project/citing
```
