# Tutorial

This tutorial teaches n2v from the start, in four steps. Each step has its own page and its own script to run. If you cannot run the code alongside the tutorial, each page shows the output below every piece of code.

## What you will learn

You will load a neural network into n2v, compute the set of all outputs it can produce on a set of inputs using different reachability algorithms, and verify whether a specification holds. The four steps are the critical path of using the tool. The [extended tutorials](../extended-tutorials/index.md) then apply the same ideas to a convolutional network, to a benchmark given as ONNX and VNN-LIB files, and to probabilistic reachability.

## Who it is for

The tutorial is for readers who know machine learning and PyTorch but not verification. It explains each idea where it first appears and links to the [theory section](../../overview/index.md), which explains the method in depth. If you only want to see n2v run once, start with the [quickstart](../quickstart.md).

## What you need

- n2v installed from a copy of the repository, as [Installation](../installation.md) describes. The scripts are in the folder `examples/tutorial` of the repository.
- matplotlib, for the figures. `pip install matplotlib` installs it.

## How to run a step

Run each script from the root of the repository:

```bash
python examples/tutorial/step_1_load_a_network.py
```

A script prints what its page shows. Figures go to an `outputs/` folder beside the scripts, or to the folder given with `--save-dir DIR`. Each script builds everything it needs, so you can run any step on its own, but the pages are written to be read in order.

After the tutorial, the [how-to guides](../../how-to/index.md) answer specific questions, and the [reference](../../reference/layer-support.md) lists which layers each set type and method supports.

```{toctree}
:hidden:
:maxdepth: 1

step-1-load-a-network
step-2-reachable-sets
step-3-exact-and-approximate
step-4-verify-a-specification
```
