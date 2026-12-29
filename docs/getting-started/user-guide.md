# User guide

This page is an overview for someone who wants to use n2v on a problem of their own. It says what the tool offers, which parts it has, how to go from a network to a verdict, how to read the answer, and how to extend the tool. Each section links to the page with the details.

## What you can ask

| Question | Call | Answer |
|---|---|---|
| Is there an input in this box with an unsafe output? | [`n2v.falsify`](#n2v.falsify) | A counterexample, or nothing found |
| Is every input of this box safe? | [`n2v.verify`](#n2v.verify) | `SAT` with a counterexample, `UNSAT` as a proof, or `UNKNOWN` |
| Which outputs can occur on this box? | [`n2v.reach`](#n2v.reach) | Sets that hold every output, exact or approximate |
| Can n2v handle my network? | [`n2v.check_support`](#n2v.check_support) | The rule of every layer, or the layers without one |
| Does a system steered by my network ever reach an unsafe state? | [`n2v.nncs.NNCS`](#n2v.nncs.NNCS) with its `verify` | The same three answers, with a trajectory in place of the input |
| What are the outputs of nearly all random inputs? | [`n2v.conformal_reach`](#n2v.conformal_reach), [`n2v.flow_reach`](#n2v.flow_reach) | A set with a coverage and a confidence |

## The parts of the tool

A run has four parts, and each can be used on its own.

1. **The network.** A PyTorch module, an ONNX file, or a graph neural network. [Load a network](../how-to/networks-and-specifications/load-a-network.md).
2. **The specification.** A box of inputs and the unsafe outputs, from a VNN-LIB file or built in code. [Write a specification](../how-to/networks-and-specifications/write-a-specification.md).
3. **The analysis.** The search, the reachable sets with their layer rules and linear programs, and the probabilistic methods.
4. **The result.** An object with the verdict or the sets, and a record of what ran.

[The map of n2v](../overview/tool-map.md) shows them in one figure, with a link from each part to its source file.

## From a network to a verdict

```python
import numpy as np
import n2v

# 1. Is there a rule for every layer?
print(n2v.check_support(model, method="approx"))

# 2. The inputs, and the outputs that must not occur. A HalfSpace holds
#    the outputs y with G y <= g, here those whose first entry is 3.5 or more.
unsafe = n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-3.5]))
spec = n2v.Spec.from_box(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), unsafe)

# 3. Search for a counterexample, then prove.
result = n2v.verify(model, spec)

# 4. The answer, and why.
print(result.verdict, result.reason)
```

With files, one line is enough: `n2v.verify("model.onnx", "specification.vnnlib")`.

[Your own network](extended-tutorials/own-network.md) goes through these steps for a cruise controller, with a proof, a counterexample and an `UNKNOWN`. The [tutorial](tutorial/index.md) explains the ideas behind them on a network you can draw.

## Which method

| Your situation | Use |
|---|---|
| You expect a violation | `n2v.falsify`, with [a stronger attack](../how-to/verification/search-for-a-counterexample.md) if the default finds nothing |
| You want a proof | `n2v.verify` with its default stages: the search, splits, the backward pass and the approximate method |
| The answer is `UNKNOWN` and the network is small and piecewise linear | Add the exact stage, `methods=("falsify", "split", "backward", "approx", "exact")` |
| The answer is `UNKNOWN` and the network is larger | [Give the call more time, split the input box yourself or bound more neurons by linear programs](../how-to/verification/read-an-unknown.md) |
| A smooth layer blocks the exact method | [Accept an approximation at that layer](../how-to/reachability/accept-an-approximation-at-one-layer.md) |
| A layer has no rule, the model is too large, or you can only call it | `n2v.conformal_reach`, or `n2v.flow_reach` when a box is too coarse |
| The run is slow | [Run in parallel](../how-to/performance/run-in-parallel.md) and [choose the LP solver](../how-to/performance/choose-an-lp-solver.md) |

[Choose a set type and a method](../how-to/reachability/choose-a-set-type-and-a-method.md) compares the set types. The star is the default choice, and the ImageStar for convolutional networks.

## What an answer means

- `UNSAT` is a proof for every input of the box. It is a statement about the network as a function on real numbers, with the weights as stored.
- `SAT` comes with an input that n2v has run on the network once more.
- `UNKNOWN` says nothing about the specification. The field `reason` names what each stage did.
- A probabilistic set holds the output of a random input with at least the stated coverage, at the stated confidence. A single output outside the set does not contradict it, and the statement depends on how the inputs were drawn.

[What a result means](../overview/what-a-result-means.md) states each promise exactly. Read it before you rely on a result.

## New examples and other domains

A new example needs a network and a specification, nothing else. Some patterns:

| Domain | Input set | Unsafe outputs | Example |
|---|---|---|---|
| Image classification | A box around an image | Another class has a score at least as high | [Step 4 of the tutorial](tutorial/step-4-verify-a-specification.md) |
| Control | Ranges of the state in physical units | A command beyond a limit | [Your own network](extended-tutorials/own-network.md), [ACAS Xu](extended-tutorials/acas-xu-benchmark.md) |
| A network in a loop with a linear plant | Ranges of the first state | A state that must never occur | [Verify a closed loop](../how-to/control-systems/verify-a-closed-loop.md) |
| Power grids and other graphs | Ranges of the node features | A voltage out of range at a node | [A graph neural network](extended-tutorials/graph-neural-network.md) |
| Tabular data | A person's record with one attribute changed, or a box around it | The decision changes | [FairN2V](https://github.com/sammsaski/n2v/tree/main/examples/FairN2V) |
| A model behind an interface | A box to sample from | Any, checked against the returned set | [Probabilistic reachability](extended-tutorials/probabilistic-reachability.md) |

A specification always has a box as its input region. Other input sets, for example a star with linear constraints between the inputs, go directly into `n2v.reach`. [Build an input set](../how-to/networks-and-specifications/build-an-input-set.md) shows how.

## Extending n2v

| To add | Where | How |
|---|---|---|
| A layer | A function per set type and method, and one row in the table [`RULES`](https://github.com/sammsaski/n2v/blob/main/n2v/reachability/registry.py) | [Add a rule for a layer](../project/contributing.md#add-a-rule-for-a-layer), with a soundness test |
| An ONNX operator | The converter [onnx2torch](https://github.com/sammsaski/onnx2torch), then a rule if the layer is new | [ONNX and VNN-LIB support](../reference/onnx-and-vnnlib-support.md) |
| A surrogate for the conformal method | A subclass of [`Surrogate`](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/surrogates/base.py) with the methods `fit`, `predict` and `get_bounds`, and its name in [`conformal_reach.py`](https://github.com/sammsaski/n2v/blob/main/n2v/probabilistic/conformal_reach.py) | The two surrogates beside it are short examples |
| An LP solver | Any solver of CVXPY, by its name | [Choose an LP solver](../how-to/performance/choose-an-lp-solver.md) |
| A model of another framework | A function from an array of inputs to an array of outputs | [Bound a black-box model](../how-to/probabilistic/bound-a-black-box-model.md) |

[Contributing](../project/contributing.md) describes the layout of the library, the tests, and how this site is built.

## What n2v does not do

- It does not verify a network with a layer it has no rule for, except by sampling. It says so and stops.
- It does not cover the rounding of the network's own floating-point evaluation in an `UNSAT`.
- It covers the layers of a transformer only in part. Softmax and products of two computed operands have approximate rules in ONNX graphs, GELU and layer normalization have none. The probabilistic methods apply to every transformer that can be called.
