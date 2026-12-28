# What is n2v?

n2v is a Python library for the formal verification of neural networks. Given a neural network and a specification, which consists of a set of inputs and a property of the outputs, it proves whether or not the specification holds. n2v works by reachability analysis, which means that it computes the set of all outputs the network can produce on the input set, using star sets as the abstract representation. It loads networks as PyTorch models or ONNX files and specifications in the VNN-LIB format.

## Neural network verification

Testing a neural network shows how it behaves on the inputs that were tried. Verification makes a statement about every input of a set at once, in the way a theorem makes a statement about every case it covers. A verification problem has three parts.

- **A neural network** $f$, the function to analyze.
- **An input set** $X$. For example, imagine we want to know the behavior of a neural network $f$ on the input set $[0, 1]$. There are infinitely many values here, not accounting for the finite floating-point representation, and so testing all values is impossible. Instead of computing each value individually, we can do the computation over the set to soundly produce the set of all possible outputs.
- **A property**, a condition that the outputs must meet on the input set. Examples are that the predicted class does not change, or that a control output stays below a limit. A property is commonly stated through the set $U$ of unsafe outputs, the outputs that violate the condition.

The input set and the property together form the specification. The statement to prove is that no input of the input set has an unsafe output,

$$f(x) \notin U \quad \text{for every } x \in X.$$

A verifier answers with one of three verdicts.

| Verdict | Meaning |
|---|---|
| `UNSAT` | The specification holds. No input of $X$ has an unsafe output, and this is a proof that covers every input of the set. |
| `SAT` | The specification is violated. The verifier returns a counterexample, an input of $X$ whose output is unsafe. |
| `UNKNOWN` | Neither was established with the method that ran. |

The names come from satisfiability solving. The question is posed as a search for a counterexample, so `SAT` says that one exists and `UNSAT` says that none can exist.

```{figure} ../_static/figures/verification.svg
:alt: Three panels joined by arrows. Left, the input set, a square box of inputs. Middle, a neural network with two inputs, three hidden neurons and two outputs. Right, the reachable set, a group of blue polygons, beside a red region of unsafe outputs that the polygons do not touch.
:width: 100%

A verification problem and its answer. The input set $X$ is passed through the network $f$, which gives the reachable set $f(X)$. The reachable set does not meet the unsafe outputs $U$, so the specification holds. The network is the one that the [quickstart](quickstart.md) and the [tutorial](tutorial/index.md) use.
```

## Why verify a neural network

A neural network that performs well on its test set can still fail on inputs close to the ones it handles correctly. A change to an image that no person would notice can change the class that a classifier assigns to it, and such inputs, called adversarial examples, are found for a wide range of trained networks (Goodfellow et al., 2015). Accuracy on a test set is an average over the inputs that were drawn, so it says little about the inputs in between.

This matters most where a wrong output has consequences. Neural networks advise aircraft on collision avoidance maneuvers, steer vehicles and robots, read medical images, and take part in decisions about loans and hiring. In each of these settings there are requirements that should hold for every input in some range, and a failure on a single input can be costly.

Verification addresses this gap in two ways. A proof covers every input of the input set, including the ones that no test would have tried. A counterexample is a concrete input on which the requirement fails, which can be studied, added to the training data, or used to reject the network before it is deployed.

## What you can use n2v for

- **Robustness of image classifiers.** Prove that every image within a perturbation bound of a given image receives the same class, for fully connected and convolutional networks. [Step 4](tutorial/step-4-verify-a-specification.md) of the tutorial and the extended tutorial [A convolutional network](extended-tutorials/convolutional-network.md) verify two MNIST classifiers. [`n2v.perturbations`](../how-to/verification/verify-a-perturbed-image.md) does the same for rotations, blur, changes of light and patches.
- **Safety of neural network controllers.** Prove that a controller never issues an unsafe command on a region of its inputs. The extended tutorial [An ACAS Xu benchmark instance](extended-tutorials/acas-xu-benchmark.md) verifies properties of the ACAS Xu networks for aircraft collision avoidance.
- **Fairness of classifiers.** Prove that a decision does not change when a protected attribute of the input changes. The [FairN2V example](https://github.com/sammsaski/n2v/tree/main/examples/FairN2V) verifies counterfactual and individual fairness of two classifiers trained on the Adult-Income dataset, with the method of FairNNV (Tumlin et al., 2024).
- **Graph neural networks.** Prove that the predictions on the nodes of a graph stay within limits while the node features vary (Tumlin et al., 2026). The extended tutorial [A graph neural network](extended-tutorials/graph-neural-network.md) verifies the voltages that a model predicts for a power grid.
- **Output ranges.** Compute the reachable set of a network on a set of inputs, and read exact or guaranteed bounds of every output from it, as [step 2](tutorial/step-2-reachable-sets.md) of the tutorial does.
- **Counterexamples.** Search for an input that violates a specification, and receive it confirmed on the model.
- **Benchmark instances.** Verify a network in an ONNX file against a specification in a VNN-LIB file, the formats of the International Verification of Neural Networks Competition (VNN-COMP).
- **Large and black-box models.** Bound the outputs of a model that the sound methods cannot analyze, with a stated coverage and confidence, as the extended tutorial [Probabilistic reachability](extended-tutorials/probabilistic-reachability.md) does.

## Where to go next

- [Installation](installation.md) sets up the library.
- The [quickstart](quickstart.md) runs a first verification.
- The [tutorial](tutorial/index.md) teaches the tool step by step.
- The [theory section](../overview/index.md) explains how n2v computes reachable sets and turns them into a verdict.

## References

- Goodfellow, I.J., Shlens, J., Szegedy, C. "Explaining and Harnessing Adversarial Examples." *ICLR 2015*. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572).
- Tumlin, A., Manzanas Lopez, D., Robinette, P.K., Zhao, Y., Derr, T., Johnson, T.T. "FairNNV: The Neural Network Verification Tool For Certifying Fairness." *ICAIF 2024*. [doi:10.1145/3677052.3698677](https://doi.org/10.1145/3677052.3698677).
- Tumlin, A.M., Wooding, B., Shao, Z., Manzanas Lopez, D., Derr, T., Johnson, T.T. "Reachability-Based Formal Verification of Graph Neural Networks with Node and Edge Features." *SAIV 2026*. [arXiv:2609.30079](https://arxiv.org/abs/2609.30079).
