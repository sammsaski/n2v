# The problem

This chapter states what it means to verify a neural network against a specification, why testing cannot do it, and which families of methods can. It ends with where n2v sits among them.

## What can go wrong near a good input

A network that classifies a test image correctly can classify a nearly identical image differently. A change of a few pixels, too small for a person to notice, can be enough. Such an input is called an adversarial example (Goodfellow et al., 2015). The same concern applies beyond images. A network that advises an aircraft on a maneuver, or one that estimates a quantity from sensor readings, is expected to give the same kind of answer for readings that differ only slightly, and over the whole range of conditions it was built for.

Accuracy on a test set does not answer this. Accuracy is an average over the inputs that were drawn. The question here is whether the network behaves as required for every input of a region, such as all images within a small distance of a given image, or all sensor readings within a given range.

## A specification over a region

Write the network as a function $f : \mathbb{R}^n \to \mathbb{R}^m$ from an input $x$ to an output $y = f(x)$. A specification names two sets.

- The input region $X \subseteq \mathbb{R}^n$ holds the inputs to consider. In n2v it is a box $[l, u] = \{\, x : l \le x \le u \,\}$.
- The unsafe region $U \subseteq \mathbb{R}^m$ holds the outputs that must never occur. It expresses the property that the outputs must satisfy.

The specification holds when no input of the region has an unsafe output,

$$\forall x \in X : \; f(x) \notin U.$$

With the reachable set $Y = f(X) = \{\, f(x) : x \in X \,\}$, the set of all outputs of the region, this is the same as

$$Y \cap U = \emptyset .$$

For example, take the tiny network that all chapters use. It has two inputs, three hidden ReLU neurons and two outputs, and its weights are in [Neural networks](neural-networks.md). Let the input region be $X = [-1, 1]^2$ and the unsafe region be "output 1 is at least $c$", which is $U = \{\, y : y_1 \ge c \,\}$. The largest value of output 1 on $X$ is $2.5$, at the input $x = (1, -1)$. So the specification holds for $c = 3.5$ and fails for $c = 2$.

The region $X$ holds infinitely many inputs. A proof that the specification holds covers all of them.

## Why testing cannot show it

A test evaluates the network at one input. A passed test shows that the output at that input is safe. It says nothing about the inputs between the tests, and a finite number of tests cannot cover a region with infinitely many inputs.

```{figure} ../_static/figures/o1_problem.svg
:alt: The square input region of the tiny network with a small red triangle of unsafe inputs at its lower right corner, thirty gray test points outside the triangle and a red cross inside it.
:width: 80%

The input region $X = [-1, 1]^2$ of the tiny network (dashed) and the property "output 1 stays below 2". The red triangle at the corner $(1, -1)$ holds the inputs whose output 1 is 2 or more. It covers about 3 percent of the box and was found by evaluating the network on a grid. The gray dots are 30 random test inputs. None of them is unsafe, and the largest output 1 among them is 1.95. The red cross is the counterexample that the search of n2v finds, near $x = (0.86, -0.87)$ with output 1 about 2.15.
```

In the figure, thirty random tests pass, yet the property fails. A search that aims at the unsafe region finds an input in the red triangle quickly. If the property did hold, however, neither the tests nor the search could show it. Proving that the red region is empty needs a method that reasons about all of $X$ at once.

## Three verdicts

A verifier answers one question, which is whether there is an input $x \in X$ with $f(x) \in U$. The answer is one of three verdicts.

| Verdict | Meaning |
|---|---|
| `SAT` | Such an input exists, so the specification is violated. n2v returns the input, a counterexample, together with its output. |
| `UNSAT` | No input of $X$ has its output in $U$, so the specification is proved. |
| `UNKNOWN` | Neither was established. The specification may hold or fail. |

The names come from satisfiability. `SAT` means that the conditions "$x \in X$ and $f(x) \in U$" can be satisfied together, and `UNSAT` means that they cannot. A specification states the unsafe outputs, so `SAT` is the bad answer and `UNSAT` the good one. [What a result means](what-a-result-means.md) states exactly what n2v promises with each verdict.

## Families of approaches

Methods that decide such specifications fall into a few families. They are often combined.

**Searching for counterexamples.** Random sampling of the input region, and attacks that follow the gradient of the network toward the unsafe region, look for an input whose output is unsafe. A search is cheap and settles a specification that fails as soon as it finds such an input. When it finds none, nothing is shown. The chapter [Falsification](falsification.md) describes the search of n2v.

**Exact constraint solving.** The network and the specification are written as one system of constraints that a solver decides exactly, for example a satisfiability solver for linear arithmetic or a mixed-integer linear program. A ReLU neuron becomes a choice between two linear pieces. Given enough time the solver answers `SAT` or `UNSAT`, but the number of choices can grow exponentially with the number of neurons whose sign is undecided.

**Bound propagation with branching.** Lower and upper bounds, often linear functions of the input, are computed for every neuron layer by layer. If the bounds of the output avoid the unsafe region, the specification is proved. If not, the problem is split into cases, for example by fixing the sign of one neuron, and each case is bounded again. Singh et al. (2019) describe such bounds, with one linear lower and one linear upper bound per neuron.

**Set-based reachability.** The input region is represented as a set that a computer can store, such as a box, a zonotope or a star, and the image of that set is computed through the network one layer at a time. An exact method splits a set where a neuron can be on either side, and returns the reachable set $Y$ as a union of sets. An approximate method keeps one set $\hat{Y} \supseteq Y$, an over-approximation. The specification is decided by intersecting the output sets with $U$. Star sets for this purpose are described by Tran et al. (2019).

**Probabilistic guarantees.** A probabilistic method makes a statement about most inputs instead of every input. From samples of the network's outputs, it builds a region that holds the output of a random input of $X$ with a stated probability, the coverage, and it states the confidence with which this holds. Conformal inference (Vovk et al., 2005) gives such statements for any model that can be evaluated (Hashemi et al., 2025). A probabilistic guarantee is a statement about most inputs and leaves the remaining ones open.

## Where n2v sits

n2v is a set-based reachability tool for Python, after the MATLAB tool NNV (Lopez et al., 2023). It takes PyTorch modules and ONNX files, and specifications written in code or in VNN-LIB files. It computes reachable sets with several set types ([`n2v.reach`](#n2v.reach)). Its exact method splits a set where a neuron can be on either side, and its approximate method keeps one set. It decides a specification with [`n2v.verify`](#n2v.verify), which by default first searches for a counterexample and then tries three kinds of proof: splits of the problem, a backward pass and the approximate method. It runs the exact method when it is asked for. A `SAT` verdict always comes with a concrete input confirmed on the model. An `UNSAT` verdict is a proof for the whole input region. For models that the sound methods cannot handle, n2v also offers probabilistic reachability by conformal inference ([`n2v.conformal_reach`](#n2v.conformal_reach)), whose result states its coverage and confidence.

## Where to go next

- [Neural networks](neural-networks.md) describes the network as a function and says which networks n2v reads.
- [Specifications](specifications.md) shows how input regions and unsafe regions are written.
- [Step 4 of the tutorial](../getting-started/tutorial/step-4-verify-a-specification.md) meets all three verdicts on a real classifier.
- The glossary defines [property](../reference/glossary.md#property), [verdict](../reference/glossary.md#verdict), [counterexample](../reference/glossary.md#counterexample) and [reachable set](../reference/glossary.md#reachable-set).

## References

- Goodfellow, I.J., Shlens, J., Szegedy, C. "Explaining and Harnessing Adversarial Examples." *ICLR 2015*. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572).
- Hashemi et al. "Scaling Data-Driven Probabilistic Robustness Analysis for Semantic Segmentation Neural Networks." *NeurIPS 2025*.
- Lopez, D.M., et al. "NNV 2.0: The Neural Network Verification Tool." *CAV 2023*.
- Singh, G., et al. "An abstract domain for certifying neural networks." *POPL 2019*.
- Tran, H.D., et al. "Star-based reachability analysis of deep neural networks." *FM 2019*.
- Vovk, V., et al. *Algorithmic Learning in a Random World.* Springer, 2005.
