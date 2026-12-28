# How n2v works

This part explains the method behind n2v. It covers what it means to verify a network, how a set of inputs is carried through the network layer by layer, and how a verdict comes out of the resulting sets. It can be read without running any code, and each chapter names the part of the tool that does the step it describes.

```{figure} ../_static/figures/pipeline.svg
:alt: The pipeline of n2v. A network and a specification feed two paths. In the lower path the input region becomes an input set, one rule per layer maps it through the network, and the output sets are checked against the unsafe region. In the upper path a search looks for an input whose output is unsafe. Both paths end in a verdict.
:width: 100%

The pipeline of n2v. The network and the specification feed two paths. Below, the input region becomes an input set, a rule per layer maps it through the network, and the output sets $\hat{Y}$ are checked against the unsafe region $U$. Above, a search looks for an input whose output lies in $U$. The gray names under the boxes are the functions and classes of n2v for each step.
```

[The map of n2v](tool-map.md) shows the whole tool in one figure, with a link from each part to its source file.

## The steps of a run

**The network.** [`n2v.NeuralNetwork`](#n2v.NeuralNetwork) takes a PyTorch module or an ONNX file and represents it as a graph of layers. It prints the layers with its own reference for each, such as `ReLU_2`, and n2v uses these references everywhere a layer is named. The chapter [Neural networks](neural-networks.md) explains what a network is as a function and which networks n2v reads.

**The specification.** A specification names an input region $X$, a box of inputs, and an unsafe region $U$ of outputs, written as linear inequalities $G y \le g$. The specification holds when no input of $X$ has its output in $U$. A specification is an [`n2v.Spec`](#n2v.Spec), read from a VNN-LIB file with [`n2v.load_vnnlib`](#n2v.load_vnnlib) or built in code. The chapter [Specifications](specifications.md) explains how specifications are written.

**The input set.** The input region becomes a set that a computer can store and transform. The set types of n2v are the box, the zonotope, the star, the image forms of the star and the zonotope, the hexatope and the octatope. For example, [`n2v.Star.from_bounds`](#n2v.Star.from_bounds) builds a star from a box. The chapter [Set representations](set-representations.md) defines each set type and its operations.

**One rule per layer.** The input set is mapped through the network one layer at a time. For each layer, n2v picks the rule for the layer type, the set type and the method. A rule is a function of the library named after these three, such as `relu_star_exact`. [`n2v.reach`](#n2v.reach) runs the rules and returns the output sets with a record of the run, and [`n2v.check_support`](#n2v.check_support) lists the rules of a network before a run. The chapter [Reachability, layer by layer](reachability.md) explains the rules, among them the exact and the approximate rule of a ReLU layer and the relaxed variants of the approximate rule.

**The check.** [`n2v.verify`](#n2v.verify) intersects the output sets with the unsafe region by linear programs. If every intersection is empty, no input of $X$ reaches $U$ and the specification is proved. The chapter [From sets to a verdict](from-sets-to-a-verdict.md) explains what an empty and a nonempty intersection mean for exact and for approximate sets.

**The search for a counterexample.** With its default stages, [`n2v.verify`](#n2v.verify) first searches for an input of $X$ whose output lies in $U$, with the same search that [`n2v.falsify`](#n2v.falsify) runs alone. An input found and confirmed on the model is a counterexample. The chapter [Falsification](falsification.md) explains the search.

**The verdict.** The answer is `SAT` when a counterexample exists and the specification is violated, `UNSAT` when the specification is proved, and `UNKNOWN` when neither was established. It comes as an [`n2v.VerifyResult`](#n2v.VerifyResult) that also lists the stages that ran. The chapter [What a result means](what-a-result-means.md) states what each verdict promises.

**Probabilistic reachability.** When only a callable model is available, or a network has a layer that no sound rule covers, [`n2v.conformal_reach`](#n2v.conformal_reach) gives a box that holds the output of a random input with a stated coverage and confidence. The chapter [Probabilistic reachability](probabilistic-reachability.md) explains the statement and how it is obtained.

**Graph neural networks.** A network that works on the nodes of a graph is an [`n2v.nn.GraphNeuralNetwork`](#n2v.nn.GraphNeuralNetwork). Its input set is a graph star, a star whose points are node feature matrices, and its layers have rules of their own. The chapter [Graph neural networks](graph-neural-networks.md) defines the layers, the set and the rules.

**Control systems.** When a network steers a system, its property is about the states of that system over time. [`n2v.nncs.NNCS`](#n2v.nncs.NNCS) joins the network with a model of the system and verifies the loop of the two step by step. The chapter [Control systems](control-systems.md) explains how.

**Cone linear programs.** The bounds of a star are linear programs, and n2v keeps in each one only the variables that the query depends on. The chapter [Cone linear programs](cone-linear-programs.md) explains why the bounds stay the same.

**Kolmogorov-Arnold networks.** A layer of such a network has a learned spline on every edge. n2v cuts the input set at the knots of the splines, or holds each spline between two lines. The chapter [Kolmogorov-Arnold networks](kolmogorov-arnold-networks.md) explains both.

**Neural barrier functions.** A network can also be the proof that a controlled system stays safe, if it meets conditions on its value and its derivative. [`n2v.cbf.verify_cbf`](#n2v.cbf.verify_cbf) checks these conditions over a region of states. The chapter [Neural barrier functions](neural-barrier-functions.md) states them and explains the check.

**Proofs by splits.** For the question whether any input of a box has an unsafe output, n2v also has engines that bound only the rows of the unsafe region and split the problem until each part is easy. The chapter [Proofs by splits](proofs-by-splits.md) explains each engine and why its proofs hold.

## The chapters

Read the chapters in this order, since each one builds on the ones before it.

| | Chapter | What it covers |
|---|---|---|
| 1 | [The problem](the-problem.md) | What can go wrong near inputs a network handles well, what it means to verify a specification, the three verdicts, and the families of approaches. |
| 2 | [Neural networks](neural-networks.md) | A network as a composition of layers, why a ReLU network is piecewise linear, images and their layout, and which networks n2v reads. |
| 3 | [Specifications](specifications.md) | Input regions, unsafe regions as half-spaces, conjunctions and disjunctions, local robustness, and the VNN-LIB format. |
| 4 | [Set representations](set-representations.md) | The box, the zonotope, the star, the image star, the hexatope, the octatope and the probabilistic box, with their operations. |
| 5 | [Reachability, layer by layer](reachability.md) | The rules for affine layers and activations, exact and approximate. |
| 6 | [From sets to a verdict](from-sets-to-a-verdict.md) | The check against the unsafe region and the stages of `n2v.verify`. |
| 7 | [Falsification](falsification.md) | The search for a counterexample. |
| 8 | [Probabilistic reachability](probabilistic-reachability.md) | A guarantee for most outputs, with coverage and confidence. |
| 9 | [Graph neural networks](graph-neural-networks.md) | The graph layers, the graph star, the rules of the layers, the reach set of one node, and specifications on a graph. |
| 10 | [Control systems](control-systems.md) | A network in a loop with a linear or nonlinear plant, at the samples and between them. |
| 11 | [Cone linear programs](cone-linear-programs.md) | How the bounds of a large graph or image are computed from small linear programs. |
| 12 | [Kolmogorov-Arnold networks](kolmogorov-arnold-networks.md) | Layers with splines on the edges, their certified bounds, and the methods built on them. |
| 13 | [Neural barrier functions](neural-barrier-functions.md) | The conditions that make a network a proof of safety, and how they are bounded over a region. |
| 14 | [Proofs by splits](proofs-by-splits.md) | The engines that decide one question by many cheap bounds: splits of the input, of ReLU signs and over a graph of operations. |
| 15 | [What a result means](what-a-result-means.md) | What each verdict promises, and where the tool refuses instead of guessing. |

All chapters use one small network wherever an example fits. It is the tiny network of the [tutorial](../getting-started/tutorial/index.md), with two inputs, three hidden ReLU neurons and two outputs, on the input box $[-1, 1]^2$.
