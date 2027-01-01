# Glossary

The terms that the documentation of n2v uses, in alphabetical order, each with a link to the chapter that explains it. The notation follows at the end.

## Terms

### Approximate method

The method `'approx'`: every layer runs a rule that returns the image of its input set or a sound over-approximation of it. On the tiny network of the tutorial it returns one star where the exact method returns six. See [Reachability, layer by layer](../overview/reachability.md).

### Box

The set $[l, u] = \{\, x : l \le x \le u \,\}$ of all points between a lower and an upper bound in every entry, the class [`n2v.Box`](#n2v.Box). Its bounds are read off directly. See [Set representations](../overview/set-representations.md).

### Closed loop

A plant and a controller that act on each other. The controller reads the output of the plant at every sample, and its answer is the control until the next one. See [Control systems](../overview/control-systems.md).

### Confidence

The probability $\delta_2$, over the random samples of the conformal method, that a probabilistic box reaches its coverage. It depends only on the number of calibration samples, the rank of the threshold and the miscoverage level. See [Probabilistic reachability](../overview/probabilistic-reachability.md).

### Conformal inference

A way to turn random samples into a threshold with a stated probability of holding for a new sample. It needs no assumption on the form of the distribution, only that the samples are independent draws from it. n2v uses it to widen the box of a surrogate into a probabilistic box. See [Probabilistic reachability](../overview/probabilistic-reachability.md).

### Counterexample

An input of the input region whose output lies in the unsafe region, so that the specification is violated. n2v reports one only after the model computed that output for it ([`n2v.verify`](#n2v.verify) attaches it to a `SAT`). See [Falsification](../overview/falsification.md).

### Coverage

The share $1 - \varepsilon$ of the outputs of uniformly drawn inputs that a probabilistic box is stated to hold. $\varepsilon$ is the miscoverage level. See [Probabilistic reachability](../overview/probabilistic-reachability.md).

### Exact method

The method `'exact'`: every layer runs a rule whose result is the image of its input set in real arithmetic, so the output sets together are the reachable set. At a ReLU it splits a star where a neuron can take both signs. See [Reachability, layer by layer](../overview/reachability.md).

### Falsification

The search for a counterexample, by random sampling and by attacks that follow the model's gradient or search without it ([`n2v.falsify`](#n2v.falsify)). It can show that a specification fails, and a proof that it holds comes from another stage. See [Falsification](../overview/falsification.md).

### Graph star

A star whose center and generators are node feature matrices, with one row per node of a graph, the class [`n2v.GraphStar`](#n2v.GraphStar). It is the input set of a graph neural network. See [Graph neural networks](../overview/graph-neural-networks.md).

### Half-space

The set of points $y$ with $G_i\, y \le g_i$ for one row vector $G_i$ and one number $g_i$. The class [`n2v.HalfSpace`](#n2v.HalfSpace) holds several rows, $G y \le g$, and stands for the points that satisfy all of them. See [Specifications](../overview/specifications.md).

### Hexatope

A set $\{\, c + V\alpha : C\alpha \le d \,\}$ whose rows on the variables $\alpha$ have the forms $\alpha_i - \alpha_j \le d_r$, $\alpha_i \le d_r$ and $-\alpha_i \le d_r$, the class [`n2v.Hexatope`](#n2v.Hexatope). Its bounds come from linear programs. See [Set representations](../overview/set-representations.md).

### Image star

A star whose center and generators keep the layout of an image, height by width by channels, the class [`n2v.ImageStar`](#n2v.ImageStar). The rules of convolution and pooling layers need this layout. [`n2v.ImageZono`](#n2v.ImageZono) is the same for a zonotope. See [Set representations](../overview/set-representations.md).

### Input region

The set $X$ of inputs a specification speaks about, a box $[l, u]$ ([`n2v.InputRegion`](#n2v.InputRegion) holds one with its unsafe region). See [Specifications](../overview/specifications.md).

### Layer reference

The name n2v gives a layer and prints in the table of a loaded network (`print(n2v.NeuralNetwork(model))`). It consists of the type of the layer and its position, counted from 1, such as `ReLU_2`. It is the key that addresses one layer, for example in `layer_methods`. See [Step 1 of the tutorial](../getting-started/tutorial/step-1-load-a-network.md).

### Linear program

The problem of finding the largest or smallest value of a linear function over points that satisfy linear inequalities. n2v solves linear programs to bound a star and to test whether a set meets the unsafe region. See [From sets to a verdict](../overview/from-sets-to-a-verdict.md).

### Octatope

A set $\{\, c + V\alpha : C\alpha \le d \,\}$ whose rows on the variables $\alpha$ have the form $a_i \alpha_i + a_j \alpha_j \le d_r$ with $a_i, a_j \in \{-1, 0, 1\}$, the class [`n2v.Octatope`](#n2v.Octatope). It allows more rows than a hexatope. Its bounds come from linear programs. See [Set representations](../overview/set-representations.md).

### Over-approximation

A set $\hat{Y}$ that contains the set $Y$ it stands for, $\hat{Y} \supseteq Y$, and may hold more points. A sound method returns an over-approximation of the reachable set or the reachable set itself. See [Reachability, layer by layer](../overview/reachability.md).

### Plant

The system that a controller acts on, given by how its state changes over time under a control. n2v takes linear plants, [`n2v.nncs.LinearODE`](#n2v.nncs.LinearODE) in continuous and [`n2v.nncs.DLinearODE`](#n2v.nncs.DLinearODE) in discrete time, and nonlinear ones, [`n2v.nncs.NonlinearODE`](#n2v.nncs.NonlinearODE) and [`n2v.nncs.DNonlinearODE`](#n2v.nncs.DNonlinearODE), given by a Python function. See [Control systems](../overview/control-systems.md).

### Predicate variable

One of the variables $\alpha$ of a star $\{\, c + V\alpha : C\alpha \le d \,\}$. The constraints on the predicate variables give the star its shape. Each generator, a column of $V$, belongs to one predicate variable. See [Set representations](../overview/set-representations.md).

### Probabilistic box

A box of outputs with a statement of coverage and confidence from conformal inference, the class [`n2v.ProbabilisticBox`](#n2v.ProbabilisticBox). It is not a [`Box`](#n2v.Box) and not sound. Some outputs may lie outside it, and n2v refuses to turn it into a sound set. See [Probabilistic reachability](../overview/probabilistic-reachability.md).

### Property

The statement about the outputs of the network that a specification makes for the inputs of its input region. n2v writes it as the unsafe region, the outputs that must not occur. See [Specifications](../overview/specifications.md).

### Reachable set

The set $Y = f(X)$ of all outputs of the network for the inputs of a region. n2v computes it as a union of sets, exactly or as an over-approximation. See [Reachability, layer by layer](../overview/reachability.md).

### Record of the run

The table that [`n2v.reach`](#n2v.reach) keeps for a run, with the method and the input set, one row per layer with its layer reference, the rule that ran, the number of sets in and out and the time, and a closing line that says whether the result is exact in real arithmetic. It is the field `record` of the [`ReachResult`](#n2v.ReachResult). See [How to read the record of a run](../how-to/reachability/read-the-record-of-a-run.md).

### Rule

The function that maps a set through one layer, named `<layer>_<set>_<method>`, for example `relu_star_exact`. The record of the run names the rule of each layer. See [Reachability, layer by layer](../overview/reachability.md).

### Sound

A set is sound when every real output lies inside it, so that a proof drawn from it is a proof. The exact and the approximate method are sound. The conformal method is not. See [What a result means](../overview/what-a-result-means.md).

### Specification

An input region together with a property, the object [`n2v.Spec`](#n2v.Spec). It can hold several input regions, each with its unsafe region. It has a counterexample when an input of a region has an output in the unsafe region of that region, and it holds when no such input exists. See [Specifications](../overview/specifications.md).

### Stage

One method that [`n2v.verify`](#n2v.verify) runs, in the order given: `'falsify'`, `'split'`, `'backward'`, `'approx'` or `'exact'`. The default runs all but `'exact'`. The call stops at the first stage that decides, and the field `stages` of the [`VerifyResult`](#n2v.VerifyResult) records each stage that ran. See [From sets to a verdict](../overview/from-sets-to-a-verdict.md).

### Star

The set $\Theta = \{\, c + V\alpha : C\alpha \le d,\ l_\alpha \le \alpha \le u_\alpha \,\}$ with center $c$, basis $V$ and predicate variables $\alpha$, the class [`n2v.Star`](#n2v.Star). It stays a star under an affine map and under a cut by a half-space. Its bounds come from linear programs. See [Set representations](../overview/set-representations.md).

### Surrogate

A simple model of where the outputs lie, fitted on sampled outputs in the conformal method, either the mean of the outputs (naive) or their convex hull (clipping block). The method widens the surrogate's box into the probabilistic box. See [Probabilistic reachability](../overview/probabilistic-reachability.md).

### Unsafe region

The set $U = \{\, y : G y \le g \,\}$ of outputs that violate a property, or a union of such sets. The property holds when the reachable set misses it, $Y \cap U = \emptyset$. See [Specifications](../overview/specifications.md).

### Verdict

The answer of [`n2v.verify`](#n2v.verify): `SAT` (a counterexample exists, the specification is violated), `UNSAT` (the specification is proved) or `UNKNOWN` (neither was established). See [What a result means](../overview/what-a-result-means.md).

### Zonotope

The set $Z = \{\, c + V\xi : \xi \in [-1, 1]^p \,\}$ with center $c$ and generators $V$, the class [`n2v.Zono`](#n2v.Zono). Its bounds are read off in closed form. See [Set representations](../overview/set-representations.md).

## Notation

| Symbol | Meaning |
|---|---|
| $f : \mathbb{R}^n \to \mathbb{R}^m$, $f = f_L \circ \dots \circ f_1$ | the network and its layers |
| $x$, $y = f(x)$ | an input and its output |
| $X$ | the input region. A box is $[l, u]$ |
| $Y = f(X)$ | the exact reachable set, with $\hat{Y} \supseteq Y$ for an over-approximation |
| $U = \{\, y : G y \le g \,\}$ | the unsafe region. The specification holds when $Y \cap U = \emptyset$ |
| $\Theta = \{\, c + V\alpha : C\alpha \le d,\ l_\alpha \le \alpha \le u_\alpha \,\}$ | a star with center $c$, basis $V$, predicate variables $\alpha$ |
| $Z = \{\, c + V\xi : \xi \in [-1, 1]^p \,\}$ | a zonotope with center $c$ and generators $V$ |
| $\epsilon$ | the radius of an $L_\infty$ perturbation |

The chapter [Probabilistic reachability](../overview/probabilistic-reachability.md) uses its own symbols, those of the conformal method:

| Symbol | Meaning |
|---|---|
| $t$, $m$ | the numbers of training and of calibration samples (here $m$ counts samples, not outputs) |
| $\ell$ | the rank of the threshold, by default $m - 1$ |
| $\varepsilon$ | the miscoverage level. The coverage is $\delta_1 = 1 - \varepsilon$ |
| $\delta_2$ | the confidence |
| $g$, $[\underline{s}, \overline{s}]$ | the prediction and the box of the surrogate |
| $q$, $\tau$, $R_i$, $R_{(\ell)}$ | the error of a sample, the scale of each output entry, the score of a calibration sample, the threshold |
| $B$ | the probabilistic box |
