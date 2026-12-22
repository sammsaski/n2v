# Step 2: Reachable sets

This step reads the input set of a specification from a VNN-LIB file, computes the set of all outputs that the network of step 1 produces on it, reads the record of the run line by line, and checks the result against the outputs of sampled inputs.

What you will learn:

- How to get the input set of a specification, from a VNN-LIB file or written in code.
- How to compute the reachable set with `n2v.reach` and the exact method.
- How to read the record of a run, which names the rule that ran at each layer and counts the sets that went in and came out.
- What the result holds, a sequence of stars whose union is the reachable set, and how to get bounds from it.

## Run the step

```bash
python examples/tutorial/step_2_reachable_sets.py
```

The three figures go to an `outputs/` folder beside the script, or to the folder given with `--save-dir DIR`.

## The question

Step 1 evaluated the network at two points. Reachability asks about all the points of a region at once. Take the input region $X = [-1, 1]^2$, the box of inputs whose two entries both lie between $-1$ and $1$. Which outputs can the network produce on it? The answer is the reachable set

$$Y = f(X) = \{\, f(x) : x \in X \,\}.$$

No finite number of samples gives $Y$. A sample shows that one output is reached, but never which outputs are not. n2v computes $Y$ as a set, by passing a set that holds every input through the network one layer at a time.

## The specification

A specification states the input set and the property to verify on it. Reachability needs only the first of the two, the input set, and [step 4](step-4-verify-a-specification.md) handles verifying the property. The input set of this step is the box $[-1, 1]^2$, given by a lower and an upper bound for each input.

::::{tab-set}
:sync-group: specification-source

:::{tab-item} From a VNN-LIB file
:sync: vnnlib

[VNN-LIB](https://www.vnnlib.org/) is the standard file format for specifications of neural networks. The file `examples/tutorial/data/tiny_network/property_1.vnnlib` holds the specification of this step:

```{literalinclude} ../../../examples/tutorial/data/tiny_network/property_1.vnnlib
:language: text
```

The four assertions on `X_0` and `X_1` bound the two inputs, and the last assertion describes the unsafe outputs of the property. [`n2v.load_vnnlib`](#n2v.load_vnnlib) reads the file, and [`n2v.Spec.from_vnnlib`](#n2v.Spec.from_vnnlib) turns what it read into a specification. A specification has one or more input regions, and each region carries the bounds of its inputs as `lb` and `ub`:

```{literalinclude} ../../../examples/tutorial/step_2_reachable_sets.py
:language: python
:pyobject: bounds_from_vnnlib
```
:::

:::{tab-item} Written in code
:sync: code

Without a file, the bounds are two arrays:

```{literalinclude} ../../../examples/tutorial/step_2_reachable_sets.py
:language: python
:pyobject: bounds_in_code
```

A whole specification, with its property, is written in code with [`n2v.Spec.from_box`](#n2v.Spec.from_box). [How to write a specification](../../how-to/networks-and-specifications/write-a-specification.md) shows how.
:::
::::

The script reads the bounds from the file:

```{literalinclude} ../../../examples/tutorial/step_2_reachable_sets.py
:language: python
:start-after: "# [specification]"
:end-before: "# [specification-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_2_reachable_sets/output.txt
:language: text
:class: output
:start-after: "== The specification =="
:end-before: "the bounds written in code"
```

## The input set

n2v computes with sets, so the bounds become a set object:

```{literalinclude} ../../../examples/tutorial/step_2_reachable_sets.py
:language: python
:start-after: "# [input-set]"
:end-before: "# [input-set-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_2_reachable_sets/output.txt
:language: text
:class: output
:start-after: "== The input set =="
:end-before: "== The reach set and the record of the run =="
```

The input set is a star. A star with center $c$, basis $V$ and predicate variables $\alpha$ is the set

$$\Theta = \{\, c + V\alpha : C\alpha \le d,\ l_\alpha \le \alpha \le u_\alpha \,\}.$$

[`n2v.Star.from_bounds`](#n2v.Star.from_bounds) builds the box as a star. The center is the middle of the box, the basis holds the half-widths of the box on its diagonal, and each predicate variable ranges over $[-1, 1]$. For the box $[-1, 1]^2$ the center is $(0, 0)$ and the basis is the identity, so $x = \alpha$. The four constraints that the printout counts state the same box as rows of $C\alpha \le d$.

```{admonition} Why use star sets?
:class: note

For curious readers wondering why n2v uses the star set as its abstract set representation instead of something else, like a hyperrectangle or a zonotope, here is the short answer. An affine layer, like a `Linear` layer or a convolution layer (`Conv2d`), maps a star to a star exactly, by mapping its center and its basis. A nonlinear layer like ReLU is handled by adding constraints on the predicate variables. The constraints cut the star into the pieces on which the layer is linear, and this is how the exact ReLU rule keeps the result exact. The other two representations lose precision along the way. The image of a hyperrectangle under an affine layer is in general not a hyperrectangle, so it has to be enclosed in a larger one. A zonotope passes through an affine layer exactly, but it carries no constraints, so the output of a ReLU layer can only be enclosed in a larger zonotope. [Set representations](../../overview/set-representations.md) in the theory section compares the set types of n2v in detail.
```

## Computing the reach set

```{literalinclude} ../../../examples/tutorial/step_2_reachable_sets.py
:language: python
:start-after: "# [reach]"
:end-before: "# [reach-end]"
:dedent: 4
```

[`n2v.reach(model, input_set, method)`](#n2v.reach) passes the input set through the network and returns a [`ReachResult`](#n2v.ReachResult). The model can be the PyTorch module or the `n2v.NeuralNetwork` of step 1. The method `"exact"` asks for the reachable set itself, and step 3 covers the other method, `"approx"`. Every run keeps a record of what it did:

```{literalinclude} ../../_generated/tutorial/step_2_reachable_sets/output.txt
:language: text
:class: output
:start-after: "== The reach set and the record of the run =="
:end-before: "== The output sets =="
```

The first line describes the problem setup. It gives the method, the input set with its type, its number of dimensions and its bounds, the precision in which the sets are computed (`float64`), and the precision of the weights.

Then there is one row per layer, under the layer reference of step 1. `rule` is the function of n2v that mapped the sets through the layer. Its name spells out the layer type, the set type and the method, so `relu_star_exact` is the function that maps a star through a ReLU layer with the exact method. `sets in` and `sets out` count the sets that entered and left the layer, and `seconds` is the time the layer took. The times differ from run to run.

- `Linear_1` maps the one star to one star, because an affine map is exact on a star.
- `ReLU_2` turns one star into six. The exact ReLU rule splits a star at every neuron whose input can be both negative and positive. In one piece the neuron passes its input on, and in the other it outputs 0. On the box, all three hidden neurons have inputs of both signs. Three neurons allow at most $2^3 = 8$ sign patterns, but two of them (the first neuron positive and the other two negative, or the reverse) hold at no point of the box except $(0, 0)$, so the box falls into six pieces, and the result has six stars.
- `Linear_3` maps each of the six stars exactly, so six stars go in and six come out.

The last line gives the number and the type of the output sets and says whether the result is exact. Every layer ran an exact rule here, so the union of the six stars is the reachable set $Y$ itself.

```{note}
A result is called exact when it is exact in real arithmetic, that is, when every layer ran a rule that returns the image of its input sets and nothing more. The sets themselves are computed in floating point, in `float64` here, so a printed bound can differ from the true value by a rounding error, far below the three decimals this page prints. A proof never relies on such a rounded number without accounting for the rounding. [What a result means](../../overview/what-a-result-means.md) in the theory section states what an exact result, an approximate result and each verdict promise.
```

## The output sets

```{literalinclude} ../../../examples/tutorial/step_2_reachable_sets.py
:language: python
:start-after: "# [sets]"
:end-before: "# [sets-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_2_reachable_sets/output.txt
:language: text
:class: output
:start-after: "== The output sets =="
:end-before: "== Bounds of the result =="
```

A `ReachResult` is a read-only sequence of its sets, here six stars. `len(result)`, `result[i]` and a `for` loop give them. `result.exact` states as a bool whether the result is exact. `bounds()` of one star gives the range of each output dimension over that star, and `show` is a small helper of the script that prints the two ranges to three decimals:

```{literalinclude} ../../../examples/tutorial/step_2_reachable_sets.py
:language: python
:pyobject: show
```

The figures show where the six stars come from. Write $h = W_1 x$ for the inputs of the three hidden neurons. On each dashed line of the left figure one of them is 0, and the three lines cut the box into six pieces. On each piece every hidden neuron keeps its sign, so the network is linear there, and the image of the piece is one star.

::::{grid} 1 1 2 2
:gutter: 2

:::{grid-item}
```{figure} ../../_generated/tutorial/step_2_reachable_sets/step_2_input_box.svg
:alt: The square input box from -1 to 1 in both inputs, cut by three dashed lines through the origin into six pieces, each labeled with three signs.

The input box. On each dashed line one hidden neuron receives the input 0. The signs of a piece say which of the three hidden neurons receive a positive input there.
```
:::

:::{grid-item}
```{figure} ../../_generated/tutorial/step_2_reachable_sets/step_2_output_sets.svg
:alt: Three blue polygons that share the corner (0, 0), a thick line from (-1.5, 1.5) to (1.5, -1.5) along their lower left edge, and a dot at (0, 0), each labeled with the signs of its piece.

The six stars of the reachable set, labeled with the signs of the piece they come from. Three are polygons, two are line segments (thick lines) and one is the point (0, 0) (the dot).
```
:::
::::

Not every piece keeps its area:

- On the piece `−−−` no hidden neuron is positive, and every input there is mapped to the single point $(0, 0)$. That point is star 0.
- On the pieces `−+−` and `−−+` only one hidden neuron is positive, so the output is a multiple of one column of $W_2$, $(-1, 1)$ or $(1, -1)$. These pieces are mapped onto line segments, stars 2 and 1.
- On the other three pieces two or three neurons are positive, and their images are the polygons, stars 3 to 5.

The union of the six stars is the reachable set $Y$. It is not convex, because the segment from $(-1.25, 1.25)$ to $(-1.5, 1.5)$ sticks out of the polygons. Step 3 comes back to this.

The functions that draw the figures of this step are at the top of the script. They cut the input star with one half-space per hidden neuron (`intersect_half_space`) to find the pieces, and you do not need them to follow the step.

## Bounds of the result

```{literalinclude} ../../../examples/tutorial/step_2_reachable_sets.py
:language: python
:start-after: "# [bounds]"
:end-before: "# [bounds-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_2_reachable_sets/output.txt
:language: text
:class: output
:start-after: "== Bounds of the result =="
:end-before: "== A check with sampled inputs =="
```

Both methods give one lower and one upper bound per output dimension, over all the stars of the result, and both are sound, which means that every point of every star lies inside them.

- [`bounds()`](#n2v.ReachResult.bounds) solves linear programs. For each output dimension and each star, it finds the smallest and the largest value over the star, constraints included. Because the six stars are exactly the reachable set, these are the true ranges, to the three printed decimals. Output dimension 1 lies in $[-1.5, 2.5]$ and output dimension 2 in $[-1.5, 2.0]$.
- [`estimate_bounds()`](#n2v.ReachResult.estimate_bounds) solves no linear program. It applies interval arithmetic to the predicate variables over their bounds and ignores the constraint rows. It costs almost nothing, but it is wider wherever the constraints cut the box. On the piece `+++`, for example, the output is $W_2 W_1 x$ with first row $(2.5, -1.5)$. Over the whole box this ranges up to $2.5 + 1.5 = 4$, and the constraints that keep $x$ inside its piece are what bring the bound down to 1.75.

## A check with sampled inputs

```{literalinclude} ../../../examples/tutorial/step_2_reachable_sets.py
:language: python
:start-after: "# [samples]"
:end-before: "# [samples-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_2_reachable_sets/output.txt
:language: text
:class: output
:start-after: "== A check with sampled inputs =="
:end-before: "figures:"
```

[`contains`](#n2v.Star.contains) tests whether points lie in a star. It answers no only with a proof that a point is outside, and its tolerance is 0 unless you pass one. Every sampled output lies in one of the six stars, as it must.

```{figure} ../../_generated/tutorial/step_2_reachable_sets/step_2_samples.svg
:alt: The blue polygons and lines of the reachable set with 500 gray dots scattered inside them. The dots leave gaps, most of all near the corners of the polygons, and none lies on the open circle at the right corner (2.5, -1.5).
:width: 70%

The outputs of the 500 sampled inputs (gray) on top of the reachable set (blue). Every dot lies inside the set, but the dots cover it only in part, and they thin out toward its corners. The open circle marks the output with the largest output dimension 1, which no sample reaches.
```

The figure also shows what sampling cannot do. The samples cover the reachable set only in part, however many are drawn, and they give no information about the area between them. Their largest value of output dimension 1 is 2.453, and more samples would only come closer to the true maximum. The reachable set gives the maximum 2.5 at once, and the corner $(1, -1)$ of the input set attains it.

## Recap

- `n2v.load_vnnlib` and `n2v.Spec.from_vnnlib` read a specification from a VNN-LIB file, and its input region carries the bounds of the input set.
- `n2v.Star.from_bounds(lower, upper)` builds a box as a star, and `n2v.reach(model, input_set, "exact")` computes its reachable set.
- The record of the run names the rule of each layer and the number of sets in and out. The exact ReLU rule splits a star where a neuron can have inputs of both signs, so the number of stars can grow with every such neuron.
- The result is a sequence of stars whose union is the reachable set, and the closing line of the record says whether it is exact.
- `bounds()` gives tight ranges by linear programming, `estimate_bounds()` cheap and wider ones.

## Next

[Step 3: Exact and approximate](step-3-exact-and-approximate.md) computes the reach set of the same input set with the approximate method, which returns one star.

Related pages:

- [Reachability, layer by layer](../../overview/reachability.md) in the theory section explains the rules of affine and ReLU layers.
- [How to build an input set](../../how-to/networks-and-specifications/build-an-input-set.md) covers the other set types.
- [How to read the record of a run](../../how-to/reachability/read-the-record-of-a-run.md) lists every part of the record.
- In the glossary: [star](../../reference/glossary.md#star), [reachable set](../../reference/glossary.md#reachable-set), [rule](../../reference/glossary.md#rule), [record of the run](../../reference/glossary.md#record-of-the-run).
