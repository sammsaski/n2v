# Step 4: Verify a specification

For this step, we will be working with a digit classifier for the MNIST dataset. The property that we care about is robustness, which asks whether small, imperceptible changes to the input can cause the neural network to change its classification to an incorrect one. [`n2v.verify`](#n2v.verify) verifies this property on a set of images around one test image. On the way you meet all three verdicts.

What you will learn:

- How to write the robustness of a classifier around one image as a specification, an [`n2v.Spec`](#n2v.Spec).
- How `n2v.verify` runs its stages and how to read [`n2v.VerifyResult`](#n2v.VerifyResult).
- What to do if the tool is returning `UNKNOWN`.

## Run the step

```bash
python examples/tutorial/step_4_verify_a_specification.py
```

The two figures go to an `outputs/` folder beside the script, or to the folder given with `--save-dir DIR`.

The trained classifier and the test images are part of the repository, so the step runs as it is. `examples/tutorial/train_fc.py` trains the classifier again if you want to. It downloads MNIST and needs torchvision.

## The network and the image

The file `examples/tutorial/mnist.py` holds what steps 4 and 5 share. It defines the classes of the two trained classifiers, functions that load them, ten MNIST test images, and the specification of this step. There is one test image per digit, with pixel values scaled to $[0, 1]$ as in training. The script starts by loading the fully connected classifier and the image of a 3.

```{literalinclude} ../../../examples/tutorial/step_4_verify_a_specification.py
:language: python
:start-after: "# [load]"
:end-before: "# [load-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_4_verify_a_specification/output.txt
:language: text
:class: output
:start-after: "== The network and the image =="
:end-before: "== n2v.verify at four radii =="
```

The table reads as in [step 1](step-1-load-a-network.md). The model flattens the $28 \times 28$ image into 784 values, and two hidden layers of 30 ReLU neurons lead to 10 scores, one per digit. The predicted class is the one with the highest score.

## The specification

The classifier is robust around the image $x$ with radius $\epsilon$ when every image whose pixels each differ from those of $x$ by at most $\epsilon$ gets the same class, here 3. Those images form an $L_\infty$ ball around $x$, which is a box. Pixel values stay in $[0, 1]$, so the box is cut at both ends.

```{literalinclude} ../../../examples/tutorial/mnist.py
:language: python
:start-after: "# [box]"
:end-before: "# [box-end]"
```

A specification in n2v names the input region and the unsafe outputs. An output $y$ is unsafe when some other class $j$ scores at least as high as class 3, that is, when $y_3 - y_j \le 0$. Each of these nine conditions is a half-space $G y \le g$ with one row, where $G$ has $1$ at index 3, $-1$ at index $j$ and $0$ elsewhere, and $g = 0$. The unsafe region is their union,

$$U = \bigcup_{j \ne 3} \{\, y : y_3 - y_j \le 0 \,\},$$

and the specification holds when no image of the box has its output in $U$.

```{literalinclude} ../../../examples/tutorial/mnist.py
:language: python
:start-after: "# [property]"
:end-before: "# [property-end]"
```

[`n2v.HalfSpace(G, g)`](#n2v.HalfSpace) is the set of outputs with $G y \le g$. A list of half-spaces describes their union, so an output is unsafe when it lies in one of them. [`n2v.Spec.from_box(lb, ub, unsafe)`](#n2v.Spec.from_box) takes the two ends of the box in any shape and stores them flat, in row-major order. This must be the order of the model's input entries. Here it is the order in which the `Flatten` layer of the model reads the pixels, row after row. An unsafe set can also take three other shapes, which [How to write a specification](../../how-to/networks-and-specifications/write-a-specification.md) shows.

```{note}
A specification that exists as a VNN-LIB file is loaded as in [step 2](step-2-reachable-sets.md), and `n2v.verify` also takes the path of the file directly. This step writes its specification in code because it is built from an image and a radius.
```

## Two verdicts at four radii

The script verifies the specification at four radii, from 0.01 to 0.03 in pixel values. A pixel value of 0.01 is about 2.5 of the 255 gray levels.

```{literalinclude} ../../../examples/tutorial/step_4_verify_a_specification.py
:language: python
:start-after: "# [verify]"
:end-before: "# [verify-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_4_verify_a_specification/output.txt
:language: text
:class: output
:start-after: "== n2v.verify at four radii =="
:end-before: "== The counterexample =="
```

`n2v.verify(model, spec)` runs its stages in order and stops at the first that decides. The default stages are `('falsify', 'split', 'backward', 'approx')`.

- The `falsify` stage searches the box for an input whose output is unsafe. It draws 500 random samples and then runs projected gradient descent from 10 random starting points, with steps that get shorter when the search stops improving. It answers `SAT` when it finds such an input, and `UNKNOWN` otherwise. It never answers `UNSAT`, because a search that finds nothing proves nothing.
- The `split` stage bounds the margins of the specification on the box. Where the bounds are not good enough, it cuts the box, or the two phases of a ReLU, into parts and bounds each part. It answers `UNSAT` when every part is proved, and `SAT` when a part holds a counterexample that the model confirms. [Proofs by splits](../../overview/proofs-by-splits.md) explains it.
- The `backward` stage is for the layers of a transformer, and answers `UNSAT` or `UNKNOWN`.
- The `approx` stage builds a star from the box of the specification, computes its reachable set with the approximate method of [step 3](step-3-exact-and-approximate.md), and tests whether any output of that set is unsafe. When none is, the specification holds for every image of the box, and the answer is `UNSAT`. Otherwise the answer is `UNKNOWN`, because the set is larger than the true one and an unsafe output in it may come from no image at all. It never answers `SAT`.

A `SAT` therefore always comes with a concrete counterexample, and an `UNSAT` is always a proof.

The printed result has the verdict on its first line, followed by the reason and the time of the whole call. The reason names the stage that decided, or says why none did. Below it is one line per stage that ran, with its outcome, its time and a note. The same facts are fields of the `VerifyResult`.

| Field | What it holds |
|---|---|
| `verdict` | `'SAT'`, `'UNSAT'` or `'UNKNOWN'` |
| `reason` | The stage that decided, or why none did. |
| `seconds` | The time of the whole call. |
| `stages` | One entry per stage that ran, each with `method`, `outcome`, `seconds` and `note`. |
| `counterexample` | The counterexample of a `SAT`, and `None` otherwise. |

The search is seeded by the argument `seed` of `n2v.verify`, which is 0 by default, so a run repeats.

The four results are as follows.

- **Radius 0.01 and radius 0.015 are `UNSAT`.** The search found nothing, and the `split` stage proved the specification. Every image of the box is classified as 3. The stages after it did not run.
- **Radius 0.02 and radius 0.03 are `SAT`.** The search found a counterexample, and no other stage ran.

## The counterexample

```{literalinclude} ../../../examples/tutorial/step_4_verify_a_specification.py
:language: python
:start-after: "# [counterexample]"
:end-before: "# [counterexample-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_4_verify_a_specification/output.txt
:language: text
:class: output
:start-after: "== The counterexample =="
:end-before: "== Two radii with weaker methods =="
```

A counterexample has three fields.

- `x` is the input, flat in the row-major order of the model's input.
- `y` is the output of the model at `x`.
- `region` is the index of the input region that `x` lies in, which is 0 here because the specification has one region.

n2v returns a counterexample only after it ran the model on `x` and found `y` in the unsafe region. Here no pixel moved by more than the radius, and the score of class 8 is just above the score of class 3.

```{figure} ../../_generated/tutorial/step_4_verify_a_specification/counterexample.png
:alt: Three panels. Left, the handwritten 3 of the test set. Middle, an image that looks the same, which the model classifies as 8. Right, the difference of the two, a noisy pattern of small changes between -0.03 and 0.03.

The test image (left), the counterexample at radius 0.03 (middle) and their difference (right). The changes are small, yet the model gives the first image the class 3 and the second the class 8.
```

## When the answer is `UNKNOWN`

On a larger network, or with less time, the stages can end without a decision. To see this here, the script runs a simpler search and the approximate method alone. The `methods` argument names the stages and their order, and only the named stages run.

```{literalinclude} ../../../examples/tutorial/step_4_verify_a_specification.py
:language: python
:start-after: "# [unknown]"
:end-before: "# [unknown-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_4_verify_a_specification/output.txt
:language: text
:class: output
:start-after: "== Two radii with weaker methods =="
:end-before: "== Radius 0.015 with the exact stage =="
```

Both answers are `UNKNOWN`. From this alone you cannot tell whether the specification holds or fails. The next two sections settle one with a stronger proof and the other with a stronger search.

## An `UNKNOWN` that the exact method proves

The `approx` stage could not prove radius 0.015. The exact method computes the reachable set itself, so pass it as a third stage.

```{literalinclude} ../../../examples/tutorial/step_4_verify_a_specification.py
:language: python
:start-after: "# [exact]"
:end-before: "# [exact-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_4_verify_a_specification/output.txt
:language: text
:class: output
:start-after: "== Radius 0.015 with the exact stage =="
:end-before: "== What the reach stages check =="
```

The `exact` stage proved the specification, as the `split` stage did above.

The exact method splits a star at every unstable ReLU neuron, and a larger radius makes more neurons unstable, so its cost grows with the radius. It returns 48 stars at radius 0.015 and 120 stars at radius 0.02. On larger networks the number of stars can grow beyond what a run can finish, which is why the exact stage is not among the default stages.

### What the reach stages check

A set of outputs misses the unsafe half-space $y_3 - y_j \le 0$ exactly when the lowest value of $y_3 - y_j$ over the set is above 0. The function `lowest_margins` of `mnist.py` computes a lower bound of that value for every other class $j$. It maps each output set by the matrix whose rows are the nine differences, with [`Star.affine_map`](#n2v.Star.affine_map), and reads the lower bounds of the result with [`bounds()`](#n2v.Star.bounds), which solves one linear program per bound.

```{literalinclude} ../../../examples/tutorial/mnist.py
:language: python
:start-after: "# [margins]"
:end-before: "# [margins-end]"
```

The script computes the two reachable sets at radius 0.015 with [`n2v.reach`](#n2v.reach) and compares their bounds.

```{literalinclude} ../../../examples/tutorial/step_4_verify_a_specification.py
:language: python
:start-after: "# [margins]"
:end-before: "# [margins-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_4_verify_a_specification/output.txt
:language: text
:class: output
:start-after: "== What the reach stages check =="
:end-before: "== Searching at radius 0.02 =="
```

```{figure} ../../_generated/tutorial/step_4_verify_a_specification/margins.svg
:alt: A bar chart with two bars for each class other than 3. The orange bars of the approximate set and the blue bars of the exact sets are close for most classes. For class 8 the orange bar goes below 0, to -0.25, and the blue bar stays above 0, at 0.21.

The lower bound of $y_3 - y_j$ over the output sets at radius 0.015, for each other class $j$. The approximate star is orange and the 48 exact stars are blue. The unsafe side lies below 0.
```

For every class but 8, both bounds are far above 0. For class 8 the approximate star reaches $-0.25$, so it holds outputs where class 8 scores higher than class 3. The approximate star also holds outputs that no image produces, so this does not show that such an image exists, and the `approx` stage answers `UNKNOWN`. The exact stars hold only outputs of images of the box, and their bound for class 8 is $0.21$, above 0, so no image of the box reaches the unsafe region.

## An `UNKNOWN` that a stronger search settles

At radius 0.02 the simpler search found nothing either. [`n2v.falsify`](#n2v.falsify) runs the search alone, with the options of an [`n2v.FalsifyConfig`](#n2v.FalsifyConfig). It answers `SAT` with a counterexample, or `UNKNOWN`, and never `UNSAT`. The script tries several searches at radius 0.02.

```{literalinclude} ../../../examples/tutorial/step_4_verify_a_specification.py
:language: python
:start-after: "# [search]"
:end-before: "# [search-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_4_verify_a_specification/output.txt
:language: text
:class: output
:start-after: "== Searching at radius 0.02 =="
:end-before: "== A stronger search inside n2v.verify =="
```

The `method` of a `FalsifyConfig` names an attack, or a fixed sequence of attacks.

| Method | What it does |
|---|---|
| `'random'` | Draws `n_samples` uniform samples of the box (500 by default) and runs the model on them. |
| `'pgd'` | Projected gradient descent. From each of `n_restarts` random starting points (10 by default), it takes `n_steps` steps (50 by default) that move each pixel by a fixed step in the direction that lowers a margin. The margin is at most 0 in the unsafe region, and each step is projected back onto the box. |
| `'apgd'` | The same descent with a step that starts larger and halves when the margin stops improving. |
| `'square'` | A search without gradients, for up to `n_iters` model evaluations (8000 by default). Each candidate moves a random share of the pixels to an end of the box or to a random value inside it, and the best candidate so far is kept. The share starts at `p_init` (30 percent by default) and shrinks during the search. |
| `'strong'` | `'random'`, then `'apgd'`, then `'square'`. |
| `'random+apgd'` (the default), `'random+pgd'`, `'random+pgd+apgd'`, `'random+square'` | The named attacks in this order. |

A sequence stops at the first attack that finds a counterexample. Other combinations are refused, with the list of the accepted names. The step of `'pgd'` is 1 percent of each side of the box unless `step_size` sets it, so its 50 default steps move a pixel by at most half of its side. With `n_steps=200` the descent found a counterexample. `'apgd'` starts at 5 percent of each side.

Here `'pgd'` found nothing with its default steps, while more steps, `'apgd'`, `'strong'` and the default search each found a counterexample. The specification therefore fails at radius 0.02, and no stage could ever have proved it there. A `FalsifyConfig` can also take the place of `'falsify'` in the stages of `n2v.verify`.

```{literalinclude} ../../../examples/tutorial/step_4_verify_a_specification.py
:language: python
:start-after: "# [strong]"
:end-before: "# [strong-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_4_verify_a_specification/output.txt
:language: text
:class: output
:start-after: "== A stronger search inside n2v.verify =="
```

The two `UNKNOWN` verdicts had opposite answers. The specification holds at radius 0.015 and fails at radius 0.02. An `UNKNOWN` says only that the stages that ran did not decide.

```{note}
A tighter approximate stage is a third way to settle an `UNKNOWN`. An [`n2v.ReachConfig`](#n2v.ReachConfig) with the options `relax_method` and `relax_factor` can take the place of `'approx'` in `methods`, and [How to read an `UNKNOWN`](../../how-to/verification/read-an-unknown.md) shows it.
```

## The arguments of n2v.verify

| Argument | Default | What it does |
|---|---|---|
| `methods` | `('falsify', 'split', 'backward', 'approx')` | The stages and their order. An entry is `'falsify'`, `'split'`, `'backward'`, `'approx'`, `'exact'`, an `n2v.FalsifyConfig` or an `n2v.ReachConfig`. |
| `seed` | `0` | The seed of the search. |
| `proof_box` | `'outer'` | The box over which an `UNSAT` is proved. |
| `counterexample_box` | `'as_written'` | The box in which a counterexample is accepted. |

[How to verify a specification](../../how-to/verification/verify-a-specification.md) explains each argument, and [What a result means](../../overview/what-a-result-means.md) explains the two boxes.

## Recap

- A robustness specification is a box of images and one unsafe half-space per other class, $y_{\text{true}} - y_j \le 0$, built with `n2v.HalfSpace` and `n2v.Spec.from_box`.
- `n2v.verify(model, spec)` first searches for a counterexample and then tries to prove the specification. `SAT` comes with a counterexample that the model confirmed. `UNSAT` is a proof. `UNKNOWN` means that no stage decided.
- An `UNKNOWN` can go either way. Give the call more time with `timeout`, add the `'exact'` stage when the exact method is affordable, and search harder with `n2v.falsify` and a `FalsifyConfig`.

## Next

This is the last step of the main tutorial. The [extended tutorials](../extended-tutorials/index.md) apply the same pipeline to further cases. [A convolutional network](../extended-tutorials/convolutional-network.md) verifies the specification of this step on a convolutional classifier, [An ACAS Xu benchmark instance](../extended-tutorials/acas-xu-benchmark.md) verifies a benchmark given as an ONNX file and a VNN-LIB file, [Probabilistic reachability](../extended-tutorials/probabilistic-reachability.md) bounds the outputs of a model by sampling, and [A graph neural network](../extended-tutorials/graph-neural-network.md) verifies a model that works on the nodes of a graph.

Related pages:

- [Specifications](../../overview/specifications.md) explains input regions, unsafe regions and local robustness.
- [From sets to a verdict](../../overview/from-sets-to-a-verdict.md) explains what an exact and an approximate set can prove, and why the stages run in this order.
- [Falsification](../../overview/falsification.md) explains the attacks.
- [How to verify a specification](../../how-to/verification/verify-a-specification.md), [How to search for a counterexample](../../how-to/verification/search-for-a-counterexample.md) and [How to read an `UNKNOWN`](../../how-to/verification/read-an-unknown.md) go further.
- [What a result means](../../overview/what-a-result-means.md) states exactly what each verdict promises.
- In the glossary: [specification](../../reference/glossary.md#specification), [property](../../reference/glossary.md#property), [verdict](../../reference/glossary.md#verdict), [stage](../../reference/glossary.md#stage), [counterexample](../../reference/glossary.md#counterexample), [falsification](../../reference/glossary.md#falsification).
