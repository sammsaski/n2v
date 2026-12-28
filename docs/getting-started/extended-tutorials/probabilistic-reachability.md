# Probabilistic reachability

This tutorial bounds the outputs of a network by running it on sampled inputs, with the conformal method. The result is a box that holds most outputs, with a stated coverage and confidence. It is a probabilistic guarantee and not a sound one, and on the tiny network of [steps 1 to 3](../tutorial/index.md) you can see an output that lies outside the box.

What you will learn:

- How to compute a probabilistic box with `n2v.reach(..., "conformal")`, and with `n2v.conformal_reach` for a model that is only a function.
- How to read its statement, with its coverage, its confidence and the parameters behind them.
- How the box compares with the exact and the approximate reachable sets.

## Run the script

```bash
python examples/tutorial/extended_probabilistic_reachability.py
```

The figure goes to an `outputs/` folder beside the script, or to the folder given with `--save-dir DIR`.

## When the sound methods do not apply

The exact and the approximate methods of the main tutorial read the network layer by layer. They need a rule for every layer, which `n2v.check_support` reports, and their cost grows with the network, because the exact method splits stars and the approximate method loses precision with every relaxed neuron. Some models are not even available as layers, such as a model of another framework or a model behind a remote service.

The conformal method only calls the model on inputs drawn at random from the input box. Its cost is that of running the model on the samples and fitting a surrogate to their outputs. It never splits a set or relaxes a neuron. What it returns is a statement about most outputs, never about every output.

## The conformal method through `n2v.reach`

```{literalinclude} ../../../examples/tutorial/extended_probabilistic_reachability.py
:language: python
:start-after: "# [conformal]"
:end-before: "# [conformal-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_probabilistic_reachability/output.txt
:language: text
:class: output
:start-after: "=== the conformal method through n2v.reach ==="
:end-before: "=== reading the probabilistic box ==="
```

The input set of the conformal method is a `Box`. `n2v.reach` refuses a star for this method. The options travel in a `ConformalReachConfig`. The call does the following:

1. It draws `training_samples` inputs uniformly from the box (by default $m/2$, here 500), runs the model on them and fits a surrogate to their outputs. With the default surrogate `'clipping_block'`, the box around the training outputs is the starting box.
2. It draws $m$ fresh calibration inputs (here 1000), runs the model on them and measures how far each calibration output lies from what the surrogate predicts for it. Each output gets one score, which is its largest distance over the output entries, each entry divided by a scale of its own. The scales come from `scale_samples` further inputs (by default $m/10$, here 100), so they do not depend on the calibration inputs.
3. It takes the $\ell$-th smallest score as the threshold ($\ell = m - 1$ by default) and widens the starting box by the threshold, scaled per entry.

The `seed` fixes the draws, so every run of the script gives the same box. [Probabilistic reachability](../../overview/probabilistic-reachability.md) in the theory section gives the mathematics of each step.

The defaults are $m = 8000$ and the miscoverage level $\varepsilon = 0.001$, which the next section explains, with the `'clipping_block'` surrogate. The `'clipping_block'` surrogate solves one linear program per calibration sample and per sample for the scales, so the tutorial uses $m = 1000$ and $\varepsilon = 0.01$ to stay short.

## Reading the probabilistic box

```{literalinclude} ../../../examples/tutorial/extended_probabilistic_reachability.py
:language: python
:start-after: "# [read]"
:end-before: "# [read-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_probabilistic_reachability/output.txt
:language: text
:class: output
:start-after: "=== reading the probabilistic box ==="
:end-before: "=== the same samples, three values of epsilon ==="
```

The box $B$ comes with a statement in two numbers. The coverage is $1 - \varepsilon$, where $\varepsilon$ is the miscoverage level of the config. The confidence is $\delta_2$. The statement is

$$\Pr\Big[\, \Pr_{x}\big[\, f(x) \in B \,\big] \ge 1 - \varepsilon \,\Big] \ge \delta_2 .$$

The inner probability is over an input $x$ drawn uniformly from the input box, the distribution that the samples come from. The outer probability is over the draw of the calibration samples. In words, in at least a share $\delta_2$ of the runs, the box holds at least a share $1 - \varepsilon$ of the outputs. The confidence follows from $m$, $\ell$ and $\varepsilon$ alone,

$$\delta_2 = 1 - \mathrm{betacdf}\big(1 - \varepsilon;\ \ell,\ m + 1 - \ell\big),$$

where $\mathrm{betacdf}(\,\cdot\,; a, b)$ is the cumulative distribution function of the Beta distribution with parameters $a$ and $b$. `get_guarantee_string()` writes the statement as a sentence.

## Epsilon changes the statement, not the box

```{literalinclude} ../../../examples/tutorial/extended_probabilistic_reachability.py
:language: python
:start-after: "# [epsilon]"
:end-before: "# [epsilon-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_probabilistic_reachability/output.txt
:language: text
:class: output
:start-after: "=== the same samples, three values of epsilon ==="
:end-before: "=== beside the sound methods ==="
```

With the same samples, the three runs return the same box, because the box comes from the $\ell$-th smallest score and $\varepsilon$ does not enter it. What $\varepsilon$ changes is the claim. With 1000 calibration samples, the claim that the box holds 99.9 percent of the outputs is made with a confidence of only 0.26, while the claim of 95 percent has a confidence that rounds to 1. To claim a high coverage with a high confidence, raise $m$. The defaults, $m = 8000$ with $\varepsilon = 0.001$, give a confidence of about 0.997. [How to choose the surrogate and the sample sizes](../../how-to/probabilistic/choose-the-surrogate-and-the-sample-sizes.md) covers these choices.

## Beside the sound methods

The tiny network has a known exact reachable set, so the probabilistic box can be compared with it:

```{literalinclude} ../../../examples/tutorial/extended_probabilistic_reachability.py
:language: python
:start-after: "# [compare]"
:end-before: "# [compare-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_probabilistic_reachability/output.txt
:language: text
:class: output
:start-after: "=== beside the sound methods ==="
:end-before: "=== an empirical check with fresh samples ==="
```

The exact and the approximate ranges are those of [step 3](../tutorial/step-3-exact-and-approximate.md), where the approximate star holds the exact sets and is wider. The probabilistic box is not wider than the exact sets on every side. Output 1 reaches 2.5 on the exact sets and only 2.441 in the box, and the box also stops short of the exact range at the lower end of output 1 and at the upper end of output 2.

```{figure} ../../_generated/tutorial/extended_probabilistic_reachability/probabilistic_box.svg
:alt: Left, an orange polygon holding three blue polygons, a diagonal blue line, many gray dots, an aqua rectangle and a white dot at (2.5, -1.5) just outside the rectangle. Right, a zoom on the corner near (2.5, -1.5), where the blue set and the white dot lie to the right of the aqua rectangle.

The tiny network on the input box $[-1, 1]^2$. The approximate star is orange and the six exact stars are blue. Three of the exact stars are flat, a point and two segments on the line where output 1 + output 2 = 0. The gray dots are the outputs of 2,000 fresh samples. The inputs on which the first hidden neuron is inactive, half of the box, map onto that line. The aqua outline is the probabilistic box ($m = 1000$, $\varepsilon = 0.01$), and the white dot is the output $(2.5, -1.5)$ of the input $x = (1, -1)$. The right panel shows the region around that output, where a thin piece of the exact set lies outside the probabilistic box.
```

## An empirical check with fresh samples

The statement can be tested on samples that the method did not see:

```{literalinclude} ../../../examples/tutorial/extended_probabilistic_reachability.py
:language: python
:start-after: "# [empirical]"
:end-before: "# [empirical-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_probabilistic_reachability/output.txt
:language: text
:class: output
:start-after: "=== an empirical check with fresh samples ==="
:end-before: "=== what the box does not give ==="
```

The samples come from a generator of their own, so they are independent of the calibration samples. Their share inside the box, 0.9987, is above the stated coverage of 0.99, as the statement says it is for most draws of the calibration samples. A check like this one is a test of the statement and not a proof, since it uses finitely many samples too.

## What the box does not give

```{literalinclude} ../../../examples/tutorial/extended_probabilistic_reachability.py
:language: python
:start-after: "# [not-sound]"
:end-before: "# [not-sound-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_probabilistic_reachability/output.txt
:language: text
:class: output
:start-after: "=== what the box does not give ==="
:end-before: "=== a model that is only a function ==="
```

The input $x = (1, -1)$ gives the output $(2.5, -1.5)$, which [step 1](../tutorial/step-1-load-a-network.md) computed by hand. It lies in an exact set and outside the probabilistic box. The box is not sound, which means that some real outputs lie outside it, and nothing tells which. So the box proves no specification. The unsafe region "output 1 $\ge 2.45$" lies entirely above the box, yet the input $(1, -1)$ reaches it. The statement is about inputs drawn at random from the box. An input chosen on purpose, such as a corner of the box, is not covered by it.

n2v keeps this difference in the types. A `ProbabilisticBox` is a type of its own, apart from `Box`, and offers the operations under which its statement still holds, which are its bounds, a membership test, the affine map and the sum. A conversion to a star or a zonotope is refused with `UnsupportedError`, because the result would read as a sound set.

## A model that is only a function

`n2v.conformal_reach` takes the same config and accepts any function from a batch of inputs to a batch of outputs as numpy arrays. Here the tiny network is written as such a function, with its two weight matrices:

```{literalinclude} ../../../examples/tutorial/extended_probabilistic_reachability.py
:language: python
:start-after: "# [callable]"
:end-before: "# [callable-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_probabilistic_reachability/output.txt
:language: text
:class: output
:start-after: "=== a model that is only a function ==="
:end-before: "figure:"
```

The function receives float32 arrays with one row per input, at most `batch_size` rows at a time (100 by default), and returns one row of outputs per input. It computes the same outputs as the PyTorch model, and with the same seed the box is the same as the one from `n2v.reach`. The function could just as well call a model of another framework or a remote service, because the method never looks inside it.

## Recap

- `n2v.reach(model, box, "conformal", config=n2v.ConformalReachConfig(...))` and `n2v.conformal_reach(function, box, config)` return a `ProbabilisticBox`.
- Its statement is that, with confidence $\delta_2$, at least a share $1 - \varepsilon$ of the outputs of inputs drawn uniformly from the box lie in it. `coverage`, `confidence` and `get_guarantee_string()` give it.
- $\varepsilon$ changes the claim, not the box. A high coverage with a high confidence needs many calibration samples.
- The box is not sound. Real outputs can lie outside it, so it never proves a specification. The exact and approximate methods of the main tutorial give sound results.

## Where to go next

- The [How-to Guides](../../how-to/index.md) answer one task each, for example [How to bound a black-box model](../../how-to/probabilistic/bound-a-black-box-model.md) and [How to choose the surrogate and the sample sizes](../../how-to/probabilistic/choose-the-surrogate-and-the-sample-sizes.md).
- The [theory section](../../overview/index.md) explains the methods of n2v. [Probabilistic reachability](../../overview/probabilistic-reachability.md) covers the conformal method, and [What a result means](../../overview/what-a-result-means.md) compares the statements of all results.
- The [example scripts](../../how-to/examples.md) are complete programs on one topic each, among them the conformal method on a model that is only a function and the choice of surrogates.
- The [settings reference](../../reference/settings.md) lists every field of `ConformalReachConfig`, and the glossary defines [coverage](../../reference/glossary.md#coverage), [confidence](../../reference/glossary.md#confidence) and the [probabilistic box](../../reference/glossary.md#probabilistic-box).
- The API entries of [`n2v.reach`](#n2v.reach), [`n2v.conformal_reach`](#n2v.conformal_reach), [`n2v.ConformalReachConfig`](#n2v.ConformalReachConfig) and [`n2v.ProbabilisticBox`](#n2v.ProbabilisticBox).
