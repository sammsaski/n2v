# Step 3: Exact and approximate

This step computes the reach set of the same input set as step 2 with the approximate method, compares the two methods, sets the method of a single layer, and shows what n2v does at a layer that has no exact rule.

What you will learn:

- What the approximate method returns, and why its set is larger than the exact one.
- How to set the method of one layer with `layer_methods`, and how `n2v.check_support` shows the rule of every layer before a run.
- What happens when a layer has no exact rule, and how to accept an approximation at that layer only.

## Run the step

```bash
python examples/tutorial/step_3_exact_and_approximate.py
```

The two figures go to an `outputs/` folder beside the script, or to the folder given with `--save-dir DIR`.

## The approximate method

The input set is the box $[-1, 1]^2$ of step 2, built with `n2v.Star.from_bounds`. This time the method is `"approx"`.

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:start-after: "# [approx]"
:end-before: "# [approx-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_3_exact_and_approximate/output.txt
:language: text
:class: output
:start-after: "== The approximate method =="
:end-before: "== Exact and approximate =="
```

The record differs from step 2 at the ReLU layer. It ran `relu_star_approx`, and one star left it instead of six. The closing line says that the result is an over-approximation and counts the layers that ran an approximate rule, here one of three.

The difference comes from how the two ReLU rules treat an unstable neuron. A ReLU neuron is unstable on a set when its input $h$ can be both negative and positive there. Its input range $[l, u]$ then has $l < 0 < u$, and the neuron is neither always inactive nor always active. The exact rule of step 2 splits a star at every unstable neuron. The approximate ReLU rule, which is the rule we selected by choosing `method="approx"`, never splits a star. For each unstable neuron it replaces the output $\max(0, h)$ by a new predicate variable $z$ with three constraints,

$$z \ge 0, \qquad z \ge h, \qquad z \le \frac{u\,(h - l)}{u - l}.$$

```{figure} ../../_generated/tutorial/step_3_exact_and_approximate/step_3_relaxation.svg
:alt: The graph of the ReLU as a thick blue line that is flat at 0 up to the input 0 and rises with slope 1 after it. An orange triangle with the corners (-1.5, 0), (0, 0) and (1.5, 1.5) contains the line. At the input 0.5 a dotted line joins the value 0.5 on the blue line to the value 1 on the upper edge of the triangle.
:width: 75%

The triangle relaxation of one ReLU neuron, here the first hidden neuron, whose input ranges over $[-1.5, 1.5]$ on the input set. The three constraints bound the orange triangle, which contains the graph of the ReLU (blue) together with points that the ReLU never produces. At $h = 0.5$ the ReLU gives 0.5, and the triangle allows every value up to 1.
```

The three constraints form a triangle that contains the graph of the ReLU on $[l, u]$. The star therefore holds every true output of the layer, and it also holds points that no input produces, which is the over-approximation. All three hidden neurons are unstable on the input set, so the star gains three predicate variables, for five in all, and nine constraints, for thirteen in all, as the last printed line shows.

```{note}
By default the rule takes the range $[l, u]$ of each unstable neuron from a cheap interval estimate. The options `relax_method` and `relax_factor` of [`n2v.ReachConfig`](#n2v.ReachConfig) compute the range by linear programs for a share of the unstable neurons, which makes their triangles smaller at the cost of the linear programs. This is the relaxed reachability of Tran et al. (2021), and [How to read an `UNKNOWN`](../../how-to/verification/read-an-unknown.md) shows it in use.
```

## Exact and approximate compared

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:start-after: "# [compare]"
:end-before: "# [compare-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_3_exact_and_approximate/output.txt
:language: text
:class: output
:start-after: "== Exact and approximate =="
:end-before: "== One layer approximate =="
```

`show` is a helper of the script that prints the number of stars of a result and the two ranges of `bounds()`, to three decimals.

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:pyobject: show
```

```{figure} ../../_generated/tutorial/step_3_exact_and_approximate/step_3_exact_and_approx.svg
:alt: A large orange polygon that holds the blue exact sets of step 2 and extends beyond them, most of all to the right, up to output 1 equal to 3.

The approximate star (orange), with the six exact stars of step 2 (blue) drawn on top. The approximate star holds all of them, and it is convex, so it also covers the gaps of their union.
```

The approximate star holds the six exact stars. An approximate result is sound, which means that a property it proves holds for every input. The star also holds outputs that no input produces. Its output dimension 1 reaches 3.0, while the exact stars, and the network at the corner $(1, -1)$, stop at 2.5.

You can trace the 3.0 by hand, with the triangle of the figure above. At $x = (1, -1)$ the first hidden neuron receives $h_1 = 0.5$ and outputs 0.5. Its input range on the input set is $[-1.5, 1.5]$, so the triangle allows any $z_1$ up to $1.5\,(0.5 + 1.5) / 3 = 1$. With the third neuron at the top of its range, $z_3 = h_3 = 2$, and the second neuron at $z_2 = 0$, output dimension 1 is $z_1 - z_2 + z_3$, which reaches $1 + 2 = 3$ instead of $0.5 + 2 = 2.5$. [Reachability, layer by layer](../../overview/reachability.md) works through this example in full.

The difference matters for a proof. The property "output dimension 1 stays below 2.75" holds on the input set, since the largest value is 2.5, but the approximate star reaches 3.0 and cannot prove it. [Step 4](step-4-verify-a-specification.md) verifies specifications, and [How to read an `UNKNOWN`](../../how-to/verification/read-an-unknown.md) takes up this case.

In return, the approximate method is cheap. One star goes into the ReLU layer and one comes out. The exact rule can double the number of stars at each unstable neuron, and on a large network the exact method can produce more stars than a run can finish.

## A method per layer

The method passed to `n2v.reach` is the method of every layer. The `layer_methods` field of an [`n2v.ReachConfig`](#n2v.ReachConfig) names the layers that differ. A key is either a layer reference, for one layer, or a layer type, for every layer of that type. A value is `'exact'` or `'approx'`.

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:start-after: "# [layer-methods]"
:end-before: "# [layer-methods-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_3_exact_and_approximate/output.txt
:language: text
:class: output
:start-after: "== One layer approximate =="
:end-before: "== One layer exact =="
```

The first line of the record shows the per-layer methods. On this network the ReLU layer is the only layer whose rules differ, so this run gives the same star as the approximate method. The method of the `ReachConfig` and the method passed to `n2v.reach` must agree, and `n2v.reach` refuses a config whose method differs.

The other way round is the approximate method with an exact ReLU layer.

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:start-after: "# [layer-methods-exact]"
:end-before: "# [layer-methods-exact-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_3_exact_and_approximate/output.txt
:language: text
:class: output
:start-after: "== One layer exact =="
:end-before: "== What check_support reports =="
```

This run asked for the approximate method, yet the closing line says the result is exact. The rule of a `Linear` layer on a star is exact under both methods, so every layer ran an exact rule. The closing line states what ran, not what was asked.

The keys of `layer_methods` follow three rules.

- A layer reference wins over a layer type.
- A layer type that the network does not have is accepted and does nothing, so one mapping can serve several networks.
- A layer reference that the network does not have is refused, with the list of its layers.

## Checking the rules before a run

The [`n2v.check_support`](#n2v.check_support) of step 1 takes `layer_methods` as well, so it shows the rule of every layer for a mixed choice without a run.

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:start-after: "# [check-support]"
:end-before: "# [check-support-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_3_exact_and_approximate/output.txt
:language: text
:class: output
:start-after: "== What check_support reports =="
:end-before: "== A network with a Tanh layer =="
```

The first line of each report says whether every layer has a rule. Then each layer is listed with its reference, the method asked for it and the name of its rule. [How to check support before a run](../../how-to/reachability/check-support-before-a-run.md) covers the report in full.

## A layer without an exact rule

Append a `Tanh` layer to the tiny network.

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:start-after: "# [tanh-model]"
:end-before: "# [tanh-model-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_3_exact_and_approximate/output.txt
:language: text
:class: output
:start-after: "== A network with a Tanh layer =="
:end-before: "== The exact method is refused =="
```

The function $\tanh$ is smooth, not piecewise linear. Its image of a star has curved edges, which no star can describe exactly, so n2v has only an approximate rule for `Tanh` on a star. Ask for the exact method anyway.

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:start-after: "# [refusal]"
:end-before: "# [refusal-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_3_exact_and_approximate/output.txt
:language: text
:class: output
:start-after: "== The exact method is refused =="
:end-before: "== The gap before a run =="
```

n2v refuses the run with an [`n2v.UnsupportedError`](#n2v.UnsupportedError) before the first layer, so an approximation never enters a result unannounced. The message names every layer without an exact rule and gives the two ways to accept the approximation, either for that one layer by its reference or for every layer of its type. `n2v.check_support` shows the same gap without a run.

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:start-after: "# [gap]"
:end-before: "# [gap-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_3_exact_and_approximate/output.txt
:language: text
:class: output
:start-after: "== The gap before a run =="
:end-before: "== The approximation accepted at the Tanh layer =="
```

Accept the approximation at the `Tanh` layer and keep the exact method everywhere else. The key here is the layer type, and the layer reference in `{"Tanh_4": "approx"}` does the same on this network.

```{literalinclude} ../../../examples/tutorial/step_3_exact_and_approximate.py
:language: python
:start-after: "# [accept]"
:end-before: "# [accept-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/step_3_exact_and_approximate/output.txt
:language: text
:class: output
:start-after: "== The approximation accepted at the Tanh layer =="
:end-before: "figures:"
```

The ReLU layer still ran its exact rule and split the star into six, and the `Tanh` layer approximated each of the six. The closing line reports an over-approximation at one of the four layers.

Compare the two runs. Because $\tanh$ is increasing, the true ranges of the two output dimensions are $\tanh$ of the ranges of step 2, which gives $[\tanh(-1.5), \tanh(2.5)] = [-0.905, 0.987]$ and $[\tanh(-1.5), \tanh(2.0)] = [-0.905, 0.964]$. The run with the exact ReLU rule meets them to three decimals, and the approximate method everywhere gives wider ranges.

## The options of a reach run

`n2v.reach` takes its options as an [`n2v.ReachConfig`](#n2v.ReachConfig). The table lists the ones that matter most, and [Settings](../../reference/settings.md) lists them all.

| Option | Values | What it does |
|---|---|---|
| `method` | `'exact'` or `'approx'` | The method of every layer that `layer_methods` does not name. |
| `layer_methods` | a dict from a layer reference or a layer type to a method | The method of single layers. |
| `relax_method`, `relax_factor` | `'standard'`, `'area'`, `'range'` or `'bound'`, with a share in $(0, 1]$ | How the approximate ReLU rule bounds the unstable neurons, by an interval estimate or by linear programs for a share of them. |
| `smooth_method` | `'standard'` or `'band'` | How the approximate star rules enclose smooth functions. `'band'` keeps what ties the outputs of attention, softmax, normalization and smooth activations to the input. |
| `parallel`, `n_workers` | `True` or `False`, with a number of processes | Runs the exact ReLU rule on several processes. |
| `lp_solver` | the name of an LP solver | The solver of the linear programs of the run. |

## When to choose which

- Choose the exact method when you need the reachable set itself or the tightest bounds, and the network has few unstable neurons on the input set. The number of stars can double at each of them.
- Choose the approximate method as the first attempt, and for networks where the exact method produces too many stars. Its result is sound, so what it proves holds. Where it cannot prove a property, the property may still hold.
- Choose a method per layer to keep the exact rule where it exists and is affordable, and to accept an approximation only at the layers that need one, such as a `Tanh` or `Sigmoid` layer.
- Run `n2v.check_support` before a long run to see every gap at once.

[How to choose a set type and a method](../../how-to/reachability/choose-a-set-type-and-a-method.md) and [How to accept an approximation at one layer](../../how-to/reachability/accept-an-approximation-at-one-layer.md) go further.

## Recap

- `n2v.reach(model, input_set, "approx")` returns one star that holds the reachable set. The closing line of the record says that it is an over-approximation and at how many layers.
- The approximate ReLU rule puts a triangle around every unstable neuron and never splits a star.
- `n2v.ReachConfig(method=..., layer_methods={...})` sets the method of single layers, by layer reference or by layer type.
- `n2v.check_support` lists the rule of every layer for a method, without a run.
- The exact method runs only when every layer has an exact rule. Where a layer has only an approximate rule, the run is refused, and the message gives the `layer_methods` entry that accepts the approximation.

## Next

[Step 4: Verify a specification](step-4-verify-a-specification.md) leaves the tiny network for a trained classifier and verifies a specification on it.

Related pages:

- [Reachability, layer by layer](../../overview/reachability.md) explains the exact and the approximate ReLU rule, and the rules of other activations.
- [From sets to a verdict](../../overview/from-sets-to-a-verdict.md) explains what an exact and an approximate set can prove.
- In the glossary: [exact method](../../reference/glossary.md#exact-method), [approximate method](../../reference/glossary.md#approximate-method), [over-approximation](../../reference/glossary.md#over-approximation), [rule](../../reference/glossary.md#rule).

## References

- Tran, H.D., et al. "Robustness Verification of Semantic Segmentation Neural Networks Using Relaxed Reachability." *CAV 2021*.
