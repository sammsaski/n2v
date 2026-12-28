# Probabilistic reachability

This chapter explains how the conformal method of n2v builds a box that holds the outputs of most inputs of a region, and how to read the attached statement of coverage and confidence.

## A different kind of answer

The sound methods of the earlier chapters compute a set $\hat{Y}$ with $f(X) \subseteq \hat{Y}$, so every output of every input of the region lies inside. That needs a rule for every layer, and it can cost too much, because the exact method splits sets and the approximate method can grow too loose to decide anything. Some models offer no layers at all, only a function that maps inputs to outputs.

Probabilistic reachability asks a weaker question that sampling can answer. It asks which box holds the outputs of most inputs of the region, and how sure we can be of that. The answer is a probabilistic box $B$, which n2v returns as a [`ProbabilisticBox`](#n2v.ProbabilisticBox), together with a statement of the form

$$
\Pr_{\text{calibration}}\Big[\ \Pr_{x \sim \mathcal{U}(X)}\big[\, f(x) \in B \,\big] \ \ge\ 1 - \varepsilon \ \Big] \ \ge\ \delta_2 .
$$

Read it from the inside out:

- $x \sim \mathcal{U}(X)$ is an input drawn uniformly at random from the input box $X = [l, u]$. The inner probability is the share of such inputs whose output lies in $B$.
- The statement asks that this share be at least $\delta_1 = 1 - \varepsilon$, the coverage of the box. In this chapter $\varepsilon$ is the miscoverage level, not a perturbation radius.
- The box is built from random samples, so the share is itself random. The outer probability is over the draw of these samples. The share reaches the coverage with probability at least $\delta_2$, the confidence.

The method `get_guarantee_string()` of the box returns the statement as a sentence, for example "With 99.95% confidence, at least 99.00% of outputs are contained in this set". The two percentages are the stored numbers cut off after two decimals. A confidence closer to 1 than a float64 number can tell apart is stored as 1 and printed as 100.00%.

## Conformal inference, step by step

n2v builds the box by conformal inference, a way to turn independent random samples into a statement that needs no assumption on the form of their distribution [3]. The method follows Hashemi et al. [1, 2]. It runs in eight steps. Below, $t$ is the number of training samples, $m$ the number of calibration samples (as in the library, $m$ here counts samples, not outputs), $\ell$ the rank of the threshold, and $k$ indexes the entries of an output.

**1. Training samples.** Draw $t$ inputs uniformly from $X$ and compute their outputs $y^{(1)}, \dots, y^{(t)}$.

**2. Dimension reduction (optional).** For a model with very many outputs, such as an image segmentation network, the surrogate of step 3 can work on the projection of the outputs onto $N$ principal directions. n2v finds them one at a time on the training outputs, removing each direction before it looks for the next. This step runs only when $N$ is smaller than the number of outputs.

**3. Surrogate.** A surrogate is a simple model of where the outputs lie. It gives two things, a prediction $g(y)$ for every output $y$, and a surrogate box $[\underline{s}, \overline{s}]$ that holds every prediction. n2v has two.

The naive surrogate predicts the mean $\bar{y}$ of the training outputs for every output: $g(y) = \bar{y}$, and the surrogate box is the single point $\bar{y}$.

The clipping block surrogate predicts, for each output, a point of the convex hull of the training outputs that is nearest to it in the max norm. It finds the point with one linear program per output:

$$
\min_{z,\ \alpha} \ z \quad \text{subject to} \quad \Big|\, y_k - \sum_{j=1}^{t} \alpha_j\, y^{(j)}_k \Big| \le z \ \text{ for every } k, \qquad \sum_{j=1}^{t} \alpha_j = 1, \qquad \alpha \ge 0 ,
$$

and $g(y) = \sum_j \alpha_j y^{(j)}$. Its surrogate box is the smallest box around the training outputs, $\underline{s}_k = \min_j y^{(j)}_k$ and $\overline{s}_k = \max_j y^{(j)}_k$, which holds the whole hull.

With step 2, the surrogate works on the projected outputs, and its box and its predictions are mapped back to the space of the outputs, the box by interval arithmetic.

**4. Calibration samples.** Draw $m$ more inputs uniformly from $X$, independent of the first, and compute their outputs.

**5. Errors.** For every sample, the error is the gap between the output and its prediction, $q^{(i)} = y^{(i)} - g(y^{(i)})$, always in the full space of the outputs. A training output lies in the hull of the training outputs, so under the clipping block surrogate (without step 2) its error is zero.

**6. Normalization.** Each entry gets a scale $\tau_k$ so that entries of different size count alike:

$$
\tau_k = \max\Big(\tau^*,\ \max_{j} \big|q^{(j)}_k\big|\Big), \qquad \tau^* = \max\Big(10^{-5} \cdot \operatorname{mean}_{j,k} \big|q^{(j)}_k\big|,\ 10^{-10}\Big) .
$$

In n2v the inner maximum runs over the errors of the training and of the calibration samples together, and the mean in $\tau^*$ over the training errors.

**7. Scores and threshold.** Each calibration sample gets a nonconformity score, its largest scaled error:

$$
R_i = \max_k \frac{\big|q^{(i)}_k\big|}{\tau_k}, \qquad i = 1, \dots, m .
$$

The threshold $R_{(\ell)}$ is the $\ell$-th smallest of the $m$ scores. By default $\ell = m - 1$: the second largest score.

**8. The box.** The surrogate box is widened by the threshold in every entry:

$$
B = \big[\, \underline{s} - \tau\, R_{(\ell)},\ \ \overline{s} + \tau\, R_{(\ell)} \,\big] .
$$

An output $y$ whose score is at most the threshold lies in $B$: its prediction $g(y)$ lies in the surrogate box, and each entry of its error is at most $\tau_k R_{(\ell)}$.

### Where the confidence comes from

When the scores are independent draws from one continuous distribution, the share of new outputs whose score is at most the $\ell$-th smallest of the $m$ calibration scores depends on the calibration draw, and over that draw it follows the Beta distribution with parameters $\ell$ and $m + 1 - \ell$ [3]. The confidence is the probability that this share is at least $1 - \varepsilon$:

$$
\delta_2 = 1 - F_{\ell,\, m+1-\ell}(1 - \varepsilon),
$$

where $F_{a,b}$ is the cumulative distribution function of the Beta distribution with parameters $a$ and $b$. This is the confidence that n2v attaches to the box. It depends only on $m$, $\ell$ and $\varepsilon$, not on the model, and it can be computed before any sample is drawn.

:::{warning}
The argument needs the score of a new output and the $m$ calibration scores to be exchangeable, which means drawn and scaled in the same way. In n2v the scales $\tau_k$ of step 6 take their maximum over the calibration errors as well, so no calibration score exceeds 1, while the score of a new output can. The argument therefore does not cover the box exactly as n2v computes it, and the confidence above is the value that n2v attaches to the box, not a proven property of that box. In a measurement on a network with 4 inputs, 32 hidden ReLU neurons, 10 outputs and fixed random weights, with the naive surrogate, $m = 100$ and $\varepsilon = 0.05$ (stated confidence 0.963), in 400 runs with different seeds, the box held at least 95 percent of 40,000 fresh outputs in only 43 percent of the runs. In 60 runs of the same setting with the clipping block surrogate, every box reached the coverage.
:::

```{figure} ../_static/figures/o3_confidence.svg
:alt: Three curves of the confidence against the number of calibration samples on a logarithmic axis, one per miscoverage level. Each rises from near 0 to 1; the curve for the smallest level rises last. A dot marks m = 8000 on the curve for 0.001, at confidence 0.99699.

The confidence $\delta_2$ against the number of calibration samples $m$, with the rank $\ell = m - 1$, for three miscoverage levels. A stronger statement (a smaller $\varepsilon$) needs more samples for the same confidence. The dot marks the defaults of n2v.
```

The static method `compute_parameters` of [`ProbabilisticBox`](#n2v.ProbabilisticBox) answers the reverse question. Given a coverage and a confidence, it returns the smallest $m$ (with $\ell = m - 1$) that reaches both. For a coverage of 0.99 and a confidence of 0.999 it returns $m = 920$.

## A worked example on the tiny network

Take the tiny network of the tutorial on the input box $[-1, 1]^2$. Its exact reachable set, six stars, has output 1 in $[-1.5, 2.5]$ and output 2 in $[-1.5, 2.0]$. Run the conformal method with $m = 1000$ calibration samples, the default $t = m/2 = 500$ training samples, $\ell = 999$, $\varepsilon = 0.01$ and the seed 0:

| | Naive surrogate | Clipping block surrogate |
|---|---|---|
| Surrogate box, output 1 | $\{0.3572\}$ | $[-1.3947, 2.3923]$ |
| Surrogate box, output 2 | $\{0.1828\}$ | $[-1.4859, 1.9453]$ |
| Scales $\tau$ | $(2.0455, 1.7625)$ | $(0.0758, 0.0758)$ |
| Threshold $R_{(\ell)}$ | $0.9909$ | $0.6414$ |
| Box, output 1 | $[-1.6696, 2.3841]$ | $[-1.4433, 2.4410]$ |
| Box, output 2 | $[-1.5636, 1.9292]$ | $[-1.5346, 1.9939]$ |
| Statement | coverage 0.99, confidence 0.9995 | coverage 0.99, confidence 0.9995 |
| Share of 100,000 fresh outputs inside | 0.99748 | 0.99871 |

```{figure} ../_static/figures/o3_conformal_box.svg
:alt: Two panels with output 1 on the horizontal axis and output 2 on the vertical axis. In both, the six exact stars are filled blue and gray dots show sampled outputs. The left panel marks the mean of the training outputs with a cross and draws the probabilistic box of the naive surrogate. The right panel draws the dotted surrogate box of the clipping block and its slightly larger probabilistic box. In both panels the lower right corner of the exact set at output 1 = 2.5 lies outside the box.

The probabilistic boxes of the tiny network for $m = 1000$ and $\varepsilon = 0.01$, over the exact reachable set. In the left panel the naive surrogate is one point, and the widening of step 8 does all the work. In the right panel the clipping block surrogate box already holds most outputs, and the widening is small. In both panels the corner of the exact set at output 1 = 2.5 lies outside the box.
```

Three things show in the example. The surrogate matters, since the clipping block box follows the outputs more closely than the naive one, which is too wide on the left and too narrow on the right. Both boxes leave out real outputs. The input $(1, -1)$ has the output $(2.5, -1.5)$, outside both boxes. And the empirical share of fresh outputs inside each box lies above the coverage of 0.99, as the statement says it does with confidence 0.9995. The figure script `docs/figures/o3_conformal_box.py` also recomputes both boxes from the formulas of the eight steps and checks that they match the boxes that n2v returns.

## The parameters

The conformal method runs through [`n2v.reach`](#n2v.reach) with the method `'conformal'`, or through [`n2v.conformal_reach`](#n2v.conformal_reach). Both take the input region as a [`Box`](#n2v.Box) and the options as a [`ConformalReachConfig`](#n2v.ConformalReachConfig):

| Field | Default | Meaning |
|---|---|---|
| `surrogate` | `'clipping_block'` | The surrogate of step 3, `'clipping_block'` or `'naive'`. |
| `m` | `8000` | The number of calibration samples $m$. |
| `ell` | `None`, which means $m - 1$ | The rank $\ell$ of the threshold, $1 \le \ell \le m$. A larger rank picks a larger score, which gives a wider box and a higher confidence. |
| `epsilon` | `0.001` | The miscoverage level $\varepsilon$, $0 < \varepsilon < 1$. |
| `training_samples` | `None`, which means $m // 2$ | The number of training samples $t$. |
| `pca_components` | `None` | The number of principal directions $N$ of step 2. `None` skips the step. |
| `batch_size` | `100` | The number of inputs per call of the model. |
| `seed` | `None` | Sets the global random state of NumPy before sampling. `None` leaves it as it is. |
| `verbose` | `False` | Writes the steps to the log. |

With the defaults the statement has coverage 0.999 and confidence 0.99699.

The parameters trade the strength of the statement against the cost of the run. The model is evaluated on $t + m$ inputs. Under the clipping block surrogate each calibration sample also costs one linear program over $t$ weights. The [guide on the surrogate and the sample sizes](../how-to/probabilistic/choose-the-surrogate-and-the-sample-sizes.md) shows the trade-offs on example runs.

The model is a PyTorch module or any function that maps a batch of inputs to a batch of outputs, so the method reads no layer of the model. A function receives the inputs as a NumPy array with one flat input per row, in float32 unless the config sets `dtype='float64'`, and returns one output per row. A module receives the rows as a tensor of its own number type. The draws are the numbers of that type nearest to uniform draws from $X$, so one can lie outside $X$ by half the distance between two such numbers. A box that holds fewer than 1024 such numbers along a side is refused, since the draws would then not be close to uniform.

## The Clopper-Pearson bound

The conformal method fixes the coverage and reports the confidence. The method `'clopper_pearson'` fixes the confidence and reports the coverage. It also bounds a yes or no property directly, without an output set, and answers with a counterexample if one of its draws is one.

Let $V$ be the probability that a random input violates a property. Draw $N$ inputs independently and count the $k$ that violate it. The count is binomial, $k \sim \mathrm{Bin}(N, V)$, and inverting its tail gives an upper limit on $V$:

$$
\mathrm{CP}^+(k, N, \beta) = \inf\{\, p : \Pr[\mathrm{Bin}(N, p) \le k] \le \beta \,\}, \qquad \Pr\big[\, V > \mathrm{CP}^+(k, N, \beta) \,\big] \le \beta .
$$

This holds for every model and every input distribution. For $k < N$ the limit is the $1 - \beta$ quantile of the Beta distribution with parameters $k + 1$ and $N - k$, and for $k = 0$ it is $1 - \beta^{1/N}$. The property is certified at the tolerance $\tau$ when the limit is at most $\tau$. With $\beta = 10^{-6}$:

| Draws $N$ | Limit without a violation | Violations allowed at $\tau = 5\%$ |
|---|---|---|
| 300 | 4.50% | 0 |
| 1,000 | 1.37% | 20 |
| 5,000 | 0.28% | 179 |

**A box of outputs.** The same bound certifies a box. One set of draws builds the box, and a second, independent set counts the $k$ of $m$ outputs outside it. This is the statement of a probabilistic box with $\ell = m - k$ and $\varepsilon = \mathrm{CP}^+(k, m, \beta)$, whose confidence is then $1 - \beta$. The result is therefore a [`ProbabilisticBox`](#n2v.ProbabilisticBox) as well. The box is fixed before the draws that certify it, so the warning above does not apply to it.

**A strict and a loose property.** Often a strict check (the transcript is unchanged) sits next to a loose one (its meaning is unchanged), and every loose violation is also a strict one. The difference of the two counts is then binomial too. One sample bounds the loose violation probability and the gap between the two, jointly with confidence $1 - 2\beta$ (`n2v.probabilistic.nested_violation_bounds`). If an audit shows that at most a share $\rho$ of the draws that the loose check forgives are real violations, the true violation probability is at most

$$
\mathrm{CP}^+(k_{\text{loose}}, N, \beta) + \rho\, \mathrm{CP}^+(k_{\text{strict}} - k_{\text{loose}}, N, \beta)
$$

with confidence $1 - 2\beta$ (`n2v.probabilistic.audited_violation_bound`).

The method follows Wooding and Johnson [4]. [How to certify a property from samples](../how-to/probabilistic/certify-a-property-from-samples.md) shows it in code.

## The scenario approach

The scenario approach bounds the risk of a decision that was made from random samples. The method `'scenario'` uses it to certify a box with the same samples that built it, so no draws are held out.

Draw $N$ independent samples and let them determine a decision, here the smallest box around the sampled outputs. The risk $V$ is the probability that a new sample contradicts the decision, here that a new output falls outside the box. The complexity $k$ is the size of the smallest group of samples that leads to the same decision on its own. For $k < N$ let $t$ be the only root in $(0, 1)$ of

$$
\frac{\beta}{N} \sum_{i=k}^{N-1} \binom{i}{k}\, t^{\,i-k} = \binom{N}{k}\, t^{\,N-k} ,
$$

and set $\overline{\varepsilon}(k, N, \beta) = 1 - t$, with $\overline{\varepsilon}(N, N, \beta) = 1$. Then, for every model and every input distribution,

$$
\Pr\big[\, V > \overline{\varepsilon}(k, N, \beta) \,\big] \le \beta .
$$

The decision rule has to satisfy three conditions [5, 6]. The order of the samples does not matter, samples that agree with the decision do not change it, and samples that contradict it do. The bound grows with $k$, so an overestimate of the complexity is still valid.

**A box of outputs.** The smallest box meets the three conditions. Only the samples on its faces matter, at most two per output. n2v counts how many samples are enough to touch every face and returns a [`ProbabilisticBox`](#n2v.ProbabilisticBox) with the coverage $1 - \overline{\varepsilon}(k, N, \beta)$ and the confidence $1 - \beta$. The warning about the conformal box does not apply to it.

**A property.** For a fixed property the decision is the list of the violating samples, and $k$ is their number. The count is then also binomial, so the Clopper-Pearson bound applies too and is a little smaller, as here for $N = 1000$ and $\beta = 10^{-6}$:

| Violations | Scenario approach | Clopper-Pearson |
|---|---|---|
| 0 | 1.648% | 1.372% |
| 5 | 2.893% | 2.516% |
| 16 | 4.863% | 4.357% |

Prefer Clopper-Pearson for a property that was fixed before sampling. If the input distribution has point masses, as with quantized noise, the statement about a property relies on the scenario bound being at least the Clopper-Pearson one. That held in every case we computed, but we know of no general proof. The statement about a box does not need it.

[How to certify a property from samples](../how-to/probabilistic/certify-a-property-from-samples.md#certify-a-box-with-every-draw) shows the method in code.

## What the result is not

- It is not sound. By its statement, a share of up to $\varepsilon$ of the outputs may lie outside the box, and with probability up to $1 - \delta_2$ even more. The warning under [Where the confidence comes from](probabilistic-reachability.md#where-the-confidence-comes-from) says how far the statement holds for the box as n2v computes it. The tiny network shows an output outside the box above.
- It speaks about inputs drawn uniformly from the box $X$, nothing else. It says nothing about inputs from another distribution, such as the data a model meets in use, nor about an input that someone chose on purpose, nor about inputs outside $X$.
- It speaks about the procedure, not about one box. The share of outputs inside a single box either reaches the coverage or misses it. The confidence is the probability, over the samples, that the box n2v returns reaches it. Another seed gives another box.
- It is not a [`Box`](#n2v.Box). A `ProbabilisticBox` offers its bounds, a membership test (with tolerance 0 by default), and two operations, an affine map, which keeps the statement, and a Minkowski sum. A sum with a `Box` keeps the statement. A sum with another probabilistic box holds by the union bound, where the two miscoverage levels add, the confidence is $\delta_2 + \delta_2' - 1$, and the result has no $m$ and no $\ell$ of its own.
- It cannot become a sound set. A conversion to a star or a zonotope is refused with an [`UnsupportedError`](#n2v.UnsupportedError):

```text
UnsupportedError: ProbabilisticBox has no to_star: the result would be a sound set, and a probabilistic box may miss a fraction epsilon of the outputs. To check a specification, give the box itself to verify_specification.
```

- It is not a stage of [`n2v.verify`](#n2v.verify), whose stages are `'falsify'`, `'approx'` and `'exact'`. What a probabilistic box says about a specification is the subject of [What a result means](what-a-result-means.md#probabilistic-results).

## When to use it

- The model is only a function with no layers to walk, for example a model of another framework or a service.
- The network has a layer without a rule for the sound methods, or the exact method grows too large and the approximate method too loose.
- An estimate of the output range is wanted before deciding where to spend a sound run.

Where a property must hold for every input, a probabilistic box is no proof. Use the sound methods ([Reachability, layer by layer](reachability.md)) and read [What a result means](what-a-result-means.md).

n2v has a fourth probabilistic method, `'flow_matching'` ([`n2v.flow_reach`](#n2v.flow_reach)), which calibrates a flow matching model as the conformal method calibrates its surrogate. These pages do not cover it.

## Where to go next

- The extended tutorial [Probabilistic reachability](../getting-started/extended-tutorials/probabilistic-reachability.md) runs the conformal method on the tiny network in code.
- [How to bound a black-box model](../how-to/probabilistic/bound-a-black-box-model.md) and [How to choose the surrogate and the sample sizes](../how-to/probabilistic/choose-the-surrogate-and-the-sample-sizes.md) solve the common tasks.
- [What a result means](what-a-result-means.md) compares the statement of a probabilistic box with a proof.
- The API entries: [`n2v.conformal_reach`](#n2v.conformal_reach), [`n2v.ConformalReachConfig`](#n2v.ConformalReachConfig), [`n2v.ProbabilisticBox`](#n2v.ProbabilisticBox). Terms are defined in the [glossary](../reference/glossary.md).

## References

1. Hashemi et al. "Scaling Data-Driven Probabilistic Robustness Analysis for Semantic Segmentation Neural Networks." NeurIPS 2025.
2. Hashemi et al. "Probabilistic Robustness Analysis in High Dimensional Space: Application to Semantic Segmentation Network." Pre-print.
3. Vovk, V., et al. "Algorithmic Learning in a Random World." Springer, 2005.
4. Wooding, B., and Johnson, T. T. "Roger? Probabilistic Certificates for Safety-Critical ATC Speech Recognition." Transactions on Machine Learning Research, 2026.
5. Campi, M. C., and Garatti, S. "Wait-and-judge scenario optimization." Mathematical Programming 167, 2018.
6. Garatti, S., and Campi, M. C. "Non-convex scenario optimization." Mathematical Programming 209, 2025.
