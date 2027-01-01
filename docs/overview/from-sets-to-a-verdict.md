# From sets to a verdict

Reachable sets decide a specification by one test, whether they meet the unsafe region. This chapter explains the test, what each outcome proves for exact and for approximate sets, and the order in which `n2v.verify` runs its stages.

## The question

A specification states an input region $X$ and an unsafe region $U$ of outputs (see [Specifications](specifications.md)). It holds when no input of $X$ has an unsafe output:

$$
Y \cap U = \emptyset, \qquad Y = f(X).
$$

Reachability does not return $Y$ itself but a list of sets $\hat{Y}$ whose union holds $Y$: the reachable set for the exact method, an over-approximation $\hat{Y} \supseteq Y$ for the approximate method (see [Reachability, layer by layer](reachability.md)). The verdict has to be drawn from $\hat{Y}$.

## Testing a set against the unsafe region

Take the unsafe region $U = \{\, y : Gy \le g \,\}$, a set of half-spaces, and one star $\Theta = \{\, c + V\alpha : C\alpha \le d,\ l_\alpha \le \alpha \le u_\alpha \,\}$. A point $c + V\alpha$ of the star lies in $U$ when $G(c + V\alpha) \le g$, so

$$
\Theta \cap U = \{\, c + V\alpha \ :\ C\alpha \le d,\ (GV)\,\alpha \le g - Gc,\ l_\alpha \le \alpha \le u_\alpha \,\}.
$$

This is a star again, with the rows of $U$ added to its constraints. It is empty exactly when no $\alpha$ satisfies all the constraints, which a linear program decides as a feasibility problem with no objective. n2v first looks at each added row alone over the box $l_\alpha \le \alpha \le u_\alpha$. A row that no point of the box satisfies proves the intersection empty without a linear program. Otherwise the linear program decides.

The sets of a run are tested one by one, and the unsafe region is missed when every set misses it. For one row the test reads simply. The unsafe region "output 1 is at least $c$" is $-y_1 \le -c$, so $G = (-1,\ 0)$ and $g = -c$, and a set misses it exactly when the largest output 1 over the set is below $c$.

An unsafe region can also be a union of several polytopes, each given by its own half-spaces. Then every set must miss every polytope. It can be an intersection of such unions as well, and then one union that every set misses is enough. Where there is none, n2v multiplies the intersection out into one union of polytopes and tests each. When that union would have more than 20,000 polytopes, the specification is left unproved. The shapes of a specification are described in [Specifications](specifications.md).

## What a miss proves

Both methods return sets that hold every output: $\hat{Y} \supseteq Y$. If $\hat{Y}$ misses $U$, then so does $Y$:

$$
\hat{Y} \cap U = \emptyset \quad\Longrightarrow\quad Y \cap U = \emptyset .
$$

The property holds for every input of $X$, and the verdict is `UNSAT`. This is the same for exact and approximate sets. It is why a sound over-approximation can prove a specification. A proof found with the approximate method is as much a proof as one found with the exact method.

## What a hit means

If $\hat{Y}$ meets $U$, the two methods differ.

With approximate sets, nothing is established. $\hat{Y}$ can hold points that no input reaches, and the common points with $U$ may all be such points. The specification may hold or fail. The verdict is `UNKNOWN`.

With exact sets, the union of the sets is $Y$ in real arithmetic, so a common point with $U$ is the output of some input of $X$: a violating input exists in theory. n2v reports `SAT` only together with a counterexample, a concrete input whose output the model itself, run on that input, places in $U$. The exact stage looks for one in its sets. The exact rules keep the variables of the input star as the first variables of every output star, so a point of an output set names the input that is mapped to it. For each set that meets $U$, a linear program finds the point that lies farthest inside $U$, and the model is run on its input. If the model confirms it, the verdict is `SAT`. Otherwise it stays `UNKNOWN`, for example when the sets only touch $U$ and the rounding of the model decides. The exact stage does this for a property in linear form of one network. For the other kinds of properties, a counterexample comes only from the falsification stage (see [Falsification](falsification.md)).

| | The sets miss $U$ | The sets meet $U$ |
|---|---|---|
| Approximate sets | `UNSAT`: the specification holds | `UNKNOWN`: nothing is established |
| Exact sets | `UNSAT`: the specification holds | `SAT` when the model confirms an input taken from the sets, otherwise `UNKNOWN`: a violating input exists in real arithmetic, and the model confirmed none |

## The stages of n2v.verify

[`n2v.verify`](#n2v.verify) verifies a specification by running stages, by default `methods=('falsify', 'split', 'backward', 'approx')`, in order up to the first that decides:

- `'falsify'` searches the input region for a counterexample and answers `SAT`, with the counterexample, or `UNKNOWN`.
- `'approx'` and `'exact'` compute reachable sets with that method, test them against the unsafe region as above, and answer `UNSAT` or `UNKNOWN`. The exact stage can also answer `SAT`, with the counterexample. They start from a star built from the box of each input region. How this box treats floating-point numbers is described in [What a result means](what-a-result-means.md).
- `'backward'` is for transformers. It bounds each linear function of the property by a pass from the output back to the input, over the same box, and answers `UNSAT` when the bounds rule out the unsafe region, otherwise `UNKNOWN`. It needs no linear program. [Reachability, layer by layer](reachability.md) describes the set it uses.
- `'split'` cuts the input box, or the two phases of a ReLU, into parts and bounds each part, until every part is proved or holds a counterexample. It answers `SAT`, `UNSAT` or, when its time is over, `UNKNOWN`. It takes most networks without attention layers, and also properties with products of inputs and outputs. [Proofs by splits](proofs-by-splits.md) explains it and names the layers.

A [`FalsifyConfig`](#n2v.FalsifyConfig) or a [`ReachConfig`](#n2v.ReachConfig) in place of a name runs that stage with its options. With `methods`, only the named stages run. The exact method runs only when it is asked for.

A specification can have several input regions. The stages `'backward'`, `'approx'` and `'exact'` prove them one by one, and a region that one stage proves stays proved, so the later stages work only on the regions left open. The answer is `UNSAT` when every region is proved. A stage that has no rule for a layer of the network is recorded with the outcome `unsupported` and the message of the refusal, and the next stage runs.

The answer is a [`VerifyResult`](#n2v.VerifyResult): the verdict, the counterexample of a `SAT`, a one-line reason, the time of the call, and one record per stage that ran (its method, outcome, time and a note).

The order follows the cost and the kind of answer of each stage:

1. The search comes first. When the specification fails, no proof can succeed, and the search can end the run with a counterexample. When it finds nothing, it uses its whole budget.
2. Splits come next. They bound only what the property asks for, first on the whole box and then on smaller and smaller parts. They decide many specifications of small networks within seconds, and give up after 20 seconds unless the call has a `timeout`.
3. The backward pass follows. It is one pass per linear function of the property, and it is the stage for transformers, which `'split'` does not take.
4. The approximate method has a rule for the most kinds of layers, so it takes many networks that the two stages before it refuse. It returns one set per input set, so its cost grows with the size of the network.
5. The exact method comes last, when it is named. In real arithmetic its sets are the reachable set, so on a network where every layer has an exact rule it proves every specification that holds. But its number of sets can grow exponentially with the number of neurons that change sign.

The rule of a convolution takes an image star. For a network that has a convolution or a pooling layer, the star of a reach stage is therefore an `ImageStar`. `n2v.verify` reads the shape of the image from the network, which is the input size given as `n2v.NeuralNetwork(model, input_size=...)` or the declaration of an ONNX file. The extended tutorial [A convolutional network](../getting-started/extended-tutorials/convolutional-network.md) verifies a convolutional classifier this way.

## Running example: three thresholds

On the tiny network with the input box $[-1, 1]^2$, take the property "no input has output 1 of at least $c$", whose unsafe region is $U_c = \{\, y : -y_1 \le -c \,\}$. The previous chapter found that output 1 reaches 2.5 on the exact sets and 3.0 on the approximate star. Three thresholds give three different answers:

| $c$ | Approximate star (output 1 up to 3.0) | Exact sets (output 1 up to 2.5) | `methods=('falsify', 'approx')` | Default stages |
|---|---|---|---|---|
| 3.5 | misses $U_c$ | miss $U_c$ | `UNSAT`, proved by `approx` | `UNSAT`, proved by `split` |
| 2.75 | meets $U_c$ | miss $U_c$ | `UNKNOWN` | `UNSAT`, proved by `split` |
| 2.0 | meets $U_c$ | meet $U_c$ | `SAT`, found by `falsify` | `SAT`, found by `falsify` |

```{figure} ../_static/figures/o2_thresholds.svg
:alt: Three panels of the output plane, one per threshold 3.5, 2.75 and 2.0. Each shows the approximate star in orange, the exact output sets in blue on top of it, and the unsafe region right of a red vertical line at output 1 equal to the threshold. At 3.5 both kinds of sets stay left of the line; at 2.75 only the approximate star crosses it; at 2.0 both cross it, and a red dot marks the output of the counterexample.
:width: 100%

The unsafe region $y_1 \ge c$ (red) against the approximate star (orange) and the exact output sets (blue) of the tiny network. At $c = 3.5$ both miss it. At $c = 2.75$ only the approximate star meets it. At $c = 2.0$ both meet it, and the red dot is the output $(2.150, -1.302)$ of the counterexample that the search found.
```

- $c = 3.5$: the approximate star misses the unsafe region, so the `approx` stage proves the specification. With the default stages `split` comes first and proves it as well.
- $c = 2.75$: the approximate star meets the unsafe region only through points that no input reaches, so the `approx` stage answers `UNKNOWN`. With `methods=('falsify', 'approx')` so does `n2v.verify`, and its reason reads: `no method decided. falsify: no counterexample in 1 of 1 regions, approx: 1 of 1 regions not proved`. The default stages prove the specification by splits. The exact method proves it too, since the six exact stars miss the region.
- $c = 2.0$: the exact sets meet the unsafe region, so the specification fails. The `falsify` stage finds the input $x \approx (0.858, -0.868)$ with output $y \approx (2.150, -1.302)$, checks it on the model, and the answer is `SAT`. With `methods="exact"` alone the answer is `SAT` as well: the exact sets lie farthest inside the unsafe region at output 1 equal to 2.5, the output of the corner $(1, -1)$.

## Where to go next

- [Falsification](falsification.md): how the search finds and checks a counterexample.
- [What a result means](what-a-result-means.md): what each verdict promises, including the treatment of floating point.
- [Tutorial step 4](../getting-started/tutorial/step-4-verify-a-specification.md): all three verdicts on an image classifier.
- [How to verify a specification](../how-to/verification/verify-a-specification.md) and [How to read an `UNKNOWN`](../how-to/verification/read-an-unknown.md).
- [Glossary](../reference/glossary.md#verdict): verdict, stage, unsafe region and the other terms of this chapter.
