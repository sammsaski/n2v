# What a result means

This chapter states exactly what each answer of n2v promises and what it does not. Read it before you rely on a result.

## The three verdicts

[`n2v.verify`](#n2v.verify) runs its stages in order and stops at the first that decides. Its [`VerifyResult`](#n2v.VerifyResult) carries one of three verdicts:

| Verdict | What n2v established | Which stage answers it |
|---|---|---|
| `SAT` | A counterexample, an input of the region whose output, computed by the model, lies in the unsafe region. The specification is violated. | `'falsify'`, `'exact'` or `'split'` |
| `UNSAT` | No input of the region (more precisely, of the proof box below) has an output in the unsafe region. The specification is proved. | `'approx'`, `'exact'`, `'backward'` or `'split'` |
| `UNKNOWN` | Neither. The field `reason` says why, and `stages` shows what each stage did. | any stage that did not decide |

The search of the `'falsify'` stage answers `SAT` or `UNKNOWN`, never `UNSAT`. The stages `'approx'` and `'backward'` answer `UNSAT` or `UNKNOWN`, never `SAT`. The stages `'exact'` and `'split'` can give all three answers. A `SAT` always comes with a concrete input that the model confirmed, whichever stage found it. An `UNSAT` always comes from reachable sets or, for `'backward'` and `'split'`, from bounds of the output that together cover the whole region.

## What `UNSAT` promises

A reach stage computes sound reachable sets over the input region and tests them against the unsafe region $U$ with linear programs ([From sets to a verdict](from-sets-to-a-verdict.md)). The stage `'backward'` uses sound bounds of the linear functions that describe $U$ in place of the linear programs. The stage `'split'` does the same on each part of the region, and the parts cover the region ([Proofs by splits](proofs-by-splits.md)). Sound means that every output lies inside the sets. If the sets miss $U$, every output misses $U$, and the specification holds.

This argument is the same for both methods. An `UNSAT` of the approximate method is as much a proof as one of the exact method. An over-approximation $\hat{Y} \supseteq Y$ that misses $U$ shows that $Y$ misses $U$. The two methods differ in how often they can prove. On the tiny network with the unsafe region "output 1 $\ge 2.75$", the approximate star reaches 3.0 and cannot prove the specification, while the exact sets end at 2.5 and do.

The docstring of `n2v.verify` states the promise precisely. No input of the proof box has an unsafe output, for the real-valued function that the stored weights define. Each part of that sentence matters.

**The proof box.** The argument `proof_box` sets the box of inputs that the proof covers.

- `'outer'` (the default): each end of the box of the specification is moved to its rounding in the input type of the network, where that rounding lies outside the box. For a float32 network and an upper end 0.1, the end moves to 0.100000001490116..., the float32 number nearest to 0.1. A lower end 0.1 stays, since its rounding lies inside the box. The proof then also covers every input that a comparison in float32 accepts as lying in the box.
- `'as_written'`: the box of the specification, exactly.

For a network whose input is not float32 or float16, the two boxes are the same.

A VNN-LIB file can state its specification over real numbers (the type `real` of version 2.0, and every file of version 1.0). Most decimals, such as 0.1, are no float64 number. n2v then searches with the nearest float64 and proves with the decimal rounded outward, in the box and in the unsafe region, so the proof covers every real number that the file accepts. An input fixed at 0.1 becomes an interval between two neighboring float64 numbers. A specification that holds with no room to spare can come out as `UNKNOWN` for this reason. To have a file read as float64 numbers, declare the variables as `float64`.

**The real-valued function of the stored weights.** The proof is about the network as a mathematical function, with every weight taken as the number it is stored as, and computed without rounding. A framework that runs the network in float32 rounds at every operation, so its outputs can differ from that function by small amounts. The proof does not speak about that difference, which matters only for outputs within rounding distance of the boundary of $U$.

**Floating point inside n2v.** n2v computes the sets in float64 (the record of the run says "run precision float64") and accounts for its own rounding, so that the stored sets hold the exact sets:

- Every set type except the box carries a rounding radius, one number per entry that bounds how far the rounding of the operations behind the set may have moved a point. The bound is proven for IEEE double precision with rounding to nearest. The arithmetic of a box rounds its bounds outward instead.
- The bounds of a star come from linear programs, and an optimum counts only with its proof. It is moved outward to the value that the solver's multipliers prove and then by a safety margin of $10^{-7}(1 + |v|)$ for a value $v$. Where no optimum is proved, or where the cheaper interval estimate is tighter, the bound is the interval estimate. Both are then moved outward by the rounding radius. On the tiny network the largest output 1 of the approximate star is 3.0, and its bounds report 3.0000004, which is $3 + 10^{-7}(1 + 3)$.
- Where one end of the range of a neuron lies within that margin of 0 and the other does not, a linear program cannot tell whether the neuron reaches the other side of 0. The exact rules of ReLU and LeakyReLU then keep one piece instead of splitting it, and give the output of that neuron a band as wide as that end, which holds both cases. Such a piece is wider than the image by at most the width of the band, in that entry. On the tiny network two of the six exact stars carry such a band, of width about $10^{-7}$, and this is why the exact upper bound 2.5 of output 1 is reported as 2.5000001.
- The bounds of the stages `'backward'` and `'split'` include the rounding errors of their own passes. `'split'` solves linear programs where it splits ReLUs, but takes from the solver only multipliers, which give a valid bound whatever their values are.
- Proofs through smooth layers evaluate functions such as `exp`, `tanh` and `erf` with a library, and none of these libraries guarantees a bound on the error. n2v allows more than the largest error that was measured against 140-bit arithmetic. The units here are $2^{-53}$. The rules of the layers use NumPy and SciPy and allow 8 units relative to the value for `exp` in a softmax (measured 1.1) and 16 for `tanh` and `erf` (measured 1.5 and 3.0). The proofs by splits use PyTorch, also on a graphics card, and allow at least 256 units (measured at most 1.5, on one processor and one card). This accuracy is an assumption of every proof through such a layer. The module of each rule states its own allowance.
- The test against $U$ widens $U$ by the rounding radius and rounds its rows outward. `UNSAT` is answered only on a proof. A linear program that the solver does not decide leaves the answer at `UNKNOWN`.

**What `UNSAT` does not cover.** Inputs outside the proof box. Rounding in a floating-point evaluation of the network, as above. And any other network. n2v proves the specification for the network it is given, with every layer kept as it is.

## What `SAT` promises

A `SAT` comes from the search of the `'falsify'` stage ([Falsification](falsification.md)), from the `'split'` stage or from the `'exact'` stage, with a counterexample attached, which holds its input `x`, its output `y`, and the index of the input region it lies in. Before n2v reports it, the input is fed to the model once more, at batch size 1 and in the model's own number type, and the output of that run must be finite and lie in the unsafe region at tolerance 0 (a row with a strict inequality, which a VNN-LIB file can state, must hold strictly). The output `y` is the output of that run.

The argument `counterexample_box` sets where the input must lie:

- `'as_written'` (the default): the point fed to the model lies in the box of the specification. A float32 network with an input fixed at a value that is no float32 number, such as 0.1, then has no counterexample.
- `'input_type'`: the ends of the box are first rounded to the input type of the network, which is how the checker of the VNN-COMP 2026 competition compares them, and `x` is a float64 point whose rounding was fed.

A `SAT` is about the network as it computes, in its number type. An `UNSAT` is about the real-valued function of its weights. The two differ only by rounding, so the difference matters only for outputs within rounding distance of the boundary of $U$.

The exact stage finds its counterexample in its sets ([From sets to a verdict](from-sets-to-a-verdict.md)). A point of an exact set is the output of an input in real arithmetic, which is not enough for a `SAT`: the point goes through the same check as a point that the search finds, and only the output that the model computes counts. On the tiny network, the exact sets meet the unsafe region "output 1 $\ge 2.0$", and `n2v.verify` with `methods=('exact',)` alone answers `SAT` with the input $(1, -1)$, whose output 1 is 2.5. This covers a property in linear form of one network and a run in which every layer ran an exact rule. In all other cases a `SAT` comes from the search or from the `'split'` stage, whose points go through the same check.

## What `UNKNOWN` means

`UNKNOWN` says that n2v established neither a counterexample nor a proof. It says nothing about which of the two is true. The `stages` of the result show which stages ran and what each answered. The usual causes:

- The search found no counterexample, and the approximate sets meet $U$. The meeting may come from the over-approximation alone, as for the threshold 2.75 on the tiny network, where adding the `'exact'` stage proves that specification.
- The search found no counterexample, and the exact sets meet $U$. Then, up to the small margins by which the test widens $U$ and the thin bands described above, an output of the real-valued function lies in $U$. But the model confirmed none of the inputs that the exact stage took from the sets, for example because the sets only touch $U$. For a property that is not in linear form or that is over two networks, the exact stage looks for no input.
- A stage had no rule for a layer of the network and is recorded as `'unsupported'`, with the message of the refusal (see below).
- A solver did not decide a linear program, for which n2v writes a warning to the log, or a set misses $U$ by less than the margins of the test can resolve.

[How to read an `UNKNOWN`](../how-to/verification/read-an-unknown.md) shows the next things to try.

## Exact in real arithmetic

A rule is exact when the sets it returns are the image of the sets it receives in real arithmetic. A run is exact when every layer ran an exact rule. Then the union of its sets is the image of the input set, $Y = f(X)$, in real arithmetic. The stored sets differ from it only by the rounding that their rounding radius bounds and by the thin bands described above.

n2v states for every run whether it was exact, in the field `exact` of the [`ReachResult`](#n2v.ReachResult), and the closing line of the record of the run. On the tiny network the two lines read:

```text
result: 6 Stars, exact
result: 1 Star, over-approximation at 1 of 3 layers
```

n2v never calls a rule exact that is an over-approximation in real arithmetic. If the exact method is asked at a layer whose only rule is an over-approximation, the run is refused, and [`n2v.check_support`](#n2v.check_support) lists such a layer as a gap before any run.

## Probabilistic results

A [`ProbabilisticBox`](#n2v.ProbabilisticBox) from the conformal method ([Probabilistic reachability](probabilistic-reachability.md)) carries a different statement:

$$
\Pr_{\text{calibration}}\Big[\ \Pr_{x \sim \mathcal{U}(X)}\big[\, f(x) \in B \,\big] \ \ge\ 1 - \varepsilon \ \Big] \ \ge\ \delta_2 ,
$$

with the coverage $1 - \varepsilon$ and the confidence $\delta_2$ stored on the box. The section [Where the confidence comes from](probabilistic-reachability.md#where-the-confidence-comes-from) derives it. It is no proof about every input. If such a box misses the unsafe region, the conclusion is the same statement, carried over to the specification. With confidence $\delta_2$, at least a share $1 - \varepsilon$ of the outputs of inputs drawn uniformly from $X$ are safe. It says nothing about the remaining share, about inputs drawn another way, or about a particular input. A comparison of a probabilistic box with an unsafe region uses the same verdict words as the sound methods, and an `UNSAT` there means this statement and no more. A probabilistic box cannot be turned into a sound set, and n2v refuses the conversion.

## What is experimental

Hexatope and octatope sets take their bounds from the same certified linear programs as a star (the bounds of the star of the set). Their method `optimize_linear` also offers the solver `'mcf'`, a minimum-cost flow on the graph of the set's constraints. It is experimental and not certified. Its value can lie inside the exact range or beyond it, and the solve can fail to end. No proof takes a bound from it.

## What n2v refuses instead of guessing

Where n2v has no rule for what is asked, it raises an [`UnsupportedError`](#n2v.UnsupportedError) whose message names the operation and, where one exists, the way around it. It does not fall back to another method without saying so. The cases a user meets most:

- A layer has no rule for the method and the set type of the run, or the exact method is asked at a layer whose only rule is an over-approximation. The run stops before its first layer. For the tiny network with a Sigmoid layer in place of the ReLU:

```text
UnsupportedError: The exact method has no rule for 1 layer of this network on a Star: Sigmoid_2. The rule of each is an over-approximation. To accept it there, pass layer_methods={'Sigmoid_2': 'approx'}, or layer_methods={'Sigmoid': 'approx'} to accept it at every Sigmoid layer
```

- Inside `n2v.verify`, the call goes on after such a refusal. The stage is recorded as `'unsupported'` with this message, and the next stage runs.
- A probabilistic box is refused as a star or a zonotope.
- The search refuses a model whose number type is not float64, float32 or float16.

n2v also drops a set during a run only with a proof that the set has no point, so an empty result says that the input set has none. The [troubleshooting page](../reference/troubleshooting.md) lists the messages with their fixes.

## Where to go next

- [From sets to a verdict](from-sets-to-a-verdict.md) and [Falsification](falsification.md) explain how the verdicts are reached.
- [How to verify a specification](../how-to/verification/verify-a-specification.md) and [How to read an `UNKNOWN`](../how-to/verification/read-an-unknown.md) show the verdicts in code.
- The API entries: [`n2v.verify`](#n2v.verify), [`n2v.VerifyResult`](#n2v.VerifyResult), [`n2v.ReachResult`](#n2v.ReachResult), [`n2v.UnsupportedError`](#n2v.UnsupportedError). Terms are defined in the [glossary](../reference/glossary.md).
