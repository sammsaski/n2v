# The Scenario Approach

The scenario approach bounds the risk of a decision that was made from random samples. n2v uses it to certify a reach set with the samples that built it, and to certify a property around one input region.

## The bound

Draw $N$ independent samples and let them determine a decision, such as the smallest box around the sampled outputs. The *risk* $V$ is the probability that a new sample contradicts the decision: here, that a new output falls outside the box. The *complexity* $k$ is the size of the smallest group of samples that leads to the same decision on its own.

For $k < N$ let $t$ be the only root in $(0, 1)$ of

$$
\frac{\beta}{N} \sum_{i=k}^{N-1} \binom{i}{k} t^{\,i-k} = \binom{N}{k} t^{\,N-k},
$$

and set $\overline{\varepsilon}(k, N, \beta) = 1 - t$, with $\overline{\varepsilon}(N, N, \beta) = 1$. Then for every model and input distribution

$$
\Pr[\, V > \overline{\varepsilon}(k, N, \beta) \,] \le \beta .
$$

The decision rule must satisfy three conditions: the order of the samples does not matter, samples that agree with the decision do not change it, and samples that contradict it do. No convexity or non-degeneracy is needed. The bound grows with $k$, so an overestimate of the complexity is still valid.

## Reach sets

The smallest box around all $N$ outputs meets the three conditions. Only the samples on its faces matter, so $k$ is at most $2d$ for $d$ outputs. `scenario_reach` counts how many samples are enough to touch every face and returns a `ProbabilisticBox` with coverage $1 - \overline{\varepsilon}(k, N, \beta)$ and confidence $1 - \beta$.

No draws are held out. In `benchmarks/scenario/run.py` this gives a higher certified coverage than splitting the same budget between fitting and certification, for 2 to 50 outputs. The box itself cannot be widened to gain coverage. When a wider box is acceptable, `clopper_pearson` with a `margin` certifies more, most clearly with many outputs, where $k$ is large.

## Properties at one input

For a fixed property the decision is the list of violating samples found so far, and $k$ is the violation count. `scenario_verify` returns the same certificate as `clopper_pearson_verify`. The count is then also binomial, so the {doc}`Clopper-Pearson bound <clopper-pearson>` applies and is a little smaller:

| violations ($N = 1000$, $\beta = 10^{-6}$) | scenario | Clopper-Pearson |
|---|---|---|
| 0 | 1.648% | 1.372% |
| 5 | 2.893% | 2.516% |
| 16 | 4.863% | 4.357% |

Prefer Clopper-Pearson for a property that was fixed before sampling. If the input distribution has point masses, as with quantised noise, the guarantee for a property relies on the scenario bound being at least the Clopper-Pearson one. That holds in every case we have computed, but we know of no general proof. The guarantee for reach sets does not need it.

## References

* M. C. Campi and S. Garatti, "Wait-and-judge scenario optimization", *Mathematical Programming* 167, 2018.
* S. Garatti and M. C. Campi, "Non-convex scenario optimization", *Mathematical Programming* 209, 2025.
