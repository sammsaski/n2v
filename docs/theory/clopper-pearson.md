# Clopper-Pearson Certificates

Conformal reachability fixes a coverage level and reports the confidence. The Clopper-Pearson method fixes the confidence and reports the coverage. It also certifies a yes/no property directly, without building an output set, which suits models whose output is a label, a transcript or a depth map.

## The bound

Let $V$ be the probability that a random input violates a property. Draw $N$ inputs independently from the input distribution and count the $k$ that violate it. Then $k \sim \mathrm{Bin}(N, V)$, and inverting the binomial tail gives the upper confidence limit

$$
\mathrm{CP}^+(k, N, \beta) = \inf\{\, p : \Pr[\mathrm{Bin}(N, p) \le k] \le \beta \,\},
$$

which satisfies $\Pr[\, V > \mathrm{CP}^+(k, N, \beta) \,] \le \beta$ for **every** model and input distribution. For $k < N$ it is the $1-\beta$ quantile of $\mathrm{Beta}(k+1, N-k)$. For $k = 0$ it is $1 - \beta^{1/N}$, and for $k = N$ it is 1.

A property is *certified* at tolerance $\tau$ when $\mathrm{CP}^+(k, N, \beta) \le \tau$. Otherwise the method abstains, which is not a proof that the property fails.

| $N$ ($\beta = 10^{-6}$) | best certifiable rate ($k = 0$) | violations allowed at $\tau = 5\%$ |
|---|---|---|
| 300 | 4.50% | 0 |
| 1,000 | 1.37% | 20 |
| 5,000 | 0.28% | 179 |

To certify $K$ properties jointly at level $\beta$, use $\beta / K$ for each.

## Relation to the ⟨ε, ℓ, m⟩ guarantee

A reach set certified this way is the conformal guarantee read in the other direction. Let $k$ of $m$ fresh outputs leave a fixed candidate set. With $\ell = m - k$ and $\varepsilon = \mathrm{CP}^+(k, m, \beta)$,

$$
\delta_2 = 1 - \mathrm{betacdf}_{1-\varepsilon}(\ell,\, m + 1 - \ell) = 1 - \beta .
$$

`clopper_pearson_reach` therefore returns the same `ProbabilisticBox` as `conformal_reach`, and everything that accepts one accepts the other.

## Nested specifications

Often a strict check ("the transcript is unchanged") sits next to a looser one ("the meaning is unchanged"), and every loose violation is also a strict one. The difference of the two counts is then binomial as well, so one sample bounds both the loose violation probability and the gap between the two, jointly with confidence $1 - 2\beta$ (`nested_violation_bounds`).

If the loose check itself makes mistakes, and an audit shows that at most a fraction $\rho$ of the draws it forgives are real violations, then the true violation probability is at most

$$
\mathrm{CP}^+(k_{\text{loose}}, N, \beta) + \rho \; \mathrm{CP}^+(k_{\text{strict}} - k_{\text{loose}}, N, \beta)
$$

with confidence $1 - 2\beta$ (`audited_violation_bound`).

## What the guarantee needs

* **Independent draws from the distribution of interest.** The certificate speaks about that distribution, not about the worst case. Use `exact` or `approx` for worst-case guarantees.
* **A property fixed before sampling.** The candidate box in `clopper_pearson_reach` is built from separate training draws for this reason.
* **An outcome that depends on its own draw alone.** Batch normalisation in training mode, or reduced-precision kernels that depend on the batch size, break this. n2v evaluates a few draws again one at a time and raises an error when a decision changes (`check_oracle`).

## Reference

B. Wooding and T. T. Johnson, "Roger? Probabilistic Certificates for Safety-Critical ATC Speech Recognition", *Transactions on Machine Learning Research*, 2026.
