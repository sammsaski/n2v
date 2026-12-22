# KAN Verification

This page explains how n2v bounds Kolmogorov-Arnold networks. For usage see
{doc}`/user-guide/kan`. The method family is from Wooding and Johnson, *Formal
Verification of Kolmogorov-Arnold Networks* (ICLR 2027).

## The layer

A KAN layer with $P$ inputs and $Q$ outputs computes

$$y_q = \sum_{p=1}^{P} \varphi_{q,p}(x_p), \qquad
\varphi_{q,p}(x) = w_{q,p}\,\mathrm{silu}(x) + \sum_i c_{q,p,i}\, B_{i,k}(x),$$

where $B_{i,k}$ are the B-splines of order $k$ on a grid of $G$ cells extended by
$k$ knots on each side. Three facts shape the analysis.

**There are $QP$ nonlinearities, not $Q$.** Relaxing each one separately costs a
factor of $P$ over an MLP layer.

**They share their inputs.** The $Q$ edges that leave input $p$ read the same scalar
$x_p$ and change piece at the same knots. Splitting $x_p$ at the knots resolves all
of them together, so the number of cells is at most $\prod_p (\text{pieces of } x_p)$,
whatever $Q$ is.

**The sum is linear**, so aggregation is an exact affine map.

## Certified edge bounds

On each knot cell the spline is one polynomial, whose coefficients n2v obtains by
differentiating the spline repeatedly. All methods need, for some slope $s$, numbers
$\ell, u$ with $s x + \ell \le \varphi(x) \le s x + u$ on an interval.

Sample each piece at $x_0 < \dots < x_m$ with step $\delta$, and let $M_2$ bound
$|\varphi''|$ on it. Between two samples, a $C^2$ function differs from its chord by at
most $M_2 \delta^2 / 8$, and an affine function takes its extremes at the ends. Hence

$$\min_i \big(\varphi(x_i) - s x_i\big) - \tfrac{M_2\delta^2}{8}
\;\le\; \varphi(x) - s x \;\le\;
\max_i \big(\varphi(x_i) - s x_i\big) + \tfrac{M_2\delta^2}{8}.$$

Subtracting $s x$ does not change the second derivative, so **one table of samples is
valid for every slope**. That is what lets $\alpha$-CROWN optimise slopes by gradient
ascent with every iterate certified. For a spline of order 1 without base branch
$M_2 = 0$: the bound is exact and needs no special case. $M_2$ follows from the
polynomial coefficients and
$|\mathrm{silu}''(x)| \le \max(2, |x|) / (4\cosh^2(x/2))$.

This differs from the paper, which uses a first-order Lipschitz margin. The
second-order margin is smaller for the same number of samples.

## Star sets

For a star $\{c + V\alpha : C\alpha \le d\}$ and one cell, each edge becomes
$\varphi_{q,p}(x_p) = s_{q,p} x_p + \delta_{q,p}$ with
$\delta_{q,p} \in [\ell_{q,p}, u_{q,p}]$.

- **Exact.** If all edges are affine on the cell, $\ell = u$ and the image is one
  affine map. The union over all cells is the exact image of the layer.
- **Split and relax** (`kan_split=True`). Split at the knots, then add one predicate
  variable per relaxed edge.
- **One star** (`kan_split=False`). As before, over the whole range of $x_p$.

With `kan_tighten`, the range $\varphi_{q,p}(x_p) \in [\underline\varphi, \overline\varphi]$
is added as two more constraints per edge. Without it, the variables of one output
appear only through their sum, so one variable per output is just as tight.

Zonotopes use the chord slope and one new generator per output, boxes the sum of the
edge ranges.

## CROWN bounds

Backward substitution replaces each edge by its lower or upper line, depending on the
sign of its coefficient. The last KAN layer is treated through the combined edges
$\sum_q C_{k,q}\varphi_{q,p}$, which keeps the correlation between outputs that a
specification row $C_k$ compares.

$\alpha$-CROWN optimises the slopes. $\beta$-CROWN adds branch and bound: input
coordinates are split at the knot nearest to the middle, and for networks with more
inputs hidden nodes are split too, entering the bound through a multiplier
$\beta \ge 0$ that is sound at any value.

## Exact MILP

For a piecewise-affine KAN, each input coordinate gets a binary $z_{p,c}$ and a copy
$x_{p,c}$ per cell $c = [a_c, b_c]$:

$$\sum_c z_{p,c} = 1, \quad \sum_c x_{p,c} = x_p, \quad
a_c z_{p,c} \le x_{p,c} \le b_c z_{p,c}, \quad
\varphi_{q,p}(x_p) = \sum_c \big(s_c x_{p,c} + t_c z_{p,c}\big).$$

The formulation has no big-M constants. All $Q$ edges leaving $p$ share its binaries.
Only the solver's dual bound, reduced by a tolerance, is used as a proof.

## Numerical assumptions

Networks are verified as the float64 function that their stored parameters define.
Bounds are padded for rounding. LP optima that decide how an edge is relaxed are
widened slightly, and a star is dropped only if it is proved to be empty.
