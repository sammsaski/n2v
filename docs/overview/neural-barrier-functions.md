# Neural barrier functions

A barrier function $h$ separates the states that a controlled system can reach from the unsafe ones. When $h$ is a neural network, its conditions have to be proved for every state of a region. This chapter explains how [`n2v.cbf.verify_cbf`](#n2v.cbf.verify_cbf) does that. The guide [How to verify a neural barrier function](../how-to/verification/verify-a-neural-barrier-function.md) shows how to use it.

## Conditions

Let $\dot x = f(x) + g(x)u$ on a box $X$, let $h$ be a scalar network, and let $\mathcal C = \{x \in X : h(x) \ge 0\}$. With $\varepsilon$ = `band`, n2v checks

1. $h \ge 0$ on the initial set and $h < 0$ on the unsafe set;
2. $\dot h(x) + \alpha(h(x)) \ge 0$ for all $x \in X$ with $h(x) \ge -\varepsilon$, or, for `alpha=None`, $\dot h(x) \ge 0$ for all $x$ with $-\varepsilon \le h(x) \le 0$;
3. $h < 0$ on the faces of $X$.

Here $\dot h = \nabla h \cdot (f + g\pi)$ for a controller $\pi$, and $\dot h = \sup_{u \in U} \nabla h \cdot (f + g u)$ without one.

## Why they imply safety

Take the closed loop. A solution from the initial set starts in $\mathcal C$. By condition 3 it cannot reach a face of $X$ while $h \ge 0$. Suppose $h$ became negative. Then on some interval $h$ would fall from $0$ to a value above $-\varepsilon$. Along the solution $h$ is Lipschitz, so it has a derivative almost everywhere. On that interval condition 2 gives $\dot h \ge 0$, or $\dot h \ge -\alpha(h) \ge 0$ as $\alpha(h) \le 0$ for $h \le 0$. With an $\alpha$ that is positive at 0 this step fails, so `verify_cbf` refuses it. Then $h$ cannot have decreased, a contradiction. So the solution stays in $\mathcal C$, which does not meet the unsafe set.

The argument needs the condition on a neighbourhood below zero, not on $\{h = 0\}$ alone. In return it needs no assumption that $\nabla h \ne 0$ on the boundary.

If $h$ has kinks, the solution may run along one, where $\nabla h$ does not exist. The chain rule then holds for some element of Clarke's generalised gradient, the convex hull of the limits of nearby gradients. $\dot h$ is linear in the gradient for a fixed vector field, and n2v bounds it over all those limits, so the argument still holds. Without a controller, the best input may differ between the two sides of a kink, and the input for one side can lead to the other. n2v therefore asks for one input that satisfies the condition for all limits at once, also for a kink on the edge of a box.

## Bounds

Everything is bounded over boxes, which are split until the condition is decided.

**Value and gradient together.** One forward pass carries an interval for the activations and an interval matrix $[J]$ for their derivatives. After every layer the activations are intersected with the mean-value form $h(c) + [J](x - c)$, whose error shrinks quadratically with the box. For KAN layers the derivative of each edge is bounded like the edge itself, from samples of $\varphi'$ and a bound on $\varphi'''$.

**Derivative along the flow.** Multiplying $[J]$ by the vector field treats the components of the gradient as independent. At a kink they jump together, and the product stays too loose however small the box is. n2v therefore splits the vector field into its midpoint $\bar F$ and a remainder, and propagates $J \bar F$ through the network as one quantity, in affine arithmetic: each unit whose kink lies in the box contributes one symbol $e_i \in [-1, 1]$, shared by all later uses of that unit. In a KAN layer of order 1, the edges leaving an input share the symbol. The remainder is multiplied by $[J]$ and vanishes with the box.

**The condition as a whole.** The bounds above treat the gradient and the vector field separately, and their error shrinks only linearly with the box. With `bounds='crown'`, the default, n2v bounds the whole left-hand side of the derivative condition by one linear function of $x$, as bound-propagation verifiers do for the output of a network:

1. *Vector field.* Interval forward differentiation of the user's NumPy function gives $F(x) = F(c) + A(x - c) + e$ with $|e| = O(r^2)$ for a box of radius $r$.
2. *Barrier and its derivative.* A CROWN backward pass runs through $h$ and through $J(x)F(c)$ together. The derivative along $F(c)$ passes an activation $\sigma$ as $s = \sigma'(y)\,t$, a product of two quantities that are both bounded linearly, by McCormick planes and by lines around $\sigma'$. This is the symbolic derivative propagation of Hu et al. (2024). The slopes of all lines are free. `slope_steps` optimises them, as in alpha-CROWN.
3. *Constraint.* The condition is only required where $h(x) \ge -\varepsilon$. With a linear upper bound $\bar h$ of $h$, every $\beta \ge 0$ gives the valid bound

   $$\min_{x} \; \ell(x) - \beta\,(\bar h(x) + \varepsilon),$$

   where $\ell$ is the linear lower bound from steps 1 and 2. This is how beta-CROWN handles split constraints. The bound is concave and piecewise linear in the single multiplier $\beta$, so n2v tries every breakpoint and takes the exact maximum.

For smooth barriers and dynamics, the remaining error is quadratic in $r$, so boxes can stay larger. The boxes that remain are split along the state whose products with the gradient are most uncertain. If the dynamics use a function without a derivative rule, such as `abs`, n2v falls back to the separate bounds.

**Best input.** $\sup_u v \cdot u$ is convex and piecewise linear in $v = \nabla h \cdot g$, so its minimum over an interval is at an end point or at zero. n2v also tries the input that is best at the centre of the box, which keeps the correlation between drift and input, and uses the better bound.

**Counterexamples.** Candidate states are evaluated with ordinary automatic differentiation, and only a state that violates the condition there is reported.

## Related work

- H. Hu, Y. Yang, T. Wei, C. Liu. Verification of neural control barrier functions with symbolic derivative bounds propagation. CoRL 2024.
- N. Vertovec, F. B. Mathiesen, T. Badings, L. Laurenti, A. Abate. Scalable verification of neural control barrier functions using linear bound propagation. L4DC 2026.
- H. Zhang, J. Wu, Y. Vorobeychik, A. Clark. Exact verification of ReLU neural control barrier functions. NeurIPS 2023.
- S. Wang et al. Beta-CROWN: Efficient bound propagation with per-neuron split constraints for neural network robustness verification. NeurIPS 2021.
