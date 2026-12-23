# Set representations

A verifier reasons about all inputs of a region at once by storing a set of points and mapping it through the network. This chapter defines the set types of n2v and shows, for each, what an affine map does to it, how its bounds are read, and how it is cut by a half-space.

## What a set type has to do

Three operations carry most of the work:

- **Map through an affine layer**: from a set $S$, compute $\{\, W x + b : x \in S \,\}$.
- **Bounds**: the smallest and the largest value of every entry over the set.
- **Cut by a half-space**: keep the points with $G x \le g$. This decides whether output sets meet the unsafe region, and it splits a set at a ReLU neuron.

The set types differ in how exactly and how cheaply they do these. The rules for activations and other nonlinear layers are the subject of [Reachability, layer by layer](reachability.md).

## Box

A box is given by a lower and an upper end,

$$B = [l, u] = \{\, x : l \le x \le u \,\}.$$

Its bounds are $l$ and $u$. The image of a box under an affine map is in general not a box. The image of a square is a parallelogram. n2v returns the smallest box around the image,

$$l'_i = b_i + \sum_j \min(W_{ij} l_j,\, W_{ij} u_j), \qquad u'_i = b_i + \sum_j \max(W_{ij} l_j,\, W_{ij} u_j),$$

so an affine layer on a box is approximate. An activation that is monotone in each entry, such as ReLU, Sigmoid or Tanh, maps a box exactly to the box of the images of its ends. A box cut by a half-space is in general not a box, and [`n2v.Box`](#n2v.Box) offers no such cut.

## Zonotope

A zonotope is a center $c$ plus a combination of generators $V = (v_1, \dots, v_p)$ with coefficients between $-1$ and $1$:

$$Z = \{\, c + V \xi : \xi \in [-1, 1]^p \,\}.$$

It is the image of a cube under an affine map, a polytope that is symmetric about its center. A box is a zonotope with $c = (l + u)/2$ and one generator per entry, $V = \operatorname{diag}\big((u - l)/2\big)$.

An affine map keeps the form exactly:

$$W (c + V \xi) + b = (W c + b) + (W V)\, \xi .$$

The bounds have a closed form, with no optimization:

$$c_i - \sum_j |V_{ij}| \;\le\; x_i \;\le\; c_i + \sum_j |V_{ij}| .$$

A zonotope cut by a half-space loses its symmetry and is in general not a zonotope, and [`n2v.Zono`](#n2v.Zono) offers no cut. Every zonotope is a star with the box $[-1, 1]^p$ on its variables and no other constraint (`Zono.to_star`).

## Star

A star adds linear constraints to the coefficients:

$$\Theta = \{\, c + V \alpha \;:\; C \alpha \le d,\;\; l_\alpha \le \alpha \le u_\alpha \,\}.$$

Here $c$ is the center, the columns of the basis $V$ are the generators, $\alpha \in \mathbb{R}^p$ are the predicate variables, and the predicate is the system $C \alpha \le d$ together with the box $[l_\alpha, u_\alpha]$ on the variables. Every point of the star is $c + V\alpha$ for one $\alpha$ that satisfies the predicate. A bounded star is a polytope, and every polytope can be written as a star. [`n2v.Star.from_bounds`](#n2v.Star.from_bounds) writes a box as a star with $c = (l + u)/2$, $V = \operatorname{diag}\big((u - l)/2\big)$ and $\alpha \in [-1, 1]^n$. An entry whose two ends are equal gets no predicate variable.

**Affine map.** As for a zonotope, the center and the basis are mapped and the predicate stays as it is, so the result is $(W c + b) + (W V)\alpha$ under the same predicate. The map is exact.

**Bounds.** The bounds of entry $i$ are the optimal values of two linear programs over the predicate:

$$l_i = \min_{\alpha} \; c_i + V_{i:}\, \alpha, \qquad u_i = \max_{\alpha} \; c_i + V_{i:}\, \alpha, \qquad \text{subject to } C\alpha \le d,\; l_\alpha \le \alpha \le u_\alpha,$$

where $V_{i:}$ is row $i$ of $V$. That is two linear programs per entry. A cheaper estimate, with no linear program, uses the box on the variables only and ignores the rows $C \alpha \le d$:

$$\tilde{l}_i = c_i + \sum_j \min(V_{ij}\, l_{\alpha,j},\; V_{ij}\, u_{\alpha,j}), \qquad \tilde{u}_i = c_i + \sum_j \max(V_{ij}\, l_{\alpha,j},\; V_{ij}\, u_{\alpha,j}).$$

It is never tighter than the linear programs and is wider wherever a row cuts the box. In n2v, `bounds()` solves the linear programs and `estimate_bounds()` computes the estimate. The bounds that n2v reports are moved outward by a tiny margin, so that every point of the set lies inside them. [What a result means](what-a-result-means.md) says why.

**Cut by a half-space.** The points of the star with $G x \le g$ are those whose variables satisfy $G (c + V\alpha) \le g$, so the cut adds rows to the predicate:

$$\Theta \cap \{\, x : G x \le g \,\} = \{\, c + V\alpha \;:\; C\alpha \le d,\;\; (G V)\, \alpha \le g - G c,\;\; l_\alpha \le \alpha \le u_\alpha \,\}.$$

The cut is exact, and the result is again a star. Whether it is empty is a linear program as well, which asks whether any $\alpha$ satisfies all the rows. This is how a star is checked against the unsafe region, as [From sets to a verdict](from-sets-to-a-verdict.md) explains. In n2v the cut is `Star.intersect_half_space` and the test is `Star.is_empty`.

### A worked example

Take the tiny network of these chapters and its input box $[-1, 1]^2$. As a star the box has $c = 0$, $V = I$ and $\alpha \in [-1, 1]^2$, so the input is $x = \alpha$. The first layer maps it to the inputs $z = W_1 x$ of the three hidden neurons, a star with $c = 0$ and $V = W_1$,

$$z = W_1 \alpha = \begin{pmatrix} \alpha_1 + 0.5\,\alpha_2 \\ -0.5\,\alpha_1 + \alpha_2 \\ \alpha_1 - \alpha_2 \end{pmatrix}, \qquad \alpha \in [-1, 1]^2 .$$

With no rows beyond the box, the linear programs and the estimate agree, with $z_1, z_2 \in [-1.5, 1.5]$ and $z_3 \in [-2, 2]$. These ranges are also the closed-form bounds of the zonotope with the same center and generators.

Next, keep only the inputs for which neuron 3 is active, $z_3 \ge 0$, written as the half-space $-z_3 \le 0$. Here $G = (0, 0, -1)$ and $g = 0$, so the added row is $(G V)\alpha \le g - Gc$, that is $-\alpha_1 + \alpha_2 \le 0$. The linear programs then give

$$z_1 \in [-1.5, 1.5], \qquad z_2 \in [-1.5, 0.5], \qquad z_3 \in [0, 2],$$

while the estimate, which ignores the added row, still gives $[-1.5, 1.5]$ for $z_2$ and $[-2, 2]$ for $z_3$. This is the step that the exact method of n2v takes for each neuron that can be on either side, one cut for the active side and one for the inactive side ([Reachability, layer by layer](reachability.md)).

```{figure} ../_static/figures/o1_set_types.svg
:alt: A blue triangle, an orange parallelogram that contains it, and a dashed orange rectangle that contains it.
:width: 80%

The values $(z_1, z_2)$ of the worked example over the inputs of the box with $z_3 \ge 0$, a triangle (blue). A star holds it exactly, since the cut is one more row of its predicate. A zonotope is symmetric about its center, so no zonotope equals the triangle. The one drawn (orange) is the image of the whole box, which holds it. The box of the triangle's bounds (dashed) holds it as well.
```

### Image stars and image zonotopes

An image star is a star whose points are images. Its center and generators are arrays of shape (height, width, channels), and a point is

$$x[h, w, k] = c[h, w, k] + \sum_{j=1}^{p} \alpha_j \, v_j[h, w, k]$$

under a predicate as for a star. A convolution, average pooling or zero padding acts on the center and on every generator image directly, so the set keeps its image layout through those layers. A convolution adds its bias to the center only. [`n2v.ImageStar.from_bounds`](#n2v.ImageStar.from_bounds) builds an image star from two images of lower and upper ends, with one predicate variable per pixel whose two ends differ. An image zonotope ([`n2v.ImageZono`](#n2v.ImageZono)) is the image form of a zonotope in the same way. When a network flattens an image, the set becomes a flat star or zonotope.

## Hexatope and octatope

A hexatope and an octatope have the form of a star, a center and generators under a predicate on the variables,

$$\{\, c + V \alpha \;:\; C \alpha \le d \,\},$$

but every row of the predicate has a fixed form. Below, $d_r$ is the right-hand side of row $r$.

- **Hexatope** ([`n2v.Hexatope`](#n2v.Hexatope)): every row is a difference constraint, $\alpha_i - \alpha_j \le d_r$, or a bound of one variable, $\alpha_i \le d_r$ or $-\alpha_i \le d_r$.
- **Octatope** ([`n2v.Octatope`](#n2v.Octatope)): every row is $a_i \alpha_i + a_j \alpha_j \le d_r$ with $a_i, a_j \in \{-1, 0, 1\}$, that is, a bound of one variable, a difference, or a sum, with unit coefficients on at most two variables.

So every zonotope is a hexatope whose rows are the bounds $-1 \le \alpha_i \le 1$, every hexatope is an octatope, and every octatope is a star (`to_star`). Both sit between the zonotope, which allows no row beyond the box, and the star, which allows any row. `from_bounds` builds both from a box, with every variable in $[-1, 1]$.

An affine map acts on $c$ and $V$ and keeps the rows, so it is exact. The bounds are those of the star of the set, from linear programs. `estimate_bounds()` gives bounds without them that can be wider. A cut by a half-space whose row, written over the variables, has the allowed form adds that row and is exact. Any other cut gives a larger hexatope or octatope that holds the cut set, computed by linear programs.

Difference rows can be drawn as the edges of a graph, and the rows of an octatope become difference rows when each variable is split in two. So a linear objective over either set type can also be optimized as a minimum-cost flow problem instead of a general linear program. n2v offers that solver as an experimental option, `optimize_linear(objective, solver='mcf')`. Its values are not certified, and no proof in n2v takes a bound from it. The bounds of both set types come from linear programs.

## The probabilistic box

A [`n2v.ProbabilisticBox`](#n2v.ProbabilisticBox) is a box of outputs together with a statement about it. The output of a random input of the region lies in the box with probability at least the coverage, and this holds with probability at least the confidence over the draw of the samples the box was built from. It is not a sound set and not a `Box`: a fraction of the outputs may lie outside it. It offers its bounds, a membership test, the affine map, which keeps its statement, and the sum with a box or with another probabilistic box, whose statement [Probabilistic reachability](probabilistic-reachability.md) gives. It refuses a conversion to a star or a zonotope, since those would read as sound sets. The chapter [Probabilistic reachability](probabilistic-reachability.md) explains how it is computed and what its statement means.

## Comparison

| Set type | Points | Affine map | Bounds | Cut by a half-space | Rule for a ReLU layer |
|---|---|---|---|---|---|
| Box | $l \le x \le u$ | approximate, the box around the image | read off | not offered | exact |
| Zonotope | $c + V\xi$, $\xi \in [-1, 1]^p$ | exact | closed form | not offered | approximate |
| Star | $c + V\alpha$, $C\alpha \le d$, box on $\alpha$ | exact | two linear programs per entry | exact | exact or approximate |
| Image star | a star whose points are images | exact | two linear programs per entry | exact | exact or approximate |
| Image zonotope | a zonotope whose points are images | exact | closed form | not offered | approximate |
| Hexatope | $c + V\alpha$, difference rows on $\alpha$ | exact | linear programs | exact for a difference row, otherwise larger | approximate |
| Octatope | $c + V\alpha$, unit rows on two variables | exact | linear programs | exact for a unit row, otherwise larger | approximate |
| Probabilistic box | a box with coverage and confidence | a box around the image, same statement | read off | not offered | none, as it is computed from samples |

For the sound set types, the last column is what [`n2v.check_support`](#n2v.check_support) reports for a ReLU layer. The [layer support table](../reference/layer-support.md) gives the same for every layer type.

## Where to go next

- [Reachability, layer by layer](reachability.md): the rules that map these sets through ReLU and the other nonlinear layers.
- [How to build an input set](../how-to/networks-and-specifications/build-an-input-set.md) and [How to choose a set type and a method](../how-to/reachability/choose-a-set-type-and-a-method.md).
- [Step 2 of the tutorial](../getting-started/tutorial/step-2-reachable-sets.md): a star mapped through the tiny network.
- Glossary: [box](../reference/glossary.md#box), [zonotope](../reference/glossary.md#zonotope), [star](../reference/glossary.md#star), [predicate variable](../reference/glossary.md#predicate-variable), [linear program](../reference/glossary.md#linear-program), [over-approximation](../reference/glossary.md#over-approximation).
