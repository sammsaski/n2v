# Reachability, layer by layer

The reachable set of a network is computed one layer at a time. This chapter shows how a star passes through each kind of layer, exactly and approximately, and works the steps through on the tiny network of the tutorial.

## The question

A network $f = f_L \circ \dots \circ f_1$ and an input region $X$ are given. The reachable set $Y = f(X)$ holds every output of every input of $X$. Most networks are too large for $Y$ to be written down in one step, but each layer is simple. Write $X_0 = X$ and

$$
X_k = f_k(X_{k-1}), \qquad k = 1, \dots, L,
$$

so that $X_L = Y$. A rule maps a set through one layer. An exact rule returns sets whose union is the image $f_k(X_{k-1})$. An approximate rule returns sets that hold the image and may hold more. Two facts make this work:

- The image of a union is the union of the images, so a rule can treat each set of a list on its own. The result of a layer is a list of sets.
- A larger input set has a larger image. If $A \subseteq B$ then $f_k(A) \subseteq f_k(B)$. So when every rule returns sets that hold its image, the sets after the last layer hold $Y$. This is what makes an approximate result an over-approximation $\hat{Y} \supseteq Y$ and not a guess.

The sets below are stars, the set type of the exact method. Other set types have rules of their own, summarized further down (see [Set representations](set-representations.md) for the types):

$$
\Theta = \{\, c + V\alpha \ :\ C\alpha \le d,\ l_\alpha \le \alpha \le u_\alpha \,\},
$$

with center $c$, basis $V$ and predicate variables $\alpha$. Row $i$ of the basis is written $V_i$, so entry $i$ of a point of the star is $c_i + V_i \alpha$.

In n2v, [`n2v.reach`](#n2v.reach) walks the layers of the network in order and applies one rule per layer. The record of the run names the rule of every layer and counts the sets that went in and came out ([tutorial step 2](../getting-started/tutorial/step-2-reachable-sets.md) reads it line by line).

## Affine layers

A fully connected layer computes $x \mapsto Wx + b$. Applied to a point of the star,

$$
W(c + V\alpha) + b = (Wc + b) + (WV)\,\alpha .
$$

The image is again a star, with center $Wc + b$, basis $WV$, and the same predicate variables with the same constraints. No linear program is solved and nothing is lost, so the rule is exact. Its name in n2v is `linear_star_exact`.

The same holds for every layer that is an affine map, such as a convolution, average pooling, a BatchNorm layer in evaluation mode, flattening and padding. On an image star (a star that keeps the height, width and channels of an image), a convolution maps the center image with its bias and every generator image without it, over the same predicate variables. Each of these layers has its own exact rule, for example `conv2d_star_exact`, `avgpool2d_star_exact` and `batchnorm_star_exact`. n2v does not merge a BatchNorm layer into the layer before it.

Whether an affine map is exact depends on the set type. A zonotope maps like a star. The image of a box under an affine map is in general not a box, so the rule of a box returns the smallest box around the image and is an approximate rule (`linear_box_approx`).

## ReLU, exactly

A ReLU layer computes $h_i = \max(0, z_i)$ for every neuron $i$, where $z_i = c_i + V_i\alpha$ is the input of the neuron on the star. ReLU is linear on each side of 0, so the exact rule only has to find out on which side each neuron is.

The range $[l_i, u_i]$ of $z_i$ over the star comes from two linear programs:

$$
l_i = \min_{\alpha} \{\, c_i + V_i\alpha \ :\ C\alpha \le d,\ l_\alpha \le \alpha \le u_\alpha \,\}, \qquad u_i = \max_{\alpha} \{\, \dots \,\}.
$$

Three cases follow.

- $u_i \le 0$: the neuron is inactive on the whole star, $h_i = 0$. Entry $i$ of the center and row $i$ of the basis are set to zero.
- $l_i \ge 0$: the neuron is active on the whole star, $h_i = z_i$. Nothing changes.
- $l_i < 0 < u_i$: the neuron crosses 0. The star is split in two stars, one for each side:

$$
\Theta^{-} = \{\, c' + V'\alpha \ :\ C\alpha \le d,\ V_i\alpha \le -c_i,\ l_\alpha \le \alpha \le u_\alpha \,\},
$$

$$
\Theta^{+} = \{\, c + V\alpha \ :\ C\alpha \le d,\ -V_i\alpha \le c_i,\ l_\alpha \le \alpha \le u_\alpha \,\}.
$$

$\Theta^{-}$ holds the points with $z_i \le 0$, and its center $c'$ and basis $V'$ are $c$ and $V$ with entry $i$ set to zero. $\Theta^{+}$ holds the points with $z_i \ge 0$ and keeps the entry. Each piece is a star with one more constraint, and the union of the two pieces is the image of $\Theta$ in this neuron.

The neurons of a layer are treated one after the other, each on every piece that the earlier neurons left. A piece is split only when the range of the neuron over that piece crosses 0, and then both halves hold points. A piece on which the neuron keeps one sign is not split, so no empty piece is made.

The number of pieces is why the exact method can be slow. A layer with $k$ neurons that cross 0 can turn one star into as many as $2^k$ stars, and the stars of one layer are the input sets of the next. The bound is often far from reached, because a neuron that crosses 0 on the whole set can keep one sign on a piece. The tiny network below gives 6 pieces where the bound is $2^3 = 8$.

The rule saves linear programs where it can. Before it solves any, it takes the interval estimate of each $z_i$: the range over the box $l_\alpha \le \alpha \le u_\alpha$ alone, which ignores the rows $C\alpha \le d$, costs no linear program and holds the true range. A neuron whose estimate lies on one side of 0 is decided by it. Only a neuron whose estimate crosses 0 gets the two linear programs, on each piece. The option `bounds_prepass` of [`ReachConfig`](#n2v.ReachConfig) (`'interval'` or `'zonotope'`) bounds the input of every ReLU and LeakyReLU layer in a pass before the run, and the star rules of these layers solve no linear program for a neuron whose side these bounds decide.

:::{note}
"Exact" means exact in real arithmetic. The union of the returned stars is the image of the input set. How n2v treats the rounding of floating-point numbers is described in [What a result means](what-a-result-means.md).
:::

## ReLU, approximately

The approximate rule keeps one star and replaces the split by a relaxation (Tran et al., 2019). A neuron with $u_i \le 0$ or $l_i \ge 0$ is handled as in the exact rule. A neuron that crosses 0 gets a new predicate variable $\alpha_{p+1}$ (the star had $p$ variables), which becomes entry $i$ of the output, with three constraints:

$$
\alpha_{p+1} \ge 0, \qquad \alpha_{p+1} \ge c_i + V_i\alpha, \qquad \alpha_{p+1} \le \frac{u_i}{u_i - l_i}\,\bigl(c_i + V_i\alpha - l_i\bigr),
$$

and the bounds $0 \le \alpha_{p+1} \le u_i$. In the plane of one neuron, with input $z$ and output $h$, the three constraints are the triangle with corners $(l_i, 0)$, $(0, 0)$ and $(u_i, u_i)$. It is the smallest convex set that holds the graph of ReLU over $[l_i, u_i]$, but it holds more than the graph. Above an input $z$ between $l_i$ and $u_i$, any $h$ from $\max(0, z)$ up to the upper side is allowed. The gap is largest at $z = 0$, where it is $-u_i l_i / (u_i - l_i)$.

```{figure} ../_static/figures/o2_relu_neuron.svg
:alt: Two panels for one ReLU neuron with input range from -1.5 to 1.5. Left, the exact rule: the graph of ReLU in two pieces, flat at 0 for inputs up to 0 and rising with slope 1 after. Right, the approximate rule: the triangle with corners (-1.5, 0), (0, 0) and (1.5, 1.5) around the same graph, with the outputs that the triangle allows at input 0.5 marked from 0.5 to 1.0.
:width: 100%

One ReLU neuron whose input ranges over $[l, u] = [-1.5, 1.5]$, as neuron 1 of the tiny network does. The exact rule (left) splits the set at $z = 0$ into a piece where $h = 0$ and a piece where $h = z$. The approximate rule (right) keeps one set and allows every point of the triangle. At $z = 0.5$ the output may be anything from 0.5 to 1.0, where ReLU gives 0.5.
```

The approximate rule never splits, so one star comes in and one star goes out, and its cost grows with the size of the network, not exponentially. The price is the area of the triangles. The output star holds points that no input reaches, and they add up over the neurons and layers.

By default the ends $l_i$ and $u_i$ of each triangle are the interval estimate, and the rule solves no linear program. The options `relax_method` and `relax_factor` of [`ReachConfig`](#n2v.ReachConfig) compute the ranges by linear programs for a share of the neurons that cross 0, which gives them smaller triangles at the cost of those programs.

## Smooth layers and products of two sets

A softmax, a normalization, a smooth activation and a product of two computed sets have no exact rule. By default the star rule of a softmax and of a matrix product of two sets returns the interval of each entry, over new variables, so the result no longer knows how its entries depend on the input. With `smooth_method='band'` in [`ReachConfig`](#n2v.ReachConfig), these layers return the affine map around the middle of the input ranges plus one new variable per entry, which covers the rest. The rest is of second order in the width of the input set. For a small input set, the output of a transformer layer is then close to that of its linearization, and the run solves no linear program. An entry passes an end of its interval by at most a tenth of the width of the interval.

How much this gains depends on the network and on the size of the input set. On one small random transformer layer, the band gave about 0.3 times the output width of the default for small input sets, and between 0.8 and 1.1 times for large ones. On small random networks of linear layers and one activation, with linear programs for the final bounds, it gave 0.8 to 1.0 times the width with Tanh and Sigmoid, and 1.0 to 1.2 times with GELU, where the default's rows follow the graph more closely. Where the result matters, run both.

A star stores one column for each of its variables, and every one of these layers adds variables, so the memory of a run grows with the depth of the network. `n2v.sets.ImplicitStar` holds the same kind of set without the columns. It records the steps of the network and computes a bound by a pass from the output back to the input. Each bound includes the rounding errors of that pass. For a product of two sets it also uses the variables that both factors share, which gives smaller rests than the star's rule. Its input set is a box:

```python
import numpy as np
import torch
from torch import nn

import n2v
from n2v.sets import ImplicitStar

torch.manual_seed(0)
network = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.LayerNorm(16), nn.Linear(16, 3)).eval()
box = ImplicitStar.from_box(np.full(4, -0.1), np.full(4, 0.1))

(output,) = n2v.reach(network, box, "approx")
low, high = output.bounds()

C = np.array([[1, -1, 0], [1, 0, -1]])    # y0 - y1 and y0 - y2
low, high = output.function_bounds(C)     # bounds of C y, one per row of C
```

An implicit star has no constraints. So there is no linear program, and a ReLU returns two parallel lines in place of the triangle. [`n2v.verify`](#n2v.verify) uses it for the method `'backward'`, which bounds each linear function of the property by such a pass. It has rules for the layers of a transformer and for those of a convolutional network: convolution, pooling, batch normalization, padding and nearest upsampling. `n2v.check_support` with `set_type=ImplicitStar` tells whether a network can be run.

## ReLU on the other set types

Each set type has its own rule for ReLU. The rule names below are those that `n2v.check_support` reports.

| Set type | Rule | What it does |
|---|---|---|
| Star, ImageStar | `relu_star_exact` | splits at every neuron that crosses 0, as above |
| Star, ImageStar | `relu_star_approx` | the triangle with a new predicate variable, as above |
| Zono, ImageZono | `relu_zono_approx` | keeps the zonotope, where a crossing entry becomes $s\,z + \mu$ with slope $s = u_i/(u_i - l_i)$, plus a new generator of size $\mu = -u_i l_i / (2(u_i - l_i))$ |
| Box | `relu_box_exact` | clips both bounds at 0, which is the exact image of a box |
| Hexatope, Octatope | `relu_hexatope_approx`, `relu_octatope_approx` | splits at every crossing neuron too, but a cut of such a set by $z_i \ge 0$ or $z_i \le 0$ is in general replaced by a larger set of the same type, so the rule is approximate |

## Other activations

**LeakyReLU** with negative slope $\gamma$ computes $h = z$ for $z \ge 0$ and $h = \gamma z$ for $z < 0$. The exact rule splits a star as for ReLU, and on the piece $z_i \le 0$ it multiplies entry $i$ by $\gamma$ instead of setting it to zero. The approximate rule adds a new variable $\alpha_{p+1}$ for each neuron that crosses 0. For $\gamma \le 1$ its constraints are

$$
\alpha_{p+1} \ge \gamma z_i, \qquad \alpha_{p+1} \ge z_i, \qquad \alpha_{p+1} \le \gamma l_i + \frac{u_i - \gamma l_i}{u_i - l_i}\,(z_i - l_i),
$$

with $z_i = c_i + V_i\alpha$: the triangle under the line from $(l_i, \gamma l_i)$ to $(u_i, u_i)$. For $\gamma > 1$ the function is concave and the sides of the constraints are exchanged. This rule takes the range $[l_i, u_i]$ from linear programs.

**Sigmoid and Tanh** are smooth and not piecewise linear, so the image of a star is not a finite union of stars, and a star has no exact rule for them, so a request for the exact method on such a layer is refused (see below). The approximate rules `sigmoid_star_approx` and `tanh_star_approx` follow the relaxation of NNV (Lopez et al., 2023). Both functions are increasing, convex below 0 and concave above 0, with the largest slope at 0, where $\sigma(0) = 1/2$ and $\sigma'(0) = 1/4$ for the sigmoid $\sigma$, $\tanh(0) = 0$ and $\tanh'(0) = 1$. For each entry with range $[l_i, u_i]$ (from linear programs), a new variable $y$ in $[f(l_i), f(u_i)]$ takes the place of the entry, with constraints that depend on where the range lies:

**A neural ODE** maps its input to the end of the differential equation $x' = f(x)$. If $f$ is affine, the map is affine too, $x \mapsto e^{AT} x + b$, and the image of a star is exact. If $f$ holds Tanh or Sigmoid layers, n2v cuts the time into parts, replaces $f$ by a linear function in each and adds a bound of the error, as for a nonlinear plant in [Control systems](control-systems.md). The activations of $f$ are replaced one by one, each by a line over the range that its input takes in that part. The guide is [How to verify a network with a neural ODE](../how-to/reachability/verify-a-neural-ode.md).

- $u_i \le 0$, where $f$ is convex. Here $y$ lies above the tangents of $f$ at $l_i$ and at $u_i$ and below the chord from $(l_i, f(l_i))$ to $(u_i, f(u_i))$.
- $l_i \ge 0$, where $f$ is concave. Here $y$ lies below the two tangents and above the chord.
- $l_i < 0 < u_i$: with $\delta = \min(f'(l_i), f'(u_i))$, the smallest slope of $f$ on the range, $y \ge f(l_i) + \delta(z_i - l_i)$ and $y \le f(u_i) + \delta(z_i - u_i)$, and two more constraints through the points where these two lines meet the tangent at 0.

A box has exact rules for both functions, because an increasing function maps $[l, u]$ onto $[f(l), f(u)]$. A zonotope gets an approximate rule that scales each entry by the smaller slope at the ends of its range and adds a new generator for the rest.

## Pooling

**Average pooling** is linear (each output is a weighted sum of the inputs of its window), so it is an affine layer with an exact rule, as above.

**Max pooling** takes the largest entry of each window, which is not linear. The rules of an image star first bound every entry of the window. The entry with the largest lower bound can be the largest, and so can every entry whose upper bound exceeds that lower bound. No other entry can. A window with one such candidate takes that entry. At a window with several candidates:

- the exact rule `maxpool2d_star_exact` splits the star into one star per candidate, each with the constraints that its candidate is at least every other entry of the window.
- the approximate rule `maxpool2d_star_approx` adds one new variable $y$ for the window instead, with the constraints $x_p \le y$ for every entry $x_p$ of the window, between the largest lower bound and the largest upper bound of the entries.

The rule of an image zonotope puts the box of the window's bounds in place of a window with several candidates.

## How a rule is chosen

The `method` of a run, `'exact'` or `'approx'`, is the method of every layer. For each layer, n2v looks up the rule of that layer type, set type and method. On a network with the layers below, `n2v.check_support` reports these rules for a Star:

| Layer | `method='exact'` | `method='approx'` |
|---|---|---|
| Linear | `linear_star_exact` | `linear_star_exact` |
| ReLU | `relu_star_exact` | `relu_star_approx` |
| LeakyReLU | `leakyrelu_star_exact` | `leakyrelu_star_approx` |
| Sigmoid | no rule | `sigmoid_star_approx` |
| Tanh | no rule | `tanh_star_approx` |

Two rules of the table cover the empty cells of the lookup:

- Under `'approx'`, a layer whose only rule is exact runs that rule. An exact rule returns the image, which holds the image, so it serves the approximate method. This is why a Linear layer runs `linear_star_exact` under both methods.
- Under `'exact'`, a layer whose only rule is approximate has no rule. n2v refuses such a run before the first layer, with an `UnsupportedError` that names every such layer and the setting that accepts the approximation there.

That setting is `layer_methods` of [`ReachConfig`](#n2v.ReachConfig), a method per layer. A key is the layer reference that n2v prints for one layer (such as `Sigmoid_4`) or a layer type for every layer of that type (such as `Sigmoid`). A reference wins over a type. With `method='exact'` and `layer_methods={'Sigmoid': 'approx'}`, every layer runs its exact rule except the Sigmoid layers.

The record of the run lists the rule that ran for every layer, and its last line says whether every layer ran an exact rule. `ReachResult.exact` holds the same answer as a bool. [`n2v.check_support`](#n2v.check_support) gives the table of rules for a network before any run. Where n2v has no rule at all for a layer and a set type, the run is refused with an `UnsupportedError` as well. The [layer support table](../reference/layer-support.md) lists every layer type against every set type.

## Worked example: the tiny network

The tiny network of the tutorial has two inputs, three hidden ReLU neurons and two outputs, no biases, and the weights

$$
W_1 = \begin{pmatrix} 1 & 0.5 \\ -0.5 & 1 \\ 1 & -1 \end{pmatrix}, \qquad W_2 = \begin{pmatrix} 1 & -1 & 1 \\ 1 & 1 & -1 \end{pmatrix}.
$$

The input region is the box $[-1, 1]^2$, the star with center 0, basis $I$ and $-1 \le \alpha \le 1$, so here $\alpha = x$.

**The first layer.** The affine rule gives the star $z = W_1\alpha$. Its three entries are $z_1 = x_1 + 0.5x_2$, $z_2 = -0.5x_1 + x_2$ and $z_3 = x_1 - x_2$, with the ranges

$$
z_1 \in [-1.5,\ 1.5], \qquad z_2 \in [-1.5,\ 1.5], \qquad z_3 \in [-2,\ 2].
$$

All three neurons cross 0.

**The exact rule.** Neuron 1 splits the box along the line $z_1 = 0$ into two pieces, and neuron 2 splits each of them along $z_2 = 0$, which gives four pieces. On two of the four, $z_3$ keeps one sign. Where $z_1 \le 0 \le z_2$, every point other than the origin has $x_1 < 0$ and $x_2 \ge 0.5x_1$, so $z_3 = x_1 - x_2 \le 0.5x_1 < 0$. Where $z_2 \le 0 \le z_1$, $z_3 \ge 0$ in the same way. Only the other two pieces are split by neuron 3, and the result is six pieces, not eight. On each piece the network is one linear map, and the second layer maps each piece to one output star:

| Piece | Signs of $(z_1, z_2, z_3)$ | Output on the piece | Output 1 on the piece |
|---|---|---|---|
| 1 | $(-, -, -)$ | $y = 0$, a single point | $0$ |
| 2 | $(-, -, +)$ | $y = h_3\,(1, -1)$, a segment | $[0,\ 1.5]$ |
| 3 | $(-, +, -)$ | $y = h_2\,(-1, 1)$, a segment | $[-1.5,\ 0]$ |
| 4 | $(+, -, +)$ | $y = h_1\,(1, 1) + h_3\,(1, -1)$ | $[0,\ 2.5]$ |
| 5 | $(+, +, -)$ | $y = h_1\,(1, 1) + h_2\,(-1, 1)$ | $[-1.25,\ 1]$ |
| 6 | $(+, +, +)$ | $y = h_1\,(1, 1) + h_2\,(-1, 1) + h_3\,(1, -1)$ | $[0,\ 1.75]$ |

The union gives output 1 in $[-1.5, 2.5]$ and output 2 in $[-1.5, 2.0]$. The largest output 1, 2.5, is reached in piece 4 at the corner $x = (1, -1)$, where $z = (0.5, -1.5, 2)$ and the hidden values are $h = (0.5, 0, 2)$. In the record of the run, the line of `ReLU_2` shows the rule `relu_star_exact` with one set in and six out, and the record ends with `result: 6 Stars, exact`

**The approximate rule.** The three triangles have the slope $u_i/(u_i - l_i) = 1/2$, so their upper sides are

$$
h_1 \le \tfrac{1}{2}(z_1 + 1.5), \qquad h_2 \le \tfrac{1}{2}(z_2 + 1.5), \qquad h_3 \le \tfrac{1}{2}(z_3 + 2).
$$

The result is one star with five predicate variables, the two inputs and one new variable for each hidden neuron. Output 1 is $h_1 - h_2 + h_3$. At the corner $x = (1, -1)$, $z_2 = -1.5$ is the lower end of its range, where the triangle allows only $h_2 = 0$, and $z_3 = 2$ is the upper end, where it allows only $h_3 = 2$. But $z_1 = 0.5$ lies inside its range, and the triangle allows any $h_1$ from 0.5 up to $\tfrac{1}{2}(0.5 + 1.5) = 1.0$. With $h_1 = 1.0$, output 1 is $1.0 - 0 + 2 = 3.0$, which no input reaches, since the exact sets stop at 2.5. This is the largest output 1 of the approximate star, which covers output 1 in $[-1.5, 3.0]$ and output 2 in $[-1.75, 2.5]$. The record ends with `result: 1 Star, over-approximation (ReLU_2 ran relu_star_approx)`

```{figure} ../_static/figures/o2_tiny_reach.svg
:alt: Two panels. Left, the input box from -1 to 1 in both inputs, cut by three lines through the origin into six numbered pieces with their sign patterns. Right, the output plane with the approximate star in orange and the six exact output sets in blue on top of it: a point at the origin, two segments, and three polygons; dashed lines mark output 1 at 2.5 for the exact sets and 3.0 for the approximate star.
:width: 100%

The exact and the approximate method on the tiny network over the input box $[-1, 1]^2$. The left panel shows the six pieces of the input box on which the network is linear, numbered as in the table, with the signs of $(z_1, z_2, z_3)$. The right panel shows the image of each piece, an exact output set (blue), drawn over the one approximate star (orange). Piece 1 maps to the point 0, and pieces 2 and 3 map to segments. Output 1 reaches 2.5 on the exact sets and 3.0 on the approximate star.
```

The two results answer different questions with different effort. The six exact stars are the reachable set itself. The approximate star is one set that holds it. The next chapter shows what this difference decides when a specification is verified.

## Where to go next

- [From sets to a verdict](from-sets-to-a-verdict.md): how the reachable sets decide a specification.
- [Tutorial step 2](../getting-started/tutorial/step-2-reachable-sets.md) and [step 3](../getting-started/tutorial/step-3-exact-and-approximate.md): the same runs on the tiny network, with their output.
- [How to choose a set type and a method](../how-to/reachability/choose-a-set-type-and-a-method.md), [How to accept an approximation at one layer](../how-to/reachability/accept-an-approximation-at-one-layer.md), [How to check support before a run](../how-to/reachability/check-support-before-a-run.md) and [How to read the record of a run](../how-to/reachability/read-the-record-of-a-run.md).
- [Layer support](../reference/layer-support.md): the rule of every layer type on every set type.
- [Glossary](../reference/glossary.md#rule): rule, exact method, approximate method and the other terms of this chapter.

## References

- Tran, H.D., et al. "Star-based reachability analysis of deep neural networks." *FM 2019*.
- Lopez, D.M., et al. "NNV 2.0: The Neural Network Verification Tool." *CAV 2023*.
