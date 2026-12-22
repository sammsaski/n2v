# Cone LPs

n2v bounds a star set by solving linear programs over its predicate variables. Every relaxed neuron adds one variable, so on a large graph or image these LPs grow with the whole network. Most outputs depend on a small part of it: a graph node on its k-hop neighbourhood, a pixel on its receptive field.

A **cone LP** keeps only the predicates that a query depends on. The bounds are those of the full LP, and the LP no longer grows with the graph or the image.

You do not have to do anything to use it. `reach`, `get_ranges` and `verify_specification` apply it to every star set.

## Which predicates can be dropped

A star is $x = c + V\alpha$ with $C\alpha \le d$ and $\underline{\alpha} \le \alpha \le \overline{\alpha}$. When a layer relaxes neuron $j$, it adds a predicate $\alpha_j$ and a few rows that bound $\alpha_j$ by the neuron's input. These rows *belong* to $\alpha_j$. For ReLU they are the three sides of the triangle:

$$
\alpha_j \ge 0, \qquad \alpha_j \ge x_j, \qquad \alpha_j \le \frac{u_j (x_j - l_j)}{u_j - l_j}.
$$

Rows that belong to no single predicate are *shared*. They come from half-spaces on the input, exact splits and unsafe regions.

The **cone** of a query contains the predicates in its objective and in the shared rows, and then, repeatedly, every predicate mentioned by a row that belongs to one already in the cone. The cone LP has those predicates, the rows that belong to them and the shared rows.

**Claim.** The cone LP and the full LP have the same optimal value.

*Why.* The cone LP has fewer constraints, so its optimum is at least as good. For the other direction, take an optimal solution of the cone LP and fill in the missing predicates in the order in which the layers added them. An input predicate takes any value within its bounds. For a relaxed neuron $j$, the earlier predicates are already feasible, so $x_j$ lies in $[l_j, u_j]$, and setting $\alpha_j$ to the true activation value satisfies all rows that belong to it. No kept row mentions a filled-in predicate, so the completed point is feasible for the full LP and has the same objective value.

The argument needs only that the relaxation is sound for the bounds it was built with. It covers ReLU, LeakyReLU, sigmoid, tanh, sign, rounding, sine, cosine, powers, max pooling, products and quotients.

The same argument settles emptiness. A star without shared rows is never empty, and otherwise only the cone of the shared rows is checked.

## The algorithm

```text
Input:  star (c, V, C, d, α bounds), rows labelled with their owner, query direction f
Output: min f·α over the star

S ← predicates in f  ∪  predicates in shared rows
repeat
    R ← rows that belong to a predicate in S
    S ← S ∪ predicates mentioned in R
until S does not change
solve  min f·α  over the predicates S, subject to R and the shared rows
```

- Rows that belong to a predicate and mention no other are treated as variable bounds. If nothing else is left, the optimum is read off without an LP. Shared rows always stay in the LP, because dividing a cut by a tiny coefficient would magnify rounding errors.
- Queries with the same support, such as the channels of one pixel, share one solver model. Different cones are solved in parallel.
- When a cone covers more than half of the predicates, the query uses the full LP. A dense network is therefore solved as before.

## Interval bounds first

`verify_specification` first bounds the specification by interval arithmetic over the predicate bounds. If that already separates the reach set from the unsafe region, no LP is solved. An LP would reach the same verdict, because its bounds are at least as tight.

## When it helps

| Network | Cone of an output | Effect |
|---|---|---|
| Graph network (GCN, GraphSAGE, GINE) | k-hop neighbourhood | Grows with the graph |
| CNN | Receptive field | Grows with the image |
| Dense network | Everything | None |
| Exact reachability, input half-spaces | Predicates in the shared rows, plus the above | Shrinks as splits accumulate |

`benchmarks/cone_lp/run.py` measures it and compares every bound with the full LP.

With `precompute_bounds`, a layer can use bounds that are tighter than the star's own. The argument above does not apply to such rows, so they are treated as shared and the bounds stay those of the full LP.

## In your own layers

Row owners travel with the constraint matrix `C`. If you build a star from another one, wrap the new matrix:

```python
from n2v.utils.predicate_cone import append_rows

new_C = append_rows(np.vstack([old_rows, new_rows]), old_star)
```

Each new row that mentions exactly one new predicate is assigned to it. Pass `local=False` if the new rows also cut the earlier predicates. If you leave the wrapper out, or change the matrix with NumPy, the owners are unknown and the star uses the full LP: slower, with the same result.

To switch cone LPs off, for example to compare solvers, set `n2v.config.cone_lp = False`.
