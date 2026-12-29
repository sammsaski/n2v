# Specifications

A specification says which inputs to consider and which outputs must never occur for them. This chapter shows how both parts are written, with the input region as a box, the unsafe region as linear inequalities combined with "and" and "or", local robustness as an example, and the VNN-LIB file format.

## The parts of a specification

A specification of a network $f$ has two parts.

- The input region $X$ holds the inputs to consider.
- The property is a statement about the outputs. n2v writes it as the unsafe region $U$, the outputs that must not occur for any input of $X$.

The specification holds when $f(x) \notin U$ for every $x \in X$, that is when the reachable set $Y = f(X)$ does not meet $U$. An input $x \in X$ with $f(x) \in U$ is a counterexample.

Writing the unsafe outputs, rather than the safe ones, is the convention of n2v and of the VNN-LIB format. It matches the question that a verifier answers, whether there is a counterexample. In n2v a specification is a [`n2v.Spec`](#n2v.Spec).

## The input region

In n2v an input region is a box,

$$X = [l, u] = \{\, x \in \mathbb{R}^n : l_i \le x_i \le u_i \text{ for every entry } i \,\},$$

given by two arrays of lower and upper ends with one entry per input, both finite. For an image, the two arrays can keep the shape of the model's input, and their entries are read in the order of that input. The box lets every pixel move within its own range.

A specification can have several input regions, each with its own unsafe region. It has a counterexample when one of its regions does. A specification read from a VNN-LIB file can have several regions. A specification written in code with [`n2v.Spec.from_box`](#n2v.Spec.from_box) has one.

## The unsafe region as half-spaces

The unsafe region is built from half-spaces. One row $G_i\, y \le g_i$, with a row vector $G_i$ and a number $g_i$, keeps the outputs on one side of a hyperplane. Several rows together state that all of them hold:

$$U = \{\, y \in \mathbb{R}^m : G y \le g \,\},$$

a polytope in the output space. In n2v this is a [`n2v.HalfSpace`](#n2v.HalfSpace) with the matrix $G$ and the vector $g$.

A condition of the form "at least" is written with a sign change. On the tiny network of these chapters, the unsafe region "output 1 is at least $c$" is

$$y_1 \ge c \iff -y_1 \le -c, \qquad G = \begin{pmatrix} -1 & 0 \end{pmatrix}, \quad g = \begin{pmatrix} -c \end{pmatrix}.$$

With $c = 3.5$ the specification holds, since output 1 never exceeds $2.5$ on the box $[-1, 1]^2$. With $c = 2$ it fails, as the chapter [The problem](the-problem.md) shows.

## Conjunctions and disjunctions

Some properties need "or", where the output is unsafe if one of several conditions holds. n2v combines half-spaces at three levels:

- the rows of one `HalfSpace` hold together (and).
- a group of `HalfSpace`s holds when one of them holds (or).
- a list of groups holds when every group holds (and).

So the unsafe region reads

$$U = \bigcap_{a} \; \bigcup_{b} \; \{\, y : G_{ab}\, y \le g_{ab} \,\},$$

where $a$ counts the groups and $b$ the half-spaces of group $a$. [`n2v.Spec.from_box`](#n2v.Spec.from_box) takes the unsafe region in one of four shapes:

| Shape | Unsafe region |
|---|---|
| one `HalfSpace` | its rows, all together |
| a list of `HalfSpace`s | one group, any one of them |
| a dict `{'Hg': HalfSpace}` or `{'Hg': [HalfSpace, ...]}` | one group |
| a list of such dicts | one group per dict, every group together |

On the tiny network over $[-1, 1]^2$, these shapes give different specifications. The verdicts are those of [`n2v.verify`](#n2v.verify) with the stages `('falsify', 'approx', 'exact')`:

| Unsafe region | Shape | Verdict |
|---|---|---|
| $y_1 \ge 3.5$ or $y_2 \ge 1.9$ | a list of two `HalfSpace`s | `SAT`: output 2 reaches 1.9 (its largest value is 2.0), output 1 never reaches 3.5 |
| $y_1 \ge 2$ and $y_2 \ge 1$ | a list of two dicts, or one `HalfSpace` with two rows | `UNSAT`, proved by the exact stage |

The second specification holds although each condition alone fails. The approximate method cannot prove it, while the exact method and the default stage `'split'` can. The reason is that $y_1 + y_2 = 2 \operatorname{ReLU}(z_1)$ reaches 3 only at $x = (1, 1)$, where $y = (1, 2)$, so the two outputs cannot reach 2 and 1 at once.

## Local robustness

A common property of a classifier is local robustness, where all inputs near a given input $x_0$ receive the label of $x_0$. Let the classifier have $K$ outputs, one score per class, and let $x_0$ have the label $k$. Near $x_0$ means within an $L_\infty$ distance $\epsilon$, every entry moved by at most $\epsilon$:

$$X = [x_0 - \epsilon, \; x_0 + \epsilon].$$

For an image, the box is usually cut to the valid range of a pixel, such as $[0, 1]$. An output is unsafe when some other class scores at least as high as class $k$:

$$U = \bigcup_{j \ne k} \{\, y : y_k - y_j \le 0 \,\}.$$

This is one group of $K - 1$ half-spaces, each with one row, $G = e_k^\top - e_j^\top$ (a 1 at entry $k$, a $-1$ at entry $j$) and $g = 0$. A tie counts as unsafe.

Read the tiny network as a classifier with two classes. At $x_0 = (0.5, -0.5)$ its output is $(1.25, -0.75)$, so the label is class 1, and the unsafe region is $y_1 - y_2 \le 0$. With $\epsilon = 0.25$, [`n2v.verify`](#n2v.verify) answers `UNSAT`: the label is the same for every input of the box. With $\epsilon = 0.75$ it answers `SAT`, with an input near $(-0.12, 0.00)$ where output 2 is larger than output 1. [Step 4 of the tutorial](../getting-started/tutorial/step-4-verify-a-specification.md) verifies this property for a classifier of handwritten digits.

## Perturbations with one parameter

A box is a poor description of a rotated image. Every pixel changes with the angle, and a box that holds all rotated images also holds images that no rotation gives. A star keeps the pixels together. n2v cuts the range of the parameter $t$ into pieces and replaces every pixel on a piece by a line with an error,

$$|x_i(t) - (a_i\,t + b_i)| \le e_i \quad \text{for every } t \text{ of the piece.}$$

The star has one variable for $t$, which all pixels share, and one for the error of each pixel. The bound $e_i$ comes from the derivative of the pixel. n2v cuts the piece again into short intervals, bounds the derivative on each, and so knows how far the pixel can move away from its value in the middle.

Shorter pieces leave smaller errors, so a piece without a proof is halved. When all pieces are proved, the property holds for every value of the parameter. The idea of one line per pixel comes from DeepG ([Balunović et al., NeurIPS 2019](https://papers.neurips.cc/paper/2019/hash/f7fa6aca028e7ff4ef62d75ed025fe76-Abstract.html)). The guide [How to verify an image under rotation, blur, light or a patch](../how-to/verification/verify-a-perturbed-image.md) lists the perturbations.

## VNN-LIB files

VNN-LIB is a text format for specifications of neural networks, in which benchmarks are exchanged between tools. A file declares the inputs `X_0, X_1, ...` and the outputs `Y_0, Y_1, ...`, bounds every input, and asserts the condition on the outputs that makes a counterexample. Here is property 3 of the ACAS Xu benchmark, which the extended tutorial [An ACAS Xu benchmark instance](../getting-started/extended-tutorials/acas-xu-benchmark.md) verifies, with the declarations shortened:

```text
(declare-const X_0 Real)
...
(declare-const Y_4 Real)

(assert (<= X_0 -0.298552812))
(assert (>= X_0 -0.303531156))
...
(assert (<= X_4 0.5))
(assert (>= X_4 0.3))

; Unsafe if COC is minimal
(assert (<= Y_0 Y_1))
(assert (<= Y_0 Y_2))
(assert (<= Y_0 Y_3))
(assert (<= Y_0 Y_4))
```

The input asserts give the box $X$. The output asserts hold together, so they form one `HalfSpace` with four rows, such as $Y_0 - Y_1 \le 0$. An `(or (and ...) (and ...))` over the outputs becomes one group with one `HalfSpace` per `and`.

[`n2v.load_vnnlib`](#n2v.load_vnnlib) reads files of VNN-LIB versions 1.0 and 2.0, and [`n2v.Spec.from_vnnlib`](#n2v.Spec.from_vnnlib) turns what it read into a specification. [`n2v.verify`](#n2v.verify) also takes the path of the file directly. The [support reference](../reference/onnx-and-vnnlib-support.md) lists what is read from a file.

## What a verdict says about the specification

| Verdict | About the specification |
|---|---|
| `SAT` | It is violated. An input of $X$ has its output in $U$. n2v gives that input. |
| `UNSAT` | It holds. No input of $X$ has its output in $U$. |
| `UNKNOWN` | Neither was established. It may hold or fail. |

How a set computation leads to one of these is the subject of [From sets to a verdict](from-sets-to-a-verdict.md), and what each verdict promises in detail is the subject of [What a result means](what-a-result-means.md).

## Where to go next

- [Set representations](set-representations.md): how the input region becomes a set that can be mapped through the network.
- [How to write a specification](../how-to/networks-and-specifications/write-a-specification.md): a specification in code and from a file.
- Glossary: [input region](../reference/glossary.md#input-region), [unsafe region](../reference/glossary.md#unsafe-region), [half-space](../reference/glossary.md#half-space), [property](../reference/glossary.md#property), [specification](../reference/glossary.md#specification).
