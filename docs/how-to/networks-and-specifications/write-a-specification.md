# How to write a specification

A [specification](../../reference/glossary.md#specification) names a box of inputs and the outputs that are [unsafe](../../reference/glossary.md#unsafe-region) for them. This guide writes one in code, combines several unsafe sets, states the robustness of a classifier, and reads a specification from a VNN-LIB file.

## One unsafe half-space

A [`n2v.HalfSpace`](#n2v.HalfSpace)`(G, g)` is the set of outputs $y$ with $G y \le g$. [`n2v.Spec`](#n2v.Spec)`.from_box(lb, ub, unsafe)` pairs it with the input box $[l, u]$. The example uses the tiny network of the tutorial and states "output 1 is at least 3.5" as unsafe. Output 1 is the entry with index 0, and $y_1 \ge 3.5$ is written $-y_1 \le -3.5$.

```python
import numpy as np
import torch
import torch.nn as nn

import n2v

model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 2))
with torch.no_grad():
    model[0].weight.copy_(torch.tensor([[1.0, 0.5], [-0.5, 1.0], [1.0, -1.0]]))
    model[2].weight.copy_(torch.tensor([[1.0, -1.0, 1.0], [1.0, 1.0, -1.0]]))
    model[0].bias.zero_()
    model[2].bias.zero_()
model.eval()

lb, ub = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
unsafe = n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-3.5]))
spec = n2v.Spec.from_box(lb, ub, unsafe)
print(spec)
print(n2v.verify(model, spec).verdict)
```

```text
Spec(regions=(InputRegion(lb=array([-1., -1.]), ub=array([1., 1.]), unsafe=((HalfSpace(dim=2, constraints=1),),), outward=None),), assertions=None, tensors=None)
UNSAT
```

The half-space describes what must not happen. `UNSAT` says that no input of the box has an output in it, so the specification holds. `SAT` says that an input with an unsafe output was found.

## Several unsafe sets

Unsafe sets combine in three ways:

- The rows of one `HalfSpace` must all hold, so the output is unsafe when it satisfies every row.
- A list of `HalfSpace` objects is a choice, so the output is unsafe when it lies in at least one of them.
- A list of groups `{'Hg': HalfSpace}` or `{'Hg': [HalfSpace, ...]}` holds together over the groups, so the output is unsafe when it lies in every group, and it lies in a group when it lies in one of the group's half-spaces. This is the form that a VNN-LIB file gives.

```python
# Unsafe when output 1 >= 2 and output 2 >= 0.5: two rows of one HalfSpace
both = n2v.HalfSpace(np.array([[-1.0, 0.0], [0.0, -1.0]]), np.array([-2.0, -0.5]))

# Unsafe when output 1 >= 3.5 or output 2 >= 1.9: a list of HalfSpaces
either = [n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-3.5])),
          n2v.HalfSpace(np.array([[0.0, -1.0]]), np.array([-1.9]))]

# Unsafe when (output 1 >= 3.5 or output 2 >= 1.9) and output 1 <= 0: two groups
groups = [{"Hg": either}, {"Hg": n2v.HalfSpace(np.array([[1.0, 0.0]]), np.array([0.0]))}]

for name, unsafe in (("both", both), ("either", either), ("groups", groups)):
    spec = n2v.Spec.from_box(lb, ub, unsafe)
    answer = n2v.verify(model, spec, methods=("falsify", "approx", "exact"))
    print(f"{name:7s}{answer.verdict}")
```

```text
both   UNSAT
either SAT
groups UNSAT
```

On the box, output 2 reaches 2.0, so the search finds an input for `either`. The other two are proved by the stage `'exact'`. The stage `'approx'` leaves them open.

A specification can also hold several input boxes, each with its own unsafe set: `n2v.Spec((n2v.InputRegion(lb_1, ub_1, unsafe_1), n2v.InputRegion(lb_2, ub_2, unsafe_2)))`. An input of one region whose output lies in the unsafe set of that region violates the specification.

## The robustness of a classifier

A classifier is robust at an input $x_0$ when every input within the radius $\epsilon$ (in each entry) keeps the class $t$ of $x_0$. The unsafe outputs are those where another class $j$ scores at least as high, that is $y_t - y_j \le 0$ for some $j \ne t$, one half-space per other class, in a list. In code, a class is the index of its output, counted from 0.

```python
def misclassified(label, n_classes):
    """The unsafe outputs of a classifier: another class scores at least as high as `label`."""
    unsafe = []
    for other in range(n_classes):
        if other != label:
            G = np.zeros((1, n_classes))
            G[0, label], G[0, other] = 1.0, -1.0
            unsafe.append(n2v.HalfSpace(G, np.zeros(1)))
    return unsafe


x0 = np.array([0.5, -0.5])
with torch.no_grad():
    print(model(torch.tensor(x0, dtype=torch.float32).unsqueeze(0)))
for radius in (0.1, 0.6):
    spec = n2v.Spec.from_box(x0 - radius, x0 + radius, misclassified(0, 2))
    print(radius, n2v.verify(model, spec).verdict)
```

```text
tensor([[ 1.2500, -0.7500]])
0.1 UNSAT
0.6 SAT
```

The network gives class 0 at $x_0$. The class holds for the radius 0.1 and fails for the radius 0.6.

`Spec.from_box` takes bounds of any shape and stores them flat, in row-major order. For a network that reads images, give the bounds in the layout that the model takes, for example of shape `(1, 28, 28)` for a PyTorch model of grayscale 28 by 28 images.

## From a VNN-LIB file

[`n2v.load_vnnlib`](#n2v.load_vnnlib) reads a VNN-LIB file of version 1.0 or 2.0, and `n2v.Spec.from_vnnlib` turns what it read into a specification. The file here is property 2 of the ACAS Xu benchmark, shipped with the tutorial. The path is relative to the root of the repository.

```python
prop = n2v.load_vnnlib("examples/tutorial/data/acasxu/prop_2.vnnlib")
spec = n2v.Spec.from_vnnlib(prop)
region = spec.regions[0]
print(region.lb)
print(region.ub)
(group,) = region.unsafe
(halfspace,) = group
print(halfspace.G)
print(halfspace.g.ravel())
```

```text
[ 0.6  -0.5  -0.5   0.45 -0.5 ]
[ 0.67985777  0.5         0.5         0.5        -0.45      ]
[[-1.  1.  0.  0.  0.]
 [-1.  0.  1.  0.  0.]
 [-1.  0.  0.  1.  0.]
 [-1.  0.  0.  0.  1.]]
[0. 0. 0. 0.]
```

The assertions on the inputs `X_0` to `X_4` give the box. The assertions on the outputs give the unsafe set. The four assertions `(<= Y_j Y_0)`, for `j` from 1 to 4, become the four rows of one half-space, with $-1$ in the column of `Y_0` and $1$ in the column of `Y_j`. An output is unsafe when it satisfies all four, that is when `Y_0` is the largest. `n2v.verify` also takes the two paths directly:

```python
answer = n2v.verify("examples/tutorial/data/acasxu/ACASXU_run2a_2_1_batch_2000.onnx",
                    "examples/tutorial/data/acasxu/prop_2.vnnlib")
print(answer)
```

```text
SAT: falsify: a counterexample in region 0 (0.04 s)
  falsify  SAT             0.00 s  a counterexample in region 0
```

A file whose specification is not linear, or that states a specification over several networks, is read with its `'format'` set to `'nonlinear'` or `'relational'`. `Spec.from_vnnlib` refuses it. `n2v.verify` takes the path, or what `load_vnnlib` returned, directly.

## Where to go next

- Verify the specification: [How to verify a specification](../verification/verify-a-specification.md).
- What a specification states, and what each verdict says about it: [Specifications](../../overview/specifications.md).
- What is read from a VNN-LIB file: [ONNX and VNN-LIB support](../../reference/onnx-and-vnnlib-support.md).
- The tutorial writes a robustness specification in [Step 4](../../getting-started/tutorial/step-4-verify-a-specification.md), and the extended tutorial [An ACAS Xu benchmark instance](../../getting-started/extended-tutorials/acas-xu-benchmark.md) reads VNN-LIB files.
