# How to verify a specification

This guide runs [`n2v.verify`](#n2v.verify) on a [specification](../../reference/glossary.md#specification), chooses the [stages](../../reference/glossary.md#stage) it runs, and reads the [`n2v.VerifyResult`](#n2v.VerifyResult) it returns.

## Verify with the default stages

The question is whether some input of the input region has an output in the unsafe region. The example is the [tiny network](../../getting-started/tutorial/step-1-load-a-network.md) of the tutorial on the box $[-1, 1]^2$, with the unsafe region "output 1 is at least 3.5", written $-y_1 \le -3.5$.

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


def output_1_at_least(c):
    """The property: inputs in [-1, 1]^2, unsafe when output 1 >= c."""
    return n2v.Spec.from_box(lb, ub, n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-c])))


result = n2v.verify(model, output_1_at_least(3.5))
print(result)
```

```text
UNSAT: split: every region proved (1) (0.29 s)
  falsify  UNKNOWN         0.27 s  no counterexample in 1 of 1 regions
  split    UNSAT           0.02 s  every region proved (1)
```

The verdict is `UNSAT`. No input of the box has an unsafe output, so the specification holds. The first line gives the verdict, the reason and the time of the whole call. Each further line is one stage, with its method, its outcome, its time and a note.

## Why it works

`n2v.verify` runs its stages in the order of its `methods` argument and stops at the first stage that decides. The default is `('falsify', 'split', 'backward', 'approx')`.

- `'falsify'` searches the input region for a counterexample. It answers `SAT`, with the input it found, or `UNKNOWN`. A search cannot prove a specification, so it never answers `UNSAT`.
- `'split'` cuts the input box, or the two phases of a ReLU, into parts and bounds what the property asks for on each part. It answers `UNSAT` when every part is proved, and `SAT` when a part holds a counterexample that the model confirms.
- `'backward'` is for the layers of a transformer. It bounds each linear function of the property by a pass from the output back to the input, and answers `UNSAT` or `UNKNOWN`.
- `'approx'` computes reachable sets with the approximate method and checks whether they miss the unsafe region. The approximate sets hold every output of the region, so a miss proves the specification, and the stage answers `UNSAT`. A set that meets the unsafe region proves nothing, and the stage answers `UNKNOWN`.
- `'exact'` is not part of the default, because it can take very long. It does the same as `'approx'` with the exact method. Where its sets meet the unsafe region, it takes an input from them and runs the model on it. If the output is unsafe, the stage answers `SAT` with that input.

So a `SAT` always comes with a concrete input that the model confirmed, and an `UNSAT` always comes from a stage that proved it for the whole box. When no stage decides, the verdict is `UNKNOWN`. [From sets to a verdict](../../overview/from-sets-to-a-verdict.md) explains the check of a set against the unsafe region.

## Read the result

| Attribute | What it holds |
|---|---|
| `verdict` | `'SAT'`, `'UNSAT'` or `'UNKNOWN'` |
| `counterexample` | For `SAT`: the input `x` (flat), the output `y` that the model computed for it in its own number type at batch size 1, and `region`, the index of the input region of `x`. `None` for the other verdicts. |
| `reason` | One line that names the stage that decided, or says why no stage did |
| `seconds` | The time of the whole call, the loading of a model or specification file included |
| `stages` | One record per stage that ran, with `method`, `outcome` (`'SAT'`, `'UNSAT'`, `'UNKNOWN'`, `'unsupported'` for a stage that has no rule for the network or the specification, or `'timeout'` for a stage that the time limit stopped), `seconds` and `note` |

With the threshold 2.0 the specification is violated, and the search finds an input:

```python
result = n2v.verify(model, output_1_at_least(2.0))
print(result.verdict, "|", result.reason)
cex = result.counterexample
print("input", cex.x, "output", cex.y, "region", cex.region)

# The model confirms it: output 1 is at least 2.0
with torch.no_grad():
    print(model(torch.tensor(cex.x, dtype=torch.float32)))
```

```text
SAT | falsify: a counterexample in region 0
input [ 0.85820842 -0.86783499] output [ 2.15033436 -1.30175257] region 0
tensor([ 2.1503, -1.3018])
```

## Choose the stages

The stages differ in what they can prove. With the threshold 2.75 the approximate sets reach 3.0, above the threshold, so the search and the approximate method alone answer `UNKNOWN`. The default stages prove the specification by splits, and the exact method proves it too:

```python
spec = output_1_at_least(2.75)
print(n2v.verify(model, spec, methods=("falsify", "approx")))
print(n2v.verify(model, spec))
print(n2v.verify(model, spec, methods="exact"))
```

```text
UNKNOWN: no method decided. falsify: no counterexample in 1 of 1 regions, approx: 1 of 1 regions not proved (0.28 s)
  falsify  UNKNOWN         0.27 s  no counterexample in 1 of 1 regions
  approx   UNKNOWN         0.01 s  1 of 1 regions not proved
UNSAT: split: every region proved (1) (0.28 s)
  falsify  UNKNOWN         0.27 s  no counterexample in 1 of 1 regions
  split    UNSAT           0.01 s  every region proved (1)
UNSAT: exact: every region proved (1) (0.02 s)
  exact    UNSAT           0.02 s  every region proved (1)
```

`methods` takes the names `'falsify'`, `'approx'`, `'exact'`, `'split'` and `'backward'` in any order, one name alone (`methods="exact"`), or option objects in place of names. A [`n2v.FalsifyConfig`](#n2v.FalsifyConfig) runs the search with its options, and a [`n2v.ReachConfig`](#n2v.ReachConfig) runs a reach stage with its options. With `methods`, only the named stages run.

```python
stages = (
    n2v.FalsifyConfig(method="random", n_samples=2000),
    n2v.ReachConfig(method="approx"),
    n2v.ReachConfig(method="exact", parallel=True, n_workers=2),
)
print(n2v.verify(model, spec, methods=stages))
```

```text
UNSAT: exact: every region proved (1) (0.06 s)
  falsify  UNKNOWN         0.03 s  no counterexample in 1 of 1 regions
  approx   UNKNOWN         0.01 s  1 of 1 regions not proved
  exact    UNSAT           0.02 s  every region proved (1)
```

A stage that has no rule for a layer of the network is recorded with the outcome `'unsupported'` and the refusal as its note, and the next stage runs. [How to read an `UNKNOWN`](read-an-unknown.md) goes through what to try when no stage decides.

For most networks without attention layers, `'split'` is often much faster than `'exact'`, because it does not compute the reachable set ([Proofs by splits](../../overview/proofs-by-splits.md)). The network below has 120 ReLU neurons:

```python
torch.manual_seed(0)
large = nn.Sequential(nn.Linear(8, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(),
                      nn.Linear(40, 2)).eval()
large_spec = n2v.Spec.from_box(-np.ones(8), np.ones(8), n2v.HalfSpace(np.array([[-1.0, 0.0]]), np.array([-1.0])))
print(n2v.verify(large, large_spec))
```

```text
UNSAT: split: every region proved (1) (0.38 s)
  falsify  UNKNOWN         0.32 s  no counterexample in 1 of 1 regions
  split    UNSAT           0.06 s  every region proved (1)
```

The stage takes properties of one network, also those with products of inputs and outputs, and has no options. A `SAT` comes with a counterexample that the network confirmed. A property that holds with little room can need very many parts, so without a `timeout` the stage gives up after 20 seconds. With a `timeout` it uses its whole [share of the time](#limit-the-time). If the specification has hundreds of input regions, name it first, since it bounds many regions at once and the search takes them one by one. A network with a layer that it does not know is recorded as `unsupported`, and the note names the layer.

For a transformer, `'backward'` is the stage that matters. The approximate sets of a softmax, a normalization or a product of two sets lose how their entries depend on the input. The stage `'backward'` keeps this dependence: it bounds each linear function of the property by a pass from the output back to the input ([Reachability, layer by layer](../../overview/reachability.md)). It has no options, takes linear properties of one network, and answers `UNSAT` or `UNKNOWN`. A network with a layer that it has no rule for, such as a LeakyReLU, is recorded as `unsupported`, and the next stage runs. On a network with wide layers one pass can take minutes, so without a `timeout` the stage gives up after 20 seconds if another stage follows. As the last stage it runs to its end.

## Limit the time

The exact stage can take hours on a network with many ReLU neurons, such as the one above. `timeout` limits the whole call to a number of seconds, the loading of the files included:

```python
print(n2v.verify(large, large_spec, methods=("falsify", "exact"), timeout=2))
```

```text
UNKNOWN: the time limit of 2 s was over. falsify: no counterexample in 1 of 1 regions, exact: stopped (2.00 s)
  falsify  UNKNOWN         0.36 s  no counterexample in 1 of 1 regions
  exact    timeout         1.65 s  stopped
```

The stages share the time. The last one gets what the stages before it left, and every other one gets at most half of that. A stage that used up its share has the outcome `'timeout'`, and the next stage runs. If the last one is stopped too, the verdict is `UNKNOWN`. n2v checks the time before each linear program, each set that it builds and each batch of the search. A single large step can therefore end a little after the limit.

## Variations

**From files.** The model can be the path of an ONNX file and the specification the path of a VNN-LIB file. The paths below are relative to the root of the repository.

```python
result = n2v.verify(
    "examples/tutorial/data/acasxu/ACASXU_run2a_2_1_batch_2000.onnx",
    "examples/tutorial/data/acasxu/prop_2.vnnlib",
)
print(result.verdict, "|", result.reason)
```

```text
SAT | falsify: a counterexample in region 0
```

The [`n2v` command](verify-from-the-command-line.md) does this from a shell for a VNN-LIB 2.0 or 2.1 query.

`model` takes a PyTorch module, an [`n2v.NeuralNetwork`](#n2v.NeuralNetwork) or the path of an ONNX file. `spec` takes an [`n2v.Spec`](#n2v.Spec), the path of a VNN-LIB file, or what [`n2v.load_vnnlib`](#n2v.load_vnnlib) returned. [How to write a specification](../networks-and-specifications/write-a-specification.md) builds specifications in code and from files.

**A convolutional network.** For a network that has a convolution or a pooling layer, `n2v.verify` builds an [`n2v.ImageStar`](#n2v.ImageStar) from the box of each input region and runs its reach stages on it. It needs the shape of one input for this, and so does the search. Give a PyTorch model as `n2v.NeuralNetwork(model, input_size=(channels, height, width))`. An ONNX file declares the shape. The extended tutorial [A convolutional network](../../getting-started/extended-tutorials/convolutional-network.md) shows such a run.

**The seed of the search.** `seed` (default 0) seeds the search, so a call repeats its result.

**Floating point.** `proof_box` (default `'outer'`) is the box over which an `UNSAT` is proved, and `counterexample_box` (default `'as_written'`) the box in which a counterexample is accepted. Their options make a difference only for a network whose input is float32 or float16. [What a result means](../../overview/what-a-result-means.md) explains both.

## Where to go next

- [How to search for a counterexample](search-for-a-counterexample.md) and [How to read an `UNKNOWN`](read-an-unknown.md)
- [`n2v.verify`](#n2v.verify), [`n2v.VerifyResult`](#n2v.VerifyResult), and the fields of `FalsifyConfig` and `ReachConfig` in [Settings](../../reference/settings.md)
- [From sets to a verdict](../../overview/from-sets-to-a-verdict.md) and [What a result means](../../overview/what-a-result-means.md) in the theory section
- [Step 4 of the tutorial](../../getting-started/tutorial/step-4-verify-a-specification.md), which verifies the robustness of an image classifier
