# Your own network

This tutorial goes through the steps for a network from any domain. The example is a cruise controller, a small network that maps the gap to the car in front, the speed of the own car and the speed of the car in front to an acceleration. It has no images and no benchmark file, so every part of the specification is written by hand.

What you will learn:

- How to keep a specification in physical units.
- How to state a requirement as unsafe outputs, with one half-space or several.
- What to do about an `UNKNOWN`, about a layer without a rule, and about a model that n2v can only call.

## Run the script

```bash
python examples/tutorial/extended_own_network.py
```

## The network

```{literalinclude} ../../../examples/tutorial/extended_own_network.py
:language: python
:start-after: "# [network]"
:end-before: "# [network-end]"
```

n2v takes any PyTorch module in evaluation mode whose layers it knows, or an ONNX file. The class above scales its inputs in its first layer. With the scaling inside the network, the input box of a specification can be written in meters and meters per second. If your network expects scaled inputs, either add such a layer in front of it, for example with `nn.Sequential(scale, model)`, or scale the ends of the box yourself.

The script trains the network on a simple control law that keeps a gap of 5 m plus the distance driven in 1.5 s.

## Ask for the rules first

```{literalinclude} ../../../examples/tutorial/extended_own_network.py
:language: python
:start-after: "# [support]"
:end-before: "# [support-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_own_network/output.txt
:language: text
:class: output
:start-after: "=== which rules n2v has for it ==="
:end-before: "=== a requirement that holds ==="
```

[`n2v.check_support`](#n2v.check_support) runs nothing. It lists the rule of every layer, or says which layer has none. Every layer of the controller has an exact rule, so both reach methods apply.

## State a requirement

A specification has two parts, a box of inputs and the outputs that must not occur. The requirement here is that the car brakes hard when it closes in on a slow car. The unsafe outputs are the opposite of the requirement, an acceleration of $-2$ or more.

```{literalinclude} ../../../examples/tutorial/extended_own_network.py
:language: python
:start-after: "# [close]"
:end-before: "# [close-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_own_network/output.txt
:language: text
:class: output
:start-after: "=== a requirement that holds ==="
:end-before: "=== a requirement that fails ==="
```

A [`HalfSpace`](#n2v.HalfSpace) holds the outputs $y$ with $G y \le g$, so "at least" needs a minus sign on both sides. The answer `UNSAT` is a proof for every state of the box, not only for the states that were tried.

## Read a counterexample

The second requirement says that the car does not brake when the gap is 60 m or more and the speeds are similar.

```{literalinclude} ../../../examples/tutorial/extended_own_network.py
:language: python
:start-after: "# [far]"
:end-before: "# [far-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_own_network/output.txt
:language: text
:class: output
:start-after: "=== a requirement that fails ==="
:end-before: "=== a requirement for every state ==="
```

The counterexample is a state in physical units, and n2v has run the network on it once more. It shows a gap in the requirement rather than a fault of the training. The control law itself brakes when the own car is fast and the car in front is slower. A counterexample is worth a look at both sides, the network and the specification.

## When the answer is `UNKNOWN`

The third requirement covers every state the network was trained on. The acceleration must stay between $-5.5$ and $2.5$. An output is unsafe when it lies above the one limit or below the other, which is a list of two half-spaces.

```{literalinclude} ../../../examples/tutorial/extended_own_network.py
:language: python
:start-after: "# [limits]"
:end-before: "# [limits-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_own_network/output.txt
:language: text
:class: output
:start-after: "=== a requirement for every state ==="
:end-before: "=== a layer without a rule ==="
```

The first call runs only the search and the approximate method. On a box this large the approximate set is too wide, and the answer is `UNKNOWN`. The second call runs the default stages. Its stage `split` cuts the box into parts, bounds the acceleration on each part and proves the requirement. A larger network can leave the default stages without a decision too. [How to read an `UNKNOWN`](../../how-to/verification/read-an-unknown.md) shows what to try then, for example more time, the exact method or linear programs for more neurons.

## When a layer has no rule

```{literalinclude} ../../../examples/tutorial/extended_own_network.py
:language: python
:start-after: "# [refused]"
:end-before: "# [refused-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_own_network/output.txt
:language: text
:class: output
:start-after: "=== a layer without a rule ==="
:end-before: "=== a controller that n2v can only call ==="
```

n2v names the layer and does not guess. There are three ways on. Replace the layer in the network by one that has a rule and train again. Add a rule, as [Contributing](../../project/contributing.md#add-a-rule-for-a-layer) describes. Or use a probabilistic method, which needs no rules.

## When n2v can only call the model

```{literalinclude} ../../../examples/tutorial/extended_own_network.py
:language: python
:start-after: "# [call]"
:end-before: "# [call-end]"
:dedent: 4
```

```{literalinclude} ../../_generated/tutorial/extended_own_network/output.txt
:language: text
:class: output
:start-after: "=== a controller that n2v can only call ==="
```

The controller here is a plain function, in this case the control law itself. [`n2v.conformal_reach`](#n2v.conformal_reach) runs it on samples of the box and returns a box of outputs with a coverage and a confidence. With the stated confidence, the output of a random state lies in that box with at least the stated coverage. This is a statement about random states. It does not replace the proof above, which covers every state.

## Recap

- Ask `n2v.check_support` before anything else.
- Keep the scaling inside the network and the specification in the units of the problem.
- Write down the outputs that must not occur, as one half-space or a list of them.
- Start with the default stages, give them more time or add `'exact'` for an `UNKNOWN`, and use `n2v.conformal_reach` where no rule exists.

## Next

- The [user guide](../user-guide.md) puts these steps next to the other features of n2v.
- [How to write a specification](../../how-to/networks-and-specifications/write-a-specification.md) covers VNN-LIB files, conjunctions and disjunctions.
- [How to load a network](../../how-to/networks-and-specifications/load-a-network.md) covers ONNX files.
