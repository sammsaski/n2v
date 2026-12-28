# Neural networks

To a verifier, a neural network is a function built from simple pieces. This chapter defines the pieces, shows why a network with ReLU activations is piecewise linear, explains how images are laid out, and states which networks n2v reads.

## A composition of layers

A network $f : \mathbb{R}^n \to \mathbb{R}^m$ is a composition of layers,

$$f = f_L \circ \dots \circ f_2 \circ f_1, \qquad x^{(0)} = x, \quad x^{(i)} = f_i\big(x^{(i-1)}\big), \quad y = x^{(L)} .$$

Each layer takes the output of the one before it. Many networks are such a chain. Others have branches that meet again. A residual block adds the input of the block to its output, and some networks concatenate the outputs of two branches. Such a network is a graph of layers rather than a chain, and the composition above is read along the graph.

Layers come in two kinds. A verifier can handle affine layers exactly with little effort, and the work of verification lies in the nonlinear layers.

## Affine layers

An affine layer computes

$$f_i(x) = W x + b$$

for a matrix $W$ and a vector $b$. Several layer types are affine:

- A fully connected layer (`nn.Linear`), where $W$ and $b$ are its weight and bias.
- A convolution (`nn.Conv1d`, `nn.Conv2d`), where every output entry is a weighted sum of a window of input entries plus a bias, with the same weights at every position. Written out, $W$ is large and sparse, but the map is affine.
- Average pooling, where every output entry is the mean of a window.
- Batch normalization in evaluation mode, where every channel is scaled and shifted by fixed numbers, computed from the stored mean and variance and the learned scale and shift.
- Flattening, zero padding and reshaping, which move entries or insert zeros.

The image of a set under an affine map can be computed exactly for the main set types. [Set representations](set-representations.md) shows how. n2v maps sets through each layer as the layer is. For example, it does not merge a batch normalization into the layer before it.

## Activations and other nonlinear layers

An activation applies one nonlinear function to every entry. The common ones are

$$\operatorname{ReLU}(z) = \max(0, z), \qquad \operatorname{LeakyReLU}(z) = \begin{cases} z & z \ge 0 \\ a z & z < 0 \end{cases}, \qquad \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \tanh(z),$$

where $a$ is the small slope of LeakyReLU for negative inputs and $\sigma$ is the sigmoid. Max pooling is nonlinear as well, since every output entry is the largest entry of a window.

A neuron here is one entry of the input of an activation. For a ReLU neuron with input $z$, the neuron is active when $z \ge 0$ (its output is $z$) and inactive when $z < 0$ (its output is $0$). On each side it is linear. Only the choice of side is nonlinear.

## A ReLU network is piecewise linear

Fix, for every ReLU neuron of a network, whether it is active or inactive. This choice is a pattern $s$ with one entry $s_j \in \{0, 1\}$ per neuron. With the pattern fixed, every ReLU layer multiplies its input by a diagonal matrix of zeros and ones, its part of $D_s = \operatorname{diag}(s)$, and the whole network is one affine map. The inputs that produce the pattern $s$ form a polytope, an intersection of half-spaces, one per neuron. So a network built from affine layers and ReLU activations is affine on each of finitely many polytopes that together cover the input space. Such a function is called piecewise linear.

The tiny network that all chapters use shows this. It has two inputs, three hidden ReLU neurons, two outputs and no biases:

$$f(x) = W_2 \operatorname{ReLU}(W_1 x), \qquad W_1 = \begin{pmatrix} 1 & 0.5 \\ -0.5 & 1 \\ 1 & -1 \end{pmatrix}, \qquad W_2 = \begin{pmatrix} 1 & -1 & 1 \\ 1 & 1 & -1 \end{pmatrix}.$$

The inputs of the three hidden neurons are $z = W_1 x$:

$$z_1 = x_1 + 0.5\, x_2, \qquad z_2 = -0.5\, x_1 + x_2, \qquad z_3 = x_1 - x_2 .$$

On the input box $[-1, 1]^2$ each of them takes both signs, since $z_1$ and $z_2$ range over $[-1.5, 1.5]$ and $z_3$ over $[-2, 2]$. The three lines $z_1 = 0$, $z_2 = 0$ and $z_3 = 0$ pass through the origin and cut the box into six pieces. Of the eight patterns, six occur on a piece with an area. The other two occur only at the origin, where the three lines meet.

```{figure} ../_static/figures/o1_linear_regions.svg
:alt: Left, the square input box cut by three lines through the origin into six pieces, each labeled with a pattern of three digits. Right, the image of each piece in the output plane: three triangles or quadrilaterals, two segments and one point.
:width: 100%

The linear pieces of the tiny network. In the left panel, the three lines $z_i = 0$ cut the input box into six pieces. Each label lists which hidden neurons are active (1) or inactive (0), so 101 means neurons 1 and 3 active. The right panel shows the image of each piece under its own linear map. The three pieces with at most one active neuron map to two segments on the line $y_2 = -y_1$ and to the single point 0. These six images are the six sets that the exact method of n2v returns for this box.
```

On the piece with pattern $s$, the network is $f(x) = W_2 D_s W_1 x$:

| Pattern | Active neurons | $y_1$ on the piece | $y_2$ on the piece |
|---|---|---|---|
| 111 | 1, 2, 3 | $2.5\, x_1 - 1.5\, x_2$ | $-0.5\, x_1 + 2.5\, x_2$ |
| 110 | 1, 2 | $1.5\, x_1 - 0.5\, x_2$ | $0.5\, x_1 + 1.5\, x_2$ |
| 101 | 1, 3 | $2\, x_1 - 0.5\, x_2$ | $1.5\, x_2$ |
| 010 | 2 | $0.5\, x_1 - x_2$ | $-0.5\, x_1 + x_2$ |
| 001 | 3 | $x_1 - x_2$ | $-x_1 + x_2$ |
| 000 | none | $0$ | $0$ |

For example, at the corner $x = (1, -1)$ the hidden inputs are $z = (0.5, -1.5, 2)$, so the pattern is 101 and the hidden outputs are $(0.5, 0, 2)$. Both ways give the same output: $W_2 (0.5, 0, 2)^\top = (2.5, -1.5)$, and the row 101 of the table gives $y_1 = 2 + 0.5 = 2.5$ and $y_2 = -1.5$. Output 1 reaches its largest value on the box, $2.5$, at this corner.

Two consequences matter for verification. First, the exact reachable set of a ReLU network over a polytope is a finite union of polytopes, one per piece, which star sets can represent exactly. The exact method of n2v computes them by splitting a set wherever a neuron can be on either side. Second, the number of pieces can grow exponentially with the number of neurons that change sign on the region, which is what makes the exact method expensive on large networks. [Reachability, layer by layer](reachability.md) explains both the splitting and the alternative that avoids it.

## Images and their layout

An image is an array with a height, a width and a number of channels. PyTorch stores a batch of images channels first, in the order (batch, channels, height, width). The image sets of n2v, image stars and image zonotopes, are written in the order (height, width, channels). [`n2v.ImageStar.from_bounds`](#n2v.ImageStar.from_bounds) takes two arrays of that shape. n2v converts between the two orders when it maps a set through the model, so the model is used as it is. A flatten layer follows the PyTorch order, channels first, so the fully connected layers after it see the entries in the order the network was trained with.

Convolution and pooling need to know which entries are neighbors in the image. Their rules therefore work on image sets, and the input set of a network that starts with a convolution is an image star or an image zonotope. The extended tutorial [A convolutional network](../getting-started/extended-tutorials/convolutional-network.md) verifies a convolutional classifier with an image star.

## Which networks n2v reads

n2v reads a network in one of two forms:

- a PyTorch module, wrapped by [`n2v.NeuralNetwork`](#n2v.NeuralNetwork).
- an ONNX file, loaded by [`n2v.NeuralNetwork.from_onnx`](#n2v.NeuralNetwork.from_onnx), which converts it to a PyTorch module and by default compares the result with onnxruntime on random inputs.

n2v reads the module as a graph of operations by tracing it with `torch.fx`. Printing the wrapped network shows that graph, one line per layer, with the reference that n2v uses for the layer, its type, and the layers whose output it reads (`input` is the input of the network). For the tiny network:

```text
NeuralNetwork: 3 layers, weights float32
  ref       layer   reads
  Linear_1  Linear  input
  ReLU_2    ReLU    Linear_1
  Linear_3  Linear  ReLU_2
```

What the tracing requires, and what the walk through the graph accepts:

- The forward pass must not branch on the values of its input (a Python `if` on a tensor value). Such a model cannot be traced, and n2v refuses it with a message that says so.
- Every layer needs a rule for the set type and the method of the run. The rules cover affine layers (fully connected, convolutions, batch normalization, average pooling, flatten, padding, reshapes and others), activations (ReLU, LeakyReLU, Sigmoid, Tanh and others) and max pooling, each for some set types and methods. [`n2v.check_support`](#n2v.check_support) lists the rule of every layer of a given network before a run, and the [layer support table](../reference/layer-support.md) lists them all.
- A graph from an ONNX file whose branches join by an addition or a concatenation is walked, and the join is a layer with a rule. On a star, the join of two branches that are both affine maps of the same set is exact. When a branch has a layer of its own that splits or relaxes the set, such as a ReLU, the rule of the join is an over-approximation, so the exact method needs to be told to accept the approximation there. The message of the refusal names the layer and the setting.
- In a PyTorch module, a join written in `forward` as tensor arithmetic, such as `x + y` or `torch.cat`, is the same layer. Many other function calls become layers too; the [layer support page](../reference/layer-support.md) lists them. For a call that n2v refuses, an export of the network to ONNX, loaded with `NeuralNetwork.from_onnx`, may have a layer with a rule.

[Step 1 of the tutorial](../getting-started/tutorial/step-1-load-a-network.md) loads a network and reads the printed table line by line. The extended tutorial [An ACAS Xu benchmark instance](../getting-started/extended-tutorials/acas-xu-benchmark.md) loads one from an ONNX file.

## Where to go next

- [Specifications](specifications.md): what a specification states about the network's inputs and outputs.
- [Set representations](set-representations.md): how sets of inputs are stored and mapped through affine layers.
- [Reachability, layer by layer](reachability.md): the rules for ReLU and the other activations.
- [How to load a network](../how-to/networks-and-specifications/load-a-network.md) and [How to check support before a run](../how-to/reachability/check-support-before-a-run.md).
- Glossary: [rule](../reference/glossary.md#rule), [layer reference](../reference/glossary.md#layer-reference), [image star](../reference/glossary.md#image-star).
